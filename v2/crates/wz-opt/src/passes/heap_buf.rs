//! Shared discovery of local `i64`-strided heap buffer roots (`___rust_alloc` /
//! `___rust_alloc_zeroed`, optionally wrapped in a `<= 256B` stack-promotion `Phi`
//! and/or zero-size dangling-pointer `Phi`).

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Linkage, Module,
    Opcode, SlotId, TypeId, ValueFlags, ValueId,
};

use crate::analysis::{AllocatorKind, classify_callee_allocator};
use crate::passes::util::{const_int_of, for_each_inst_value_use, insert_const_int_before};

/// Returns the logical negation of an [`ICmpPred`].
#[inline]
pub(crate) const fn invert_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

/// Returns the operand-swapped equivalent of an [`ICmpPred`] (`a op b` <=> `b swap(op) a`).
#[inline]
pub(crate) const fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

/// A local `i64`-strided heap allocation root (`byte_sz == n_val * 8`, `align == 8`).
#[derive(Clone, Debug)]
pub(crate) struct LocalAllocRoot {
    /// Canonical `TypeId::PTR` base pointer used by `PtrOffset` element accesses.
    pub base_ptr: ValueId,
    /// Defining instruction of `base_ptr`.
    pub base_def_bb: BlockId,
    /// The `___rust_alloc` / `___rust_alloc_zeroed` call instruction.
    pub alloc_iid: InstId,
    /// Whether the buffer starts zero-initialized on every path reaching `base_ptr`.
    pub is_zeroed: bool,
    /// Element count (`i64`) such that `byte_sz == n_val * 8`.
    pub n_val: ValueId,
    /// Whether `n_val * 8` was checked against overflow / `isize::MAX` (so `n_val <= 2^60`).
    pub mul8_checked: bool,
    /// All SSA values forming the wrapper chain from `alloc_iid` to `base_ptr` (inclusive).
    pub wrapper_vals: FxHashSet<ValueId>,
    /// Optional small stack slot promoted by `HeapOptPass` (`sz <= 256 ? &slot : alloc(...)`).
    pub promoted_slot: Option<SlotId>,
    /// `Memset(slot_addr, 0, byte_sz)` instructions initializing `promoted_slot`.
    pub promoted_memsets: Vec<InstId>,
}

/// Collects all linked live instructions across `func.blocks`.
pub(crate) fn collect_live_insts(func: &Function) -> Vec<InstId> {
    let mut out = Vec::with_capacity(func.insts.len());
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            out.push(iid);
        }
    }
    out
}

/// Returns `true` iff `inst` reads any value matching `pred`.
#[inline]
pub(crate) fn inst_uses_any(
    func: &Function,
    inst: &Inst,
    mut pred: impl FnMut(ValueId) -> bool,
) -> bool {
    let mut found = false;
    for_each_inst_value_use(func, inst, |v| {
        if !found && pred(v) {
            found = true;
        }
    });
    found
}

/// Returns `(n_val, checked_mul_overflow)` if `v` equals `n_val * 8`.
pub(crate) fn extract_mul_by_8(func: &Function, v: ValueId) -> Option<(ValueId, bool)> {
    let meta = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Shl if ops.len() >= 2 => {
            if const_int_of(func, ValueId::new(ops[1])).map(|(c, _)| c) == Some(3) {
                Some((ValueId::new(ops[0]), false))
            } else {
                None
            }
        }
        Opcode::Mul if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if const_int_of(func, b).map(|(c, _)| c) == Some(8) {
                Some((a, false))
            } else if const_int_of(func, a).map(|(c, _)| c) == Some(8) {
                Some((b, false))
            } else {
                None
            }
        }
        Opcode::ExtractResult if !ops.is_empty() && inst.aux == 0 => {
            let agg = ValueId::new(ops[0]);
            let am = func
                .value_meta(agg)
                .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
            let ai = func.insts.get(am.def as usize)?;
            if ai.op != Opcode::MulOverflow {
                return None;
            }
            let aops = func.inst_raw_operands(ai);
            if aops.len() < 2 {
                return None;
            }
            let a = ValueId::new(aops[0]);
            let b = ValueId::new(aops[1]);
            if const_int_of(func, b).map(|(c, _)| c) == Some(8) {
                Some((a, true))
            } else if const_int_of(func, a).map(|(c, _)| c) == Some(8) {
                Some((b, true))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Extracts `(slot, const_byte_offset)` if `ptr` is `AddrOfSlot(slot)` plus constant offsets.
pub(crate) fn slot_and_const_offset(func: &Function, mut ptr: ValueId) -> Option<(SlotId, u64)> {
    let mut off = 0u64;
    for _ in 0..8 {
        let meta = func
            .value_meta(ptr)
            .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot if !ops.is_empty() => return Some((SlotId::new(ops[0]), off)),
            Opcode::Bitcast if !ops.is_empty() => ptr = ValueId::new(ops[0]),
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (c, _) = const_int_of(func, ValueId::new(ops[1]))?;
                off = off.checked_add(u64::try_from(c).ok()?)?;
                ptr = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

/// Returns the argument slice of a `Call`, `Invoke`, or `TailCall`.
pub(crate) fn call_arg_slice<'a>(func: &'a Function, inst: &Inst) -> &'a [u32] {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Call | Opcode::TailCall => ops,
        Opcode::Invoke => ops.get(2..).unwrap_or(&[]),
        _ => &[],
    }
}

/// Returns `true` if `callee_id` is a buffer-only `Vec` drop glue (reads only fields of `param 0`
/// and calls `___rust_dealloc` with zero other writes or calls).
pub(crate) fn is_dealloc_only_vec_drop_glue(module: &Module, callee_id: FuncId) -> bool {
    let Some(callee) = module.defined_func(callee_id) else {
        return false;
    };
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || callee.params.len() != 1
        || callee.sig.params.first() != Some(&TypeId::PTR)
        || matches!(
            callee.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        return false;
    }
    let live = collect_live_insts(callee);
    let mut param_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    param_ptrs.insert(callee.params[0]);
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live {
            let inst = callee.insts[iid.index()];
            if !inst.result.is_valid() || param_ptrs.contains(&inst.result) {
                continue;
            }
            let ops = callee.inst_raw_operands(&inst);
            if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                && !ops.is_empty()
                && param_ptrs.contains(&ValueId::new(ops[0]))
            {
                param_ptrs.insert(inst.result);
                progress = true;
            }
        }
    }
    let mut saw_dealloc = false;
    for &iid in &live {
        let inst = callee.insts[iid.index()];
        let ops = callee.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() => {
                if !param_ptrs.contains(&ValueId::new(ops[0])) {
                    return false;
                }
            }
            Opcode::Store
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::IndirectCall
            | Opcode::InlineAsm
            | Opcode::InlineAsmBr
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg => return false,
            Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                let Some(cd) = callee.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                if classify_callee_allocator(module, cid) != Some(AllocatorKind::Dealloc) {
                    return false;
                }
                saw_dealloc = true;
            }
            _ => {}
        }
    }
    saw_dealloc
}

/// Checks if a constant pointer/int value is a benign dangling/null value (`<= 16`).
fn is_small_dangling_val(func: &Function, v: ValueId) -> bool {
    if let Some((c, _)) = const_int_of(func, v) {
        return c <= 16;
    }
    let Some(meta) = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
    else {
        return false;
    };
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::IntToPtr | Opcode::Bitcast if !ops.is_empty() => {
            is_small_dangling_val(func, ValueId::new(ops[0]))
        }
        _ => false,
    }
}

/// Validates a small-stack-promotion slot (`HeapOptPass` `sz <= 256 ? &slot : alloc(...)`)
/// referenced by a wrapper `Phi`. Returns `Some((is_zero_filled, memset_iids))` if every use of
/// any `AddrOfSlot(slot)` in `func` is strictly restricted to `wrapper_phi`, zero-initializing
/// `Memset`, `ICmp` equality guards, or lifetime intrinsics.
fn validate_promoted_slot(
    func: &Function,
    live: &[InstId],
    slot: SlotId,
    byte_sz: ValueId,
    wrapper_phi: InstId,
) -> Option<(bool, Vec<InstId>)> {
    let mut slot_vals: FxHashSet<ValueId> = FxHashSet::default();
    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
        {
            slot_vals.insert(inst.result);
        }
    }
    if slot_vals.is_empty() {
        return None;
    }
    let mut memsets = Vec::new();
    let mut zero_filled = false;
    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot && inst.result.is_valid() && slot_vals.contains(&inst.result)
        {
            continue;
        }
        if !inst_uses_any(func, &inst, |v| slot_vals.contains(&v)) {
            continue;
        }
        match inst.op {
            Opcode::Phi if iid == wrapper_phi => {}
            Opcode::ICmp => {}
            Opcode::Memset => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3
                    || !slot_vals.contains(&ValueId::new(ops[0]))
                    || ValueId::new(ops[2]) != byte_sz
                {
                    return None;
                }
                if const_int_of(func, ValueId::new(ops[1])).map(|(c, _)| c) == Some(0) {
                    zero_filled = true;
                }
                memsets.push(iid);
            }
            _ => return None,
        }
    }
    Some((zero_filled, memsets))
}

/// Discovers all local `i64`-strided heap allocation roots in `func`.
pub(crate) fn find_local_i64_alloc_roots(
    func: &Function,
    module: &Module,
    live: &[InstId],
) -> Vec<LocalAllocRoot> {
    // Build value -> use list once in O(I).
    let mut uses: Vec<Vec<InstId>> = vec![Vec::new(); func.values.len()];
    for &iid in live {
        let inst = func.insts[iid.index()];
        for_each_inst_value_use(func, &inst, |v| {
            if v.is_valid() && v.index() < uses.len() {
                uses[v.index()].push(iid);
            }
        });
    }

    let mut roots = Vec::new();
    let mut seen_bases: FxHashSet<ValueId> = FxHashSet::default();

    for &alloc_iid in live {
        let inst = func.insts[alloc_iid.index()];
        if !matches!(inst.op, Opcode::Call | Opcode::Invoke) || !inst.result.is_valid() {
            continue;
        }
        let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
            continue;
        };
        let CallTarget::Direct(cid) = cd.target else {
            continue;
        };
        let kind = classify_callee_allocator(module, cid);
        if !matches!(kind, Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)) {
            continue;
        }
        let args = call_arg_slice(func, &inst);
        if args.len() != 2 {
            continue;
        }
        let byte_sz = ValueId::new(args[0]);
        let align_v = ValueId::new(args[1]);
        if const_int_of(func, align_v).map(|(c, _)| c) != Some(8) {
            continue;
        }
        let Some((n_val, mul8_checked)) = extract_mul_by_8(func, byte_sz) else {
            continue;
        };
        if func.value_type(n_val) != Some(TypeId::I64) {
            continue;
        }

        let mut is_zeroed = kind == Some(AllocatorKind::AllocZeroed);
        let mut cur = inst.result;
        let mut wrapper_vals: FxHashSet<ValueId> = FxHashSet::default();
        wrapper_vals.insert(cur);
        let mut promoted_slot: Option<SlotId> = None;
        let mut promoted_memsets: Vec<InstId> = Vec::new();
        let mut valid_chain = true;

        for _ in 0..8 {
            // Collect non-null-check uses of `cur`.
            let mut non_cmp_uses: Vec<InstId> = Vec::new();
            for &u_iid in &uses[cur.index()] {
                let u_inst = func.insts[u_iid.index()];
                if u_inst.op == Opcode::ICmp {
                    let uops = func.inst_raw_operands(&u_inst);
                    if uops.len() >= 2
                        && (is_small_dangling_val(func, ValueId::new(uops[0]))
                            || is_small_dangling_val(func, ValueId::new(uops[1])))
                    {
                        continue;
                    }
                }
                if !non_cmp_uses.contains(&u_iid) {
                    non_cmp_uses.push(u_iid);
                }
            }
            if non_cmp_uses.len() != 1 {
                break;
            }
            let next_iid = non_cmp_uses[0];
            let next_inst = func.insts[next_iid.index()];
            if !next_inst.result.is_valid() {
                break;
            }
            match next_inst.op {
                Opcode::PtrToInt | Opcode::IntToPtr | Opcode::Bitcast => {
                    cur = next_inst.result;
                    wrapper_vals.insert(cur);
                }
                Opcode::Phi => {
                    let mut phi_ok = true;
                    let mut phi_slot: Option<(SlotId, bool, Vec<InstId>)> = None;
                    for (_, inc_v) in func.phi_incomings(&next_inst) {
                        if inc_v == cur || is_small_dangling_val(func, inc_v) {
                            continue;
                        }
                        if let Some((slot, 0)) = slot_and_const_offset(func, inc_v)
                            && promoted_slot.is_none()
                            && phi_slot.is_none()
                            && let Some((zf, msets)) =
                                validate_promoted_slot(func, live, slot, byte_sz, next_iid)
                        {
                            phi_slot = Some((slot, zf, msets));
                            continue;
                        }
                        phi_ok = false;
                        break;
                    }
                    if !phi_ok {
                        break;
                    }
                    if let Some((slot, zf, msets)) = phi_slot {
                        promoted_slot = Some(slot);
                        if !zf {
                            is_zeroed = false;
                        }
                        promoted_memsets = msets;
                    }
                    cur = next_inst.result;
                    wrapper_vals.insert(cur);
                }
                _ => break,
            }
        }

        if func.value_type(cur) != Some(TypeId::PTR) || !seen_bases.insert(cur) {
            valid_chain = false;
        }
        if !valid_chain {
            continue;
        }
        let Some(meta) = func.value_meta(cur) else {
            continue;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let def_iid = InstId::new(meta.def);
        let base_def_bb = func.inst_links[def_iid.index()].block;
        roots.push(LocalAllocRoot {
            base_ptr: cur,
            base_def_bb,
            alloc_iid,
            is_zeroed,
            n_val,
            mul8_checked,
            wrapper_vals,
            promoted_slot,
            promoted_memsets,
        });
    }

    roots
}

/// Helper: inserts an instruction producing a value of type `ty` right before `before`.
pub(crate) fn insert_val_inst_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    aux: u16,
    operands: &[u32],
    ty: TypeId,
) -> (InstId, ValueId) {
    let iid_idx = func.insts.len() as u32;
    let res = func.alloc_value(iid_idx, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(operands);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            aux,
            ops_start,
            ops_len,
            result: res,
        },
    );
    debug_assert_eq!(iid.raw(), iid_idx);
    (iid, res)
}

/// Helper: inserts a void instruction (e.g. `Store`) right before `before`.
pub(crate) fn insert_void_inst_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    aux: u16,
    operands: &[u32],
) -> InstId {
    let (ops_start, ops_len) = func.push_operands(operands);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            aux,
            ops_start,
            ops_len,
            result: ValueId::INVALID,
        },
    )
}

/// Helper: creates a `ConstInt` of type `ty` before `before`.
pub(crate) fn insert_const_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    bits: u128,
) -> ValueId {
    insert_const_int_before(func, before, ty, bits)
}
