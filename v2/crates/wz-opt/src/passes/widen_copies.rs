//! Adjacent scalar load+store copy coalescing for [`NarrowCopiesPass`](super::narrow_copies::NarrowCopiesPass).
//!
//! On little-endian targets (AArch64, x86-64), coalesces adjacent single-use byte
//! (or halfword / word) copies of the form:
//!
//! ```text
//! %b0 = load.i8  %src0
//! store.i8       %dst0, %b0
//! %b1 = load.i8  %src1      ; where %src1 == %src0 + 1
//! store.i8       %dst1, %b1 ; where %dst1 == %dst0 + 1
//! ```
//!
//! into a single wider unaligned `load.i16` + `store.i16` (and similarly `2×I16 -> I32`,
//! `2×I32 -> I64`) whenever `dst0` provably does not alias `src1` (for example when
//! `src0` originates from an immutable `.rodata` LUT like `itoa`'s `DECIMAL_PAIRS` or
//! alias analysis proves `NoAlias`).

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, ConstData, DataId, DataSection, Function, Inst, InstFlags, InstId, LaneType, Module,
    Opcode, SlotId, TypeId, ValueFlags, ValueId, VecWidth,
};
use wz_target::{Arch, TargetSpec};

use crate::analysis::alias::{
    PtrDecomp, compute_noalias_param_safe, decompose_ptr,
};
use crate::analysis::{AliasResult, EscapeKind, compute_escape_map};

use super::gvn::alias_cached;
use super::util::{const_int_of, unlink_inst_clean, value_use_counts};

/// Coalesces adjacent single-use `I8 -> I16`, `I16 -> I32`, and `I32 -> I64` copy pairs
/// within basic blocks on little-endian targets.
pub(crate) fn widen_adjacent_scalar_copies(
    func: &mut Function,
    module: Option<&Module>,
    target: TargetSpec,
) -> bool {
    if !matches!(target.arch, Arch::AArch64 | Arch::X86_64) || func.blocks.is_empty() {
        return false;
    }

    // Cheap O(I) pre-scan: require at least one block with an adjacent matching-type
    // scalar Load->Store copy pair whose source and destination pointers advance by `bytes`
    // with no intervening memory barrier before computing whole-function use/escape/alias maps.
    let mut candidate_blocks: Vec<BlockId> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let mut prev: Option<(TypeId, u64, ValueId, ValueId)> = None;
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE) {
                let ops = func.inst_raw_operands(inst);
                if ops.len() >= 3 {
                    let dst = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    if let Some(meta) = func.value_meta(val)
                        && !meta.flags.contains(ValueFlags::IS_PARAM)
                        && let Some(bytes) = match meta.ty {
                            TypeId::I8 => Some(1u64),
                            TypeId::I16 => Some(2u64),
                            TypeId::I32 => Some(4u64),
                            _ => None,
                        }
                        && let Some(load_inst) = func.insts.get(meta.def as usize)
                        && load_inst.op == Opcode::Load
                        && !load_inst.flags.contains(InstFlags::VOLATILE)
                        && func.inst_links[meta.def as usize].block == bb
                        && let Some(&src_raw) = func.inst_raw_operands(load_inst).first()
                    {
                        let src = ValueId::new(src_raw);
                        if let Some((p_ty, p_bytes, p_src, p_dst)) = prev
                            && p_ty == meta.ty
                            && ptr_is_plus_const(func, p_src, src, p_bytes)
                            && ptr_is_plus_const(func, p_dst, dst, p_bytes)
                        {
                            candidate_blocks.push(bb);
                            break;
                        }
                        prev = Some((meta.ty, bytes, src, dst));
                        continue;
                    }
                }
                prev = None;
                continue;
            }
            if is_barrier_or_store_for_widen(inst.op, inst.flags) {
                prev = None;
            }
        }
    }
    if candidate_blocks.is_empty() {
        return false;
    }

    let mut use_counts = value_use_counts(func);
    let mut escapes: Option<Vec<EscapeKind>> = None;
    let mut param_safe: Option<Vec<bool>> = None;
    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
    let mut changed = false;

    for bb in candidate_blocks {
        // A run of eight bytes needs three pairwise steps to reach I64.
        for _ in 0..3 {
            if !widen_block_copies(
                func,
                module,
                bb,
                &mut use_counts,
                &mut escapes,
                &mut param_safe,
                &mut decomp_cache,
            ) {
                break;
            }
            changed = true;
        }
    }

    changed
}

#[derive(Clone, Copy)]
struct CopyPair {
    load_iid: InstId,
    store_iid: InstId,
    src: ValueId,
    dst: ValueId,
    ty: TypeId,
    bytes: u64,
    src_align: u32,
    dst_align: u32,
}

fn widen_block_copies(
    func: &mut Function,
    module: Option<&Module>,
    bb: BlockId,
    use_counts: &mut Vec<u32>,
    escapes: &mut Option<Vec<EscapeKind>>,
    param_safe: &mut Option<Vec<bool>>,
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
) -> bool {
    let mut changed = false;
    let mut prev: Option<CopyPair> = None;

    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() {
        let iid = cur;
        cur = func.inst_links[iid.index()].next;
        let inst = func.insts[iid.index()];

        if inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE) {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 3 {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                let dst_align = ops[2].max(1);
                if let Some(cp) = match_single_use_copy_store(func, bb, iid, dst, val, dst_align, use_counts) {
                    if let Some(p0) = prev
                        && p0.ty == cp.ty
                        && let Some(wider_ty) = wider_scalar_ty(p0.ty)
                        && ptr_is_plus_const(func, p0.src, cp.src, p0.bytes)
                        && ptr_is_plus_const(func, p0.dst, cp.dst, p0.bytes)
                        && no_intervening_mem_between(func, p0.load_iid, p0.store_iid, cp.load_iid, cp.store_iid)
                        && ptrs_disjoint_for_widen(
                            func,
                            module,
                            escapes,
                            param_safe,
                            decomp_cache,
                            p0.dst,
                            p0.bytes,
                            cp.src,
                            cp.bytes,
                        )
                    {
                        // Emit `Load(wider_ty, p0.src)` + `Store(wider_ty, p0.dst)` at `cp.store_iid`.
                        let next_id = func.insts.len() as u32;
                        let wide_val = func.alloc_value(next_id, wider_ty, ValueFlags::NONE);
                        // The newly created load has exactly one user, its store.
                        // Without this entry the next iteration rejects every pair.
                        debug_assert_eq!(wide_val.index(), use_counts.len());
                        use_counts.push(1);
                        let (l_start, l_len) =
                            func.push_operands(&[p0.src.raw(), p0.src_align.min(1)]);
                        let load_id = func.insert_inst_before(
                            cp.store_iid,
                            Inst {
                                op: Opcode::Load,
                                flags: InstFlags::NONE,
                                result: wide_val,
                                ops_start: l_start,
                                ops_len: l_len,
                                aux: 0,
                            },
                        );
                        func.values[wide_val.index()].def = load_id.raw();

                        let (s_start, s_len) = func.push_operands(&[
                            p0.dst.raw(),
                            wide_val.raw(),
                            p0.dst_align.min(1),
                        ]);
                        func.insert_inst_before(
                            cp.store_iid,
                            Inst {
                                op: Opcode::Store,
                                flags: InstFlags::NONE,
                                result: ValueId::INVALID,
                                ops_start: s_start,
                                ops_len: s_len,
                                aux: 0,
                            },
                        );

                        unlink_inst_clean(func, p0.store_iid);
                        unlink_inst_clean(func, p0.load_iid);
                        unlink_inst_clean(func, cp.store_iid);
                        unlink_inst_clean(func, cp.load_iid);

                        prev = None;
                        changed = true;
                        continue;
                    }
                    prev = Some(cp);
                    continue;
                }
            }
            prev = None;
            continue;
        }

        // Only pure arithmetic / address computation (or the next copy's own Load) may sit
        // between two adjacent copy stores without resetting `prev`.
        if is_barrier_or_store_for_widen(inst.op, inst.flags) {
            prev = None;
        }
    }

    changed
}

fn wider_scalar_ty(ty: TypeId) -> Option<TypeId> {
    match ty {
        TypeId::I8 => Some(TypeId::I16),
        TypeId::I16 => Some(TypeId::I32),
        TypeId::I32 => Some(TypeId::I64),
        _ => None,
    }
}

fn match_single_use_copy_store(
    func: &Function,
    bb: BlockId,
    store_iid: InstId,
    dst: ValueId,
    val: ValueId,
    dst_align: u32,
    use_counts: &[u32],
) -> Option<CopyPair> {
    if use_counts.get(val.index()).copied().unwrap_or(2) != 1 {
        return None;
    }
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let bytes = match meta.ty {
        TypeId::I8 => 1u64,
        TypeId::I16 => 2u64,
        TypeId::I32 => 4u64,
        _ => return None,
    };
    let load_iid = InstId::new(meta.def);
    if func.inst_links[load_iid.index()].block != bb {
        return None;
    }
    let load_inst = &func.insts[load_iid.index()];
    if load_inst.op != Opcode::Load || load_inst.flags.contains(InstFlags::VOLATILE) {
        return None;
    }
    let lops = func.inst_raw_operands(load_inst);
    if lops.len() < 2 {
        return None;
    }
    Some(CopyPair {
        load_iid,
        store_iid,
        src: ValueId::new(lops[0]),
        dst,
        ty: meta.ty,
        bytes,
        src_align: lops[1].max(1),
        dst_align,
    })
}

fn is_barrier_or_store_for_widen(op: Opcode, flags: InstFlags) -> bool {
    if flags.contains(InstFlags::VOLATILE) {
        return true;
    }
    matches!(
        op,
        Opcode::Store
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::TailCall
            | Opcode::Invoke
            | Opcode::InlineAsm
            | Opcode::InlineAsmBr
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    )
}

/// Verifies that no instruction strictly between `load0` and `store1` (except `store0`
/// and `load1`) touches memory or has side effects, guaranteeing that coalescing both
/// loads/stores at `store1` preserves exact program memory semantics.
fn no_intervening_mem_between(
    func: &Function,
    load0: InstId,
    store0: InstId,
    load1: InstId,
    store1: InstId,
) -> bool {
    let mut cur = func.inst_links[load0.index()].next;
    let mut seen_store0 = false;
    let mut seen_load1 = false;
    let mut steps = 0usize;
    while cur.is_valid() && cur != store1 {
        steps += 1;
        if steps > 32 {
            return false;
        }
        if cur == store0 {
            seen_store0 = true;
        } else if cur == load1 {
            seen_load1 = true;
        } else {
            let inst = &func.insts[cur.index()];
            // Only move across address computation. This also excludes memory
            // effects added to the IR after the original barrier list was made.
            if !matches!(inst.op, Opcode::PtrOffset | Opcode::ConstInt | Opcode::ConstZero
                | Opcode::AddrOfSlot | Opcode::AddrOfGlobal | Opcode::Add | Opcode::Sub
                | Opcode::Mul | Opcode::Or | Opcode::Shl | Opcode::Bitcast
                | Opcode::ZExt | Opcode::SExt | Opcode::Trunc)
            {
                return false;
            }
        }
        cur = func.inst_links[cur.index()].next;
    }
    cur == store1 && seen_store0 && seen_load1
}

/// Checks whether `dst0` (`[dst0, dst0+bytes)`) is provably disjoint from `src1`
/// (`[src1, src1+bytes)`). Immutable `.rodata` global sources never alias any store.
#[allow(clippy::too_many_arguments)]
fn ptrs_disjoint_for_widen(
    func: &Function,
    module: Option<&Module>,
    escapes: &mut Option<Vec<EscapeKind>>,
    param_safe: &mut Option<Vec<bool>>,
    decomp_cache: &mut FxHashMap<ValueId, PtrDecomp>,
    dst0: ValueId,
    bytes0: u64,
    src1: ValueId,
    bytes1: u64,
) -> bool {
    if ptr_traces_to_immutable_rodata(func, module, src1) {
        return true;
    }
    let escapes = escapes.get_or_insert_with(|| compute_escape_map(func, None));
    let param_safe = param_safe.get_or_insert_with(|| compute_noalias_param_safe(func, None));
    decomp_cache
        .entry(dst0)
        .or_insert_with(|| decompose_ptr(func, module, dst0));
    decomp_cache
        .entry(src1)
        .or_insert_with(|| decompose_ptr(func, module, src1));
    alias_cached(
        func,
        module,
        escapes,
        param_safe,
        decomp_cache,
        dst0,
        bytes0,
        src1,
        bytes1,
    ) == AliasResult::NoAlias
}

fn ptr_traces_to_immutable_rodata(
    func: &Function,
    module: Option<&Module>,
    mut ptr: ValueId,
) -> bool {
    let Some(m) = module else {
        return false;
    };
    for _ in 0..8 {
        let Some(meta) = func.value_meta(ptr) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfGlobal
                if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) && !ops.is_empty() =>
            {
                let did = DataId::new(ops[0]);
                return m
                    .data_objects
                    .get(did.index())
                    .is_some_and(|d| d.section == DataSection::Rodata && !d.writable);
            }
            Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                ptr = ValueId::new(ops[0]);
            }
            _ => return false,
        }
    }
    false
}

/// Returns `true` iff `p1` is provably `p0 + delta` bytes (handling `PtrOffset(p0, delta)`,
/// `PtrOffset(base, idx + c1)` vs `PtrOffset(base, idx + c0)`, and `Or(Shl(x, k), delta)`
/// for aligned shifts like `itoa`'s `pair * 2 + 1`).
fn ptr_is_plus_const(func: &Function, p0: ValueId, p1: ValueId, delta: u64) -> bool {
    let (b0, idx0, off0) = split_ptr_base_idx_const(func, p0);
    let (b1, idx1, off1) = split_ptr_base_idx_const(func, p1);
    b0 == b1 && idx0 == idx1 && off0.checked_add(delta as i128) == Some(off1)
}

/// Decomposes a pointer into `(base_ptr, optional_dyn_index, const_byte_offset)`.
fn split_ptr_base_idx_const(func: &Function, mut p: ValueId) -> (ValueId, Option<ValueId>, i128) {
    let mut dyn_idx: Option<ValueId> = None;
    let mut const_off: i128 = 0;

    for _ in 0..6 {
        let Some(meta) = func.value_meta(p) else {
            break;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            break;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::Bitcast if !ops.is_empty() && func.value_type(ValueId::new(ops[0])) == Some(TypeId::PTR) => {
                p = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let base = ValueId::new(ops[0]);
                let off_v = ValueId::new(ops[1]);
                if let Some((c, w)) = const_int_of(func, off_v) {
                    const_off += sign_ext_i128(c, u32::from(w));
                    p = base;
                } else if dyn_idx.is_none() {
                    let (root_idx, idx_c) = split_int_idx_const(func, off_v);
                    dyn_idx = Some(root_idx);
                    const_off += idx_c;
                    p = base;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (p, dyn_idx, const_off)
}

fn split_int_idx_const(func: &Function, v: ValueId) -> (ValueId, i128) {
    // A narrower wrapping add can roll over before being extended to a pointer.
    if func.value_type(v) != Some(TypeId::I64) {
        return (v, 0);
    }
    let Some(meta) = func.value_meta(v) else {
        return (v, 0);
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return (v, 0);
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return (v, 0);
    };
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return (v, 0);
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Add => {
            if let Some((c, w)) = const_int_of(func, b) {
                return (a, sign_ext_i128(c, u32::from(w)));
            }
            if let Some((c, w)) = const_int_of(func, a) {
                return (b, sign_ext_i128(c, u32::from(w)));
            }
        }
        Opcode::Or => {
            // `(x << k) | c` equals `(x << k) + c` when `0 <= c < (1 << k)`.
            let (base, c_opt) = if let Some((c, _)) = const_int_of(func, b) {
                (a, Some(c))
            } else if let Some((c, _)) = const_int_of(func, a) {
                (b, Some(c))
            } else {
                (v, None)
            };
            if let Some(c) = c_opt
                && let Some(bm) = func.value_meta(base)
                && !bm.flags.contains(ValueFlags::IS_PARAM)
                && let Some(bi) = func.insts.get(bm.def as usize)
                && bi.op == Opcode::Shl
            {
                let bops = func.inst_raw_operands(bi);
                if bops.len() >= 2
                    && let Some((sh, _)) = const_int_of(func, ValueId::new(bops[1]))
                    && sh > 0
                    && sh < 64
                    && c < (1u128 << sh)
                {
                    return (base, c as i128);
                }
            }
        }
        _ => {}
    }
    (v, 0)
}

#[inline]
fn sign_ext_i128(raw: u128, bits: u32) -> i128 {
    if bits == 0 || bits >= 128 {
        raw as i128
    } else {
        let shift = 128 - bits;
        ((raw << shift) as i128) >> shift
    }
}

/// Extracts exact 64-bit constant bits for `I64` or `PTR` constant store operands
/// (handling `ConstInt`, `ConstZero`, and `IntToPtr` / `Bitcast` wrappers such as
/// Rust's `&[]` dangling pointer `1 as *const u8`).
fn const_u64_store_bits(func: &Function, mut v: ValueId) -> Option<u64> {
    for _ in 0..4 {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::ConstZero if matches!(meta.ty, TypeId::I64 | TypeId::PTR) => return Some(0),
            Opcode::ConstInt if meta.ty == TypeId::I64 => {
                let (raw, _) = const_int_of(func, v)?;
                return Some(raw as u64);
            }
            Opcode::IntToPtr | Opcode::Bitcast if !ops.is_empty() => {
                v = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

/// Widens large contiguous runs (`>= 8` repeating 16-byte constant pairs = `>= 128` bytes)
/// of non-volatile 8-byte `I64`/`PTR` constant stores (e.g. `[IoSlice::new(&[]); 64]` or
/// `[httparse::EMPTY_HEADER; 16]`) into 16-byte `V128_I64` `ConstVec` stores, which ARM64
/// pairs into 32-byte `stp q, q` instructions.
///
/// Runs after `ColdSlotPromotePass` / `SROA` / loop unrolling inside `SlpVectorizePass` so
/// it never inhibits scalar slot promotion or causes small-struct STLF stalls.
pub(crate) fn widen_repeated_const_pair_stores(func: &mut Function, target: TargetSpec) -> bool {
    const MIN_PAIRS: usize = 8; // >= 128 bytes (>= 16 scalar 8B stores)
    if !matches!(target.arch, Arch::AArch64 | Arch::X86_64)
        || target.pointer_bytes() != 8
        || target.max_simd_width().bytes() < 16
        || func.blocks.is_empty()
    {
        return false;
    }

    // Zero-allocation O(I) pre-scan: require at least one non-cold block with >= 16
    // non-volatile 8-byte constant stores before building per-block vectors.
    let mut cand_blocks: Vec<BlockId> = Vec::new();
    for bi in 0..func.blocks.len() {
        if func.blocks[bi].cold {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        let mut run = 0usize;
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE) {
                let ops = func.inst_raw_operands(inst);
                if ops.len() >= 3
                    && matches!(
                        func.value_type(ValueId::new(ops[1])),
                        Some(TypeId::I64 | TypeId::PTR)
                    )
                    && const_u64_store_bits(func, ValueId::new(ops[1])).is_some()
                {
                    run += 1;
                    if run >= MIN_PAIRS * 2 {
                        cand_blocks.push(bb);
                        break;
                    }
                    continue;
                }
                run = 0;
            } else if is_barrier_or_load_for_const_widen(inst.op, inst.flags) {
                run = 0;
            }
        }
    }
    if cand_blocks.is_empty() {
        return false;
    }

    #[derive(Clone, Copy)]
    struct CStore {
        iid: InstId,
        pos: usize,
        dst: ValueId,
        base: ValueId,
        dyn_idx: Option<ValueId>,
        off: i128,
        bits: u64,
        align: u32,
    }

    let mut changed = false;
    for bb in cand_blocks {
        let mut segments: Vec<Vec<CStore>> = Vec::new();
        let mut cur_seg: Vec<CStore> = Vec::new();
        for (pos, iid) in func.block_insts(bb).enumerate() {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE) {
                let ops = func.inst_raw_operands(inst);
                if ops.len() >= 3
                    && matches!(
                        func.value_type(ValueId::new(ops[1])),
                        Some(TypeId::I64 | TypeId::PTR)
                    )
                    && let Some(bits) = const_u64_store_bits(func, ValueId::new(ops[1]))
                {
                    let dst = ValueId::new(ops[0]);
                    let (base, dyn_idx, off) = split_ptr_base_idx_const(func, dst);
                    cur_seg.push(CStore {
                        iid,
                        pos,
                        dst,
                        base,
                        dyn_idx,
                        off,
                        bits,
                        align: ops[2].max(1),
                    });
                    continue;
                }
                if cur_seg.len() >= MIN_PAIRS * 2 {
                    segments.push(std::mem::take(&mut cur_seg));
                } else {
                    cur_seg.clear();
                }
            } else if is_barrier_or_load_for_const_widen(inst.op, inst.flags) {
                if cur_seg.len() >= MIN_PAIRS * 2 {
                    segments.push(std::mem::take(&mut cur_seg));
                } else {
                    cur_seg.clear();
                }
            }
        }
        if cur_seg.len() >= MIN_PAIRS * 2 {
            segments.push(cur_seg);
        }

        let mut rewrites: Vec<(InstId, [u8; 16], Vec<(ValueId, u32)>, Vec<InstId>, Option<SlotId>)> =
            Vec::new();
        for seg in segments {
            let mut by_base: FxHashMap<(ValueId, Option<ValueId>), Vec<CStore>> =
                FxHashMap::default();
            for st in seg {
                by_base.entry((st.base, st.dyn_idx)).or_default().push(st);
            }
            for ((base, dyn_idx), mut group) in by_base {
                if group.len() < MIN_PAIRS * 2 {
                    continue;
                }
                group.sort_unstable_by_key(|s| (s.off, s.pos));
                // Reject duplicate offsets in the same segment conservatively.
                if group.windows(2).any(|w| w[0].off == w[1].off) {
                    continue;
                }
                let mut i = 0usize;
                while i + MIN_PAIRS * 2 <= group.len() {
                    let off0 = group[i].off;
                    let c0 = group[i].bits;
                    let c1 = group[i + 1].bits;
                    if group[i + 1].off != off0 + 8 {
                        i += 1;
                        continue;
                    }
                    let mut pairs = 1usize;
                    while i + (pairs + 1) * 2 <= group.len() {
                        let a = group[i + pairs * 2];
                        let b = group[i + pairs * 2 + 1];
                        let want_off = off0 + (pairs as i128) * 16;
                        if a.off == want_off && b.off == want_off + 8 && a.bits == c0 && b.bits == c1
                        {
                            pairs += 1;
                        } else {
                            break;
                        }
                    }
                    if pairs < MIN_PAIRS {
                        i += 1;
                        continue;
                    }
                    let slice = &group[i..i + pairs * 2];
                    let anchor_iid = slice.iter().max_by_key(|s| s.pos).unwrap().iid;
                    let mut bytes = [0u8; 16];
                    bytes[0..8].copy_from_slice(&c0.to_le_bytes());
                    bytes[8..16].copy_from_slice(&c1.to_le_bytes());
                    let mut dsts = Vec::with_capacity(pairs);
                    for p in 0..pairs {
                        dsts.push((slice[p * 2].dst, slice[p * 2].align.min(8)));
                    }
                    let dead: Vec<InstId> = slice.iter().map(|s| s.iid).collect();
                    let align_slot = if dyn_idx.is_none()
                        && off0 >= 0
                        && off0 % 16 == 0
                        && let Some(meta) = func.value_meta(base)
                        && !meta.flags.contains(ValueFlags::IS_PARAM)
                        && let Some(def_inst) = func.insts.get(meta.def as usize)
                        && def_inst.op == Opcode::AddrOfSlot
                        && let Some(&raw) = func.inst_raw_operands(def_inst).first()
                    {
                        let s = SlotId::new(raw);
                        (!func.slots[s.index()].scalable).then_some(s)
                    } else {
                        None
                    };
                    rewrites.push((anchor_iid, bytes, dsts, dead, align_slot));
                    i += pairs * 2;
                }
            }
        }

        if rewrites.is_empty() {
            continue;
        }
        let vty = TypeId::vec(VecWidth::V128, LaneType::I64);
        for (anchor_iid, bytes, dsts, dead, align_slot) in rewrites {
            if let Some(s) = align_slot {
                func.slots[s.index()].align = func.slots[s.index()].align.max(16);
            }
            let mut arr = [0u8; 64];
            arr[..16].copy_from_slice(&bytes);
            let cid = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Vec { bytes: arr, len: 16 });
            let next_id = func.insts.len() as u32;
            let vec_val = func.alloc_value(next_id, vty, ValueFlags::CONST);
            let cv_id = func.insert_inst_before(
                anchor_iid,
                Inst {
                    op: Opcode::ConstVec,
                    flags: InstFlags::NONE,
                    result: vec_val,
                    ops_start: cid,
                    ops_len: 0,
                    aux: 0,
                },
            );
            func.values[vec_val.index()].def = cv_id.raw();
            for (dst, align) in dsts {
                let (s_start, s_len) = func.push_operands(&[dst.raw(), vec_val.raw(), align]);
                func.insert_inst_before(
                    anchor_iid,
                    Inst {
                        op: Opcode::Store,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: s_start,
                        ops_len: s_len,
                        aux: 0,
                    },
                );
            }
            for d_iid in dead {
                unlink_inst_clean(func, d_iid);
            }
            changed = true;
        }
    }
    changed
}

fn is_barrier_or_load_for_const_widen(op: Opcode, flags: InstFlags) -> bool {
    if op == Opcode::Load {
        return true;
    }
    is_barrier_or_store_for_widen(op, flags)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, verify_module};
    use wz_target::CallingConv;

    #[test]
    fn coalesces_eight_unaligned_bytes_but_keeps_forward_dependencies() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for overlap in [true, false] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("copy", vec![TypeId::PTR], vec![], CallingConv::Rust);
            {
                let mut b = mb.build_function(id);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let base = b.param(0);
                for i in 0..8 {
                    let offset = b.const_int(TypeId::I64, i + 1);
                    let src = b.ptr_offset(base, offset);
                    let v = b.load(src, TypeId::I8, 1);
                    let index = b.const_int(TypeId::I64, i + if overlap { 2 } else { 9 });
                    let dst = b.ptr_offset(base, index);
                    b.store(dst, v, 1);
                }
                b.ret(&[]);
                b.finish();
            }
            let mut m = mb.finish();
            let f = m.defined_func_mut(id).unwrap();
            assert_eq!(widen_adjacent_scalar_copies(f, None, target), !overlap);
            let loads: Vec<_> = f.block_insts(BlockId::new(0))
                .map(|i| &f.insts[i.index()])
                .filter(|i| i.op == Opcode::Load)
                .map(|i| f.value_type(i.result).unwrap())
                .collect();
            assert_eq!(loads, if overlap { vec![TypeId::I8; 8] } else { vec![TypeId::I64] });
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn widens_itoa_rodata_byte_pair_copy_to_i16() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let lut = mb.add_data("DECIMAL_PAIRS", 2, DataSection::Rodata, b"00010203".to_vec());
        let fid = mb.declare_function(
            "itoa_pair",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let buf = fb.param(0);
            let off = fb.param(1);
            let pair = fb.param(2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let lut_p = fb.addr_of_data(lut);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx = fb.binop(Opcode::Shl, InstFlags::NONE, pair, c1);
            let s0 = fb.ptr_offset(lut_p, idx);
            let b0 = fb.load(s0, TypeId::I8, 1);
            let d0 = fb.ptr_offset(buf, off);
            fb.store(d0, b0, 1);
            let idx1 = fb.add(idx, c1);
            let off1 = fb.add(off, c1);
            let s1 = fb.ptr_offset(lut_p, idx1);
            let b1 = fb.load(s1, TypeId::I8, 1);
            let d1 = fb.ptr_offset(buf, off1);
            fb.store(d1, b1, 1);
            fb.ret(&[]);
        }
        let mut m = mb.finish();
        let mut f = m.defined_func(fid).unwrap().clone();
        assert!(widen_adjacent_scalar_copies(&mut f, Some(&m), target));
        let loads: Vec<TypeId> = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .map(|iid| f.value_type(f.insts[iid.index()].result).unwrap())
            .collect();
        assert_eq!(loads, vec![TypeId::I16]);
        *m.defined_func_mut(fid).unwrap() = f;
        verify_module(&m).expect("widened IR must verify");
    }

    #[test]
    fn widens_repeated_ioslice_const_pair_array_to_v128_stores() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("init_ioslices", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let slot = fb.create_slot(16 * 16, 8);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let base = fb.addr_of_slot(slot);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p1 = fb.cast(Opcode::IntToPtr, c1, TypeId::PTR);
            let c0 = fb.const_int(TypeId::I64, 0);
            for i in 0..16u128 {
                let o0 = fb.const_int(TypeId::I64, i * 16);
                let o1 = fb.const_int(TypeId::I64, i * 16 + 8);
                let d0 = fb.ptr_offset(base, o0);
                let d1 = fb.ptr_offset(base, o1);
                fb.store(d0, p1, 8);
                fb.store(d1, c0, 8);
            }
            fb.ret(&[]);
        }
        let mut m = mb.finish();
        let f = m.defined_func_mut(fid).unwrap();
        assert!(widen_repeated_const_pair_stores(f, target));
        assert_eq!(f.slots[0].align, 16, "local array slot must be 16B aligned for STP Q");
        let stores: Vec<TypeId> = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .map(|iid| {
                let val = ValueId::new(f.inst_raw_operands(&f.insts[iid.index()])[1]);
                f.value_type(val).unwrap()
            })
            .collect();
        assert_eq!(stores.len(), 16);
        assert!(stores.iter().all(|&t| t == TypeId::vec(VecWidth::V128, LaneType::I64)));
        verify_module(&m).expect("widened V128 stores must verify");
    }
}
