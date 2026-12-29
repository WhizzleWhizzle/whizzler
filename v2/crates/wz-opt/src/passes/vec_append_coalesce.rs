//! Consecutive Constant-Byte `Vec<u8>` Append Coalescing (`vec_append_coalesce`).
//!
//! Serializers and formatters (e.g. `serde_json`, `fmt::Write`, HTML/SQL/HTTP writers)
//! frequently emit chains of back-to-back constant byte pushes and short constant slice
//! writes onto the same `Vec<u8>` buffer, such as `vec.push(b','); vec.push(b'{');
//! vec.push(b'"'); vec.extend_from_slice(b"areaId"); vec.push(b'"'); vec.push(b':')`.
//!
//! Each individual append lowers to a capacity check (`cap - len < k` or `cap == len`),
//! a cold `RawVecInner::reserve::do_reserve_and_handle(vec, len, k, 1, 1)` slow path,
//! a buffer pointer reload, constant byte/word stores, and a `len += k` store.
//!
//! This pass recognizes linear single-entry/single-exit chains of `m >= 2` consecutive
//! constant-byte appends to the same `Vec<u8>` (up to `MAX_COALESCED_BYTES = 64` bytes)
//! and fuses them into:
//! 1. One capacity check `cap - len < total_n`
//! 2. One cold `do_reserve_and_handle(vec, len, total_n, 1, 1)` call
//! 3. One buffer pointer load + minimal unaligned `i64`/`i32`/`i16`/`i8` constant stores
//! 4. One `len += total_n` store
//!
//! Compile-time fast path: `O(|aux_calls|)` pre-scan returns immediately when no direct
//! `RawVec` `do_reserve_and_handle` call exists in the function.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, ConstData, DataSection, FuncEntry, FuncId, Function, ICmpPred, Inst,
    InstFlags, InstId, Linkage, Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_target::OptLevel;

use crate::analysis::CfgInfo;
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, replace_all_uses_with, unlink_inst_clean,
};
use crate::pipeline::OptPipelineConfig;

const MAX_COALESCED_BYTES: usize = 64;
const MAX_STEP_BYTES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VecHandle {
    /// Direct SSA pointer value to `Vec<u8>` (e.g., parameter or slot address).
    Direct(ValueId),
    /// Pointer to `Vec<u8>` loaded from `(outer_ptr, off)` (e.g., `Serializer.writer`).
    Indirect(ValueId, u64),
}

struct AppendStep {
    grow_bb: BlockId,
    grow_on_true: bool,
    write_bb: BlockId,
    check_start: InstId,
    branch_iid: InstId,
    call_iid: InstId,
    reserve_callee: FuncId,
    extra_const_args: Vec<u128>,
    vec_handle: VecHandle,
    v_val: ValueId,
    len_ty: TypeId,
    cap_off: u64,
    ptr_off: u64,
    len_off: u64,
    len_val: ValueId,
    cap_val: ValueId,
    ptr_val: ValueId,
    new_len_val: ValueId,
    len_store_iid: InstId,
    bytes: Vec<u8>,
}

/// Module-level entry point: precomputes the set of `RawVec` `do_reserve_and_handle`
/// callees once across `module.functions` + `module.extern_funcs`, then coalesces
/// consecutive constant-byte `Vec<u8>` append chains in every eligible function.
pub(crate) fn run_module(module: &mut Module, cfg: &OptPipelineConfig) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
    {
        return false;
    }
    let ptr_bytes = cfg.target.target.pointer_bytes() as u64;
    let ptr_int_ty = if ptr_bytes == 4 {
        TypeId::I32
    } else {
        TypeId::I64
    };
    let reserve_callees = collect_vec_reserve_callees(module, ptr_int_ty);
    if reserve_callees.is_empty() {
        return false;
    }
    let data_objects = &module.data_objects;
    let mut any_changed = false;
    for func in &mut module.functions {
        if coalesce_const_vec_appends_inner(func, data_objects, &reserve_callees, ptr_bytes, ptr_int_ty) {
            any_changed = true;
        }
    }
    any_changed
}

#[cfg(test)]
pub(crate) fn coalesce_const_vec_appends(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
    {
        return false;
    }
    let Some(m) = module else {
        return false;
    };
    let ptr_bytes = cfg.target.target.pointer_bytes() as u64;
    let ptr_int_ty = if ptr_bytes == 4 {
        TypeId::I32
    } else {
        TypeId::I64
    };
    let reserve_callees = collect_vec_reserve_callees(m, ptr_int_ty);
    if reserve_callees.is_empty() {
        return false;
    }
    coalesce_const_vec_appends_inner(func, &m.data_objects, &reserve_callees, ptr_bytes, ptr_int_ty)
}

fn collect_vec_reserve_callees(module: &Module, ptr_int_ty: TypeId) -> FxHashSet<FuncId> {
    let mut out = FxHashSet::default();
    for (idx, entry) in module.func_index.iter().enumerate() {
        let fid = FuncId::from_usize(idx);
        let Some((name, sig)) = (match *entry {
            FuncEntry::Defined(di) => module
                .functions
                .get(di as usize)
                .map(|f| (f.name.as_str(), &f.sig)),
            FuncEntry::Extern(ei) => module
                .extern_funcs
                .get(ei as usize)
                .map(|e| (e.name.as_str(), &e.sig)),
        }) else {
            continue;
        };
        if name.contains("do_reserve_and_handle")
            && (name.contains("raw_vec") || name.contains("RawVec"))
            && sig.returns.is_empty()
            && sig.params.len() >= 3
            && sig.params[0] == TypeId::PTR
            && sig.params[1] == ptr_int_ty
            && sig.params[2] == ptr_int_ty
        {
            out.insert(fid);
        }
    }
    out
}

fn coalesce_const_vec_appends_inner(
    func: &mut Function,
    data_objects: &[wz_ir::DataObject],
    reserve_callees: &FxHashSet<FuncId>,
    ptr_bytes: u64,
    ptr_int_ty: TypeId,
) -> bool {
    if func.aux_calls.is_empty() || func.blocks.len() < 3 {
        return false;
    }

    // O(|aux_calls|) zero-allocation fast reject.
    let has_reserve = func.aux_calls.iter().any(|cd| {
        matches!(cd.target, CallTarget::Direct(cid) if reserve_callees.contains(&cid))
    });
    if !has_reserve {
        return false;
    }

    let cfg_info = CfgInfo::compute(func);
    let mut step_by_check: FxHashMap<BlockId, AppendStep> = FxHashMap::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !cfg_info.is_reachable(bb) || func.blocks[bi].cold {
            continue;
        }
        if let Some(step) =
            match_append_step(func, data_objects, reserve_callees, &cfg_info, bb, ptr_bytes, ptr_int_ty)
        {
            step_by_check.insert(bb, step);
        }
    }
    if step_by_check.len() < 2 {
        return false;
    }

    // Identify chains: `step_i.write_bb` is `step_{i+1}.check_bb` (with only check_{i+1}
    // instructions between `step_i.len_store_iid` and `step_{i+1}.branch_iid`).
    let mut next_of: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut has_prev: FxHashSet<BlockId> = FxHashSet::default();
    for (&bb, step) in &step_by_check {
        let wbb = step.write_bb;
        if wbb == bb {
            continue;
        }
        if let Some(next_step) = step_by_check.get(&wbb)
            && steps_compatible(step, next_step)
            && is_contiguous_between(func, wbb, step.len_store_iid, next_step.check_start)
        {
            next_of.insert(bb, wbb);
            has_prev.insert(wbb);
        }
    }
    if next_of.is_empty() {
        return false;
    }

    // Build maximal chains from chain heads (or break cycles safely).
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut chains: Vec<Vec<BlockId>> = Vec::new();
    let mut heads: Vec<BlockId> = next_of
        .keys()
        .copied()
        .filter(|b| !has_prev.contains(b))
        .collect();
    heads.sort_by_key(|b| b.raw());

    for head in heads {
        let mut cur = head;
        while !visited.contains(&cur) && next_of.contains_key(&cur) {
            let mut chain = vec![cur];
            visited.insert(cur);
            let mut total_bytes = step_by_check[&cur].bytes.len();
            while let Some(&nxt) = next_of.get(&cur) {
                if visited.contains(&nxt) {
                    break;
                }
                let nxt_len = step_by_check[&nxt].bytes.len();
                if total_bytes + nxt_len > MAX_COALESCED_BYTES {
                    break;
                }
                total_bytes += nxt_len;
                chain.push(nxt);
                visited.insert(nxt);
                cur = nxt;
            }
            if chain.len() >= 2 {
                chains.push(chain);
            }
            if let Some(&nxt) = next_of.get(&cur) {
                cur = nxt;
            } else {
                break;
            }
        }
    }
    if chains.is_empty() {
        return false;
    }

    // Apply profile edits in one pass, and only for chains actually rewritten.
    enum WeightEdit {
        Remove,
        Swap,
    }
    let mut edits = FxHashMap::default();
    let mut changed = false;
    for chain_bbs in chains {
        let chain: Vec<&AppendStep> = chain_bbs.iter().map(|b| &step_by_check[b]).collect();
        if !chain_values_contained(func, &chain) {
            continue;
        }
        if apply_coalesce_chain(func, &chain) {
            changed = true;
            if !func.branch_weights.is_empty() {
                // The fused check always takes the true edge to grow.
                if !chain[0].grow_on_true {
                    edits.insert(chain_bbs[0], WeightEdit::Swap);
                }
                for &bb in &chain_bbs[1..] {
                    edits.insert(bb, WeightEdit::Remove);
                }
            }
        }
    }

    if changed {
        func.branch_weights
            .retain_mut(|(bb, yes, no)| match edits.get(bb) {
                Some(WeightEdit::Remove) => false,
                Some(WeightEdit::Swap) => {
                    std::mem::swap(yes, no);
                    true
                }
                None => true,
            });
        func.recompute_cfg();
    }
    changed
}

fn peel_ptr_const_off(func: &Function, mut ptr: ValueId) -> (ValueId, u64) {
    let mut off = 0u64;
    for _ in 0..8 {
        let Some(meta) = func.value_meta(ptr) else {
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
            Opcode::PtrOffset if ops.len() >= 2 => {
                if let Some((c, _)) = const_int_of(func, ValueId::new(ops[1])) {
                    off = off.wrapping_add(c as u64);
                    ptr = ValueId::new(ops[0]);
                    continue;
                }
                break;
            }
            Opcode::Bitcast if !ops.is_empty() => {
                ptr = ValueId::new(ops[0]);
                continue;
            }
            _ => break,
        }
    }
    (ptr, off)
}

/// Decomposes a pointer as `base + idx + const_off` (allowing `PtrOffset` nesting in either order).
fn peel_ptr_base_idx_off(
    func: &Function,
    ptr: ValueId,
    expected_base: ValueId,
    expected_idx: ValueId,
) -> Option<u64> {
    let mut work = vec![ptr];
    let mut saw_base = false;
    let mut saw_idx = false;
    let mut const_off = 0u64;
    let mut steps = 0usize;
    while let Some(cur) = work.pop() {
        steps += 1;
        if steps > 12 {
            return None;
        }
        if cur == expected_base && !saw_base {
            saw_base = true;
            continue;
        }
        if cur == expected_idx && !saw_idx {
            saw_idx = true;
            continue;
        }
        if let Some((c, _)) = const_int_of(func, cur) {
            const_off = const_off.wrapping_add(c as u64);
            continue;
        }
        let meta = func.value_meta(cur)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::PtrOffset | Opcode::Add if ops.len() >= 2 => {
                work.push(ValueId::new(ops[0]));
                work.push(ValueId::new(ops[1]));
            }
            Opcode::Bitcast if !ops.is_empty() => {
                work.push(ValueId::new(ops[0]));
            }
            _ => return None,
        }
    }
    (saw_base && saw_idx).then_some(const_off)
}

fn vec_handle_of(func: &Function, v_val: ValueId) -> VecHandle {
    if let Some(meta) = func.value_meta(v_val)
        && !meta.flags.contains(ValueFlags::IS_PARAM)
        && let Some(inst) = func.insts.get(meta.def as usize)
        && inst.op == Opcode::Load
        && !inst.flags.contains(InstFlags::VOLATILE)
    {
        let ops = func.inst_raw_operands(inst);
        if !ops.is_empty() {
            let (outer, off) = peel_ptr_const_off(func, ValueId::new(ops[0]));
            return VecHandle::Indirect(outer, off);
        }
    }
    VecHandle::Direct(v_val)
}

fn match_field_load(func: &Function, val: ValueId, expected_vec: ValueId, ptr_bytes: u64) -> Option<u64> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.is_empty() {
        return None;
    }
    let (base, off) = peel_ptr_const_off(func, ValueId::new(ops[0]));
    if base == expected_vec && (off == 0 || off == ptr_bytes || off == ptr_bytes * 2) {
        Some(off)
    } else {
        None
    }
}

fn match_add_const(func: &Function, val: ValueId, expected_lhs: ValueId, expected_k: u64) -> bool {
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    (a == expected_lhs && const_int_of(func, b).is_some_and(|(c, _)| c as u64 == expected_k))
        || (b == expected_lhs && const_int_of(func, a).is_some_and(|(c, _)| c as u64 == expected_k))
}

fn extract_rodata_bytes(
    data_objects: &[wz_ir::DataObject],
    func: &Function,
    src: ValueId,
    len: usize,
) -> Option<Vec<u8>> {
    let (base, off) = peel_ptr_const_off(func, src);
    let meta = func.value_meta(base)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::AddrOfGlobal {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.is_empty() {
        return None;
    }
    let data = data_objects.get(ops[0] as usize)?;
    if data.writable
        || data.section != DataSection::Rodata
        || !matches!(
            data.linkage,
            Linkage::Internal | Linkage::Private | Linkage::External | Linkage::AvailableExternally
        )
    {
        return None;
    }
    let start = usize::try_from(off).ok()?;
    let end = start.checked_add(len)?;
    if end > data.bytes.len() {
        return None;
    }
    if data.relocs.iter().any(|r| {
        let rs = r.offset as usize;
        rs < end && rs.saturating_add(8) > start
    }) {
        return None;
    }
    Some(data.bytes[start..end].to_vec())
}

#[allow(clippy::too_many_arguments)]
fn match_append_step(
    func: &Function,
    data_objects: &[wz_ir::DataObject],
    reserve_callees: &FxHashSet<FuncId>,
    cfg_info: &CfgInfo,
    check_bb: BlockId,
    ptr_bytes: u64,
    ptr_int_ty: TypeId,
) -> Option<AppendStep> {
    let branch_iid = func.blocks[check_bb.index()].last_inst;
    if branch_iid.is_invalid() {
        return None;
    }
    let term = func.insts[branch_iid.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(tops[0]);
    let bt = BlockId::new(tops[1]);
    let bf = BlockId::new(tops[2]);
    if bt == bf || bt == check_bb || bf == check_bb {
        return None;
    }

    // Identify which successor is the single-pred cold `grow_bb` jumping to the other (`write_bb`).
    let (grow_bb, write_bb, grow_on_true) =
        if is_grow_diamond(func, reserve_callees, cfg_info, check_bb, bt, bf) {
            (bt, bf, true)
        } else if is_grow_diamond(func, reserve_callees, cfg_info, check_bb, bf, bt) {
            (bf, bt, false)
        } else {
            return None;
        };

    // `write_bb` must have exactly 2 preds (`check_bb`, `grow_bb`) and zero Phis.
    let wpreds = cfg_info.preds(write_bb);
    if wpreds.len() != 2 || !wpreds.contains(&check_bb) || !wpreds.contains(&grow_bb) {
        return None;
    }
    let wfirst = func.blocks[write_bb.index()].first_inst;
    if wfirst.is_invalid() || func.insts[wfirst.index()].op == Opcode::Phi {
        return None;
    }

    // Parse the `do_reserve_and_handle(v, len, k, extra...)` call inside `grow_bb`.
    let mut call_iid = InstId::INVALID;
    let mut reserve_callee = FuncId::INVALID;
    let mut v_val = ValueId::INVALID;
    let mut len_val = ValueId::INVALID;
    let mut step_k = 0usize;
    let mut extra_const_args = Vec::new();
    for iid in func.block_insts(grow_bb) {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::ConstInt | Opcode::ConstZero | Opcode::Jump => {}
            Opcode::Call => {
                if call_iid.is_valid() {
                    return None;
                }
                let cd = func.aux_calls.get(inst.aux as usize)?;
                let CallTarget::Direct(cid) = cd.target else {
                    return None;
                };
                if !reserve_callees.contains(&cid) {
                    return None;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return None;
                }
                let v = ValueId::new(ops[0]);
                let l = ValueId::new(ops[1]);
                let (k_u128, _) = const_int_of(func, ValueId::new(ops[2]))?;
                let k = usize::try_from(k_u128).ok()?;
                if k == 0 || k > MAX_STEP_BYTES {
                    return None;
                }
                for &raw in &ops[3..] {
                    let (ec, _) = const_int_of(func, ValueId::new(raw))?;
                    extra_const_args.push(ec);
                }
                call_iid = iid;
                reserve_callee = cid;
                v_val = v;
                len_val = l;
                step_k = k;
            }
            _ => return None,
        }
    }
    if call_iid.is_invalid() {
        return None;
    }

    // Verify `len_val` is `Load(v_val + len_off)` in `check_bb`.
    let len_off = match_field_load(func, len_val, v_val, ptr_bytes)?;
    let len_def_iid = InstId::new(func.value_meta(len_val)?.def);
    if func.inst_links[len_def_iid.index()].block != check_bb {
        return None;
    }
    let len_ty = func.value_type(len_val)?;
    if len_ty != ptr_int_ty {
        return None;
    }

    // Verify `cond` checks `cap == len` (when `step_k == 1`) or `cap - len < step_k`.
    let (cap_val, cap_off) = match_capacity_check(
        func,
        check_bb,
        cond,
        grow_on_true,
        v_val,
        len_val,
        step_k as u64,
        ptr_bytes,
    )?;
    if cap_off == len_off {
        return None;
    }

    // Determine `check_start`: earliest instruction in `check_bb` belonging to this check
    // (including the load of `v_val` if `v_val` was loaded in `check_bb`).
    let mut check_iids: FxHashSet<InstId> = FxHashSet::default();
    collect_same_block_deps(func, check_bb, branch_iid, &mut check_iids);
    let mut check_start = branch_iid;
    for iid in func.block_insts(check_bb) {
        if check_iids.contains(&iid) {
            check_start = iid;
            break;
        }
    }

    // Scan `write_bb` from `first_inst` up to `Store(v_val + len_off, len_val + step_k)`.
    let mut ptr_val = ValueId::INVALID;
    let mut ptr_off = u64::MAX;
    let mut buf: Vec<Option<u8>> = vec![None; step_k];
    let mut len_store_iid = InstId::INVALID;
    let mut new_len_val = ValueId::INVALID;

    for iid in func.block_insts(write_bb) {
        let inst = func.insts[iid.index()];
        if inst.flags.contains(InstFlags::VOLATILE) {
            return None;
        }
        match inst.op {
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset
            | Opcode::AddrOfGlobal
            | Opcode::AddrOfSlot
            | Opcode::Add
            | Opcode::Bitcast
            | Opcode::ZExt => {}
            Opcode::Load => {
                if ptr_val.is_valid() {
                    return None;
                }
                let off = match_field_load(func, inst.result, v_val, ptr_bytes)?;
                if off == cap_off || off == len_off || func.value_type(inst.result) != Some(TypeId::PTR) {
                    return None;
                }
                ptr_val = inst.result;
                ptr_off = off;
            }
            Opcode::Store => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    return None;
                }
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                let (dbase, doff) = peel_ptr_const_off(func, dst);
                if dbase == v_val && doff == len_off && match_add_const(func, val, len_val, step_k as u64) {
                    len_store_iid = iid;
                    new_len_val = val;
                    break;
                }
                if ptr_val.is_invalid() {
                    return None;
                }
                let rel_off = peel_ptr_base_idx_off(func, dst, ptr_val, len_val)? as usize;
                let (bits, width) = const_int_of(func, val)?;
                let sz = match width {
                    8 => 1,
                    16 => 2,
                    32 => 4,
                    64 => 8,
                    _ => return None,
                };
                if rel_off.checked_add(sz)? > step_k {
                    return None;
                }
                let le = (bits as u64).to_le_bytes();
                for j in 0..sz {
                    buf[rel_off + j] = Some(le[j]);
                }
            }
            Opcode::Memcpy => {
                if ptr_val.is_invalid() {
                    return None;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return None;
                }
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let (clen, _) = const_int_of(func, ValueId::new(ops[2]))?;
                let clen = usize::try_from(clen).ok()?;
                let rel_off = peel_ptr_base_idx_off(func, dst, ptr_val, len_val)? as usize;
                if rel_off.checked_add(clen)? > step_k {
                    return None;
                }
                let ro_bytes = extract_rodata_bytes(data_objects, func, src, clen)?;
                for (j, b) in ro_bytes.into_iter().enumerate() {
                    buf[rel_off + j] = Some(b);
                }
            }
            _ => return None,
        }
    }

    if len_store_iid.is_invalid() || ptr_val.is_invalid() || !buf.iter().all(Option::is_some) {
        return None;
    }
    let bytes: Vec<u8> = buf.into_iter().map(Option::unwrap).collect();
    let vec_handle = vec_handle_of(func, v_val);

    Some(AppendStep {
        grow_bb,
        grow_on_true,
        write_bb,
        check_start,
        branch_iid,
        call_iid,
        reserve_callee,
        extra_const_args,
        vec_handle,
        v_val,
        len_ty,
        cap_off,
        ptr_off,
        len_off,
        len_val,
        cap_val,
        ptr_val,
        new_len_val,
        len_store_iid,
        bytes,
    })
}

fn is_grow_diamond(
    func: &Function,
    reserve_callees: &FxHashSet<FuncId>,
    cfg_info: &CfgInfo,
    check_bb: BlockId,
    cand_grow: BlockId,
    cand_write: BlockId,
) -> bool {
    let gpreds = cfg_info.preds(cand_grow);
    if gpreds.len() != 1 || gpreds[0] != check_bb {
        return false;
    }
    let last = func.blocks[cand_grow.index()].last_inst;
    if last.is_invalid() {
        return false;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Jump {
        return false;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.is_empty() || BlockId::new(ops[0]) != cand_write {
        return false;
    }
    let mut saw_reserve = false;
    for iid in func.block_insts(cand_grow) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Call {
            let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                return false;
            };
            let CallTarget::Direct(cid) = cd.target else {
                return false;
            };
            if reserve_callees.contains(&cid) {
                saw_reserve = true;
            } else {
                return false;
            }
        }
    }
    saw_reserve
}

fn invert_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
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

#[allow(clippy::too_many_arguments)]
fn match_capacity_check(
    func: &Function,
    check_bb: BlockId,
    cond: ValueId,
    grow_on_true: bool,
    v_val: ValueId,
    len_val: ValueId,
    step_k: u64,
    ptr_bytes: u64,
) -> Option<(ValueId, u64)> {
    let cmeta = func.value_meta(cond)?;
    if cmeta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ciid = InstId::new(cmeta.def);
    if func.inst_links[ciid.index()].block != check_bb {
        return None;
    }
    let cinst = func.insts[ciid.index()];
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let mut pred = ICmpPred::from_u16(cinst.aux)?;
    if !grow_on_true {
        pred = invert_icmp_pred(pred);
    }
    let cops = func.inst_raw_operands(&cinst);
    if cops.len() < 2 {
        return None;
    }
    let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Case 1 (`step_k == 1`): `cap == len` or `len == cap`.
    if step_k == 1 && pred == ICmpPred::Eq {
        let cap_cand = if lhs == len_val {
            rhs
        } else if rhs == len_val {
            lhs
        } else {
            return None;
        };
        let cap_off = match_field_load(func, cap_cand, v_val, ptr_bytes)?;
        let cap_iid = InstId::new(func.value_meta(cap_cand)?.def);
        if func.inst_links[cap_iid.index()].block != check_bb {
            return None;
        }
        return Some((cap_cand, cap_off));
    }

    // Case 2: `(cap - len) < step_k` (or `(cap - len) <= step_k - 1`, or swapped operands).
    let (avail, need_k) = match pred {
        ICmpPred::Ult => {
            let (c, _) = const_int_of(func, rhs)?;
            (lhs, c as u64)
        }
        ICmpPred::Ule => {
            let (c, _) = const_int_of(func, rhs)?;
            (lhs, (c as u64).checked_add(1)?)
        }
        ICmpPred::Ugt => {
            let (c, _) = const_int_of(func, lhs)?;
            (rhs, c as u64)
        }
        ICmpPred::Uge => {
            let (c, _) = const_int_of(func, lhs)?;
            (rhs, (c as u64).checked_add(1)?)
        }
        _ => return None,
    };
    if need_k != step_k {
        return None;
    }
    let ameta = func.value_meta(avail)?;
    if ameta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let aiid = InstId::new(ameta.def);
    if func.inst_links[aiid.index()].block != check_bb {
        return None;
    }
    let ainst = func.insts[aiid.index()];
    if ainst.op != Opcode::Sub {
        return None;
    }
    let aops = func.inst_raw_operands(&ainst);
    if aops.len() < 2 || ValueId::new(aops[1]) != len_val {
        return None;
    }
    let cap_cand = ValueId::new(aops[0]);
    let cap_off = match_field_load(func, cap_cand, v_val, ptr_bytes)?;
    let cap_iid = InstId::new(func.value_meta(cap_cand)?.def);
    if func.inst_links[cap_iid.index()].block != check_bb {
        return None;
    }
    Some((cap_cand, cap_off))
}

fn collect_same_block_deps(func: &Function, bb: BlockId, root: InstId, out: &mut FxHashSet<InstId>) {
    let mut stack = vec![root];
    while let Some(iid) = stack.pop() {
        if !out.insert(iid) {
            continue;
        }
        let inst = func.insts[iid.index()];
        for_each_inst_value_use(func, &inst, |u| {
            if let Some(meta) = func.value_meta(u)
                && !meta.flags.contains(ValueFlags::IS_PARAM)
            {
                let def_iid = InstId::new(meta.def);
                if def_iid.index() < func.inst_links.len()
                    && func.inst_links[def_iid.index()].block == bb
                {
                    stack.push(def_iid);
                }
            }
        });
    }
}

fn steps_compatible(a: &AppendStep, b: &AppendStep) -> bool {
    a.reserve_callee == b.reserve_callee
        && a.extra_const_args == b.extra_const_args
        && a.len_ty == b.len_ty
        && a.cap_off == b.cap_off
        && a.ptr_off == b.ptr_off
        && a.len_off == b.len_off
        && a.vec_handle == b.vec_handle
}

/// Ensures there are no side-effecting instructions between `prev_len_store` and `next_check_start`
/// inside `bb` (every intervening instruction must be pure or part of `next_check`).
fn is_contiguous_between(
    func: &Function,
    _bb: BlockId,
    prev_len_store: InstId,
    next_check_start: InstId,
) -> bool {
    let mut cur = func.inst_links[prev_len_store.index()].next;
    while cur.is_valid() {
        if cur == next_check_start {
            return true;
        }
        let op = func.insts[cur.index()].op;
        if !matches!(
            op,
            Opcode::ConstInt | Opcode::ConstZero | Opcode::PtrOffset | Opcode::Bitcast
        ) {
            return false;
        }
        cur = func.inst_links[cur.index()].next;
    }
    false
}

/// Verifies no value defined in the removed instructions of `chain` escapes to any instruction
/// outside the chain (except `last.v_val`, `last.ptr_val`, `last.new_len_val`, which are remapped).
fn chain_values_contained(func: &Function, chain: &[&AppendStep]) -> bool {
    let first = chain[0];
    let last = *chain.last().unwrap();

    let mut removed_insts: FxHashSet<InstId> = FxHashSet::default();
    let mut removed_vals: FxHashSet<ValueId> = FxHashSet::default();

    // 1. In `first.write_bb`: everything except `first.ptr_val` (and its PtrOffset base) will be
    //    replaced/removed, EXCEPT keep `first.ptr_val`'s load!
    let ptr0_iid = InstId::new(func.value_meta(first.ptr_val).unwrap().def);
    let mut ptr0_deps = FxHashSet::default();
    collect_same_block_deps(func, first.write_bb, ptr0_iid, &mut ptr0_deps);
    for iid in func.block_insts(first.write_bb) {
        if !ptr0_deps.contains(&iid) {
            removed_insts.insert(iid);
            let res = func.insts[iid.index()].result;
            if res.is_valid() {
                removed_vals.insert(res);
            }
        }
    }

    // 2. All of `grow_1..grow_{m-1}` and `write_1..write_{m-2}`.
    for step in &chain[1..] {
        for iid in func.block_insts(step.grow_bb) {
            removed_insts.insert(iid);
            let res = func.insts[iid.index()].result;
            if res.is_valid() {
                removed_vals.insert(res);
            }
        }
    }
    for step in &chain[1..chain.len() - 1] {
        for iid in func.block_insts(step.write_bb) {
            removed_insts.insert(iid);
            let res = func.insts[iid.index()].result;
            if res.is_valid() {
                removed_vals.insert(res);
            }
        }
    }

    // 3. Prefix of `last.write_bb` up to and including `last.len_store_iid`.
    for iid in func.block_insts(last.write_bb) {
        removed_insts.insert(iid);
        let res = func.insts[iid.index()].result;
        if res.is_valid() {
            removed_vals.insert(res);
        }
        if iid == last.len_store_iid {
            break;
        }
    }

    // Remappable live-outs from the end of the chain.
    removed_vals.remove(&last.v_val);
    removed_vals.remove(&last.ptr_val);
    removed_vals.remove(&last.new_len_val);

    if removed_vals.is_empty() {
        return true;
    }

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            if removed_insts.contains(&iid) {
                continue;
            }
            let inst = func.insts[iid.index()];
            let mut escapes = false;
            for_each_inst_value_use(func, &inst, |u| {
                if removed_vals.contains(&u) {
                    escapes = true;
                }
            });
            if escapes {
                return false;
            }
        }
    }
    true
}

fn insert_const_int_before(func: &mut Function, before: InstId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_val_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
    flags: ValueFlags,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(words);
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, flags);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_void_inst(func: &mut Function, bb: BlockId, op: Opcode, words: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(words);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn emit_packed_const_stores(
    func: &mut Function,
    bb: BlockId,
    base_dst: ValueId,
    bytes: &[u8],
) {
    let total = bytes.len();
    let emit_store = |func: &mut Function, off: usize, sz: usize| {
        let dst = if off == 0 {
            base_dst
        } else {
            let co = append_const_int(func, bb, TypeId::I64, off as u128);
            append_val_inst(
                func,
                bb,
                Opcode::PtrOffset,
                TypeId::PTR,
                &[base_dst.raw(), co.raw()],
                0,
                ValueFlags::NONE,
            )
        };
        let (ty, val_bits): (TypeId, u128) = match sz {
            8 => (
                TypeId::I64,
                u128::from(u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())),
            ),
            4 => (
                TypeId::I32,
                u128::from(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())),
            ),
            2 => (
                TypeId::I16,
                u128::from(u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap())),
            ),
            1 => (TypeId::I8, u128::from(bytes[off])),
            _ => unreachable!(),
        };
        let cv = append_const_int(func, bb, ty, val_bits);
        append_void_inst(func, bb, Opcode::Store, &[dst.raw(), cv.raw(), 1]);
    };

    if total >= 8 {
        let mut off = 0usize;
        while off + 8 <= total {
            emit_store(func, off, 8);
            off += 8;
        }
        if off < total {
            // Single overlapping unaligned 8-byte store covering the tail.
            emit_store(func, total - 8, 8);
        }
    } else if total >= 4 {
        emit_store(func, 0, 4);
        if total > 4 {
            emit_store(func, total - 4, 4);
        }
    } else if total >= 2 {
        emit_store(func, 0, 2);
        if total > 2 {
            emit_store(func, 2, 1);
        }
    } else if total == 1 {
        emit_store(func, 0, 1);
    }
}

fn clear_dead_block(func: &mut Function, bb: BlockId) {
    let iids: Vec<InstId> = func.block_insts(bb).collect();
    for iid in iids {
        unlink_inst_clean(func, iid);
    }
    append_void_inst(func, bb, Opcode::Unreachable, &[]);
}

fn apply_coalesce_chain(func: &mut Function, chain: &[&AppendStep]) -> bool {
    let first = chain[0];
    let last = *chain.last().unwrap();

    let mut all_bytes = Vec::new();
    for step in chain {
        all_bytes.extend_from_slice(&step.bytes);
    }
    let total_n = all_bytes.len();
    debug_assert!((2..=MAX_COALESCED_BYTES).contains(&total_n));

    // 1. Update `first.check_bb` branch condition to `(cap0 - len0) < total_n`.
    let c_total_chk = insert_const_int_before(func, first.branch_iid, first.len_ty, total_n as u128);
    let (sub_os, sub_ol) = func.push_operands(&[first.cap_val.raw(), first.len_val.raw()]);
    let avail_est = func.insts.len() as u32;
    let avail_v = func.alloc_value(avail_est, first.len_ty, ValueFlags::NONE);
    let avail_iid = func.insert_inst_before(
        first.branch_iid,
        Inst {
            op: Opcode::Sub,
            flags: InstFlags::NONE,
            result: avail_v,
            ops_start: sub_os,
            ops_len: sub_ol,
            aux: 0,
        },
    );
    func.values[avail_v.index()].def = avail_iid.raw();

    let (cmp_os, cmp_ol) = func.push_operands(&[avail_v.raw(), c_total_chk.raw()]);
    let cmp_est = func.insts.len() as u32;
    let need_grow = func.alloc_value(cmp_est, TypeId::I1, ValueFlags::NONE);
    let cmp_iid = func.insert_inst_before(
        first.branch_iid,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: need_grow,
            ops_start: cmp_os,
            ops_len: cmp_ol,
            aux: ICmpPred::Ult as u16,
        },
    );
    func.values[need_grow.index()].def = cmp_iid.raw();

    let (br_os, br_ol) =
        func.push_operands(&[need_grow.raw(), first.grow_bb.raw(), first.write_bb.raw()]);
    let br_inst = &mut func.insts[first.branch_iid.index()];
    br_inst.ops_start = br_os;
    br_inst.ops_len = br_ol;

    // 2. Update `first.grow_bb` call's `additional` argument (`ops[2]`) to `total_n`.
    let c_total_grow = insert_const_int_before(func, first.call_iid, first.len_ty, total_n as u128);
    let mut call_ops = func.inst_raw_operands(&func.insts[first.call_iid.index()]).to_vec();
    call_ops[2] = c_total_grow.raw();
    let (cos, col) = func.push_operands(&call_ops);
    func.insts[first.call_iid.index()].ops_start = cos;
    func.insts[first.call_iid.index()].ops_len = col;

    // 3. Rebuild `first.write_bb`: keep only `ptr0` and its same-block deps, then emit
    //    the packed constant stores, `new_len = len0 + total_n`, `Store(len_off, new_len)`,
    //    and `Jump(last.write_bb)`.
    let ptr0_iid = InstId::new(func.value_meta(first.ptr_val).unwrap().def);
    let mut keep_in_w0 = FxHashSet::default();
    collect_same_block_deps(func, first.write_bb, ptr0_iid, &mut keep_in_w0);
    let w0_iids: Vec<InstId> = func.block_insts(first.write_bb).collect();
    for iid in w0_iids {
        if !keep_in_w0.contains(&iid) {
            unlink_inst_clean(func, iid);
        }
    }

    let base_dst = append_val_inst(
        func,
        first.write_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[first.ptr_val.raw(), first.len_val.raw()],
        0,
        ValueFlags::NONE,
    );
    emit_packed_const_stores(func, first.write_bb, base_dst, &all_bytes);

    let c_total_len = append_const_int(func, first.write_bb, first.len_ty, total_n as u128);
    let fused_new_len = append_val_inst(
        func,
        first.write_bb,
        Opcode::Add,
        first.len_ty,
        &[first.len_val.raw(), c_total_len.raw()],
        0,
        ValueFlags::NONE,
    );
    let len_ptr = if first.len_off == 0 {
        first.v_val
    } else {
        let co = append_const_int(func, first.write_bb, TypeId::I64, u128::from(first.len_off));
        append_val_inst(
            func,
            first.write_bb,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[first.v_val.raw(), co.raw()],
            0,
            ValueFlags::NONE,
        )
    };
    let len_align = if first.len_ty == TypeId::I32 { 4 } else { 8 };
    append_void_inst(
        func,
        first.write_bb,
        Opcode::Store,
        &[len_ptr.raw(), fused_new_len.raw(), len_align],
    );
    append_void_inst(func, first.write_bb, Opcode::Jump, &[last.write_bb.raw()]);

    // 4. Strip the prefix of `last.write_bb` up through `last.len_store_iid`, and clear
    //    now-unreachable intermediate blocks (`grow_1..grow_{m-1}`, `write_1..write_{m-2}`).
    let mut to_strip = Vec::new();
    for iid in func.block_insts(last.write_bb) {
        to_strip.push(iid);
        if iid == last.len_store_iid {
            break;
        }
    }
    for iid in to_strip {
        unlink_inst_clean(func, iid);
    }
    for step in &chain[1..] {
        clear_dead_block(func, step.grow_bb);
    }
    for step in &chain[1..chain.len() - 1] {
        clear_dead_block(func, step.write_bb);
    }

    // 5. Remap any surviving post-chain uses of `last.v_val`, `last.ptr_val`, `last.new_len_val`.
    if last.v_val != first.v_val {
        replace_all_uses_with(func, last.v_val, first.v_val);
    }
    if last.ptr_val != first.ptr_val {
        replace_all_uses_with(func, last.ptr_val, first.ptr_val);
    }
    if last.new_len_val != fused_new_len {
        replace_all_uses_with(func, last.new_len_val, fused_new_len);
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::{CfgSimplifyPass, DseAdcePass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        DataSection, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn coalesces_consecutive_const_vec_pushes_and_slices_bit_exact() {
        check_coalesced_appends(false);
    }

    #[test]
    fn preserves_cold_growth_weights_when_the_first_check_is_reversed() {
        check_coalesced_appends(true);
    }

    fn check_coalesced_appends(reverse_first: bool) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let grow_buf_data = mb.add_data("GROW_BUF", 8, DataSection::Bss, vec![0u8; 64]);
        // Defined WZIR reserve helper copying `len` bytes into GROW_BUF and raising cap to 64.
        let reserve_name =
            "_RNvNvMs5_5alloc7raw_vec11RawVecInner7reserve21do_reserve_and_handle";
        let reserve_fn = mb.declare_function(
            reserve_name,
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(reserve_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (vec_p, len, _add) = (fb.param(0), fb.param(1), fb.param(2));
            let c8 = fb.const_int(TypeId::I64, 8);
            let c64 = fb.const_int(TypeId::I64, 64);
            let ptr_p = fb.ptr_offset(vec_p, c8);
            let old_p = fb.load(ptr_p, TypeId::PTR, 8);
            let new_p = fb.addr_of_data(grow_buf_data);
            fb.memcpy(new_p, old_p, len, 1, false);
            fb.store(vec_p, c64, 8);
            fb.store(ptr_p, new_p, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let key_data = mb.add_data("AREA_ID", 1, DataSection::Rodata, b"areaId".to_vec());
        // (init_buf, init_cap, init_len, out_buf) -> final_len
        let fid = mb.declare_function(
            "emit_prefix",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (init_buf, init_cap, init_len, out_buf) =
                (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            let vec_slot = fb.create_slot(24, 8);
            let outer_slot = fb.create_slot(8, 8);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let vec_a = fb.addr_of_slot(vec_slot);
            let outer = fb.addr_of_slot(outer_slot);
            let c8_0 = fb.const_int(TypeId::I64, 8);
            let c16_0 = fb.const_int(TypeId::I64, 16);
            fb.store(vec_a, init_cap, 8);
            let vp8 = fb.ptr_offset(vec_a, c8_0);
            fb.store(vp8, init_buf, 8);
            let vp16 = fb.ptr_offset(vec_a, c16_0);
            fb.store(vp16, init_len, 8);
            fb.store(outer, vec_a, 8);

            enum Chunk {
                Byte(u8),
                Rodata(usize),
            }
            let chunks = [
                Chunk::Byte(b','),
                Chunk::Byte(b'{'),
                Chunk::Byte(b'"'),
                Chunk::Rodata(6),
                Chunk::Byte(b'"'),
                Chunk::Byte(b':'),
            ];

            let mut cur_bb = entry;
            let mut last_new_len = ValueId::INVALID;
            for ch in chunks {
                fb.switch_to_block(cur_bb);
                let v = fb.load(outer, TypeId::PTR, 8);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c16 = fb.const_int(TypeId::I64, 16);
                let len_p = fb.ptr_offset(v, c16);
                let len = fb.load(len_p, TypeId::I64, 8);
                let cap = fb.load(v, TypeId::I64, 8);
                let grow_bb = fb.create_block();
                let write_bb = fb.create_block();
                let k = match ch {
                    Chunk::Byte(_) => 1u64,
                    Chunk::Rodata(n) => n as u64,
                };
                let reversed = reverse_first && cur_bb == entry;
                let condition = if reversed {
                    fb.icmp(ICmpPred::Ne, cap, len)
                } else if k == 1 {
                    fb.icmp(ICmpPred::Eq, cap, len)
                } else {
                    let avail = fb.binop(Opcode::Sub, InstFlags::NONE, cap, len);
                    let ck = fb.const_int(TypeId::I64, u128::from(k));
                    fb.icmp(ICmpPred::Ult, avail, ck)
                };
                if reversed {
                    fb.branch(condition, write_bb, grow_bb);
                    fb.set_branch_weight(cur_bb, 2000, 1);
                } else {
                    fb.branch(condition, grow_bb, write_bb);
                    fb.set_branch_weight(cur_bb, 1, 2000);
                }

                fb.switch_to_block(grow_bb);
                let ck_g = fb.const_int(TypeId::I64, u128::from(k));
                let c1_g = fb.const_int(TypeId::I64, 1);
                fb.call(reserve_fn, &[v, len, ck_g, c1_g, c1_g], TypeId::VOID, None, None);
                fb.jump(write_bb);

                fb.switch_to_block(write_bb);
                let ptr_p = fb.ptr_offset(v, c8);
                let ptr = fb.load(ptr_p, TypeId::PTR, 8);
                let dst = fb.ptr_offset(ptr, len);
                match ch {
                    Chunk::Byte(b) => {
                        let cb = fb.const_int(TypeId::I8, u128::from(b));
                        fb.store(dst, cb, 1);
                    }
                    Chunk::Rodata(n) => {
                        let src = fb.addr_of_data(key_data);
                        let cn = fb.const_int(TypeId::I64, n as u128);
                        fb.memcpy(dst, src, cn, 1, false);
                    }
                }
                let ck_w = fb.const_int(TypeId::I64, u128::from(k));
                let nl = fb.binop(Opcode::Add, InstFlags::NONE, len, ck_w);
                fb.store(len_p, nl, 8);
                last_new_len = nl;
                cur_bb = write_bb;
            }
            fb.switch_to_block(cur_bb);
            let final_v = fb.load(outer, TypeId::PTR, 8);
            let c8_e = fb.const_int(TypeId::I64, 8);
            let final_ptr_p = fb.ptr_offset(final_v, c8_e);
            let final_ptr = fb.load(final_ptr_p, TypeId::PTR, 8);
            fb.memcpy(out_buf, final_ptr, last_new_len, 1, false);
            fb.ret(&[last_new_len]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut opt = orig.clone();
        let emit_idx = opt.functions.iter().position(|f| f.id == fid).unwrap();
        let mut f = opt.functions[emit_idx].clone();
        assert!(coalesce_const_vec_appends(&mut f, Some(&opt), &cfg));
        assert_eq!(f.branch_weights, [(BlockId::new(0), 1, 2000)]);
        opt.functions[emit_idx] = f;
        verify_module(&opt).unwrap();

        let mut clean = OptPipeline::empty(cfg);
        clean.add_function_pass(CfgSimplifyPass);
        clean.add_function_pass(DseAdcePass);
        clean.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        // Exactly ONE reserve call must remain instead of 6!
        let call_count = opt.functions[emit_idx]
            .insts
            .iter()
            .filter(|i| i.op == Opcode::Call)
            .count();
        assert_eq!(
            call_count, 1,
            "expected 6 appends to coalesce into 1 reserve call"
        );

        // Test both fast path (cap=32) and growth slow path (cap=0 and cap=4).
        for (init_cap, init_prefix) in [(32u64, b"AB".as_slice()), (0, b""), (4, b"XY")] {
            let run_one = |m: &Module| -> (u64, Vec<u8>) {
                let mut interp = Interpreter::new(m, InterpConfig::default());
                let mut init_buf = vec![0u8; init_cap.max(1) as usize];
                init_buf[..init_prefix.len()].copy_from_slice(init_prefix);
                let buf_p = interp.memory_mut().alloc_external(&init_buf, 8, true);
                let out_p = interp.memory_mut().alloc_external(&[0u8; 64], 8, true);

                let out = interp
                    .run(
                        fid,
                        &[
                            InterpValue::Ptr(buf_p),
                            InterpValue::i64(init_cap as i64),
                            InterpValue::i64(init_prefix.len() as i64),
                            InterpValue::Ptr(out_p),
                        ],
                    )
                    .unwrap();
                let ret_len = match out.status {
                    InterpStatus::Returned(vs) => match vs[0] {
                        InterpValue::Int { bits, .. } => bits as u64,
                        _ => panic!("expected int"),
                    },
                    other => panic!("unexpected: {other:?}"),
                };
                let all = interp.memory().read_alloc_bytes(out_p.alloc.unwrap()).unwrap();
                (ret_len, all[..ret_len as usize].to_vec())
            };
            let r_orig = run_one(&orig);
            let r_opt = run_one(&opt);
            assert_eq!(r_orig, r_opt, "mismatch for init_cap={init_cap}");
            let mut expected = init_prefix.to_vec();
            expected.extend_from_slice(b",{\"areaId\":");
            assert_eq!(r_opt.1, expected);
        }
    }
}
