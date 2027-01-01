//! Constant-memory forwarding, sub-width integer store-to-load forwarding, and
//! redundant same-value store elimination helpers for [`GvnPass`](super::gvn::GvnPass).

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::{AliasResult, EscapeKind, PtrDecomp};
use crate::passes::gvn::{MemConst, MemEntry, alias_cached};
use crate::passes::util::{
    const_int_of, insert_const_int_at_block_top, insert_const_int_before, mask_bits,
    replace_use_in_inst,
};

pub(crate) type KnownConstEntry = (BlockId, TypeId, u128);

/// Same-block `Memcpy(dst, src, len, align)` record for forwarding `Load(dst)` back to `src`.
#[derive(Clone, Copy)]
pub(super) struct SameBlockCopy {
    pub(super) dst: ValueId,
    pub(super) src: ValueId,
    pub(super) len: u64,
    pub(super) align: u32,
}

/// Inserts an integer constant or pointer `ConstZero` at the top of `bb` (after any `Phi`s).
pub(super) fn insert_const_or_null_at_block_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    c: u128,
) -> ValueId {
    if ty == TypeId::PTR && c == 0 {
        let next_id = func.insts.len() as u32;
        let v = func.alloc_value(next_id, TypeId::PTR, ValueFlags::CONST);
        let inst = Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: v,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        };
        let mut cur = func.blocks[bb.index()].first_inst;
        while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
            cur = func.inst_links[cur.index()].next;
        }
        let iid = if cur.is_valid() {
            func.insert_inst_before(cur, inst)
        } else {
            func.append_inst(bb, inst)
        };
        func.values[v.index()].def = iid.raw();
        return v;
    }
    insert_const_int_at_block_top(func, bb, ty, c)
}

#[inline]
fn is_null_ptr_const(func: &Function, v: ValueId) -> bool {
    func.value_type(v) == Some(TypeId::PTR)
        && func.value_meta(v).is_some_and(|m| {
            !m.flags.contains(ValueFlags::IS_PARAM)
                && func
                    .insts
                    .get(m.def as usize)
                    .is_some_and(|i| i.op == Opcode::ConstZero)
        })
}

/// Extracts `(ptr, TypeId::PTR, 0)` when a branch proves `ptr == null`.
pub(super) fn extract_ptr_null_eq_const(
    func: &Function,
    pred: ICmpPred,
    truth: bool,
    lhs: ValueId,
    rhs: ValueId,
    out: &mut Vec<(ValueId, TypeId, u128)>,
) {
    let eff_eq = (truth && pred == ICmpPred::Eq) || (!truth && pred == ICmpPred::Ne);
    if !eff_eq || out.len() >= 8 {
        return;
    }
    let key = if is_null_ptr_const(func, rhs) && !is_null_ptr_const(func, lhs) {
        Some(lhs)
    } else if is_null_ptr_const(func, lhs) && !is_null_ptr_const(func, rhs) {
        Some(rhs)
    } else {
        None
    };
    if let Some(k) = key
        && func.value_type(k) == Some(TypeId::PTR)
    {
        out.push((k, TypeId::PTR, 0));
    }
}

/// Rewrites `Load(dst)` back to `Load(src)` when a dominating same-block `Memcpy(dst, src, len)`
/// covers the load at offset 0 with compatible alignment and neither `dst` nor `src` was clobbered.
pub(super) fn try_rewrite_load_from_copy(
    func: &mut Function,
    decomp_cache: &FxHashMap<ValueId, PtrDecomp>,
    load_iid: InstId,
    load_ptr: ValueId,
    load_size: u64,
    load_align: u32,
    copies: &[SameBlockCopy],
) -> Option<ValueId> {
    if copies.is_empty() || load_size == 0 {
        return None;
    }
    let d_load = decomp_cache.get(&load_ptr);
    for c in copies.iter().rev() {
        if load_size > c.len || c.align < load_align {
            continue;
        }
        let same_base = load_ptr == c.dst
            || (d_load.is_some()
                && decomp_cache.get(&c.dst).is_some_and(|dc| {
                    let dl = d_load.unwrap();
                    dl.exact_terms
                        && dc.exact_terms
                        && dl.base == dc.base
                        && dl.terms == dc.terms
                        && dl.const_off == dc.const_off
                }));
        if same_base {
            let orig_ptr = ValueId::new(func.inst_raw_operands(&func.insts[load_iid.index()])[0]);
            replace_use_in_inst(func, load_iid, orig_ptr, c.src);
            return Some(c.src);
        }
    }
    None
}

/// Drops any tracked same-block copy whose `dst` or `src` may alias `[write_ptr, write_ptr + len)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn invalidate_copies_for_write(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    decomp_cache: &FxHashMap<ValueId, PtrDecomp>,
    copies: &mut Vec<SameBlockCopy>,
    write_ptr: ValueId,
    write_len: u64,
) {
    copies.retain(|c| {
        alias_cached(
            func, module, escapes, param_safe, decomp_cache,
            write_ptr, write_len, c.dst, c.len,
        ) == AliasResult::NoAlias
            && alias_cached(
                func, module, escapes, param_safe, decomp_cache,
                write_ptr, write_len, c.src, c.len,
            ) == AliasResult::NoAlias
    });
}

/// Extracts exact constant-byte metadata for a stored value `val` of byte width `size`.
pub(super) fn mem_const_of(func: &Function, val: ValueId, size: u64) -> Option<MemConst> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(MemConst::FillByte(0)),
        Opcode::ConstInt => {
            let sz = usize::try_from(size).ok()?;
            if sz == 0 || sz > 16 {
                return None;
            }
            let bits = meta.ty.int_bits()?;
            let ConstData::Int(raw) = *func.aux_consts.get(inst.ops_start as usize)? else {
                return None;
            };
            let masked = mask_bits(raw, bits);
            if masked == 0 {
                return Some(MemConst::FillByte(0));
            }
            if usize::from(bits) != sz * 8 {
                return None;
            }
            let le = masked.to_le_bytes();
            let first = le[0];
            if le[1..sz].iter().all(|&b| b == first) {
                Some(MemConst::FillByte(first))
            } else {
                Some(MemConst::Int {
                    bits: masked,
                    size: sz as u8,
                })
            }
        }
        _ => None,
    }
}

/// Forwards a load covered by a dominating constant store or `memset` entry in `mem_state`.
pub(super) fn try_forward_mem_const(
    func: &mut Function,
    decomp_cache: &FxHashMap<ValueId, PtrDecomp>,
    load_iid: InstId,
    load_ptr: ValueId,
    res_ty: TypeId,
    load_size: u64,
    mem_state: &[MemEntry],
) -> Option<ValueId> {
    if load_size == 0 {
        return None;
    }
    let d_load = decomp_cache.get(&load_ptr)?;
    for e in mem_state.iter().rev() {
        let Some(mc) = e.const_mem else {
            continue;
        };
        if e.size == 0 {
            continue;
        }
        let Some(d_store) = decomp_cache.get(&e.ptr) else {
            continue;
        };
        if d_load.base != d_store.base
            || !d_load.exact_terms
            || !d_store.exact_terms
            || d_load.terms != d_store.terms
        {
            continue;
        }
        let Some(rel_i128) = d_load.const_off.checked_sub(d_store.const_off) else {
            continue;
        };
        let Ok(rel) = u64::try_from(rel_i128) else {
            continue;
        };
        let Some(end) = rel.checked_add(load_size) else {
            continue;
        };
        if end > e.size {
            continue;
        }
        match mc {
            MemConst::FillByte(0) => {
                if res_ty.is_int() {
                    return Some(insert_const_int_before(func, load_iid, res_ty, 0));
                }
                if res_ty == TypeId::PTR || res_ty.is_float() {
                    let next_id = func.insts.len() as u32;
                    let v = func.alloc_value(next_id, res_ty, ValueFlags::NONE);
                    let iid = func.insert_inst_before(
                        load_iid,
                        Inst {
                            op: Opcode::ConstZero,
                            flags: InstFlags::NONE,
                            result: v,
                            ops_start: 0,
                            ops_len: 0,
                            aux: 0,
                        },
                    );
                    func.values[v.index()].def = iid.raw();
                    return Some(v);
                }
            }
            MemConst::FillByte(b) => {
                if load_size <= 16
                    && let Some(res_bits) = res_ty.int_bits()
                    && u64::from(res_bits) == load_size * 8
                {
                    let mut le = [0u8; 16];
                    for byte in &mut le[..load_size as usize] {
                        *byte = b;
                    }
                    let val = mask_bits(u128::from_le_bytes(le), res_bits);
                    return Some(insert_const_int_before(func, load_iid, res_ty, val));
                }
            }
            MemConst::Int { bits, size } => {
                if load_size <= 16
                    && end <= u64::from(size)
                    && let Some(res_bits) = res_ty.int_bits()
                    && u64::from(res_bits) == load_size * 8
                {
                    let src_le = bits.to_le_bytes();
                    let mut dst_le = [0u8; 16];
                    let r = rel as usize;
                    let sz = load_size as usize;
                    dst_le[..sz].copy_from_slice(&src_le[r..r + sz]);
                    let val = mask_bits(u128::from_le_bytes(dst_le), res_bits);
                    return Some(insert_const_int_before(func, load_iid, res_ty, val));
                }
            }
        }
    }
    None
}

/// Forwards a narrow byte-aligned integer `Load` covered by a wider dominating non-constant
/// integer `Store` on little-endian targets (e.g., Tokio `coop::poll_proceed()` storing a packed
/// `i16` into a stack slot and immediately loading byte `0` as `i8` to test the enum tag).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_forward_subwidth_int_load(
    func: &mut Function,
    decomp_cache: &FxHashMap<ValueId, PtrDecomp>,
    known_consts: &FxHashMap<ValueId, KnownConstEntry>,
    load_iid: InstId,
    load_ptr: ValueId,
    res_ty: TypeId,
    load_size: u64,
    mem_state: &[MemEntry],
) -> Option<ValueId> {
    if load_size == 0 || load_size > 8 {
        return None;
    }
    let res_bits = res_ty.int_bits()?;
    if u64::from(res_bits) != load_size * 8 {
        return None;
    }
    let d_load = decomp_cache.get(&load_ptr)?;
    if !d_load.exact_terms {
        return None;
    }
    for e in mem_state.iter().rev() {
        if !e.val.is_valid() || e.size <= load_size || e.size > 16 {
            continue;
        }
        let Some(store_bits) = e.ty.int_bits() else {
            continue;
        };
        if u64::from(store_bits) != e.size * 8 {
            continue;
        }
        let Some(d_store) = decomp_cache.get(&e.ptr) else {
            continue;
        };
        if !d_store.exact_terms
            || d_load.base != d_store.base
            || d_load.terms != d_store.terms
        {
            continue;
        }
        let Some(rel_i128) = d_load.const_off.checked_sub(d_store.const_off) else {
            continue;
        };
        let Ok(rel) = u64::try_from(rel_i128) else {
            continue;
        };
        let Some(end) = rel.checked_add(load_size) else {
            continue;
        };
        if end > e.size {
            continue;
        }

        // If dominating branch equality refined `e.val` to a constant, fold directly.
        if let Some(&(_, kty, kbits)) = known_consts.get(&e.val)
            && kty == e.ty
        {
            let src_le = mask_bits(kbits, store_bits).to_le_bytes();
            let mut dst_le = [0u8; 16];
            let r = rel as usize;
            let sz = load_size as usize;
            dst_le[..sz].copy_from_slice(&src_le[r..r + sz]);
            let val = mask_bits(u128::from_le_bytes(dst_le), res_bits);
            return Some(insert_const_int_before(func, load_iid, res_ty, val));
        }

        let mut src = e.val;
        if rel > 0 {
            let sh = insert_const_int_before(func, load_iid, e.ty, u128::from(rel * 8));
            let est = func.insts.len() as u32;
            let shifted = func.alloc_value(est, e.ty, ValueFlags::NONE);
            let (os, ol) = func.push_operands(&[src.raw(), sh.raw()]);
            let siid = func.insert_inst_before(
                load_iid,
                Inst {
                    op: Opcode::LShr,
                    flags: InstFlags::NONE,
                    result: shifted,
                    ops_start: os,
                    ops_len: ol,
                    aux: 0,
                },
            );
            func.values[shifted.index()].def = siid.raw();
            src = shifted;
        }

        let est = func.insts.len() as u32;
        let narrowed = func.alloc_value(est, res_ty, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[src.raw()]);
        let tiid = func.insert_inst_before(
            load_iid,
            Inst {
                op: Opcode::Trunc,
                flags: InstFlags::NONE,
                result: narrowed,
                ops_start: os,
                ops_len: ol,
                aux: 0,
            },
        );
        func.values[narrowed.index()].def = tiid.raw();
        return Some(narrowed);
    }
    None
}

/// Returns `true` when non-volatile `Store(ptr, val)` writes the exact bit pattern already
/// known to reside at `[ptr, ptr + size_u64)` in `mem_state` (via an identical SSA value,
/// matching `MemConst`, or dominating integer `known_consts` equality).
#[allow(clippy::too_many_arguments)]
pub(super) fn is_redundant_same_value_store(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    decomp_cache: &FxHashMap<ValueId, PtrDecomp>,
    known_consts: &FxHashMap<ValueId, KnownConstEntry>,
    ptr: ValueId,
    size_u64: u64,
    val_ty: TypeId,
    val: ValueId,
    val_const_mem: Option<MemConst>,
    mem_state: &[MemEntry],
) -> bool {
    if size_u64 == 0 || mem_state.is_empty() {
        return false;
    }
    let val_const_int = const_int_of(func, val);
    let d_ptr = decomp_cache.get(&ptr);
    for e in mem_state.iter().rev() {
        let exact_loc = e.size == size_u64
            && (e.ptr == ptr
                || alias_cached(
                    func,
                    module,
                    escapes,
                    param_safe,
                    decomp_cache,
                    ptr,
                    size_u64,
                    e.ptr,
                    e.size,
                ) == AliasResult::MustAlias);
        if exact_loc {
            if e.ty == val_ty && e.val.is_valid() && e.val == val {
                return true;
            }
            if e.const_mem.is_some() && e.const_mem == val_const_mem {
                return true;
            }
            if e.ty == val_ty
                && e.val.is_valid()
                && let Some((cv, wv)) = val_const_int
                && let Some(&(_, kty, kc)) = known_consts.get(&e.val)
                && kty == val_ty
                && mask_bits(kc, wv) == mask_bits(cv, wv)
            {
                return true;
            }
            // Most recent exact entry at this location holds a different/unknown value.
            return false;
        }
        // Covering uniform byte-fill (e.g., `memset(0)` followed by `store 0` of a sub-field).
        if let Some(MemConst::FillByte(vb)) = val_const_mem
            && e.const_mem == Some(MemConst::FillByte(vb))
            && e.size > size_u64
            && let (Some(dp), Some(de)) = (d_ptr, decomp_cache.get(&e.ptr))
            && dp.exact_terms
            && de.exact_terms
            && dp.base == de.base
            && dp.terms == de.terms
            && let Some(rel_i128) = dp.const_off.checked_sub(de.const_off)
            && let Ok(rel) = u64::try_from(rel_i128)
            && let Some(end) = rel.checked_add(size_u64)
            && end <= e.size
        {
            return true;
        }
    }
    false
}

/// Preserve only an adjacent pointer store/reload across a lifetime start.
/// A pointer loaded before the first materialization of the slot address
/// cannot refer to that local. Check the entire prefix on a unique path
/// from entry, even when the slot escapes or is reused later in the function.
pub(super) fn store_before_unrelated_start(
    func: &Function,
    cfg: &crate::analysis::CfgInfo,
    marker: InstId,
    entry: &MemEntry,
    d: &PtrDecomp,
) -> bool {
    use crate::analysis::alias::BaseObj;

    let link = &func.inst_links[marker.index()];
    if entry.ty != TypeId::PTR
        || link.prev.is_invalid()
        || link.prev != entry.iid
        || func.insts[link.prev.index()].op != Opcode::Store
        || func.insts[marker.index()].op != Opcode::LifetimeStart
        || link.next.is_invalid()
    {
        return false;
    }
    let reload = &func.insts[link.next.index()];
    if reload.op != Opcode::Load
        || reload.flags.contains(InstFlags::VOLATILE)
        || func.value_type(reload.result) != Some(entry.ty)
        || func.inst_raw_operands(reload).first() != Some(&entry.ptr.raw())
    {
        return false;
    }
    let Some((BaseObj::Value(base), _)) = d.exact_const_offset() else { return false };
    let Some(meta) = func.value_meta(base) else { return false };
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty != TypeId::PTR {
        return false;
    }
    let def = InstId::new(meta.def);
    if func.insts.get(def.index()).is_none_or(|i| i.op != Opcode::Load) {
        return false;
    }
    let slot = func.inst_raw_operands(&func.insts[marker.index()])[0];
    let mut bb = func.inst_links[def.index()].block;
    let mut cur = func.inst_links[def.index()].prev;
    for _ in 0..32 {
        if bb.is_invalid() {
            return false;
        }
        if cur.is_invalid() {
            if bb == BlockId::new(0) {
                return cfg.preds(bb).is_empty();
            }
            let &[pred] = cfg.preds(bb) else { return false };
            bb = pred;
            cur = func.blocks[bb.index()].last_inst;
            continue;
        }
        let inst = &func.insts[cur.index()];
        if matches!(inst.op, Opcode::InlineAsm | Opcode::InlineAsmBr)
            || (inst.op == Opcode::AddrOfSlot && func.inst_raw_operands(inst)[0] == slot)
        {
            return false;
        }
        cur = func.inst_links[cur.index()].prev;
    }
    false
}

#[cfg(test)]
mod tests {
    use crate::passes::gvn::GvnPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{ICmpPred, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn forwards_pointer_across_start_only_with_disjoint_origin() {
        for early_address in [false, true] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "slot_start",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::PTR],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let src = fb.param(0);
            let value = fb.param(1);
            let slot = fb.create_slot(16, 8);
            let entry = fb.create_block();
            let body = fb.create_block();
            fb.switch_to_block(entry);
            if early_address {
                let addr = fb.addr_of_slot(slot);
                fb.store(value, addr, 8);
            }
            fb.jump(body);
            fb.switch_to_block(body);
            let base = fb.load(src, TypeId::PTR, 8);
            let offset = fb.const_int(TypeId::I64, 8);
            let field = fb.ptr_offset(base, offset);
            fb.store(field, value, 8);
            fb.lifetime_start(slot);
            let result = fb.load(field, TypeId::PTR, 8);
            fb.ret(&[result]);
            fb.finish();

            let mut module = mb.finish();
            verify_module(&module).unwrap();
            let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut module, None).unwrap();
            verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            let ret = &f.insts[f.blocks[body.index()].last_inst.index()];
            let expected = if early_address { result } else { value };
            assert_eq!(f.inst_raw_operands(ret)[0], expected.raw());
            assert!(f.block_insts(body).any(|id| f.insts[id.index()].op == Opcode::Store));
        }
    }

    #[test]
    fn forwards_subwidth_int_load_from_nonconst_i16_store() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "subwidth_fwd",
            vec![TypeId::I16],
            vec![TypeId::I16],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let slot = fb.create_slot(2, 2);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p0 = fb.addr_of_slot(slot);
            fb.store(p0, x, 2);
            let lo = fb.load(p0, TypeId::I8, 1);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p1 = fb.ptr_offset(p0, c1);
            let hi = fb.load(p1, TypeId::I8, 1);
            let lo16 = fb.cast(Opcode::ZExt, lo, TypeId::I16);
            let hi16 = fb.cast(Opcode::ZExt, hi, TypeId::I16);
            let c8 = fb.const_int(TypeId::I16, 8);
            let hi_sh = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, hi16, c8);
            let res = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, lo16, hi_sh);
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(GvnPass);
        for v in [0u128, 0x0001, 0x0102, 0xABCD, 0xFFFF] {
            let after = crate::fuzz::diff_check_pipeline(
                &m,
                &pipe,
                fid,
                &[wz_ir::InterpValue::int(v, 16)],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let loads = f
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(bi, _)| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            assert_eq!(loads, 0, "both sub-width i8 loads must forward from i16 store");
        }
    }

    #[test]
    fn eliminates_redundant_branch_known_const_store_and_forwards_across_join() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "redundant_store_join",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let bb0 = fb.create_block();
            let bb_eq = fb.create_block();
            let bb_ne = fb.create_block();
            let bb_join = fb.create_block();
            fb.switch_to_block(bb0);
            let v0 = fb.load(p, TypeId::I64, 8);
            let c2 = fb.const_int(TypeId::I64, 2);
            let is2 = fb.icmp(ICmpPred::Eq, v0, c2);
            fb.branch(is2, bb_eq, bb_ne);

            fb.switch_to_block(bb_eq);
            // Redundant: `v0 == 2` along this edge, so storing `2` back to `p` is a no-op.
            fb.store(p, c2, 8);
            fb.jump(bb_join);

            fb.switch_to_block(bb_ne);
            fb.jump(bb_join);

            fb.switch_to_block(bb_join);
            let v1 = fb.load(p, TypeId::I64, 8);
            fb.ret(&[v1]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(GvnPass);
        let mut after = m.clone();
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        let stores = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        let loads = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(stores, 0, "redundant store of branch-known constant must be eliminated");
        assert_eq!(loads, 1, "post-join load must forward from entry load once store is eliminated");
    }

    #[test]
    fn propagates_branch_known_null_ptr_and_rewrites_same_block_memcpy_load() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ptr_null_and_memcpy_load",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let src = fb.param(1);
            let tmp = fb.create_slot(64, 8);
            let bb0 = fb.create_block();
            let bb_null = fb.create_block();
            let bb_nonnull = fb.create_block();
            fb.switch_to_block(bb0);
            let z = fb.const_zero(TypeId::PTR);
            let is_null = fb.icmp(ICmpPred::Eq, p, z);
            fb.branch(is_null, bb_null, bb_nonnull);

            fb.switch_to_block(bb_null);
            // `p` is known null here, so `PtrToInt(p)` must replace `p` with `ConstZero`.
            let p_int = fb.cast(Opcode::PtrToInt, p, TypeId::I64);
            fb.ret(&[p_int]);

            fb.switch_to_block(bb_nonnull);
            let tmp_p = fb.addr_of_slot(tmp);
            let c64 = fb.const_int(TypeId::I64, 64);
            fb.memcpy(tmp_p, src, c64, 8, false);
            let v = fb.load(tmp_p, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(GvnPass);
        let mut after = m.clone();
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        // Verify load in bb_nonnull now reads `src` (param 1), not `tmp_p`.
        let load_inst = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .find(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .expect("load remains");
        let load_ptr = wz_ir::ValueId::new(f.inst_raw_operands(&f.insts[load_inst.index()])[0]);
        assert_eq!(load_ptr, f.params[1], "load must be rewritten directly to memcpy src");
        // Verify PtrToInt in bb_null had `p` replaced with ConstZero (or folded to 0).
        let bb_null_p2i = f
            .block_insts(wz_ir::BlockId::new(1))
            .find(|&iid| f.insts[iid.index()].op == Opcode::PtrToInt);
        if let Some(p2i) = bb_null_p2i {
            let ops = f.inst_raw_operands(&f.insts[p2i.index()]);
            let arg = wz_ir::ValueId::new(ops[0]);
            assert_ne!(arg, f.params[0], "p must be replaced by ConstZero in bb_null");
            assert_eq!(
                f.insts[f.values[arg.index()].def as usize].op,
                Opcode::ConstZero,
                "replacement must be ConstZero"
            );
        } else {
            let ret = f.blocks[1].last_inst;
            let rv = wz_ir::ValueId::new(f.inst_raw_operands(&f.insts[ret.index()])[0]);
            assert_eq!(
                crate::passes::util::const_int_of(f, rv),
                Some((0, 64)),
                "PtrToInt(null) must fold to 0 if eliminated"
            );
        }
    }
}
