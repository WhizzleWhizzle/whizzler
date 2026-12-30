//! Aggregate `.rodata` Slice-Field Specialization (`const_slice_fields`).
//!
//! When a non-cold call passes `&local_slot` where dominating stores in the same block
//! populated an immutable `.rodata` slice `(AddrOfGlobal(rodata) + ro_off, ConstInt(len))`
//! (`1 <= len <= 64`) at constant field offsets `(off_ptr, off_len)` and the callee only reads
//! through `param[arg_idx]` (never mutating or escaping it), clones and specializes the callee
//! by substituting those constant `.rodata` pointer/length loads directly.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, DataId, DataSection, FuncId, Function, Inst, InstFlags,
    InstId, Linkage, Module, Opcode, SlotId, TypeId, ValueFlags, ValueId,
};

use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, replace_all_uses_with,
    resolve_rodata_ptr, sign_extend_bits,
};
use crate::pipeline::AnalysisCache;

const MAX_CALLEE_INSTS: usize = 450;
const MAX_CLONES_PER_CALLEE: usize = 8;
const MAX_TOTAL_CLONES: usize = 32;
const MAX_SLICE_LEN: u64 = 64;
const MAX_SCALAR_BYTES: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ConstSliceField {
    ptr_off: u64,
    len_off: u64,
    data_id: DataId,
    ro_off: usize,
    len: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ConstScalarField {
    off: u64,
    ty: TypeId,
    bits: u128,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct CloneKey {
    callee: FuncId,
    arg_idx: usize,
    fields: Vec<ConstSliceField>,
    scalars: Vec<ConstScalarField>,
}

enum ScalarSource {
    SlotBytes([Option<u8>; MAX_SCALAR_BYTES]),
    Rodata(DataId, usize),
}

fn scalar_width(ty: TypeId) -> Option<usize> {
    match ty { TypeId::I8 => Some(1), TypeId::I16 => Some(2), TypeId::I32 => Some(4), TypeId::I64 => Some(8), _ => None }
}

fn is_little_endian_target(module: &Module) -> bool {
    matches!(module.target.arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64 | wz_target::Arch::Wasm32)
}

fn read_scalar_from_source(module: &Module, src: &ScalarSource, off: u64, ty: TypeId) -> Option<u128> {
    let w = scalar_width(ty)?;
    let o = usize::try_from(off).ok()?;
    let mut bits = 0u128;
    match src {
        ScalarSource::SlotBytes(bytes) => {
            for (i, &b) in bytes.get(o..o.checked_add(w)?)?.iter().enumerate() {
                bits |= u128::from(b?) << (i * 8);
            }
        }
        ScalarSource::Rodata(did, ro_off) => {
            let start = ro_off.checked_add(o)?;
            if !is_immutable_plain_rodata(module, *did, start, w as u64) { return None; }
            for (i, &b) in module.data_object(*did)?.bytes.get(start..start + w)?.iter().enumerate() {
                bits |= u128::from(b) << (i * 8);
            }
        }
    }
    Some(bits)
}

fn slot_const_off(f: &Function, mut v: ValueId) -> Option<(SlotId, u64)> {
    let mut off = 0u64;
    for _ in 0..8 {
        let meta = f.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = f.insts.get(meta.def as usize)?;
        let ops = f.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot => return Some((SlotId::new(*ops.first()?), off)),
            Opcode::Bitcast if f.value_type(v) == Some(TypeId::PTR) => {
                v = ValueId::new(*ops.first()?);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (bits, w) = const_int_of(f, ValueId::new(ops[1]))?;
                let d = u64::try_from(sign_extend_bits(bits, w)).ok()?;
                off = off.checked_add(d)?;
                v = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

fn param_const_off(f: &Function, param: ValueId, mut v: ValueId) -> Option<u64> {
    let mut off = 0u64;
    for _ in 0..8 {
        if v == param {
            return Some(off);
        }
        let meta = f.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = f.insts.get(meta.def as usize)?;
        let ops = f.inst_raw_operands(inst);
        match inst.op {
            Opcode::Bitcast if f.value_type(v) == Some(TypeId::PTR) => {
                v = ValueId::new(*ops.first()?);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (bits, w) = const_int_of(f, ValueId::new(ops[1]))?;
                let d = u64::try_from(sign_extend_bits(bits, w)).ok()?;
                off = off.checked_add(d)?;
                v = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

fn is_immutable_plain_rodata(module: &Module, did: DataId, ro_off: usize, len: u64) -> bool {
    let Some(obj) = module.data_object(did) else {
        return false;
    };
    !obj.writable
        && obj.section == DataSection::Rodata
        && obj.relocs.is_empty()
        && !matches!(obj.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
        && (ro_off as u64).checked_add(len).is_some_and(|e| e <= obj.bytes.len() as u64)
}

/// Scans `bb` up to `call_iid` collecting constant `.rodata` pointer and integer stores to `slot`,
/// clearing tracked entries on any aliasing store/memset/memcpy/call before `call_iid`.
fn collect_const_slice_fields(
    module: &Module,
    caller: &Function,
    bb: BlockId,
    call_iid: InstId,
    slot: SlotId,
    base_off: u64,
) -> (Vec<ConstSliceField>, Option<[Option<u8>; MAX_SCALAR_BYTES]>) {
    let ptr_bytes = module.target.pointer_bytes() as u32;
    let win_end = base_off.saturating_add(MAX_SCALAR_BYTES as u64);
    let mut ptr_stores: FxHashMap<u64, (DataId, usize)> = FxHashMap::default();
    let mut len_stores: FxHashMap<u64, u64> = FxHashMap::default();
    let mut bytes = [None; MAX_SCALAR_BYTES];
    let fill_range = |bs: &mut [Option<u8>; MAX_SCALAR_BYTES], off: u64, len: u64, v: Option<u8>| {
        let end = off.saturating_add(len);
        if end > base_off && off < win_end {
            bs[off.saturating_sub(base_off) as usize..(end.min(win_end) - base_off) as usize].fill(v);
        }
    };

    for iid in caller.block_insts(bb) {
        if iid == call_iid {
            break;
        }
        let inst = caller.insts[iid.index()];
        let ops = caller.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Store if inst.flags == InstFlags::NONE && ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some((s, off)) = slot_const_off(caller, dst) {
                    if s == slot {
                        let val_ty = caller.value_type(val);
                        if let Some(sz) = val_ty.and_then(|t| t.byte_size(ptr_bytes)).map(u64::from) {
                            let end = off.saturating_add(sz);
                            ptr_stores.retain(|&k, _| base_off.saturating_add(k).saturating_add(u64::from(ptr_bytes)) <= off || base_off.saturating_add(k) >= end);
                            len_stores.retain(|&k, _| base_off.saturating_add(k).saturating_add(8) <= off || base_off.saturating_add(k) >= end);
                            fill_range(&mut bytes, off, sz, None);
                        } else {
                            ptr_stores.clear(); len_stores.clear(); bytes.fill(None);
                        }
                        if off >= base_off {
                            let rel = off - base_off;
                            if val_ty == Some(TypeId::PTR) && let Some((did, ro_off)) = resolve_rodata_ptr(caller, val) {
                                ptr_stores.insert(rel, (did, ro_off));
                            } else if let Some(ty) = val_ty && let Some(w) = scalar_width(ty) && let Some((bits, _)) = const_int_of(caller, val) {
                                if ty == TypeId::I64 && let Ok(v) = u64::try_from(bits) && (1..=MAX_SLICE_LEN).contains(&v) {
                                    len_stores.insert(rel, v);
                                }
                                if let Ok(r) = usize::try_from(rel) && let Some(dst_b) = r.checked_add(w).and_then(|e| bytes.get_mut(r..e)) {
                                    for (i, b) in dst_b.iter_mut().enumerate() { *b = Some(((bits >> (i * 8)) & 0xFF) as u8); }
                                }
                            }
                        }
                    }
                } else {
                    // Unknown store destination may alias `slot`.
                    ptr_stores.clear();
                    len_stores.clear();
                    bytes.fill(None);
                }
            }
            Opcode::Memset if inst.flags == InstFlags::NONE && ops.len() >= 3 => {
                if let Some((s, off)) = slot_const_off(caller, ValueId::new(ops[0])) {
                    if s != slot { continue; }
                    ptr_stores.clear(); len_stores.clear();
                    if let Some((b, _)) = const_int_of(caller, ValueId::new(ops[1]))
                        && let Some((l, _)) = const_int_of(caller, ValueId::new(ops[2]))
                        && let Ok(len) = u64::try_from(l)
                    {
                        fill_range(&mut bytes, off, len, Some((b & 0xFF) as u8));
                    } else { bytes.fill(None); }
                } else { ptr_stores.clear(); len_stores.clear(); bytes.fill(None); }
            }
            Opcode::Memcpy | Opcode::Memmove => {
                if let Some(&d_raw) = ops.first()
                    && let Some((s, _)) = slot_const_off(caller, ValueId::new(d_raw))
                    && s != slot
                {
                    continue;
                }
                ptr_stores.clear();
                len_stores.clear();
                bytes.fill(None);
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd if ops.first() == Some(&slot.raw()) => {
                ptr_stores.clear(); len_stores.clear(); bytes.fill(None);
            }
            Opcode::Store | Opcode::Memset | Opcode::Call | Opcode::Invoke | Opcode::IndirectCall
            | Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::AtomicStore | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg | Opcode::Fence | Opcode::VecMaskedStore | Opcode::SveOp | Opcode::VaStart => {
                ptr_stores.clear();
                len_stores.clear();
                bytes.fill(None);
            }
            _ => {}
        }
    }

    let mut out = Vec::new();
    for (&p_off, &(did, ro_off)) in &ptr_stores {
        for cand_len_off in [p_off.checked_add(8), p_off.checked_sub(8)].into_iter().flatten() {
            if let Some(&len) = len_stores.get(&cand_len_off)
                && is_immutable_plain_rodata(module, did, ro_off, len)
            {
                out.push(ConstSliceField {
                    ptr_off: p_off,
                    len_off: cand_len_off,
                    data_id: did,
                    ro_off,
                    len,
                });
                break;
            }
        }
    }
    out.sort_by_key(|f| (f.ptr_off, f.len_off));
    let slot_bytes = (is_little_endian_target(module) && bytes.iter().any(Option::is_some)).then_some(bytes);
    (out, slot_bytes)
}

fn any_scalar_feeds_useful_op(callee: &Function, seeds: &FxHashSet<ValueId>) -> bool {
    let mut tracked = seeds.clone();
    for _ in 0..2 {
        let mut added = false;
        for bi in 0..callee.blocks.len() {
            for iid in callee.block_insts(BlockId::from_usize(bi)) {
                let inst = callee.insts[iid.index()];
                if matches!(inst.op, Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::Bitcast)
                    && inst.result.is_valid()
                    && callee.inst_raw_operands(&inst).first().is_some_and(|&r| tracked.contains(&ValueId::new(r)))
                {
                    added |= tracked.insert(inst.result);
                }
            }
        }
        if !added { break; }
    }
    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let inst = callee.insts[iid.index()];
            if !matches!(
                inst.op,
                Opcode::Branch | Opcode::Switch | Opcode::ICmp | Opcode::Select
                    | Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Neg
                    | Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem
                    | Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow
                    | Opcode::AddCarry | Opcode::SubBorrow | Opcode::And | Opcode::Or
                    | Opcode::Xor | Opcode::Not | Opcode::Shl | Opcode::LShr | Opcode::AShr
                    | Opcode::Rotl | Opcode::Rotr | Opcode::Clz | Opcode::Ctz
                    | Opcode::Popcnt | Opcode::Bswap | Opcode::BitRev
            ) {
                continue;
            }
            let mut hit = false;
            for_each_inst_value_use(callee, &inst, |v| hit |= tracked.contains(&v));
            if hit { return true; }
        }
    }
    false
}

/// Verifies that `callee` is read-only with respect to `callee.params[arg_idx]` (never mutates or
/// escapes a derived pointer) AND actually loads at least one `(ptr_off, len_off)` pair.
fn callee_reads_fields_readonly(
    module: &Module,
    callee: &Function,
    arg_idx: usize,
    fields: &[ConstSliceField],
    scalar_src: Option<&ScalarSource>,
) -> (Vec<ConstSliceField>, Vec<ConstScalarField>) {
    if callee.blocks.is_empty()
        || callee.meta.cold
        || callee.meta.no_inline
        || callee.sig.variadic
        || matches!(
            callee.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
        || arg_idx >= callee.params.len()
        || callee.sig.params.get(arg_idx) != Some(&TypeId::PTR)
    {
        return (Vec::new(), Vec::new());
    }
    let param = callee.params[arg_idx];
    let mut live_count = 0usize;
    let mut derived: FxHashSet<ValueId> = FxHashSet::default();
    derived.insert(param);
    let mut ptr_loads: FxHashSet<u64> = FxHashSet::default();
    let mut len_loads: FxHashSet<u64> = FxHashSet::default();
    let mut scalar_loads: Vec<(ValueId, u64, TypeId)> = Vec::new();

    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            live_count += 1;
            if live_count > MAX_CALLEE_INSTS {
                return (Vec::new(), Vec::new());
            }
            let inst = callee.insts[iid.index()];
            if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                && inst.result.is_valid()
                && callee.value_type(inst.result) == Some(TypeId::PTR)
                && callee
                    .inst_raw_operands(&inst)
                    .first()
                    .is_some_and(|&r| derived.contains(&ValueId::new(r)))
            {
                derived.insert(inst.result);
            }
        }
    }

    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let inst = callee.insts[iid.index()];
            let mut uses_derived = false;
            for_each_inst_value_use(callee, &inst, |v| {
                if derived.contains(&v) {
                    uses_derived = true;
                }
            });
            if !uses_derived {
                continue;
            }
            let ops = callee.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast if derived.contains(&inst.result) => {}
                Opcode::Load if inst.flags == InstFlags::NONE && !ops.is_empty() => {
                    if let Some(off) = param_const_off(callee, param, ValueId::new(ops[0])) {
                        match callee.value_type(inst.result) {
                            Some(TypeId::PTR) => {
                                ptr_loads.insert(off);
                            }
                            Some(ty) if scalar_width(ty).is_some() => {
                                if ty == TypeId::I64 { len_loads.insert(off); }
                                scalar_loads.push((inst.result, off, ty));
                            }
                            _ => {}
                        }
                    }
                }
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ => return (Vec::new(), Vec::new()),
            }
        }
    }

    let matched_fields: Vec<ConstSliceField> = fields
        .iter()
        .copied()
        .filter(|f| ptr_loads.contains(&f.ptr_off) && len_loads.contains(&f.len_off))
        .collect();
    let mut matched_scalars = Vec::new();
    if let Some(src) = scalar_src && !scalar_loads.is_empty() {
        let mut load_vals: FxHashSet<ValueId> = FxHashSet::default();
        let mut scalar_map: FxHashMap<(u64, TypeId), u128> = FxHashMap::default();
        for &(val, off, ty) in &scalar_loads {
            if ty == TypeId::I64 && matched_fields.iter().any(|f| f.len_off == off) { continue; }
            if let Some(bits) = read_scalar_from_source(module, src, off, ty) {
                load_vals.insert(val);
                scalar_map.insert((off, ty), bits);
            }
        }
        if !load_vals.is_empty() && any_scalar_feeds_useful_op(callee, &load_vals) {
            matched_scalars = scalar_map.into_iter().map(|((off, ty), bits)| ConstScalarField { off, ty, bits }).collect();
            matched_scalars.sort_by_key(|s| (s.off, s.ty.raw()));
        }
    }
    (matched_fields, matched_scalars)
}

fn materialize_slice_fields(f: &mut Function, arg_idx: usize, fields: &[ConstSliceField], scalars: &[ConstScalarField]) {
    let param = f.params[arg_idx];
    let mut ptr_map: FxHashMap<u64, (DataId, usize)> = FxHashMap::default();
    let mut scalar_map: FxHashMap<(u64, TypeId), u128> = FxHashMap::default();
    for field in fields {
        ptr_map.insert(field.ptr_off, (field.data_id, field.ro_off));
        scalar_map.insert((field.len_off, TypeId::I64), u128::from(field.len));
    }
    for s in scalars {
        scalar_map.insert((s.off, s.ty), s.bits);
    }
    #[allow(clippy::type_complexity)]
    let mut to_replace: Vec<(InstId, ValueId, Result<(DataId, usize), (TypeId, u128)>)> = Vec::new();
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let inst = f.insts[iid.index()];
            if inst.op != Opcode::Load || inst.flags != InstFlags::NONE {
                continue;
            }
            let Some(&p_raw) = f.inst_raw_operands(&inst).first() else {
                continue;
            };
            let Some(off) = param_const_off(f, param, ValueId::new(p_raw)) else {
                continue;
            };
            let Some(ty) = f.value_type(inst.result) else { continue };
            if ty == TypeId::PTR && let Some(&target) = ptr_map.get(&off) {
                to_replace.push((iid, inst.result, Ok(target)));
            } else if let Some(&bits) = scalar_map.get(&(off, ty)) {
                to_replace.push((iid, inst.result, Err((ty, bits))));
            }
        }
    }
    for (iid, old_v, spec) in to_replace {
        let new_v = match spec {
            Ok((did, ro_off)) => {
                let (os, ol) = f.push_operands(&[did.raw()]);
                let next_iid = f.insts.len() as u32;
                let base_v = f.alloc_value(next_iid, TypeId::PTR, ValueFlags::NON_NULL);
                let g_iid = f.insert_inst_before(
                    iid,
                    Inst {
                        op: Opcode::AddrOfGlobal,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: os,
                        ops_len: ol,
                        result: base_v,
                    },
                );
                f.values[base_v.index()].def = g_iid.raw();
                if ro_off == 0 {
                    base_v
                } else {
                    let off_v =
                        crate::passes::util::insert_const_int_before(f, iid, TypeId::I64, ro_off as u128);
                    let (pos, pol) = f.push_operands(&[base_v.raw(), off_v.raw()]);
                    let pid = f.insts.len() as u32;
                    let pv = f.alloc_value(pid, TypeId::PTR, ValueFlags::NONE);
                    let p_iid = f.insert_inst_before(
                        iid,
                        Inst {
                            op: Opcode::PtrOffset,
                            flags: InstFlags::NONE,
                            aux: 0,
                            ops_start: pos,
                            ops_len: pol,
                            result: pv,
                        },
                    );
                    f.values[pv.index()].def = p_iid.raw();
                    pv
                }
            }
            Err((ty, bits)) => insert_const_int_before(f, iid, ty, bits),
        };
        replace_all_uses_with(f, old_v, new_v);
    }
}

/// Clones & specializes callees taking a read-only local struct pointer with constant `.rodata`
/// slice fields. Returns mutated caller `FuncId`s.
pub(super) fn specialize_const_slice_fields(
    module: &mut Module,
    analyses: &mut AnalysisCache,
) -> Vec<FuncId> {
    let caller_ids: Vec<FuncId> = module.functions.iter().map(|f| f.id).collect();
    let mut sites: Vec<(FuncId, InstId, CloneKey)> = Vec::new();

    for &caller_id in &caller_ids {
        let Some(caller) = module.defined_func(caller_id) else { continue };
        if caller.blocks.is_empty() || caller.aux_calls.is_empty() {
            continue;
        }
        for bi in 0..caller.blocks.len() {
            if caller.blocks[bi].cold {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            for iid in caller.block_insts(bb) {
                let inst = caller.insts[iid.index()];
                if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                    continue;
                }
                let Some(cd) = caller.aux_calls.get(inst.aux as usize) else { continue };
                let CallTarget::Direct(callee_id) = cd.target else { continue };
                if callee_id == caller_id || cd.funclet.is_some() {
                    continue;
                }
                let Some(callee) = module.defined_func(callee_id) else { continue };
                let ops = caller.inst_raw_operands(&inst);
                let args = if inst.op == Opcode::Invoke { &ops[2..] } else { ops };
                if args.len() != callee.params.len() {
                    continue;
                }
                for (arg_idx, &raw_arg) in args.iter().enumerate() {
                    let arg_v = ValueId::new(raw_arg);
                    if caller.value_type(arg_v) != Some(TypeId::PTR) {
                        continue;
                    }
                    let (fields, scalar_src) = if let Some((slot, base_off)) = slot_const_off(caller, arg_v) {
                        let (f, b) = collect_const_slice_fields(module, caller, bb, iid, slot, base_off);
                        (f, b.map(ScalarSource::SlotBytes))
                    } else if is_little_endian_target(module)
                        && let Some((did, ro_off)) = resolve_rodata_ptr(caller, arg_v)
                        && is_immutable_plain_rodata(module, did, ro_off, 1)
                    {
                        (Vec::new(), Some(ScalarSource::Rodata(did, ro_off)))
                    } else {
                        continue;
                    };
                    if fields.is_empty() && scalar_src.is_none() {
                        continue;
                    }
                    let (matched_fields, matched_scalars) =
                        callee_reads_fields_readonly(module, callee, arg_idx, &fields, scalar_src.as_ref());
                    if !matched_fields.is_empty() || !matched_scalars.is_empty() {
                        sites.push((
                            caller_id,
                            iid,
                            CloneKey { callee: callee_id, arg_idx, fields: matched_fields, scalars: matched_scalars },
                        ));
                        break;
                    }
                }
            }
        }
    }

    if sites.is_empty() {
        return Vec::new();
    }

    let mut used_names: FxHashSet<String> = module.functions.iter().map(|f| f.name.clone()).collect();
    let mut clone_map: FxHashMap<CloneKey, FuncId> = FxHashMap::default();
    let mut per_callee: FxHashMap<FuncId, usize> = FxHashMap::default();
    let mut total = 0usize;
    let mut seq = 0usize;
    let mut mutated = FxHashSet::default();

    for (caller_id, iid, key) in sites {
        let target_fid = if let Some(&existing) = clone_map.get(&key) {
            existing
        } else {
            let cnt = per_callee.entry(key.callee).or_insert(0);
            if *cnt >= MAX_CLONES_PER_CALLEE || total >= MAX_TOTAL_CLONES {
                continue;
            }
            let Some(orig) = module.defined_func(key.callee) else { continue };
            let mut cloned = orig.clone();
            let base = cloned.name.clone();
            let mut fresh = format!("{base}.__wz_csf_{seq}");
            seq += 1;
            while !used_names.insert(fresh.clone()) {
                fresh = format!("{base}.__wz_csf_{seq}");
                seq += 1;
            }
            cloned.name = fresh.clone();
            cloned.meta.linkage = Linkage::Internal;
            cloned.meta.address_significant = false;
            materialize_slice_fields(&mut cloned, key.arg_idx, &key.fields, &key.scalars);
            let new_fid = module.define_function(fresh, cloned.sig.clone(), Some(cloned.meta.clone()));
            cloned.id = new_fid;
            *module.defined_func_mut(new_fid).unwrap() = cloned;
            analyses.copy_effect_summary(key.callee, new_fid);
            *cnt += 1;
            total += 1;
            clone_map.insert(key, new_fid);
            new_fid
        };
        if let Some(caller) = module.defined_func_mut(caller_id)
            && caller.aux_calls.len() < u16::MAX as usize
        {
            let inst = &mut caller.insts[iid.index()];
            let mut cd = caller.aux_calls[inst.aux as usize].clone();
            cd.target = CallTarget::Direct(target_fid);
            inst.aux = caller.aux_calls.len() as u16;
            caller.aux_calls.push(cd);
            mutated.insert(caller_id);
        }
    }
    mutated.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::{ConstSpecializePass, DseAdcePass, InstCombinePass, SccpPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{CallingConv, ICmpPred, InterpConfig, InterpStatus, Interpreter, ModuleBuilder, TargetSpec, verify_module};
    use wz_target::OptLevel;

    #[test]
    fn specializes_readonly_struct_rodata_slice_and_rejects_mutating() {
        for mutates in [false, true] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let fmt_bytes = b"%Y-%m-%d";
            let fmt_ro = mb.add_data("fmt_str", 1, DataSection::Rodata, fmt_bytes.to_vec());
            let callee = mb.declare_function("read_fmt_len_and_first", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(callee);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let p = fb.param(0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c16 = fb.const_int(TypeId::I64, 16);
                let p_ptr = fb.ptr_offset(p, c8);
                let p_len = fb.ptr_offset(p, c16);
                if mutates {
                    let z = fb.const_int(TypeId::I64, 0);
                    fb.store(p_len, z, 8);
                }
                let sp = fb.load(p_ptr, TypeId::PTR, 8);
                let sl = fb.load(p_len, TypeId::I64, 8);
                let b0 = fb.load(sp, TypeId::I8, 1);
                let b0e = fb.cast(Opcode::ZExt, b0, TypeId::I64);
                let sum = fb.add(sl, b0e);
                fb.ret(&[sum]);
                fb.finish();
            }
            let caller = mb.declare_function("driver", vec![], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(caller);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let slot = fb.create_slot(24, 8);
                let base = fb.addr_of_slot(slot);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c16 = fb.const_int(TypeId::I64, 16);
                let p_ptr = fb.ptr_offset(base, c8);
                let p_len = fb.ptr_offset(base, c16);
                let ro = fb.addr_of_data(fmt_ro);
                let n = fb.const_int(TypeId::I64, fmt_bytes.len() as u128);
                fb.store(p_ptr, ro, 8);
                fb.store(p_len, n, 8);
                let r = fb.call(callee, &[base], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let orig = m.clone();

            let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            pipe.add_module_pass(ConstSpecializePass);
            pipe.add_function_pass(InstCombinePass);
            pipe.add_function_pass(SccpPass);
            pipe.add_function_pass(DseAdcePass);
            pipe.run_module(&mut m, None).unwrap();
            verify_module(&m).unwrap();

            let has_clone = m.functions.iter().any(|f| f.name.contains(".__wz_csf_"));
            assert_eq!(has_clone, !mutates, "mutates={mutates}");

            let mut v0 = Interpreter::new(&orig, InterpConfig::default());
            let mut v1 = Interpreter::new(&m, InterpConfig::default());
            let InterpStatus::Returned(r0) = v0.run(caller, &[]).unwrap().status else { panic!() };
            let InterpStatus::Returned(r1) = v1.run(caller, &[]).unwrap().status else { panic!() };
            assert_eq!(r0[0].as_u64(), r1[0].as_u64());
        }
    }

    #[test]
    fn specializes_const_scalar_small_struct_rodata_and_stack() {
        for use_rodata in [true, false] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let hdr_ro = mb.add_data("hdr", 4, DataSection::Rodata, vec![2, 0, 0x2B, 0x01, 0, 0, 0, 0]);
            let callee = mb.declare_function("hash_hdr", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(callee);
                let (bb0, bb_std, bb_oth) = (fb.create_block(), fb.create_block(), fb.create_block());
                fb.switch_to_block(bb0);
                let p = fb.param(0);
                let (tag, c0) = (fb.load(p, TypeId::I8, 1), fb.const_int(TypeId::I8, 0));
                let is_std = fb.icmp(ICmpPred::Ne, tag, c0);
                fb.branch(is_std, bb_std, bb_oth);
                fb.switch_to_block(bb_std);
                let (c2, c4) = (fb.const_int(TypeId::I64, 2), fb.const_int(TypeId::I64, 4));
                let (p_id, p_fl) = (fb.ptr_offset(p, c2), fb.ptr_offset(p, c4));
                let (id, fl) = (fb.load(p_id, TypeId::I16, 2), fb.load(p_fl, TypeId::I32, 4));
                let (id64, fl64) = (fb.cast(Opcode::ZExt, id, TypeId::I64), fb.cast(Opcode::ZExt, fl, TypeId::I64));
                let sum = fb.add(id64, fl64);
                let k = fb.const_int(TypeId::I64, 31);
                let h = fb.mul(sum, k);
                fb.ret(&[h]);
                fb.switch_to_block(bb_oth);
                let fbv = fb.const_int(TypeId::I64, 7);
                fb.ret(&[fbv]);
                fb.finish();
            }
            let caller = mb.declare_function("driver", vec![], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(caller);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let ptr = if use_rodata {
                    fb.addr_of_data(hdr_ro)
                } else {
                    let slot = fb.create_slot(8, 4);
                    let base = fb.addr_of_slot(slot);
                    let (z8, n8) = (fb.const_int(TypeId::I8, 0), fb.const_int(TypeId::I64, 8));
                    fb.memset(base, z8, n8, 4, false);
                    let (t, c2, id) = (fb.const_int(TypeId::I8, 2), fb.const_int(TypeId::I64, 2), fb.const_int(TypeId::I16, 0x012B));
                    fb.store(base, t, 1);
                    let p_id = fb.ptr_offset(base, c2);
                    fb.store(p_id, id, 2);
                    base
                };
                let r = fb.call(callee, &[ptr], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let orig = m.clone();
            let mut p1 = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            p1.add_module_pass(ConstSpecializePass);
            p1.run_module(&mut m, None).unwrap();
            verify_module(&m).unwrap();
            let clone = m.functions.iter().find(|f| f.name.contains(".__wz_csf_")).expect("clone");
            let consts: Vec<_> = (0..clone.blocks.len()).flat_map(|bi| clone.block_insts(BlockId::from_usize(bi))).filter_map(|iid| {
                let i = clone.insts[iid.index()];
                if i.op == Opcode::ConstInt { const_int_of(clone, i.result) } else { None }
            }).collect();
            assert!(consts.contains(&(2, 8)) && consts.contains(&(0x012B, 16)), "use_rodata={use_rodata}");
            let mut p2 = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
            p2.add_function_pass(InstCombinePass);
            p2.add_function_pass(SccpPass);
            p2.add_function_pass(DseAdcePass);
            p2.run_module(&mut m, None).unwrap();
            verify_module(&m).unwrap();
            let clone = m.functions.iter().find(|f| f.name.contains(".__wz_csf_")).unwrap();
            assert!((0..clone.blocks.len()).all(|bi| clone.block_insts(BlockId::from_usize(bi)).all(|i| clone.insts[i.index()].op != Opcode::Load)));
            let (mut v0, mut v1) = (Interpreter::new(&orig, InterpConfig::default()), Interpreter::new(&m, InterpConfig::default()));
            let InterpStatus::Returned(r0) = v0.run(caller, &[]).unwrap().status else { panic!() };
            let InterpStatus::Returned(r1) = v1.run(caller, &[]).unwrap().status else { panic!() };
            assert_eq!(r0[0].as_u64(), Some(299 * 31));
            assert_eq!(r0[0].as_u64(), r1[0].as_u64());
        }
    }
}
