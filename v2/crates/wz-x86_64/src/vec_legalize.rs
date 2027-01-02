//! Clean-room pre-isel wide-vector IR legalization pass for `wz-x86_64`.
//!
//! Splits illegal wide SIMD vectors (`V512` without AVX-512F, `V256` without AVX,
//! or integer / AVX2-only `V256` operations without AVX2) into pairs of half-width
//! vectors (`V512 -> 2x V256`, `V256 -> 2x V128`, recursively `V512 -> 4x V128`)
//! while preserving SSA validity, CFG structure, terminators, and debug metadata.
//!
//! Zero `unsafe` code.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, LaneType,
    Opcode, ShuffleMask, TypeId, ValueFlags, ValueId, VecWidth as IrVecWidth,
};
use wz_target::X86_64Features;

use crate::CodegenError;
use crate::cfg::ir_succs;

#[path = "vec_legalize_ext.rs"]
mod vec_legalize_ext;

/// Returns `true` if `func` contains any wide vector type/op that is illegal under `features`
/// and must be split before SEH outlining / instruction selection, or any `f16` scalar/vector
/// type that requires IEEE-754 software bit-lowering on x86-64.
pub fn needs_legalization(func: &Function, features: X86_64Features) -> bool {
    needs_split_v512(func, features)
        || needs_split_v256(func, features)
        || needs_f16_legalization(func)
        || vec_legalize_ext::needs_ext_legalization(func, features)
}

/// Legalizes illegal `V512` and `V256` vector types/ops (and `f16` scalar/vector types)
/// in `func` into narrower legal x86-64 operations.
///
/// - If `!features.supports_avx512()` and `func` uses `V512`: splits `V512 -> 2x V256`.
/// - If `!features.supports_avx()` (or `!features.supports_avx2()` with integer/AVX2-only `V256`):
///   splits `V256 -> 2x V128`.
/// - If `func` uses `F16` or `V*_F16`: lowers storage to `I16` / `V*_I16` and expands
///   scalar `FPExt`/`FPTrunc` with exact single-rounded IEEE-754 conversions.
///
/// Running these stages in order automatically lowers `V512 -> 4x V128` on baseline SSE2.
pub fn legalize_wide_vectors(
    func: &mut Function,
    features: X86_64Features,
) -> Result<(), CodegenError> {
    vec_legalize_ext::pre_split_legalize(func)?;
    if needs_split_v512(func, features) {
        split_vec_width(func, IrVecWidth::V512, IrVecWidth::V256)?;
    }
    if needs_split_v256(func, features) {
        split_vec_width(func, IrVecWidth::V256, IrVecWidth::V128)?;
    }
    if needs_f16_legalization(func) {
        legalize_f16(func)?;
    }
    vec_legalize_ext::post_split_legalize(func, features)?;
    Ok(())
}

fn has_width(ty: TypeId, width: IrVecWidth) -> bool {
    ty.vec_info().is_some_and(|(w, _, _)| w == width)
}

fn halve_vec_type(ty: TypeId, wide: IrVecWidth, half: IrVecWidth) -> Option<TypeId> {
    let (w, lane, _) = ty.vec_info()?;
    if w == wide {
        Some(TypeId::vec(half, lane))
    } else {
        None
    }
}

fn is_f16_ty(ty: TypeId) -> bool {
    ty.vec_info()
        .is_some_and(|(_, lane, _)| lane == LaneType::F16)
}

fn f16_storage_ty(ty: TypeId) -> TypeId {
    if let Some((w, LaneType::F16, _)) = ty.vec_info() {
        TypeId::vec(w, LaneType::I16)
    } else {
        ty
    }
}

fn needs_f16_legalization(func: &Function) -> bool {
    if func.sig.params.iter().any(|&t| is_f16_ty(t))
        || func.sig.returns.iter().any(|&t| is_f16_ty(t))
        || func
            .params
            .iter()
            .any(|&p| func.value_type(p).is_some_and(is_f16_ty))
    {
        return true;
    }
    let (rpo, _) = compute_reachable_rpo(func);
    for bb in rpo {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() && func.value_type(inst.result).is_some_and(is_f16_ty) {
                return true;
            }
            if iter_value_uses(func, &inst)
                .into_iter()
                .any(|(_, v)| func.value_type(v).is_some_and(is_f16_ty))
            {
                return true;
            }
        }
    }
    false
}

fn overwrite_unary_inst(func: &mut Function, iid: InstId, op: Opcode, src: ValueId) {
    let (ops_start, ops_len) = func.push_operands(&[src.raw()]);
    let inst = &mut func.insts[iid.index()];
    inst.op = op;
    inst.flags = InstFlags::NONE;
    inst.ops_start = ops_start;
    inst.ops_len = ops_len;
    inst.aux = 0;
}

fn legalize_f16(func: &mut Function) -> Result<(), CodegenError> {
    for t in &mut func.sig.params {
        if is_f16_ty(*t) {
            *t = f16_storage_ty(*t);
        }
    }
    for t in &mut func.sig.returns {
        if is_f16_ty(*t) {
            *t = f16_storage_ty(*t);
        }
    }

    let (rpo, _) = compute_reachable_rpo(func);
    let inst_ids: Vec<InstId> = rpo
        .iter()
        .flat_map(|&bb| func.block_insts(bb).collect::<Vec<_>>())
        .collect();

    let mut orig_tys: FxHashMap<ValueId, TypeId> = FxHashMap::default();
    for (idx, meta) in func.values.iter_mut().enumerate() {
        if is_f16_ty(meta.ty) {
            orig_tys.insert(ValueId::from_usize(idx), meta.ty);
            meta.ty = f16_storage_ty(meta.ty);
        }
    }

    for iid in inst_ids {
        let inst = func.insts[iid.index()];
        let res_orig = if inst.result.is_valid() {
            orig_tys.get(&inst.result).copied()
        } else {
            None
        };
        let uses = iter_value_uses(func, &inst);
        let any_use_f16 = uses.iter().any(|(_, v)| orig_tys.contains_key(v));
        if res_orig.is_none() && !any_use_f16 {
            continue;
        }
        match inst.op {
            Opcode::VecExtractLane if any_use_f16 => {
                let raw_ops: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
                let (_, ext_i16) = insert_inst_with_val(
                    func,
                    iid,
                    Opcode::VecExtractLane,
                    inst.flags,
                    TypeId::I16,
                    &raw_ops,
                    inst.aux,
                );
                overwrite_unary_inst(func, iid, Opcode::Bitcast, ext_i16);
            }
            Opcode::VecInsertLane if res_orig.is_some() => {
                let mut raw_ops: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
                if raw_ops.len() >= 2 {
                    let elem = ValueId::new(raw_ops[1]);
                    if func.value_type(elem) == Some(TypeId::F16) {
                        let (_, elem_i16) = insert_inst_with_val(
                            func,
                            iid,
                            Opcode::Bitcast,
                            InstFlags::NONE,
                            TypeId::I16,
                            &[elem.raw()],
                            0,
                        );
                        raw_ops[1] = elem_i16.raw();
                        let (ops_start, ops_len) = func.push_operands(&raw_ops);
                        let slot = &mut func.insts[iid.index()];
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                    }
                }
            }
            Opcode::VecSplat if res_orig.is_some() => {
                let mut raw_ops: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
                if !raw_ops.is_empty() {
                    let elem = ValueId::new(raw_ops[0]);
                    if func.value_type(elem) == Some(TypeId::F16) {
                        let (_, elem_i16) = insert_inst_with_val(
                            func,
                            iid,
                            Opcode::Bitcast,
                            InstFlags::NONE,
                            TypeId::I16,
                            &[elem.raw()],
                            0,
                        );
                        raw_ops[0] = elem_i16.raw();
                        let (ops_start, ops_len) = func.push_operands(&raw_ops);
                        let slot = &mut func.insts[iid.index()];
                        slot.ops_start = ops_start;
                        slot.ops_len = ops_len;
                    }
                }
            }
            Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::Load
            | Opcode::Store
            | Opcode::Bitcast
            | Opcode::Phi
            | Opcode::Select
            | Opcode::VecShuffle
            | Opcode::VecSelect
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::TailCall
            | Opcode::Invoke
            | Opcode::Return
            | Opcode::InlineAsm
            | Opcode::InlineAsmBr => {}
            other => {
                return Err(CodegenError::unsupported(&format!(
                    "f16 {}",
                    other.as_str()
                )));
            }
        }
    }
    Ok(())
}
fn needs_split_v512(func: &Function, features: X86_64Features) -> bool {
    if features.supports_avx512() {
        return false;
    }
    if func
        .params
        .iter()
        .any(|&p| func.value_type(p).is_some_and(|t| has_width(t, IrVecWidth::V512)))
    {
        return true;
    }
    let (rpo, _) = compute_reachable_rpo(func);
    for bb in rpo {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid()
                && func
                    .value_type(inst.result)
                    .is_some_and(|t| has_width(t, IrVecWidth::V512))
            {
                return true;
            }
            for (_, v) in iter_value_uses(func, &inst) {
                if func
                    .value_type(v)
                    .is_some_and(|t| has_width(t, IrVecWidth::V512))
                {
                    return true;
                }
            }
        }
    }
    false
}

fn needs_split_v256(func: &Function, features: X86_64Features) -> bool {
    if features.supports_avx2() {
        return false;
    }
    let has_avx = features.supports_avx();
    if !has_avx {
        if func
            .params
            .iter()
            .any(|&p| func.value_type(p).is_some_and(|t| has_width(t, IrVecWidth::V256)))
        {
            return true;
        }
        let (rpo, _) = compute_reachable_rpo(func);
        for bb in rpo {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.result.is_valid()
                    && func
                        .value_type(inst.result)
                        .is_some_and(|t| has_width(t, IrVecWidth::V256))
                {
                    return true;
                }
                for (_, v) in iter_value_uses(func, &inst) {
                    if func
                        .value_type(v)
                        .is_some_and(|t| has_width(t, IrVecWidth::V256))
                    {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // AVX1 without AVX2 natively supports V256 loads, stores, constants, bitcasts,
    // phis, selects, bitwise ops (via `vandps`/`vorps`/`vxorps`), calls, returns,
    // lane extracts (`vextractf128`), inline asm, and FP arithmetic. Only AVX2-only
    // V256 ops (integer arithmetic/shifts/compares, shuffles, splats, lane inserts,
    // movemask, reductions, dot products, popcnt, VecSelect, FCmp) require splitting.
    let (rpo, _) = compute_reachable_rpo(func);
    for bb in rpo {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let res_ty = if inst.result.is_valid() {
                func.value_type(inst.result).unwrap_or(TypeId::VOID)
            } else {
                TypeId::VOID
            };
            let mut touches_v256 = has_width(res_ty, IrVecWidth::V256);
            for (_, v) in iter_value_uses(func, &inst) {
                let vt = func.value_type(v).unwrap_or(TypeId::VOID);
                if has_width(vt, IrVecWidth::V256) {
                    touches_v256 = true;
                }
            }
            if !touches_v256 {
                continue;
            }
            let masked_avx1_legal = match inst.op {
                Opcode::VecMaskedLoad => matches!(
                    res_ty.vec_info().map(|(_, l, _)| l),
                    Some(LaneType::I32 | LaneType::F32 | LaneType::I64 | LaneType::F64)
                ),
                Opcode::VecMaskedStore => inst
                    .ops_len
                    .ge(&3)
                    .then(|| func.inst_raw_operands(&inst)[2])
                    .and_then(|raw| func.value_type(ValueId::new(raw)))
                    .and_then(|t| t.vec_info().map(|(_, l, _)| l))
                    .is_some_and(|l| {
                        matches!(l, LaneType::I32 | LaneType::F32 | LaneType::I64 | LaneType::F64)
                    }),
                _ => false,
            };
            let avx1_legal = (inst.op == Opcode::Fma && features.fma)
                || masked_avx1_legal
                || matches!(
                inst.op,
                Opcode::Load
                    | Opcode::Store
                    | Opcode::ConstVec
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::Bitcast
                    | Opcode::Phi
                    | Opcode::Select
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Not
                    | Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::Return
                    | Opcode::InlineAsm
                    | Opcode::InlineAsmBr
                    | Opcode::VecExtractLane
                    | Opcode::FAdd
                    | Opcode::FSub
                    | Opcode::FMul
                    | Opcode::FDiv
                    | Opcode::FMin
                    | Opcode::FMax
                    | Opcode::FNeg
                    | Opcode::FAbs
                    | Opcode::FSqrt
            );
            if !avx1_legal {
                return true;
            }
        }
    }
    false
}

/// Computes reverse post-order of blocks reachable from `bb0`, plus per-block reachability flags.
fn compute_reachable_rpo(func: &Function) -> (Vec<BlockId>, Vec<bool>) {
    let n = func.blocks.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, Vec<BlockId>, usize)> = Vec::new();

    let start = BlockId::new(0);
    visited[0] = true;
    stack.push((0, ir_succs(func, start).unwrap_or_default(), 0));
    while let Some((b, succs, idx)) = stack.last_mut() {
        if *idx < succs.len() {
            let next = succs[*idx];
            *idx += 1;
            if next.index() < n && !visited[next.index()] {
                visited[next.index()] = true;
                let ns = ir_succs(func, next).unwrap_or_default();
                stack.push((next.index(), ns, 0));
            }
        } else {
            post.push(BlockId::from_usize(*b));
            stack.pop();
        }
    }
    post.reverse();
    (post, visited)
}

fn split_vec_width(
    func: &mut Function,
    wide: IrVecWidth,
    half: IrVecWidth,
) -> Result<(), CodegenError> {
    for &p in &func.params {
        if func.value_type(p).is_some_and(|t| has_width(t, wide)) {
            return Err(CodegenError::unsupported(&format!(
                "{wide} function parameter without required vector ISA"
            )));
        }
    }

    let (rpo, reachable) = compute_reachable_rpo(func);
    let mut split_map: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default();
    let mut scalar_remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut pending_phis: Vec<(InstId, InstId, InstId)> = Vec::new();
    let mut to_unlink: Vec<InstId> = Vec::new();

    // Pass 1: Pre-allocate split placeholder `Phi` nodes for every `wide`-typed Phi so
    // backedges in loops always find their split `(lo, hi)` pair in `split_map`.
    for &bb in &rpo {
        let phis: Vec<InstId> = func
            .block_insts(bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_id in phis {
            let orig = func.insts[phi_id.index()];
            let res_ty = func.value_type(orig.result).unwrap_or(TypeId::VOID);
            let Some(half_ty) = halve_vec_type(res_ty, wide, half) else {
                continue;
            };
            let (lo_id, lo_val) =
                insert_inst_with_val(func, phi_id, Opcode::Phi, InstFlags::NONE, half_ty, &[], 0);
            let (hi_id, hi_val) =
                insert_inst_with_val(func, phi_id, Opcode::Phi, InstFlags::NONE, half_ty, &[], 0);
            split_map.insert(orig.result, (lo_val, hi_val));
            pending_phis.push((phi_id, lo_id, hi_id));
        }
    }

    let mut pending_phi_set: FxHashSet<InstId> = FxHashSet::default();
    for &(orig_id, lo_id, hi_id) in &pending_phis {
        pending_phi_set.insert(orig_id);
        pending_phi_set.insert(lo_id);
        pending_phi_set.insert(hi_id);
    }

    // Pass 2: Rewrite every non-Phi instruction in RPO order.
    for &bb in &rpo {
        let inst_ids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in inst_ids {
            if pending_phi_set.contains(&iid) {
                continue;
            }
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }

            let res_ty = if inst.result.is_valid() {
                func.value_type(inst.result).unwrap_or(TypeId::VOID)
            } else {
                TypeId::VOID
            };
            let uses = iter_value_uses(func, &inst);
            let touches_wide = has_width(res_ty, wide)
                || uses
                    .iter()
                    .any(|&(_, v)| func.value_type(v).is_some_and(|t| has_width(t, wide)));

            if !touches_wide {
                // Remap any scalar operands whose producers were rewritten (e.g., VecMovemask).
                for (site, v) in uses {
                    let nv = resolve_scalar(&scalar_remap, v);
                    if nv != v {
                        rewrite_operand(func, iid, site, nv);
                    }
                }
                continue;
            }

            lower_wide_inst(
                func,
                iid,
                inst,
                res_ty,
                wide,
                half,
                &mut split_map,
                &mut scalar_remap,
            )?;
            to_unlink.push(iid);
        }
    }

    // Pass 3: Populate split Phi incoming operands and remap any non-wide Phi scalar incomings.
    for &(orig_id, lo_id, hi_id) in &pending_phis {
        let orig = func.insts[orig_id.index()];
        let incomings = func.phi_incomings(&orig);
        let mut lo_words = Vec::with_capacity(incomings.len() * 2);
        let mut hi_words = Vec::with_capacity(incomings.len() * 2);
        for (pred_bb, val) in incomings {
            let (v_lo, v_hi) = if let Some(&pair) = split_map.get(&val) {
                pair
            } else if pred_bb.index() < reachable.len() && !reachable[pred_bb.index()] {
                let half_ty = func
                    .value_type(func.insts[lo_id.index()].result)
                    .unwrap_or(TypeId::V128_I8);
                let entry_term = func.blocks[0].last_inst;
                let (_, u) = insert_inst_with_val(
                    func,
                    entry_term,
                    Opcode::ConstUndef,
                    InstFlags::NONE,
                    half_ty,
                    &[],
                    0,
                );
                (u, u)
            } else {
                return Err(CodegenError::new(format!(
                    "wz-x86_64 vec_legalize: missing split mapping for phi incoming {val}"
                )));
            };
            lo_words.push(pred_bb.raw());
            lo_words.push(v_lo.raw());
            hi_words.push(pred_bb.raw());
            hi_words.push(v_hi.raw());
        }
        let (ls, ll) = func.push_operands(&lo_words);
        func.insts[lo_id.index()].ops_start = ls;
        func.insts[lo_id.index()].ops_len = ll;
        let (hs, hl) = func.push_operands(&hi_words);
        func.insts[hi_id.index()].ops_start = hs;
        func.insts[hi_id.index()].ops_len = hl;
        to_unlink.push(orig_id);
    }

    if !scalar_remap.is_empty() {
        for &bb in &rpo {
            let phis: Vec<InstId> = func
                .block_insts(bb)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            for phi_id in phis {
                if pending_phi_set.contains(&phi_id) {
                    continue;
                }
                let inst = func.insts[phi_id.index()];
                let incomings = func.phi_incomings(&inst);
                let mut changed = false;
                let mut words = Vec::with_capacity(incomings.len() * 2);
                for (pred_bb, val) in incomings {
                    let nv = resolve_scalar(&scalar_remap, val);
                    if nv != val {
                        changed = true;
                    }
                    words.push(pred_bb.raw());
                    words.push(nv.raw());
                }
                if changed {
                    let (s, l) = func.push_operands(&words);
                    func.insts[phi_id.index()].ops_start = s;
                    func.insts[phi_id.index()].ops_len = l;
                }
            }
        }
    }

    for iid in to_unlink {
        let res = func.insts[iid.index()].result;
        if res.is_valid() {
            func.values[res.index()].ty = TypeId::VOID;
        }
        func.unlink_inst(iid);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_wide_inst(
    func: &mut Function,
    iid: InstId,
    inst: Inst,
    res_ty: TypeId,
    wide: IrVecWidth,
    half: IrVecWidth,
    split_map: &mut FxHashMap<ValueId, (ValueId, ValueId)>,
    scalar_remap: &mut FxHashMap<ValueId, ValueId>,
) -> Result<(), CodegenError> {
    let raw_ops = func.inst_raw_operands(&inst).to_vec();
    let get_split = |v: ValueId,
                     map: &FxHashMap<ValueId, (ValueId, ValueId)>|
     -> Result<(ValueId, ValueId), CodegenError> {
        map.get(&v).copied().ok_or_else(|| {
            CodegenError::new(format!(
                "wz-x86_64 vec_legalize: missing split value for {v} in {}",
                inst.op.as_str()
            ))
        })
    };

    match inst.op {
        Opcode::ConstVec => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: ConstVec type mismatch".to_owned())
            })?;
            let ConstData::Vec { bytes, .. } = func
                .aux_consts
                .get(inst.ops_start as usize)
                .copied()
                .ok_or_else(|| {
                    CodegenError::new("wz-x86_64 vec_legalize: invalid ConstVec index".to_owned())
                })?
            else {
                return Err(CodegenError::new(
                    "wz-x86_64 vec_legalize: ConstVec aux mismatch".to_owned(),
                ));
            };
            let half_bytes = half.bytes() as usize;
            let mut lo_buf = [0u8; 64];
            let mut hi_buf = [0u8; 64];
            lo_buf[..half_bytes].copy_from_slice(&bytes[..half_bytes]);
            hi_buf[..half_bytes].copy_from_slice(&bytes[half_bytes..half_bytes * 2]);
            let lo = emit_const_vec_before(func, iid, half_ty, lo_buf, half_bytes as u8);
            let hi = emit_const_vec_before(func, iid, half_ty, hi_buf, half_bytes as u8);
            split_map.insert(inst.result, (lo, hi));
        }

        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: Const* type mismatch".to_owned())
            })?;
            let (_, lo) =
                insert_inst_with_val(func, iid, inst.op, InstFlags::NONE, half_ty, &[], 0);
            let (_, hi) =
                insert_inst_with_val(func, iid, inst.op, InstFlags::NONE, half_ty, &[], 0);
            split_map.insert(inst.result, (lo, hi));
        }

        Opcode::VecSplat => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: VecSplat type mismatch".to_owned())
            })?;
            let scalar = resolve_scalar(scalar_remap, ValueId::new(raw_ops[0]));
            let (_, lo) = insert_inst_with_val(
                func,
                iid,
                Opcode::VecSplat,
                inst.flags,
                half_ty,
                &[scalar.raw()],
                0,
            );
            split_map.insert(inst.result, (lo, lo));
        }

        Opcode::Load => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: Load type mismatch".to_owned())
            })?;
            let ptr = resolve_scalar(scalar_remap, ValueId::new(raw_ops[0]));
            let align = raw_ops.get(1).copied().unwrap_or(1);
            let half_bytes = half.bytes();
            let sub_align = align.min(half_bytes).max(1);

            let (_, lo) = insert_inst_with_val(
                func,
                iid,
                Opcode::Load,
                inst.flags,
                half_ty,
                &[ptr.raw(), sub_align],
                0,
            );
            let off = emit_const_int_before(func, iid, TypeId::I64, u128::from(half_bytes));
            let (_, ptr_hi) = insert_inst_with_val(
                func,
                iid,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[ptr.raw(), off.raw()],
                0,
            );
            let (_, hi) = insert_inst_with_val(
                func,
                iid,
                Opcode::Load,
                inst.flags,
                half_ty,
                &[ptr_hi.raw(), sub_align],
                0,
            );
            split_map.insert(inst.result, (lo, hi));
        }

        Opcode::Store => {
            let ptr = resolve_scalar(scalar_remap, ValueId::new(raw_ops[0]));
            let (v_lo, v_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
            let align = raw_ops.get(2).copied().unwrap_or(1);
            let half_bytes = half.bytes();
            let sub_align = align.min(half_bytes).max(1);

            insert_void_inst(
                func,
                iid,
                Opcode::Store,
                inst.flags,
                &[ptr.raw(), v_lo.raw(), sub_align],
                0,
            );
            let off = emit_const_int_before(func, iid, TypeId::I64, u128::from(half_bytes));
            let (_, ptr_hi) = insert_inst_with_val(
                func,
                iid,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[ptr.raw(), off.raw()],
                0,
            );
            insert_void_inst(
                func,
                iid,
                Opcode::Store,
                inst.flags,
                &[ptr_hi.raw(), v_hi.raw(), sub_align],
                0,
            );
        }

        Opcode::VecExtractLane => {
            let vec_v = ValueId::new(raw_ops[0]);
            let (_, _, lanes) = func
                .value_type(vec_v)
                .and_then(TypeId::vec_info)
                .ok_or_else(|| {
                    CodegenError::new(
                        "wz-x86_64 vec_legalize: VecExtractLane non-vector operand".to_owned(),
                    )
                })?;
            let (v_lo, v_hi) = get_split(vec_v, split_map)?;
            let half_lanes = lanes / 2;
            let idx = inst.aux as u8;
            let (src_half, sub_idx) = if idx < half_lanes {
                (v_lo, u16::from(idx))
            } else {
                (v_hi, u16::from(idx - half_lanes))
            };
            let (_, extracted) = insert_inst_with_val(
                func,
                iid,
                Opcode::VecExtractLane,
                inst.flags,
                res_ty,
                &[src_half.raw()],
                sub_idx,
            );
            scalar_remap.insert(inst.result, extracted);
        }

        Opcode::VecInsertLane => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: VecInsertLane type mismatch".to_owned())
            })?;
            let (_, _, lanes) = res_ty.vec_info().unwrap();
            let (v_lo, v_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
            let scalar = resolve_scalar(scalar_remap, ValueId::new(raw_ops[1]));
            let half_lanes = lanes / 2;
            let idx = inst.aux as u8;
            if idx < half_lanes {
                let (_, new_lo) = insert_inst_with_val(
                    func,
                    iid,
                    Opcode::VecInsertLane,
                    inst.flags,
                    half_ty,
                    &[v_lo.raw(), scalar.raw()],
                    u16::from(idx),
                );
                split_map.insert(inst.result, (new_lo, v_hi));
            } else {
                let (_, new_hi) = insert_inst_with_val(
                    func,
                    iid,
                    Opcode::VecInsertLane,
                    inst.flags,
                    half_ty,
                    &[v_hi.raw(), scalar.raw()],
                    u16::from(idx - half_lanes),
                );
                split_map.insert(inst.result, (v_lo, new_hi));
            }
        }

        Opcode::VecMovemask => {
            let vec_v = ValueId::new(raw_ops[0]);
            let (_, _, lanes) = func
                .value_type(vec_v)
                .and_then(TypeId::vec_info)
                .ok_or_else(|| {
                    CodegenError::new(
                        "wz-x86_64 vec_legalize: VecMovemask non-vector operand".to_owned(),
                    )
                })?;
            let (v_lo, v_hi) = get_split(vec_v, split_map)?;
            let half_lanes = lanes / 2;
            let (_, m_lo) = insert_inst_with_val(
                func,
                iid,
                Opcode::VecMovemask,
                inst.flags,
                res_ty,
                &[v_lo.raw()],
                0,
            );
            let (_, m_hi) = insert_inst_with_val(
                func,
                iid,
                Opcode::VecMovemask,
                inst.flags,
                res_ty,
                &[v_hi.raw()],
                0,
            );
            let sh_amt = emit_const_int_before(func, iid, res_ty, u128::from(half_lanes));
            let (_, m_hi_sh) = insert_inst_with_val(
                func,
                iid,
                Opcode::Shl,
                InstFlags::NONE,
                res_ty,
                &[m_hi.raw(), sh_amt.raw()],
                0,
            );
            let (_, combined) = insert_inst_with_val(
                func,
                iid,
                Opcode::Or,
                InstFlags::NONE,
                res_ty,
                &[m_lo.raw(), m_hi_sh.raw()],
                0,
            );
            scalar_remap.insert(inst.result, combined);
        }

        Opcode::VecReduceAdd
        | Opcode::VecReduceMin
        | Opcode::VecReduceMax
        | Opcode::VecReduceUMin
        | Opcode::VecReduceUMax
        | Opcode::VecReduceAnd
        | Opcode::VecReduceOr
        | Opcode::VecReduceXor => {
            let vec_v = ValueId::new(raw_ops[0]);
            let (_, lane, _) = func
                .value_type(vec_v)
                .and_then(TypeId::vec_info)
                .ok_or_else(|| {
                    CodegenError::new(
                        "wz-x86_64 vec_legalize: VecReduce non-vector operand".to_owned(),
                    )
                })?;
            let (v_lo, v_hi) = get_split(vec_v, split_map)?;
            let (_, s_lo) = insert_inst_with_val(
                func,
                iid,
                inst.op,
                inst.flags,
                res_ty,
                &[v_lo.raw()],
                0,
            );
            let (_, s_hi) = insert_inst_with_val(
                func,
                iid,
                inst.op,
                inst.flags,
                res_ty,
                &[v_hi.raw()],
                0,
            );
            let combined = emit_scalar_reduce_combine(func, iid, inst.op, lane, res_ty, s_lo, s_hi);
            scalar_remap.insert(inst.result, combined);
        }

        Opcode::VecShuffle => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: VecShuffle type mismatch".to_owned())
            })?;
            let (_, lane, lanes) = res_ty.vec_info().unwrap();
            let half_lanes = (lanes / 2) as usize;
            let (a_lo, a_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
            let (b_lo, b_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
            let sm = func
                .aux_shuffles
                .get(inst.aux as usize)
                .copied()
                .ok_or_else(|| {
                    CodegenError::new("wz-x86_64 vec_legalize: invalid ShuffleMask index".to_owned())
                })?;
            let mask_slice = sm.as_slice();
            if mask_slice.len() != usize::from(lanes) {
                return Err(CodegenError::new(format!(
                    "wz-x86_64 vec_legalize: shuffle mask len {} != lanes {lanes}",
                    mask_slice.len()
                )));
            }
            let srcs = [a_lo, a_hi, b_lo, b_hi];
            let out_lo = emit_split_shuffle_half(
                func,
                iid,
                half_ty,
                lane,
                half_lanes,
                &srcs,
                &mask_slice[..half_lanes],
            )?;
            let out_hi = emit_split_shuffle_half(
                func,
                iid,
                half_ty,
                lane,
                half_lanes,
                &srcs,
                &mask_slice[half_lanes..],
            )?;
            split_map.insert(inst.result, (out_lo, out_hi));
        }

        Opcode::Select => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: Select type mismatch".to_owned())
            })?;
            let cond = resolve_scalar(scalar_remap, ValueId::new(raw_ops[0]));
            let (t_lo, t_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
            let (f_lo, f_hi) = get_split(ValueId::new(raw_ops[2]), split_map)?;
            let (_, lo) = insert_inst_with_val(
                func,
                iid,
                Opcode::Select,
                inst.flags,
                half_ty,
                &[cond.raw(), t_lo.raw(), f_lo.raw()],
                0,
            );
            let (_, hi) = insert_inst_with_val(
                func,
                iid,
                Opcode::Select,
                inst.flags,
                half_ty,
                &[cond.raw(), t_hi.raw(), f_hi.raw()],
                0,
            );
            split_map.insert(inst.result, (lo, hi));
        }

        Opcode::Bitcast => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::unsupported(&format!(
                    "vec_legalize Bitcast to non-{wide} type {res_ty}"
                ))
            })?;
            let (s_lo, s_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
            let (_, lo) = insert_inst_with_val(
                func,
                iid,
                Opcode::Bitcast,
                inst.flags,
                half_ty,
                &[s_lo.raw()],
                0,
            );
            let (_, hi) = insert_inst_with_val(
                func,
                iid,
                Opcode::Bitcast,
                inst.flags,
                half_ty,
                &[s_hi.raw()],
                0,
            );
            split_map.insert(inst.result, (lo, hi));
        }

        // Elementwise Unary
        Opcode::Neg
        | Opcode::Not
        | Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FSqrt
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound
        | Opcode::VecPopcnt
        | Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::Bswap
        | Opcode::BitRev => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: unary vec type mismatch".to_owned())
            })?;
            let (a_lo, a_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
            let (_, lo) = insert_inst_with_val(
                func,
                iid,
                inst.op,
                inst.flags,
                half_ty,
                &[a_lo.raw()],
                inst.aux,
            );
            let (_, hi) = insert_inst_with_val(
                func,
                iid,
                inst.op,
                inst.flags,
                half_ty,
                &[a_hi.raw()],
                inst.aux,
            );
            split_map.insert(inst.result, (lo, hi));
        }

        // Elementwise Binary (including ICmp / FCmp / Saturating / Shifts)
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::SDiv
        | Opcode::UDiv
        | Opcode::SRem
        | Opcode::URem
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::Rotl
        | Opcode::Rotr
        | Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FRem
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FCopySign
        | Opcode::VecAddSatS
        | Opcode::VecAddSatU
        | Opcode::VecSubSatS
        | Opcode::VecSubSatU
        | Opcode::ICmp
        | Opcode::FCmp => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: binary vec type mismatch".to_owned())
            })?;
            let (a_lo, a_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
            let (b_lo, b_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
            let (_, lo) = insert_inst_with_val(
                func,
                iid,
                inst.op,
                inst.flags,
                half_ty,
                &[a_lo.raw(), b_lo.raw()],
                inst.aux,
            );
            let (_, hi) = insert_inst_with_val(
                func,
                iid,
                inst.op,
                inst.flags,
                half_ty,
                &[a_hi.raw(), b_hi.raw()],
                inst.aux,
            );
            split_map.insert(inst.result, (lo, hi));
        }

        // Elementwise Ternary (`VecSelect`, `Fma`)
        Opcode::VecSelect | Opcode::Fma => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: ternary vec type mismatch".to_owned())
            })?;
            let (a_lo, a_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
            let (b_lo, b_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
            let (c_lo, c_hi) = get_split(ValueId::new(raw_ops[2]), split_map)?;
            let (_, lo) = insert_inst_with_val(
                func,
                iid,
                inst.op,
                inst.flags,
                half_ty,
                &[a_lo.raw(), b_lo.raw(), c_lo.raw()],
                inst.aux,
            );
            let (_, hi) = insert_inst_with_val(
                func,
                iid,
                inst.op,
                inst.flags,
                half_ty,
                &[a_hi.raw(), b_hi.raw(), c_hi.raw()],
                inst.aux,
            );
            split_map.insert(inst.result, (lo, hi));
        }

        // 2- or 3-operand 4-way dot product
        Opcode::VecSDot | Opcode::VecUDot => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: dot vec type mismatch".to_owned())
            })?;
            if raw_ops.len() == 3 {
                let (acc_lo, acc_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
                let (a_lo, a_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
                let (b_lo, b_hi) = get_split(ValueId::new(raw_ops[2]), split_map)?;
                let (_, lo) = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    half_ty,
                    &[acc_lo.raw(), a_lo.raw(), b_lo.raw()],
                    inst.aux,
                );
                let (_, hi) = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    half_ty,
                    &[acc_hi.raw(), a_hi.raw(), b_hi.raw()],
                    inst.aux,
                );
                split_map.insert(inst.result, (lo, hi));
            } else {
                let (a_lo, a_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
                let (b_lo, b_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
                let (_, lo) = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    half_ty,
                    &[a_lo.raw(), b_lo.raw()],
                    inst.aux,
                );
                let (_, hi) = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    half_ty,
                    &[a_hi.raw(), b_hi.raw()],
                    inst.aux,
                );
                split_map.insert(inst.result, (lo, hi));
            }
        }

        // 1- or 2-operand horizontal 8-byte unsigned sum (`psadbw(x, 0) + paddq`).
        Opcode::VecSadZero => {
            let half_ty = halve_vec_type(res_ty, wide, half).ok_or_else(|| {
                CodegenError::new("wz-x86_64 vec_legalize: sad_zero vec type mismatch".to_owned())
            })?;
            if raw_ops.len() == 2 {
                let (acc_lo, acc_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
                let (x_lo, x_hi) = get_split(ValueId::new(raw_ops[1]), split_map)?;
                let (_, lo) = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    half_ty,
                    &[acc_lo.raw(), x_lo.raw()],
                    inst.aux,
                );
                let (_, hi) = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    half_ty,
                    &[acc_hi.raw(), x_hi.raw()],
                    inst.aux,
                );
                split_map.insert(inst.result, (lo, hi));
            } else {
                let (x_lo, x_hi) = get_split(ValueId::new(raw_ops[0]), split_map)?;
                let (_, lo) = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    half_ty,
                    &[x_lo.raw()],
                    inst.aux,
                );
                let (_, hi) = insert_inst_with_val(
                    func,
                    iid,
                    inst.op,
                    inst.flags,
                    half_ty,
                    &[x_hi.raw()],
                    inst.aux,
                );
                split_map.insert(inst.result, (lo, hi));
            }
        }

        Opcode::VecSwizzle
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore
        | Opcode::ZExt
        | Opcode::SExt => vec_legalize_ext::lower_wide_ext_inst(
            func, iid, inst, res_ty, wide, half, split_map, scalar_remap,
        )?,

        other => {
            return Err(CodegenError::unsupported(&format!(
                "wide-vector legalization for {} ({wide})",
                other.as_str()
            )));
        }
    }

    Ok(())
}

fn emit_scalar_reduce_combine(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    lane: LaneType,
    res_ty: TypeId,
    s_lo: ValueId,
    s_hi: ValueId,
) -> ValueId {
    if lane.is_float() {
        let bin = match op {
            Opcode::VecReduceAdd => Opcode::FAdd,
            Opcode::VecReduceMin => Opcode::FMin,
            Opcode::VecReduceMax => Opcode::FMax,
            _ => unreachable!("float VecReduce only supports Add/Min/Max"),
        };
        return insert_inst_with_val(
            func,
            before,
            bin,
            InstFlags::NONE,
            res_ty,
            &[s_lo.raw(), s_hi.raw()],
            0,
        )
        .1;
    }

    match op {
        Opcode::VecReduceAdd => insert_inst_with_val(
            func,
            before,
            Opcode::Add,
            InstFlags::NONE,
            res_ty,
            &[s_lo.raw(), s_hi.raw()],
            0,
        )
        .1,
        Opcode::VecReduceAnd => insert_inst_with_val(
            func,
            before,
            Opcode::And,
            InstFlags::NONE,
            res_ty,
            &[s_lo.raw(), s_hi.raw()],
            0,
        )
        .1,
        Opcode::VecReduceOr => insert_inst_with_val(
            func,
            before,
            Opcode::Or,
            InstFlags::NONE,
            res_ty,
            &[s_lo.raw(), s_hi.raw()],
            0,
        )
        .1,
        Opcode::VecReduceXor => insert_inst_with_val(
            func,
            before,
            Opcode::Xor,
            InstFlags::NONE,
            res_ty,
            &[s_lo.raw(), s_hi.raw()],
            0,
        )
        .1,
        Opcode::VecReduceMin
        | Opcode::VecReduceMax
        | Opcode::VecReduceUMin
        | Opcode::VecReduceUMax => {
            let pred = match op {
                Opcode::VecReduceMin => ICmpPred::Slt,
                Opcode::VecReduceMax => ICmpPred::Sgt,
                Opcode::VecReduceUMin => ICmpPred::Ult,
                Opcode::VecReduceUMax => ICmpPred::Ugt,
                _ => unreachable!(),
            };
            let (_, cmp) = insert_inst_with_val(
                func,
                before,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[s_lo.raw(), s_hi.raw()],
                pred as u16,
            );
            insert_inst_with_val(
                func,
                before,
                Opcode::Select,
                InstFlags::NONE,
                res_ty,
                &[cmp.raw(), s_lo.raw(), s_hi.raw()],
                0,
            )
            .1
        }
        _ => unreachable!(),
    }
}

/// Emits one half-width output of a split `VecShuffle` drawing from 4 half-width source vectors
/// `srcs = [a_lo, a_hi, b_lo, b_hi]`.
fn emit_split_shuffle_half(
    func: &mut Function,
    before: InstId,
    half_ty: TypeId,
    lane: LaneType,
    half_lanes: usize,
    srcs: &[ValueId; 4],
    out_mask: &[u8],
) -> Result<ValueId, CodegenError> {
    let total_lanes = half_lanes * 4;
    let mut used_src_ids: Vec<usize> = Vec::new();
    for &m in out_mask {
        let idx = usize::from(m);
        if idx < total_lanes {
            let sid = idx / half_lanes;
            if !used_src_ids.contains(&sid) {
                used_src_ids.push(sid);
            }
        }
    }

    if used_src_ids.is_empty() {
        return Ok(
            insert_inst_with_val(func, before, Opcode::ConstUndef, InstFlags::NONE, half_ty, &[], 0)
                .1,
        );
    }

    // Fast path: output half pulls from at most 2 of the 4 half-width sources -> single VecShuffle!
    if used_src_ids.len() <= 2 {
        let s0_id = used_src_ids[0];
        let s1_id = used_src_ids.get(1).copied().unwrap_or(s0_id);
        let mut sub_mask = Vec::with_capacity(half_lanes);
        for &m in out_mask {
            let idx = usize::from(m);
            if idx < total_lanes {
                let sid = idx / half_lanes;
                let sub = (idx % half_lanes) as u8;
                if sid == s0_id {
                    sub_mask.push(sub);
                } else {
                    sub_mask.push(sub + (half_lanes as u8));
                }
            } else {
                sub_mask.push(0);
            }
        }
        return emit_vec_shuffle_before(func, before, half_ty, srcs[s0_id], srcs[s1_id], &sub_mask);
    }

    // General path (3 or 4 sources): shuffle from `(a_lo, a_hi)` and `(b_lo, b_hi)`, then blend!
    let mut mask_a = Vec::with_capacity(half_lanes);
    let mut mask_b = Vec::with_capacity(half_lanes);
    let mut sel_bytes = [0u8; 64];
    let lane_bytes = lane.bytes() as usize;
    for (i, &m) in out_mask.iter().enumerate() {
        let idx = usize::from(m);
        if idx < 2 * half_lanes {
            // Comes from `a` (`srcs[0]` or `srcs[1]`).
            mask_a.push(idx as u8);
            mask_b.push(0);
            sel_bytes[i * lane_bytes..(i + 1) * lane_bytes].fill(0xFF);
        } else if idx < total_lanes {
            // Comes from `b` (`srcs[2]` or `srcs[3]`).
            mask_a.push(0);
            mask_b.push((idx - 2 * half_lanes) as u8);
        } else {
            mask_a.push(0);
            mask_b.push(0);
        }
    }
    let part_a = emit_vec_shuffle_before(func, before, half_ty, srcs[0], srcs[1], &mask_a)?;
    let part_b = emit_vec_shuffle_before(func, before, half_ty, srcs[2], srcs[3], &mask_b)?;
    let mask_ty = half_ty.vec_mask_type().unwrap();
    let half_bytes = (half_lanes * lane_bytes) as u8;
    let sel_mask = emit_const_vec_before(func, before, mask_ty, sel_bytes, half_bytes);
    Ok(insert_inst_with_val(
        func,
        before,
        Opcode::VecSelect,
        InstFlags::NONE,
        half_ty,
        &[sel_mask.raw(), part_a.raw(), part_b.raw()],
        0,
    )
    .1)
}

fn emit_vec_shuffle_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    a: ValueId,
    b: ValueId,
    lanes: &[u8],
) -> Result<ValueId, CodegenError> {
    let sm = ShuffleMask::from_slice(lanes).ok_or_else(|| {
        CodegenError::new("wz-x86_64 vec_legalize: ShuffleMask exceeds 64 lanes".to_owned())
    })?;
    let aux = u16::try_from(func.aux_shuffles.len()).map_err(|_| {
        CodegenError::new("wz-x86_64 vec_legalize: aux_shuffles overflow".to_owned())
    })?;
    func.aux_shuffles.push(sm);
    Ok(insert_inst_with_val(
        func,
        before,
        Opcode::VecShuffle,
        InstFlags::NONE,
        ty,
        &[a.raw(), b.raw()],
        aux,
    )
    .1)
}

fn emit_const_int_before(func: &mut Function, before: InstId, ty: TypeId, val: u128) -> ValueId {
    let const_idx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: const_idx,
            ops_len: 0,
            aux: 0,
        },
    );
    vid
}

fn emit_const_vec_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    bytes: [u8; 64],
    len: u8,
) -> ValueId {
    let const_idx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes, len });
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: const_idx,
            ops_len: 0,
            aux: 0,
        },
    );
    vid
}

fn insert_inst_with_val(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> (InstId, ValueId) {
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(words);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    (iid, vid)
}

fn insert_void_inst(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    words: &[u32],
    aux: u16,
) -> InstId {
    let (ops_start, ops_len) = func.push_operands(words);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux,
        },
    )
}

fn resolve_scalar(map: &FxHashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    while let Some(&next) = map.get(&v) {
        if next == v {
            break;
        }
        v = next;
    }
    v
}

#[derive(Copy, Clone, Debug)]
enum UseSite {
    RawOp(usize),
    InlineAsmOp(usize),
}

fn iter_value_uses(func: &Function, inst: &Inst) -> Vec<(UseSite, ValueId)> {
    let ops = func.inst_raw_operands(inst);
    let mut out = Vec::new();
    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Fence
        | Opcode::LandingPad
        | Opcode::CatchSwitch
        | Opcode::CleanupPad
        | Opcode::CatchPad
        | Opcode::CatchRet
        | Opcode::CleanupRet => {}
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                for (idx, op) in asm.operands.iter().enumerate() {
                    match *op {
                        AsmOperandKind::In { value, .. } => {
                            out.push((UseSite::InlineAsmOp(idx), value));
                        }
                        AsmOperandKind::InOut { in_value, .. }
                        | AsmOperandKind::InLateOut { in_value, .. } => {
                            out.push((UseSite::InlineAsmOp(idx), in_value));
                        }
                        _ => {}
                    }
                }
            }
        }
        Opcode::Phi => {
            let mut i = 0;
            while i + 1 < ops.len() {
                out.push((UseSite::RawOp(i + 1), ValueId::new(ops[i + 1])));
                i += 2;
            }
        }
        Opcode::Branch | Opcode::Switch | Opcode::Load | Opcode::AtomicLoad => {
            if let Some(&w) = ops.first() {
                out.push((UseSite::RawOp(0), ValueId::new(w)));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            if let Some(&w) = ops.first() {
                out.push((UseSite::RawOp(0), ValueId::new(w)));
            }
            if let Some(&w) = ops.get(1) {
                out.push((UseSite::RawOp(1), ValueId::new(w)));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for (idx, &w) in ops.iter().enumerate().take(3) {
                out.push((UseSite::RawOp(idx), ValueId::new(w)));
            }
        }
        Opcode::Invoke => {
            for (idx, &w) in ops.iter().enumerate().skip(2) {
                out.push((UseSite::RawOp(idx), ValueId::new(w)));
            }
        }
        _ => {
            for (idx, &w) in ops.iter().enumerate() {
                out.push((UseSite::RawOp(idx), ValueId::new(w)));
            }
        }
    }
    out
}

fn rewrite_operand(func: &mut Function, iid: InstId, site: UseSite, new_val: ValueId) {
    match site {
        UseSite::RawOp(op_idx) => {
            let mut words = func.inst_raw_operands(&func.insts[iid.index()]).to_vec();
            if op_idx < words.len() {
                words[op_idx] = new_val.raw();
                let (s, l) = func.push_operands(&words);
                func.insts[iid.index()].ops_start = s;
                func.insts[iid.index()].ops_len = l;
            }
        }
        UseSite::InlineAsmOp(asm_idx) => {
            let aux = func.insts[iid.index()].aux as usize;
            if let Some(asm) = func.aux_asm.get_mut(aux)
                && let Some(op) = asm.operands.get_mut(asm_idx)
            {
                match op {
                    AsmOperandKind::In { value, .. } => *value = new_val,
                    AsmOperandKind::InOut { in_value, .. }
                    | AsmOperandKind::InLateOut { in_value, .. } => *in_value = new_val,
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "vec_legalize_tests.rs"]
mod tests;
