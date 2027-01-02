//! Fused zero-extending vector byte-load selection (`(v)pmovzxbd`) for `wz-x86_64`.
//!
//! Recognizes the canonical IR byte-unpack idioms emitted by vectorizers (such as
//! `PrefixScanPass`'s 8×`u8` -> `V256_I32` and 4×`u8` -> `V128_I32` byte-slice loads)
//! and lowers the entire load + splat + shuffle + mask chain to a single
//! `vpmovzxbd [addr], ymm/xmm` (or SSE4.1 `pmovzxbd [addr], xmm`).

use wz_ir::{ConstData, Inst, InstFlags, InstId, LaneType, Opcode, TypeId, ValueFlags, ValueId};

use crate::CodegenError;
use crate::enc::regs::VecWidth;
use crate::vcode::{MKind, VecArithOp, def_any, def_tied, use_any};

use super::LowerCtx;
use super::simd::match_vec_minmax;

/// Matched fused zero-extending load chain inside a single basic block.
pub(super) struct ZextLoadMatch {
    pub width: VecWidth,
    pub src_lane: LaneType,
    pub dst_lane: LaneType,
    pub ptr: ValueId,
    pub load_val: ValueId,
    /// Intermediate values exclusively consumed by this fused chain.
    pub fused_vals: [ValueId; 5],
    pub fused_count: usize,
}

fn is_pure_or_nonvolatile_load(inst: Inst) -> bool {
    match inst.op {
        Opcode::Load => !inst.flags.contains(InstFlags::VOLATILE),
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Neg
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::ICmp
        | Opcode::FCmp
        | Opcode::Select
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::Bitcast
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::PtrOffset
        | Opcode::VecSplat
        | Opcode::VecExtractLane
        | Opcode::VecInsertLane
        | Opcode::VecShuffle
        | Opcode::VecSwizzle
        | Opcode::VecSelect
        | Opcode::VecMovemask
        | Opcode::VecPopcnt
        | Opcode::VecAddSatS
        | Opcode::VecAddSatU
        | Opcode::VecSubSatS
        | Opcode::VecSubSatU
        | Opcode::VecSDot
        | Opcode::VecUDot
        | Opcode::VecSadZero
        | Opcode::VecReduceAdd
        | Opcode::VecReduceMin
        | Opcode::VecReduceMax
        | Opcode::VecReduceUMin
        | Opcode::VecReduceUMax
        | Opcode::VecReduceAnd
        | Opcode::VecReduceOr
        | Opcode::VecReduceXor => true,
        _ => false,
    }
}

pub(super) fn def_inst_any_block(ctx: &LowerCtx<'_>, v: ValueId) -> Option<Inst> {
    let meta = ctx.func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    ctx.func.insts.get(meta.def as usize).copied()
}

fn is_v256_i32_const_0xff(ctx: &LowerCtx<'_>, v: ValueId) -> bool {
    let Some(def) = def_inst_any_block(ctx, v) else {
        return false;
    };
    if def.op != Opcode::ConstVec {
        return false;
    }
    let Some(ConstData::Vec { bytes, .. }) = ctx.func.aux_consts.get(def.ops_start as usize) else {
        return false;
    };
    let expected = 0x0000_00FFu32.to_le_bytes();
    bytes[..32].as_chunks::<4>().0.iter().all(|&c| c == expected)
}

fn is_zero_vec_any_block(ctx: &LowerCtx<'_>, mut v: ValueId) -> bool {
    for _ in 0..4 {
        let Some(def) = def_inst_any_block(ctx, v) else {
            return false;
        };
        match def.op {
            Opcode::ConstZero => return true,
            Opcode::ConstVec => {
                let Some(ConstData::Vec { bytes, .. }) =
                    ctx.func.aux_consts.get(def.ops_start as usize)
                else {
                    return false;
                };
                let n = ctx.val_ty(v).vec_info().map_or(16, |(w, _, _)| w.bytes() as usize);
                return bytes[..n].iter().all(|&b| b == 0);
            }
            Opcode::Bitcast => {
                let ops = ctx.func.inst_raw_operands(&def);
                let Some(&src) = ops.first() else {
                    return false;
                };
                v = ValueId::new(src);
            }
            _ => return false,
        }
    }
    false
}

/// Matches AVX2 8×`u8` -> `V256_I32`:
/// `And(Bitcast(VecShuffle(Bitcast(VecSplat(Load.i64(ptr))), _, mask)), 0xFF)`
/// where each 32-bit lane `i in 0..8` reads byte `i` of the loaded 8 bytes into byte `4*i`.
pub(super) fn match_v256_byte_zext_load(ctx: &LowerCtx<'_>, inst: Inst) -> Option<ZextLoadMatch> {
    if !ctx.features.supports_avx2() || inst.op != Opcode::And {
        return None;
    }
    if ctx.result_ty(inst) != TypeId::V256_I32 {
        return None;
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let as_i32_v = if is_v256_i32_const_0xff(ctx, rhs) {
        lhs
    } else if is_v256_i32_const_0xff(ctx, lhs) {
        rhs
    } else {
        return None;
    };
    if ctx.total_uses.get(as_i32_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let as_i32 = ctx.same_block_def(as_i32_v)?;
    if as_i32.op != Opcode::Bitcast {
        return None;
    }
    let spread_v = ValueId::new(*ctx.func.inst_raw_operands(&as_i32).first()?);
    if ctx.total_uses.get(spread_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let spread = ctx.same_block_def(spread_v)?;
    if spread.op != Opcode::VecShuffle || ctx.result_ty(spread) != TypeId::V256_I8 {
        return None;
    }
    let sops = ctx.func.inst_raw_operands(&spread);
    let (sa, sb) = (ValueId::new(*sops.first()?), ValueId::new(*sops.get(1)?));
    if sa != sb {
        return None;
    }
    let sm = ctx.func.aux_shuffles.get(spread.aux as usize)?.as_slice();
    if sm.len() != 32 {
        return None;
    }
    // Because `splat64` repeats the 8 loaded bytes across all 4 qwords, any mask byte `m < 64`
    // with `(m % 8) == i` places byte `i` into the low byte of lane `i` (high bytes masked off).
    for i in 0..8usize {
        let m = sm[i * 4];
        if m >= 64 || usize::from(m % 8) != i {
            return None;
        }
    }
    // `sa` is used as both operands of `VecShuffle(sa, sa)`, so `total_uses == 2`.
    if ctx.total_uses.get(sa.index()).copied().unwrap_or(0) != 2 {
        return None;
    }
    let as_v8 = ctx.same_block_def(sa)?;
    if as_v8.op != Opcode::Bitcast {
        return None;
    }
    let splat64_v = ValueId::new(*ctx.func.inst_raw_operands(&as_v8).first()?);
    if ctx.total_uses.get(splat64_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let splat64 = ctx.same_block_def(splat64_v)?;
    if splat64.op != Opcode::VecSplat || ctx.result_ty(splat64) != TypeId::V256_I64 {
        return None;
    }
    let raw64_v = ValueId::new(*ctx.func.inst_raw_operands(&splat64).first()?);
    if ctx.total_uses.get(raw64_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let raw64 = ctx.same_block_def(raw64_v)?;
    if raw64.op != Opcode::Load
        || raw64.flags.contains(InstFlags::VOLATILE)
        || ctx.result_ty(raw64) != TypeId::I64
    {
        return None;
    }
    let ptr = ValueId::new(*ctx.func.inst_raw_operands(&raw64).first()?);
    Some(ZextLoadMatch {
        width: VecWidth::V256,
        src_lane: LaneType::I8,
        dst_lane: LaneType::I32,
        ptr,
        load_val: raw64_v,
        fused_vals: [raw64_v, splat64_v, sa, spread_v, as_i32_v],
        fused_count: 5,
    })
}

/// Matches SSE4.1/AVX 4×`u8` -> `V128_I32`:
/// `VecShuffle(Bitcast(VecShuffle(Bitcast(VecSplat(Load.i32(ptr))), 0, ZIP1_16B)), 0, ZIP1_8H)`.
pub(super) fn match_v128_byte_zext_load(ctx: &LowerCtx<'_>, inst: Inst) -> Option<ZextLoadMatch> {
    if !(ctx.features.sse41 || ctx.features.supports_avx2()) || inst.op != Opcode::VecShuffle {
        return None;
    }
    if ctx.result_ty(inst) != TypeId::V128_I16 {
        return None;
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    let (u16_v, z16_v) = (ValueId::new(*ops.first()?), ValueId::new(*ops.get(1)?));
    if !is_zero_vec_any_block(ctx, z16_v) {
        return None;
    }
    let sm2 = ctx.func.aux_shuffles.get(inst.aux as usize)?.as_slice();
    if sm2 != [0, 8, 1, 9, 2, 10, 3, 11] {
        return None;
    }
    if ctx.total_uses.get(u16_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let u16_bc = ctx.same_block_def(u16_v)?;
    if u16_bc.op != Opcode::Bitcast {
        return None;
    }
    let u16_raw_v = ValueId::new(*ctx.func.inst_raw_operands(&u16_bc).first()?);
    if ctx.total_uses.get(u16_raw_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let u16_raw = ctx.same_block_def(u16_raw_v)?;
    if u16_raw.op != Opcode::VecShuffle || ctx.result_ty(u16_raw) != TypeId::V128_I8 {
        return None;
    }
    let r1ops = ctx.func.inst_raw_operands(&u16_raw);
    let (as_v8_v, z8_v) = (ValueId::new(*r1ops.first()?), ValueId::new(*r1ops.get(1)?));
    if !is_zero_vec_any_block(ctx, z8_v) {
        return None;
    }
    let sm1 = ctx.func.aux_shuffles.get(u16_raw.aux as usize)?.as_slice();
    if sm1.len() != 16 {
        return None;
    }
    // Low 8 bytes of `u16_raw` must be `[b0, 0, b1, 0, b2, 0, b3, 0]`.
    for i in 0..4usize {
        if usize::from(sm1[i * 2]) != i || sm1[i * 2 + 1] < 16 {
            return None;
        }
    }
    if ctx.total_uses.get(as_v8_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let as_v8 = ctx.same_block_def(as_v8_v)?;
    if as_v8.op != Opcode::Bitcast {
        return None;
    }
    let splat32_v = ValueId::new(*ctx.func.inst_raw_operands(&as_v8).first()?);
    if ctx.total_uses.get(splat32_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let splat32 = ctx.same_block_def(splat32_v)?;
    if splat32.op != Opcode::VecSplat || ctx.result_ty(splat32) != TypeId::V128_I32 {
        return None;
    }
    let raw32_v = ValueId::new(*ctx.func.inst_raw_operands(&splat32).first()?);
    if ctx.total_uses.get(raw32_v.index()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let raw32 = ctx.same_block_def(raw32_v)?;
    if raw32.op != Opcode::Load
        || raw32.flags.contains(InstFlags::VOLATILE)
        || ctx.result_ty(raw32) != TypeId::I32
    {
        return None;
    }
    let ptr = ValueId::new(*ctx.func.inst_raw_operands(&raw32).first()?);
    Some(ZextLoadMatch {
        width: VecWidth::V128,
        src_lane: LaneType::I8,
        dst_lane: LaneType::I32,
        ptr,
        load_val: raw32_v,
        fused_vals: [raw32_v, splat32_v, as_v8_v, u16_raw_v, u16_v],
        fused_count: 5,
    })
}

fn no_intervening_mem_writes(
    ctx: &LowerCtx<'_>,
    inst_ids: &[InstId],
    load_val: ValueId,
    root_pos: usize,
) -> bool {
    let Some(load_pos) = inst_ids[..root_pos]
        .iter()
        .position(|&id| ctx.func.insts[id.index()].result == load_val)
    else {
        return false;
    };
    inst_ids[(load_pos + 1)..root_pos]
        .iter()
        .all(|&id| is_pure_or_nonvolatile_load(ctx.func.insts[id.index()]))
}

/// Marks single-use SIMD instructions fused into `VecSelect` min/max or `VecLoadZext`
/// within the current basic block so their dead intermediate steps are skipped.
pub(super) fn mark_fused_simd_insts(ctx: &mut LowerCtx<'_>, inst_ids: &[InstId]) {
    for (pos, &iid) in inst_ids.iter().enumerate() {
        let inst = ctx.func.insts[iid.index()];
        if inst.op == Opcode::VecSelect
            && let Some((mask_v, ..)) = match_vec_minmax(ctx, inst)
        {
            ctx.fused_select_conds.insert(mask_v);
        } else if let Some(m) = match_v256_byte_zext_load(ctx, inst)
            .or_else(|| match_v128_byte_zext_load(ctx, inst))
            && no_intervening_mem_writes(ctx, inst_ids, m.load_val, pos)
        {
            for &v in &m.fused_vals[..m.fused_count] {
                ctx.fused_select_conds.insert(v);
            }
        }
    }
    super::simd::simd_ptest::mark_fused_movemask_and_ptest(ctx, inst_ids);
}

/// Lowers a previously marked fused zero-extending byte load to `MKind::VecLoadZext`.
pub(super) fn try_lower_vec_load_zext(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    matched: Option<ZextLoadMatch>,
) -> Result<bool, CodegenError> {
    let Some(m) = matched else {
        return Ok(false);
    };
    if !ctx.fused_select_conds.contains(&m.load_val) {
        return Ok(false);
    }
    let (addr, mut mops) = ctx.lower_addr(m.ptr)?;
    let dst = ctx.val_reg(inst.result)?;
    mops.push(def_any(dst));
    ctx.vcode.push_inst(
        MKind::VecLoadZext {
            width: m.width,
            src_lane: m.src_lane,
            dst_lane: m.dst_lane,
            addr,
        },
        &mops,
    );
    Ok(true)
}

/// Extracts a uniform constant integer lane value from a `ConstVec` or `VecSplat(ConstInt)`.
pub(super) fn uniform_const_vec_lane(ctx: &LowerCtx<'_>, v: ValueId, lane: LaneType) -> Option<u64> {
    let def = def_inst_any_block(ctx, v)?;
    match def.op {
        Opcode::ConstZero => Some(0),
        Opcode::VecSplat => {
            let s = ValueId::new(*ctx.func.inst_raw_operands(&def).first()?);
            ctx.const_int_val(s).map(|c| c as u64)
        }
        Opcode::ConstVec => {
            let ConstData::Vec { bytes, len } = ctx.func.aux_consts.get(def.ops_start as usize)? else {
                return None;
            };
            let n = *len as usize;
            let lb = lane.bytes() as usize;
            if n < lb || !n.is_multiple_of(lb) {
                return None;
            }
            let first = &bytes[..lb];
            if !bytes[..n].chunks_exact(lb).all(|c| c == first) {
                return None;
            }
            let mut val = 0u64;
            for (i, &b) in first.iter().enumerate() {
                val |= u64::from(b) << (i * 8);
            }
            Some(val)
        }
        _ => None,
    }
}

/// Lowers constant-count per-lane vector shifts (`Shl`/`LShr`/`AShr` on `I16`/`I32`/`I64`)
/// into `MKind::VecShiftImm`, avoiding `.rodata` masks and 62-insn barrel-shifter fallbacks.
pub(super) fn try_lower_vec_shift_imm(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    width: VecWidth,
    lane: LaneType,
) -> Result<bool, CodegenError> {
    if !matches!(width, VecWidth::V128 | VecWidth::V256) {
        return Ok(false);
    }
    if width == VecWidth::V256 && !ctx.features.supports_avx2() {
        return Ok(false);
    }
    let op = match (inst.op, lane) {
        (Opcode::Shl, LaneType::I8 | LaneType::I16 | LaneType::I32 | LaneType::I64) => VecArithOp::Shl,
        (Opcode::LShr, LaneType::I8 | LaneType::I16 | LaneType::I32 | LaneType::I64) => VecArithOp::LShr,
        (Opcode::AShr, LaneType::I16 | LaneType::I32 | LaneType::I64) => VecArithOp::AShr,
        _ => return Ok(false),
    };
    let ops = ctx.func.inst_raw_operands(&inst);
    let Some(c) = uniform_const_vec_lane(ctx, ValueId::new(ops[1]), lane) else {
        return Ok(false);
    };
    let lane_bits = (lane.bytes() as u8) * 8;
    let imm = (c as u8) & (lane_bits - 1);
    let a = ctx.val_reg(ValueId::new(ops[0]))?;
    let dst = ctx.val_reg(inst.result)?;
    let d = if ctx.features.supports_avx() { def_any(dst) } else { def_tied(dst, 0) };
    ctx.vcode.push_inst(
        MKind::VecShiftImm { op, width, lane, imm },
        &[use_any(a), d],
    );
    Ok(true)
}

/// If every 64-bit lane of `v` has its upper 32 bits provably zero, returns the value
/// whose low 32-bit halves carry the lane values (peeling `And(x, 0x0000_0000_FFFF_FFFF)`
/// directly because `(v)pmuludq` ignores bits 32..63).
fn peel_vec_u32_in_i64(ctx: &LowerCtx<'_>, v: ValueId) -> Option<ValueId> {
    let def = def_inst_any_block(ctx, v)?;
    match def.op {
        Opcode::ConstZero => Some(v),
        Opcode::ConstVec => {
            let ConstData::Vec { bytes, len } = ctx.func.aux_consts.get(def.ops_start as usize)? else {
                return None;
            };
            let n = *len as usize;
            if n < 8 || !n.is_multiple_of(8) {
                return None;
            }
            bytes[..n]
                .as_chunks::<8>()
                .0
                .iter()
                .all(|&c| u64::from_le_bytes(c) <= u64::from(u32::MAX))
                .then_some(v)
        }
        Opcode::VecSplat => {
            let s = ValueId::new(*ctx.func.inst_raw_operands(&def).first()?);
            ctx.const_int_val(s)
                .is_some_and(|c| c <= u128::from(u32::MAX))
                .then_some(v)
        }
        Opcode::LShr => {
            let ops = ctx.func.inst_raw_operands(&def);
            let c = uniform_const_vec_lane(ctx, ValueId::new(*ops.get(1)?), LaneType::I64)?;
            ((c & 63) >= 32).then_some(v)
        }
        Opcode::And => {
            let ops = ctx.func.inst_raw_operands(&def);
            if ops.len() < 2 {
                return None;
            }
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if uniform_const_vec_lane(ctx, b, LaneType::I64) == Some(u64::from(u32::MAX)) {
                return Some(a);
            }
            if uniform_const_vec_lane(ctx, a, LaneType::I64) == Some(u64::from(u32::MAX)) {
                return Some(b);
            }
            None
        }
        _ => None,
    }
}

/// Peels a sign-extending 32-in-64 vector value on `V128_I64` / `V256_I64` so `(v)pmuldq`
/// can multiply its low signed 32-bit lanes directly (e.g. `AShr(Shl(x, 32), 32)`).
fn peel_vec_s32_in_i64(ctx: &LowerCtx<'_>, v: ValueId) -> Option<ValueId> {
    let meta = ctx.func.value_meta(v)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let def = *ctx.func.insts.get(meta.def as usize)?;
    match def.op {
        Opcode::ConstZero => Some(v),
        Opcode::ConstVec => {
            let ConstData::Vec { bytes, .. } = *ctx.func.aux_consts.get(def.ops_start as usize)? else {
                return None;
            };
            let (_, _, lanes) = ctx.val_ty(v).vec_info()?;
            for lane in 0..usize::from(lanes) {
                let raw = i64::from_le_bytes(bytes[lane * 8..(lane + 1) * 8].try_into().ok()?);
                if raw != i64::from(raw as i32) {
                    return None;
                }
            }
            Some(v)
        }
        Opcode::VecSplat => {
            let s = ValueId::new(*ctx.func.inst_raw_operands(&def).first()?);
            let raw = ctx.const_int_val(s)? as i64;
            (raw == i64::from(raw as i32)).then_some(v)
        }
        Opcode::AShr => {
            let ops = ctx.func.inst_raw_operands(&def);
            if ops.len() < 2
                || uniform_const_vec_lane(ctx, ValueId::new(ops[1]), LaneType::I64) != Some(32)
            {
                return None;
            }
            let inner_v = ValueId::new(ops[0]);
            let imeta = ctx.func.value_meta(inner_v)?;
            if imeta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                return None;
            }
            let idef = *ctx.func.insts.get(imeta.def as usize)?;
            if idef.op == Opcode::Shl {
                let iops = ctx.func.inst_raw_operands(&idef);
                if iops.len() >= 2
                    && uniform_const_vec_lane(ctx, ValueId::new(iops[1]), LaneType::I64) == Some(32)
                {
                    return Some(ValueId::new(iops[0]));
                }
            }
            None
        }
        _ => None,
    }
}

/// Lowers `V128_I64` / `V256_I64` `Opcode::Mul` whose operands both have zero upper 32-bit
/// halves to `(v)pmuludq` (`MulLow32To64`) or sign-extended 32-bit lanes to `(v)pmuldq`
/// (`MulLowS32To64`).
pub(super) fn try_lower_vec_mul_u32_to_u64(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    width: VecWidth,
    lane: LaneType,
) -> Result<bool, CodegenError> {
    if inst.op != Opcode::Mul
        || lane != LaneType::I64
        || !matches!(width, VecWidth::V128 | VecWidth::V256)
        || (width == VecWidth::V256 && !ctx.features.supports_avx2())
    {
        return Ok(false);
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    let (lhs_v, rhs_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let (av, bv, op) = if let (Some(av), Some(bv)) = (
        peel_vec_u32_in_i64(ctx, lhs_v),
        peel_vec_u32_in_i64(ctx, rhs_v),
    ) {
        (av, bv, VecArithOp::MulLow32To64)
    } else if ((width == VecWidth::V128 && (ctx.features.sse41 || ctx.features.supports_avx()))
        || (width == VecWidth::V256 && ctx.features.supports_avx2()))
        && let (Some(av), Some(bv)) = (
            peel_vec_s32_in_i64(ctx, lhs_v),
            peel_vec_s32_in_i64(ctx, rhs_v),
        )
    {
        (av, bv, VecArithOp::MulLowS32To64)
    } else {
        return Ok(false);
    };
    let a = ctx.val_reg(av)?;
    let b = ctx.val_reg(bv)?;
    let dst = ctx.val_reg(inst.result)?;
    let d = if ctx.features.supports_avx() { def_any(dst) } else { def_tied(dst, 0) };
    ctx.vcode.push_inst(
        MKind::VecArith { op, width, lane },
        &[use_any(a), use_any(b), d],
    );
    Ok(true)
}

/// Rewrites constant-operand unsigned vector `Ult`/`Ugt` into `Ule`/`Uge` with each lane
/// adjusted by `-/+ 1` (when no lane overflows/underflows) on `I8` (SSE2+) and `I16`/`I32`
/// (SSE4.1+/AVX2), enabling 2-instruction `(v)pmaxu`/`(v)pminu` + `(v)pcmpeq` with zero
/// `0x80` sign-bias loads and zero `VEC_SCRATCH` clobber.
pub(super) fn try_lower_vec_icmp_const_unsigned(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
    width: VecWidth,
    lane: LaneType,
    pred: wz_ir::ICmpPred,
) -> Result<bool, CodegenError> {
    use wz_ir::ICmpPred;
    if !matches!(width, VecWidth::V128 | VecWidth::V256)
        || !matches!(pred, ICmpPred::Ult | ICmpPred::Ugt)
        || !(lane == LaneType::I8
            || ((ctx.features.sse41 || ctx.features.supports_avx())
                && matches!(lane, LaneType::I16 | LaneType::I32)))
    {
        return Ok(false);
    }
    let ops = ctx.func.inst_raw_operands(&inst);
    let (lhs_v, rhs_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let nbytes = width.bytes() as usize;
    let extract_const_bytes = |v: ValueId| -> Option<[u8; 64]> {
        let meta = ctx.func.value_meta(v)?;
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            return None;
        }
        let def = *ctx.func.insts.get(meta.def as usize)?;
        match def.op {
            Opcode::ConstZero => Some([0u8; 64]),
            Opcode::ConstVec => {
                let ConstData::Vec { bytes, .. } = *ctx.func.aux_consts.get(def.ops_start as usize)? else {
                    return None;
                };
                if bytes.len() < nbytes {
                    return None;
                }
                let mut buf = [0u8; 64];
                buf[..nbytes].copy_from_slice(&bytes[..nbytes]);
                Some(buf)
            }
            _ => None,
        }
    };
    let adjust = |mut raw: [u8; 64], dec: bool| -> Option<[u8; 64]> {
        match lane {
            LaneType::I8 => {
                for b in &mut raw[..nbytes] {
                    *b = if dec { b.checked_sub(1)? } else { b.checked_add(1)? };
                }
            }
            LaneType::I16 => {
                for ch in raw[..nbytes].as_chunks_mut::<2>().0 {
                    let v = u16::from_le_bytes(*ch);
                    let nv = if dec { v.checked_sub(1)? } else { v.checked_add(1)? };
                    *ch = nv.to_le_bytes();
                }
            }
            LaneType::I32 => {
                for ch in raw[..nbytes].as_chunks_mut::<4>().0 {
                    let v = u32::from_le_bytes(*ch);
                    let nv = if dec { v.checked_sub(1)? } else { v.checked_add(1)? };
                    *ch = nv.to_le_bytes();
                }
            }
            _ => return None,
        }
        Some(raw)
    };
    let (var_v, adj_bytes, new_pred) = if let Some(rb) = extract_const_bytes(rhs_v) {
        let dec = pred == ICmpPred::Ult;
        let Some(adj) = adjust(rb, dec) else { return Ok(false); };
        (lhs_v, adj, if dec { ICmpPred::Ule } else { ICmpPred::Uge })
    } else if let Some(lb) = extract_const_bytes(lhs_v) {
        // `c < y` <=> `y >= c + 1`; `c > y` <=> `y <= c - 1`.
        let dec = pred == ICmpPred::Ugt;
        let Some(adj) = adjust(lb, dec) else { return Ok(false); };
        (rhs_v, adj, if dec { ICmpPred::Ule } else { ICmpPred::Uge })
    } else {
        return Ok(false);
    };
    let a = ctx.val_reg(var_v)?;
    let vcls = if width == VecWidth::V256 {
        wz_regalloc::RegClass::Vec256
    } else {
        wz_regalloc::RegClass::Vec128
    };
    let c_reg = ctx.vcode.new_vreg(vcls);
    ctx.vcode.push_inst(
        MKind::VecConst { width, fp: false, bytes: Box::new(adj_bytes) },
        &[def_any(c_reg)],
    );
    let dst = ctx.val_reg(inst.result)?;
    let d = if ctx.features.supports_avx() { def_any(dst) } else { def_tied(dst, 0) };
    ctx.vcode.push_inst(
        MKind::VecCmp {
            width,
            lane,
            pred: crate::vcode::VecCmpPred::Int(new_pred),
        },
        &[use_any(a), use_any(c_reg), d],
    );
    Ok(true)
}
