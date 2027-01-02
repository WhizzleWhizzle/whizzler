//! 128-bit NEON SIMD, DotProd, Movemask, and multi-chunk `V256`/`V512` lowering
//! (`05-wz-regalloc-and-arm64.md` §6.7).
//!
//! Supports all six baseline lane types (`i8`, `i16`, `i32`, `i64`, `f32`, `f64`)
//! across `V128` (1 NEON reg), `V256` (2 NEON regs), and `V512` (4 NEON regs).
//! `F16` vectors fail closed cleanly with [`CodegenError::unsupported`].

use wz_ir::{
    BlockId, ConstData, FCmpPred, ICmpPred, Inst, InstFlags, InstId, LaneType, Opcode, TypeId,
    ValueId, VecWidth,
};
use wz_regalloc::{Constraint, Operand, RematKind, VReg};

use super::Lower;
use super::float::exact_pow2_recip_bits;
use crate::CodegenError;
use crate::enc::{
    A64Inst, Cond, DataProc1Op, ElemSize, FpSize, FpUnaryOp, LogicOp, Shift, Size, VArr,
    VReg as PhysVReg, VecAcrossOp, VecBinOp, VecIndexedOp, VecShiftOp, VecUnOp,
};
use crate::regs::{VEC_INDEXED_H_REG, VEC_STRUCT_BASE, VEC_TBL2_HI, VEC_TBL2_LO, pv};
use crate::vcode::{MKind, OpList, def_fixed, use_fixed};

/// Extracts `(VArr, LaneType, total_lanes, chunk_lanes, chunks)` for any
/// NEON vector storage/data-movement type (including `F16` vectors as `.8h` Q registers).
pub(crate) fn vec_storage_info(ty: TypeId) -> Result<(VArr, LaneType, u8, u8, usize), CodegenError> {
    let Some((width, lane, lanes)) = ty.vec_info() else {
        return Err(CodegenError::unsupported(&format!("non-vector SIMD type {ty}")));
    };
    let chunks = match width {
        VecWidth::V128 => 1usize,
        VecWidth::V256 => 2usize,
        VecWidth::V512 => 4usize,
    };
    let (arr, chunk_lanes) = match lane {
        LaneType::I8 => (VArr::B16, 16u8),
        LaneType::I16 | LaneType::F16 => (VArr::H8, 8u8),
        LaneType::I32 | LaneType::F32 => (VArr::S4, 4u8),
        LaneType::I64 | LaneType::F64 => (VArr::D2, 2u8),
    };
    Ok((arr, lane, lanes, chunk_lanes, chunks))
}

/// Extracts `(VArr, LaneType, total_lanes, chunk_lanes, chunks)` for a supported NEON
/// vector arithmetic type (`V128` = 1 chunk, `V256` = 2 chunks, `V512` = 4 chunks).
/// Fails closed on `F16` and non-vector types.
pub(crate) fn vec_neon_info(ty: TypeId) -> Result<(VArr, LaneType, u8, u8, usize), CodegenError> {
    let (arr, lane, lanes, chunk_lanes, chunks) = vec_storage_info(ty)?;
    if lane == LaneType::F16 {
        return Err(CodegenError::unsupported(&format!("FP16 vector type {ty}")));
    }
    Ok((arr, lane, lanes, chunk_lanes, chunks))
}

fn elem_size(lane: LaneType) -> ElemSize {
    match lane {
        LaneType::I8 => ElemSize::B,
        LaneType::I16 | LaneType::F16 => ElemSize::H,
        LaneType::I32 | LaneType::F32 => ElemSize::S,
        LaneType::I64 | LaneType::F64 => ElemSize::D,
    }
}

/// Matched indexed-lane source for `VecIndexed` (`mul`/`mla`/`mls`/`fmul`/`fmla`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct VecIndexedSrc {
    pub src_vec: ValueId,
    pub src_chunk: usize,
    pub index: u8,
    pub is_scalar_fp: bool,
    pub fused: [Option<ValueId>; 2],
}

/// Planned NEON interleaving structure load (`ld2`/`ld3`/`ld4`).
#[derive(Clone, Debug)]
pub(crate) struct VecStructLoadPlan {
    pub arr: VArr,
    pub n: u8,
    pub base_ptr: ValueId,
    /// Optional SSA `ValueId` bound to each deinterleaved field `0..n`.
    pub fields: [Option<ValueId>; 4],
}

/// Planned NEON interleaving structure store (`st2`/`st3`/`st4`).
#[derive(Clone, Debug)]
pub(crate) struct VecStructStorePlan {
    pub arr: VArr,
    pub n: u8,
    pub base_ptr: ValueId,
    /// Source vector `ValueId` for each interleaved field `0..n`.
    pub fields: [ValueId; 4],
}

/// Matches a non-zero single shifted byte in `i16`/`i32` for NEON `orr`/`bic` immediate.
fn match_vec_imm_orr_bic(arr: VArr, val: u64) -> Option<(VArr, u8, u8)> {
    match arr {
        VArr::H8 | VArr::H4 => {
            let h = val as u16;
            if h == 0 {
                return None;
            }
            if (h & 0x00FF) == h {
                Some((arr, h as u8, 0))
            } else if (h & 0xFF00) == h {
                Some((arr, (h >> 8) as u8, 8))
            } else {
                None
            }
        }
        VArr::S4 | VArr::S2 => {
            let w = val as u32;
            if w == 0 {
                return None;
            }
            for shift in [0u8, 8, 16, 24] {
                let mask = 0xFFu32 << shift;
                if (w & mask) == w {
                    return Some((arr, (w >> shift) as u8, shift));
                }
            }
            None
        }
        _ => None,
    }
}

/// Matches a splatted `i16`/`i32` integer constant encodable as a single NEON
/// `movi`/`mvni` instruction (avoids `mov w, #k; dup v.arr, w` GPR<->NEON bounce).
fn match_vec_movi_imm(lane: LaneType, bits: u64) -> Option<(VArr, u8, u8, bool)> {
    match lane {
        LaneType::I16 => {
            let h = bits as u16;
            for (val, invert) in [(h, false), (!h, true)] {
                if (val & 0x00FF) == val {
                    return Some((VArr::H8, val as u8, 0, invert));
                }
                if (val & 0xFF00) == val {
                    return Some((VArr::H8, (val >> 8) as u8, 8, invert));
                }
            }
            None
        }
        LaneType::I32 => {
            let w = bits as u32;
            for (val, invert) in [(w, false), (!w, true)] {
                for shift in [0u8, 8, 16, 24] {
                    let mask = 0xFFu32 << shift;
                    if (val & mask) == val {
                        return Some((VArr::S4, (val >> shift) as u8, shift, invert));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Expands an integer `VecSplat(const)` into its 16-byte pattern whenever it can
/// be materialized by a single NEON `movi`/`mvni` (byte-repeated, `i16`, or `i32`).
pub(crate) fn vec_splat_const_bytes(lane: LaneType, bits: u64) -> Option<[u8; 16]> {
    if !lane.is_int() {
        return None;
    }
    let lb = lane.bytes() as usize;
    let le = bits.to_le_bytes();
    if le[..lb].iter().all(|&b| b == le[0]) {
        return Some([le[0]; 16]);
    }
    if match_vec_movi_imm(lane, bits).is_some() {
        let mut out = [0u8; 16];
        for chunk in out.chunks_exact_mut(lb) {
            chunk.copy_from_slice(&le[..lb]);
        }
        return Some(out);
    }
    None
}

/// Recognizes a 16-byte constant encodable as a single NEON `movi`/`mvni` instruction
/// (all-zero, byte-repeated, or repeated `i16`/`i32` lane pattern).
pub(crate) fn match_vec_movi_bytes(bytes: [u8; 16]) -> Option<(VArr, u8, u8, bool)> {
    if bytes == [0u8; 16] {
        return Some((VArr::D2, 0, 0, false));
    }
    if bytes.iter().all(|&b| b == bytes[0]) {
        return Some((VArr::B16, bytes[0], 0, false));
    }
    let h0 = u16::from_le_bytes([bytes[0], bytes[1]]);
    if bytes
        .as_chunks::<2>()
        .0
        .iter()
        .all(|&c| u16::from_le_bytes(c) == h0)
        && let Some(m) = match_vec_movi_imm(LaneType::I16, u64::from(h0))
    {
        return Some(m);
    }
    let w0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if bytes
        .as_chunks::<4>()
        .0
        .iter()
        .all(|&c| u32::from_le_bytes(c) == w0)
        && let Some(m) = match_vec_movi_imm(LaneType::I32, u64::from(w0))
    {
        return Some(m);
    }
    None
}

/// Returns `true` if `v` is guaranteed to hold all-zeros (`0x00..00`) or
/// all-ones (`0xFF..FF`) in every vector lane (`ICmp`/`FCmp` and bitwise
/// combinations thereof).
pub(crate) fn is_vec_cmp_mask(l: &Lower<'_>, v: ValueId) -> bool {
    is_vec_cmp_mask_depth(l, v, 0)
}

fn is_vec_cmp_mask_depth(l: &Lower<'_>, v: ValueId, depth: u32) -> bool {
    if depth > 4 || !l.ty(v).is_vec() {
        return false;
    }
    let Some(def) = l.def_inst(v) else {
        return false;
    };
    match def.op {
        Opcode::ICmp | Opcode::FCmp => true,
        Opcode::Not => {
            let ops = l.f.inst_raw_operands(def);
            !ops.is_empty() && is_vec_cmp_mask_depth(l, ValueId::new(ops[0]), depth + 1)
        }
        Opcode::And | Opcode::Or | Opcode::Xor => {
            let ops = l.f.inst_raw_operands(def);
            ops.len() >= 2
                && is_vec_cmp_mask_depth(l, ValueId::new(ops[0]), depth + 1)
                && is_vec_cmp_mask_depth(l, ValueId::new(ops[1]), depth + 1)
        }
        _ => false,
    }
}

impl Lower<'_> {
    // --------------------------------------------------------- helpers

    pub(crate) fn vconst(&mut self, bytes: [u8; 16]) -> VReg {
        if !self.is_o0
            && !self.cfg.blocks[self.cur as usize].cold
            && let Some(entries) = self.hoisted_vconsts.get(&bytes)
            && let Some(&(_, r, _)) = entries.iter().find(|(def_mb, _, allowed)| {
                (self.cur == *def_mb || allowed.contains(&self.cur))
                    && self.cfg.dominates(*def_mb, self.cur)
            })
        {
            return r;
        }
        if !self.is_o0
            && let Some(&(_, r)) = self.block_vconst_cache.iter().find(|&&(b, _)| b == bytes)
        {
            return r;
        }
        let d = self.new_f();
        if bytes.iter().all(|&b| b == bytes[0]) {
            self.vc.remat[d.index()] = Some(RematKind::ConstVecByte(bytes[0]));
        }
        let mut o = OpList::default();
        o.dv(d);
        let idx = self.vc.push_vconst(bytes);
        self.emit(MKind::VConst { idx }, o);
        if !self.is_o0 {
            self.block_vconst_cache.push((bytes, d));
        }
        d
    }

    pub(super) fn vbin(&mut self, op: VecBinOp, arr: VArr, a: VReg, b: VReg) -> VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::vec(op, arr, o.dv(d), o.uv(a), o.uv(b)));
        d
    }

    fn vun(&mut self, op: VecUnOp, arr: VArr, a: VReg) -> VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::vec_un(op, arr, o.dv(d), o.uv(a)));
        d
    }

    fn vshift_imm(&mut self, op: VecShiftOp, arr: VArr, a: VReg, shift: u8) -> VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::VecShiftImm {
            op,
            arr,
            rd: o.dv(d),
            rn: o.uv(a),
            shift,
        });
        d
    }

    fn vext(&mut self, a: VReg, b: VReg, index: u8) -> VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::VecExt {
            q: true,
            rd: o.dv(d),
            rn: o.uv(a),
            rm: o.uv(b),
            index,
        });
        d
    }

    fn vtbl1(&mut self, table: VReg, indices: VReg) -> VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::VecTbl {
            q: true,
            tbx: false,
            rd: o.dv(d),
            rn: o.uv(table),
            regs: 1,
            rm: o.uv(indices),
        });
        d
    }

    fn vtbl2(&mut self, a: VReg, b: VReg, indices: VReg) -> VReg {
        let d = self.new_f();
        let table_uses = self.dedup_fixed(vec![(a, VEC_TBL2_LO), (b, VEC_TBL2_HI)]);
        let mut o = OpList::default();
        o.dv(d);
        o.raw(use_fixed(table_uses[0].0, VEC_TBL2_LO));
        o.raw(use_fixed(table_uses[1].0, VEC_TBL2_HI));
        o.raw(wz_regalloc::Operand::Use(indices, wz_regalloc::Constraint::AnyReg));
        self.emit(MKind::VecTbl2, o);
        d
    }

    fn vacross(&mut self, op: VecAcrossOp, arr: VArr, a: VReg) -> VReg {
        let d = self.new_f();
        self.real(|o| A64Inst::VecAcross {
            op,
            arr,
            rd: o.dv(d),
            rn: o.uv(a),
        });
        d
    }

    fn vumov(&mut self, elem: ElemSize, a: VReg, index: u8) -> VReg {
        let d = self.new_g();
        match (elem, index) {
            (ElemSize::D, 0) => {
                self.real(|o| A64Inst::FmovToGpr {
                    size: FpSize::D,
                    int_size: Size::X,
                    rd: o.dg(d),
                    rn: o.uv(a),
                });
            }
            (ElemSize::S, 0) => {
                self.real(|o| A64Inst::FmovToGpr {
                    size: FpSize::S,
                    int_size: Size::W,
                    rd: o.dg(d),
                    rn: o.uv(a),
                });
            }
            _ => {
                self.real(|o| A64Inst::VecUmov {
                    elem,
                    rd: o.dg(d),
                    rn: o.uv(a),
                    index,
                });
            }
        }
        d
    }

    /// `bit`: returns `(mask & t) | (~mask & f)` using a `Tied` destination on `f`.
    fn vbit(&mut self, dst_false: VReg, t: VReg, mask: VReg) -> VReg {
        let d = self.new_f();
        let mut o = OpList::default();
        let kf = o.raw(Operand::Use(dst_false, Constraint::AnyReg));
        let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kf))));
        let rn = o.uv(t);
        let rm = o.uv(mask);
        self.emit(
            MKind::Real(A64Inst::vec(
                VecBinOp::Bit,
                VArr::B16,
                PhysVReg::new(kd),
                rn,
                rm,
            )),
            o,
        );
        d
    }

    /// `bif`: returns `(~mask & f) | (mask & t)` using a `Tied` destination on `t`.
    fn vbif(&mut self, dst_true: VReg, f: VReg, mask: VReg) -> VReg {
        let d = self.new_f();
        let mut o = OpList::default();
        let kt = o.raw(Operand::Use(dst_true, Constraint::AnyReg));
        let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kt))));
        let rn = o.uv(f);
        let rm = o.uv(mask);
        self.emit(
            MKind::Real(A64Inst::vec(
                VecBinOp::Bif,
                VArr::B16,
                PhysVReg::new(kd),
                rn,
                rm,
            )),
            o,
        );
        d
    }

    /// Tied shift-right-and-insert (`sri`) / shift-right-and-accumulate (`ssra`/`usra`).
    fn vshift_tied(&mut self, op: VecShiftOp, arr: VArr, dst_acc: VReg, rn: VReg, shift: u8) -> VReg {
        let d = self.new_f();
        let mut o = OpList::default();
        let ka = o.raw(Operand::Use(dst_acc, Constraint::AnyReg));
        let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(ka))));
        let sr = o.uv(rn);
        self.emit(
            MKind::Real(A64Inst::VecShiftImm {
                op,
                arr,
                rd: PhysVReg::new(kd),
                rn: sr,
                shift,
            }),
            o,
        );
        d
    }

    /// Emits a `VecIndexed` instruction (`mul`/`mla`/`mls`/`fmul`/`fmla`/`fmls`).
    /// Enforces `rm.hw() < 16` via `VEC_INDEXED_H_REG` for `H4`/`H8`.
    fn emit_vec_indexed(
        &mut self,
        op: VecIndexedOp,
        arr: VArr,
        acc: Option<VReg>,
        rn: VReg,
        rm: VReg,
        index: u8,
    ) -> VReg {
        let d = self.new_f();
        let mut o = OpList::default();
        let rd = if let Some(racc) = acc {
            let ka = o.raw(Operand::Use(racc, Constraint::AnyReg));
            PhysVReg::new(o.raw(Operand::Def(d, Constraint::Tied(usize::from(ka)))))
        } else {
            o.dv(d)
        };
        let rn_op = o.uv(rn);
        let rm_op = if matches!(arr, VArr::H4 | VArr::H8) {
            PhysVReg::new(o.raw(use_fixed(rm, VEC_INDEXED_H_REG)))
        } else {
            o.uv(rm)
        };
        self.emit(
            MKind::Real(A64Inst::VecIndexed {
                op,
                arr,
                rd,
                rn: rn_op,
                rm: rm_op,
                index,
            }),
            o,
        );
        d
    }

    /// Matches a single-use same-block broadcast (`VecSplat` of scalar FP or `VecExtractLane`,
    /// or single-lane `VecShuffle`) usable directly as the indexed operand of `VecIndexed`.
    pub(crate) fn match_vec_indexed_src(
        &self,
        bb: BlockId,
        v: ValueId,
        arr: VArr,
        lane: LaneType,
    ) -> Option<VecIndexedSrc> {
        let valid_arr = if lane.is_float() {
            matches!(arr, VArr::S4 | VArr::D2)
        } else {
            matches!(arr, VArr::H8 | VArr::S4)
        };
        if !valid_arr || self.use_count(v) != 1 || !self.in_block(v, bb) {
            return None;
        }
        let def = self.def_inst(v)?;
        let ops = self.f.inst_raw_operands(def);
        match def.op {
            Opcode::VecSplat if !ops.is_empty() => {
                let scalar = ValueId::new(ops[0]);
                if let Some(edef) = self.def_inst(scalar)
                    && edef.op == Opcode::VecExtractLane
                    && self.use_count(scalar) == 1
                    && self.in_block(scalar, bb)
                    && let Some(&sv_raw) = self.f.inst_raw_operands(edef).first()
                {
                    let sv = ValueId::new(sv_raw);
                    if !self.is_fused(sv)
                        && let Ok((_, src_lane, src_lanes, src_cl, _)) = vec_storage_info(self.ty(sv))
                        && src_lane.bytes() == lane.bytes()
                        && edef.aux < u16::from(src_lanes)
                    {
                        return Some(VecIndexedSrc {
                            src_vec: sv,
                            src_chunk: (edef.aux / u16::from(src_cl)) as usize,
                            index: (edef.aux % u16::from(src_cl)) as u8,
                            is_scalar_fp: false,
                            fused: [Some(v), Some(scalar)],
                        });
                    }
                }
                if lane.is_float() && !self.is_fused(scalar) {
                    return Some(VecIndexedSrc {
                        src_vec: scalar,
                        src_chunk: 0,
                        index: 0,
                        is_scalar_fp: true,
                        fused: [Some(v), None],
                    });
                }
                None
            }
            Opcode::VecShuffle if ops.len() >= 2 => {
                let (_, _, lanes, cl, _) = vec_storage_info(self.ty(v)).ok()?;
                let sm = self.f.aux_shuffles.get(def.aux as usize)?;
                let mask = sm.as_slice();
                let n = usize::from(lanes);
                if mask.len() != n || !mask.iter().all(|&m| m == mask[0]) {
                    return None;
                }
                let idx = usize::from(mask[0]);
                if idx >= 2 * n {
                    return None;
                }
                let (sv, local) = if idx < n {
                    (ValueId::new(ops[0]), idx)
                } else {
                    (ValueId::new(ops[1]), idx - n)
                };
                if self.is_fused(sv) {
                    return None;
                }
                let cl_u = usize::from(cl);
                Some(VecIndexedSrc {
                    src_vec: sv,
                    src_chunk: local / cl_u,
                    index: (local % cl_u) as u8,
                    is_scalar_fp: false,
                    fused: [Some(v), None],
                })
            }
            _ => None,
        }
    }

    /// Checks that no memory-clobbering instruction appears between `earlier` and `later`
    /// in the same basic block (within a bounded scan window).
    fn no_mem_clobber_between(&self, earlier: InstId, later: InstId) -> bool {
        let mut cur = self.f.inst_links[earlier.index()].next;
        for _ in 0..32 {
            if cur == later {
                return true;
            }
            if !cur.is_valid() {
                return false;
            }
            let op = self.f.insts[cur.index()].op;
            if matches!(
                op,
                Opcode::Store
                    | Opcode::AtomicStore
                    | Opcode::AtomicRmw
                    | Opcode::AtomicCmpXchg
                    | Opcode::Fence
                    | Opcode::Memcpy
                    | Opcode::Memmove
                    | Opcode::Memset
                    | Opcode::VecMaskedStore
                    | Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::InlineAsm
            ) {
                return false;
            }
            cur = self.f.inst_links[cur.index()].next;
        }
        false
    }

    /// Matches `VecSplat(Load(ptr))` where `Load` is a single-use non-volatile scalar load
    /// in the same block with no intervening memory clobber -> NEON `ld1r`.
    pub(crate) fn match_vec_ld1r(
        &self,
        bb: BlockId,
        splat_inst: &Inst,
        scalar: ValueId,
    ) -> Option<(ValueId, ValueId)> {
        let (_, lane, _, _, chunks) = vec_storage_info(self.ty(splat_inst.result)).ok()?;
        if chunks != 1 || self.use_count(scalar) != 1 || !self.in_block(scalar, bb) {
            return None;
        }
        let ldef = self.def_inst(scalar)?;
        if ldef.op != Opcode::Load || ldef.flags.contains(InstFlags::VOLATILE) {
            return None;
        }
        if self.ty(scalar) != lane.scalar_type() {
            return None;
        }
        let ptr = ValueId::new(*self.f.inst_raw_operands(ldef).first()?);
        if self.is_fused(ptr) {
            return None;
        }
        let load_iid = InstId::new(self.f.values[scalar.index()].def);
        let splat_iid = InstId::new(self.f.values[splat_inst.result.index()].def);
        if !self.no_mem_clobber_between(load_iid, splat_iid) {
            return None;
        }
        Some((scalar, ptr))
    }

    /// `bsl`: returns `(mask & t) | (~mask & f)` using a `Tied` destination on `mask`.
    pub(super) fn vbsl(&mut self, mask: VReg, t: VReg, f: VReg) -> VReg {
        let d = self.new_f();
        let mut o = OpList::default();
        let km = o.raw(Operand::Use(mask, Constraint::AnyReg));
        let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(km))));
        let rn = o.uv(t);
        let rm = o.uv(f);
        self.emit(
            MKind::Real(A64Inst::vec(
                VecBinOp::Bsl,
                VArr::B16,
                PhysVReg::new(kd),
                rn,
                rm,
            )),
            o,
        );
        d
    }

    /// Detects if `v` is a splat of a compile-time integer constant (via `VecSplat`,
    /// `ConstVec` with all lanes equal, or `Bitcast` wrapping one).
    fn const_splat_u64(&self, v: ValueId, lane: LaneType) -> Option<u64> {
        self.const_splat_u64_depth(v, lane, 0)
    }

    fn const_splat_u64_depth(&self, v: ValueId, lane: LaneType, depth: u32) -> Option<u64> {
        if depth > 4 {
            return None;
        }
        let def = self.def_inst(v)?;
        match def.op {
            Opcode::Bitcast => {
                let inner = ValueId::new(*self.f.inst_raw_operands(def).first()?);
                if self.ty(inner).is_vec() {
                    self.const_splat_u64_depth(inner, lane, depth + 1)
                } else {
                    None
                }
            }
            Opcode::VecSplat => {
                let s = ValueId::new(*self.f.inst_raw_operands(def).first()?);
                let c = self.const_int(s)? as u64;
                let (_, src_lane, _, _, _) = vec_storage_info(self.ty(v)).ok()?;
                let src_lb = src_lane.bytes() as usize;
                let dst_lb = lane.bytes() as usize;
                if src_lb == 0 || src_lb > 8 || dst_lb == 0 || dst_lb > 8 {
                    return None;
                }
                if src_lb == dst_lb {
                    return Some(c);
                }
                let src_bytes = c.to_le_bytes();
                let mut buf = [0u8; 16];
                for chunk in buf.chunks_exact_mut(src_lb) {
                    chunk.copy_from_slice(&src_bytes[..src_lb]);
                }
                let first = &buf[..dst_lb];
                if buf.chunks_exact(dst_lb).all(|ch| ch == first) {
                    let mut tmp = [0u8; 8];
                    tmp[..dst_lb].copy_from_slice(first);
                    Some(u64::from_le_bytes(tmp))
                } else {
                    None
                }
            }
            Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => Some(0),
            Opcode::ConstVec => {
                let ConstData::Vec { bytes, len } = self.f.aux_consts[def.ops_start as usize]
                else {
                    return None;
                };
                let nbytes = usize::from(len);
                if !matches!(nbytes, 16 | 32 | 64) {
                    return None;
                }
                let lb = lane.bytes() as usize;
                let first = &bytes[..lb];
                if bytes[..nbytes].chunks_exact(lb).all(|ch| ch == first) {
                    let mut tmp = [0u8; 8];
                    tmp[..lb].copy_from_slice(first);
                    Some(u64::from_le_bytes(tmp))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Detects if a 128-bit vector `v` holds a constant splat in its low 64 bits
    /// (with zeros in bits `64..127`), e.g. `Bitcast(VecInsertLane(ConstZero, ConstInt(packed), 0), _)`.
    fn const_splat_low64_u64(&self, v: ValueId, lane: LaneType) -> Option<u64> {
        let mut cur = v;
        for _ in 0..4 {
            let def = self.def_inst(cur)?;
            match def.op {
                Opcode::Bitcast => {
                    let inner = ValueId::new(*self.f.inst_raw_operands(def).first()?);
                    if self.ty(inner).is_vec() {
                        cur = inner;
                    } else {
                        return None;
                    }
                }
                Opcode::VecInsertLane if def.aux == 0 => {
                    let ops = self.f.inst_raw_operands(def);
                    if ops.len() < 2 {
                        return None;
                    }
                    let base = ValueId::new(ops[0]);
                    let scalar = ValueId::new(ops[1]);
                    if !self.is_vec_const_zero(base) {
                        return None;
                    }
                    let Some((VecWidth::V128, LaneType::I64, _)) = self.ty(base).vec_info() else {
                        return None;
                    };
                    let packed = self.const_int(scalar)? as u64;
                    let lb = lane.bytes() as usize;
                    if lb == 0 || lb > 8 || 8 % lb != 0 {
                        return None;
                    }
                    let lo64 = packed.to_le_bytes();
                    let first = &lo64[..lb];
                    if lo64.chunks_exact(lb).all(|ch| ch == first) {
                        let mut tmp = [0u8; 8];
                        tmp[..lb].copy_from_slice(first);
                        return Some(u64::from_le_bytes(tmp));
                    }
                    return None;
                }
                Opcode::ConstVec => {
                    let ConstData::Vec { bytes, len } = self.f.aux_consts[def.ops_start as usize]
                    else {
                        return None;
                    };
                    if usize::from(len) != 16 || !bytes[8..16].iter().all(|&b| b == 0) {
                        return None;
                    }
                    let lb = lane.bytes() as usize;
                    if lb == 0 || lb > 8 || 8 % lb != 0 {
                        return None;
                    }
                    let first = &bytes[..lb];
                    if bytes[..8].chunks_exact(lb).all(|ch| ch == first) {
                        let mut tmp = [0u8; 8];
                        tmp[..lb].copy_from_slice(first);
                        return Some(u64::from_le_bytes(tmp));
                    }
                    return None;
                }
                _ => return None,
            }
        }
        None
    }

    /// Conservatively returns `true` when bits `64..127` of a 128-bit vector are provably zero.
    fn is_vec_upper_64_zero(&self, v: ValueId) -> bool {
        self.is_vec_upper_64_zero_depth(v, 0)
    }

    fn is_vec_upper_64_zero_depth(&self, v: ValueId, depth: u32) -> bool {
        if depth > 4 {
            return false;
        }
        let Some((VecWidth::V128, _, _)) = self.ty(v).vec_info() else {
            return false;
        };
        let Some(def) = self.def_inst(v) else {
            return false;
        };
        match def.op {
            Opcode::ConstZero => true,
            Opcode::ConstVec => matches!(
                self.f.aux_consts.get(def.ops_start as usize),
                Some(ConstData::Vec { bytes, len })
                    if usize::from(*len) == 16 && bytes[8..16].iter().all(|&b| b == 0)
            ),
            Opcode::Bitcast => self
                .f
                .inst_raw_operands(def)
                .first()
                .is_some_and(|&r| self.is_vec_upper_64_zero_depth(ValueId::new(r), depth + 1)),
            Opcode::VecInsertLane if def.aux == 0 => self
                .f
                .inst_raw_operands(def)
                .first()
                .is_some_and(|&r| self.is_vec_const_zero(ValueId::new(r))),
            Opcode::And => {
                let ops = self.f.inst_raw_operands(def);
                ops.len() >= 2
                    && (self.is_vec_upper_64_zero_depth(ValueId::new(ops[0]), depth + 1)
                        || self.is_vec_upper_64_zero_depth(ValueId::new(ops[1]), depth + 1))
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr => self
                .f
                .inst_raw_operands(def)
                .first()
                .is_some_and(|&r| self.is_vec_upper_64_zero_depth(ValueId::new(r), depth + 1)),
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Or | Opcode::Xor => {
                let ops = self.f.inst_raw_operands(def);
                ops.len() >= 2
                    && self.is_vec_upper_64_zero_depth(ValueId::new(ops[0]), depth + 1)
                    && self.is_vec_upper_64_zero_depth(ValueId::new(ops[1]), depth + 1)
            }
            Opcode::InlineAsm => self.inline_asm_zeros_upper_64(def),
            _ => false,
        }
    }

    /// O(1) check for the `wrap_v128_low64` pattern where a single-use `V128` result is
    /// consumed solely by `VecExtractLane(Bitcast*(res, V128_I64), 0)` in the same block.
    fn res_only_low64_used_in_block(&self, res: ValueId) -> bool {
        if self.use_count(res) != 1 {
            return false;
        }
        let def_idx = self.f.values[res.index()].def as usize;
        let Some(start_link) = self.f.inst_links.get(def_idx) else {
            return false;
        };
        let mut cur = res;
        let mut iid = start_link.next;
        for _ in 0..8 {
            if !iid.is_valid() {
                return false;
            }
            let inst = &self.f.insts[iid.index()];
            let ops = self.f.inst_raw_operands(inst);
            if inst.op == Opcode::Bitcast && ops.first() == Some(&cur.raw()) {
                if !inst.result.is_valid() || self.use_count(inst.result) != 1 {
                    return false;
                }
                cur = inst.result;
            } else if inst.op == Opcode::VecExtractLane
                && inst.aux == 0
                && ops.first() == Some(&cur.raw())
                && matches!(self.ty(cur).vec_info(), Some((VecWidth::V128, LaneType::I64, _)))
            {
                return true;
            }
            iid = self.f.inst_links[iid.index()].next;
        }
        false
    }

    // --------------------------------------------------- constants & lanes

    pub(crate) fn lower_const_vec(&mut self, inst: &Inst, res: ValueId) -> Result<(), CodegenError> {
        let (_, _, _, _, chunks) = vec_storage_info(self.ty(res))?;
        let ConstData::Vec { bytes, len } = self.f.aux_consts[inst.ops_start as usize] else {
            return Err(CodegenError::new("wz-arm64: malformed ConstVec".into()));
        };
        if usize::from(len) != chunks * 16 {
            return Err(CodegenError::unsupported(&format!(
                "ConstVec of length {len} bytes"
            )));
        }
        let mut out = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let mut arr = [0u8; 16];
            arr.copy_from_slice(&bytes[c * 16..(c + 1) * 16]);
            out.push(self.vconst(arr));
        }
        self.set(res, out);
        Ok(())
    }

    pub(crate) fn lower_vec_splat(
        &mut self,
        scalar: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_storage_info(self.ty(res))?;
        // Fold `VecSplat(Load(ptr))` -> single NEON `ld1r {vD.<arr>}, [xPtr]`.
        if let Some(inst) = self.def_inst(res)
            && let Some((_, ptr)) = self.match_vec_ld1r(self.cur_ir(), inst, scalar)
        {
            let rptr = self.reg(ptr)?;
            let d = self.new_f();
            self.real(|o| A64Inst::VecLd1r {
                arr,
                rt: o.dv(d),
                rn: o.ug(rptr),
                post: None,
            });
            self.set(res, vec![d; chunks]);
            return Ok(());
        }
        // Avoid GPR<->NEON round-trip when splatting a lane extracted from another vector.
        if let Some(def) = self.def_inst(scalar)
            && def.op == Opcode::VecExtractLane
            && let Some(&sv_raw) = self.f.inst_raw_operands(def).first()
        {
            let sv = ValueId::new(sv_raw);
            if !self.is_fused(sv)
                && let Ok((_, src_lane, src_lanes, src_cl, _)) = vec_storage_info(self.ty(sv))
                && src_lane.bytes() == lane.bytes()
                && def.aux < u16::from(src_lanes)
            {
                let chunk = (def.aux / u16::from(src_cl)) as usize;
                let idx = (def.aux % u16::from(src_cl)) as u8;
                let rv = self.regs(sv)?[chunk];
                let d = self.new_f();
                self.real(|o| A64Inst::VecDupElement {
                    arr,
                    rd: o.dv(d),
                    rn: o.uv(rv),
                    index: idx,
                });
                self.set(res, vec![d; chunks]);
                return Ok(());
            }
        }
        if lane.is_int() && let Some(c) = self.const_int(scalar) && let Some(bytes) = vec_splat_const_bytes(lane, c as u64) {
            let d = self.vconst(bytes);
            self.set(res, vec![d; chunks]);
            return Ok(());
        }
        if self.try_lower_splat_from_vec_load(arr, lane, chunks, scalar, res)? { return Ok(()); }
        let rs = self.reg(scalar)?;
        let d = self.new_f();
        if lane.is_int() {
            self.real(|o| A64Inst::VecDupGpr {
                arr,
                rd: o.dv(d),
                rn: o.ug(rs),
            });
        } else {
            self.real(|o| A64Inst::VecDupElement {
                arr,
                rd: o.dv(d),
                rn: o.uv(rs),
                index: 0,
            });
        }
        self.set(res, vec![d; chunks]);
        Ok(())
    }

    pub(crate) fn lower_vec_extract_lane(
        &mut self,
        vec: ValueId,
        lane_idx: u16,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, lanes, chunk_lanes, _) = vec_storage_info(self.ty(vec))?;
        if lane_idx >= u16::from(lanes) {
            return Err(CodegenError::new(format!(
                "wz-arm64: vec_extract lane {lane_idx} out of bounds for {lanes} lanes"
            )));
        }
        let chunk = (lane_idx / u16::from(chunk_lanes)) as usize;
        let idx = (lane_idx % u16::from(chunk_lanes)) as u8;
        let rv = self.regs(vec)?[chunk];
        let d = if lane.is_int() {
            self.vumov(elem_size(lane), rv, idx)
        } else if idx == 0 {
            // Scalar FP reads the low lane of the same SIMD register.
            rv
        } else {
            let d = self.new_f();
            self.real(|o| A64Inst::VecDupElement {
                arr,
                rd: o.dv(d),
                rn: o.uv(rv),
                index: idx,
            });
            d
        };
        self.set1(res, d);
        Ok(())
    }

    pub(crate) fn lower_vec_insert_lane(
        &mut self,
        vec: ValueId,
        lane_idx: u16,
        scalar: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (_, lane, lanes, chunk_lanes, _) = vec_storage_info(self.ty(vec))?;
        if lane_idx >= u16::from(lanes) {
            return Err(CodegenError::new(format!(
                "wz-arm64: vec_insert lane {lane_idx} out of bounds for {lanes} lanes"
            )));
        }
        let chunk = (lane_idx / u16::from(chunk_lanes)) as usize;
        let idx = (lane_idx % u16::from(chunk_lanes)) as u8;
        let chunks = (lanes / chunk_lanes) as usize;
        let elem = elem_size(lane);
        // Inserting into lane 0 of a zero vector for i32/i64 is a single zero-extending `fmov`
        // (checked before `self.regs(vec)` so 128-bit zero vectors avoid materializing a dead `vzero`).
        if idx == 0 && self.is_vec_const_zero(vec) && matches!(lane, LaneType::I32 | LaneType::I64) {
            if self.const_int(scalar) == Some(0) {
                return self.alias(res, vec);
            }
            let (fp_size, int_size) = if lane == LaneType::I32 {
                (FpSize::S, Size::W)
            } else {
                (FpSize::D, Size::X)
            };
            // Avoid GPR<->FP round-trip when inserting lane 0 extracted from a vector of matching
            // lane width: reuse the register directly if high 64 bits are already zero (for i64),
            // or emit a single zero-extending FP-to-FP `fmov d/s`.
            if let Some(def) = self.def_inst(scalar)
                && def.op == Opcode::VecExtractLane
                && let Some(&sv_raw) = self.f.inst_raw_operands(def).first()
            {
                let sv = ValueId::new(sv_raw);
                if !self.is_fused(sv)
                    && let Ok((_, src_lane, src_lanes, src_cl, _)) = vec_storage_info(self.ty(sv))
                    && src_lane.bytes() == lane.bytes()
                    && def.aux < u16::from(src_lanes)
                {
                    let s_chunk = (def.aux / u16::from(src_cl)) as usize;
                    let s_idx = (def.aux % u16::from(src_cl)) as u8;
                    if s_idx == 0 {
                        let src_rv = self.regs(sv)?[s_chunk];
                        if chunks == 1
                            && lane == LaneType::I64
                            && s_chunk == 0
                            && self.is_vec_upper_64_zero(sv)
                        {
                            self.set1(res, src_rv);
                            return Ok(());
                        }
                        let d = self.new_f();
                        self.real(|o| A64Inst::FpUnary {
                            op: FpUnaryOp::Fmov,
                            size: fp_size,
                            rd: o.dv(d),
                            rn: o.uv(src_rv),
                        });
                        if chunks == 1 {
                            self.set1(res, d);
                        } else {
                            let mut rvs = self.regs(vec)?;
                            rvs[chunk] = d;
                            self.set(res, rvs);
                        }
                        return Ok(());
                    }
                }
            }
            if self.try_lower_insert_from_vec_load(lane, chunks, scalar, res)? { return Ok(()); }
            let rs = self.reg(scalar)?;
            let d = self.new_f();
            self.real(|o| A64Inst::FmovFromGpr {
                size: fp_size,
                int_size,
                rd: o.dv(d),
                rn: o.ug(rs),
            });
            if chunks == 1 {
                self.set1(res, d);
            } else {
                let mut rvs = self.regs(vec)?;
                rvs[chunk] = d;
                self.set(res, rvs);
            }
            return Ok(());
        }
        let mut rvs = self.regs(vec)?;
        let rv = rvs[chunk];
        // Avoid GPR<->NEON bounce when inserting a lane extracted from a vector of equal lane width.
        if let Some(def) = self.def_inst(scalar)
            && def.op == Opcode::VecExtractLane
            && let Some(&sv_raw) = self.f.inst_raw_operands(def).first()
        {
            let sv = ValueId::new(sv_raw);
            if !self.is_fused(sv)
                && let Ok((_, src_lane, src_lanes, src_cl, _)) = vec_storage_info(self.ty(sv))
                && src_lane.bytes() == lane.bytes()
                && def.aux < u16::from(src_lanes)
            {
                let s_chunk = (def.aux / u16::from(src_cl)) as usize;
                let s_idx = (def.aux % u16::from(src_cl)) as u8;
                let src_rv = self.regs(sv)?[s_chunk];
                let d = self.new_f();
                let mut o = OpList::default();
                let kv = o.raw(Operand::Use(rv, Constraint::AnyReg));
                let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kv))));
                let rn = o.uv(src_rv);
                self.emit(
                    MKind::Real(A64Inst::VecInsElement {
                        elem,
                        rd: PhysVReg::new(kd),
                        dst_index: idx,
                        rn,
                        src_index: s_idx,
                    }),
                    o,
                );
                rvs[chunk] = d;
                self.set(res, rvs);
                return Ok(());
            }
        }
        let rs = self.reg(scalar)?;
        let d = self.new_f();
        let mut o = OpList::default();
        let kv = o.raw(Operand::Use(rv, Constraint::AnyReg));
        let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kv))));
        if lane.is_int() {
            let rn = o.ug(rs);
            self.emit(
                MKind::Real(A64Inst::VecInsGpr {
                    elem,
                    rd: PhysVReg::new(kd),
                    index: idx,
                    rn,
                }),
                o,
            );
        } else {
            let rn = o.uv(rs);
            self.emit(
                MKind::Real(A64Inst::VecInsElement {
                    elem,
                    rd: PhysVReg::new(kd),
                    dst_index: idx,
                    rn,
                    src_index: 0,
                }),
                o,
            );
        }
        rvs[chunk] = d;
        self.set(res, rvs);
        Ok(())
    }

    // ------------------------------------------------ arithmetic & bitwise

    /// Matches single-use same-block integer vector `Add(acc, Mul(m1, m2))` /
    /// `Add(Mul(m1, m2), acc)` (`mla`) and `Sub(acc, Mul(m1, m2))` (`mls`) for
    /// `i8`/`i16`/`i32` lanes (`arr != VArr::D2`, since AArch64 lacks `mla`/`mls.2d`).
    pub(crate) fn match_vec_mla_mls(
        &self,
        bb: BlockId,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Option<(bool, ValueId, ValueId, ValueId, ValueId)> {
        if self.is_o0 || !matches!(op, Opcode::Add | Opcode::Sub) {
            return None;
        }
        let ty = self.ty(a);
        if !ty.is_vec() {
            return None;
        }
        let (arr, lane, _, _, _) = vec_neon_info(ty).ok()?;
        if arr == VArr::D2 || !matches!(lane, LaneType::I8 | LaneType::I16 | LaneType::I32) {
            return None;
        }
        let try_mul = |mul_v: ValueId, acc: ValueId| -> Option<(ValueId, ValueId, ValueId, ValueId)> {
            if mul_v == acc
                || self.uses.get(mul_v.index()).copied().unwrap_or(0) != 1
                || !self.in_block(mul_v, bb)
                || self.is_fused(acc)
            {
                return None;
            }
            let def = self.def_inst(mul_v)?;
            if def.op != Opcode::Mul {
                return None;
            }
            let mops = self.f.inst_raw_operands(def);
            if mops.len() < 2 {
                return None;
            }
            let (m1, m2) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
            Some((mul_v, m1, m2, acc))
        };
        match op {
            Opcode::Add => try_mul(a, b)
                .or_else(|| try_mul(b, a))
                .map(|(mv, m1, m2, acc)| (false, mv, m1, m2, acc)),
            Opcode::Sub => try_mul(b, a).map(|(mv, m1, m2, acc)| (true, mv, m1, m2, acc)),
            _ => None,
        }
    }

    /// Matches widening vector multiply-accumulate/subtract:
    /// `Add/Sub(acc, Mul(SExt/ZExt(a), SExt/ZExt(b)))` where `a, b` are half-width integer
    /// vectors (`B16->H16`, `H8->S8`, `S4->D4`) extended into a `2*chunks` accumulator.
    /// Returns `(is_sub, signed, mul_v, ext1_v, ext2_v, a, b, acc, lo_arr, hi_arr)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn match_vec_widening_mla(
        &self,
        bb: BlockId,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Option<(bool, bool, ValueId, ValueId, ValueId, ValueId, ValueId, ValueId, VArr, VArr)> {
        let (_, dst_lane, dst_lanes, _, dst_chunks) = vec_neon_info(self.ty(a)).ok()?;
        if !dst_lane.is_int() || dst_chunks < 2 {
            return None;
        }
        let try_wmul = |mul_v: ValueId, acc: ValueId| {
            if mul_v == acc
                || self.uses.get(mul_v.index()).copied().unwrap_or(0) != 1
                || !self.in_block(mul_v, bb)
                || self.is_fused(acc)
            {
                return None;
            }
            let def = self.def_inst(mul_v)?;
            if def.op != Opcode::Mul {
                return None;
            }
            let mops = self.f.inst_raw_operands(def);
            if mops.len() < 2 {
                return None;
            }
            let (e1, e2) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
            let d1 = self.def_inst(e1)?;
            let d2 = self.def_inst(e2)?;
            if d1.op != d2.op || !matches!(d1.op, Opcode::SExt | Opcode::ZExt) {
                return None;
            }
            let signed = d1.op == Opcode::SExt;
            let s1 = ValueId::new(*self.f.inst_raw_operands(d1).first()?);
            let s2 = ValueId::new(*self.f.inst_raw_operands(d2).first()?);
            let st1 = self.ty(s1);
            if st1 != self.ty(s2) {
                return None;
            }
            let (_, src_lane, src_lanes, _, src_chunks) = vec_neon_info(st1).ok()?;
            if src_lanes != dst_lanes
                || src_chunks * 2 != dst_chunks
                || src_lane.bits() * 2 != dst_lane.bits()
            {
                return None;
            }
            let (lo_arr, hi_arr) = match src_lane {
                LaneType::I8 => (VArr::B8, VArr::B16),
                LaneType::I16 => (VArr::H4, VArr::H8),
                LaneType::I32 => (VArr::S2, VArr::S4),
                _ => return None,
            };
            Some((signed, mul_v, e1, e2, s1, s2, acc, lo_arr, hi_arr))
        };
        match op {
            Opcode::Add => try_wmul(a, b)
                .or_else(|| try_wmul(b, a))
                .map(|(signed, mv, e1, e2, s1, s2, acc, lo, hi)| {
                    (false, signed, mv, e1, e2, s1, s2, acc, lo, hi)
                }),
            Opcode::Sub => try_wmul(b, a).map(|(signed, mv, e1, e2, s1, s2, acc, lo, hi)| {
                (true, signed, mv, e1, e2, s1, s2, acc, lo, hi)
            }),
            _ => None,
        }
    }

    pub(crate) fn lower_vec_int_ext(
        &mut self,
        signed: bool,
        a: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let src_ty = self.ty(a);
        let dst_ty = self.ty(res);
        let (_, src_lane, src_lanes, _, src_chunks) = vec_neon_info(src_ty)?;
        let (_, dst_lane, dst_lanes, _, dst_chunks) = vec_neon_info(dst_ty)?;
        if !src_lane.is_int()
            || !dst_lane.is_int()
            || src_lanes != dst_lanes
            || src_lane.bits() * 2 != dst_lane.bits()
            || src_chunks * 2 != dst_chunks
        {
            return Err(CodegenError::unsupported(&format!(
                "SIMD int ext {src_ty} -> {dst_ty}"
            )));
        }
        let (lo_arr, hi_arr) = match src_lane {
            LaneType::I8 => (VArr::B8, VArr::B16),
            LaneType::I16 => (VArr::H4, VArr::H8),
            LaneType::I32 => (VArr::S2, VArr::S4),
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "SIMD int ext {src_ty} -> {dst_ty}"
                )));
            }
        };
        let sop = if signed {
            VecShiftOp::Sshll
        } else {
            VecShiftOp::Ushll
        };
        let ras = self.regs(a)?;
        let mut out = Vec::with_capacity(dst_chunks);
        for &ra in ras.iter().take(src_chunks) {
            out.push(self.vshift_imm(sop, lo_arr, ra, 0));
            out.push(self.vshift_imm(sop, hi_arr, ra, 0));
        }
        self.set(res, out);
        Ok(())
    }

    /// Matches widening vector multiply: `Mul(SExt/ZExt(s1), SExt/ZExt(s2))` -> `smull`/`umull`
    /// + `smull2`/`umull2`.
    pub(crate) fn match_vec_widening_mul(
        &self,
        a: ValueId,
        b: ValueId,
    ) -> Option<(bool, ValueId, ValueId, ValueId, ValueId, VArr, VArr)> {
        let (_, dst_lane, dst_lanes, _, dst_chunks) = vec_neon_info(self.ty(a)).ok()?;
        if !dst_lane.is_int() || dst_chunks < 2 {
            return None;
        }
        let d1 = self.def_inst(a)?;
        let d2 = self.def_inst(b)?;
        if d1.op != d2.op || !matches!(d1.op, Opcode::SExt | Opcode::ZExt) {
            return None;
        }
        let signed = d1.op == Opcode::SExt;
        let s1 = ValueId::new(*self.f.inst_raw_operands(d1).first()?);
        let s2 = ValueId::new(*self.f.inst_raw_operands(d2).first()?);
        let st1 = self.ty(s1);
        if st1 != self.ty(s2) || self.is_fused(s1) || self.is_fused(s2) {
            return None;
        }
        let (_, src_lane, src_lanes, _, src_chunks) = vec_neon_info(st1).ok()?;
        if src_lanes != dst_lanes
            || src_chunks * 2 != dst_chunks
            || src_lane.bits() * 2 != dst_lane.bits()
        {
            return None;
        }
        let (lo_arr, hi_arr) = match src_lane {
            LaneType::I8 => (VArr::B8, VArr::B16),
            LaneType::I16 => (VArr::H4, VArr::H8),
            LaneType::I32 => (VArr::S2, VArr::S4),
            _ => return None,
        };
        Some((signed, a, b, s1, s2, lo_arr, hi_arr))
    }

    /// Matches `Add(acc, LShr/AShr(x, k))` (commuted) -> NEON `usra`/`ssra`.
    pub(crate) fn match_vec_sra(
        &self,
        bb: BlockId,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Option<(VecShiftOp, ValueId, ValueId, ValueId, u8)> {
        if self.is_o0 || op != Opcode::Add {
            return None;
        }
        let (_, lane, _, _, _) = vec_neon_info(self.ty(a)).ok()?;
        if !lane.is_int() {
            return None;
        }
        let lbits = lane.bits() as u64;
        let try_sh = |sh_v: ValueId, acc: ValueId| -> Option<(VecShiftOp, ValueId, ValueId, ValueId, u8)> {
            if sh_v == acc || self.use_count(sh_v) != 1 || !self.in_block(sh_v, bb) || self.is_fused(acc) {
                return None;
            }
            let def = self.def_inst(sh_v)?;
            let sop = match def.op {
                Opcode::LShr => VecShiftOp::Usra,
                Opcode::AShr => VecShiftOp::Ssra,
                _ => return None,
            };
            let sops = self.f.inst_raw_operands(def);
            if sops.len() < 2 {
                return None;
            }
            let x = ValueId::new(sops[0]);
            let amt_v = ValueId::new(sops[1]);
            if self.is_fused(x) {
                return None;
            }
            let c = self.const_splat_u64(amt_v, lane)?;
            let k = (c & (lbits - 1)) as u8;
            if k == 0 {
                return None;
            }
            Some((sop, sh_v, acc, x, k))
        };
        try_sh(b, a).or_else(|| try_sh(a, b))
    }

    /// Matches `Sub(Or(x, y), LShr(Xor(x, y), splat(1)))` -> NEON `urhadd`
    /// (exact unsigned rounded average `floor((x + y + 1) / 2)` for `B16`/`H8`/`S4`).
    pub(crate) fn match_vec_urhadd(
        &self,
        bb: BlockId,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Option<(ValueId, ValueId, [Option<ValueId>; 3])> {
        if op != Opcode::Sub {
            return None;
        }
        let (arr, lane, _, _, _) = vec_neon_info(self.ty(a)).ok()?;
        if !lane.is_int() || arr == VArr::D2 {
            return None;
        }
        let d_or = self.def_inst(a)?;
        let d_sh = self.def_inst(b)?;
        if d_or.op != Opcode::Or || d_sh.op != Opcode::LShr {
            return None;
        }
        let or_ops = self.f.inst_raw_operands(d_or);
        let sh_ops = self.f.inst_raw_operands(d_sh);
        if or_ops.len() < 2 || sh_ops.len() < 2 {
            return None;
        }
        let (x, y) = (ValueId::new(or_ops[0]), ValueId::new(or_ops[1]));
        let xor_v = ValueId::new(sh_ops[0]);
        let amt_v = ValueId::new(sh_ops[1]);
        if self.const_splat_u64(amt_v, lane) != Some(1) {
            return None;
        }
        let d_xor = self.def_inst(xor_v)?;
        if d_xor.op != Opcode::Xor {
            return None;
        }
        let xor_ops = self.f.inst_raw_operands(d_xor);
        if xor_ops.len() < 2 {
            return None;
        }
        let (p, q) = (ValueId::new(xor_ops[0]), ValueId::new(xor_ops[1]));
        if !((p == x && q == y) || (p == y && q == x)) || self.is_fused(x) || self.is_fused(y) {
            return None;
        }
        let f0 = (self.use_count(a) == 1 && self.in_block(a, bb)).then_some(a);
        let f1 = (self.use_count(b) == 1 && self.in_block(b, bb)).then_some(b);
        let f2 = (f1.is_some() && self.use_count(xor_v) == 1 && self.in_block(xor_v, bb))
            .then_some(xor_v);
        Some((x, y, [f0, f1, f2]))
    }

    /// Matches `Or/Add(VecSubSatU(x, y), VecSubSatU(y, x))` -> `Uabd` or
    /// `Sub(Umax/Smax(x, y), Umin/Smin(x, y))` -> `Uabd`/`Sabd`.
    pub(crate) fn match_vec_abd(
        &self,
        bb: BlockId,
        op: Opcode,
        a: ValueId,
        b: ValueId,
    ) -> Option<(VecBinOp, ValueId, ValueId, [Option<ValueId>; 2])> {
        let (arr, lane, _, _, _) = vec_neon_info(self.ty(a)).ok()?;
        if !lane.is_int() || arr == VArr::D2 {
            return None;
        }
        if matches!(op, Opcode::Or | Opcode::Add) {
            let da = self.def_inst(a)?;
            let db = self.def_inst(b)?;
            if da.op == Opcode::VecSubSatU && db.op == Opcode::VecSubSatU {
                let oa = self.f.inst_raw_operands(da);
                let ob = self.f.inst_raw_operands(db);
                if oa.len() >= 2 && ob.len() >= 2 {
                    let (a0, a1) = (ValueId::new(oa[0]), ValueId::new(oa[1]));
                    let (b0, b1) = (ValueId::new(ob[0]), ValueId::new(ob[1]));
                    if a0 == b1 && a1 == b0 && !self.is_fused(a0) && !self.is_fused(a1) {
                        let f0 = (self.use_count(a) == 1 && self.in_block(a, bb)).then_some(a);
                        let f1 = (self.use_count(b) == 1 && self.in_block(b, bb)).then_some(b);
                        return Some((VecBinOp::Uabd, a0, a1, [f0, f1]));
                    }
                }
            }
        }
        if op == Opcode::Sub {
            let da = self.def_inst(a)?;
            let db = self.def_inst(b)?;
            if let Some((_, op_a, ax, ay)) = self.match_vec_minmax(bb, da)
                && let Some((_, op_b, bx, by)) = self.match_vec_minmax(bb, db)
                && ((ax == bx && ay == by) || (ax == by && ay == bx))
                && !self.is_fused(ax)
                && !self.is_fused(ay)
            {
                let abd_op = match (op_a, op_b) {
                    (VecBinOp::Umax, VecBinOp::Umin) => VecBinOp::Uabd,
                    (VecBinOp::Smax, VecBinOp::Smin) => VecBinOp::Sabd,
                    _ => return None,
                };
                let f0 = (self.use_count(a) == 1 && self.in_block(a, bb)).then_some(a);
                let f1 = (self.use_count(b) == 1 && self.in_block(b, bb)).then_some(b);
                return Some((abd_op, ax, ay, [f0, f1]));
            }
        }
        None
    }

    /// Matches `Or(Shl(x, lsh), LShr(x, rsh))` (commuted) where `lsh + rsh == lane.bits()`
    /// as a constant vector rotate (`rev32.8h` / `rev64.4s` / `rev16.16b` or `shl + sri`).
    pub(crate) fn match_vec_or_rotate(
        &self,
        bb: BlockId,
        a: ValueId,
        b: ValueId,
    ) -> Option<(ValueId, u8, [Option<ValueId>; 2])> {
        let (_, lane, _, _, _) = vec_neon_info(self.ty(a)).ok()?;
        if !lane.is_int() {
            return None;
        }
        let esize = lane.bits() as u64;
        let check = |shl_v: ValueId, lshr_v: ValueId| -> Option<(ValueId, u8, [Option<ValueId>; 2])> {
            let dl = self.def_inst(shl_v)?;
            let dr = self.def_inst(lshr_v)?;
            if dl.op != Opcode::Shl || dr.op != Opcode::LShr {
                return None;
            }
            let ol = self.f.inst_raw_operands(dl);
            let or_ = self.f.inst_raw_operands(dr);
            if ol.len() < 2 || or_.len() < 2 {
                return None;
            }
            let xl = ValueId::new(ol[0]);
            let xr = ValueId::new(or_[0]);
            if xl != xr || self.is_fused(xl) {
                return None;
            }
            let kl = self.const_splat_u64(ValueId::new(ol[1]), lane)?;
            let kr = self.const_splat_u64(ValueId::new(or_[1]), lane)?;
            if kl > 0 && kr > 0 && kl < esize && kr < esize && kl + kr == esize {
                let f0 = (self.use_count(shl_v) == 1 && self.in_block(shl_v, bb)).then_some(shl_v);
                let f1 =
                    (self.use_count(lshr_v) == 1 && self.in_block(lshr_v, bb)).then_some(lshr_v);
                return Some((xl, kl as u8, [f0, f1]));
            }
            None
        };
        check(a, b).or_else(|| check(b, a))
    }

    fn emit_vec_const_rotl(&mut self, arr: VArr, esize: u8, ra: VReg, lsh: u8) -> VReg {
        let lsh = lsh % esize;
        if lsh == 0 {
            return ra;
        }
        match (arr, lsh) {
            (VArr::H8, 8) => self.vun(VecUnOp::Rev16, VArr::B16, ra),
            (VArr::S4, 16) => self.vun(VecUnOp::Rev32, VArr::H8, ra),
            (VArr::D2, 32) => self.vun(VecUnOp::Rev64, VArr::S4, ra),
            _ => {
                let rsh = esize - lsh;
                let t = self.vshift_imm(VecShiftOp::Shl, arr, ra, lsh);
                self.vshift_tied(VecShiftOp::Sri, arr, t, ra, rsh)
            }
        }
    }

    pub(crate) fn lower_vec_int_binop(
        &mut self,
        op: Opcode,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(a))?;
        let bb = self.cur_ir();
        if matches!(op, Opcode::Add | Opcode::Sub)
            && let Some((is_sub, signed, _mul_v, _e1, _e2, s1, s2, acc, lo_arr, hi_arr)) =
                self.match_vec_widening_mla(bb, op, a, b)
        {
            let (op_lo, op_hi) = match (is_sub, signed) {
                (false, true) => (VecBinOp::Smlal, VecBinOp::Smlal2),
                (false, false) => (VecBinOp::Umlal, VecBinOp::Umlal2),
                (true, true) => (VecBinOp::Smlsl, VecBinOp::Smlsl2),
                (true, false) => (VecBinOp::Umlsl, VecBinOp::Umlsl2),
            };
            let r1s = self.regs(s1)?;
            let r2s = self.regs(s2)?;
            let raccs = self.regs(acc)?;
            let mut out = Vec::with_capacity(chunks);
            let src_chunks = chunks / 2;
            for k in 0..src_chunks {
                for (sub_idx, (vop, varr)) in [(op_lo, lo_arr), (op_hi, hi_arr)].into_iter().enumerate() {
                    let acc_r = raccs[2 * k + sub_idx];
                    let d = self.new_f();
                    let mut o = OpList::default();
                    let kc = o.raw(Operand::Use(acc_r, Constraint::AnyReg));
                    let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kc))));
                    let rn = o.uv(r1s[k]);
                    let rm = o.uv(r2s[k]);
                    self.emit(
                        MKind::Real(A64Inst::vec(vop, varr, PhysVReg::new(kd), rn, rm)),
                        o,
                    );
                    out.push(d);
                }
            }
            self.set(res, out);
            return Ok(());
        }
        if op == Opcode::Mul
            && let Some((signed, _e1, _e2, s1, s2, lo_arr, hi_arr)) =
                self.match_vec_widening_mul(a, b)
        {
            let (op_lo, op_hi) = if signed {
                (VecBinOp::Smull, VecBinOp::Smull2)
            } else {
                (VecBinOp::Umull, VecBinOp::Umull2)
            };
            let r1s = self.regs(s1)?;
            let r2s = self.regs(s2)?;
            let mut out = Vec::with_capacity(chunks);
            let src_chunks = chunks / 2;
            for k in 0..src_chunks {
                out.push(self.vbin(op_lo, lo_arr, r1s[k], r2s[k]));
                out.push(self.vbin(op_hi, hi_arr, r1s[k], r2s[k]));
            }
            self.set(res, out);
            return Ok(());
        }
        if matches!(op, Opcode::Add | Opcode::Sub)
            && let Some((is_sub, _mul_v, m1, m2, acc)) = self.match_vec_mla_mls(bb, op, a, b)
        {
            // Check indexed-lane `mla`/`mls` for `H8`/`S4`.
            let indexed = self
                .match_vec_indexed_src(bb, m2, arr, lane)
                .map(|ix| (m1, ix))
                .or_else(|| self.match_vec_indexed_src(bb, m1, arr, lane).map(|ix| (m2, ix)));
            if let Some((vec_op, ix)) = indexed {
                let iop = if is_sub {
                    VecIndexedOp::Mls
                } else {
                    VecIndexedOp::Mla
                };
                let r1s = self.regs(vec_op)?;
                let rm = self.regs(ix.src_vec)?[ix.src_chunk];
                let raccs = self.regs(acc)?;
                let out: Vec<VReg> = (0..chunks)
                    .map(|k| self.emit_vec_indexed(iop, arr, Some(raccs[k]), r1s[k], rm, ix.index))
                    .collect();
                self.set(res, out);
                return Ok(());
            }
            let vop = if is_sub { VecBinOp::Mls } else { VecBinOp::Mla };
            let r1s = self.regs(m1)?;
            let r2s = self.regs(m2)?;
            let raccs = self.regs(acc)?;
            let mut out = Vec::with_capacity(chunks);
            for k in 0..chunks {
                let d = self.new_f();
                let mut o = OpList::default();
                let kc = o.raw(Operand::Use(raccs[k], Constraint::AnyReg));
                let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kc))));
                let rn = o.uv(r1s[k]);
                let rm = o.uv(r2s[k]);
                self.emit(
                    MKind::Real(A64Inst::vec(vop, arr, PhysVReg::new(kd), rn, rm)),
                    o,
                );
                out.push(d);
            }
            self.set(res, out);
            return Ok(());
        }
        if op == Opcode::Add
            && let Some((sop, _, acc, x, k)) = self.match_vec_sra(bb, op, a, b)
        {
            let raccs = self.regs(acc)?;
            let rxs = self.regs(x)?;
            let out: Vec<VReg> = (0..chunks)
                .map(|c| self.vshift_tied(sop, arr, raccs[c], rxs[c], k))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        if op == Opcode::Sub
            && let Some((x, y, _)) = self.match_vec_urhadd(bb, op, a, b)
        {
            let rxs = self.regs(x)?;
            let rys = self.regs(y)?;
            let out: Vec<VReg> = (0..chunks)
                .map(|c| self.vbin(VecBinOp::Urhadd, arr, rxs[c], rys[c]))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        if matches!(op, Opcode::Or | Opcode::Add | Opcode::Sub)
            && let Some((abd_op, x, y, _)) = self.match_vec_abd(bb, op, a, b)
        {
            let rxs = self.regs(x)?;
            let rys = self.regs(y)?;
            let out: Vec<VReg> = (0..chunks)
                .map(|c| self.vbin(abd_op, arr, rxs[c], rys[c]))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        if op == Opcode::Or
            && let Some((x, lsh, _)) = self.match_vec_or_rotate(bb, a, b)
        {
            let rxs = self.regs(x)?;
            let esize = lane.bits() as u8;
            let out: Vec<VReg> = rxs
                .into_iter()
                .take(chunks)
                .map(|rx| self.emit_vec_const_rotl(arr, esize, rx, lsh))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        if op == Opcode::Mul
            && matches!(arr, VArr::H8 | VArr::S4)
            && let Some((vec_op, ix)) = self
                .match_vec_indexed_src(bb, b, arr, lane)
                .map(|ix| (a, ix))
                .or_else(|| self.match_vec_indexed_src(bb, a, arr, lane).map(|ix| (b, ix)))
        {
            let r1s = self.regs(vec_op)?;
            let rm = self.regs(ix.src_vec)?[ix.src_chunk];
            let out: Vec<VReg> = (0..chunks)
                .map(|k| self.emit_vec_indexed(VecIndexedOp::Mul, arr, None, r1s[k], rm, ix.index))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        // `orr`/`bic` immediate for `.8h`/`.4s` (eliminates constant vector register).
        if matches!(op, Opcode::Or | Opcode::And) && matches!(arr, VArr::H8 | VArr::S4) {
            let try_imm = |src: ValueId, imm_v: ValueId| -> Option<(ValueId, VArr, u8, u8)> {
                let c = self.const_splat_u64(imm_v, lane)?;
                let target = if op == Opcode::Or { c } else { !c };
                let (iarr, imm8, shift) = match_vec_imm_orr_bic(arr, target)?;
                Some((src, iarr, imm8, shift))
            };
            if let Some((src, iarr, imm8, shift)) = try_imm(a, b).or_else(|| try_imm(b, a)) {
                let rsrcs = self.regs(src)?;
                let mut out = Vec::with_capacity(chunks);
                for &rs in rsrcs.iter().take(chunks) {
                    let d = self.new_f();
                    let mut o = OpList::default();
                    let ks = o.raw(Operand::Use(rs, Constraint::AnyReg));
                    let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(ks))));
                    let inst = if op == Opcode::Or {
                        A64Inst::VecOrrImm {
                            arr: iarr,
                            rd: PhysVReg::new(kd),
                            imm8,
                            shift,
                        }
                    } else {
                        A64Inst::VecBicImm {
                            arr: iarr,
                            rd: PhysVReg::new(kd),
                            imm8,
                            shift,
                        }
                    };
                    self.emit(MKind::Real(inst), o);
                    out.push(d);
                }
                self.set(res, out);
                return Ok(());
            }
        }
        if matches!(op, Opcode::Rotl | Opcode::Rotr) {
            let esize = lane.bits() as u8;
            if let Some(c) = self.const_splat_u64(b, lane) {
                let k = (c & u64::from(esize - 1)) as u8;
                if k == 0 {
                    return self.alias(res, a);
                }
                let lsh = if op == Opcode::Rotl { k } else { esize - k };
                let ras = self.regs(a)?;
                let out: Vec<VReg> = ras
                    .into_iter()
                    .take(chunks)
                    .map(|ra| self.emit_vec_const_rotl(arr, esize, ra, lsh))
                    .collect();
                self.set(res, out);
                return Ok(());
            }
            let ras = self.regs(a)?;
            let rbs = self.regs(b)?;
            // NEON `ushl` reads each lane's signed low byte; `(-k) & (esize - 1)` avoids `width_v`.
            let mask_v = self.vconst([esize - 1; 16]);
            let mut out = Vec::with_capacity(chunks);
            for c in 0..chunks {
                let k = self.vbin(VecBinOp::And, VArr::B16, rbs[c], mask_v);
                let inv = self.vun(VecUnOp::Neg, arr, k);
                let inv = self.vbin(VecBinOp::And, VArr::B16, inv, mask_v);
                let (lsh, rsh) = if op == Opcode::Rotl { (k, inv) } else { (inv, k) };
                let neg_r = self.vun(VecUnOp::Neg, arr, rsh);
                let lo = self.vbin(VecBinOp::Ushl, arr, ras[c], lsh);
                let hi = self.vbin(VecBinOp::Ushl, arr, ras[c], neg_r);
                out.push(self.vbin(VecBinOp::Orr, VArr::B16, lo, hi));
            }
            self.set(res, out);
            return Ok(());
        }
        // Exact power-of-two vector `UDiv`/`URem`/`SDiv`/`SRem`.
        if matches!(op, Opcode::UDiv | Opcode::URem | Opcode::SDiv | Opcode::SRem)
            && let Some(c) = self.const_splat_u64(b, lane)
        {
            let lbits = lane.bits();
            let mask = if lbits == 64 { u64::MAX } else { (1u64 << lbits) - 1 };
            let cv = c & mask;
            if cv != 0 && cv.is_power_of_two() {
                let k = cv.trailing_zeros() as u8;
                if k == 0 {
                    return match op {
                        Opcode::UDiv | Opcode::SDiv => self.alias(res, a),
                        Opcode::URem | Opcode::SRem => {
                            let z = self.vzero();
                            self.set(res, vec![z; chunks]);
                            Ok(())
                        }
                        _ => unreachable!(),
                    };
                }
                let ras = self.regs(a)?;
                let mut out = Vec::with_capacity(chunks);
                match op {
                    Opcode::UDiv => {
                        for &ra in ras.iter().take(chunks) {
                            out.push(self.vshift_imm(VecShiftOp::Ushr, arr, ra, k));
                        }
                    }
                    Opcode::URem => {
                        let rem_mask = cv - 1;
                        let mut mbytes = [0u8; 16];
                        let lb = lane.bytes() as usize;
                        let le = rem_mask.to_le_bytes();
                        for ch in mbytes.chunks_exact_mut(lb) {
                            ch.copy_from_slice(&le[..lb]);
                        }
                        let mv = self.vconst(mbytes);
                        for &ra in ras.iter().take(chunks) {
                            out.push(self.vbin(VecBinOp::And, VArr::B16, ra, mv));
                        }
                    }
                    Opcode::SDiv | Opcode::SRem => {
                        let sign_sh = (lbits - 1) as u8;
                        let bias_sh = (lbits - u32::from(k)) as u8;
                        for &ra in ras.iter().take(chunks) {
                            let sign = self.vshift_imm(VecShiftOp::Sshr, arr, ra, sign_sh);
                            let bias = self.vshift_imm(VecShiftOp::Ushr, arr, sign, bias_sh);
                            let adj = self.vbin(VecBinOp::Add, arr, ra, bias);
                            let q = self.vshift_imm(VecShiftOp::Sshr, arr, adj, k);
                            if op == Opcode::SDiv {
                                out.push(q);
                            } else {
                                let mul = self.vshift_imm(VecShiftOp::Shl, arr, q, k);
                                out.push(self.vbin(VecBinOp::Sub, arr, ra, mul));
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                self.set(res, out);
                return Ok(());
            }
        }
        if matches!(op, Opcode::Shl | Opcode::LShr | Opcode::AShr) {
            let lbits = lane.bits() as u64;
            let sop = match op {
                Opcode::Shl => VecShiftOp::Shl,
                Opcode::LShr => VecShiftOp::Ushr,
                _ => VecShiftOp::Sshr,
            };
            if let Some(c) = self.const_splat_u64(b, lane) {
                let k = (c & (lbits - 1)) as u8;
                if k == 0 {
                    return self.alias(res, a);
                }
                let ras = self.regs(a)?;
                let out: Vec<VReg> = ras
                    .into_iter()
                    .take(chunks)
                    .map(|ra| self.vshift_imm(sop, arr, ra, k))
                    .collect();
                self.set(res, out);
                return Ok(());
            }
            // Low-64 splat shift with zeroed upper 64 bits (e.g. `pack_aarch64_vec64_to_v128`):
            // emit 64-bit `Q=0` immediate shift (`ushr.2s`/`ushr.4h`/`ushr.8b`, etc.) only when
            // input upper 64 bits are zero or only the low 64 bits of `res` are consumed.
            if chunks == 1
                && let Some(c) = self.const_splat_low64_u64(b, lane)
            {
                let k = (c & (lbits - 1)) as u8;
                if k == 0 {
                    return self.alias(res, a);
                }
                let half_arr = match arr {
                    VArr::B16 => Some(VArr::B8),
                    VArr::H8 => Some(VArr::H4),
                    VArr::S4 => Some(VArr::S2),
                    _ => None,
                };
                if let Some(harr) = half_arr
                    && (self.is_vec_upper_64_zero(a) || self.res_only_low64_used_in_block(res))
                {
                    let ra = self.regs(a)?[0];
                    let d = self.vshift_imm(sop, harr, ra, k);
                    self.set1(res, d);
                    return Ok(());
                }
            }
        }
        if matches!(op, Opcode::Or | Opcode::And)
            && self.try_lower_vec_bsl_or_bic(op, a, b, res, chunks)?
        {
            return Ok(());
        }
        let ras = self.regs(a)?;
        let rbs = self.regs(b)?;
        let mut out = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let (ra, rb) = (ras[c], rbs[c]);
            let r = match op {
                Opcode::Add => self.vbin(VecBinOp::Add, arr, ra, rb),
                Opcode::Sub => self.vbin(VecBinOp::Sub, arr, ra, rb),
                Opcode::Mul => {
                    if arr == VArr::D2 {
                        let (a0, a1) = (self.vumov(ElemSize::D, ra, 0), self.vumov(ElemSize::D, ra, 1));
                        let (b0, b1) = (self.vumov(ElemSize::D, rb, 0), self.vumov(ElemSize::D, rb, 1));
                        let (p0, p1) = (self.new_g(), self.new_g());
                        self.real(|o| A64Inst::mul(Size::X, o.dg(p0), o.ug(a0), o.ug(b0)));
                        self.real(|o| A64Inst::mul(Size::X, o.dg(p1), o.ug(a1), o.ug(b1)));
                        self.pack_i64_pair_to_v128(p0, p1)
                    } else {
                        self.vbin(VecBinOp::Mul, arr, ra, rb)
                    }
                }
                Opcode::And => self.vbin(VecBinOp::And, VArr::B16, ra, rb),
                Opcode::Or => self.vbin(VecBinOp::Orr, VArr::B16, ra, rb),
                Opcode::Xor => self.vbin(VecBinOp::Eor, VArr::B16, ra, rb),
                Opcode::Shl => self.vbin(VecBinOp::Ushl, arr, ra, rb),
                Opcode::LShr => {
                    let neg_b = self.vun(VecUnOp::Neg, arr, rb);
                    self.vbin(VecBinOp::Ushl, arr, ra, neg_b)
                }
                Opcode::AShr => {
                    let neg_b = self.vun(VecUnOp::Neg, arr, rb);
                    self.vbin(VecBinOp::Sshl, arr, ra, neg_b)
                }
                Opcode::VecAddSatS => self.vbin(VecBinOp::Sqadd, arr, ra, rb),
                Opcode::VecAddSatU => self.vbin(VecBinOp::Uqadd, arr, ra, rb),
                Opcode::VecSubSatS => self.vbin(VecBinOp::Sqsub, arr, ra, rb),
                Opcode::VecSubSatU => self.vbin(VecBinOp::Uqsub, arr, ra, rb),
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "SIMD {}",
                        op.as_str()
                    )));
                }
            };
            out.push(r);
        }
        self.set(res, out);
        Ok(())
    }

    pub(crate) fn lower_vec_int_unop(
        &mut self,
        op: Opcode,
        a: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, _, _, _, chunks) = vec_neon_info(self.ty(a))?;
        let ras = self.regs(a)?;
        let mut out = Vec::with_capacity(chunks);
        for &ra in ras.iter().take(chunks) {
            let r = match op {
                Opcode::Neg => self.vun(VecUnOp::Neg, arr, ra),
                Opcode::Not => self.vun(VecUnOp::Not, VArr::B16, ra),
                Opcode::Clz => {
                    if arr == VArr::D2 {
                        let a0 = self.vumov(ElemSize::D, ra, 0);
                        let a1 = self.vumov(ElemSize::D, ra, 1);
                        let c0 = self.new_g();
                        let c1 = self.new_g();
                        self.real(|o| A64Inst::DataProc1 {
                            op: DataProc1Op::Clz,
                            size: Size::X,
                            rd: o.dg(c0),
                            rn: o.ug(a0),
                        });
                        self.real(|o| A64Inst::DataProc1 {
                            op: DataProc1Op::Clz,
                            size: Size::X,
                            rd: o.dg(c1),
                            rn: o.ug(a1),
                        });
                        self.pack_i64_pair_to_v128(c0, c1)
                    } else {
                        self.vun(VecUnOp::Clz, arr, ra)
                    }
                }
                Opcode::Bswap => match arr {
                    VArr::B16 => ra,
                    VArr::H8 => self.vun(VecUnOp::Rev16, VArr::B16, ra),
                    VArr::S4 => self.vun(VecUnOp::Rev32, VArr::B16, ra),
                    VArr::D2 => self.vun(VecUnOp::Rev64, VArr::B16, ra),
                    _ => unreachable!(),
                },
                Opcode::BitRev => {
                    let rb = self.vun(VecUnOp::Rbit, VArr::B16, ra);
                    match arr {
                        VArr::B16 => rb,
                        VArr::H8 => self.vun(VecUnOp::Rev16, VArr::B16, rb),
                        VArr::S4 => self.vun(VecUnOp::Rev32, VArr::B16, rb),
                        VArr::D2 => self.vun(VecUnOp::Rev64, VArr::B16, rb),
                        _ => unreachable!(),
                    }
                }
                Opcode::VecPopcnt | Opcode::Popcnt => self.emit_vec_popcnt(arr, ra),
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "SIMD {}",
                        op.as_str()
                    )));
                }
            };
            out.push(r);
        }
        self.set(res, out);
        Ok(())
    }

    fn emit_vec_popcnt(&mut self, arr: VArr, ra: VReg) -> VReg {
        let mut cur = self.vun(VecUnOp::Cnt, VArr::B16, ra);
        if arr == VArr::B16 {
            return cur;
        }
        // Sum adjacent 8-bit counts into 16-bit lanes.
        cur = self.sum_halves_in_lane(VArr::H8, cur, 8);
        if arr == VArr::H8 {
            return cur;
        }
        // Sum adjacent 16-bit counts into 32-bit lanes.
        cur = self.sum_halves_in_lane(VArr::S4, cur, 16);
        if arr == VArr::S4 {
            return cur;
        }
        // Sum adjacent 32-bit counts into 64-bit lanes.
        self.sum_halves_in_lane(VArr::D2, cur, 32)
    }

    /// Computes `(v & low_half_mask) + (v >> half_bits)` per lane without constants.
    fn sum_halves_in_lane(&mut self, arr: VArr, v: VReg, half_bits: u8) -> VReg {
        let hi = self.vshift_imm(VecShiftOp::Ushr, arr, v, half_bits);
        let lo_sh = self.vshift_imm(VecShiftOp::Shl, arr, v, half_bits);
        let lo = self.vshift_imm(VecShiftOp::Ushr, arr, lo_sh, half_bits);
        self.vbin(VecBinOp::Add, arr, lo, hi)
    }

    /// Detects if `v` is a splat of a compile-time floating-point constant (`f32` or `f64`).
    fn const_splat_float_bits(&self, v: ValueId, lane: LaneType) -> Option<u64> {
        let def = self.def_inst(v)?;
        match def.op {
            Opcode::ConstZero => Some(0),
            Opcode::VecSplat => {
                let s = ValueId::new(*self.f.inst_raw_operands(def).first()?);
                let sdef = self.def_inst(s)?;
                match sdef.op {
                    Opcode::ConstZero => Some(0),
                    Opcode::ConstFloat => match self.f.aux_consts.get(sdef.ops_start as usize)? {
                        ConstData::Float(bits) => Some(*bits as u64),
                        _ => None,
                    },
                    _ => None,
                }
            }
            Opcode::ConstVec => {
                let ConstData::Vec { bytes, len } = self.f.aux_consts[def.ops_start as usize]
                else {
                    return None;
                };
                let nbytes = usize::from(len);
                let lb = lane.bytes() as usize;
                if !matches!(nbytes, 16 | 32 | 64) || !matches!(lb, 4 | 8) {
                    return None;
                }
                let first = &bytes[..lb];
                if bytes[..nbytes].chunks_exact(lb).all(|ch| ch == first) {
                    let mut tmp = [0u8; 8];
                    tmp[..lb].copy_from_slice(first);
                    Some(u64::from_le_bytes(tmp))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn is_vec_const_fp_zero(&self, v: ValueId, lane: LaneType) -> bool {
        let Some(bits) = self.const_splat_float_bits(v, lane) else {
            return false;
        };
        match lane {
            LaneType::F32 => ((bits as u32) & 0x7fff_ffff) == 0,
            LaneType::F64 => (bits & 0x7fff_ffff_ffff_ffff) == 0,
            _ => false,
        }
    }

    pub(crate) fn lower_vec_fbinop(
        &mut self,
        op: Opcode,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(a))?;
        if !lane.is_float() {
            return Err(CodegenError::unsupported(&format!(
                "SIMD {} on non-float vector",
                op.as_str()
            )));
        }
        let bb = self.cur_ir();
        if op == Opcode::FMul
            && matches!(arr, VArr::S4 | VArr::D2)
            && let Some((vec_op, ix)) = self
                .match_vec_indexed_src(bb, b, arr, lane)
                .map(|ix| (a, ix))
                .or_else(|| self.match_vec_indexed_src(bb, a, arr, lane).map(|ix| (b, ix)))
        {
            let r1s = self.regs(vec_op)?;
            let rm = if ix.is_scalar_fp {
                self.reg(ix.src_vec)?
            } else {
                self.regs(ix.src_vec)?[ix.src_chunk]
            };
            let out: Vec<VReg> = (0..chunks)
                .map(|k| self.emit_vec_indexed(VecIndexedOp::Fmul, arr, None, r1s[k], rm, ix.index))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        if op == Opcode::FDiv && matches!(lane, LaneType::F32 | LaneType::F64) {
            let fsz = if lane == LaneType::F32 {
                FpSize::S
            } else {
                FpSize::D
            };
            // 1. Exact IEEE-754 power-of-2 divisor `v / splat(±2^k) -> v * splat(±2^-k)`.
            if let Some(b_bits) = self.const_splat_float_bits(b, lane)
                && let Some(inv_bits) = exact_pow2_recip_bits(fsz, b_bits)
            {
                let lb = lane.bytes() as usize;
                let le = inv_bits.to_le_bytes();
                let mut inv_bytes = [0u8; 16];
                for ch in inv_bytes.chunks_exact_mut(lb) {
                    ch.copy_from_slice(&le[..lb]);
                }
                let inv_v = self.vconst(inv_bytes);
                let ras = self.regs(a)?;
                let out: Vec<VReg> = ras
                    .into_iter()
                    .take(chunks)
                    .map(|ra| self.vbin(VecBinOp::Fmul, arr, ra, inv_v))
                    .collect();
                self.set(res, out);
                return Ok(());
            }
            // 2. Fast-math (`FM_ARCP`) vector reciprocal via `frecpe`/`frecps`.
            if let Some(inst) = self.def_inst(res)
                && inst.flags.contains(InstFlags::FM_ARCP)
            {
                let steps = if lane == LaneType::F32 { 2 } else { 3 };
                let ras = self.regs(a)?;
                let rbs = self.regs(b)?;
                let mut out = Vec::with_capacity(chunks);
                for c in 0..chunks {
                    let rb = rbs[c];
                    let mut y = self.vun(VecUnOp::Frecpe, arr, rb);
                    for _ in 0..steps {
                        let s = self.vbin(VecBinOp::Frecps, arr, rb, y);
                        y = self.vbin(VecBinOp::Fmul, arr, y, s);
                    }
                    out.push(self.vbin(VecBinOp::Fmul, arr, ras[c], y));
                }
                self.set(res, out);
                return Ok(());
            }
        }
        if op == Opcode::FCopySign {
            let sign_bytes = match arr {
                VArr::S4 => [
                    0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x80, 0x00,
                    0x00, 0x00, 0x80,
                ],
                VArr::D2 => [
                    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00,
                    0x00, 0x00, 0x80,
                ],
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "SIMD fcopysign on {arr:?}"
                    )));
                }
            };
            let ras = self.regs(a)?;
            let rbs = self.regs(b)?;
            let sign_mask = self.vconst(sign_bytes);
            // Use `bit` (tied to `a`) so the hoisted `sign_mask` constant is never copied.
            let out: Vec<VReg> = (0..chunks)
                .map(|c| self.vbit(ras[c], rbs[c], sign_mask))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        let vop = match op {
            Opcode::FAdd => VecBinOp::Fadd,
            Opcode::FSub => VecBinOp::Fsub,
            Opcode::FMul => VecBinOp::Fmul,
            Opcode::FDiv => VecBinOp::Fdiv,
            Opcode::FMin => VecBinOp::Fminnm,
            Opcode::FMax => VecBinOp::Fmaxnm,
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "SIMD {}",
                    op.as_str()
                )));
            }
        };
        let ras = self.regs(a)?;
        let rbs = self.regs(b)?;
        let out: Vec<VReg> = (0..chunks)
            .map(|c| self.vbin(vop, arr, ras[c], rbs[c]))
            .collect();
        self.set(res, out);
        Ok(())
    }

    pub(crate) fn lower_vec_funop(
        &mut self,
        op: Opcode,
        a: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(a))?;
        if !lane.is_float() {
            return Err(CodegenError::unsupported(&format!(
                "SIMD {} on non-float vector",
                op.as_str()
            )));
        }
        let vop = match op {
            Opcode::FNeg => VecUnOp::Fneg,
            Opcode::FAbs => VecUnOp::Fabs,
            Opcode::FSqrt => VecUnOp::Fsqrt,
            Opcode::FCeil => VecUnOp::Frintp,
            Opcode::FFloor => VecUnOp::Frintm,
            Opcode::FTrunc => VecUnOp::Frintz,
            Opcode::FRound => VecUnOp::Frinta,
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "SIMD {}",
                    op.as_str()
                )));
            }
        };
        let ras = self.regs(a)?;
        let out: Vec<VReg> = ras
            .into_iter()
            .take(chunks)
            .map(|ra| self.vun(vop, arr, ra))
            .collect();
        self.set(res, out);
        Ok(())
    }

    pub(crate) fn lower_vec_fma(
        &mut self,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(a))?;
        if !lane.is_float() {
            return Err(CodegenError::unsupported("SIMD fma on non-float vector"));
        }
        let bb = self.cur_ir();
        if matches!(arr, VArr::S4 | VArr::D2)
            && let Some((vec_op, ix)) = self
                .match_vec_indexed_src(bb, b, arr, lane)
                .map(|ix| (a, ix))
                .or_else(|| self.match_vec_indexed_src(bb, a, arr, lane).map(|ix| (b, ix)))
        {
            let r1s = self.regs(vec_op)?;
            let rm = if ix.is_scalar_fp {
                self.reg(ix.src_vec)?
            } else {
                self.regs(ix.src_vec)?[ix.src_chunk]
            };
            let rcs = self.regs(c)?;
            let out: Vec<VReg> = (0..chunks)
                .map(|k| {
                    self.emit_vec_indexed(VecIndexedOp::Fmla, arr, Some(rcs[k]), r1s[k], rm, ix.index)
                })
                .collect();
            self.set(res, out);
            return Ok(());
        }
        let ras = self.regs(a)?;
        let rbs = self.regs(b)?;
        let rcs = self.regs(c)?;
        let mut out = Vec::with_capacity(chunks);
        for k in 0..chunks {
            let d = self.new_f();
            let mut o = OpList::default();
            let kc = o.raw(Operand::Use(rcs[k], Constraint::AnyReg));
            let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kc))));
            let rn = o.uv(ras[k]);
            let rm = o.uv(rbs[k]);
            self.emit(
                MKind::Real(A64Inst::vec(
                    VecBinOp::Fmla,
                    arr,
                    PhysVReg::new(kd),
                    rn,
                    rm,
                )),
                o,
            );
            out.push(d);
        }
        self.set(res, out);
        Ok(())
    }

    pub(crate) fn lower_vec_fp_to_int(
        &mut self,
        signed: bool,
        a: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let src_ty = self.ty(a);
        let dst_ty = self.ty(res);
        let (src_arr, src_lane, src_lanes, _, src_chunks) = vec_neon_info(src_ty)?;
        let (dst_arr, dst_lane, dst_lanes, _, dst_chunks) = vec_neon_info(dst_ty)?;
        if !src_lane.is_float()
            || !dst_lane.is_int()
            || src_lanes != dst_lanes
            || src_chunks != dst_chunks
            || src_arr != dst_arr
        {
            return Err(CodegenError::unsupported(&format!(
                "SIMD float-to-int {src_ty} -> {dst_ty}"
            )));
        }
        let vop = if signed {
            VecUnOp::Fcvtzs
        } else {
            VecUnOp::Fcvtzu
        };
        let ras = self.regs(a)?;
        let out: Vec<VReg> = ras
            .into_iter()
            .take(src_chunks)
            .map(|ra| self.vun(vop, src_arr, ra))
            .collect();
        self.set(res, out);
        Ok(())
    }

    pub(crate) fn lower_vec_int_to_fp(
        &mut self,
        signed: bool,
        a: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let src_ty = self.ty(a);
        let dst_ty = self.ty(res);
        let (src_arr, src_lane, src_lanes, _, src_chunks) = vec_neon_info(src_ty)?;
        let (dst_arr, dst_lane, dst_lanes, _, dst_chunks) = vec_neon_info(dst_ty)?;
        if !src_lane.is_int()
            || !dst_lane.is_float()
            || src_lanes != dst_lanes
            || src_chunks != dst_chunks
            || src_arr != dst_arr
        {
            return Err(CodegenError::unsupported(&format!(
                "SIMD int-to-float {src_ty} -> {dst_ty}"
            )));
        }
        let vop = if signed {
            VecUnOp::Scvtf
        } else {
            VecUnOp::Ucvtf
        };
        let ras = self.regs(a)?;
        let out: Vec<VReg> = ras
            .into_iter()
            .take(src_chunks)
            .map(|ra| self.vun(vop, src_arr, ra))
            .collect();
        self.set(res, out);
        Ok(())
    }

    // --------------------------------------------------- comparisons & select

    pub(super) fn is_vec_const_zero(&self, v: ValueId) -> bool {
        let Some(def) = self.def_inst(v) else {
            return false;
        };
        match def.op {
            Opcode::ConstZero => true,
            Opcode::ConstVec => matches!(
                self.f.aux_consts.get(def.ops_start as usize),
                Some(wz_ir::ConstData::Vec { bytes, len })
                    if bytes[..usize::from(*len).min(64)].iter().all(|&x| x == 0)
            ),
            _ => false,
        }
    }

    /// Matches `ICmp(Ne|Eq, And(p, q), 0)` on integer vectors -> NEON `cmtst` (+ `not` for `Eq`).
    pub(crate) fn match_vec_cmtst(
        &self,
        bb: BlockId,
        pred: ICmpPred,
        a: ValueId,
        b: ValueId,
    ) -> Option<(bool, ValueId, ValueId, ValueId, Option<ValueId>)> {
        if !matches!(pred, ICmpPred::Ne | ICmpPred::Eq) {
            return None;
        }
        let (_, lane, _, _, _) = vec_neon_info(self.ty(a)).ok()?;
        if !lane.is_int() {
            return None;
        }
        let and_v = if self.is_vec_const_zero(b) {
            a
        } else if self.is_vec_const_zero(a) {
            b
        } else {
            return None;
        };
        let def = self.def_inst(and_v)?;
        if def.op != Opcode::And {
            return None;
        }
        let ops = self.f.inst_raw_operands(def);
        if ops.len() < 2 {
            return None;
        }
        let (p, q) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if self.ty(p) != self.ty(a) || self.ty(q) != self.ty(a) || self.is_fused(p) || self.is_fused(q)
        {
            return None;
        }
        let fused_and = (self.use_count(and_v) == 1 && self.in_block(and_v, bb)).then_some(and_v);
        Some((pred == ICmpPred::Eq, and_v, p, q, fused_and))
    }

    pub(crate) fn lower_vec_icmp(
        &mut self,
        pred: ICmpPred,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, _, _, _, chunks) = vec_neon_info(self.ty(a))?;
        if let Some((invert, _, p, q, _)) = self.match_vec_cmtst(self.cur_ir(), pred, a, b) {
            let rps = self.regs(p)?;
            let rqs = self.regs(q)?;
            let mut out = Vec::with_capacity(chunks);
            for c in 0..chunks {
                let t = self.vbin(VecBinOp::Cmtst, arr, rps[c], rqs[c]);
                out.push(if invert {
                    self.vun(VecUnOp::Not, VArr::B16, t)
                } else {
                    t
                });
            }
            self.set(res, out);
            return Ok(());
        }
        let zero_op = if self.is_vec_const_zero(b) {
            match pred {
                ICmpPred::Eq => Some((a, VecUnOp::CmeqZero, false)),
                ICmpPred::Ne => Some((a, VecUnOp::CmeqZero, true)),
                ICmpPred::Sgt => Some((a, VecUnOp::CmgtZero, false)),
                ICmpPred::Sge => Some((a, VecUnOp::CmgeZero, false)),
                ICmpPred::Slt => Some((a, VecUnOp::CmltZero, false)),
                ICmpPred::Sle => Some((a, VecUnOp::CmleZero, false)),
                _ => None,
            }
        } else if self.is_vec_const_zero(a) {
            match pred {
                ICmpPred::Eq => Some((b, VecUnOp::CmeqZero, false)),
                ICmpPred::Ne => Some((b, VecUnOp::CmeqZero, true)),
                ICmpPred::Sgt => Some((b, VecUnOp::CmltZero, false)),
                ICmpPred::Sge => Some((b, VecUnOp::CmleZero, false)),
                ICmpPred::Slt => Some((b, VecUnOp::CmgtZero, false)),
                ICmpPred::Sle => Some((b, VecUnOp::CmgeZero, false)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((src, uop, invert)) = zero_op {
            let rsrcs = self.regs(src)?;
            let mut out = Vec::with_capacity(chunks);
            for &r in rsrcs.iter().take(chunks) {
                let cmp = self.vun(uop, arr, r);
                let d = if invert {
                    self.vun(VecUnOp::Not, VArr::B16, cmp)
                } else {
                    cmp
                };
                out.push(d);
            }
            self.set(res, out);
            return Ok(());
        }
        let ras = self.regs(a)?;
        let rbs = self.regs(b)?;
        let mut out = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let ra = ras[c];
            let rb = rbs[c];
            let d = match pred {
                ICmpPred::Eq => self.vbin(VecBinOp::Cmeq, arr, ra, rb),
                ICmpPred::Ne => {
                    let eq = self.vbin(VecBinOp::Cmeq, arr, ra, rb);
                    self.vun(VecUnOp::Not, VArr::B16, eq)
                }
                ICmpPred::Sgt => self.vbin(VecBinOp::Cmgt, arr, ra, rb),
                ICmpPred::Sge => self.vbin(VecBinOp::Cmge, arr, ra, rb),
                ICmpPred::Slt => self.vbin(VecBinOp::Cmgt, arr, rb, ra),
                ICmpPred::Sle => self.vbin(VecBinOp::Cmge, arr, rb, ra),
                ICmpPred::Ugt => self.vbin(VecBinOp::Cmhi, arr, ra, rb),
                ICmpPred::Uge => self.vbin(VecBinOp::Cmhs, arr, ra, rb),
                ICmpPred::Ult => self.vbin(VecBinOp::Cmhi, arr, rb, ra),
                ICmpPred::Ule => self.vbin(VecBinOp::Cmhs, arr, rb, ra),
            };
            out.push(d);
        }
        self.set(res, out);
        Ok(())
    }

    pub(crate) fn lower_vec_fcmp(
        &mut self,
        pred: FCmpPred,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(a))?;
        if !lane.is_float() {
            return Err(CodegenError::unsupported("SIMD fcmp on non-float vector"));
        }
        // `#0.0` FP compare folding (`fcmeq`/`fcmgt`/`fcmge`/`fcmlt`/`fcmle #0.0`).
        let zero_fcmp = if self.is_vec_const_fp_zero(b, lane) {
            match pred {
                FCmpPred::Oeq => Some((a, VecUnOp::FcmeqZero, false)),
                FCmpPred::Ogt => Some((a, VecUnOp::FcmgtZero, false)),
                FCmpPred::Oge => Some((a, VecUnOp::FcmgeZero, false)),
                FCmpPred::Olt => Some((a, VecUnOp::FcmltZero, false)),
                FCmpPred::Ole => Some((a, VecUnOp::FcmleZero, false)),
                FCmpPred::Une => Some((a, VecUnOp::FcmeqZero, true)),
                FCmpPred::Ult => Some((a, VecUnOp::FcmgeZero, true)),
                FCmpPred::Ule => Some((a, VecUnOp::FcmgtZero, true)),
                FCmpPred::Ugt => Some((a, VecUnOp::FcmleZero, true)),
                FCmpPred::Uge => Some((a, VecUnOp::FcmltZero, true)),
                _ => None,
            }
        } else if self.is_vec_const_fp_zero(a, lane) {
            match pred {
                FCmpPred::Oeq => Some((b, VecUnOp::FcmeqZero, false)),
                FCmpPred::Ogt => Some((b, VecUnOp::FcmltZero, false)),
                FCmpPred::Oge => Some((b, VecUnOp::FcmleZero, false)),
                FCmpPred::Olt => Some((b, VecUnOp::FcmgtZero, false)),
                FCmpPred::Ole => Some((b, VecUnOp::FcmgeZero, false)),
                FCmpPred::Une => Some((b, VecUnOp::FcmeqZero, true)),
                FCmpPred::Ult => Some((b, VecUnOp::FcmleZero, true)),
                FCmpPred::Ule => Some((b, VecUnOp::FcmltZero, true)),
                FCmpPred::Ugt => Some((b, VecUnOp::FcmgeZero, true)),
                FCmpPred::Uge => Some((b, VecUnOp::FcmgtZero, true)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((src, uop, invert)) = zero_fcmp {
            let rsrcs = self.regs(src)?;
            let mut out = Vec::with_capacity(chunks);
            for &r in rsrcs.iter().take(chunks) {
                let cmp = self.vun(uop, arr, r);
                out.push(if invert {
                    self.vun(VecUnOp::Not, VArr::B16, cmp)
                } else {
                    cmp
                });
            }
            self.set(res, out);
            return Ok(());
        }
        let ras = self.regs(a)?;
        let rbs = self.regs(b)?;
        let mut out = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let ra = ras[c];
            let rb = rbs[c];
            let d = match pred {
                FCmpPred::Oeq => self.vbin(VecBinOp::Fcmeq, arr, ra, rb),
                FCmpPred::Ogt => self.vbin(VecBinOp::Fcmgt, arr, ra, rb),
                FCmpPred::Oge => self.vbin(VecBinOp::Fcmge, arr, ra, rb),
                FCmpPred::Olt => self.vbin(VecBinOp::Fcmgt, arr, rb, ra),
                FCmpPred::Ole => self.vbin(VecBinOp::Fcmge, arr, rb, ra),
                FCmpPred::One => {
                    let gt = self.vbin(VecBinOp::Fcmgt, arr, ra, rb);
                    let lt = self.vbin(VecBinOp::Fcmgt, arr, rb, ra);
                    self.vbin(VecBinOp::Orr, VArr::B16, gt, lt)
                }
                FCmpPred::Ord => {
                    let ge = self.vbin(VecBinOp::Fcmge, arr, ra, rb);
                    let lt = self.vbin(VecBinOp::Fcmgt, arr, rb, ra);
                    self.vbin(VecBinOp::Orr, VArr::B16, ge, lt)
                }
                FCmpPred::Uno => {
                    let ge = self.vbin(VecBinOp::Fcmge, arr, ra, rb);
                    let lt = self.vbin(VecBinOp::Fcmgt, arr, rb, ra);
                    let ord = self.vbin(VecBinOp::Orr, VArr::B16, ge, lt);
                    self.vun(VecUnOp::Not, VArr::B16, ord)
                }
                FCmpPred::Ueq => {
                    let gt = self.vbin(VecBinOp::Fcmgt, arr, ra, rb);
                    let lt = self.vbin(VecBinOp::Fcmgt, arr, rb, ra);
                    let one = self.vbin(VecBinOp::Orr, VArr::B16, gt, lt);
                    self.vun(VecUnOp::Not, VArr::B16, one)
                }
                FCmpPred::Une => {
                    let eq = self.vbin(VecBinOp::Fcmeq, arr, ra, rb);
                    self.vun(VecUnOp::Not, VArr::B16, eq)
                }
                FCmpPred::Ult => {
                    let ge = self.vbin(VecBinOp::Fcmge, arr, ra, rb);
                    self.vun(VecUnOp::Not, VArr::B16, ge)
                }
                FCmpPred::Ule => {
                    let gt = self.vbin(VecBinOp::Fcmgt, arr, ra, rb);
                    self.vun(VecUnOp::Not, VArr::B16, gt)
                }
                FCmpPred::Ugt => {
                    let le = self.vbin(VecBinOp::Fcmge, arr, rb, ra);
                    self.vun(VecUnOp::Not, VArr::B16, le)
                }
                FCmpPred::Uge => {
                    let lt = self.vbin(VecBinOp::Fcmgt, arr, rb, ra);
                    self.vun(VecUnOp::Not, VArr::B16, lt)
                }
            };
            out.push(d);
        }
        self.set(res, out);
        Ok(())
    }

    /// Matches `VecSelect(ICmp(pred, a, b), a, b)` (or `(b, a)`) on integer NEON
    /// lanes (`B16`/`H8`/`S4`) and returns `(mask_val, min_max_op, a, b)`.
    pub(crate) fn match_vec_minmax(
        &self,
        _bb: wz_ir::BlockId,
        inst: &Inst,
    ) -> Option<(ValueId, VecBinOp, ValueId, ValueId)> {
        if inst.op != Opcode::VecSelect || inst.flags.contains(InstFlags::MSB_SELECT) {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() < 3 {
            return None;
        }
        let mask = ValueId::new(ops[0]);
        let t = ValueId::new(ops[1]);
        let f = ValueId::new(ops[2]);
        let (arr, lane, _, _, _) = vec_neon_info(self.ty(inst.result)).ok()?;
        if lane.is_float() || arr == VArr::D2 {
            return None;
        }
        let mdef = self.def_inst(mask)?;
        if mdef.op != Opcode::ICmp {
            return None;
        }
        let pred = ICmpPred::from_u16(mdef.aux)?;
        let mops = self.f.inst_raw_operands(mdef);
        if mops.len() < 2 {
            return None;
        }
        let a = ValueId::new(mops[0]);
        let b = ValueId::new(mops[1]);
        if self.ty(a) != self.ty(inst.result) || self.ty(b) != self.ty(inst.result) {
            return None;
        }
        let op = if t == a && f == b {
            match pred {
                ICmpPred::Slt | ICmpPred::Sle => VecBinOp::Smin,
                ICmpPred::Sgt | ICmpPred::Sge => VecBinOp::Smax,
                ICmpPred::Ult | ICmpPred::Ule => VecBinOp::Umin,
                ICmpPred::Ugt | ICmpPred::Uge => VecBinOp::Umax,
                _ => return None,
            }
        } else if t == b && f == a {
            match pred {
                ICmpPred::Slt | ICmpPred::Sle => VecBinOp::Smax,
                ICmpPred::Sgt | ICmpPred::Sge => VecBinOp::Smin,
                ICmpPred::Ult | ICmpPred::Ule => VecBinOp::Umax,
                ICmpPred::Ugt | ICmpPred::Uge => VecBinOp::Umin,
                _ => return None,
            }
        } else {
            return None;
        };
        Some((mask, op, a, b))
    }

    /// Matches `VecSelect(ICmp(Slt|Sle, x, 0), Neg(x), x)` (or commuted / `Smax(x, Neg(x))` /
    /// `MSB_SELECT(x, Neg(x), x)`) -> NEON `abs`.
    pub(crate) fn match_vec_abs(
        &self,
        bb: BlockId,
        inst: &Inst,
    ) -> Option<(ValueId, [Option<ValueId>; 2])> {
        if inst.op != Opcode::VecSelect {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() < 3 {
            return None;
        }
        let (mask, t, f) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
        let (_, lane, _, _, _) = vec_neon_info(self.ty(inst.result)).ok()?;
        if !lane.is_int() {
            return None;
        }
        let is_neg_of = |cand: ValueId, x: ValueId| -> bool {
            self.def_inst(cand).is_some_and(|d| {
                d.op == Opcode::Neg
                    && self
                        .f
                        .inst_raw_operands(d)
                        .first()
                        .copied()
                        .is_some_and(|o| ValueId::new(o) == x)
            })
        };
        if inst.flags.contains(InstFlags::MSB_SELECT) {
            if mask == f && is_neg_of(t, f) && !self.is_fused(f) {
                let ft = (self.use_count(t) == 1 && self.in_block(t, bb)).then_some(t);
                return Some((f, [None, ft]));
            }
            return None;
        }
        let mdef = self.def_inst(mask)?;
        if mdef.op != Opcode::ICmp {
            return None;
        }
        let pred = ICmpPred::from_u16(mdef.aux)?;
        let mops = self.f.inst_raw_operands(mdef);
        if mops.len() < 2 {
            return None;
        }
        let (ca, cb) = (ValueId::new(mops[0]), ValueId::new(mops[1]));
        if self.ty(ca) != self.ty(inst.result) || self.ty(cb) != self.ty(inst.result) {
            return None;
        }
        let (x, neg_v) = if is_neg_of(t, f) {
            // `t == Neg(x), f == x` -> needs mask true when `x < 0` or `Neg(x) > x`.
            let ok = (self.is_vec_const_zero(cb) && ca == f && matches!(pred, ICmpPred::Slt | ICmpPred::Sle))
                || (self.is_vec_const_zero(ca) && cb == f && matches!(pred, ICmpPred::Sgt | ICmpPred::Sge))
                || (ca == f && cb == t && matches!(pred, ICmpPred::Slt | ICmpPred::Sle))
                || (ca == t && cb == f && matches!(pred, ICmpPred::Sgt | ICmpPred::Sge));
            if !ok {
                return None;
            }
            (f, t)
        } else if is_neg_of(f, t) {
            // `t == x, f == Neg(x)` -> needs mask true when `x >= 0` or `x > Neg(x)`.
            let ok = (self.is_vec_const_zero(cb) && ca == t && matches!(pred, ICmpPred::Sgt | ICmpPred::Sge))
                || (self.is_vec_const_zero(ca) && cb == t && matches!(pred, ICmpPred::Slt | ICmpPred::Sle))
                || (ca == t && cb == f && matches!(pred, ICmpPred::Sgt | ICmpPred::Sge))
                || (ca == f && cb == t && matches!(pred, ICmpPred::Slt | ICmpPred::Sle));
            if !ok {
                return None;
            }
            (t, f)
        } else {
            return None;
        };
        if self.is_fused(x) {
            return None;
        }
        let fm = (self.use_count(mask) == 1 && self.in_block(mask, bb)).then_some(mask);
        let fn_ = (self.use_count(neg_v) == 1 && self.in_block(neg_v, bb)).then_some(neg_v);
        Some((x, [fm, fn_]))
    }
}

#[path = "cast_pairs.rs"]
mod cast_pairs;
#[path = "simd_perm.rs"]
mod simd_perm;
#[cfg(test)]
#[path = "simd_tests.rs"]
mod tests;
