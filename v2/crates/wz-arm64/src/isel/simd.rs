//! 128-bit NEON SIMD, DotProd, Movemask, and multi-chunk `V256`/`V512` lowering
//! (`05-wz-regalloc-and-arm64.md` §6.7).
//!
//! Supports all six baseline lane types (`i8`, `i16`, `i32`, `i64`, `f32`, `f64`)
//! across `V128` (1 NEON reg), `V256` (2 NEON regs), and `V512` (4 NEON regs).
//! `F16` vectors fail closed cleanly with [`CodegenError::unsupported`].

use wz_ir::{
    BlockId, ConstData, FCmpPred, ICmpPred, Inst, InstFlags, LaneType, Opcode, TypeId, ValueId,
    VecWidth,
};
use wz_regalloc::{Constraint, Operand, RematKind, VReg};

use super::Lower;
use crate::CodegenError;
use crate::enc::{
    A64Inst, Cond, ElemSize, FpSize, FpUnaryOp, LogicOp, Shift, Size, VArr, VReg as PhysVReg,
    VecAcrossOp, VecBinOp, VecShiftOp, VecUnOp,
};
use crate::regs::{VEC_TBL2_HI, VEC_TBL2_LO};
use crate::vcode::{MKind, OpList, use_fixed};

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

    fn vbin(&mut self, op: VecBinOp, arr: VArr, a: VReg, b: VReg) -> VReg {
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

    /// `bsl`: returns `(mask & t) | (~mask & f)` using a `Tied` destination on `mask`.
    fn vbsl(&mut self, mask: VReg, t: VReg, f: VReg) -> VReg {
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
        // Avoid `mov w/x, #imm; dup` for byte-repeated and `movi`/`mvni`-encodable constants,
        // routing them through `vconst` for per-block CSE and loop-invariant hoisting.
        if lane.is_int()
            && let Some(c) = self.const_int(scalar)
            && let Some(bytes) = vec_splat_const_bytes(lane, c as u64)
        {
            let d = self.vconst(bytes);
            self.set(res, vec![d; chunks]);
            return Ok(());
        }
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
            let d = self.new_f();
            self.mov(d, rv);
            d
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

    pub(crate) fn lower_vec_int_binop(
        &mut self,
        op: Opcode,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(a))?;
        if matches!(op, Opcode::Add | Opcode::Sub)
            && let Some((is_sub, signed, _mul_v, _e1, _e2, s1, s2, acc, lo_arr, hi_arr)) =
                self.match_vec_widening_mla(self.cur_ir(), op, a, b)
            && !(is_sub && !signed)
        {
            let (op_lo, op_hi) = match (is_sub, signed) {
                (false, true) => (VecBinOp::Smlal, VecBinOp::Smlal2),
                (false, false) => (VecBinOp::Umlal, VecBinOp::Umlal2),
                (true, true) => (VecBinOp::Smlsl, VecBinOp::Smlsl2),
                (true, false) => unreachable!(),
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
        if matches!(op, Opcode::Add | Opcode::Sub)
            && let Some((is_sub, _mul_v, m1, m2, acc)) =
                self.match_vec_mla_mls(self.cur_ir(), op, a, b)
        {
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
        let ras = self.regs(a)?;
        let rbs = self.regs(b)?;
        let mut out = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let ra = ras[c];
            let rb = rbs[c];
            let r = match op {
                Opcode::Add => self.vbin(VecBinOp::Add, arr, ra, rb),
                Opcode::Sub => self.vbin(VecBinOp::Sub, arr, ra, rb),
                Opcode::Mul => {
                    if arr == VArr::D2 {
                        // NEON lacks `mul.2d`; multiply each 64-bit lane in GPRs.
                        let a0 = self.vumov(ElemSize::D, ra, 0);
                        let a1 = self.vumov(ElemSize::D, ra, 1);
                        let b0 = self.vumov(ElemSize::D, rb, 0);
                        let b1 = self.vumov(ElemSize::D, rb, 1);
                        let p0 = self.new_g();
                        let p1 = self.new_g();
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
            let out: Vec<VReg> = (0..chunks)
                .map(|c| self.vbsl(sign_mask, rbs[c], ras[c]))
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

    fn is_vec_const_zero(&self, v: ValueId) -> bool {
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

    pub(crate) fn lower_vec_icmp(
        &mut self,
        pred: ICmpPred,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, _, _, _, chunks) = vec_neon_info(self.ty(a))?;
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

    pub(crate) fn lower_vec_select(
        &mut self,
        inst: &Inst,
        mask: ValueId,
        t: ValueId,
        f: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(res))?;
        if let Some((_, mm_op, a, b)) = self.match_vec_minmax(self.cur_ir(), inst) {
            let ras = self.regs(a)?;
            let rbs = self.regs(b)?;
            let out: Vec<VReg> = (0..chunks)
                .map(|c| self.vbin(mm_op, arr, ras[c], rbs[c]))
                .collect();
            self.set(res, out);
            return Ok(());
        }
        let rms = self.regs(mask)?;
        let rts = self.regs(t)?;
        let rfs = self.regs(f)?;
        let msb = inst.flags.contains(InstFlags::MSB_SELECT);
        let shift = (lane.bits() - 1) as u8;
        let mut out = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let rm = if msb {
                self.vshift_imm(VecShiftOp::Sshr, arr, rms[c], shift)
            } else {
                rms[c]
            };
            out.push(self.vbsl(rm, rts[c], rfs[c]));
        }
        self.set(res, out);
        Ok(())
    }

    /// Scalar `Select(cond: i1, t: V128/V256/V512, f: V128/V256/V512)`.
    pub(crate) fn lower_vec_scalar_select(
        &mut self,
        cond: ValueId,
        t: ValueId,
        f: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (_, _, _, _, chunks) = vec_storage_info(self.ty(res))?;
        if let Some(k) = self.const_int(cond) {
            return self.alias(res, if k & 1 != 0 { t } else { f });
        }
        // Materialize `t` and `f` BEFORE emitting flags so nothing can clobber NZCV.
        let rts = self.regs(t)?;
        let rfs = self.regs(f)?;
        let cc = self.select_cond_flags(cond)?;
        let mask_g = self.new_g();
        self.real(|o| A64Inst::csetm(Size::X, o.dg(mask_g), cc));
        let mask_v = self.new_f();
        self.real(|o| A64Inst::VecDupGpr {
            arr: VArr::D2,
            rd: o.dv(mask_v),
            rn: o.ug(mask_g),
        });
        let out: Vec<VReg> = (0..chunks)
            .map(|c| self.vbsl(mask_v, rts[c], rfs[c]))
            .collect();
        self.set(res, out);
        Ok(())
    }

    /// Bitcast involving NEON vectors (`V128/V256/V512` same width, or `V128 <-> I128`).
    pub(crate) fn lower_vec_bitcast(
        &mut self,
        a: ValueId,
        res: ValueId,
        st: TypeId,
        dt: TypeId,
    ) -> Result<(), CodegenError> {
        let s_chunks = if st.is_vec() {
            Some(vec_storage_info(st)?.4)
        } else {
            None
        };
        let d_chunks = if dt.is_vec() {
            Some(vec_storage_info(dt)?.4)
        } else {
            None
        };
        if let (Some(sc), Some(dc)) = (s_chunks, d_chunks)
            && sc == dc
        {
            return self.alias(res, a);
        }
        if st == TypeId::I128 && d_chunks == Some(1) {
            let ra = self.regs(a)?;
            let d = self.pack_i64_pair_to_v128(ra[0], ra[1]);
            self.set1(res, d);
            return Ok(());
        }
        if s_chunks == Some(1) && dt == TypeId::I128 {
            let rv = self.reg(a)?;
            let lo = self.vumov(ElemSize::D, rv, 0);
            let hi = self.vumov(ElemSize::D, rv, 1);
            self.set(res, vec![lo, hi]);
            return Ok(());
        }
        Err(CodegenError::unsupported(&format!(
            "SIMD bitcast {st} -> {dt}"
        )))
    }

    fn pack_i64_pair_to_v128(&mut self, lo: VReg, hi: VReg) -> VReg {
        let v0 = self.new_f();
        self.real(|o| A64Inst::FmovFromGpr {
            size: FpSize::D,
            int_size: Size::X,
            rd: o.dv(v0),
            rn: o.ug(lo),
        });
        let v1 = self.new_f();
        let mut o = OpList::default();
        let kv = o.raw(Operand::Use(v0, Constraint::AnyReg));
        let kd = o.raw(Operand::Def(v1, Constraint::Tied(usize::from(kv))));
        let rn = o.ug(hi);
        self.emit(
            MKind::Real(A64Inst::VecInsGpr {
                elem: ElemSize::D,
                rd: PhysVReg::new(kd),
                index: 1,
                rn,
            }),
            o,
        );
        v1
    }

    // --------------------------------------------------- shuffle & swizzle

    /// Emits native single-register NEON permutes (`rev64`, `rev32`, `rev16`,
    /// cyclic `ext` including 64-bit half swaps, and full 128-bit `rev64 + ext #8`)
    /// before falling back to `tbl` + literal-pool mask indices.
    #[allow(clippy::too_many_arguments)]
    fn try_emit_single_reg_perm(
        &mut self,
        arr: VArr,
        cl: usize,
        slice: &[u8],
        base: usize,
        src_len: usize,
        same_ab: bool,
        src: VReg,
    ) -> Option<VReg> {
        if slice.len() != cl || cl == 0 || cl > 16 {
            return None;
        }
        let mut norm = [0usize; 16];
        for (i, &m) in slice.iter().enumerate() {
            let raw = usize::from(m);
            norm[i] = if same_ab {
                if raw >= 2 * src_len {
                    return None;
                }
                raw % src_len
            } else {
                if raw < base || raw >= base + src_len {
                    return None;
                }
                raw - base
            };
        }
        let ns = &norm[..cl];
        if (0..cl).all(|i| ns[i] == i) {
            return Some(src);
        }
        let lane_bytes = 16 / cl;
        let is_rev_group = |g: usize| -> bool {
            cl >= g
                && cl.is_multiple_of(g)
                && ns
                    .iter()
                    .enumerate()
                    .all(|(i, &s)| s == (i / g) * g + (g - 1 - (i % g)))
        };
        if lane_bytes < 8 && is_rev_group(8 / lane_bytes) {
            return Some(self.vun(VecUnOp::Rev64, arr, src));
        }
        if lane_bytes < 4 && is_rev_group(4 / lane_bytes) {
            return Some(self.vun(VecUnOp::Rev32, arr, src));
        }
        if lane_bytes == 1 && is_rev_group(2) {
            return Some(self.vun(VecUnOp::Rev16, arr, src));
        }
        let rot = ns[0];
        if rot > 0 && rot < cl && (0..cl).all(|i| ns[i] == (rot + i) % cl) {
            return Some(self.vext(src, src, (rot * lane_bytes) as u8));
        }
        if lane_bytes < 8 && (0..cl).all(|i| ns[i] == cl - 1 - i) {
            let r = self.vun(VecUnOp::Rev64, arr, src);
            return Some(self.vext(r, r, 8));
        }
        None
    }

    pub(crate) fn lower_vec_shuffle(
        &mut self,
        inst: &Inst,
        a: ValueId,
        b: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, _, lanes, chunk_lanes, chunks) = vec_storage_info(self.ty(res))?;
        let sm = self
            .f
            .aux_shuffles
            .get(inst.aux as usize)
            .copied()
            .ok_or_else(|| CodegenError::new("wz-arm64: invalid shuffle mask index".into()))?;
        let mask = sm.as_slice();
        let n = usize::from(lanes);
        if mask.len() != n {
            return Err(CodegenError::new(format!(
                "wz-arm64: shuffle mask len {} != {n}",
                mask.len()
            )));
        }

        // Identity checks.
        if (0..n).all(|i| usize::from(mask[i]) == i) {
            return self.alias(res, a);
        }
        if (0..n).all(|i| usize::from(mask[i]) == n + i) {
            return self.alias(res, b);
        }

        let cl = usize::from(chunk_lanes);

        // Single-lane broadcast (`dup vd.<arr>, vn.<e>[idx]`).
        if mask.iter().all(|&m| m == mask[0]) && usize::from(mask[0]) < 2 * n {
            let idx = usize::from(mask[0]);
            let (src, lane_idx) = if idx < n {
                (self.regs(a)?[idx / cl], (idx % cl) as u8)
            } else {
                let bi = idx - n;
                (self.regs(b)?[bi / cl], (bi % cl) as u8)
            };
            let d = self.new_f();
            self.real(|o| A64Inst::VecDupElement {
                arr,
                rd: o.dv(d),
                rn: o.uv(src),
                index: lane_idx,
            });
            self.set(res, vec![d; chunks]);
            return Ok(());
        }

        if chunks > 1 {
            let lane_bytes = 16 / cl;
            let ras = self.regs(a)?;
            let rbs = self.regs(b)?;
            let mut srcs = Vec::with_capacity(chunks * 2);
            srcs.extend_from_slice(&ras[..chunks]);
            srcs.extend_from_slice(&rbs[..chunks]);
            let mut out = Vec::with_capacity(chunks);
            for oc in 0..chunks {
                let slice = &mask[oc * cl..(oc + 1) * cl];
                let first_src = usize::from(slice[0]);
                if first_src < 2 * n
                    && first_src % cl == 0
                    && (0..cl).all(|i| usize::from(slice[i]) == first_src + i)
                {
                    out.push(srcs[first_src / cl]);
                    continue;
                }
                if first_src < 2 * n {
                    let sc = first_src / cl;
                    if let Some(perm) =
                        self.try_emit_single_reg_perm(arr, cl, slice, sc * cl, cl, false, srcs[sc])
                    {
                        out.push(perm);
                        continue;
                    }
                }
                let mut acc: Option<VReg> = None;
                for (sc, &src_reg) in srcs.iter().enumerate() {
                    let lo_lane = sc * cl;
                    let hi_lane = lo_lane + cl;
                    let mut idx_bytes = [0xFFu8; 16];
                    let mut any = false;
                    for (i, &m) in slice.iter().enumerate() {
                        let s = usize::from(m);
                        if s >= lo_lane && s < hi_lane {
                            let local = s - lo_lane;
                            for j in 0..lane_bytes {
                                idx_bytes[i * lane_bytes + j] = (local * lane_bytes + j) as u8;
                            }
                            any = true;
                        }
                    }
                    if any {
                        let idx_v = self.vconst(idx_bytes);
                        let part = self.vtbl1(src_reg, idx_v);
                        acc = Some(match acc {
                            None => part,
                            Some(prev) => self.vbin(VecBinOp::Orr, VArr::B16, prev, part),
                        });
                    }
                }
                out.push(acc.unwrap_or_else(|| self.vzero()));
            }
            self.set(res, out);
            return Ok(());
        }

        // Special-case NEON permutes: zip1/2, uzp1/2, trn1/2.
        let is_zip1 = (0..n).all(|i| {
            let want = if i % 2 == 0 { i / 2 } else { n + i / 2 };
            usize::from(mask[i]) == want
        });
        let is_zip2 = (0..n).all(|i| {
            let want = if i % 2 == 0 {
                n / 2 + i / 2
            } else {
                n + n / 2 + i / 2
            };
            usize::from(mask[i]) == want
        });
        let is_uzp1 = (0..n).all(|i| {
            let want = if i < n / 2 { 2 * i } else { n + 2 * (i - n / 2) };
            usize::from(mask[i]) == want
        });
        let is_uzp2 = (0..n).all(|i| {
            let want = if i < n / 2 {
                2 * i + 1
            } else {
                n + 2 * (i - n / 2) + 1
            };
            usize::from(mask[i]) == want
        });
        let is_trn1 = (0..n).all(|i| {
            let want = if i % 2 == 0 { i } else { n + i - 1 };
            usize::from(mask[i]) == want
        });
        let is_trn2 = (0..n).all(|i| {
            let want = if i % 2 == 0 { i + 1 } else { n + i };
            usize::from(mask[i]) == want
        });

        let perm_op = if is_zip1 {
            Some(VecBinOp::Zip1)
        } else if is_zip2 {
            Some(VecBinOp::Zip2)
        } else if is_uzp1 {
            Some(VecBinOp::Uzp1)
        } else if is_uzp2 {
            Some(VecBinOp::Uzp2)
        } else if is_trn1 {
            Some(VecBinOp::Trn1)
        } else if is_trn2 {
            Some(VecBinOp::Trn2)
        } else {
            None
        };
        if let Some(op) = perm_op {
            let ra = self.reg(a)?;
            let rb = self.reg(b)?;
            let d = self.vbin(op, arr, ra, rb);
            self.set1(res, d);
            return Ok(());
        }

        // Special-case `ext` (`a:b` or `b:a` rotated by constant lane count).
        let lane_bytes = 16 / n;
        let first = usize::from(mask[0]);
        if first > 0 && first < n && (0..n).all(|i| usize::from(mask[i]) == first + i) {
            let ra = self.reg(a)?;
            let rb = self.reg(b)?;
            let d = self.vext(ra, rb, (first * lane_bytes) as u8);
            self.set1(res, d);
            return Ok(());
        }
        if first > n
            && first < 2 * n
            && (0..n).all(|i| usize::from(mask[i]) == (first + i) % (2 * n))
        {
            let ra = self.reg(a)?;
            let rb = self.reg(b)?;
            let d = self.vext(rb, ra, ((first - n) * lane_bytes) as u8);
            self.set1(res, d);
            return Ok(());
        }

        // General fallback: native single-register `rev`/`ext`, else 1- or 2-register `tbl`.
        let uses_a = mask.iter().any(|&m| usize::from(m) < n);
        let uses_b = mask.iter().any(|&m| usize::from(m) >= n && usize::from(m) < 2 * n);
        let mut idx_bytes = [0xFFu8; 16];
        let d = if uses_a && !uses_b {
            let ra = self.reg(a)?;
            if let Some(perm) = self.try_emit_single_reg_perm(arr, n, mask, 0, n, false, ra) {
                self.set1(res, perm);
                return Ok(());
            }
            for (i, &m) in mask.iter().enumerate() {
                let src = usize::from(m);
                if src < n {
                    for j in 0..lane_bytes {
                        idx_bytes[i * lane_bytes + j] = (src * lane_bytes + j) as u8;
                    }
                }
            }
            let idx = self.vconst(idx_bytes);
            self.vtbl1(ra, idx)
        } else if uses_b && !uses_a {
            let rb = self.reg(b)?;
            if let Some(perm) = self.try_emit_single_reg_perm(arr, n, mask, n, n, false, rb) {
                self.set1(res, perm);
                return Ok(());
            }
            for (i, &m) in mask.iter().enumerate() {
                let src = usize::from(m);
                if src >= n && src < 2 * n {
                    let s = src - n;
                    for j in 0..lane_bytes {
                        idx_bytes[i * lane_bytes + j] = (s * lane_bytes + j) as u8;
                    }
                }
            }
            let idx = self.vconst(idx_bytes);
            self.vtbl1(rb, idx)
        } else if a == b {
            // Same input value for both halves -> native permute or single-reg `tbl`!
            let ra = self.reg(a)?;
            if let Some(perm) = self.try_emit_single_reg_perm(arr, n, mask, 0, n, true, ra) {
                self.set1(res, perm);
                return Ok(());
            }
            for (i, &m) in mask.iter().enumerate() {
                let src = usize::from(m);
                if src < 2 * n {
                    let s = src % n;
                    for j in 0..lane_bytes {
                        idx_bytes[i * lane_bytes + j] = (s * lane_bytes + j) as u8;
                    }
                }
            }
            let idx = self.vconst(idx_bytes);
            self.vtbl1(ra, idx)
        } else {
            for (i, &m) in mask.iter().enumerate() {
                let src = usize::from(m);
                if src < 2 * n {
                    for j in 0..lane_bytes {
                        idx_bytes[i * lane_bytes + j] = (src * lane_bytes + j) as u8;
                    }
                }
            }
            let ra = self.reg(a)?;
            let rb = self.reg(b)?;
            let idx = self.vconst(idx_bytes);
            self.vtbl2(ra, rb, idx)
        };
        self.set1(res, d);
        Ok(())
    }

    fn swizzle_v128_chunk(&mut self, arr: VArr, chunk_lanes: u8, rt: VReg, ri: VReg) -> VReg {
        if arr == VArr::B16 {
            return self.vtbl1(rt, ri);
        }
        let lb = 16 / usize::from(chunk_lanes);
        let shift = lb.trailing_zeros() as u8;
        let limit = {
            let mut b = [0u8; 16];
            for lane in 0..usize::from(chunk_lanes) {
                b[lane * lb] = chunk_lanes;
            }
            self.vconst(b)
        };
        let oob = self.vbin(VecBinOp::Cmhs, arr, ri, limit);
        let scaled = self.vshift_imm(VecShiftOp::Shl, arr, ri, shift);
        let masked = self.vbin(VecBinOp::Orr, VArr::B16, scaled, oob);
        let mut rep = [0u8; 16];
        let mut add_off = [0u8; 16];
        for lane in 0..usize::from(chunk_lanes) {
            for j in 0..lb {
                rep[lane * lb + j] = (lane * lb) as u8;
                add_off[lane * lb + j] = j as u8;
            }
        }
        let rep_v = self.vconst(rep);
        let add_v = self.vconst(add_off);
        let byte_base = self.vtbl1(masked, rep_v);
        let byte_idx = self.vbin(VecBinOp::Add, VArr::B16, byte_base, add_v);
        let final_idx = self.vbin(VecBinOp::Orr, VArr::B16, byte_idx, oob);
        self.vtbl1(rt, final_idx)
    }

    pub(crate) fn lower_vec_swizzle(
        &mut self,
        table: ValueId,
        indices: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, chunk_lanes, chunks) = vec_neon_info(self.ty(res))?;
        let rts = self.regs(table)?;
        let ris = self.regs(indices)?;
        if chunks == 1 {
            let d = self.swizzle_v128_chunk(arr, chunk_lanes, rts[0], ris[0]);
            self.set1(res, d);
            return Ok(());
        }
        let lb = lane.bytes() as usize;
        let mut out = Vec::with_capacity(chunks);
        for &ri in ris.iter().take(chunks) {
            let mut acc = self.swizzle_v128_chunk(arr, chunk_lanes, rts[0], ri);
            for (tc, &rt) in rts.iter().enumerate().take(chunks).skip(1) {
                let base_lane = (tc as u64) * u64::from(chunk_lanes);
                let mut sub_b = [0u8; 16];
                let le = base_lane.to_le_bytes();
                for l in 0..usize::from(chunk_lanes) {
                    sub_b[l * lb..(l + 1) * lb].copy_from_slice(&le[..lb]);
                }
                let sub_v = self.vconst(sub_b);
                let adj = self.vbin(VecBinOp::Sub, arr, ri, sub_v);
                let part = self.swizzle_v128_chunk(arr, chunk_lanes, rt, adj);
                acc = self.vbin(VecBinOp::Orr, VArr::B16, acc, part);
            }
            out.push(acc);
        }
        self.set(res, out);
        Ok(())
    }

    // --------------------------------------------------- horizontal reductions

    pub(crate) fn lower_vec_reduce(
        &mut self,
        op: Opcode,
        vec: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (arr, lane, _, _, chunks) = vec_neon_info(self.ty(vec))?;
        let rvs = self.regs(vec)?;
        let elem = elem_size(lane);
        if chunks > 1
            && arr == VArr::D2
            && !lane.is_float()
            && matches!(
                op,
                Opcode::VecReduceMin
                    | Opcode::VecReduceMax
                    | Opcode::VecReduceUMin
                    | Opcode::VecReduceUMax
            )
        {
            let cond = match op {
                Opcode::VecReduceMin => Cond::Lt,
                Opcode::VecReduceMax => Cond::Gt,
                Opcode::VecReduceUMin => Cond::Lo,
                _ => Cond::Hi,
            };
            let mut best = self.vumov(ElemSize::D, rvs[0], 0);
            for (c, &rv) in rvs.iter().take(chunks).enumerate() {
                let start = usize::from(c == 0);
                for lane_i in start..2 {
                    let cand = self.vumov(ElemSize::D, rv, lane_i as u8);
                    self.real(|o| A64Inst::cmp(Size::X, o.ug(cand), o.ug(best)));
                    let next = self.new_g();
                    self.real(|o| {
                        A64Inst::csel(
                            crate::enc::CondSelOp::Csel,
                            Size::X,
                            o.dg(next),
                            o.ug(cand),
                            o.ug(best),
                            cond,
                        )
                    });
                    best = next;
                }
            }
            self.set1(res, best);
            return Ok(());
        }
        let mut rv = rvs[0];
        if chunks > 1 {
            let (fold_op, fold_arr) = match op {
                Opcode::VecReduceAdd if lane.is_float() => (VecBinOp::Fadd, arr),
                Opcode::VecReduceAdd => (VecBinOp::Add, arr),
                Opcode::VecReduceMin if lane.is_float() => (VecBinOp::Fminnm, arr),
                Opcode::VecReduceMax if lane.is_float() => (VecBinOp::Fmaxnm, arr),
                Opcode::VecReduceMin => (VecBinOp::Smin, arr),
                Opcode::VecReduceMax => (VecBinOp::Smax, arr),
                Opcode::VecReduceUMin => (VecBinOp::Umin, arr),
                Opcode::VecReduceUMax => (VecBinOp::Umax, arr),
                Opcode::VecReduceAnd => (VecBinOp::And, VArr::B16),
                Opcode::VecReduceOr => (VecBinOp::Orr, VArr::B16),
                Opcode::VecReduceXor => (VecBinOp::Eor, VArr::B16),
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "SIMD {}",
                        op.as_str()
                    )));
                }
            };
            for &next in &rvs[1..chunks] {
                rv = self.vbin(fold_op, fold_arr, rv, next);
            }
        }
        let d = match op {
            Opcode::VecReduceAdd => {
                if lane.is_float() {
                    let s1 = self.vbin(VecBinOp::Faddp, arr, rv, rv);
                    if arr == VArr::S4 {
                        self.vbin(VecBinOp::Faddp, arr, s1, s1)
                    } else {
                        s1
                    }
                } else if arr == VArr::D2 {
                    let p = self.vbin(VecBinOp::Addp, VArr::D2, rv, rv);
                    self.vumov(ElemSize::D, p, 0)
                } else {
                    let s = self.vacross(VecAcrossOp::Addv, arr, rv);
                    self.vumov(elem, s, 0)
                }
            }
            Opcode::VecReduceMin | Opcode::VecReduceMax => {
                if lane.is_float() {
                    let fop = if op == Opcode::VecReduceMin {
                        VecBinOp::Fminnm
                    } else {
                        VecBinOp::Fmaxnm
                    };
                    let hi = self.vext(rv, rv, 8);
                    let m1 = self.vbin(fop, arr, rv, hi);
                    if arr == VArr::S4 {
                        let hi2 = self.vext(m1, m1, 4);
                        self.vbin(fop, arr, m1, hi2)
                    } else {
                        m1
                    }
                } else if arr == VArr::D2 {
                    let l0 = self.vumov(ElemSize::D, rv, 0);
                    let l1 = self.vumov(ElemSize::D, rv, 1);
                    self.real(|o| A64Inst::cmp(Size::X, o.ug(l0), o.ug(l1)));
                    let cond = if op == Opcode::VecReduceMin {
                        Cond::Lt
                    } else {
                        Cond::Gt
                    };
                    let out = self.new_g();
                    self.real(|o| {
                        A64Inst::csel(
                            crate::enc::CondSelOp::Csel,
                            Size::X,
                            o.dg(out),
                            o.ug(l0),
                            o.ug(l1),
                            cond,
                        )
                    });
                    out
                } else {
                    let aop = if op == Opcode::VecReduceMin {
                        VecAcrossOp::Sminv
                    } else {
                        VecAcrossOp::Smaxv
                    };
                    let s = self.vacross(aop, arr, rv);
                    self.vumov(elem, s, 0)
                }
            }
            Opcode::VecReduceUMin | Opcode::VecReduceUMax => {
                if arr == VArr::D2 {
                    let l0 = self.vumov(ElemSize::D, rv, 0);
                    let l1 = self.vumov(ElemSize::D, rv, 1);
                    self.real(|o| A64Inst::cmp(Size::X, o.ug(l0), o.ug(l1)));
                    let cond = if op == Opcode::VecReduceUMin {
                        Cond::Lo
                    } else {
                        Cond::Hi
                    };
                    let out = self.new_g();
                    self.real(|o| {
                        A64Inst::csel(
                            crate::enc::CondSelOp::Csel,
                            Size::X,
                            o.dg(out),
                            o.ug(l0),
                            o.ug(l1),
                            cond,
                        )
                    });
                    out
                } else {
                    let aop = if op == Opcode::VecReduceUMin {
                        VecAcrossOp::Uminv
                    } else {
                        VecAcrossOp::Umaxv
                    };
                    let s = self.vacross(aop, arr, rv);
                    self.vumov(elem, s, 0)
                }
            }
            Opcode::VecReduceAnd | Opcode::VecReduceOr | Opcode::VecReduceXor => {
                let bop = match op {
                    Opcode::VecReduceAnd => VecBinOp::And,
                    Opcode::VecReduceOr => VecBinOp::Orr,
                    _ => VecBinOp::Eor,
                };
                let mut cur = rv;
                let hi8 = self.vext(cur, cur, 8);
                cur = self.vbin(bop, VArr::B16, cur, hi8);
                if matches!(arr, VArr::S4 | VArr::H8 | VArr::B16) {
                    let hi4 = self.vext(cur, cur, 4);
                    cur = self.vbin(bop, VArr::B16, cur, hi4);
                }
                if matches!(arr, VArr::H8 | VArr::B16) {
                    let hi2 = self.vext(cur, cur, 2);
                    cur = self.vbin(bop, VArr::B16, cur, hi2);
                }
                if arr == VArr::B16 {
                    let hi1 = self.vext(cur, cur, 1);
                    cur = self.vbin(bop, VArr::B16, cur, hi1);
                }
                self.vumov(elem, cur, 0)
            }
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "SIMD {}",
                    op.as_str()
                )));
            }
        };
        self.set1(res, d);
        Ok(())
    }

    // --------------------------------------------------- DotProd (sdot/udot)

    pub(crate) fn lower_vec_dot(
        &mut self,
        signed: bool,
        ops: &[u32],
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (_, _, _, _, chunks) = vec_neon_info(self.ty(res))?;
        let (acc_opt, a, b) = match ops {
            [a, b] => (None, ValueId::new(*a), ValueId::new(*b)),
            [acc, a, b] => (
                Some(ValueId::new(*acc)),
                ValueId::new(*a),
                ValueId::new(*b),
            ),
            _ => {
                return Err(CodegenError::new(
                    "wz-arm64: malformed VecSDot/VecUDot operand count".into(),
                ));
            }
        };
        let _ = vec_neon_info(self.ty(a))?;
        let ras = self.regs(a)?;
        let rbs = self.regs(b)?;
        let raccs = match acc_opt {
            Some(acc) => Some(self.regs(acc)?),
            None => None,
        };
        let mut outs = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let ra = ras[c];
            let rb = rbs[c];
            if self.features.dotprod {
                let racc = match &raccs {
                    Some(v) => v[c],
                    None => self.vzero(),
                };
                let d = self.new_f();
                let mut o = OpList::default();
                let kacc = o.raw(Operand::Use(racc, Constraint::AnyReg));
                let kd = o.raw(Operand::Def(d, Constraint::Tied(usize::from(kacc))));
                let rn = o.uv(ra);
                let rm = o.uv(rb);
                self.emit(
                    MKind::Real(A64Inst::vec(
                        if signed {
                            VecBinOp::Sdot
                        } else {
                            VecBinOp::Udot
                        },
                        VArr::S4,
                        PhysVReg::new(kd),
                        rn,
                        rm,
                    )),
                    o,
                );
                outs.push(d);
                continue;
            }

            let widen = if signed {
                VecShiftOp::Sshll
            } else {
                VecShiftOp::Ushll
            };
            let a_lo = self.vshift_imm(widen, VArr::B8, ra, 0);
            let a_hi = self.vshift_imm(widen, VArr::B16, ra, 0);
            let b_lo = self.vshift_imm(widen, VArr::B8, rb, 0);
            let b_hi = self.vshift_imm(widen, VArr::B16, rb, 0);

            let p_lo = self.vbin(VecBinOp::Mul, VArr::H8, a_lo, b_lo);
            let p_hi = self.vbin(VecBinOp::Mul, VArr::H8, a_hi, b_hi);

            let w0 = self.vshift_imm(widen, VArr::H4, p_lo, 0);
            let w1 = self.vshift_imm(widen, VArr::H8, p_lo, 0);
            let w2 = self.vshift_imm(widen, VArr::H4, p_hi, 0);
            let w3 = self.vshift_imm(widen, VArr::H8, p_hi, 0);

            let s01 = self.vbin(VecBinOp::Addp, VArr::S4, w0, w1);
            let s23 = self.vbin(VecBinOp::Addp, VArr::S4, w2, w3);
            let dot = self.vbin(VecBinOp::Addp, VArr::S4, s01, s23);

            let out = match &raccs {
                Some(v) => self.vbin(VecBinOp::Add, VArr::S4, v[c], dot),
                None => dot,
            };
            outs.push(out);
        }
        self.set(res, outs);
        Ok(())
    }

    pub(crate) fn lower_vec_sad_zero(
        &mut self,
        ops: &[u32],
        res: ValueId,
    ) -> Result<(), CodegenError> {
        let (_, _, _, _, chunks) = vec_neon_info(self.ty(res))?;
        let (acc_opt, x) = match ops {
            [x] => (None, ValueId::new(*x)),
            [acc, x] => (Some(ValueId::new(*acc)), ValueId::new(*x)),
            _ => {
                return Err(CodegenError::new(
                    "wz-arm64: malformed VecSadZero operand count".into(),
                ));
            }
        };
        let _ = vec_neon_info(self.ty(x))?;
        let rxs = self.regs(x)?;
        let raccs = match acc_opt {
            Some(acc) => Some(self.regs(acc)?),
            None => None,
        };
        let mut outs = Vec::with_capacity(chunks);
        for c in 0..chunks {
            let rx = rxs[c];
            // Widen 16×u8 -> 8×u16 -> pairwise add to 8×u16 -> 4×u32 -> 2×u64.
            let lo_h = self.vshift_imm(VecShiftOp::Ushll, VArr::B8, rx, 0);
            let hi_h = self.vshift_imm(VecShiftOp::Ushll, VArr::B16, rx, 0);
            let s_h = self.vbin(VecBinOp::Addp, VArr::H8, lo_h, hi_h);
            let w0 = self.vshift_imm(VecShiftOp::Ushll, VArr::H4, s_h, 0);
            let w1 = self.vshift_imm(VecShiftOp::Ushll, VArr::H8, s_h, 0);
            let s_s = self.vbin(VecBinOp::Addp, VArr::S4, w0, w1);
            let q0 = self.vshift_imm(VecShiftOp::Ushll, VArr::S2, s_s, 0);
            let q1 = self.vshift_imm(VecShiftOp::Ushll, VArr::S4, s_s, 0);
            let sad = self.vbin(VecBinOp::Addp, VArr::D2, q0, q1);
            let out = match &raccs {
                Some(v) => self.vbin(VecBinOp::Add, VArr::D2, v[c], sad),
                None => sad,
            };
            outs.push(out);
        }
        self.set(res, outs);
        Ok(())
    }

    // --------------------------------------------------- Movemask (exact + shrn)

    /// Emits the fast 4-bit-per-lane `shrn` nibble extraction for a `v16i8`
    /// `0x00`/`0xFF` comparison mask:
    /// `shrn vT.8b, vMask.8h, #4; fmov xD, dT`.
    pub(crate) fn emit_shrn_movemask_x(&mut self, vmask: ValueId) -> Result<VReg, CodegenError> {
        let rm = self.reg(vmask)?;
        let t = self.vshift_imm(VecShiftOp::Shrn, VArr::B8, rm, 4);
        let x = self.new_g();
        self.real(|o| A64Inst::FmovToGpr {
            size: FpSize::D,
            int_size: Size::X,
            rd: o.dg(x),
            rn: o.uv(t),
        });
        Ok(x)
    }

    fn emit_v128_movemask_chunk(
        &mut self,
        arr: VArr,
        lane: LaneType,
        rv: VReg,
        already_full_mask: bool,
    ) -> VReg {
        let sign_filled = if already_full_mask {
            rv
        } else {
            let shift = (lane.bits() - 1) as u8;
            self.vshift_imm(VecShiftOp::Sshr, arr, rv, shift)
        };
        match arr {
            VArr::B16 => {
                let weights = self.vconst([
                    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
                ]);
                let masked = self.vbin(VecBinOp::And, VArr::B16, sign_filled, weights);
                let p1 = self.vbin(VecBinOp::Addp, VArr::B16, masked, masked);
                let p2 = self.vbin(VecBinOp::Addp, VArr::B16, p1, p1);
                let p3 = self.vbin(VecBinOp::Addp, VArr::B16, p2, p2);
                self.vumov(ElemSize::H, p3, 0)
            }
            VArr::H8 => {
                let mut wb = [0u8; 16];
                for i in 0..8usize {
                    let w = (1u16 << i).to_le_bytes();
                    wb[i * 2..i * 2 + 2].copy_from_slice(&w);
                }
                let weights = self.vconst(wb);
                let masked = self.vbin(VecBinOp::And, VArr::B16, sign_filled, weights);
                let sum = self.vacross(VecAcrossOp::Addv, VArr::H8, masked);
                self.vumov(ElemSize::H, sum, 0)
            }
            VArr::S4 => {
                let mut wb = [0u8; 16];
                for i in 0..4usize {
                    let w = (1u32 << i).to_le_bytes();
                    wb[i * 4..i * 4 + 4].copy_from_slice(&w);
                }
                let weights = self.vconst(wb);
                let masked = self.vbin(VecBinOp::And, VArr::B16, sign_filled, weights);
                let sum = self.vacross(VecAcrossOp::Addv, VArr::S4, masked);
                self.vumov(ElemSize::S, sum, 0)
            }
            VArr::D2 => {
                let mut wb = [0u8; 16];
                wb[0..8].copy_from_slice(&1u64.to_le_bytes());
                wb[8..16].copy_from_slice(&2u64.to_le_bytes());
                let weights = self.vconst(wb);
                let masked = self.vbin(VecBinOp::And, VArr::B16, sign_filled, weights);
                let sum = self.vbin(VecBinOp::Addp, VArr::D2, masked, masked);
                self.vumov(ElemSize::D, sum, 0)
            }
            _ => unreachable!("vec_neon_info only returns B16/H8/S4/D2"),
        }
    }

    pub(crate) fn lower_vec_movemask(
        &mut self,
        vec: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        if self.is_shrn_movemask_val(res) {
            let x = self.emit_shrn_movemask_x(vec)?;
            self.set1(res, x);
            return Ok(());
        }
        let (arr, lane, total_lanes, chunk_lanes, chunks) = vec_neon_info(self.ty(vec))?;
        let rvs = self.regs(vec)?;
        let already_full_mask = is_vec_cmp_mask(self, vec);
        let mut acc = self.emit_v128_movemask_chunk(arr, lane, rvs[0], already_full_mask);
        for (c, &rv) in rvs.iter().take(chunks).enumerate().skip(1) {
            let cm = self.emit_v128_movemask_chunk(arr, lane, rv, already_full_mask);
            let next = self.new_g();
            let shift = (c as u8) * chunk_lanes;
            self.real(|o| A64Inst::LogicalShifted {
                op: LogicOp::Orr,
                size: Size::X,
                rd: o.dg(next),
                rn: o.ug(acc),
                rm: o.ug(cm),
                shift: Shift::Lsl,
                amount: shift,
            });
            acc = next;
        }
        let dst_bits = super::int_bits(self.ty(res)).unwrap_or(64);
        // Each chunk's `umov`/`fmov` already zero-extends into all 64 bits and multi-chunk
        // `orr x` shifts preserve upper zeros above `total_lanes`.
        let out = if dst_bits >= total_lanes {
            acc
        } else {
            self.zext_from(acc, dst_bits)
        };
        self.set1(res, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, FunctionBuilder, FunctionMeta, InstFlags, Module, Opcode, Signature, TypeId};
    use wz_target::{OptLevel, TargetSpec};

    use crate::ModuleCtx;
    use crate::enc::{A64Inst, FpSize, FpUnaryOp, SymRef, VArr, VReg as PhysVReg, VecShiftOp, encode};

    fn compile_words(m: &Module) -> Vec<u32> {
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled =
            crate::compile_module_with_opt(m, &ctx, OptLevel::Default).expect("compile simd test");
        compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn low64_packed_shift_emits_ushr_2s_and_insert_lane0_uses_fmov_d() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // 1. `lshr(a, bitcast(vec_insert(zero, 0x0000_0009_0000_0009, 0), v4i32))`
        //    with `wrap_v128_low64` consumer emits `ushr.2s #9` (no GPR mov / fmov / neg / ushl).
        let mut m1 = Module::new(target);
        let fid1 = m1.define_function(
            "low64_ushr_2s",
            Signature::new(vec![TypeId::V128_I32], vec![TypeId::I64], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m1.defined_func_mut(fid1).unwrap();
            let b0 = f.create_block();
            let a = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            let z = fb.const_vec(TypeId::V128_I64, &[0u8; 16]);
            let sh = fb.const_int(TypeId::I64, 0x0000_0009_0000_0009);
            let packed = fb.vec_insert_lane(z, 0, sh);
            let sh_vec = fb.cast(Opcode::Bitcast, packed, TypeId::V128_I32);
            let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, a, sh_vec);
            let as_i64 = fb.cast(Opcode::Bitcast, shifted, TypeId::V128_I64);
            let out = fb.vec_extract_lane(as_i64, 0);
            fb.ret(&[out]);
        }
        let ws1 = compile_words(&m1);
        let ushr_2s_9_mask = encode(&A64Inst::VecShiftImm {
            op: VecShiftOp::Ushr,
            arr: VArr::S2,
            rd: PhysVReg::new(0),
            rn: PhysVReg::new(0),
            shift: 9,
        }) & 0xFFFF_FC00;
        assert!(
            ws1.iter().any(|&w| (w & 0xFFFF_FC00) == ushr_2s_9_mask),
            "expected ushr.2s #9 for packed low-64 shift: {ws1:#x?}"
        );

        // 2. Negative guard: full 128-bit return value with non-zero-proven upper 64 bits
        //    must NOT emit `ushr.2s` or `ushr.4s`.
        let mut m2 = Module::new(target);
        let fid2 = m2.define_function(
            "low64_ushr_full_used",
            Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I32], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m2.defined_func_mut(fid2).unwrap();
            let b0 = f.create_block();
            let a = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            let z = fb.const_vec(TypeId::V128_I64, &[0u8; 16]);
            let sh = fb.const_int(TypeId::I64, 0x0000_0009_0000_0009);
            let packed = fb.vec_insert_lane(z, 0, sh);
            let sh_vec = fb.cast(Opcode::Bitcast, packed, TypeId::V128_I32);
            let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, a, sh_vec);
            fb.ret(&[shifted]);
        }
        let ws2 = compile_words(&m2);
        let ushr_4s_9_mask = encode(&A64Inst::VecShiftImm {
            op: VecShiftOp::Ushr,
            arr: VArr::S4,
            rd: PhysVReg::new(0),
            rn: PhysVReg::new(0),
            shift: 9,
        }) & 0xFFFF_FC00;
        assert!(
            !ws2.iter().any(|&w| (w & 0xFFFF_FC00) == ushr_2s_9_mask
                || (w & 0xFFFF_FC00) == ushr_4s_9_mask),
            "full 128-bit return must not fold high-64-zero shift to ushr.2s/4s: {ws2:#x?}"
        );

        // 3. `vec_insert(zero, vec_extract(bitcast(v, v2i64), 0), 0)` emits single FP-to-FP
        //    `fmov d, d` (no cross-bank `fmov x, d` / `fmov d, x`).
        let mut m3 = Module::new(target);
        let fid3 = m3.define_function(
            "insert_lane0_fmov_d",
            Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I64], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m3.defined_func_mut(fid3).unwrap();
            let b0 = f.create_block();
            let v = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            let z = fb.const_vec(TypeId::V128_I64, &[0u8; 16]);
            let v64 = fb.cast(Opcode::Bitcast, v, TypeId::V128_I64);
            let lo = fb.vec_extract_lane(v64, 0);
            let out = fb.vec_insert_lane(z, 0, lo);
            fb.ret(&[out]);
        }
        let ws3 = compile_words(&m3);
        let fmov_d_mask = encode(&A64Inst::FpUnary {
            op: FpUnaryOp::Fmov,
            size: FpSize::D,
            rd: PhysVReg::new(0),
            rn: PhysVReg::new(0),
        }) & 0xFFFF_FC00;
        let fmov_x_d_mask = encode(&A64Inst::FmovToGpr {
            size: FpSize::D,
            int_size: crate::enc::Size::X,
            rd: crate::enc::Gpr::new(0),
            rn: PhysVReg::new(0),
        }) & 0xFFFF_FC00;
        assert!(
            ws3.iter().any(|&w| (w & 0xFFFF_FC00) == fmov_d_mask),
            "expected FP-to-FP fmov d, d: {ws3:#x?}"
        );
        assert!(
            !ws3.iter().any(|&w| (w & 0xFFFF_FC00) == fmov_x_d_mask),
            "must not emit cross-bank fmov x, d: {ws3:#x?}"
        );

        // 4. Regression guard: `Bitcast(VecSplat(i64 0x0000_0002_0000_0001, v2i64), v4i32)`
        //    has non-uniform i32 lanes `[1, 2, 1, 2]` and must NOT fold to immediate `ushr.4s #1`.
        let mut m4 = Module::new(target);
        let fid4 = m4.define_function(
            "nonuniform_bitcast_splat_shift",
            Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I32], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m4.defined_func_mut(fid4).unwrap();
            let b0 = f.create_block();
            let a = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            let k = fb.const_int(TypeId::I64, 0x0000_0002_0000_0001);
            let sp = fb.vec_splat(k, TypeId::V128_I64);
            let sh_vec = fb.cast(Opcode::Bitcast, sp, TypeId::V128_I32);
            let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, a, sh_vec);
            fb.ret(&[shifted]);
        }
        let ws4 = compile_words(&m4);
        let ushr_4s_1_mask = encode(&A64Inst::VecShiftImm {
            op: VecShiftOp::Ushr,
            arr: VArr::S4,
            rd: PhysVReg::new(0),
            rn: PhysVReg::new(0),
            shift: 1,
        }) & 0xFFFF_FC00;
        assert!(
            !ws4.iter().any(|&w| (w & 0xFFFF_FC00) == ushr_4s_1_mask),
            "non-uniform Bitcast(VecSplat) must not fold to ushr.4s #1: {ws4:#x?}"
        );

        // 5. Positive case: uniform `Bitcast(VecSplat(i64 0x0000_0009_0000_0009, v2i64), v4i32)`
        //    has uniform i32 lanes `[9, 9, 9, 9]` and folds to immediate `ushr.4s #9`.
        let mut m5 = Module::new(target);
        let fid5 = m5.define_function(
            "uniform_bitcast_splat_shift",
            Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I32], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m5.defined_func_mut(fid5).unwrap();
            let b0 = f.create_block();
            let a = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(b0);
            let k = fb.const_int(TypeId::I64, 0x0000_0009_0000_0009);
            let sp = fb.vec_splat(k, TypeId::V128_I64);
            let sh_vec = fb.cast(Opcode::Bitcast, sp, TypeId::V128_I32);
            let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, a, sh_vec);
            fb.ret(&[shifted]);
        }
        let ws5 = compile_words(&m5);
        assert!(
            ws5.iter().any(|&w| (w & 0xFFFF_FC00) == ushr_4s_9_mask),
            "uniform Bitcast(VecSplat) should fold to ushr.4s #9: {ws5:#x?}"
        );
    }
}
