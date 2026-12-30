//! Recombine scalar saturating casts on both halves of an f64x2.
//! Keep both conversions. Truncation alone would change NaN, overflow
//! and negative zero, whereas the vector conversions match each lane.
use super::*;

struct Pair {
    source: ValueId,
    into_int: VecUnOp,
    into_float: VecUnOp,
    folded: [ValueId; 7],
}

impl Lower<'_> {
    fn cast_pair(&self, bb: BlockId, inst: &Inst) -> Option<Pair> {
        use Opcode::*;
        if inst.aux != 1 || self.ty(inst.result) != TypeId::V128_F64 {
            return None;
        }
        let unary = |v, ty| {
            if self.ty(v) != ty || !self.in_block(v, bb) || self.use_count(v) != 1 {
                return None;
            }
            let op = self.def_inst(v)?;
            let &[x] = self.f.inst_raw_operands(op) else {
                return None;
            };
            (op.flags == InstFlags::NONE).then_some((op.op, op.aux, ValueId::new(x)))
        };
        let &[base, hi] = self.f.inst_raw_operands(inst) else {
            return None;
        };
        let (base, hi) = (ValueId::new(base), ValueId::new(hi));
        let (VecSplat, _, lo) = unary(base, TypeId::V128_F64)? else {
            return None;
        };
        let lane = |v, idx| {
            let (back, _, int) = unary(v, TypeId::F64)?;
            let (cast, _, x) = unary(int, TypeId::I64)?;
            let (VecExtractLane, k, src) = unary(x, TypeId::F64)? else {
                return None;
            };
            (k == idx && self.ty(src) == TypeId::V128_F64).then_some(((src, cast, back), int, x))
        };
        let (a, i0, x0) = lane(lo, 0)?;
        let (b, i1, x1) = lane(hi, 1)?;
        if a != b {
            return None;
        }
        let (source, cast, back) = a;
        let into_int = match cast {
            FPToSISat => VecUnOp::Fcvtzs,
            FPToUISat => VecUnOp::Fcvtzu,
            _ => return None,
        };
        let into_float = match back {
            SIToFP => VecUnOp::Scvtf,
            UIToFP => VecUnOp::Ucvtf,
            _ => return None,
        };
        Some(Pair {
            source,
            into_int,
            into_float,
            folded: [base, lo, hi, i0, i1, x0, x1],
        })
    }

    pub(crate) fn fuse_cast_pair(&mut self, bb: BlockId, inst: &Inst) {
        if let Some(pair) = self.cast_pair(bb, inst) {
            for v in pair.folded {
                self.fused[v.index()] = true;
            }
        }
    }

    pub(crate) fn lower_insert_or_cast_pair(
        &mut self,
        id: InstId,
        inst: &Inst,
    ) -> Result<(), CodegenError> {
        let args = self.f.inst_raw_operands(inst);
        let base = ValueId::new(args[0]);
        if self.is_fused(base)
            && let Some(pair) = self.cast_pair(self.f.inst_links[id.index()].block, inst)
        {
            let src = self.reg(pair.source)?;
            let ints = self.vun(pair.into_int, VArr::D2, src);
            let result = self.vun(pair.into_float, VArr::D2, ints);
            self.set(inst.result, vec![result]);
            return Ok(());
        }
        self.lower_vec_insert_lane(base, inst.aux, ValueId::new(args[1]), inst.result)
    }

    // Dot product of a centered i64 pair and the two lanes of one f64 vector.
    fn dot_pair(&self, bb: BlockId, res: ValueId) -> Option<DotPair> {
        use Opcode::*;
        if self.is_o0 || self.ty(res) != TypeId::F64 || self.use_count(res) == 0 {
            return None;
        }
        let binary = |v, op| {
            let i = self.def_inst(v)?;
            if i.op != op {
                return None;
            }
            let &[a, b] = self.f.inst_raw_operands(i) else {
                return None;
            };
            Some((ValueId::new(a), ValueId::new(b)))
        };
        let scaled = |off| {
            let (idx, k) = binary(off, Shl).or_else(|| binary(off, Mul))?;
            let scale = if self.def_inst(off)?.op == Shl { 3 } else { 8 };
            (self.ty(off) == TypeId::I64 && self.ir_const_int(k)? == scale).then_some(idx)
        };
        let lane = |mul, n| {
            let (cast, weight) = binary(mul, FMul)?;
            let ext = self.def_inst(weight)?;
            if ext.op != VecExtractLane || ext.aux != n || self.def_inst(cast)?.op != SIToFP {
                return None;
            }
            let coeff = ValueId::new(self.f.inst_raw_operands(ext)[0]);
            let sub = ValueId::new(self.f.inst_raw_operands(self.def_inst(cast)?)[0]);
            let (load, bias) = binary(sub, Sub)?;
            let folded = [mul, cast, sub, load];
            if self.ty(load) != TypeId::I64
                || self.ty(coeff) != TypeId::V128_F64
                || folded
                    .iter()
                    .any(|&v| !self.in_block(v, bb) || self.use_count(v) != 1)
            {
                return None;
            }
            let ld = self.def_inst(load)?;
            if ld.op != Load || ld.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            let ptr = ValueId::new(self.f.inst_raw_operands(ld)[0]);
            let (base, off) = binary(ptr, PtrOffset)?;
            let key = (base, coeff, self.ir_const_int(bias)? as u64);
            let mut cur = InstId::new(self.f.values[load.index()].def);
            for _ in 0..32 {
                cur = self.f.inst_links[cur.index()].next;
                let i = self.f.insts.get(cur.index())?;
                if i.result == res {
                    return Some((key, ptr, scaled(off)?, folded));
                }
                if i.flags.contains(InstFlags::VOLATILE)
                    || !matches!(
                        i.op,
                        Load | PtrOffset
                            | Shl
                            | Mul
                            | Add
                            | Sub
                            | ConstInt
                            | SIToFP
                            | FMul
                            | VecExtractLane
                    )
                {
                    return None;
                }
            }
            None
        };
        let (a, b) = binary(res, FAdd)?;
        let ((base, coeff, bias), ptr, x, lo) = lane(a, 0)?;
        let (key, _, y, hi) = lane(b, 1)?;
        let (prev, one) = binary(y, Add)?;
        (key == (base, coeff, bias) && prev == x && self.ir_const_int(one)? == 1).then_some(
            DotPair {
                ptr,
                coeff,
                bias,
                folded: [lo, hi],
            },
        )
    }

    pub(crate) fn fuse_dot_pair(&mut self, bb: BlockId, res: ValueId) {
        if let Some(p) = self.dot_pair(bb, res) {
            for v in p.folded.into_iter().flatten() {
                self.fused[v.index()] = true;
            }
        }
    }

    pub(crate) fn lower_dot_pair(&mut self, res: ValueId) -> Result<bool, CodegenError> {
        let Some(p) = self.dot_pair(self.cur_ir(), res) else {
            return Ok(false);
        };
        let addr = self.addr_of(p.ptr)?;
        let weights = self.reg(p.coeff)?;
        let data = self.new_f();
        self.mem(
            true,
            crate::vcode::MemOp::Fp(crate::enc::FpMemSize::Q),
            data,
            &addr,
            0,
        );
        let k = u128::from(p.bias);
        let bias = self.vconst((k | (k << 64)).to_le_bytes());
        let centered = self.vbin(VecBinOp::Sub, VArr::D2, data, bias);
        let xy = self.vun(VecUnOp::Scvtf, VArr::D2, centered);
        let product = self.vbin(VecBinOp::Fmul, VArr::D2, xy, weights);
        let sum = self.vbin(VecBinOp::Faddp, VArr::D2, product, product);
        self.set1(res, sum);
        Ok(true)
    }
}

struct DotPair {
    ptr: ValueId,
    coeff: ValueId,
    bias: u64,
    folded: [[ValueId; 4]; 2],
}
