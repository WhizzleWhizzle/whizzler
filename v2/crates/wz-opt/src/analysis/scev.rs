//! Scalar Evolution (SCEV) and loop backedge-taken count analysis (`06-wz-opt.md` §2.2).

use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId,
    ValueRange,
};

use crate::analysis::dom::DomTree;
use crate::analysis::loops::{LoopForest, LoopId, LoopInfo};

/// Integer no-wrap proofs attached to an [`Scev::AddRec`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct WrapFlags {
    /// No signed wrap across loop iterations.
    pub nsw: bool,
    /// No unsigned wrap across loop iterations.
    pub nuw: bool,
}

/// Symbolic scalar evolution expression for an SSA integer or pointer value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Scev {
    /// Compile-time integer constant (sign-extended to `i128` for widths `>= 8`, `0|1` for `I1`).
    Constant(i128),
    /// Opaque loop-variant or unmodeled SSA value.
    Unknown(ValueId),
    /// Affine add recurrence `{start, +, step}<loop_id>` evaluating to `start + i * step`
    /// on iteration `i` of `loop_id`.
    AddRec {
        start: Box<Scev>,
        step: Box<Scev>,
        loop_id: LoopId,
        flags: WrapFlags,
    },
    /// Symbolic sum of two SCEV expressions.
    Add(Box<Scev>, Box<Scev>),
    /// Symbolic product of two SCEV expressions.
    Mul(Box<Scev>, Box<Scev>),
    /// Zero-extension from `src_bits` to target bit width `dst_bits`.
    ZeroExt {
        expr: Box<Scev>,
        src_bits: u8,
        dst_bits: u8,
    },
    /// Sign-extension to target bit width `u8`.
    SignExt(Box<Scev>, u8),
}

/// Number of times a loop's backedge is taken before exiting.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BackedgeTakenCount {
    /// Exact constant backedge taken count.
    Exact(u128),
    /// Sound inclusive upper bound on the backedge taken count.
    Bounded(u128),
    /// Backedge taken count could not be statically bounded.
    Unknown,
}

/// Memoized Scalar Evolution and trip-count analysis over a [`Function`].
#[derive(Clone, Debug)]
pub struct ScevAnalysis {
    exprs: Vec<Scev>,
    trip_counts: Vec<BackedgeTakenCount>,
}

impl ScevAnalysis {
    /// Computes SCEV expressions for all SSA values and backedge-taken counts for all loops.
    pub fn compute(func: &Function, dom: &DomTree, loops: &LoopForest) -> Self {
        let num_vals = func.values.len();
        let mut builder = ScevBuilder {
            func,
            dom,
            loops,
            cache: vec![None; num_vals],
            visiting: vec![false; num_vals],
        };

        for idx in 0..num_vals {
            let vid = ValueId::from_usize(idx);
            let _ = builder.compute_value(vid);
        }

        let exprs: Vec<Scev> = builder
            .cache
            .into_iter()
            .enumerate()
            .map(|(i, opt)| opt.unwrap_or(Scev::Unknown(ValueId::from_usize(i))))
            .collect();

        let mut analysis = Self {
            exprs,
            trip_counts: vec![BackedgeTakenCount::Unknown; loops.loops.len()],
        };

        for loop_info in &loops.loops {
            let btc = analysis.compute_loop_btc(func, dom, loops, loop_info);
            let idx = loop_info.id.0 as usize;
            if idx < analysis.trip_counts.len() {
                analysis.trip_counts[idx] = btc;
            }
        }

        analysis
    }

    /// Returns the computed [`Scev`] expression for `v`.
    pub fn get(&self, v: ValueId) -> Scev {
        if v.is_valid()
            && let Some(expr) = self.exprs.get(v.index())
        {
            return expr.clone();
        }
        Scev::Unknown(v)
    }

    /// Returns the computed [`BackedgeTakenCount`] for loop `id`.
    pub fn backedge_taken_count(&self, id: LoopId) -> BackedgeTakenCount {
        self.trip_counts
            .get(id.0 as usize)
            .copied()
            .unwrap_or(BackedgeTakenCount::Unknown)
    }

    fn compute_loop_btc(
        &self,
        func: &Function,
        dom: &DomTree,
        loops: &LoopForest,
        loop_info: &LoopInfo,
    ) -> BackedgeTakenCount {
        if loop_info.latches.len() != 1 {
            return BackedgeTakenCount::Unknown;
        }
        let latch = loop_info.latches[0];
        let single_exit = loop_info.exiting_blocks.len() == 1;

        let mut best_exact: Option<u128> = None;
        let mut best_bound: Option<u128> = None;

        for &exiting_bb in &loop_info.exiting_blocks {
            if !dom.dominates(exiting_bb, latch) {
                continue;
            }
            match self.btc_from_exiting_block(func, loops, loop_info.id, exiting_bb) {
                BackedgeTakenCount::Exact(k) => {
                    best_exact = Some(best_exact.map_or(k, |cur| cur.min(k)));
                }
                BackedgeTakenCount::Bounded(k) => {
                    best_bound = Some(best_bound.map_or(k, |cur| cur.min(k)));
                }
                BackedgeTakenCount::Unknown => {}
            }
        }

        if let Some(k) = best_exact {
            if single_exit {
                return BackedgeTakenCount::Exact(k);
            }
            let bound = best_bound.map_or(k, |b| b.min(k));
            return BackedgeTakenCount::Bounded(bound);
        }

        if let Some(k) = best_bound {
            return BackedgeTakenCount::Bounded(k);
        }

        BackedgeTakenCount::Unknown
    }

    fn btc_from_exiting_block(
        &self,
        func: &Function,
        loops: &LoopForest,
        loop_id: LoopId,
        exiting_bb: BlockId,
    ) -> BackedgeTakenCount {
        let Some(blk) = func.blocks.get(exiting_bb.index()) else {
            return BackedgeTakenCount::Unknown;
        };
        if blk.last_inst.is_invalid() {
            return BackedgeTakenCount::Unknown;
        }
        let Some(term) = func.insts.get(blk.last_inst.index()) else {
            return BackedgeTakenCount::Unknown;
        };
        if term.op != Opcode::Branch {
            return BackedgeTakenCount::Unknown;
        }
        let ops = func.inst_raw_operands(term);
        if ops.len() < 3 {
            return BackedgeTakenCount::Unknown;
        }
        let cond_val = ValueId::new(ops[0]);
        let then_bb = BlockId::new(ops[1]);
        let else_bb = BlockId::new(ops[2]);

        let then_in = loops.contains(loop_id, then_bb);
        let else_in = loops.contains(loop_id, else_bb);
        if then_in == else_in {
            return BackedgeTakenCount::Unknown;
        }
        let continue_on_true = then_in;

        let Some(cond_inst) = defining_inst(func, cond_val) else {
            return BackedgeTakenCount::Unknown;
        };
        if cond_inst.op != Opcode::ICmp {
            return BackedgeTakenCount::Unknown;
        }
        let Some(raw_pred) = ICmpPred::from_u16(cond_inst.aux) else {
            return BackedgeTakenCount::Unknown;
        };
        let cmp_ops = func.inst_raw_operands(cond_inst);
        if cmp_ops.len() < 2 {
            return BackedgeTakenCount::Unknown;
        }
        let lhs_val = ValueId::new(cmp_ops[0]);
        let rhs_val = ValueId::new(cmp_ops[1]);

        let Some(width) = func.value_type(lhs_val).and_then(TypeId::int_bits) else {
            return BackedgeTakenCount::Unknown;
        };

        let mut pred = if continue_on_true {
            raw_pred
        } else {
            invert_icmp_pred(raw_pred)
        };

        let lhs_scev = self.get(lhs_val);
        let rhs_scev = self.get(rhs_val);

        let (iv_scev, lim_scev, lim_val) =
            if matches_addrec_for_loop(&lhs_scev, loop_id)
                && is_scev_loop_invariant(func, loops, &rhs_scev, loop_id)
            {
                (lhs_scev, rhs_scev, rhs_val)
            } else if matches_addrec_for_loop(&rhs_scev, loop_id)
                && is_scev_loop_invariant(func, loops, &lhs_scev, loop_id)
            {
                pred = swap_icmp_pred(pred);
                (rhs_scev, lhs_scev, lhs_val)
            } else {
                return BackedgeTakenCount::Unknown;
            };

        let Some(rec) = extract_addrec_parts(&iv_scev, loop_id) else {
            return BackedgeTakenCount::Unknown;
        };

        let Scev::Constant(raw_step) = *rec.step else {
            return BackedgeTakenCount::Unknown;
        };
        let step_c = if let Some(src_bits) = rec.zext_src_bits {
            let step_u = mask_unsigned(raw_step, src_bits);
            if step_u == 0 || step_u > i128::MAX as u128 {
                return BackedgeTakenCount::Unknown;
            }
            step_u as i128
        } else {
            if raw_step == 0 {
                return BackedgeTakenCount::Unknown;
            }
            raw_step
        };

        // Exact constant start and limit.
        if let (&Scev::Constant(raw_start), &Scev::Constant(lim_c)) = (rec.start, &lim_scev) {
            if let Some(src_bits) = rec.zext_src_bits {
                let start_u = mask_unsigned(raw_start, src_bits);
                if start_u > i128::MAX as u128 {
                    return BackedgeTakenCount::Unknown;
                }
                let btc =
                    compute_const_btc(start_u as i128, step_c, lim_c, pred, width, rec.flags);
                if let BackedgeTakenCount::Exact(k) = btc {
                    let max_src = max_unsigned(src_bits);
                    let fits_in_src = k == 0
                        || k.checked_mul(step_c as u128)
                            .and_then(|d| start_u.checked_add(d))
                            .is_some_and(|end| end <= max_src);
                    if fits_in_src {
                        return BackedgeTakenCount::Exact(k);
                    }
                }
                return BackedgeTakenCount::Unknown;
            }
            return compute_const_btc(raw_start, step_c, lim_c, pred, width, rec.flags);
        }

        // Bounded trip count via ValueRange on start and/or limit.
        let start_range = scev_unsigned_range(func, rec.start, rec.zext_src_bits.unwrap_or(width));
        let lim_range = scev_unsigned_range(func, &lim_scev, width)
            .or_else(|| func.value_range(lim_val));
        if let (Some(sr), Some(lr)) = (start_range, lim_range) {
            if let Some(src_bits) = rec.zext_src_bits {
                let max_src = max_unsigned(src_bits);
                if sr.hi > max_src || step_c <= 0 {
                    return BackedgeTakenCount::Unknown;
                }
                let btc = compute_ranged_btc(sr, step_c, lr, pred, width, rec.flags);
                if let BackedgeTakenCount::Bounded(k) = btc {
                    let fits_in_src = k == 0
                        || k.checked_mul(step_c as u128)
                            .and_then(|d| sr.hi.checked_add(d))
                            .is_some_and(|end| end <= max_src);
                    if fits_in_src {
                        return BackedgeTakenCount::Bounded(k);
                    }
                }
                return BackedgeTakenCount::Unknown;
            }
            return compute_ranged_btc(sr, step_c, lr, pred, width, rec.flags);
        }

        BackedgeTakenCount::Unknown
    }
}

struct ScevBuilder<'a> {
    func: &'a Function,
    dom: &'a DomTree,
    loops: &'a LoopForest,
    cache: Vec<Option<Scev>>,
    visiting: Vec<bool>,
}

impl<'a> ScevBuilder<'a> {
    fn compute_value(&mut self, v: ValueId) -> Scev {
        if v.is_invalid() || v.index() >= self.func.values.len() {
            return Scev::Unknown(v);
        }
        if let Some(ref cached) = self.cache[v.index()] {
            return cached.clone();
        }
        if self.visiting[v.index()] {
            return Scev::Unknown(v);
        }

        let meta = self.func.values[v.index()];
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            let expr = Scev::Unknown(v);
            self.cache[v.index()] = Some(expr.clone());
            return expr;
        }

        let inst_id = InstId::new(meta.def);
        let Some(&inst) = self.func.insts.get(inst_id.index()) else {
            let expr = Scev::Unknown(v);
            self.cache[v.index()] = Some(expr.clone());
            return expr;
        };

        self.visiting[v.index()] = true;
        let expr = self.compute_inst(v, inst_id, &inst, meta.ty);
        self.visiting[v.index()] = false;

        self.cache[v.index()] = Some(expr.clone());
        expr
    }

    fn compute_inst(
        &mut self,
        v: ValueId,
        inst_id: InstId,
        inst: &wz_ir::Inst,
        ty: TypeId,
    ) -> Scev {
        match inst.op {
            Opcode::ConstInt => {
                let Some(ConstData::Int(bits)) =
                    self.func.aux_consts.get(inst.ops_start as usize)
                else {
                    return Scev::Unknown(v);
                };
                let width = ty.int_bits().unwrap_or(64);
                Scev::Constant(decode_const_int(*bits, width))
            }
            Opcode::ConstZero if ty.is_int() => Scev::Constant(0),
            Opcode::Phi => self.compute_phi(v, inst_id, inst, ty),
            Opcode::Add => {
                let ops = self.func.inst_raw_operands(inst);
                if ops.len() < 2 {
                    return Scev::Unknown(v);
                }
                let lhs = self.compute_value(ValueId::new(ops[0]));
                let rhs = self.compute_value(ValueId::new(ops[1]));
                let flags = WrapFlags {
                    nsw: inst.flags.contains(InstFlags::NSW),
                    nuw: inst.flags.contains(InstFlags::NUW),
                };
                let inst_bb = self.func.inst_links[inst_id.index()].block;
                self.make_add(lhs, rhs, flags, ty.int_bits(), inst_bb)
            }
            Opcode::Sub => {
                let ops = self.func.inst_raw_operands(inst);
                if ops.len() < 2 {
                    return Scev::Unknown(v);
                }
                let lhs = self.compute_value(ValueId::new(ops[0]));
                let rhs = self.compute_value(ValueId::new(ops[1]));
                let inst_bb = self.func.inst_links[inst_id.index()].block;
                self.make_sub(lhs, rhs, ty.int_bits(), inst_bb)
            }
            Opcode::Neg => {
                let ops = self.func.inst_raw_operands(inst);
                let Some(&src_raw) = ops.first() else {
                    return Scev::Unknown(v);
                };
                let src = self.compute_value(ValueId::new(src_raw));
                make_neg(src, ty.int_bits())
            }
            Opcode::Mul => {
                let ops = self.func.inst_raw_operands(inst);
                if ops.len() < 2 {
                    return Scev::Unknown(v);
                }
                let lhs = self.compute_value(ValueId::new(ops[0]));
                let rhs = self.compute_value(ValueId::new(ops[1]));
                let flags = WrapFlags {
                    nsw: inst.flags.contains(InstFlags::NSW),
                    nuw: inst.flags.contains(InstFlags::NUW),
                };
                let inst_bb = self.func.inst_links[inst_id.index()].block;
                self.make_mul(lhs, rhs, flags, ty.int_bits(), inst_bb)
            }
            Opcode::Shl => {
                let ops = self.func.inst_raw_operands(inst);
                if ops.len() < 2 {
                    return Scev::Unknown(v);
                }
                let width = ty.int_bits().unwrap_or(64);
                let rhs = self.compute_value(ValueId::new(ops[1]));
                if let Scev::Constant(shift) = rhs
                    && shift >= 0
                    && (shift as u32) < u32::from(width)
                {
                    let lhs = self.compute_value(ValueId::new(ops[0]));
                    let scale = 1i128 << (shift as u32);
                    let flags = WrapFlags {
                        nsw: inst.flags.contains(InstFlags::NSW),
                        nuw: inst.flags.contains(InstFlags::NUW),
                    };
                    let inst_bb = self.func.inst_links[inst_id.index()].block;
                    return self.make_mul(lhs, Scev::Constant(scale), flags, Some(width), inst_bb);
                }
                Scev::Unknown(v)
            }
            Opcode::PtrOffset => {
                let ops = self.func.inst_raw_operands(inst);
                if ops.len() < 2 {
                    return Scev::Unknown(v);
                }
                let base = self.compute_value(ValueId::new(ops[0]));
                let off = self.compute_value(ValueId::new(ops[1]));
                let inst_bb = self.func.inst_links[inst_id.index()].block;
                self.make_add(base, off, WrapFlags::default(), None, inst_bb)
            }
            Opcode::ZExt => {
                let ops = self.func.inst_raw_operands(inst);
                let Some(&src_raw) = ops.first() else {
                    return Scev::Unknown(v);
                };
                let src_val = ValueId::new(src_raw);
                let dst_bits = ty.int_bits().unwrap_or(64);
                let src_bits = self
                    .func
                    .value_type(src_val)
                    .and_then(TypeId::int_bits)
                    .unwrap_or(dst_bits);
                let inner = self.compute_value(src_val);
                match inner {
                    Scev::Constant(c) => {
                        let masked = mask_unsigned(c, src_bits);
                        Scev::Constant(decode_const_int(masked, dst_bits))
                    }
                    other => Scev::ZeroExt {
                        expr: Box::new(other),
                        src_bits,
                        dst_bits,
                    },
                }
            }
            Opcode::SExt => {
                let ops = self.func.inst_raw_operands(inst);
                let Some(&src_raw) = ops.first() else {
                    return Scev::Unknown(v);
                };
                let src_val = ValueId::new(src_raw);
                let dst_bits = ty.int_bits().unwrap_or(64);
                let src_bits = self
                    .func
                    .value_type(src_val)
                    .and_then(TypeId::int_bits)
                    .unwrap_or(dst_bits);
                let inner = self.compute_value(src_val);
                match inner {
                    Scev::Constant(c) => Scev::Constant(sext_i128(c, src_bits)),
                    other => Scev::SignExt(Box::new(other), dst_bits),
                }
            }
            _ => Scev::Unknown(v),
        }
    }

    fn compute_phi(
        &mut self,
        v: ValueId,
        inst_id: InstId,
        inst: &wz_ir::Inst,
        ty: TypeId,
    ) -> Scev {
        let bb = self.func.inst_links[inst_id.index()].block;
        let Some(loop_id) = self.loops.loop_of(bb) else {
            return Scev::Unknown(v);
        };
        let Some(loop_info) = self.loops.loops.get(loop_id.0 as usize) else {
            return Scev::Unknown(v);
        };
        if loop_info.header != bb {
            return Scev::Unknown(v);
        }

        let incomings = self.func.phi_incomings(inst);
        if incomings.is_empty() {
            return Scev::Unknown(v);
        }

        let mut outside_val: Option<ValueId> = None;
        let mut backedge_val: Option<ValueId> = None;

        for (pred_bb, inc_val) in incomings {
            if self.loops.contains(loop_id, pred_bb) {
                match backedge_val {
                    None => backedge_val = Some(inc_val),
                    Some(prev) if prev == inc_val => {}
                    Some(_) => return Scev::Unknown(v),
                }
            } else {
                match outside_val {
                    None => outside_val = Some(inc_val),
                    Some(prev) if prev == inc_val => {}
                    Some(_) => return Scev::Unknown(v),
                }
            }
        }

        let (Some(start_val), Some(latch_val)) = (outside_val, backedge_val) else {
            return Scev::Unknown(v);
        };

        // Trivial self-looping phi: start_val is unchanged across iterations.
        if latch_val == v {
            return self.compute_value(start_val);
        }

        let Some((step_scev, flags)) = self.extract_phi_step(v, latch_val, loop_id, ty.int_bits())
        else {
            return Scev::Unknown(v);
        };

        let start_scev = self.compute_value(start_val);
        if !is_scev_loop_invariant(self.func, self.loops, &start_scev, loop_id) {
            return Scev::Unknown(v);
        }

        Scev::AddRec {
            start: Box::new(start_scev),
            step: Box::new(step_scev),
            loop_id,
            flags,
        }
    }

    /// Recognizes `latch_val = phi (+|-|ptr_offset) invariant_step` (including short chains).
    fn extract_phi_step(
        &mut self,
        phi_val: ValueId,
        latch_val: ValueId,
        loop_id: LoopId,
        width: Option<u8>,
    ) -> Option<(Scev, WrapFlags)> {
        self.extract_phi_step_rec(phi_val, latch_val, loop_id, width, 0)
    }

    fn extract_phi_step_rec(
        &mut self,
        phi_val: ValueId,
        cur_val: ValueId,
        loop_id: LoopId,
        width: Option<u8>,
        depth: u32,
    ) -> Option<(Scev, WrapFlags)> {
        if depth > 4 {
            return None;
        }
        let inst = defining_inst(self.func, cur_val)?;
        let ops = self.func.inst_raw_operands(inst);
        if ops.len() < 2 {
            return None;
        }
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);

        match inst.op {
            Opcode::Add => {
                let flags = WrapFlags {
                    nsw: inst.flags.contains(InstFlags::NSW),
                    nuw: inst.flags.contains(InstFlags::NUW),
                };
                if a == phi_val && is_value_loop_invariant(self.func, self.loops, b, loop_id) {
                    let step = self.compute_value(b);
                    if is_scev_loop_invariant(self.func, self.loops, &step, loop_id) {
                        return Some((step, flags));
                    }
                }
                if b == phi_val && is_value_loop_invariant(self.func, self.loops, a, loop_id) {
                    let step = self.compute_value(a);
                    if is_scev_loop_invariant(self.func, self.loops, &step, loop_id) {
                        return Some((step, flags));
                    }
                }
                // Short multi-add chain within the same loop: `(phi + s1) + s2`.
                if is_value_loop_invariant(self.func, self.loops, b, loop_id)
                    && let Some((prev_step, _)) =
                        self.extract_phi_step_rec(phi_val, a, loop_id, width, depth + 1)
                {
                    let s2 = self.compute_value(b);
                    if is_scev_loop_invariant(self.func, self.loops, &s2, loop_id) {
                        let combined = self.make_add(
                            prev_step,
                            s2,
                            WrapFlags::default(),
                            width,
                            BlockId::INVALID,
                        );
                        return Some((combined, WrapFlags::default()));
                    }
                }
                if is_value_loop_invariant(self.func, self.loops, a, loop_id)
                    && let Some((prev_step, _)) =
                        self.extract_phi_step_rec(phi_val, b, loop_id, width, depth + 1)
                {
                    let s1 = self.compute_value(a);
                    if is_scev_loop_invariant(self.func, self.loops, &s1, loop_id) {
                        let combined = self.make_add(
                            prev_step,
                            s1,
                            WrapFlags::default(),
                            width,
                            BlockId::INVALID,
                        );
                        return Some((combined, WrapFlags::default()));
                    }
                }
                None
            }
            Opcode::Sub => {
                if a == phi_val && is_value_loop_invariant(self.func, self.loops, b, loop_id) {
                    let rhs = self.compute_value(b);
                    if is_scev_loop_invariant(self.func, self.loops, &rhs, loop_id) {
                        let step = make_neg(rhs.clone(), width);
                        // Preserve NSW on `sub nsw phi, c` when `-c` does not overflow signed width.
                        let nsw = inst.flags.contains(InstFlags::NSW)
                            && match (rhs, width) {
                                (Scev::Constant(c), Some(w)) => c != min_signed(w),
                                _ => false,
                            };
                        return Some((step, WrapFlags { nsw, nuw: false }));
                    }
                }
                if is_value_loop_invariant(self.func, self.loops, b, loop_id)
                    && let Some((prev_step, _)) =
                        self.extract_phi_step_rec(phi_val, a, loop_id, width, depth + 1)
                {
                    let rhs = self.compute_value(b);
                    if is_scev_loop_invariant(self.func, self.loops, &rhs, loop_id) {
                        let neg_rhs = make_neg(rhs, width);
                        let combined = self.make_add(
                            prev_step,
                            neg_rhs,
                            WrapFlags::default(),
                            width,
                            BlockId::INVALID,
                        );
                        return Some((combined, WrapFlags::default()));
                    }
                }
                None
            }
            Opcode::PtrOffset => {
                if a == phi_val && is_value_loop_invariant(self.func, self.loops, b, loop_id) {
                    let step = self.compute_value(b);
                    if is_scev_loop_invariant(self.func, self.loops, &step, loop_id) {
                        return Some((step, WrapFlags::default()));
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn make_add(
        &self,
        lhs: Scev,
        rhs: Scev,
        flags: WrapFlags,
        width: Option<u8>,
        inst_bb: BlockId,
    ) -> Scev {
        match (lhs, rhs) {
            (Scev::Constant(a), Scev::Constant(b)) => {
                Scev::Constant(wrap_const(a.wrapping_add(b), width))
            }
            (x, Scev::Constant(0)) | (Scev::Constant(0), x) => x,
            (
                Scev::AddRec {
                    start,
                    step,
                    loop_id,
                    flags: f1,
                },
                other,
            ) if is_scev_loop_invariant(self.func, self.loops, &other, loop_id) => {
                let new_flags =
                    self.propagate_addrec_add_flags(loop_id, inst_bb, f1, flags, &other);
                let new_start =
                    self.make_add(*start, other, WrapFlags::default(), width, BlockId::INVALID);
                Scev::AddRec {
                    start: Box::new(new_start),
                    step,
                    loop_id,
                    flags: new_flags,
                }
            }
            (
                other,
                Scev::AddRec {
                    start,
                    step,
                    loop_id,
                    flags: f1,
                },
            ) if is_scev_loop_invariant(self.func, self.loops, &other, loop_id) => {
                let new_flags =
                    self.propagate_addrec_add_flags(loop_id, inst_bb, f1, flags, &other);
                let new_start =
                    self.make_add(*start, other, WrapFlags::default(), width, BlockId::INVALID);
                Scev::AddRec {
                    start: Box::new(new_start),
                    step,
                    loop_id,
                    flags: new_flags,
                }
            }
            (
                Scev::AddRec {
                    start: s1,
                    step: st1,
                    loop_id: l1,
                    ..
                },
                Scev::AddRec {
                    start: s2,
                    step: st2,
                    loop_id: l2,
                    ..
                },
            ) if l1 == l2 => {
                let new_start =
                    self.make_add(*s1, *s2, WrapFlags::default(), width, BlockId::INVALID);
                let new_step =
                    self.make_add(*st1, *st2, WrapFlags::default(), width, BlockId::INVALID);
                if new_step == Scev::Constant(0) {
                    new_start
                } else {
                    Scev::AddRec {
                        start: Box::new(new_start),
                        step: Box::new(new_step),
                        loop_id: l1,
                        flags: WrapFlags::default(),
                    }
                }
            }
            (Scev::Constant(c), other) => Scev::Add(Box::new(other), Box::new(Scev::Constant(c))),
            (a, b) => Scev::Add(Box::new(a), Box::new(b)),
        }
    }

    fn make_sub(&self, lhs: Scev, rhs: Scev, width: Option<u8>, inst_bb: BlockId) -> Scev {
        if lhs == rhs {
            return Scev::Constant(0);
        }
        match (lhs, rhs) {
            (Scev::Constant(a), Scev::Constant(b)) => {
                Scev::Constant(wrap_const(a.wrapping_sub(b), width))
            }
            (x, Scev::Constant(0)) => x,
            (a, b) => {
                let neg_b = make_neg(b, width);
                self.make_add(a, neg_b, WrapFlags::default(), width, inst_bb)
            }
        }
    }

    fn make_mul(
        &self,
        lhs: Scev,
        rhs: Scev,
        flags: WrapFlags,
        width: Option<u8>,
        inst_bb: BlockId,
    ) -> Scev {
        match (lhs, rhs) {
            (Scev::Constant(a), Scev::Constant(b)) => {
                Scev::Constant(wrap_const(a.wrapping_mul(b), width))
            }
            (_, Scev::Constant(0)) | (Scev::Constant(0), _) => Scev::Constant(0),
            (x, Scev::Constant(1)) | (Scev::Constant(1), x) => x,
            (
                Scev::AddRec {
                    start,
                    step,
                    loop_id,
                    flags: f1,
                },
                other,
            ) if is_scev_loop_invariant(self.func, self.loops, &other, loop_id) => {
                let new_flags =
                    self.propagate_addrec_mul_flags(loop_id, inst_bb, f1, flags, &other);
                let new_start =
                    self.make_mul(*start, other.clone(), WrapFlags::default(), width, BlockId::INVALID);
                let new_step =
                    self.make_mul(*step, other, WrapFlags::default(), width, BlockId::INVALID);
                Scev::AddRec {
                    start: Box::new(new_start),
                    step: Box::new(new_step),
                    loop_id,
                    flags: new_flags,
                }
            }
            (
                other,
                Scev::AddRec {
                    start,
                    step,
                    loop_id,
                    flags: f1,
                },
            ) if is_scev_loop_invariant(self.func, self.loops, &other, loop_id) => {
                let new_flags =
                    self.propagate_addrec_mul_flags(loop_id, inst_bb, f1, flags, &other);
                let new_start =
                    self.make_mul(*start, other.clone(), WrapFlags::default(), width, BlockId::INVALID);
                let new_step =
                    self.make_mul(*step, other, WrapFlags::default(), width, BlockId::INVALID);
                Scev::AddRec {
                    start: Box::new(new_start),
                    step: Box::new(new_step),
                    loop_id,
                    flags: new_flags,
                }
            }
            (Scev::Constant(c), other) => Scev::Mul(Box::new(other), Box::new(Scev::Constant(c))),
            (a, b) => Scev::Mul(Box::new(a), Box::new(b)),
        }
    }

    fn dominates_all_latches(&self, loop_id: LoopId, bb: BlockId) -> bool {
        if bb.is_invalid() {
            return false;
        }
        let Some(loop_info) = self.loops.loops.get(loop_id.0 as usize) else {
            return false;
        };
        !loop_info.latches.is_empty()
            && loop_info
                .latches
                .iter()
                .all(|&latch| self.dom.dominates(bb, latch))
    }

    fn propagate_addrec_add_flags(
        &self,
        loop_id: LoopId,
        inst_bb: BlockId,
        rec_flags: WrapFlags,
        add_flags: WrapFlags,
        offset: &Scev,
    ) -> WrapFlags {
        if !self.dominates_all_latches(loop_id, inst_bb) {
            return WrapFlags::default();
        }
        let nuw = rec_flags.nuw
            && add_flags.nuw
            && matches!(offset, Scev::Constant(c) if *c >= 0);
        let nsw = rec_flags.nsw && add_flags.nsw;
        WrapFlags { nsw, nuw }
    }

    fn propagate_addrec_mul_flags(
        &self,
        loop_id: LoopId,
        inst_bb: BlockId,
        rec_flags: WrapFlags,
        mul_flags: WrapFlags,
        scale: &Scev,
    ) -> WrapFlags {
        if !self.dominates_all_latches(loop_id, inst_bb) {
            return WrapFlags::default();
        }
        let positive_const = matches!(scale, Scev::Constant(c) if *c > 0);
        WrapFlags {
            nsw: rec_flags.nsw && mul_flags.nsw && positive_const,
            nuw: rec_flags.nuw && mul_flags.nuw && positive_const,
        }
    }
}

fn make_neg(expr: Scev, width: Option<u8>) -> Scev {
    match expr {
        Scev::Constant(c) => Scev::Constant(wrap_const(c.wrapping_neg(), width)),
        other => Scev::Mul(Box::new(other), Box::new(Scev::Constant(-1))),
    }
}

fn defining_inst(func: &Function, v: ValueId) -> Option<&wz_ir::Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize)
}

fn is_value_loop_invariant(
    func: &Function,
    loops: &LoopForest,
    v: ValueId,
    loop_id: LoopId,
) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let Some(link) = func.inst_links.get(meta.def as usize) else {
        return false;
    };
    link.block.is_valid() && !loops.contains(loop_id, link.block)
}

fn is_scev_loop_invariant(
    func: &Function,
    loops: &LoopForest,
    expr: &Scev,
    loop_id: LoopId,
) -> bool {
    match expr {
        Scev::Constant(_) => true,
        Scev::Unknown(v) => is_value_loop_invariant(func, loops, *v, loop_id),
        Scev::AddRec {
            start,
            step,
            loop_id: rec_loop,
            ..
        } => {
            if *rec_loop == loop_id {
                return false;
            }
            if let Some(rec_info) = loops.loops.get(rec_loop.0 as usize)
                && loops.contains(loop_id, rec_info.header)
            {
                return false;
            }
            is_scev_loop_invariant(func, loops, start, loop_id)
                && is_scev_loop_invariant(func, loops, step, loop_id)
        }
        Scev::Add(a, b) | Scev::Mul(a, b) => {
            is_scev_loop_invariant(func, loops, a, loop_id)
                && is_scev_loop_invariant(func, loops, b, loop_id)
        }
        Scev::ZeroExt { expr: inner, .. } | Scev::SignExt(inner, _) => {
            is_scev_loop_invariant(func, loops, inner, loop_id)
        }
    }
}

fn matches_addrec_for_loop(expr: &Scev, loop_id: LoopId) -> bool {
    extract_addrec_parts(expr, loop_id).is_some()
}

struct ExtractedAddRec<'a> {
    start: &'a Scev,
    step: &'a Scev,
    flags: WrapFlags,
    zext_src_bits: Option<u8>,
    has_sext: bool,
}

fn extract_addrec_parts(expr: &Scev, loop_id: LoopId) -> Option<ExtractedAddRec<'_>> {
    match expr {
        Scev::AddRec {
            start,
            step,
            loop_id: lid,
            flags,
        } if *lid == loop_id => Some(ExtractedAddRec {
            start,
            step,
            flags: *flags,
            zext_src_bits: None,
            has_sext: false,
        }),
        Scev::ZeroExt {
            expr: inner,
            src_bits,
            dst_bits,
        } => {
            if *src_bits == 0 || *src_bits >= 128 || *dst_bits <= *src_bits {
                return None;
            }
            let rec = extract_addrec_parts(inner, loop_id)?;
            if !rec.flags.nuw || rec.has_sext {
                return None;
            }
            let narrow_src = rec.zext_src_bits.map_or(*src_bits, |w| w.min(*src_bits));
            Some(ExtractedAddRec {
                start: rec.start,
                step: rec.step,
                flags: WrapFlags {
                    nsw: true,
                    nuw: true,
                },
                zext_src_bits: Some(narrow_src),
                has_sext: false,
            })
        }
        Scev::SignExt(inner, _) => {
            let rec = extract_addrec_parts(inner, loop_id)?;
            if rec.flags.nsw {
                Some(ExtractedAddRec {
                    has_sext: true,
                    ..rec
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn mask_unsigned(val: i128, width: u8) -> u128 {
    let raw = val as u128;
    if width >= 128 {
        raw
    } else if width == 0 {
        0
    } else {
        raw & ((1u128 << width) - 1)
    }
}

#[inline]
fn max_unsigned(width: u8) -> u128 {
    if width >= 128 {
        u128::MAX
    } else if width == 0 {
        0
    } else {
        (1u128 << width) - 1
    }
}

#[inline]
fn sext_i128(val: i128, width: u8) -> i128 {
    if width >= 128 || width == 0 {
        val
    } else {
        let shift = 128 - u32::from(width);
        (val << shift) >> shift
    }
}

#[inline]
fn decode_const_int(bits: u128, width: u8) -> i128 {
    if width <= 1 {
        (bits & 1) as i128
    } else {
        sext_i128(bits as i128, width)
    }
}

#[inline]
fn wrap_const(val: i128, width: Option<u8>) -> i128 {
    match width {
        Some(w) if w <= 1 => val & 1,
        Some(w) => sext_i128(val, w),
        None => val,
    }
}

#[inline]
fn max_signed(width: u8) -> i128 {
    if width >= 128 {
        i128::MAX
    } else if width <= 1 {
        0
    } else {
        (1i128 << (width - 1)) - 1
    }
}

#[inline]
fn min_signed(width: u8) -> i128 {
    if width >= 128 {
        i128::MIN
    } else if width <= 1 {
        -1
    } else {
        -(1i128 << (width - 1))
    }
}

#[inline]
const fn invert_icmp_pred(pred: ICmpPred) -> ICmpPred {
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

#[inline]
const fn swap_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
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

/// Computes the exact smallest `k >= 0` where `(start + k * step) <pred> limit` becomes false.
fn compute_const_btc(
    start: i128,
    step: i128,
    limit: i128,
    pred: ICmpPred,
    width: u8,
    flags: WrapFlags,
) -> BackedgeTakenCount {
    match pred {
        ICmpPred::Ne => {
            if step > 0 {
                let st = step as u128;
                let diff = mask_unsigned(limit.wrapping_sub(start), width);
                if diff.is_multiple_of(st) {
                    return BackedgeTakenCount::Exact(diff / st);
                }
            } else {
                let st = step.unsigned_abs();
                let diff = mask_unsigned(start.wrapping_sub(limit), width);
                if diff.is_multiple_of(st) {
                    return BackedgeTakenCount::Exact(diff / st);
                }
            }
            BackedgeTakenCount::Unknown
        }
        ICmpPred::Eq => {
            let s = mask_unsigned(start, width);
            let lim = mask_unsigned(limit, width);
            if s != lim {
                BackedgeTakenCount::Exact(0)
            } else {
                // `step != 0` so after 1 step `start + step != start == limit` (unless step == 0 mod 2^W).
                if mask_unsigned(step, width) != 0 {
                    BackedgeTakenCount::Exact(1)
                } else {
                    BackedgeTakenCount::Unknown
                }
            }
        }
        ICmpPred::Ult => {
            if step <= 0 {
                return BackedgeTakenCount::Unknown;
            }
            let s = mask_unsigned(start, width);
            let lim = mask_unsigned(limit, width);
            let st = step as u128;
            let max_u = max_unsigned(width);
            if s >= lim {
                return BackedgeTakenCount::Exact(0);
            }
            let k = (lim - s).div_ceil(st);
            let no_wrap = st == 1
                || flags.nuw
                || k.checked_mul(st)
                    .and_then(|d| s.checked_add(d))
                    .is_some_and(|end| end <= max_u);
            if no_wrap {
                BackedgeTakenCount::Exact(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Ule => {
            if step <= 0 {
                return BackedgeTakenCount::Unknown;
            }
            let s = mask_unsigned(start, width);
            let lim = mask_unsigned(limit, width);
            let max_u = max_unsigned(width);
            if s > lim {
                return BackedgeTakenCount::Exact(0);
            }
            if lim == max_u {
                return BackedgeTakenCount::Unknown;
            }
            let st = step as u128;
            let k = (lim - s + 1).div_ceil(st);
            let no_wrap = st == 1
                || flags.nuw
                || k.checked_mul(st)
                    .and_then(|d| s.checked_add(d))
                    .is_some_and(|end| end <= max_u);
            if no_wrap {
                BackedgeTakenCount::Exact(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Ugt => {
            if step >= 0 {
                return BackedgeTakenCount::Unknown;
            }
            let s = mask_unsigned(start, width);
            let lim = mask_unsigned(limit, width);
            let st = step.unsigned_abs();
            if s <= lim {
                return BackedgeTakenCount::Exact(0);
            }
            let k = (s - lim).div_ceil(st);
            let no_underflow = st == 1 || k.checked_mul(st).is_some_and(|d| d <= s);
            if no_underflow {
                BackedgeTakenCount::Exact(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Uge => {
            if step >= 0 {
                return BackedgeTakenCount::Unknown;
            }
            let s = mask_unsigned(start, width);
            let lim = mask_unsigned(limit, width);
            if s < lim {
                return BackedgeTakenCount::Exact(0);
            }
            if lim == 0 {
                return BackedgeTakenCount::Unknown;
            }
            let st = step.unsigned_abs();
            let k = (s - lim + 1).div_ceil(st);
            let no_underflow = st == 1 || k.checked_mul(st).is_some_and(|d| d <= s);
            if no_underflow {
                BackedgeTakenCount::Exact(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Slt => {
            if step <= 0 {
                return BackedgeTakenCount::Unknown;
            }
            let s = sext_i128(start, width);
            let lim = sext_i128(limit, width);
            let st = step as u128;
            let max_s = max_signed(width);
            if s >= lim {
                return BackedgeTakenCount::Exact(0);
            }
            let diff = lim.abs_diff(s);
            let k = diff.div_ceil(st);
            let no_wrap = st == 1
                || flags.nsw
                || k.checked_mul(st).is_some_and(|d| d <= max_s.abs_diff(s));
            if no_wrap {
                BackedgeTakenCount::Exact(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Sle => {
            if step <= 0 {
                return BackedgeTakenCount::Unknown;
            }
            let s = sext_i128(start, width);
            let lim = sext_i128(limit, width);
            let max_s = max_signed(width);
            if s > lim {
                return BackedgeTakenCount::Exact(0);
            }
            if lim == max_s {
                return BackedgeTakenCount::Unknown;
            }
            let st = step as u128;
            let diff = lim.abs_diff(s).saturating_add(1);
            let k = diff.div_ceil(st);
            let no_wrap = st == 1
                || flags.nsw
                || k.checked_mul(st).is_some_and(|d| d <= max_s.abs_diff(s));
            if no_wrap {
                BackedgeTakenCount::Exact(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Sgt => {
            if step >= 0 {
                return BackedgeTakenCount::Unknown;
            }
            let s = sext_i128(start, width);
            let lim = sext_i128(limit, width);
            let st = step.unsigned_abs();
            let min_s = min_signed(width);
            if s <= lim {
                return BackedgeTakenCount::Exact(0);
            }
            let diff = s.abs_diff(lim);
            let k = diff.div_ceil(st);
            let no_wrap = st == 1
                || flags.nsw
                || k.checked_mul(st).is_some_and(|d| d <= s.abs_diff(min_s));
            if no_wrap {
                BackedgeTakenCount::Exact(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Sge => {
            if step >= 0 {
                return BackedgeTakenCount::Unknown;
            }
            let s = sext_i128(start, width);
            let lim = sext_i128(limit, width);
            let min_s = min_signed(width);
            if s < lim {
                return BackedgeTakenCount::Exact(0);
            }
            if lim == min_s {
                return BackedgeTakenCount::Unknown;
            }
            let st = step.unsigned_abs();
            let diff = s.abs_diff(lim).saturating_add(1);
            let k = diff.div_ceil(st);
            let no_wrap = st == 1
                || flags.nsw
                || k.checked_mul(st).is_some_and(|d| d <= s.abs_diff(min_s));
            if no_wrap {
                BackedgeTakenCount::Exact(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
    }
}

fn scev_unsigned_range(func: &Function, expr: &Scev, width: u8) -> Option<ValueRange> {
    match expr {
        Scev::Constant(c) => {
            let v = mask_unsigned(*c, width);
            Some(ValueRange::new(v, v))
        }
        Scev::Unknown(vid) => func.value_range(*vid),
        _ => None,
    }
}

fn compute_ranged_btc(
    start: ValueRange,
    step: i128,
    limit: ValueRange,
    pred: ICmpPred,
    width: u8,
    flags: WrapFlags,
) -> BackedgeTakenCount {
    let max_u = max_unsigned(width);
    let max_s_u = max_signed(width) as u128;

    match pred {
        ICmpPred::Ult if step > 0 => {
            let st = step as u128;
            if start.lo >= limit.hi {
                return BackedgeTakenCount::Bounded(0);
            }
            let k = (limit.hi - start.lo).div_ceil(st);
            let no_wrap = st == 1
                || flags.nuw
                || k.checked_mul(st)
                    .and_then(|d| start.hi.checked_add(d))
                    .is_some_and(|end| end <= max_u);
            if no_wrap {
                BackedgeTakenCount::Bounded(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Ule if step > 0 => {
            if limit.hi == max_u {
                return BackedgeTakenCount::Unknown;
            }
            let st = step as u128;
            if start.lo > limit.hi {
                return BackedgeTakenCount::Bounded(0);
            }
            let k = (limit.hi - start.lo + 1).div_ceil(st);
            let no_wrap = st == 1
                || flags.nuw
                || k.checked_mul(st)
                    .and_then(|d| start.hi.checked_add(d))
                    .is_some_and(|end| end <= max_u);
            if no_wrap {
                BackedgeTakenCount::Bounded(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Slt if step > 0 && start.hi <= max_s_u && limit.hi <= max_s_u => {
            let st = step as u128;
            if start.lo >= limit.hi {
                return BackedgeTakenCount::Bounded(0);
            }
            let k = (limit.hi - start.lo).div_ceil(st);
            let no_wrap = st == 1
                || flags.nsw
                || k.checked_mul(st)
                    .and_then(|d| start.hi.checked_add(d))
                    .is_some_and(|end| end <= max_s_u);
            if no_wrap {
                BackedgeTakenCount::Bounded(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        ICmpPred::Sle if step > 0 && start.hi <= max_s_u && limit.hi < max_s_u => {
            let st = step as u128;
            if start.lo > limit.hi {
                return BackedgeTakenCount::Bounded(0);
            }
            let k = (limit.hi - start.lo + 1).div_ceil(st);
            let no_wrap = st == 1
                || flags.nsw
                || k.checked_mul(st)
                    .and_then(|d| start.hi.checked_add(d))
                    .is_some_and(|end| end <= max_s_u);
            if no_wrap {
                BackedgeTakenCount::Bounded(k)
            } else {
                BackedgeTakenCount::Unknown
            }
        }
        _ => BackedgeTakenCount::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, ValueRange, verify_function,
    };
    use wz_target::{CallingConv, TargetSpec};

    use super::*;
    use crate::analysis::cfg::CfgInfo;
    use crate::analysis::dom::DomTree;
    use crate::analysis::loops::LoopForest;

    fn test_target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    #[test]
    fn scev_bottom_tested_addrec_and_exact_btc() {
        let mut mb = ModuleBuilder::new(test_target());
        let fid = mb.declare_function("sum", vec![], vec![TypeId::I64], CallingConv::Rust);
        let (iv_val, next_val, scaled_val, zext_val);
        {
            let mut fb = mb.build_function(fid);
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(pre);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let four = fb.const_int(TypeId::I64, 4);
            let ten = fb.const_int(TypeId::I64, 10);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_inst, iv) = fb.phi(TypeId::I64, &[(pre, zero)]);
            iv_val = iv;
            scaled_val = fb.binop(Opcode::Mul, InstFlags::NSW.union(InstFlags::NUW), iv, four);
            let trunc_iv = fb.cast(Opcode::Trunc, iv, TypeId::I32);
            zext_val = fb.cast(Opcode::ZExt, trunc_iv, TypeId::I64);
            next_val = fb.binop(Opcode::Add, InstFlags::NSW.union(InstFlags::NUW), iv, one);
            fb.add_phi_incoming(phi_inst, hdr, next_val);
            let cond = fb.icmp(ICmpPred::Ult, next_val, ten);
            fb.branch(cond, hdr, exit);

            fb.switch_to_block(exit);
            fb.ret(&[next_val]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        verify_function(&module, fid).unwrap();

        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let loops = LoopForest::compute(func, &cfg, &dom);
        assert_eq!(loops.loops.len(), 1);
        let lid = loops.loops[0].id;

        let scev = ScevAnalysis::compute(func, &dom, &loops);
        assert_eq!(
            scev.get(iv_val),
            Scev::AddRec {
                start: Box::new(Scev::Constant(0)),
                step: Box::new(Scev::Constant(1)),
                loop_id: lid,
                flags: WrapFlags { nsw: true, nuw: true },
            }
        );
        assert_eq!(
            scev.get(next_val),
            Scev::AddRec {
                start: Box::new(Scev::Constant(1)),
                step: Box::new(Scev::Constant(1)),
                loop_id: lid,
                flags: WrapFlags { nsw: true, nuw: true },
            }
        );
        assert_eq!(
            scev.get(scaled_val),
            Scev::AddRec {
                start: Box::new(Scev::Constant(0)),
                step: Box::new(Scev::Constant(4)),
                loop_id: lid,
                flags: WrapFlags { nsw: true, nuw: true },
            }
        );
        assert!(matches!(
            scev.get(zext_val),
            Scev::ZeroExt {
                src_bits: 32,
                dst_bits: 64,
                ..
            }
        ));
        assert_eq!(
            scev.backedge_taken_count(lid),
            BackedgeTakenCount::Exact(9)
        );
    }

    #[test]
    fn scev_top_tested_countdown_and_ne_loops() {
        // Top-tested `for (i = 0; i < 10; i++)` => BTC = 10.
        let mut mb = ModuleBuilder::new(test_target());
        let f1 = mb.declare_function("top_tested", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f1);
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(pre);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let ten = fb.const_int(TypeId::I64, 10);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_inst, iv) = fb.phi(TypeId::I64, &[(pre, zero)]);
            let cond = fb.icmp(ICmpPred::Slt, iv, ten);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let next = fb.binop(Opcode::Add, InstFlags::NSW, iv, one);
            fb.add_phi_incoming(phi_inst, body, next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[iv]);
            fb.finish();
        }

        // Countdown loop `for (i = 10; i > 0; i -= 2)` => BTC = 5.
        let f2 = mb.declare_function("countdown", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f2);
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(pre);
            let ten = fb.const_int(TypeId::I64, 10);
            let two = fb.const_int(TypeId::I64, 2);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_inst, iv) = fb.phi(TypeId::I64, &[(pre, ten)]);
            let cond = fb.icmp(ICmpPred::Sgt, iv, zero);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let next = fb.binop(Opcode::Sub, InstFlags::NSW, iv, two);
            fb.add_phi_incoming(phi_inst, body, next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[iv]);
            fb.finish();
        }

        // Multi-exit loop with bounded ValueRange limit => Bounded.
        let f3 = mb.declare_function(
            "ranged_early_exit",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f3);
            let limit = fb.param(0);
            let early = fb.param(1);
            fb.set_value_range(limit, ValueRange::new(0, 32));
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(pre);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_inst, iv) = fb.phi(TypeId::I64, &[(pre, zero)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, limit);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let next = fb.binop(Opcode::Add, InstFlags::NUW, iv, one);
            fb.add_phi_incoming(phi_inst, body, next);
            fb.branch(early, exit, hdr);

            fb.switch_to_block(exit);
            fb.ret(&[iv]);
            fb.finish();
        }

        let module = mb.finish();

        for (fid, expected) in [
            (f1, BackedgeTakenCount::Exact(10)),
            (f2, BackedgeTakenCount::Exact(5)),
            (f3, BackedgeTakenCount::Bounded(32)),
        ] {
            let func = module.defined_func(fid).unwrap();
            verify_function(&module, fid).unwrap();
            let cfg = CfgInfo::compute(func);
            let dom = DomTree::compute(func, &cfg);
            let loops = LoopForest::compute(func, &cfg, &dom);
            let scev = ScevAnalysis::compute(func, &dom, &loops);
            assert_eq!(scev.backedge_taken_count(loops.loops[0].id), expected);
        }
    }
}
