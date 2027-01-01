//! Constant upper-bound evaluation and defined-integer checks for [`DiffProver`].

use super::*;

impl<'a> DiffProver<'a> {
    /// Returns `true` iff `v` is provably free of `undef`/`poison` at `bb` (conservatively
    /// rejecting poison-producing flags like `EXACT`/`NSW`/`NUW` unless proven non-overflowing
    /// or already guarded by a dominating branch at `bb`).
    pub(super) fn is_defined_int(&self, v: ValueId, bb: BlockId, depth: u8) -> bool {
        let mut seen = [ValueId::INVALID; 8];
        let mut seen_len = 0usize;
        self.is_defined_int_rec(v, bb, depth, &mut seen, &mut seen_len)
    }

    fn has_dom_branch_guard(&self, v: ValueId, bb: BlockId) -> bool {
        self.const_hi
            .get(&v)
            .is_some_and(|es| es.iter().any(|&(gbb, _)| self.dom.dominates(gbb, bb)))
            || self
                .const_lo
                .get(&v)
                .is_some_and(|es| es.iter().any(|&(gbb, _)| self.dom.dominates(gbb, bb)))
            || self.nonzero.get(&v).is_some_and(|gs| {
                gs.iter().any(|g| {
                    if g.strict {
                        g.guard_bb != bb && self.dom.dominates(g.guard_bb, bb)
                    } else {
                        self.dom.dominates(g.guard_bb, bb)
                    }
                })
            })
            || self.edges.get(&v).is_some_and(|es| {
                es.iter()
                    .any(|&e| !e.from_nuw_sum && e.guard_bb != BlockId::new(0) && self.edge_active(e, bb))
            })
    }

    fn is_defined_int_rec(
        &self,
        v: ValueId,
        bb: BlockId,
        depth: u8,
        seen: &mut [ValueId; 8],
        seen_len: &mut usize,
    ) -> bool {
        let Some(meta) = self.func.value_meta(v) else { return false };
        if meta.flags.contains(ValueFlags::IS_PARAM) { return true; }
        let Some(inst) = self.func.insts.get(meta.def as usize) else { return false };
        let ops = self.func.inst_raw_operands(inst);
        match inst.op {
            Opcode::ConstInt | Opcode::ConstZero | Opcode::Load | Opcode::Call | Opcode::IndirectCall => true,
            Opcode::ConstUndef | Opcode::ConstPoison => false,
            _ if self.has_dom_branch_guard(v, bb) => true,
            _ if depth == 0 => false,
            Opcode::Phi => {
                if seen[..*seen_len].contains(&v) { return true; }
                if *seen_len >= seen.len() || ops.len() < 2 { return false; }
                let saved = *seen_len;
                seen[*seen_len] = v;
                *seen_len += 1;
                let ok = ops.as_chunks::<2>().0.iter().all(|&[_, v_raw]| {
                    self.is_defined_int_rec(ValueId::new(v_raw), bb, depth - 1, seen, seen_len)
                });
                *seen_len = saved;
                ok
            }
            Opcode::ExtractResult if inst.aux <= 1 && !ops.is_empty() => {
                let Some(ov) = def_inst(self.func, ValueId::new(ops[0])) else { return false };
                matches!(ov.op, Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow)
                    && !ov.flags.contains(InstFlags::SIGNED)
                    && self.func.inst_raw_operands(ov).iter().all(|&a| {
                        self.is_defined_int_rec(ValueId::new(a), bb, depth - 1, seen, seen_len)
                    })
            }
            Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Not
            | Opcode::Ctz
            | Opcode::Clz
            | Opcode::Popcnt
            | Opcode::Bswap => {
                inst.flags == InstFlags::NONE
                    && ops.first().is_some_and(|&a| self.is_defined_int_rec(ValueId::new(a), bb, depth - 1, seen, seen_len))
            }
            Opcode::And | Opcode::Or | Opcode::Xor | Opcode::ICmp => {
                ops.len() >= 2
                    && self.is_defined_int_rec(ValueId::new(ops[0]), bb, depth - 1, seen, seen_len)
                    && self.is_defined_int_rec(ValueId::new(ops[1]), bb, depth - 1, seen, seen_len)
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Neg => {
                inst.flags == InstFlags::NONE
                    && ops.iter().all(|&a| self.is_defined_int_rec(ValueId::new(a), bb, depth - 1, seen, seen_len))
            }
            Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                if inst.flags != InstFlags::NONE || ops.len() < 2 { return false; }
                let Some(w) = int_width_2_64(self.func, v) else { return false };
                const_int_of(self.func, ValueId::new(ops[1])).is_some_and(|(k, _)| k < u128::from(w))
                    && self.is_defined_int_rec(ValueId::new(ops[0]), bb, depth - 1, seen, seen_len)
            }
            Opcode::UDiv | Opcode::URem => {
                inst.flags == InstFlags::NONE
                    && ops.len() >= 2
                    && const_int_of(self.func, ValueId::new(ops[1])).is_some_and(|(c, _)| c >= 1)
                    && self.is_defined_int_rec(ValueId::new(ops[0]), bb, depth - 1, seen, seen_len)
            }
            Opcode::SDiv | Opcode::SRem => {
                let Some(w) = int_width_2_64(self.func, v) else { return false };
                let s_max = (1u128 << (w - 1)) - 1;
                inst.flags == InstFlags::NONE
                    && ops.len() >= 2
                    && const_int_of(self.func, ValueId::new(ops[1])).is_some_and(|(c, _)| c >= 1 && c <= s_max)
                    && self.is_defined_int_rec(ValueId::new(ops[0]), bb, depth - 1, seen, seen_len)
            }
            Opcode::Select => {
                ops.len() >= 3
                    && self.is_defined_int_rec(ValueId::new(ops[0]), bb, depth - 1, seen, seen_len)
                    && self.is_defined_int_rec(ValueId::new(ops[1]), bb, depth - 1, seen, seen_len)
                    && self.is_defined_int_rec(ValueId::new(ops[2]), bb, depth - 1, seen, seen_len)
            }
            _ => false,
        }
    }

    /// Evaluates a proven unsigned constant upper bound on `v` at `bb` through dominating
    /// guards, diff edges, `URem` / `rem_euclid`, `ZExt`, `Shl`, `LShr`, `And`, `Or`,
    /// `Add`, non-underflowing `Sub`, and unsigned-min / saturating-sub `Select`.
    pub(super) fn eval_const_upper_bound(&self, v: ValueId, bb: BlockId, depth: u8) -> Option<u128> {
        let w = int_width_2_64(self.func, v)?;
        let max_w = mask_bits(u128::MAX, w);
        if let Some((c, cw)) = const_int_of(self.func, v) && cw == w {
            return Some(c & max_w);
        }
        if !self.is_defined_int(v, bb, 16) {
            return None;
        }
        let mut best: Option<u128> = self.dom_const_hi(v, bb);
        if let Some(vr) = self.value_range(v) {
            best = Some(best.map_or(vr.hi, |b| b.min(vr.hi)));
        }
        if depth == 0 {
            return best;
        }
        if let Some(adj) = self.edges.get(&v) {
            for &e in adj {
                if e.weight <= 0 && !e.from_nuw_sum && self.edge_active(e, bb)
                    && let Some(ht) = self.eval_const_upper_bound(e.to, bb, depth - 1)
                    && let d = (-e.weight) as u128
                    && ht >= d
                {
                    let cand = ht - d;
                    best = Some(best.map_or(cand, |b| b.min(cand)));
                }
            }
        }
        if let Some(inst) = def_inst(self.func, v) {
            let ops = self.func.inst_raw_operands(inst);
            let derived = match inst.op {
                Opcode::ZExt if !ops.is_empty() => {
                    let src = ValueId::new(ops[0]);
                    let sw = int_width_2_64(self.func, src)?;
                    let smax = mask_bits(u128::MAX, sw);
                    Some(self.eval_const_upper_bound(src, bb, depth - 1).map_or(smax, |h| h.min(smax)))
                }
                Opcode::SExt if !ops.is_empty() => {
                    let src = ValueId::new(ops[0]);
                    let sw = int_width_2_64(self.func, src)?;
                    let s_max = (1u128 << (sw - 1)) - 1;
                    self.eval_const_upper_bound(src, bb, depth - 1).filter(|&h| h <= s_max)
                }
                Opcode::URem if ops.len() >= 2 => const_int_of(self.func, ValueId::new(ops[1]))
                    .filter(|&(c, cw)| cw == w && c >= 1)
                    .map(|(c, _)| (c & max_w) - 1),
                Opcode::And if ops.len() >= 2 => {
                    match (
                        self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1),
                        self.eval_const_upper_bound(ValueId::new(ops[1]), bb, depth - 1),
                    ) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (None, None) => None,
                    }
                }
                Opcode::LShr if ops.len() >= 2 && inst.flags == InstFlags::NONE => {
                    let (k, _) = const_int_of(self.func, ValueId::new(ops[1]))?;
                    (k < u128::from(w)).then(|| {
                        self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1).unwrap_or(max_w) >> k
                    })
                }
                Opcode::Shl if ops.len() >= 2 && inst.flags == InstFlags::NONE => {
                    let (k, _) = const_int_of(self.func, ValueId::new(ops[1]))?;
                    let ha = self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1)?;
                    (k < u128::from(w) && ha <= (max_w >> k)).then_some(ha << k)
                }
                Opcode::Or if ops.len() >= 2 => {
                    let ha = self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1)?;
                    let hb = self.eval_const_upper_bound(ValueId::new(ops[1]), bb, depth - 1)?;
                    let lmask = |x: u128| {
                        if x == 0 { 0u128 } else {
                            let b = 128 - x.leading_zeros();
                            if b >= 128 { u128::MAX } else { (1u128 << b) - 1 }
                        }
                    };
                    Some((ha | lmask(hb)).min(hb | lmask(ha)).min(ha.saturating_add(hb)).min(max_w))
                }
                Opcode::Add if ops.len() >= 2 => {
                    let ha = self.eval_const_upper_bound(ValueId::new(ops[0]), bb, depth - 1)?;
                    let hb = self.eval_const_upper_bound(ValueId::new(ops[1]), bb, depth - 1)?;
                    ha.checked_add(hb).filter(|&s| s <= max_w)
                }
                Opcode::Sub if ops.len() >= 2 => match_fused_urem(self.func, inst, w)
                    .and_then(|(_, d, _)| {
                        const_int_of(self.func, d).filter(|&(c, cw)| cw == w && c >= 1).map(|(c, _)| (c & max_w) - 1)
                    })
                    .or_else(|| {
                        let a = ValueId::new(ops[0]);
                        let (c, cw) = const_int_of(self.func, ValueId::new(ops[1]))?;
                        let cm = c & max_w;
                        if cw != w || cm == 0 { return None; }
                        let no_underflow = inst.flags.contains(InstFlags::NUW)
                            || self.dom_const_lo(a, bb) >= cm
                            || (cm == 1 && self.is_nonzero_depth(a, bb, depth.min(4)));
                        no_underflow.then(|| self.eval_const_upper_bound(a, bb, depth - 1)?.checked_sub(cm)).flatten()
                    }),
                Opcode::Select if ops.len() >= 3 => {
                    self.eval_select_upper_bound(inst, ops, w, max_w, bb, depth)
                }
                _ => None,
            };
            if let Some(d) = derived {
                best = Some(best.map_or(d, |b| b.min(d)));
            }
        }
        best
    }

    fn eval_select_upper_bound(
        &self,
        inst: &Inst,
        ops: &[u32],
        w: u8,
        max_w: u128,
        bb: BlockId,
        depth: u8,
    ) -> Option<u128> {
        let (cv, tv, fv) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]));
        let s_max = (1u128 << (w - 1)) - 1;
        let euclid = (|| {
            let (cl, cr, cp, cw) = extract_int_icmp(self.func, def_inst(self.func, cv)?)?;
            if cw != w { return None; }
            let (r, add_arm) = match (cp, const_int_of(self.func, cr), const_int_of(self.func, cl)) {
                (ICmpPred::Slt, Some((0, _)), _) if cl == fv => (fv, tv),
                (ICmpPred::Sge, Some((0, _)), _) if cl == tv => (tv, fv),
                (ICmpPred::Sgt, _, Some((0, _))) if cr == fv => (fv, tv),
                (ICmpPred::Sle, _, Some((0, _))) if cr == tv => (tv, fv),
                _ => return None,
            };
            let rinst = def_inst(self.func, r)?;
            if rinst.op != Opcode::SRem { return None; }
            let rops = self.func.inst_raw_operands(rinst);
            let (d, dw) = const_int_of(self.func, ValueId::new(*rops.get(1)?))?;
            let dm = d & max_w;
            if dw != w || dm == 0 || dm > s_max { return None; }
            let ainst = def_inst(self.func, add_arm)?;
            if ainst.op != Opcode::Add { return None; }
            let aops = self.func.inst_raw_operands(ainst);
            if aops.len() < 2 { return None; }
            let (aa, ab) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
            let ok = (aa == r && const_int_of(self.func, ab).is_some_and(|(k, kw)| kw == w && (k & max_w) == dm))
                || (ab == r && const_int_of(self.func, aa).is_some_and(|(k, kw)| kw == w && (k & max_w) == dm));
            ok.then_some(dm - 1)
        })();
        if euclid.is_some() {
            return euclid;
        }
        if let Some((true, x, y)) = match_unsigned_minmax_select(self.func, inst, w) {
            return match (
                self.eval_const_upper_bound(x, bb, depth - 1),
                self.eval_const_upper_bound(y, bb, depth - 1),
            ) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
        }
        if let Some(cinst) = def_inst(self.func, cv)
            && let Some((cl, cr, cp, cw)) = extract_int_icmp(self.func, cinst)
            && cw == w
        {
            let same = |u: ValueId, v2: ValueId| {
                u == v2 || const_int_of(self.func, u).is_some_and(|ku| const_int_of(self.func, v2) == Some(ku))
            };
            let is_min = (same(cl, tv) && same(cr, fv) && matches!(cp, ICmpPred::Ult | ICmpPred::Ule))
                || (same(cl, fv) && same(cr, tv) && matches!(cp, ICmpPred::Ugt | ICmpPred::Uge));
            if is_min {
                return match (
                    self.eval_const_upper_bound(tv, bb, depth - 1),
                    self.eval_const_upper_bound(fv, bb, depth - 1),
                ) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                };
            }
        }
        let (inner_c, inv) = unwrap_bool_neg(self.func, cv);
        let (zero_arm, val_arm) = if inv { (fv, tv) } else { (tv, fv) };
        if const_int_of(self.func, zero_arm).is_some_and(|(z, _)| z == 0)
            && let Some(fe) = def_inst(self.func, inner_c)
            && fe.op == Opcode::ExtractResult && fe.aux == 1
            && let Some(ve) = def_inst(self.func, val_arm)
            && ve.op == Opcode::ExtractResult && ve.aux == 0
            && self.func.inst_raw_operands(fe).first() == self.func.inst_raw_operands(ve).first()
            && let Some(&ov_raw) = self.func.inst_raw_operands(fe).first()
            && let Some(ov) = def_inst(self.func, ValueId::new(ov_raw))
            && ov.op == Opcode::SubOverflow && !ov.flags.contains(InstFlags::SIGNED)
            && let &[a, b] = self.func.inst_raw_operands(ov)
        {
            let ha = self.eval_const_upper_bound(ValueId::new(a), bb, depth - 1)?;
            let dec = const_int_of(self.func, ValueId::new(b))
                .filter(|&(_, cw)| cw == w)
                .map_or(0, |(c, _)| c & max_w);
            return Some(ha.saturating_sub(dec));
        }
        Some(
            self.eval_const_upper_bound(tv, bb, depth - 1)?
                .max(self.eval_const_upper_bound(fv, bb, depth - 1)?),
        )
    }
}
