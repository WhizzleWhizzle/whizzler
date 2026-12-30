//! Vectorizes 2-block counted strict-FP early-exit division/accumulation loops
//! (e.g. barycentric interpolation: `if t == x[i] { return y[i]; } q = w[i]/(t - x[i]); ...`).
//!
//! Emits a 4-wide `V256_F64` (x86-64, legalized to `2 x V128_F64` on SSE2) or 2-wide `V128_F64`
//! (AArch64) fast prefix loop that checks `fcmp.oeq(t, vx)` via `vec_movemask` before dividing.
//! Any exact hit jumps directly to the original scalar header with exact `(iv, accs...)`, and the
//! final `1..=vlanes` iterations always finish in the original scalar loop so every exit and
//! accumulator rounding order stays 100% IEEE-754 bit-exact.

use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use Opcode::*;
use wz_ir::{FCmpPred, FunctionBuilder};

const I: TypeId = TypeId::I64;
const F: TypeId = TypeId::F64;

struct AccInfo {
    phi_id: InstId,
    init: ValueId,
    update: ValueId,
    term: ValueId,
    acc_first: bool,
}

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> Option<()> {
    if lp.blocks.len() != 2 || !lp.children.is_empty() {
        return None;
    }
    let h = lp.header;
    let &[body] = lp.latches.as_slice() else {
        return None;
    };
    if body == h || g.preds(h).len() != 2 || g.preds(body) != [h] {
        return None;
    }
    let &pre = g.preds(h).iter().find(|&&p| p != body)?;
    if lp.blocks.contains(&pre)
        || [h, body, pre]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let pre_term = f.insts[f.blocks[pre.index()].last_inst.index()];
    let pre_ok = match pre_term.op {
        Jump => true,
        Branch => {
            let ops = f.inst_raw_operands(&pre_term);
            ops.len() == 3 && (ops[1] == h.raw()) != (ops[2] == h.raw())
        }
        _ => false,
    };
    if !pre_ok {
        return None;
    }

    // 1. Parse header `h`: 1 `i64` IV phi (init 0), 1..=2 `f64` acc phis, `x[iv]`, `fcmp.oeq(t, x[iv])`, `br`.
    let mut iv_phi: Option<(InstId, ValueId, ValueId)> = None;
    let mut acc_phis: Vec<(InstId, ValueId, ValueId, ValueId)> = Vec::new();
    let mut h_other: Vec<Inst> = Vec::new();
    for id in f.block_insts(h) {
        let ins = f.insts[id.index()];
        match ins.op {
            ConstInt | ConstZero | ConstFloat => {}
            Phi => {
                if ins.ops_len != 4 {
                    return None;
                }
                let init = incoming(f, ins, pre)?;
                let next = incoming(f, ins, body)?;
                match f.value_type(ins.result)? {
                    I => {
                        if iv_phi.is_some() || const_int_of(f, init) != Some((0, 64)) {
                            return None;
                        }
                        iv_phi = Some((id, ins.result, next));
                    }
                    F => acc_phis.push((id, ins.result, init, next)),
                    _ => return None,
                }
            }
            _ => h_other.push(ins),
        }
    }
    let (iv_phi_id, iv, iv_next) = iv_phi?;
    if !(1..=2).contains(&acc_phis.len()) {
        return None;
    }
    let [sh_i, ptr_i, ld_x, cmp_i, hbr_i] = h_other.as_slice() else {
        return None;
    };
    if sh_i.op != Shl
        || ptr_i.op != PtrOffset
        || ld_x.op != Load
        || ld_x.aux != 0
        || ld_x.flags != InstFlags::NONE
        || f.value_type(ld_x.result) != Some(F)
        || cmp_i.op != FCmp
        || cmp_i.flags != InstFlags::NONE
        || hbr_i.op != Branch
    {
        return None;
    }
    let &[sh_a, sh_b] = f.inst_raw_operands(sh_i) else {
        return None;
    };
    if ValueId::new(sh_a) != iv || const_int_of(f, ValueId::new(sh_b)) != Some((3, 64)) {
        return None;
    }
    let &[px_base, px_off] = f.inst_raw_operands(ptr_i) else {
        return None;
    };
    if px_off != sh_i.result.raw() || f.inst_raw_operands(ld_x) != [ptr_i.result.raw(), 8] {
        return None;
    }
    let base_x = ValueId::new(px_base);
    let &[hbr_c, hbr_t, hbr_f] = f.inst_raw_operands(hbr_i) else {
        return None;
    };
    if hbr_c != cmp_i.result.raw() {
        return None;
    }
    let raw_fpred = FCmpPred::from_u16(cmp_i.aux)?;
    let (hit_on_true, exit_hit) =
        if BlockId::new(hbr_f) == body && !lp.blocks.contains(&BlockId::new(hbr_t)) {
            (true, BlockId::new(hbr_t))
        } else if BlockId::new(hbr_t) == body && !lp.blocks.contains(&BlockId::new(hbr_f)) {
            (false, BlockId::new(hbr_f))
        } else {
            return None;
        };
    let hit_pred = if hit_on_true {
        raw_fpred
    } else {
        match raw_fpred {
            FCmpPred::Une => FCmpPred::Oeq,
            FCmpPred::One => FCmpPred::Ueq,
            _ => return None,
        }
    };
    if hit_pred != FCmpPred::Oeq || exit_hit == h || exit_hit == body {
        return None;
    }
    let &[ca, cb] = f.inst_raw_operands(cmp_i) else {
        return None;
    };
    let xi = ld_x.result;
    let t_val = if ValueId::new(cb) == xi {
        ValueId::new(ca)
    } else if ValueId::new(ca) == xi {
        ValueId::new(cb)
    } else {
        return None;
    };

    let outside = |v: ValueId| {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    if !outside(base_x) || !outside(t_val) || f.value_type(t_val) != Some(F) {
        return None;
    }

    // 2. Parse `body` (`latch`): pure elementwise FP ops (with >= 1 FDiv) + indexed `f64` loads + acc updates + counted latch.
    let b_last = f.blocks[body.index()].last_inst;
    let b_term = f.insts[b_last.index()];
    if b_term.op != Branch {
        return None;
    }
    let &[bc, bt, bf] = f.inst_raw_operands(&b_term) else {
        return None;
    };
    if BlockId::new(bt) != h || lp.blocks.contains(&BlockId::new(bf)) {
        return None;
    }
    let bcmp = def(f, ValueId::new(bc))?;
    if bcmp.op != ICmp || bcmp.flags != InstFlags::NONE {
        return None;
    }
    let bpred = ICmpPred::from_u16(bcmp.aux)?;
    if !matches!(bpred, ICmpPred::Slt | ICmpPred::Ult) {
        return None;
    }
    let &[ba, bb_n] = f.inst_raw_operands(&bcmp) else {
        return None;
    };
    if ValueId::new(ba) != iv_next {
        return None;
    }
    let (n, 64) = const_int_of(f, ValueId::new(bb_n))? else {
        return None;
    };
    let vec_ty = if arch == wz_target::Arch::X86_64 {
        TypeId::V256_F64
    } else {
        TypeId::V128_F64
    };
    let vlanes: u128 = if vec_ty == TypeId::V256_F64 { 4 } else { 2 };
    if !(vlanes * 3..=1_048_576).contains(&n) {
        return None;
    }
    let iv_step = def(f, iv_next)?;
    if iv_step.op != Add {
        return None;
    }
    let &[ia, ib] = f.inst_raw_operands(&iv_step) else {
        return None;
    };
    if !((ValueId::new(ia) == iv && const_int_of(f, ValueId::new(ib)) == Some((1, 64)))
        || (ValueId::new(ib) == iv && const_int_of(f, ValueId::new(ia)) == Some((1, 64))))
    {
        return None;
    }

    let acc_phi_set: FxHashSet<ValueId> = acc_phis.iter().map(|a| a.1).collect();
    let acc_upd_set: FxHashSet<ValueId> = acc_phis.iter().map(|a| a.3).collect();
    let mut ptr_bases: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut all_bases: Vec<ValueId> = vec![base_x];
    let mut vec_ops: Vec<Inst> = Vec::new();
    let mut lane_srcs: FxHashSet<ValueId> = FxHashSet::default();
    lane_srcs.insert(xi);
    let mut has_fdiv = false;
    let mut acc_infos: Vec<AccInfo> = Vec::new();

    for id in f.block_insts(body) {
        if id == b_last {
            break;
        }
        let ins = f.insts[id.index()];
        if ins.result == iv_next || ins.result == bcmp.result {
            continue;
        }
        match ins.op {
            ConstInt | ConstZero | ConstFloat => {}
            PtrOffset => {
                let &[pb, po] = f.inst_raw_operands(&ins) else {
                    return None;
                };
                let base = ValueId::new(pb);
                if po != sh_i.result.raw() || !outside(base) {
                    return None;
                }
                ptr_bases.insert(ins.result, base);
            }
            Load => {
                if ins.aux != 0
                    || ins.flags != InstFlags::NONE
                    || f.value_type(ins.result) != Some(F)
                {
                    return None;
                }
                let &[lp_raw, 8] = f.inst_raw_operands(&ins) else {
                    return None;
                };
                let &base = ptr_bases.get(&ValueId::new(lp_raw))?;
                if !all_bases.contains(&base) {
                    all_bases.push(base);
                }
                vec_ops.push(ins);
                lane_srcs.insert(ins.result);
            }
            FAdd if acc_upd_set.contains(&ins.result) => {
                if ins.flags != InstFlags::NONE || f.value_type(ins.result) != Some(F) {
                    return None;
                }
                let &(phi_id, phi_val, init, update) =
                    acc_phis.iter().find(|a| a.3 == ins.result)?;
                let &[fa, fb] = f.inst_raw_operands(&ins) else {
                    return None;
                };
                let (fa, fb) = (ValueId::new(fa), ValueId::new(fb));
                let (acc_first, term) = if fa == phi_val && lane_srcs.contains(&fb) {
                    (true, fb)
                } else if fb == phi_val && lane_srcs.contains(&fa) {
                    (false, fa)
                } else {
                    return None;
                };
                acc_infos.push(AccInfo {
                    phi_id,
                    init,
                    update,
                    term,
                    acc_first,
                });
            }
            FAdd | FSub | FMul | FDiv | FNeg => {
                if ins.flags != InstFlags::NONE || f.value_type(ins.result) != Some(F) {
                    return None;
                }
                let ops = f.inst_raw_operands(&ins);
                if !ops.iter().all(|&w| {
                    let v = ValueId::new(w);
                    !acc_phi_set.contains(&v) && (outside(v) || lane_srcs.contains(&v))
                }) {
                    return None;
                }
                if ins.op == FDiv {
                    has_fdiv = true;
                }
                vec_ops.push(ins);
                lane_srcs.insert(ins.result);
            }
            _ => return None,
        }
    }
    if !has_fdiv
        || acc_infos.len() != acc_phis.len()
        || all_bases.len() > 4
        || vec_ops.len() > 24
    {
        return None;
    }

    // 3. Memory safety: prove every array base has `>= n * 8` readable bytes (or guard non-null).
    let needed_bytes = u64::try_from(n).ok()?.checked_mul(8)?;
    let mut nonnull_bases: Vec<ValueId> = Vec::new();
    for &base in &all_bases {
        if scan::proven_readable_bytes(f, module, g, base) >= needed_bytes {
            continue;
        }
        if scan::proven_readable_bytes_if_nonnull(f, module, g, base) >= needed_bytes {
            nonnull_bases.push(base);
        } else {
            return None;
        }
    }

    // 4. Emit `[vguard, vloop, vstep]` leaving scalar `h -> body` untouched for hits & tail `1..=vlanes`.
    let limit = (n - 1) & !(vlanes - 1);
    if limit < vlanes {
        return None;
    }
    let [vguard, vloop, vstep] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, pre, h, vguard);

    let (v_iv, v_next, v_accs, s_accs) = {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(vguard);
        let c0 = b.const_int(I, 0);
        let c3 = b.const_int(I, 3);
        let cstep = b.const_int(I, vlanes);
        let clim = b.const_int(I, limit);
        let z32 = b.const_int(TypeId::I32, 0);
        let vt = b.vec_splat(t_val, vec_ty);
        if nonnull_bases.is_empty() {
            b.jump(vloop);
        } else {
            let mut ok: Option<ValueId> = None;
            for &base in &nonnull_bases {
                let bi = b.cast(PtrToInt, base, I);
                let nn = b.icmp(ICmpPred::Ne, bi, c0);
                ok = Some(match ok {
                    Some(prev) => b.binop(And, InstFlags::NONE, prev, nn),
                    None => nn,
                });
            }
            b.branch(ok.unwrap(), vloop, h);
            b.set_branch_weight(vguard, 64, 1);
        }

        b.switch_to_block(vloop);
        let (viv_phi, v_iv) = b.phi(I, &[(vguard, c0)]);
        let mut vaccs_phi: Vec<(InstId, ValueId)> = Vec::new();
        for a in &acc_infos {
            vaccs_phi.push(b.phi(F, &[(vguard, a.init)]));
        }
        let voff = b.binop(Shl, InstFlags::NONE, v_iv, c3);
        let vpx = b.ptr_offset(base_x, voff);
        let vx = b.load(vpx, vec_ty, 8);
        let eq_mask = b.fcmp(FCmpPred::Oeq, vt, vx);
        let m = b.vec_movemask(eq_mask, TypeId::I32);
        let any_hit = b.icmp(ICmpPred::Ne, m, z32);
        b.branch(any_hit, h, vstep);
        b.set_branch_weight(vloop, 1, 64);

        b.switch_to_block(vstep);
        let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        vmap.insert(xi, vx);
        vmap.insert(t_val, vt);
        let mut splats: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        splats.insert(t_val, vt);
        for op in &vec_ops {
            let vres = if op.op == Load {
                let ptr_v = ValueId::new(b.func().inst_raw_operands(op)[0]);
                let base = ptr_bases[&ptr_v];
                let p = b.ptr_offset(base, voff);
                b.load(p, vec_ty, 8)
            } else if op.op == FNeg {
                let a = ValueId::new(b.func().inst_raw_operands(op)[0]);
                let va = *vmap.get(&a).unwrap_or_else(|| {
                    splats
                        .entry(a)
                        .or_insert_with(|| b.vec_splat(a, vec_ty))
                });
                b.unop(FNeg, InstFlags::NONE, va)
            } else {
                let raw = b.func().inst_raw_operands(op);
                let (a, b_op) = (ValueId::new(raw[0]), ValueId::new(raw[1]));
                let va = if let Some(&v) = vmap.get(&a) {
                    v
                } else {
                    *splats
                        .entry(a)
                        .or_insert_with(|| b.vec_splat(a, vec_ty))
                };
                let vb = if let Some(&v) = vmap.get(&b_op) {
                    v
                } else {
                    *splats
                        .entry(b_op)
                        .or_insert_with(|| b.vec_splat(b_op, vec_ty))
                };
                b.binop(op.op, InstFlags::NONE, va, vb)
            };
            vmap.insert(op.result, vres);
        }

        // Strict left-to-right lane accumulation preserving exact IEEE-754 rounding order.
        let mut s_accs: Vec<ValueId> = Vec::with_capacity(acc_infos.len());
        for (idx, a) in acc_infos.iter().enumerate() {
            let vterm = vmap[&a.term];
            let mut sum = vaccs_phi[idx].1;
            for lane in 0..(vlanes as u8) {
                let lane_v = b.vec_extract_lane(vterm, lane);
                sum = if a.acc_first {
                    b.binop(FAdd, InstFlags::NONE, sum, lane_v)
                } else {
                    b.binop(FAdd, InstFlags::NONE, lane_v, sum)
                };
            }
            b.add_phi_incoming(vaccs_phi[idx].0, vstep, sum);
            s_accs.push(sum);
        }
        let v_next = b.add(v_iv, cstep);
        b.add_phi_incoming(viv_phi, vstep, v_next);
        let more = b.icmp(ICmpPred::Slt, v_next, clim);
        b.branch(more, vloop, h);
        b.set_branch_weight(vstep, 16, 1);

        let v_accs: Vec<ValueId> = vaccs_phi.into_iter().map(|(_, v)| v).collect();
        (v_iv, v_next, v_accs, s_accs)
    };

    // Rewire header `h` Phis to accept `[vguard? : init, vloop : v_cur, vstep : v_next, body : scalar_next]`.
    let rewrite_phi = |f: &mut Function, pid: InstId, init: ValueId, v_hit: ValueId, v_tail: ValueId, sc_next: ValueId| {
        let mut args = Vec::with_capacity(8);
        if !nonnull_bases.is_empty() {
            args.extend([vguard.raw(), init.raw()]);
        }
        args.extend([
            vloop.raw(),
            v_hit.raw(),
            vstep.raw(),
            v_tail.raw(),
            body.raw(),
            sc_next.raw(),
        ]);
        let (s, l) = f.push_operands(&args);
        let p = &mut f.insts[pid.index()];
        p.ops_start = s;
        p.ops_len = l;
    };
    let iv_init = incoming(f, f.insts[iv_phi_id.index()], pre)?;
    rewrite_phi(f, iv_phi_id, iv_init, v_iv, v_next, iv_next);
    for (idx, a) in acc_infos.iter().enumerate() {
        rewrite_phi(f, a.phi_id, a.init, v_accs[idx], s_accs[idx], a.update);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{DomTree, LoopForest};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};

    #[test]
    fn vectorizes_barycentric_early_exit_div_loop_with_exact_parity() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "bary_eval",
            vec![TypeId::F64],
            vec![TypeId::F64],
            CallingConv::C,
        );
        {
            let mut b = mb.build_function(fid);
            let [entry, hdr, body, hit, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let n = 17u64;
            let sx = b.create_slot((n * 8) as u32, 8);
            let sw = b.create_slot((n * 8) as u32, 8);
            let sy = b.create_slot((n * 8) as u32, 8);
            let (bx, bw, by) = (b.addr_of_slot(sx), b.addr_of_slot(sw), b.addr_of_slot(sy));
            for k in 0..n {
                let off = b.const_int(I, u128::from(k * 8));
                let px = b.ptr_offset(bx, off);
                let pw = b.ptr_offset(bw, off);
                let py = b.ptr_offset(by, off);
                let xv = b.const_float_bits(F, u128::from(((k as f64) * 0.125 - 1.0).to_bits()));
                let wv = b.const_float_bits(F, u128::from((if k % 2 == 0 { 1.0f64 } else { -1.0f64 }).to_bits()));
                let yv = b.const_float_bits(F, u128::from(((k as f64) * 0.3 + 0.1).to_bits()));
                b.store(px, xv, 8);
                b.store(pw, wv, 8);
                b.store(py, yv, 8);
            }
            let c0 = b.const_int(I, 0);
            let c1 = b.const_int(I, 1);
            let c3 = b.const_int(I, 3);
            let cn = b.const_int(I, u128::from(n));
            let f0 = b.const_zero(F);
            let t = b.param(0);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (iv_p, iv) = b.phi(I, &[(entry, c0)]);
            let (num_p, num) = b.phi(F, &[(entry, f0)]);
            let (den_p, den) = b.phi(F, &[(entry, f0)]);
            let sh = b.binop(Shl, InstFlags::NONE, iv, c3);
            let px = b.ptr_offset(bx, sh);
            let xi = b.load(px, F, 8);
            let eq = b.fcmp(FCmpPred::Oeq, t, xi);
            b.branch(eq, hit, body);

            b.switch_to_block(body);
            let pw = b.ptr_offset(bw, sh);
            let wi = b.load(pw, F, 8);
            let diff = b.binop(FSub, InstFlags::NONE, t, xi);
            let q = b.binop(FDiv, InstFlags::NONE, wi, diff);
            let py = b.ptr_offset(by, sh);
            let yi = b.load(py, F, 8);
            let prod = b.binop(FMul, InstFlags::NONE, q, yi);
            let num2 = b.binop(FAdd, InstFlags::NONE, num, prod);
            let den2 = b.binop(FAdd, InstFlags::NONE, den, q);
            let iv2 = b.add(iv, c1);
            b.add_phi_incoming(iv_p, body, iv2);
            b.add_phi_incoming(num_p, body, num2);
            b.add_phi_incoming(den_p, body, den2);
            let more = b.icmp(ICmpPred::Slt, iv2, cn);
            b.branch(more, hdr, done);

            b.switch_to_block(hit);
            let pyh = b.ptr_offset(by, sh);
            let yh = b.load(pyh, F, 8);
            b.ret(&[yh]);

            b.switch_to_block(done);
            let res = b.binop(FDiv, InstFlags::NONE, num2, den2);
            b.ret(&[res]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let f = after.defined_func_mut(fid).unwrap();
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let loops = LoopForest::compute(f, &cfg, &dom);
        assert!(run(f, Some(&before), &cfg, &loops.loops[0], wz_target::Arch::X86_64).is_some());
        f.recompute_cfg();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        assert!(
            f.insts
                .iter()
                .any(|i| i.op == FDiv && f.value_type(i.result) == Some(TypeId::V256_F64)),
            "expected V256_F64 FDiv"
        );
        // Test regular point, exact node hit in vector chunk, exact node hit in scalar tail, and NaN!
        for t in [0.13, -1.0, -0.5, 1.0, f64::NAN] {
            let args = [InterpValue::f64(t)];
            crate::fuzz::diff_check_module(&before, &after, fid, &args, InterpConfig::default())
                .unwrap();
        }
    }
}
