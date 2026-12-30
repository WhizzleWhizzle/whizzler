//! Vectorizes counted modular-addition recurrence loops of the form:
//! ```text
//! for j in init..N {
//!     a[j] = (a[j] + a[j - lag]) % M;
//! }
//! ```
//! (with or without an explicit bounds-check header `ult(j, N) -> body | cold_panic`).
//!
//! Emits a 4-wide `V256_I64` (x86-64, AVX2 via post-FP multiversioning / SSE2 legalized fallback)
//! or 2-wide `V128_I64` (AArch64) prefix loop when `lag >= vlanes`, `init >= lag`, and
//! `init < N - vlanes`. Each vector iteration verifies `0 <= va[k] < M && 0 <= vb[k] < M` across
//! all lanes with a single `vec_movemask` before computing `(va + vb) - ((va + vb >= M) ? M : 0)`.
//! Any out-of-range lane immediately transfers control to the original scalar loop header with
//! zero stores performed for that chunk, and the final `1..=vlanes` iterations always finish in
//! the original scalar loop so behavior is 100% bit-exact for every possible `i64` input.

use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use Opcode::*;
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;

struct Plan {
    pre: BlockId,
    header: BlockId,
    body: BlockId,
    iv_phi_id: InstId,
    init: ValueId,
    iv_next: ValueId,
    base: ValueId,
    lag: ValueId,
    limit: u128,
    modulus: u128,
    needs_nonnull: bool,
}

fn outside_loop(f: &Function, lp: &LoopInfo, v: ValueId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    m.flags.contains(ValueFlags::IS_PARAM) || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
}

fn analyze(
    f: &Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
    vlanes: u128,
) -> Option<Plan> {
    if !lp.children.is_empty() || !(1..=2).contains(&lp.blocks.len()) {
        return None;
    }
    let h = lp.header;
    let &[body] = lp.latches.as_slice() else {
        return None;
    };
    if g.preds(h).len() != 2 || !g.preds(h).contains(&body) {
        return None;
    }
    let &pre = g.preds(h).iter().find(|&&p| p != body)?;
    if lp.blocks.contains(&pre)
        || [pre, h, body]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid() || f.blocks[b.index()].cold)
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

    // Parse the sole `i64` IV phi in `h`.
    let mut iv_phi: Option<(InstId, ValueId, ValueId, ValueId)> = None;
    for id in f.block_insts(h) {
        let ins = f.insts[id.index()];
        if ins.op != Phi {
            break;
        }
        if iv_phi.is_some()
            || ins.flags != InstFlags::NONE
            || ins.ops_len != 4
            || f.value_type(ins.result) != Some(I)
        {
            return None;
        }
        let init = incoming(f, ins, pre)?;
        let next = incoming(f, ins, body)?;
        iv_phi = Some((id, ins.result, init, next));
    }
    let (iv_phi_id, iv, init, iv_next) = iv_phi?;

    // Check `body` latch branch: `icmp.slt(iv_next, limit) -> h | exit` with `iv_next = add(iv, 1)`.
    let b_term = f.insts[f.blocks[body.index()].last_inst.index()];
    if b_term.op != Branch {
        return None;
    }
    let &[bc_raw, bt_raw, be_raw] = f.inst_raw_operands(&b_term) else {
        return None;
    };
    if bt_raw != h.raw() || lp.blocks.contains(&BlockId::new(be_raw)) {
        return None;
    }
    let b_cmp = def(f, ValueId::new(bc_raw))?;
    if b_cmp.op != ICmp
        || b_cmp.flags != InstFlags::NONE
        || b_cmp.aux != ICmpPred::Slt as u16
    {
        return None;
    }
    let &[bl_raw, br_raw] = f.inst_raw_operands(&b_cmp) else {
        return None;
    };
    if ValueId::new(bl_raw) != iv_next {
        return None;
    }
    let limit_val = ValueId::new(br_raw);
    let (limit, 64) = const_int_of(f, limit_val)? else {
        return None;
    };
    if limit < vlanes * 4 || limit > (1u128 << 28) {
        return None;
    }
    let (step_a, step_b) = binary_args(f, iv_next, Add)?;
    if !((step_a == iv && const_int_of(f, step_b) == Some((1, 64)))
        || (step_b == iv && const_int_of(f, step_a) == Some((1, 64))))
    {
        return None;
    }

    // The surviving check can guard either load. Validate its lag below.
    let mut checked = iv;
    let mut loads = Vec::new();
    if h != body {
        if g.preds(body) != [h] {
            return None;
        }
        let mut h_non_phi = Vec::new();
        for id in f.block_insts(h) {
            let ins = f.insts[id.index()];
            match ins.op {
                Phi | ConstInt | ConstZero => {}
                Add | Sub | Shl | PtrOffset if ins.flags == InstFlags::NONE => {}
                Load if ins.flags == InstFlags::NONE
                    && ins.aux == 0
                    && f.value_type(ins.result) == Some(I) =>
                {
                    loads.push(ins);
                }
                _ => h_non_phi.push(ins),
            }
        }
        let [h_cmp, h_br] = h_non_phi.as_slice() else {
            return None;
        };
        if h_cmp.op != ICmp
            || h_cmp.flags != InstFlags::NONE
            || h_cmp.aux != ICmpPred::Ult as u16
            || h_br.op != Branch
        {
            return None;
        }
        let &[hc_l, hc_r] = f.inst_raw_operands(h_cmp) else {
            return None;
        };
        checked = ValueId::new(hc_l);
        if const_int_of(f, ValueId::new(hc_r)) != Some((limit, 64)) {
            return None;
        }
        let &[hb_c, hb_t, hb_e] = f.inst_raw_operands(h_br) else {
            return None;
        };
        let fail_bb = BlockId::new(hb_e);
        if hb_c != h_cmp.result.raw()
            || hb_t != body.raw()
            || lp.blocks.contains(&fail_bb)
            || !f.blocks[fail_bb.index()].cold
        {
            return None;
        }
    }

    // Scan `body` for exact `a[iv] = (a[iv] + a[iv - lag]) % M` with no other side effects.
    let mut stores: Vec<Inst> = Vec::new();
    for id in f.block_insts(body) {
        let ins = f.insts[id.index()];
        match ins.op {
            Phi if body == h => {}
            ConstInt | ConstZero | Shl | PtrOffset | Sub | Add | SRem | ICmp | Branch => {
                if ins.flags != InstFlags::NONE {
                    return None;
                }
            }
            Load => {
                if ins.flags != InstFlags::NONE || ins.aux != 0 || f.value_type(ins.result) != Some(I)
                {
                    return None;
                }
                loads.push(ins);
            }
            Store => {
                if ins.flags != InstFlags::NONE || ins.aux != 0 {
                    return None;
                }
                stores.push(ins);
            }
            _ => return None,
        }
    }
    if stores.len() != 1 || loads.len() != 2 {
        return None;
    }
    let st = stores[0];
    let &[st_ptr_raw, st_val_raw, 8] = f.inst_raw_operands(&st) else {
        return None;
    };
    let st_ptr = ValueId::new(st_ptr_raw);
    let (base, st_idx) = array_index_8(f, st_ptr)?;
    if st_idx != iv || !outside_loop(f, lp, base) {
        return None;
    }

    let (add_v, mod_val) = binary_args(f, ValueId::new(st_val_raw), SRem)?;
    let (modulus, 64) = const_int_of(f, mod_val)? else {
        return None;
    };
    if modulus < 2 || modulus > (i64::MAX as u128) / 2 {
        return None;
    }

    let (add_l, add_r) = binary_args(f, add_v, Add)?;
    let (ld0, ld1) = (loads[0], loads[1]);
    if !((add_l == ld0.result && add_r == ld1.result)
        || (add_l == ld1.result && add_r == ld0.result))
    {
        return None;
    }

    let mut seen_self = false;
    let mut lag_val: Option<ValueId> = None;
    for ld in loads {
        let &[lp_raw, 8] = f.inst_raw_operands(&ld) else {
            return None;
        };
        let (lbase, lidx) = array_index_8(f, ValueId::new(lp_raw))?;
        if lbase != base {
            return None;
        }
        if lidx == iv {
            if seen_self {
                return None;
            }
            seen_self = true;
        } else {
            let (sub_l, sub_r) = binary_args(f, lidx, Sub)?;
            if sub_l != iv || !outside_loop(f, lp, sub_r) {
                return None;
            }
            if lag_val.is_some() {
                return None;
            }
            lag_val = Some(sub_r);
        }
    }
    if !seen_self {
        return None;
    }
    let lag = lag_val?;
    if checked != iv && binary_args(f, checked, Sub)? != (iv, lag) {
        return None;
    }

    // Memory safety: prove `base` has `>= limit * 8` readable bytes (or guard non-null).
    let needed_bytes = u64::try_from(limit).ok()?.checked_mul(8)?;
    let needs_nonnull = if scan::proven_readable_bytes(f, module, g, base) >= needed_bytes {
        false
    } else if scan::proven_readable_bytes_if_nonnull(f, module, g, base) >= needed_bytes {
        true
    } else {
        return None;
    };

    Some(Plan {
        pre,
        header: h,
        body,
        iv_phi_id,
        init,
        iv_next,
        base,
        lag,
        limit,
        modulus,
        needs_nonnull,
    })
}

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> Option<()> {
    let (vec_ty, vlanes): (TypeId, u128) = match arch {
        wz_target::Arch::X86_64 => (TypeId::V256_I64, 4),
        wz_target::Arch::AArch64 => (TypeId::V128_I64, 2),
        _ => return None,
    };
    let p = analyze(f, module, g, lp, vlanes)?;

    let [vguard, vloop, vstep] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, p.pre, p.header, vguard);

    let (v_iv, v_next) = {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(vguard);
        let c0 = b.const_int(I, 0);
        let c3 = b.const_int(I, 3);
        let cstep = b.const_int(I, vlanes);
        let cvlim = b.const_int(I, p.limit - vlanes);
        let z32 = b.const_int(TypeId::I32, 0);
        let cm = b.const_int(I, p.modulus);
        let cm1 = b.const_int(I, p.modulus - 1);
        let vm = b.vec_splat(cm, vec_ty);
        let vm1 = b.vec_splat(cm1, vec_ty);

        let lag_ok = b.icmp(ICmpPred::Sge, p.lag, cstep);
        let init_ge_lag = b.icmp(ICmpPred::Sge, p.init, p.lag);
        let init_lt_lim = b.icmp(ICmpPred::Slt, p.init, cvlim);
        let mut ok = b.binop(And, InstFlags::NONE, lag_ok, init_ge_lag);
        ok = b.binop(And, InstFlags::NONE, ok, init_lt_lim);
        if p.needs_nonnull {
            let bi = b.cast(PtrToInt, p.base, I);
            let nn = b.icmp(ICmpPred::Ne, bi, c0);
            ok = b.binop(And, InstFlags::NONE, ok, nn);
        }
        b.branch(ok, vloop, p.header);
        b.set_branch_weight(vguard, 64, 1);

        b.switch_to_block(vloop);
        let (viv_phi, v_iv) = b.phi(I, &[(vguard, p.init)]);
        let off_a = b.binop(Shl, InstFlags::NONE, v_iv, c3);
        let ptr_a = b.ptr_offset(p.base, off_a);
        let va = b.load(ptr_a, vec_ty, 8);
        let idx_b = b.binop(Sub, InstFlags::NONE, v_iv, p.lag);
        let off_b = b.binop(Shl, InstFlags::NONE, idx_b, c3);
        let ptr_b = b.ptr_offset(p.base, off_b);
        let vb = b.load(ptr_b, vec_ty, 8);

        // Single-movemask `[0, M)` check: unsigned `>= M` catches both `< 0` and `>= M` on AArch64.
        let oor = if arch == wz_target::Arch::AArch64 {
            let bad_a = b.icmp(ICmpPred::Uge, va, vm);
            let bad_b = b.icmp(ICmpPred::Uge, vb, vm);
            b.binop(Or, InstFlags::NONE, bad_a, bad_b)
        } else {
            let gt_a = b.icmp(ICmpPred::Sgt, va, vm1);
            let gt_b = b.icmp(ICmpPred::Sgt, vb, vm1);
            let neg_ab = b.binop(Or, InstFlags::NONE, va, vb);
            let gt_ab = b.binop(Or, InstFlags::NONE, gt_a, gt_b);
            b.binop(Or, InstFlags::NONE, neg_ab, gt_ab)
        };
        let mask = b.vec_movemask(oor, TypeId::I32);
        let any_bad = b.icmp(ICmpPred::Ne, mask, z32);
        b.branch(any_bad, p.header, vstep);
        b.set_branch_weight(vloop, 1, 64);

        b.switch_to_block(vstep);
        let sum = b.binop(Add, InstFlags::NONE, va, vb);
        let ge = b.icmp(ICmpPred::Sgt, sum, vm1);
        let adj = b.binop(And, InstFlags::NONE, ge, vm);
        let res = b.binop(Sub, InstFlags::NONE, sum, adj);
        b.store(ptr_a, res, 8);
        let v_next = b.binop(Add, InstFlags::NONE, v_iv, cstep);
        let more = b.icmp(ICmpPred::Slt, v_next, cvlim);
        b.branch(more, vloop, p.header);
        b.set_branch_weight(vstep, 64, 1);
        b.add_phi_incoming(viv_phi, vstep, v_next);
        (v_iv, v_next)
    };

    let iv_ops = f.push_operands(&[
        vguard.raw(),
        p.init.raw(),
        vloop.raw(),
        v_iv.raw(),
        vstep.raw(),
        v_next.raw(),
        p.body.raw(),
        p.iv_next.raw(),
    ]);
    f.insts[p.iv_phi_id.index()].ops_start = iv_ops.0;
    f.insts[p.iv_phi_id.index()].ops_len = iv_ops.1;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn mod_add_vec_matches_scalar_for_in_range_and_out_of_range_inputs() {
        for (triple, shifted) in [
            ("x86_64-pc-windows-msvc", false),
            ("aarch64-apple-darwin", false),
            ("aarch64-apple-darwin", true),
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("coin_dp", vec![I, I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, hdr, body, fail, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let lag = b.param(0);
            let seed = b.param(1);
            let n_val = 64u128;
            let slot = b.create_slot((n_val * 8) as u32, 8);
            let base = b.addr_of_slot(slot);
            let c1 = b.const_int(I, 1);
            let c3 = b.const_int(I, 3);
            let clim = b.const_int(I, n_val);
            let cmod = b.const_int(I, 1_000_000_007);
            // Seed array with both in-range and (when seed != 0) negative/large values.
            for k in 0..n_val {
                let off = b.const_int(I, k * 8);
                let p = b.ptr_offset(base, off);
                let v = if k == 23 {
                    seed
                } else {
                    b.const_int(I, (k * 100_000_003 + 7) % 1_000_000_007)
                };
                b.store(p, v, 8);
            }
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (iv_phi, iv) = b.phi(I, &[(entry, lag)]);
            let idx_b = shifted.then(|| b.binop(Sub, InstFlags::NONE, iv, lag));
            let inb = b.icmp(ICmpPred::Ult, idx_b.unwrap_or(iv), clim);
            b.branch(inb, body, fail);

            b.switch_to_block(body);
            let off_a = b.binop(Shl, InstFlags::NONE, iv, c3);
            let ptr_a = b.ptr_offset(base, off_a);
            let idx_b = idx_b.unwrap_or_else(|| b.binop(Sub, InstFlags::NONE, iv, lag));
            let va = b.load(ptr_a, I, 8);
            let off_b = b.binop(Shl, InstFlags::NONE, idx_b, c3);
            let ptr_b = b.ptr_offset(base, off_b);
            let vb = b.load(ptr_b, I, 8);
            let sum = b.binop(Add, InstFlags::NONE, va, vb);
            let rem = b.binop(SRem, InstFlags::NONE, sum, cmod);
            b.store(ptr_a, rem, 8);
            let next = b.binop(Add, InstFlags::NONE, iv, c1);
            let more = b.icmp(ICmpPred::Slt, next, clim);
            b.branch(more, hdr, exit);
            b.add_phi_incoming(iv_phi, body, next);

            b.switch_to_block(fail);
            b.unreachable();

            b.switch_to_block(exit);
            let last_off = b.const_int(I, (n_val - 1) * 8);
            let last_p = b.ptr_offset(base, last_off);
            let ans = b.load(last_p, I, 8);
            b.ret(&[ans]);
            b.set_block_cold(fail, true);
            b.finish();

            let before = mb.finish();
            verify_module(&before).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                id,
                &[InterpValue::i64(5), InterpValue::i64(123)],
                cfg,
                InterpConfig::default(),
            )
            .unwrap();
            verify_module(&after).unwrap();
            assert!(
                after
                    .defined_func(id)
                    .unwrap()
                    .insts
                    .iter()
                    .any(|i| i.op == Opcode::VecMovemask),
                "expected mod_add_vec to vectorize on {triple}"
            );
            for lag_v in [1i64, 2, 3, 4, 5, 7, 59, 60, 63] {
                for seed_v in [0i64, 1, 999_999_999, 1_000_000_006, 1_000_000_007, -1, -500_000_000]
                {
                    diff_check_module(
                        &before,
                        &after,
                        id,
                        &[InterpValue::i64(lag_v), InterpValue::i64(seed_v)],
                        InterpConfig::default(),
                    )
                    .unwrap();
                }
            }
        }
    }
}
