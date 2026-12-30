//! 4-wide AVX2 `V256_I64` backward insertion-shift vectorizer (`while j > 0 && a[j - 1] > key { a[j] = a[j - 1]; j -= 1; }`).
//!
//! When `j >= 5` and all 4 preceding elements `a[j - 4 .. j]` satisfy the comparison against
//! `key`, a single 32-byte `V256_I64` load + `vpcmpgtq` + `vmovmskpd` + overlapping 32-byte
//! store shifts all 4 elements right by one slot (`a[j - 3 .. j + 1] = a[j - 4 .. j]`) and
//! decrements `j` by 4 — strictly identical in memory writes and final index to 4 scalar
//! iterations. On any partial mismatch or once `j <= 4`, control transfers directly into the
//! original scalar loop header so exits and final values remain 100% bit-exact.

use super::scan::{proven_readable_bytes, proven_readable_bytes_if_nonnull};
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, replace_terminator_target};
use Opcode::*;
use wz_ir::FunctionBuilder;

const I: TypeId = TypeId::I64;
const V256: TypeId = TypeId::V256_I64;

#[derive(Clone, Copy)]
enum ShiftPred {
    /// `elem > key` -> `vpcmpgtq(va, vkey)`, all 4 match iff mask == 0xF
    Sgt,
    /// `elem < key` -> `vpcmpgtq(vkey, va)`, all 4 match iff mask == 0xF
    Slt,
    /// `elem >= key` -> `!(key > elem)` -> `vpcmpgtq(vkey, va)`, all 4 match iff mask == 0
    Sge,
    /// `elem <= key` -> `!(elem > key)` -> `vpcmpgtq(va, vkey)`, all 4 match iff mask == 0
    Sle,
}

struct Plan {
    pre: BlockId,
    header: BlockId,
    latch: BlockId,
    iv_phi_id: InstId,
    init: ValueId,
    iv_dec: ValueId,
    base: ValueId,
    key: ValueId,
    pred: ShiftPred,
    max_elems: u64,
    needs_nonnull: bool,
}

fn wrap_only(fl: InstFlags) -> bool {
    (fl.raw() & !(InstFlags::NSW.raw() | InstFlags::NUW.raw())) == 0
}

fn bin_wrap(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != op || !wrap_only(i.flags) {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

fn outside_loop(f: &Function, lp: &LoopInfo, v: ValueId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    m.flags.contains(ValueFlags::IS_PARAM) || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
}

fn match_shl3(f: &Function, v: ValueId) -> Option<ValueId> {
    let (idx, sh) = bin_wrap(f, v, Shl)?;
    (const_int_of(f, sh)? == (3, 64) && f.value_type(idx)? == I).then_some(idx)
}

fn match_dec1(f: &Function, v: ValueId, iv: ValueId) -> bool {
    if let Some((a, b)) = bin_wrap(f, v, Sub) {
        a == iv && const_int_of(f, b) == Some((1, 64))
    } else if let Some((a, b)) = bin_wrap(f, v, Add) {
        (a == iv && const_int_of(f, b).is_some_and(|(c, w)| w == 64 && c as i64 == -1))
            || (b == iv && const_int_of(f, a).is_some_and(|(c, w)| w == 64 && c as i64 == -1))
    } else {
        false
    }
}

fn match_scaled_m8(f: &Function, off: ValueId, iv: ValueId) -> bool {
    if let Some((a, b)) = bin_wrap(f, off, Add) {
        let neg8 = |v| const_int_of(f, v).is_some_and(|(c, w)| w == 64 && c as i64 == -8);
        (match_shl3(f, a) == Some(iv) && neg8(b)) || (match_shl3(f, b) == Some(iv) && neg8(a))
    } else if let Some((a, b)) = bin_wrap(f, off, Sub) {
        match_shl3(f, a) == Some(iv) && const_int_of(f, b) == Some((8, 64))
    } else if let Some(idx) = match_shl3(f, off) {
        match_dec1(f, idx, iv)
    } else {
        false
    }
}

fn analyze(f: &Function, module: Option<&Module>, g: &CfgInfo, lp: &LoopInfo) -> Option<Plan> {
    if !lp.children.is_empty() || lp.blocks.len() != 2 {
        return None;
    }
    let header = lp.header;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if latch == header
        || g.preds(header).len() != 2
        || g.preds(latch) != [header]
        || !g.preds(header).contains(&latch)
    {
        return None;
    }
    let &pre = g.preds(header).iter().find(|&&p| p != latch)?;
    if lp.blocks.contains(&pre)
        || [pre, header, latch]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid() || f.blocks[b.index()].cold)
    {
        return None;
    }
    let pre_term = f.insts[f.blocks[pre.index()].last_inst.index()];
    match pre_term.op {
        Jump => {}
        Branch => {
            let ops = f.inst_raw_operands(&pre_term);
            if ops.len() != 3 || (ops[1] == header.raw()) == (ops[2] == header.raw()) {
                return None;
            }
        }
        _ => return None,
    }

    // Header: single Phi `iv`, single `Load i64` at `base + (iv - 1) * 8`, `ICmp(elem, key)`, `Branch(latch, exit_stop)`.
    let mut phis = Vec::new();
    let mut load_inst = None;
    for id in f.block_insts(header) {
        let ins = f.insts[id.index()];
        match ins.op {
            Phi => {
                if ins.flags != InstFlags::NONE || ins.ops_len != 4 {
                    return None;
                }
                phis.push((id, ins));
            }
            Load => {
                if ins.flags != InstFlags::NONE || ins.aux != 0 || f.value_type(ins.result) != Some(I)
                {
                    return None;
                }
                if load_inst.is_some() {
                    return None;
                }
                load_inst = Some(ins);
            }
            ConstInt | ConstZero | PtrOffset | ICmp | Branch => {
                if ins.flags != InstFlags::NONE {
                    return None;
                }
            }
            Shl | Add | Sub => {
                if !wrap_only(ins.flags) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if phis.len() != 1 {
        return None;
    }
    let (iv_phi_id, iv_phi) = phis[0];
    let iv = iv_phi.result;
    if f.value_type(iv) != Some(I) {
        return None;
    }
    let init = incoming(f, iv_phi, pre)?;
    let iv_dec = incoming(f, iv_phi, latch)?;
    if !match_dec1(f, iv_dec, iv) {
        return None;
    }
    let ld = load_inst?;
    let &[ld_ptr_raw, 8] = f.inst_raw_operands(&ld) else {
        return None;
    };
    let (base, ld_off) = binary_args(f, ValueId::new(ld_ptr_raw), PtrOffset)?;
    if !outside_loop(f, lp, base) || !match_scaled_m8(f, ld_off, iv) {
        return None;
    }

    let h_term = f.insts[f.blocks[header.index()].last_inst.index()];
    if h_term.op != Branch {
        return None;
    }
    let &[hc_raw, ht_raw, hf_raw] = f.inst_raw_operands(&h_term) else {
        return None;
    };
    let (cont_on_true, exit_stop) = if ht_raw == latch.raw() && !lp.blocks.contains(&BlockId::new(hf_raw))
    {
        (true, BlockId::new(hf_raw))
    } else if hf_raw == latch.raw() && !lp.blocks.contains(&BlockId::new(ht_raw)) {
        (false, BlockId::new(ht_raw))
    } else {
        return None;
    };
    let _ = exit_stop;
    let h_cmp = def(f, ValueId::new(hc_raw))?;
    if h_cmp.op != ICmp || h_cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[cl, cr] = f.inst_raw_operands(&h_cmp) else {
        return None;
    };
    let (cl, cr) = (ValueId::new(cl), ValueId::new(cr));
    let mut ipred = ICmpPred::from_u16(h_cmp.aux)?;
    let key = if cl == ld.result && outside_loop(f, lp, cr) {
        cr
    } else if cr == ld.result && outside_loop(f, lp, cl) {
        ipred = swap_pred(ipred);
        cl
    } else {
        return None;
    };
    if !cont_on_true {
        ipred = invert_pred(ipred);
    }
    let pred = match ipred {
        ICmpPred::Sgt => ShiftPred::Sgt,
        ICmpPred::Slt => ShiftPred::Slt,
        ICmpPred::Sge => ShiftPred::Sge,
        ICmpPred::Sle => ShiftPred::Sle,
        _ => return None,
    };

    // Latch: single `Store` of `ld.result` to `base + iv * 8`, decrement `iv_dec`, continue while `iv_dec > 0`.
    let mut store_inst = None;
    for id in f.block_insts(latch) {
        let ins = f.insts[id.index()];
        match ins.op {
            Store => {
                if ins.flags != InstFlags::NONE || ins.aux != 0 || store_inst.is_some() {
                    return None;
                }
                store_inst = Some(ins);
            }
            ConstInt | ConstZero | PtrOffset | ICmp | Branch => {
                if ins.flags != InstFlags::NONE {
                    return None;
                }
            }
            Shl | Add | Sub => {
                if !wrap_only(ins.flags) {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let st = store_inst?;
    let &[st_ptr_raw, st_val_raw, 8] = f.inst_raw_operands(&st) else {
        return None;
    };
    if st_val_raw != ld.result.raw() {
        return None;
    }
    let (st_base, st_off) = binary_args(f, ValueId::new(st_ptr_raw), PtrOffset)?;
    if st_base != base || match_shl3(f, st_off) != Some(iv) {
        return None;
    }

    let l_term = f.insts[f.blocks[latch.index()].last_inst.index()];
    if l_term.op != Branch {
        return None;
    }
    let &[lc_raw, lt_raw, lf_raw] = f.inst_raw_operands(&l_term) else {
        return None;
    };
    let l_cont_true = if lt_raw == header.raw() && !lp.blocks.contains(&BlockId::new(lf_raw)) {
        true
    } else if lf_raw == header.raw() && !lp.blocks.contains(&BlockId::new(lt_raw)) {
        false
    } else {
        return None;
    };
    let l_cmp = def(f, ValueId::new(lc_raw))?;
    if l_cmp.op != ICmp || l_cmp.flags != InstFlags::NONE {
        return None;
    }
    let &[lcl, lcr] = f.inst_raw_operands(&l_cmp) else {
        return None;
    };
    let mut lpred = ICmpPred::from_u16(l_cmp.aux)?;
    let lbound = if lcl == iv_dec.raw() {
        ValueId::new(lcr)
    } else if lcr == iv_dec.raw() {
        lpred = swap_pred(lpred);
        ValueId::new(lcl)
    } else {
        return None;
    };
    if !l_cont_true {
        lpred = invert_pred(lpred);
    }
    let (bc, 64) = const_int_of(f, lbound)? else {
        return None;
    };
    let continue_gt_zero = matches!(
        (lpred, bc as i64),
        (ICmpPred::Sgt | ICmpPred::Ne, 0) | (ICmpPred::Sge, 1)
    );
    if !continue_gt_zero {
        return None;
    }

    // Memory safety: we speculatively read `base[(j - 4) .. j]` when `5 <= j <= max_elems`.
    let prov = proven_readable_bytes(f, module, g, base);
    let (bytes, needs_nonnull) = if prov >= 40 {
        (prov, false)
    } else {
        let prov_nn = proven_readable_bytes_if_nonnull(f, module, g, base);
        if prov_nn >= 40 {
            (prov_nn, true)
        } else {
            return None;
        }
    };
    let max_elems = (bytes / 8).min(i64::MAX as u64);
    if max_elems < 5 {
        return None;
    }

    Some(Plan {
        pre,
        header,
        latch,
        iv_phi_id,
        init,
        iv_dec,
        base,
        key,
        pred,
        max_elems,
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
    if arch != wz_target::Arch::X86_64 {
        return None;
    }
    let p = analyze(f, module, g, lp)?;

    let [vguard, vloop, vstore] = std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, p.pre, p.header, vguard);

    let (vj, vj_next) = {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(vguard);
        let c0 = b.const_int(I, 0);
        let c3 = b.const_int(I, 3);
        let c4 = b.const_int(I, 4);
        let c5 = b.const_int(I, 5);
        let c_span = b.const_int(I, u128::from(p.max_elems - 5));
        let off_m32 = b.const_int(I, (-32i64) as u64 as u128);
        let off_m24 = b.const_int(I, (-24i64) as u64 as u128);
        let want_mask = match p.pred {
            ShiftPred::Sgt | ShiftPred::Slt => b.const_int(TypeId::I32, 0xF),
            ShiftPred::Sge | ShiftPred::Sle => b.const_int(TypeId::I32, 0),
        };
        let vkey = b.vec_splat(p.key, V256);

        // `5 <= init <= max_elems` via single unsigned range check `(init - 5) <= (max_elems - 5)`.
        let shifted = b.binop(Sub, InstFlags::NONE, p.init, c5);
        let mut ok = b.icmp(ICmpPred::Ule, shifted, c_span);
        if p.needs_nonnull {
            let bi = b.cast(PtrToInt, p.base, I);
            let nn = b.icmp(ICmpPred::Ne, bi, c0);
            ok = b.binop(And, InstFlags::NONE, ok, nn);
        }
        b.branch(ok, vloop, p.header);
        b.set_branch_weight(vguard, 64, 4);

        b.switch_to_block(vloop);
        let (vj_phi, vj) = b.phi(I, &[(vguard, p.init)]);
        let bytes = b.binop(Shl, InstFlags::NONE, vj, c3);
        let ld_off = b.binop(Add, InstFlags::NONE, bytes, off_m32);
        let ld_ptr = b.ptr_offset(p.base, ld_off);
        let va = b.load(ld_ptr, V256, 8);
        let cmp = match p.pred {
            ShiftPred::Sgt | ShiftPred::Sle => b.icmp(ICmpPred::Sgt, va, vkey),
            ShiftPred::Slt | ShiftPred::Sge => b.icmp(ICmpPred::Sgt, vkey, va),
        };
        let mask = b.vec_movemask(cmp, TypeId::I32);
        let all4 = b.icmp(ICmpPred::Eq, mask, want_mask);
        b.branch(all4, vstore, p.header);
        b.set_branch_weight(vloop, 64, 8);

        b.switch_to_block(vstore);
        let st_off = b.binop(Add, InstFlags::NONE, bytes, off_m24);
        let st_ptr = b.ptr_offset(p.base, st_off);
        b.store(st_ptr, va, 8);
        let vj_next = b.binop(Sub, InstFlags::NONE, vj, c4);
        // Strictly `> 4` so the final `1..=4` iterations always execute in scalar `p.header`.
        let more4 = b.icmp(ICmpPred::Sgt, vj_next, c4);
        b.branch(more4, vloop, p.header);
        b.set_branch_weight(vstore, 64, 4);
        b.add_phi_incoming(vj_phi, vstore, vj_next);

        (vj, vj_next)
    };

    let words = [
        vguard.raw(),
        p.init.raw(),
        vloop.raw(),
        vj.raw(),
        vstore.raw(),
        vj_next.raw(),
        p.latch.raw(),
        p.iv_dec.raw(),
    ];
    let ops = f.push_operands(&words);
    f.insts[p.iv_phi_id.index()].ops_start = ops.0;
    f.insts[p.iv_phi_id.index()].ops_len = ops.1;
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn insert_shift_v256_matches_scalar_across_all_predicates_and_edges() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        for pred in [ICmpPred::Sgt, ICmpPred::Slt, ICmpPred::Sge, ICmpPred::Sle] {
            let mut mb = ModuleBuilder::new(target);
            let id = mb.declare_function("ins", vec![I, I], vec![I], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let [entry, hdr, latch, stop, zero_exit, done] =
                std::array::from_fn(|_| b.create_block());

            b.switch_to_block(entry);
            let init = b.param(0);
            let key = b.param(1);
            let slot = b.create_slot(32 * 8, 8);
            let base = b.addr_of_slot(slot);
            for k in 0..32u128 {
                let val = b.const_int(I, ((k as i64) * 10 - 50) as u64 as u128);
                let off = b.const_int(I, k * 8);
                let p = b.ptr_offset(base, off);
                b.store(p, val, 8);
            }
            let c0 = b.const_int(I, 0);
            let c1 = b.const_int(I, 1);
            let c3 = b.const_int(I, 3);
            let m8 = b.const_int(I, (-8i64) as u64 as u128);
            b.jump(hdr);

            b.switch_to_block(hdr);
            let (j_p, j) = b.phi(I, &[(entry, init)]);
            let sh = b.binop(Shl, InstFlags::NONE, j, c3);
            let off_m = b.binop(Add, InstFlags::NONE, sh, m8);
            let ptr_m = b.ptr_offset(base, off_m);
            let elem = b.load(ptr_m, I, 8);
            let go = b.icmp(pred, elem, key);
            b.branch(go, latch, stop);

            b.switch_to_block(latch);
            let ptr_j = b.ptr_offset(base, sh);
            b.store(ptr_j, elem, 8);
            let j_dec = b.binop(Sub, InstFlags::NONE, j, c1);
            let more = b.icmp(ICmpPred::Sgt, j_dec, c0);
            b.branch(more, hdr, zero_exit);
            b.add_phi_incoming(j_p, latch, j_dec);

            b.switch_to_block(stop);
            b.jump(done);

            b.switch_to_block(zero_exit);
            b.jump(done);

            b.switch_to_block(done);
            let (_, pos) = b.phi(I, &[(stop, j), (zero_exit, j_dec)]);
            let psh = b.binop(Shl, InstFlags::NONE, pos, c3);
            let pp = b.ptr_offset(base, psh);
            b.store(pp, key, 8);
            let mut acc = pos;
            for k in 0..32u128 {
                let off = b.const_int(I, k * 8);
                let p = b.ptr_offset(base, off);
                let v = b.load(p, I, 8);
                let mul = b.const_int(I, 31);
                let t = b.binop(Mul, InstFlags::NONE, acc, mul);
                acc = b.binop(Xor, InstFlags::NONE, t, v);
            }
            b.ret(&[acc]);
            b.finish();

            let before = mb.finish();
            verify_module(&before).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(
                &before,
                &FpLoops,
                id,
                &[InterpValue::i64(25), InterpValue::i64(0)],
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
                "expected insert_shift to vectorize for pred={pred:?}"
            );
            for init_v in [1i64, 4, 5, 6, 8, 9, 17, 31] {
                for key_v in [i64::MIN, -100, -50, 0, 50, 260, i64::MAX] {
                    diff_check_module(
                        &before,
                        &after,
                        id,
                        &[InterpValue::i64(init_v), InterpValue::i64(key_v)],
                        InterpConfig::default(),
                    )
                    .unwrap();
                }
            }
        }
    }
}
