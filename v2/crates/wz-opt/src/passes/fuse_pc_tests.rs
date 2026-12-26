//! Regression tests for `fuse_pc_helpers` soundness fixes (TS-1580 audit).

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, CallTarget, CallingConv, DataSection, FuncId, ICmpPred, InstFlags, InstId,
    InterpConfig, InterpStatus, Interpreter, Module, ModuleBuilder, Opcode, TargetSpec, TypeId,
    ValueFlags, ValueId, verify_module,
};
use wz_target::OptLevel;

use super::super::{DirectPair, ParamBufAccess, ProducerInfo, SyncPair, SyncWrapperInfo};
use super::{
    UAddOvfExitKind, compute_direct_helper_param_flags, compute_sync_inner_helper_param_flags,
    match_sync_loop_bound,
};
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::{
    CfgSimplifyPass, DseAdcePass, FuseProducerConsumerPass, GvnPass, InstCombinePass,
    SimdLoopVecPass, SroaMem2RegPass, TinyConstLoopUnrollPass,
};
use crate::pipeline::{OptPipeline, OptPipelineConfig};

fn i16_bytes(vals: &[i16]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn ro_na() -> ValueFlags {
    ValueFlags::READ_ONLY.union(ValueFlags::NO_ALIAS)
}

fn set_param_flags(m: &mut Module, fid: FuncId, pidx: usize, flags: ValueFlags) {
    let f = m.defined_func_mut(fid).unwrap();
    let pv = f.params[pidx];
    f.values[pv.index()].flags = f.values[pv.index()].flags.union(flags);
}

fn run_interp(m: &Module, entry: FuncId) -> i64 {
    let mut interp = Interpreter::new(
        m,
        InterpConfig {
            step_fuel: 10_000_000,
            ..InterpConfig::default()
        },
    );
    match interp.run(entry, &[]).expect("interpreter must succeed").status {
        InterpStatus::Returned(vals) if vals.len() == 1 => match vals[0] {
            wz_ir::InterpValue::Int { bits, .. } => bits as i64,
            ref other => panic!("unexpected non-int return: {other:?}"),
        },
        other => panic!("unexpected interpreter status: {other:?}"),
    }
}

fn run_fuse_pipeline(m: &mut Module, target: TargetSpec) {
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(FuseProducerConsumerPass);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.add_function_pass(SroaMem2RegPass);
    pipe.add_function_pass(InstCombinePass);
    pipe.add_function_pass(GvnPass);
    pipe.add_function_pass(DseAdcePass);
    pipe.add_function_pass(TinyConstLoopUnrollPass);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.add_function_pass(InstCombinePass);
    pipe.add_function_pass(SimdLoopVecPass);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.add_function_pass(DseAdcePass);
    pipe.run_module(m, None).expect("opt pipeline must succeed");
    verify_module(m).expect("module must verify after opt pipeline");
}

/// Audit Bug #1: `P(p0: PTR [NONE], p1: PTR [READ_ONLY])` + `C(p0, p1)` called with aliasing
/// `(buf, buf + 2)` must NOT mark `helper.params[1]` as `READ_ONLY` and must NOT hoist `C`'s
/// early guard load of `*p1` above `P`'s write to `p0`.
#[test]
fn audit_bug1_non_noalias_aliasing_prod_params_drop_readonly_and_block_guard_hoist() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let len = 16usize;
    let mut mb = ModuleBuilder::new(target.clone());
    let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&vec![2; len]));

    // Producer: `p0[i] = p1[i] + 7` for `i in 0..n` (NO `NO_ALIAS` on `p0` or `p1`!).
    let prod = mb.declare_function(
        "prod_alias_raw",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(prod);
        let (p0, p1, n) = (fb.param(0), fb.param(1), fb.param(2));
        let (ph, hdr, body, exit) = (
            fb.create_block(),
            fb.create_block(),
            fb.create_block(),
            fb.create_block(),
        );
        fb.switch_to_block(ph);
        let (c0, c1, c7) = (
            fb.const_int(TypeId::I64, 0),
            fb.const_int(TypeId::I64, 1),
            fb.const_int(TypeId::I16, 7),
        );
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(cond, body, exit);
        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
        let pp1 = fb.ptr_offset(p1, off);
        let v1 = fb.load(pp1, TypeId::I16, 2);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, v1, c7);
        let pp0 = fb.ptr_offset(p0, off);
        fb.store(pp0, sum, 2);
        let next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_id, body, next);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    // Consumer with early guard on `c1` (`*c1 == 0 -> return 999`), else dot(c0, w) + *c1.
    let cons = mb.declare_function(
        "cons_guard_shared",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(cons);
        let (c0, c1, w, n) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        let (entry, b_early, hdr, body, exit) = (
            fb.create_block(),
            fb.create_block(),
            fb.create_block(),
            fb.create_block(),
            fb.create_block(),
        );
        fb.switch_to_block(entry);
        let (z64, one64, z16) = (
            fb.const_int(TypeId::I64, 0),
            fb.const_int(TypeId::I64, 1),
            fb.const_int(TypeId::I16, 0),
        );
        let gv = fb.load(c1, TypeId::I16, 2);
        let is_z = fb.icmp(ICmpPred::Eq, gv, z16);
        fb.branch(is_z, b_early, hdr);
        fb.switch_to_block(b_early);
        let c999 = fb.const_int(TypeId::I64, 999);
        fb.ret(&[c999]);
        fb.switch_to_block(hdr);
        let (iv_id, iv) = fb.phi(TypeId::I64, &[(entry, z64)]);
        let (acc_id, acc) = fb.phi(TypeId::I64, &[(entry, z64)]);
        let cond = fb.icmp(ICmpPred::Ult, iv, n);
        fb.branch(cond, body, exit);
        fb.switch_to_block(body);
        let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, one64);
        let pc0 = fb.ptr_offset(c0, off);
        let vc0 = fb.load(pc0, TypeId::I16, 2);
        let pw = fb.ptr_offset(w, off);
        let vw = fb.load(pw, TypeId::I16, 2);
        let p = fb.binop(Opcode::Mul, InstFlags::NONE, vc0, vw);
        let p64 = fb.cast(Opcode::SExt, p, TypeId::I64);
        let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, p64);
        let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, one64);
        fb.jump(hdr);
        fb.add_phi_incoming(iv_id, body, iv_next);
        fb.add_phi_incoming(acc_id, body, acc_next);
        fb.switch_to_block(exit);
        let gv64 = fb.cast(Opcode::SExt, gv, TypeId::I64);
        let out = fb.binop(Opcode::Add, InstFlags::NONE, acc, gv64);
        fb.ret(&[out]);
        fb.finish();
    }

    // Caller passes aliasing `(buf, buf + 2)` to BOTH `prod` and `cons` (with room for `len + 1` i16s).
    let caller = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(caller);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let s_buf = fb.create_slot(((len + 1) * 2) as u32, 2);
        let p_buf = fb.addr_of_slot(s_buf);
        let z8 = fb.const_int(TypeId::I8, 0);
        let sz = fb.const_int(TypeId::I64, ((len + 1) * 2) as u128);
        fb.memset(p_buf, z8, sz, 2, false);
        let c2 = fb.const_int(TypeId::I64, 2);
        let p_buf1 = fb.ptr_offset(p_buf, c2);
        let pw = fb.addr_of_data(d_w);
        let cn = fb.const_int(TypeId::I64, len as u128);
        fb.call(prod, &[p_buf, p_buf1, cn], TypeId::VOID, None, None);
        let r = fb
            .call(cons, &[p_buf, p_buf1, pw, cn], TypeId::I64, None, None)
            .unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    let mut m = mb.finish();
    // `prod`: p0 has NONE (NOT NO_ALIAS!), p1 has READ_ONLY (NOT NO_ALIAS!).
    set_param_flags(&mut m, prod, 1, ValueFlags::READ_ONLY);
    // `cons`: c0 and c1 have READ_ONLY (NOT NO_ALIAS!), w has READ_ONLY | NO_ALIAS.
    set_param_flags(&mut m, cons, 0, ValueFlags::READ_ONLY);
    set_param_flags(&mut m, cons, 1, ValueFlags::READ_ONLY);
    set_param_flags(&mut m, cons, 2, ro_na());
    verify_module(&m).unwrap();

    // Direct unit check on `compute_direct_helper_param_flags`:
    let cfn = m.defined_func(caller).unwrap();
    let calls: Vec<InstId> = cfn
        .block_insts(BlockId::new(0))
        .filter(|&iid| cfn.insts[iid.index()].op == Opcode::Call)
        .collect();
    let dp = DirectPair {
        prod_fid: prod,
        cons_fid: cons,
        call_p_bb: BlockId::new(0),
        call_p_iid: calls[0],
        call_c_bb: BlockId::new(0),
        call_c_iid: calls[1],
        intervening_blocks: Vec::new(),
        c_arg_to_p_param: vec![Some(0), Some(1), None, Some(2)],
        c_src_param_idx: 0,
    };
    let pinfo = ProducerInfo {
        dst: ParamBufAccess {
            param_idx: 0,
            field_off: None,
        },
    };
    let key = compute_direct_helper_param_flags(&m, caller, &dp, &pinfo, None).unwrap();
    assert!(
        !key.is_read_only(1),
        "aliasing non-NO_ALIAS shared param p1 must NOT get READ_ONLY in helper"
    );

    // End-to-end check: interpreter result before vs after full fusion pipeline must match!
    let expected = run_interp(&m, caller);
    assert_eq!(expected, (len as i64) * 7 * 2 + 7);
    run_fuse_pipeline(&mut m, target);
    let got = run_interp(&m, caller);
    assert_eq!(got, expected, "early guard load on aliasing p1 must not hoist above P");

    // Verify if a helper was created, its param 1 is NOT marked READ_ONLY.
    let cfn_after = m.defined_func(caller).unwrap();
    for bi in 0..cfn_after.blocks.len() {
        for iid in cfn_after.block_insts(BlockId::from_usize(bi)) {
            let inst = cfn_after.insts[iid.index()];
            if inst.op == Opcode::Call
                && let CallTarget::Direct(hfid) = cfn_after.aux_calls[inst.aux as usize].target
                && hfid != prod
                && hfid != cons
            {
                let hfn = m.defined_func(hfid).unwrap();
                let f1 = hfn.value_meta(hfn.params[1]).unwrap().flags;
                assert!(
                    !f1.contains(ValueFlags::READ_ONLY),
                    "fused helper param 1 must not carry READ_ONLY"
                );
            }
        }
    }
}

/// Audit Bug #2: `compute_sync_inner_helper_param_flags` must reject `Select`/`Phi` bypasses
/// where `sync_fn` receives `select(cond, extra, dummy)` or `phi(extra, dummy)`, for both
/// mutable `NO_ALIAS` and immutable `READ_ONLY | NO_ALIAS` `extra` params, while still
/// preserving `READ_ONLY | NO_ALIAS` when `sync_fn` receives only a distinct `NO_ALIAS` `ctx`.
#[test]
fn audit_bug2_sync_select_and_phi_bypass_rejected() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    #[derive(Clone, Copy)]
    enum Mode {
        Select,
        Phi,
        DistinctCtx,
    }

    for &(mode, extra_is_ro) in &[
        (Mode::Select, false),
        (Mode::Select, true),
        (Mode::Phi, false),
        (Mode::Phi, true),
        (Mode::DistinctCtx, true),
        (Mode::DistinctCtx, false),
    ] {
        let mut mb = ModuleBuilder::new(target.clone());
        let prod = mb.declare_function(
            "p_write_dst",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(prod);
            let (dst, _n) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I16, 1);
            fb.store(dst, c1, 2);
            fb.ret(&[]);
            fb.finish();
        }
        let sync = mb.declare_function(
            "sync_wrap",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(sync);
            let (ctx, idx) = (fb.param(0), fb.param(1));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(prod, &[ctx, idx], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        let cons = mb.declare_function(
            "cons_reads_extra",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(cons);
            let (src, extra, _n) = (fb.param(0), fb.param(1), fb.param(2));
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(src, TypeId::I16, 2);
            let b = fb.load(extra, TypeId::I16, 2);
            let s = fb.binop(Opcode::Add, InstFlags::NONE, a, b);
            let s64 = fb.cast(Opcode::SExt, s, TypeId::I64);
            fb.ret(&[s64]);
            fb.finish();
        }

        // Caller: `(ctx, extra, dummy, cond, idx)`
        let caller = mb.declare_function(
            "caller_sync",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let call_bb = match mode {
            Mode::Select => {
                let mut fb = mb.build_function(caller);
                let (_ctx, extra, dummy, cond, idx) =
                    (fb.param(0), fb.param(1), fb.param(2), fb.param(3), fb.param(4));
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let chosen = fb.select(cond, extra, dummy);
                fb.call(sync, &[chosen, idx], TypeId::VOID, None, None);
                let r = fb
                    .call(cons, &[chosen, extra, idx], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
                bb
            }
            Mode::Phi => {
                let mut fb = mb.build_function(caller);
                let (_ctx, extra, dummy, cond, idx) =
                    (fb.param(0), fb.param(1), fb.param(2), fb.param(3), fb.param(4));
                let (b0, b1, b2, b_join) = (
                    fb.create_block(),
                    fb.create_block(),
                    fb.create_block(),
                    fb.create_block(),
                );
                fb.switch_to_block(b0);
                fb.branch(cond, b1, b2);
                fb.switch_to_block(b1);
                fb.jump(b_join);
                fb.switch_to_block(b2);
                fb.jump(b_join);
                fb.switch_to_block(b_join);
                let (_, chosen) = fb.phi(TypeId::PTR, &[(b1, extra), (b2, dummy)]);
                fb.call(sync, &[chosen, idx], TypeId::VOID, None, None);
                let r = fb
                    .call(cons, &[chosen, extra, idx], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
                b_join
            }
            Mode::DistinctCtx => {
                let mut fb = mb.build_function(caller);
                let (ctx, extra, _dummy, _cond, idx) =
                    (fb.param(0), fb.param(1), fb.param(2), fb.param(3), fb.param(4));
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                fb.call(sync, &[ctx, idx], TypeId::VOID, None, None);
                let r = fb
                    .call(cons, &[ctx, extra, idx], TypeId::I64, None, None)
                    .unwrap();
                fb.ret(&[r]);
                fb.finish();
                bb
            }
        };

        let mut m = mb.finish();
        set_param_flags(&mut m, prod, 0, ValueFlags::NO_ALIAS);
        set_param_flags(&mut m, sync, 0, ValueFlags::NO_ALIAS);
        set_param_flags(&mut m, cons, 0, ro_na());
        set_param_flags(&mut m, cons, 1, ro_na());
        set_param_flags(&mut m, caller, 0, ValueFlags::NO_ALIAS);
        set_param_flags(
            &mut m,
            caller,
            1,
            if extra_is_ro {
                ro_na()
            } else {
                ValueFlags::NO_ALIAS
            },
        );
        set_param_flags(&mut m, caller, 2, ValueFlags::NO_ALIAS);
        verify_module(&m).unwrap();

        let sfn = m.defined_func(sync).unwrap();
        let call_p_iid = sfn
            .block_insts(BlockId::new(0))
            .find(|&iid| sfn.insts[iid.index()].op == Opcode::Call)
            .unwrap();
        let cfn = m.defined_func(caller).unwrap();
        let calls: Vec<InstId> = cfn
            .block_insts(call_bb)
            .filter(|&iid| cfn.insts[iid.index()].op == Opcode::Call)
            .collect();
        let sp = SyncPair {
            sync_fid: sync,
            cons_fid: cons,
            call_s_bb: call_bb,
            call_s_iid: calls[0],
            call_c_bb: call_bb,
            call_c_iid: calls[1],
            intervening_blocks: Vec::new(),
            c_src_param_idx: 0,
        };
        let sinfo = SyncWrapperInfo {
            prod_fid: prod,
            ctx_param_idx: 0,
            idx_param_idx: 1,
            arr_ptr_field_off: None,
            arr_elem_stride: 2,
            call_p_bb: BlockId::new(0),
            call_p_iid,
            loop_hdr: BlockId::new(0),
            loop_blocks: vec![BlockId::new(0)],
            p_iv_val: ValueId::INVALID,
            inclusive_end: true,
            entry_noop_guard: None,
        };
        let inner_dp = DirectPair {
            prod_fid: prod,
            cons_fid: cons,
            call_p_bb: BlockId::new(0),
            call_p_iid,
            call_c_bb: call_bb,
            call_c_iid: calls[1],
            intervening_blocks: Vec::new(),
            c_arg_to_p_param: vec![Some(0), None, Some(1)],
            c_src_param_idx: 0,
        };
        let pinfo = ProducerInfo {
            dst: ParamBufAccess {
                param_idx: 0,
                field_off: None,
            },
        };

        let key = compute_sync_inner_helper_param_flags(
            &m, caller, &sinfo, &pinfo, &sp, &inner_dp, None,
        )
        .unwrap();
        // Helper params are: `[p0 (dst), p1 (n), c1 (extra)]` => extra is at index 2.
        match mode {
            Mode::Select | Mode::Phi => {
                assert!(
                    !key.is_read_only(2) && !key.is_no_alias(2),
                    "Select/Phi carrying extra into sync_fn MUST drop READ_ONLY & NO_ALIAS (extra_is_ro={extra_is_ro})"
                );
            }
            Mode::DistinctCtx => {
                if extra_is_ro {
                    assert!(
                        key.is_read_only(2) && key.is_no_alias(2),
                        "distinct NO_ALIAS ctx vs immutable NO_ALIAS extra must preserve READ_ONLY & NO_ALIAS"
                    );
                }
            }
        }
    }
}

/// Audit Minor #3: When `ovf_exit.is_some()` (unsigned `AddOverflowU`), `match_sync_loop_bound`
/// must reject signed `ICmpPred::Sle` / `ICmpPred::Slt` and accept unsigned `ICmpPred::Ule`.
#[test]
fn audit_minor3_uadd_overflow_with_sle_rejected() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    // Case 1: UnrotatedHeader (`hdr -> check_bb -> body -> hdr`) with `Sle` vs `Ule`.
    for &(pred, expect_some) in &[(ICmpPred::Sle, false), (ICmpPred::Ule, true)] {
        let mut mb = ModuleBuilder::new(target.clone());
        let f = mb.declare_function(
            "sync_unrot",
            vec![TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let (hdr, check_bb, body, exit, iv_val, next_val) = {
            let mut fb = mb.build_function(f);
            let (start, idx) = (fb.param(0), fb.param(1));
            let (entry, hdr, check_bb, body, exit) = (
                fb.create_block(),
                fb.create_block(),
                fb.create_block(),
                fb.create_block(),
                fb.create_block(),
            );
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let f0 = fb.const_int(TypeId::I1, 0);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(entry, start)]);
            let (ex_id, ex) = fb.phi(TypeId::I1, &[(entry, f0)]);
            fb.branch(ex, exit, check_bb);
            fb.switch_to_block(check_bb);
            let cmp = fb.icmp(pred, iv, idx);
            fb.branch(cmp, body, exit);
            fb.switch_to_block(body);
            let ovf_pair = fb.int_overflow(Opcode::AddOverflow, false, iv, c1);
            let next = fb.extract_result(ovf_pair, 0);
            let ovf = fb.extract_result(ovf_pair, 1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, next);
            fb.add_phi_incoming(ex_id, body, ovf);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
            (hdr, check_bb, body, exit, iv, next)
        };
        let m = mb.finish();
        verify_module(&m).unwrap();
        let func = m.defined_func(f).unwrap();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let loop_blocks = vec![hdr, check_bb, body];
        let loop_set: FxHashSet<BlockId> = loop_blocks.iter().copied().collect();
        let _ = exit;
        let res = match_sync_loop_bound(
            func,
            &dom,
            &loop_blocks,
            &loop_set,
            hdr,
            body,
            body,
            iv_val,
            next_val,
            Some(UAddOvfExitKind::UnrotatedHeader { check_bb }),
        );
        assert_eq!(res, expect_some.then_some((1, true)), "UnrotatedHeader pred={pred:?}");
    }

    // Case 2: RotatedLatch (`body` checks `p_next <=s idx` vs `p_next <=u idx`, and `p_iv <s idx`).
    for &(pred, use_next, expect_some) in &[
        (ICmpPred::Sle, true, false),
        (ICmpPred::Ule, true, true),
        (ICmpPred::Slt, false, false),
        (ICmpPred::Ult, false, true),
    ] {
        let mut mb = ModuleBuilder::new(target.clone());
        let f = mb.declare_function(
            "sync_rot",
            vec![TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let (body, iv_val, next_val) = {
            let mut fb = mb.build_function(f);
            let (start, idx) = (fb.param(0), fb.param(1));
            let (entry, body, exit) = (fb.create_block(), fb.create_block(), fb.create_block());
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(body);
            fb.switch_to_block(body);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(entry, start)]);
            let ovf_pair = fb.int_overflow(Opcode::AddOverflow, false, iv, c1);
            let next = fb.extract_result(ovf_pair, 0);
            let lhs = if use_next { next } else { iv };
            let cmp = fb.icmp(pred, lhs, idx);
            fb.branch(cmp, body, exit);
            fb.add_phi_incoming(iv_id, body, next);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
            (body, iv, next)
        };
        let m = mb.finish();
        verify_module(&m).unwrap();
        let func = m.defined_func(f).unwrap();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let loop_blocks = vec![body];
        let loop_set: FxHashSet<BlockId> = loop_blocks.iter().copied().collect();
        let res = match_sync_loop_bound(
            func,
            &dom,
            &loop_blocks,
            &loop_set,
            body,
            body,
            body,
            iv_val,
            next_val,
            Some(UAddOvfExitKind::RotatedLatch),
        );
        assert_eq!(
            res,
            expect_some.then_some((1, true)),
            "RotatedLatch pred={pred:?} use_next={use_next}"
        );
    }

    // Case 3: UnrotatedHeaderFolded (`And(!exhausted, iv <= idx)`) with `Sle` vs `Ule`.
    for &(pred, expect_some) in &[(ICmpPred::Sle, false), (ICmpPred::Ule, true)] {
        let mut mb = ModuleBuilder::new(target.clone());
        let f = mb.declare_function(
            "sync_folded",
            vec![TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let (hdr, body, iv_val, next_val, cmp_val) = {
            let mut fb = mb.build_function(f);
            let (start, idx) = (fb.param(0), fb.param(1));
            let (entry, hdr, body, exit) = (
                fb.create_block(),
                fb.create_block(),
                fb.create_block(),
                fb.create_block(),
            );
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let f0 = fb.const_int(TypeId::I1, 0);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(entry, start)]);
            let (ex_id, ex) = fb.phi(TypeId::I1, &[(entry, f0)]);
            let not_ex = fb.unop(Opcode::Not, InstFlags::NONE, ex);
            let cmp = fb.icmp(pred, iv, idx);
            let cond = fb.binop(Opcode::And, InstFlags::NONE, not_ex, cmp);
            fb.branch(cond, body, exit);
            fb.switch_to_block(body);
            let ovf_pair = fb.int_overflow(Opcode::AddOverflow, false, iv, c1);
            let next = fb.extract_result(ovf_pair, 0);
            let ovf = fb.extract_result(ovf_pair, 1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, next);
            fb.add_phi_incoming(ex_id, body, ovf);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
            (hdr, body, iv, next, cmp)
        };
        let m = mb.finish();
        verify_module(&m).unwrap();
        let func = m.defined_func(f).unwrap();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let loop_blocks = vec![hdr, body];
        let loop_set: FxHashSet<BlockId> = loop_blocks.iter().copied().collect();
        let res = match_sync_loop_bound(
            func,
            &dom,
            &loop_blocks,
            &loop_set,
            hdr,
            body,
            body,
            iv_val,
            next_val,
            Some(UAddOvfExitKind::UnrotatedHeaderFolded {
                cmp_cond: cmp_val,
                cont_on_true: true,
            }),
        );
        assert_eq!(
            res,
            expect_some.then_some((1, true)),
            "UnrotatedHeaderFolded pred={pred:?}"
        );
    }
}
