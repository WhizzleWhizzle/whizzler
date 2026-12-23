//! Core analysis, pass-manager, and differential-fuzz tests for `wz-opt` (Step 2A).

use wz_ir::{
    BlockId, CallingConv, DataSection, ICmpPred, Inst, InstFlags, InterpConfig, InterpValue,
    ModuleBuilder, Opcode, Signature, TypeId, ValueFlags, ValueId, verify_function, verify_module,
};
use wz_opt::analysis::{
    AliasResult, BackedgeTakenCount, CallGraph, CfgInfo, ColdTierMap, DomTree, EffectKind,
    EscapeKind, LoopForest, PostDomTree, Scev, ScevAnalysis, Tier, alias, classify_inst_effect,
    compute_escape_map, compute_module_effects,
};
use wz_opt::passes::util::operand_pool_span;
use wz_opt::passes::{CfgSimplifyPass, DseAdcePass, SccpPass};
use wz_opt::pipeline::{FunctionAnalysisCache, FunctionPass, PreservedAnalyses};
use wz_opt::{
    OptLevel, OptPipeline, OptPipelineConfig, TargetCostModel, allow_loop_expansion,
    diff_check_module, diff_check_pass, optimize_for_size,
};
use wz_target::TargetSpec;

fn win64_target() -> TargetSpec {
    TargetSpec::parse("x86_64-pc-windows-msvc").unwrap()
}

#[test]
fn dom_tree_chk_and_lengauer_tarjan_agree_on_large_600_block_cfg() {
    // Builds a 600-block CFG (>512 threshold) with diamonds, cross-edges, and backedges
    // to verify Lengauer-Tarjan (automatic path) matches CHK identically on every block.
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("big_cfg", vec![TypeId::I1], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let cond = fb.param(0);
        let mut bbs = Vec::with_capacity(600);
        for _ in 0..600 {
            bbs.push(fb.create_block());
        }
        // Create 199 3-block diamonds + occasional backedges + final exit block.
        let mut idx = 0usize;
        while idx + 3 < 600 {
            let head = bbs[idx];
            let left = bbs[idx + 1];
            let right = bbs[idx + 2];
            let merge = bbs[idx + 3];
            fb.switch_to_block(head);
            fb.branch(cond, left, right);
            fb.switch_to_block(left);
            if idx > 0 && idx.is_multiple_of(30) {
                // Backedge to earlier header creates a natural loop.
                fb.branch(cond, bbs[idx - 3], merge);
            } else {
                fb.jump(merge);
            }
            fb.switch_to_block(right);
            fb.jump(merge);
            idx += 3;
        }
        // Chain remaining blocks to the last block.
        while idx + 1 < 600 {
            fb.switch_to_block(bbs[idx]);
            fb.jump(bbs[idx + 1]);
            idx += 1;
        }
        fb.switch_to_block(bbs[599]);
        let z = fb.const_int(TypeId::I32, 0);
        fb.ret(&[z]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).expect("600-block CFG must verify");
    let func = &m.functions[0];
    let cfg = CfgInfo::compute(func);
    assert_eq!(cfg.rpo.len(), 600);

    let dom_auto = DomTree::compute(func, &cfg);
    let dom_chk = DomTree::compute_chk(&cfg);
    let dom_lt = DomTree::compute_lengauer_tarjan(&cfg);

    for i in 0..600u32 {
        let bb = BlockId::new(i);
        assert_eq!(dom_chk.idom(bb), dom_lt.idom(bb), "idom mismatch at {bb}");
        assert_eq!(dom_auto.idom(bb), dom_lt.idom(bb), "auto vs LT mismatch at {bb}");
    }
    assert!(dom_auto.dominates(BlockId::new(0), BlockId::new(599)));
    assert!(!dom_auto.dominates(BlockId::new(1), BlockId::new(2)));

    let pdom = PostDomTree::compute(func, &cfg);
    assert!(pdom.post_dominates(BlockId::new(599), BlockId::new(0)));
    assert!(pdom.post_dominates(BlockId::new(3), BlockId::new(0)));

    let loops = LoopForest::compute(func, &cfg, &dom_auto);
    assert!(!loops.loops.is_empty(), "expected natural loops from backedges");
}

#[test]
fn loop_forest_and_scev_compute_addrec_and_exact_trip_count() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("sum_ten", vec![], vec![TypeId::I64], CallingConv::Win64);
    let iv_phi;
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let header = fb.create_block();
        let exit = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let limit = fb.const_int(TypeId::I64, 10);
        fb.jump(header);

        fb.switch_to_block(header);
        let (iv_inst, iv_val) = fb.phi(TypeId::I64, &[]);
        iv_phi = iv_val;
        let (acc_inst, acc) = fb.phi(TypeId::I64, &[]);
        let next_acc = fb.binop(Opcode::Add, InstFlags::NUW, acc, iv_phi);
        let next_i = fb.binop(
            Opcode::Add,
            InstFlags(InstFlags::NSW.0 | InstFlags::NUW.0),
            iv_phi,
            one,
        );
        let cond = fb.icmp(ICmpPred::Ult, next_i, limit);
        fb.branch(cond, header, exit);

        fb.add_phi_incoming(iv_inst, entry, zero);
        fb.add_phi_incoming(iv_inst, header, next_i);
        fb.add_phi_incoming(acc_inst, entry, zero);
        fb.add_phi_incoming(acc_inst, header, next_acc);

        fb.switch_to_block(exit);
        fb.ret(&[next_acc]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).expect("loop valid");
    let func = &m.functions[0];
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let loops = LoopForest::compute(func, &cfg, &dom);

    assert_eq!(loops.loops.len(), 1);
    let lp = &loops.loops[0];
    assert_eq!(lp.header, BlockId::new(1));
    assert_eq!(lp.preheader, Some(BlockId::new(0)));
    assert_eq!(loops.loop_depth(BlockId::new(1)), 1);
    assert_eq!(loops.loop_depth(BlockId::new(0)), 0);

    let scev = ScevAnalysis::compute(func, &dom, &loops);
    match scev.get(iv_phi) {
        Scev::AddRec { start, step, loop_id, flags } => {
            assert_eq!(*start, Scev::Constant(0));
            assert_eq!(*step, Scev::Constant(1));
            assert_eq!(loop_id, lp.id);
            assert!(flags.nsw && flags.nuw);
        }
        other => panic!("expected AddRec for iv_phi, got {other:?}"),
    }
    assert_eq!(scev.backedge_taken_count(lp.id), BackedgeTakenCount::Exact(9));
}

#[test]
fn alias_and_escape_distinguish_slots_disjoint_offsets_and_globals() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let g1 = mb.add_data("g1", 8, DataSection::Data, vec![0; 16]);
    let g2 = mb.add_data("g2", 8, DataSection::Data, vec![0; 16]);
    let fid = mb.declare_function("alias_test", vec![], vec![], CallingConv::Win64);
    let (p_s0, p_s1, p_s0_off8, p_g1, p_g2);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let s0 = fb.create_slot(16, 8);
        let s1 = fb.create_slot(16, 8);
        p_s0 = fb.addr_of_slot(s0);
        p_s1 = fb.addr_of_slot(s1);
        let c8 = fb.const_int(TypeId::I64, 8);
        p_s0_off8 = fb.ptr_offset(p_s0, c8);
        p_g1 = fb.addr_of_data(g1);
        p_g2 = fb.addr_of_data(g2);
        fb.ret(&[]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).expect("valid");
    let func = &m.functions[0];
    let escapes = compute_escape_map(func, None);
    assert_eq!(escapes, vec![EscapeKind::NoEscape, EscapeKind::NoEscape]);

    assert_eq!(alias(func, &escapes, p_s0, 8, p_s1, 8), AliasResult::NoAlias);
    assert_eq!(alias(func, &escapes, p_s0, 8, p_s0_off8, 8), AliasResult::NoAlias);
    assert_eq!(alias(func, &escapes, p_s0, 12, p_s0_off8, 8), AliasResult::MayAlias);
    assert_eq!(alias(func, &escapes, p_s0, 8, p_s0, 8), AliasResult::MustAlias);
    assert_eq!(alias(func, &escapes, p_g1, 8, p_g2, 8), AliasResult::NoAlias);
    assert_eq!(alias(func, &escapes, p_s0, 8, p_g1, 8), AliasResult::NoAlias);
}

#[test]
fn callgraph_sccs_effects_cold_tier_and_size_oracle() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let leaf = mb.declare_function("pure_leaf", vec![TypeId::I32], vec![TypeId::I32], CallingConv::Win64);
    let caller = mb.declare_function("caller", vec![TypeId::I1, TypeId::I32], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut fb = mb.build_function(leaf);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let one = fb.const_int(TypeId::I32, 1);
        let y = fb.binop(Opcode::Add, InstFlags::NONE, x, one);
        fb.ret(&[y]);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(caller);
        let entry = fb.create_block();
        let fast = fb.create_block();
        let cold_bb = fb.create_block();
        fb.switch_to_block(entry);
        let cond = fb.param(0);
        let x = fb.param(1);
        fb.branch(cond, fast, cold_bb);
        fb.switch_to_block(fast);
        let res = fb.call(leaf, &[x], TypeId::I32, None, None).unwrap();
        fb.ret(&[res]);
        fb.switch_to_block(cold_bb);
        fb.unreachable();
        fb.finish();
    }
    let mut m = mb.finish();
    m.functions[1].set_branch_weight(BlockId::new(0), 1000, 1);
    verify_module(&m).expect("valid");

    let cg = CallGraph::compute(&m);
    assert_eq!(cg.sccs.len(), 2);
    // Bottom-up SCC: callee `leaf` must appear before `caller`.
    let pos_leaf = cg.sccs.iter().position(|s| s.contains(&leaf)).unwrap();
    let pos_caller = cg.sccs.iter().position(|s| s.contains(&caller)).unwrap();
    assert!(pos_leaf < pos_caller);

    let effects = compute_module_effects(&m, &cg);
    assert!(effects[&leaf].readnone);
    assert!(effects[&leaf].nounwind);

    let f_caller = &m.functions[1];
    let cfg = CfgInfo::compute(f_caller);
    let dom = DomTree::compute(f_caller, &cfg);
    let pdom = PostDomTree::compute(f_caller, &cfg);
    let loops = LoopForest::compute(f_caller, &cfg, &dom);
    let tiers = ColdTierMap::compute(f_caller, Some(&m), &cfg, &pdom, &loops);
    assert_eq!(tiers.tier(BlockId::new(2)), Tier::Cold);
    assert_ne!(tiers.tier(BlockId::new(1)), Tier::Cold);

    // Size oracle & opt-level contracts.
    assert!(optimize_for_size(OptLevel::Size));
    assert!(optimize_for_size(OptLevel::MinSize));
    assert!(!optimize_for_size(OptLevel::Aggressive));
    assert!(!allow_loop_expansion(OptLevel::Size, Tier::Hot, 32, 64));
    assert!(allow_loop_expansion(OptLevel::Size, Tier::Hot, 32, 32));
    assert!(!allow_loop_expansion(OptLevel::Aggressive, Tier::Cold, 32, 64));
    assert!(allow_loop_expansion(OptLevel::Aggressive, Tier::Hot, 32, 64));

    let cost = TargetCostModel::from_target(target);
    assert!(
        cost.inline_threshold(OptLevel::Aggressive, Tier::Cold, 275)
            <= cost.inline_threshold(OptLevel::Size, Tier::Default, 275)
    );

    // Pipeline run + differential interpreter check on untouched module.
    let mut after = m.clone();
    let pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Default, target));
    let stats = pipe.run_module(&mut after, None).expect("pipeline run");
    assert!(stats.verifications_run >= 1);
    diff_check_module(
        &m,
        &after,
        caller,
        &[InterpValue::bool_val(true), InterpValue::i32(41)],
        InterpConfig::default(),
    )
    .expect("diff_check_module");
}

#[test]
fn alias_select_and_phi_of_slot_and_noalias_param_return_may_alias_and_dse_preserves_stores() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "select_phi_alias",
        vec![TypeId::PTR, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    let (out_ptr, p_slot, p_sel, p_phi);
    {
        let mut fb = mb.build_function(fid);
        out_ptr = fb.param(0);
        let cond = fb.param(1);
        fb.add_value_flags(out_ptr, ValueFlags::NO_ALIAS);

        let slot = fb.create_slot(8, 8);
        let bb0 = fb.create_block();
        let bb_t = fb.create_block();
        let bb_f = fb.create_block();
        let bb_m = fb.create_block();

        fb.switch_to_block(bb0);
        p_slot = fb.addr_of_slot(slot);
        let c10 = fb.const_int(TypeId::I64, 10);
        let c20 = fb.const_int(TypeId::I64, 20);
        let c30 = fb.const_int(TypeId::I64, 30);
        let c40 = fb.const_int(TypeId::I64, 40);

        p_sel = fb.select(cond, out_ptr, p_slot);

        // Intervening load through `p_sel` must prevent DSE from killing either initial store.
        fb.store(p_slot, c10, 8);
        fb.store(out_ptr, c20, 8);
        let mid_sel = fb.load(p_sel, TypeId::I64, 8);
        fb.store(p_slot, c30, 8);
        fb.store(out_ptr, c40, 8);
        fb.branch(cond, bb_t, bb_f);

        fb.switch_to_block(bb_t);
        fb.jump(bb_m);

        fb.switch_to_block(bb_f);
        fb.jump(bb_m);

        fb.switch_to_block(bb_m);
        let (_, phi_v) = fb.phi(TypeId::PTR, &[(bb_t, out_ptr), (bb_f, p_slot)]);
        p_phi = phi_v;
        let from_phi = fb.load(p_phi, TypeId::I64, 8);
        let sum = fb.add(mid_sel, from_phi);
        fb.ret(&[sum]);
        fb.finish();
    }

    let entry = mb.declare_function(
        "entry",
        vec![TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(entry);
        let cond = fb.param(0);
        let buf = fb.create_slot(8, 8);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p_buf = fb.addr_of_slot(buf);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.store(p_buf, zero, 8);
        let res = fb
            .call(fid, &[p_buf, cond], TypeId::I64, None, None)
            .unwrap();
        let after_buf = fb.load(p_buf, TypeId::I64, 8);
        let total = fb.add(res, after_buf);
        fb.ret(&[total]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).expect("module must verify");

    let func = m.defined_func(fid).unwrap();
    let escapes = compute_escape_map(func, None);
    assert_eq!(escapes, vec![EscapeKind::NoEscape]);

    assert_eq!(
        alias(func, &escapes, p_slot, 8, p_sel, 8),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(func, &escapes, p_sel, 8, p_slot, 8),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(func, &escapes, out_ptr, 8, p_sel, 8),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(func, &escapes, p_slot, 8, p_phi, 8),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(func, &escapes, out_ptr, 8, p_phi, 8),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(func, &escapes, p_sel, 8, p_phi, 8),
        AliasResult::MayAlias
    );

    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    for flag in [false, true] {
        let after = diff_check_pass(
            &m,
            &DseAdcePass,
            entry,
            &[InterpValue::bool_val(flag)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("DseAdcePass must preserve live stores before aliasing Select load");
        let opt_fn = after.defined_func(fid).unwrap();
        let store_count = opt_fn
            .block_insts(BlockId::new(0))
            .filter(|&iid| opt_fn.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(
            store_count, 4,
            "all 4 stores must survive around aliasing Select load"
        );
    }
}

#[test]
fn alias_wrapping_64bit_odd_stride_and_i32_nuw_do_not_return_noalias() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "wrap_alias",
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Win64,
    );
    let (base, p_wrap_add, p_wrap_chain, p_m3, p_off1, p_nuw32, p_min32);
    {
        let mut fb = mb.build_function(fid);
        base = fb.param(0);
        let v = fb.param(1);
        let bb = fb.create_block();
        fb.switch_to_block(bb);

        // 1a. Wrapping 64-bit `i64::MIN + i64::MIN` (without NSW) wraps to 0.
        let min64 = fb.const_int(TypeId::I64, u128::from(i64::MIN as u64));
        let wrap_sum = fb.binop(Opcode::Add, InstFlags::NONE, min64, min64);
        p_wrap_add = fb.ptr_offset(base, wrap_sum);

        // 1b. Chained `PtrOffset` accumulating `i64::MIN + i64::MIN` overflows i64 const_off.
        let half = fb.ptr_offset(base, min64);
        p_wrap_chain = fb.ptr_offset(half, min64);

        // 2. Odd-stride `mul v, 3` without NSW can wrap mod 2^64 to hit offset 1.
        let c3 = fb.const_int(TypeId::I64, 3);
        let c1 = fb.const_int(TypeId::I64, 1);
        let m3 = fb.binop(Opcode::Mul, InstFlags::NONE, v, c3);
        p_m3 = fb.ptr_offset(base, m3);
        p_off1 = fb.ptr_offset(base, c1);

        // 3. `i32` `add nuw 0x4000_0000, 0x4000_0000` wraps signed to `i32::MIN` (`0x8000_0000`).
        let half32 = fb.const_int(TypeId::I32, 0x4000_0000);
        let sum32_nuw = fb.binop(Opcode::Add, InstFlags::NUW, half32, half32);
        let min32 = fb.const_int(TypeId::I32, 0x8000_0000);
        p_nuw32 = fb.ptr_offset(base, sum32_nuw);
        p_min32 = fb.ptr_offset(base, min32);

        fb.ret(&[]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).expect("module must verify");
    let func = m.defined_func(fid).unwrap();
    let escapes = compute_escape_map(func, None);

    assert_ne!(
        alias(func, &escapes, base, 8, p_wrap_add, 8),
        AliasResult::NoAlias
    );
    assert_eq!(
        alias(func, &escapes, base, 8, p_wrap_chain, 8),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(func, &escapes, p_m3, 1, p_off1, 1),
        AliasResult::MayAlias
    );
    assert_eq!(
        alias(func, &escapes, p_nuw32, 4, p_min32, 4),
        AliasResult::MayAlias
    );
}

#[test]
fn dse_preserves_store_through_select_of_param_and_unread_slot() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let helper = mb.declare_function(
        "store_maybe",
        vec![TypeId::I1, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(helper);
        let cond = fb.param(0);
        let out_ptr = fb.param(1);
        let val = fb.param(2);
        let dead_slot = fb.create_slot(8, 8);

        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p_dead = fb.addr_of_slot(dead_slot);
        let dst = fb.select(cond, out_ptr, p_dead);
        fb.store(dst, val, 8);
        fb.ret(&[]);
        fb.finish();
    }

    let entry = mb.declare_function(
        "entry",
        vec![TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(entry);
        let cond = fb.param(0);
        let buf = fb.create_slot(8, 8);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p_buf = fb.addr_of_slot(buf);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c777 = fb.const_int(TypeId::I64, 777);
        fb.store(p_buf, c0, 8);
        fb.call(helper, &[cond, p_buf, c777], TypeId::VOID, None, None);
        let out = fb.load(p_buf, TypeId::I64, 8);
        fb.ret(&[out]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).expect("module must verify");
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

    for flag in [true, false] {
        let after = diff_check_pass(
            &m,
            &DseAdcePass,
            entry,
            &[InterpValue::bool_val(flag)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("DseAdcePass must preserve store through select(cond, out_ptr, p_dead)");
        let h_fn = after.defined_func(helper).unwrap();
        let has_store = h_fn
            .block_insts(BlockId::new(0))
            .any(|iid| h_fn.insts[iid.index()].op == Opcode::Store);
        assert!(has_store, "store to select(out_ptr, p_dead) must survive");
    }
}

#[test]
fn scev_zext_i8_to_i64_loop_from_200_to_210_returns_exact_10() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);

    let build_zext_loop =
        |mb: &mut ModuleBuilder, name: &str, pred: ICmpPred, limit: u128| -> wz_ir::FuncId {
            let fid = mb.declare_function(name, vec![], vec![TypeId::I64], CallingConv::Win64);
            let mut fb = mb.build_function(fid);
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(pre);
            let start = fb.const_int(TypeId::I8, 200);
            let one = fb.const_int(TypeId::I8, 1);
            let lim = fb.const_int(TypeId::I64, limit);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_inst, iv) = fb.phi(TypeId::I8, &[(pre, start)]);
            let ziv = fb.cast(Opcode::ZExt, iv, TypeId::I64);
            let cond = fb.icmp(pred, ziv, lim);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let next = fb.binop(Opcode::Add, InstFlags::NUW, iv, one);
            fb.add_phi_incoming(phi_inst, body, next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[ziv]);
            fb.finish();
            fid
        };

    let f_ult = build_zext_loop(&mut mb, "zext_ult_200_210", ICmpPred::Ult, 210);
    let f_slt = build_zext_loop(&mut mb, "zext_slt_200_210", ICmpPred::Slt, 210);
    let f_wrap = build_zext_loop(&mut mb, "zext_ult_200_300", ICmpPred::Ult, 300);

    let m = mb.finish();
    verify_module(&m).expect("module must verify");

    for (fid, expected) in [
        (f_ult, BackedgeTakenCount::Exact(10)),
        (f_slt, BackedgeTakenCount::Exact(10)),
        (f_wrap, BackedgeTakenCount::Unknown),
    ] {
        let func = m.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let loops = LoopForest::compute(func, &cfg, &dom);
        assert_eq!(loops.loops.len(), 1);
        let scev = ScevAnalysis::compute(func, &dom, &loops);
        assert_eq!(
            scev.backedge_taken_count(loops.loops[0].id),
            expected,
            "unexpected BTC for {fid}"
        );
    }
}

#[test]
fn sccp_folding_phi_in_catchswitch_block_passes_verifier() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let throw = mb.declare_extern(
        "__wz_throw",
        Signature::new(vec![], vec![TypeId::I64], CallingConv::Win64),
    );
    let fid = mb.declare_function("seh_sccp", vec![], vec![TypeId::I64], CallingConv::Win64);
    let bb_cs;
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        bb_cs = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_cont = fb.create_block();

        fb.switch_to_block(bb0);
        let c42 = fb.const_int(TypeId::I64, 42);
        let (_, inv_v) = fb.invoke(throw, &[], TypeId::I64, bb_ok, bb_cs, None, None);
        let inv_v = inv_v.unwrap();

        fb.switch_to_block(bb_ok);
        fb.ret(&[inv_v]);

        fb.switch_to_block(bb_cs);
        let (_, phi_v) = fb.phi(TypeId::I64, &[(bb0, c42)]);
        let (_, sw_tok) = fb.catch_switch(None, vec![bb_catch], None);

        fb.switch_to_block(bb_catch);
        let (_, cpad_tok) = fb.catch_pad(sw_tok, &[]);
        fb.catch_ret(cpad_tok, bb_cont);

        fb.switch_to_block(bb_cont);
        fb.ret(&[phi_v]);
        fb.finish();
    }

    let mut m = mb.finish();
    verify_module(&m).expect("pre-SCCP SEH module must verify");

    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut cache = FunctionAnalysisCache::new();
    let func = m.defined_func_mut(fid).unwrap();
    SccpPass
        .run(func, None, &cfg, &mut cache)
        .expect("SccpPass must succeed on CatchSwitch Phi");

    verify_function(&m, fid).expect("post-SCCP SEH function must verify");
    let func = m.defined_func(fid).unwrap();
    let first_op = func
        .block_insts(bb_cs)
        .next()
        .map(|iid| func.insts[iid.index()].op);
    assert_eq!(
        first_op,
        Some(Opcode::CatchSwitch),
        "CatchSwitch must remain the first instruction in its block after Phi folding"
    );
}

#[test]
fn cfg_simplify_returns_preserved_none_when_modifying_blocks() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let helper = mb.declare_function("dead_callee", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(helper);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
        fb.finish();
    }
    let fid = mb.declare_function("prune_dead", vec![], vec![TypeId::I64], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb_live = fb.create_block();
        let bb_dead = fb.create_block();

        fb.switch_to_block(bb0);
        fb.jump(bb_live);

        fb.switch_to_block(bb_live);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.ret(&[c1]);

        fb.switch_to_block(bb_dead);
        fb.call(helper, &[], TypeId::VOID, None, None);
        let c2 = fb.const_int(TypeId::I64, 2);
        fb.ret(&[c2]);
        fb.finish();
    }

    let mut m = mb.finish();
    verify_module(&m).expect("module must verify");

    let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
    let mut cache = FunctionAnalysisCache::new();
    let func = m.defined_func_mut(fid).unwrap();
    let preserved = CfgSimplifyPass
        .run(func, None, &cfg, &mut cache)
        .expect("CfgSimplifyPass must succeed");

    assert_eq!(
        preserved,
        PreservedAnalyses::NONE,
        "CfgSimplifyPass must return PreservedAnalyses::NONE when modifying CFG/blocks"
    );
    verify_function(&m, fid).expect("post-CfgSimplify function must verify");
}

#[test]
fn effects_mark_seh_caller_unwinds_and_fptosi_may_trap_and_slot_does_not_capture_param0() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let throw = mb.declare_extern(
        "__wz_throw",
        Signature::new(vec![], vec![], CallingConv::Win64),
    );

    // 1. CleanupRet with unwind_dest == None unwinds to caller => nounwind == false.
    let f_cleanup = mb.declare_function("seh_cleanup_unwind", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(f_cleanup);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_clean = fb.create_block();

        fb.switch_to_block(bb0);
        fb.invoke(throw, &[], TypeId::VOID, bb_ok, bb_clean, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_clean);
        let (_, cpad) = fb.cleanup_pad(None, &[]);
        fb.cleanup_ret(cpad, None);
        fb.finish();
    }

    // 2. CatchSwitch with unwind_dest == None unwinds to caller => nounwind == false.
    let f_cswitch = mb.declare_function("seh_cswitch_unwind", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(f_cswitch);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cs = fb.create_block();
        let bb_catch = fb.create_block();

        fb.switch_to_block(bb0);
        fb.invoke(throw, &[], TypeId::VOID, bb_ok, bb_cs, None, None);

        fb.switch_to_block(bb_ok);
        fb.ret(&[]);

        fb.switch_to_block(bb_cs);
        let (_, sw) = fb.catch_switch(None, vec![bb_catch], None);

        fb.switch_to_block(bb_catch);
        let (_, cpad) = fb.catch_pad(sw, &[]);
        fb.catch_ret(cpad, bb_ok);
        fb.finish();
    }

    // 3. AddrOfSlot(SlotId(0)) / ConstInt must not falsely capture param 0.
    let f_nocap = mb.declare_function(
        "nocap_with_slot",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(f_nocap);
        let p = fb.param(0);
        let slot = fb.create_slot(8, 8);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let ps = fb.addr_of_slot(slot);
        let c1 = fb.const_int(TypeId::I64, 1);
        fb.store(ps, c1, 8);
        let v = fb.load(p, TypeId::I64, 8);
        fb.ret(&[v]);
        fb.finish();
    }

    // 4. FPToSI and FPToUI classify as MayTrap.
    let f_fp = mb.declare_function(
        "fp_to_int",
        vec![TypeId::F64],
        vec![TypeId::I64],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(f_fp);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let si = fb.cast(Opcode::FPToSI, x, TypeId::I64);
        let ui = fb.cast(Opcode::FPToUI, x, TypeId::I64);
        let sum = fb.add(si, ui);
        fb.ret(&[sum]);
        fb.finish();
    }

    let m = mb.finish();
    verify_module(&m).expect("module must verify");

    let cg = CallGraph::compute(&m);
    let effects = compute_module_effects(&m, &cg);

    assert!(
        !effects[&f_cleanup].nounwind,
        "CleanupRet without unwind_dest must set nounwind = false"
    );
    assert!(
        !effects[&f_cleanup].willreturn,
        "CleanupRet without unwind_dest must set willreturn = false"
    );
    assert!(
        !effects[&f_cswitch].nounwind,
        "CatchSwitch with unwind_dest = None must set nounwind = false"
    );
    assert!(
        !effects[&f_cswitch].willreturn,
        "CatchSwitch with unwind_dest = None must set willreturn = false"
    );
    assert_eq!(
        effects[&f_nocap].nocapture_params,
        vec![true],
        "AddrOfSlot(0) must not falsely mark param 0 as captured"
    );

    let fp_fn = m.defined_func(f_fp).unwrap();
    let mut saw_fptosi = false;
    let mut saw_fptoui = false;
    for iid in fp_fn.block_insts(BlockId::new(0)) {
        let inst = fp_fn.insts[iid.index()];
        match inst.op {
            Opcode::FPToSI => {
                assert_eq!(
                    classify_inst_effect(fp_fn, &inst, Some(&effects)),
                    EffectKind::MayTrap
                );
                saw_fptosi = true;
            }
            Opcode::FPToUI => {
                assert_eq!(
                    classify_inst_effect(fp_fn, &inst, Some(&effects)),
                    EffectKind::MayTrap
                );
                saw_fptoui = true;
            }
            _ => {}
        }
    }
    assert!(saw_fptosi && saw_fptoui);
}

#[test]
fn operand_pool_span_handles_empty_inline_and_u16_max_overflow_encoding() {
    let target = win64_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("pool_span", vec![], vec![], CallingConv::Win64);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
        fb.finish();
    }

    let mut m = mb.finish();
    let func = m.defined_func_mut(fid).unwrap();

    // 1. Empty operand list.
    let empty_inst = Inst {
        op: Opcode::Return,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: 0,
        ops_len: 0,
        aux: 0,
    };
    assert_eq!(operand_pool_span(func, &empty_inst), (0, 0));

    // 2. Small inline operand list.
    let small_words = [11u32, 22, 33];
    let (small_start, small_len) = func.push_operands(&small_words);
    assert_eq!(small_len, 3);
    let small_inst = Inst {
        op: Opcode::Return,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: small_start,
        ops_len: small_len,
        aux: 0,
    };
    let (s, l) = operand_pool_span(func, &small_inst);
    assert_eq!((s, l), (small_start as usize, 3));
    assert_eq!(&func.operand_pool[s..s + l], &small_words);

    // 3. Overflow operand list (`ops_len == u16::MAX` with length prefix word at `ops_start`).
    let big_count = u16::MAX as usize + 5;
    let big_words: Vec<u32> = (0..big_count as u32).collect();
    let (big_start, big_len) = func.push_operands(&big_words);
    assert_eq!(big_len, u16::MAX);
    let big_inst = Inst {
        op: Opcode::Return,
        flags: InstFlags::NONE,
        result: ValueId::INVALID,
        ops_start: big_start,
        ops_len: big_len,
        aux: 0,
    };
    let (bs, bl) = operand_pool_span(func, &big_inst);
    assert_eq!((bs, bl), (big_start as usize + 1, big_count));
    assert_eq!(&func.operand_pool[bs..bs + bl], big_words.as_slice());
}
