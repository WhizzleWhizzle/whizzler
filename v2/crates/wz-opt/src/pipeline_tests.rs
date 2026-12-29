use std::sync::{Arc, Mutex};

use wz_ir::{ModuleBuilder, TypeId};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use super::*;

struct RecordEffectsPass {
    name: &'static str,
    return_preserved: PreservedAnalyses,
    seen_ptrs: Arc<Mutex<Vec<usize>>>,
}

impl FunctionPass for RecordEffectsPass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn allow_fast_reject(&self) -> bool {
        false
    }

    fn run(
        &self,
        _func: &mut Function,
        _module: Option<&Module>,
        _cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if let Some(arc) = analyses.module_effects_arc() {
            self.seen_ptrs
                .lock()
                .unwrap()
                .push(Arc::as_ptr(&arc) as usize);
        }
        Ok(self.return_preserved)
    }
}

#[test]
fn function_then_cleanup_preserves_module_effects_arc() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        fb.ret(&[p0]);
        fb.finish();
    }
    let mut module = mb.finish();

    let seen = Arc::new(Mutex::new(Vec::new()));
    let mut pipe =
        OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    // Main pass uses effects (`"heap-opt"`) and returns `NONE` (triggering cleanup).
    // Cleanup pass returns `NONE` (like `CfgSimplifyPass`) followed by `"dse-adce"`.
    // Post-stage `"gvn"` also reads effects. All three effects readers must share
    // the exact same `Arc` allocation without recomputing `analysis:effects`.
    pipe.add_function_then_cleanup(
        RecordEffectsPass {
            name: "heap-opt",
            return_preserved: PreservedAnalyses::NONE,
            seen_ptrs: Arc::clone(&seen),
        },
        vec![
            Box::new(RecordEffectsPass {
                name: "cfg-simplify",
                return_preserved: PreservedAnalyses::NONE,
                seen_ptrs: Arc::clone(&seen),
            }),
            Box::new(RecordEffectsPass {
                name: "dse-adce",
                return_preserved: PreservedAnalyses::NONE,
                seen_ptrs: Arc::clone(&seen),
            }),
        ],
    );
    pipe.add_function_pass(RecordEffectsPass {
        name: "gvn",
        return_preserved: PreservedAnalyses::ALL,
        seen_ptrs: Arc::clone(&seen),
    });

    pipe.run_module(&mut module, None).unwrap();

    let ptrs = seen.lock().unwrap();
    assert_eq!(
        ptrs.len(),
        3,
        "expected heap-opt, cleanup dse-adce, and post gvn to each receive module effects"
    );
    assert_eq!(
        ptrs[0], ptrs[1],
        "FunctionThenCleanup cleanup returning NONE must not invalidate EFFECTS before dse-adce"
    );
    assert_eq!(
        ptrs[0], ptrs[2],
        "FunctionThenCleanup cleanup must preserve EFFECTS across stage boundary"
    );
}

fn build_48_func_opt_module(target: TargetSpec) -> Module {
    use wz_ir::{ICmpPred, InstFlags, Opcode};

    let mut mb = ModuleBuilder::new(target);
    let mut fids = Vec::with_capacity(48);
    for i in 0..48usize {
        let fid = mb.declare_function(
            format!("opt_fn_{i}"),
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        fids.push(fid);
    }
    for (i, &fid) in fids.iter().enumerate() {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let then_bb = fb.create_block();
        let else_bb = fb.create_block();
        let merge = fb.create_block();

        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(entry);
        let a = fb.param(0);
        let b = fb.param(1);
        let slot_ptr = fb.addr_of_slot(slot);
        fb.store(slot_ptr, a, 8);
        let mut acc = fb.load(slot_ptr, TypeId::I64, 8);

        // Mix live arithmetic, redundant expressions (for GVN), and dead ops (for ADCE)
        // so total_insts >= 2048 across 48 functions and multiple optimization passes mutate IR.
        let steps = 14 + (i % 4) * 4;
        for step in 0..steps {
            let c = fb.const_int(
                TypeId::I64,
                ((i as u64 * 11) + (step as u64 * 7) + 3) as u128,
            );
            let s1 = fb.add(acc, c);
            let s2 = fb.add(acc, c); // redundant for GVN
            let dead = fb.binop(Opcode::Xor, InstFlags::NONE, s2, c);
            let _ = fb.sub(dead, s1); // dead for ADCE
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, s1, b);
        }
        // Constant branch on even functions (folded by SCCP/CfgSimplify), dynamic on odd.
        let cond = if i % 2 == 0 {
            let k1 = fb.const_int(TypeId::I64, 5);
            let k2 = fb.const_int(TypeId::I64, 3);
            fb.icmp(ICmpPred::Sgt, k1, k2)
        } else {
            fb.icmp(ICmpPred::Slt, acc, b)
        };
        fb.branch(cond, then_bb, else_bb);

        fb.switch_to_block(then_bb);
        let v1 = fb.add(acc, b);
        let v1_call = if i > 0 && i % 6 == 0 {
            let prev = fids[i - 1];
            fb.call(prev, &[v1, b], TypeId::I64, None, None)
                .expect("call returns i64")
        } else {
            v1
        };
        fb.jump(merge);

        fb.switch_to_block(else_bb);
        let v2 = fb.sub(acc, b);
        fb.jump(merge);

        fb.switch_to_block(merge);
        let (_, out) = fb.phi(TypeId::I64, &[(then_bb, v1_call), (else_bb, v2)]);
        fb.ret(&[out]);
        fb.finish();
    }
    mb.finish()
}

#[test]
fn parallel_opt_pipeline_is_bit_identical_to_single_thread() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let base = build_48_func_opt_module(target);
    let total_insts: usize = base.functions.iter().map(|f| f.insts.len()).sum();
    assert_eq!(base.functions.len(), 48);
    assert!(
        total_insts >= 2048,
        "test module must exceed parallel gate (got {total_insts} insts)"
    );

    // Test both fused (`verify_each = false`) and per-pass (`verify_each = true`) modes.
    for verify_each in [false, true] {
        let mut m1 = base.clone();
        let mut p1 = OptPipeline::for_level(OptLevel::Aggressive, target).with_threads(1);
        p1.config_mut().verify_each = verify_each;
        let s1 = p1.run_module(&mut m1, None).expect("1-thread opt failed");
        wz_ir::verify_module(&m1).expect("1-thread output must verify");

        let mut m4 = base.clone();
        let mut p4 = OptPipeline::for_level(OptLevel::Aggressive, target).with_threads(4);
        p4.config_mut().verify_each = verify_each;
        let s4 = p4.run_module(&mut m4, None).expect("4-thread opt failed");
        wz_ir::verify_module(&m4).expect("4-thread output must verify");

        assert_eq!(
            s1, s4,
            "PassStats must match (verify_each={verify_each})"
        );
        assert_eq!(
            wz_ir::print_module(&m1),
            wz_ir::print_module(&m4),
            "printed IR must be identical between 1 and 4 threads (verify_each={verify_each})"
        );
        assert_eq!(
            m1, m4,
            "Module IR structures must be bit-identical between 1 and 4 threads (verify_each={verify_each})"
        );
    }
}

#[test]
fn parallel_fusion_splits_before_effects_when_effects_uncached() {
    use wz_ir::{InstFlags, Opcode, Signature};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let impure_ext = mb.declare_extern(
        "external_side_effect",
        Signature::new(Vec::new(), Vec::new(), CallingConv::C),
    );
    let callee_fid = mb.declare_function(
        "callee_with_dead_impure_branch",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let caller_fid = mb.declare_function(
        "caller_with_dead_call",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut pad_fids = Vec::with_capacity(46);
    for i in 0..46usize {
        pad_fids.push(mb.declare_function(
            format!("pad_fn_{i}"),
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        ));
    }

    // Callee has a constant-false branch calling an impure extern function.
    // Once `cfg-simplify` prunes the dead branch, `callee` becomes pure (`readnone + nounwind + willreturn`).
    {
        let mut fb = mb.build_function(callee_fid);
        let entry = fb.create_block();
        let dead_impure = fb.create_block();
        let live_pure = fb.create_block();

        fb.switch_to_block(entry);
        let x = fb.param(0);
        let zero = fb.const_int(TypeId::I1, 0);
        fb.branch(zero, dead_impure, live_pure);

        fb.switch_to_block(dead_impure);
        let _ = fb.call(impure_ext, &[], TypeId::VOID, None, None);
        fb.jump(live_pure);

        fb.switch_to_block(live_pure);
        let k = fb.const_int(TypeId::I64, 42);
        let out = fb.add(x, k);
        fb.ret(&[out]);
        fb.finish();
    }

    // Caller makes a dead call to `callee_with_dead_impure_branch` (result unused).
    // `dse-adce` can eliminate this call ONLY if `analysis:effects` runs AFTER `cfg-simplify`.
    {
        let mut fb = mb.build_function(caller_fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let _unused = fb.call(callee_fid, &[x], TypeId::I64, None, None);
        fb.ret(&[x]);
        fb.finish();
    }

    // Padding functions so total functions == 48 (>= 32) and total_insts >= 2048.
    for (i, &fid) in pad_fids.iter().enumerate() {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let mut acc = fb.param(0);
        let b = fb.param(1);
        for step in 0..16usize {
            let c = fb.const_int(TypeId::I64, ((i * 19) + (step * 3) + 1) as u128);
            let tmp = fb.add(acc, c);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, tmp, b);
        }
        fb.ret(&[acc]);
        fb.finish();
    }

    let base = mb.finish();
    let total_insts: usize = base.functions.iter().map(|f| f.insts.len()).sum();
    assert_eq!(base.functions.len(), 48);
    assert!(
        total_insts >= 2048,
        "regression module must exceed parallel gate (got {total_insts} insts)"
    );

    let build_pipe = |threads: usize| {
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target)
            .with_threads(threads);
        cfg.verify_each = false;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(crate::passes::CfgSimplifyPass);
        pipe.add_function_pass(crate::passes::DseAdcePass);
        pipe
    };

    let mut m1 = base.clone();
    let s1 = build_pipe(1).run_module(&mut m1, None).expect("1-thread opt failed");
    wz_ir::verify_module(&m1).expect("1-thread output must verify");

    let mut m4 = base.clone();
    let s4 = build_pipe(4).run_module(&mut m4, None).expect("4-thread opt failed");
    wz_ir::verify_module(&m4).expect("4-thread output must verify");

    assert_eq!(s1, s4, "PassStats must match between 1 and 4 threads");
    assert_eq!(
        wz_ir::print_module(&m1),
        wz_ir::print_module(&m4),
        "printed IR must be bit-identical when effects are uncached before fusion"
    );
    assert_eq!(m1, m4, "Module IR must be bit-identical between 1 and 4 threads");

    let live_call_count = |m: &Module, fid: FuncId| {
        let f = m.defined_func(fid).unwrap();
        let mut count = 0usize;
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(wz_ir::BlockId::from_usize(bi)) {
                if f.insts[iid.index()].op == Opcode::Call {
                    count += 1;
                }
            }
        }
        count
    };
    assert_eq!(
        live_call_count(&m1, callee_fid),
        0,
        "1-thread cfg-simplify must prune the dead impure branch in callee"
    );
    assert_eq!(
        live_call_count(&m1, caller_fid),
        0,
        "1-thread dse-adce must eliminate dead call after cfg-simplify prunes impure branch"
    );
    assert_eq!(
        live_call_count(&m4, caller_fid),
        0,
        "4-thread dse-adce must eliminate dead call after cfg-simplify prunes impure branch"
    );
}

#[test]
fn parallel_six_newly_unlocked_passes_match_sequential() {
    use wz_ir::{ICmpPred, InstFlags, Opcode, Signature};

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let ro_callee = mb.declare_function(
        "ro_helper",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let tail_target = mb.declare_function(
        "tail_callee",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let tail_caller = mb.declare_function(
        "tail_caller",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let licm_fn = mb.declare_function(
        "licm_with_ro_call",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let cold_panic = mb.declare_extern(
        "core::panicking::panic",
        Signature::new(Vec::new(), Vec::new(), CallingConv::C),
    );

    {
        let mut fb = mb.build_function(ro_callee);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let one = fb.const_int(TypeId::I64, 1);
        let out = fb.add(fb.param(0), one);
        fb.ret(&[out]);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(tail_target);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let two = fb.const_int(TypeId::I64, 2);
        let out = fb.add(fb.param(0), two);
        fb.ret(&[out]);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(tail_caller);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let r = fb.call(tail_target, &[fb.param(0)], TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(licm_fn);
        let [ph, hdr, body, exit] = std::array::from_fn(|_| fb.create_block());
        let (p, n) = (fb.param(0), fb.param(1));
        fb.switch_to_block(ph);
        let [zero, one] = [0u128, 1].map(|v| fb.const_int(TypeId::I64, v));
        let enter = fb.icmp(ICmpPred::Slt, zero, n);
        fb.branch(enter, hdr, exit);

        fb.switch_to_block(hdr);
        let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
        fb.jump(body);

        fb.switch_to_block(body);
        let inv = fb.load(p, TypeId::I64, 8);
        let helper_v = fb.call(ro_callee, &[i], TypeId::I64, None, None).unwrap();
        let step_sum = fb.add(inv, helper_v);
        let next_acc = fb.add(acc, step_sum);
        let next_i = fb.add(i, one);
        let cont = fb.icmp(ICmpPred::Slt, next_i, n);
        fb.add_phi_incoming(i_phi, body, next_i);
        fb.add_phi_incoming(acc_phi, body, next_acc);
        fb.branch(cont, hdr, exit);

        fb.switch_to_block(exit);
        let (_, total) = fb.phi(TypeId::I64, &[(ph, zero), (body, next_acc)]);
        fb.ret(&[total]);
        fb.finish();
    }

    // Pad to 48 functions and >= 2048 instructions so all 6 passes execute in parallel.
    for i in 0..44usize {
        let fid = mb.declare_function(
            format!("pad_six_{i}"),
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        let cold_bb = fb.create_block();
        let ok_bb = fb.create_block();
        fb.switch_to_block(entry);
        let mut acc = fb.param(0);
        let b = fb.param(1);
        for step in 0..16usize {
            let c = fb.const_int(TypeId::I64, ((i * 13) + (step * 5) + 1) as u128);
            let t = fb.add(acc, c);
            acc = fb.binop(Opcode::Xor, InstFlags::NONE, t, b);
        }
        let z = fb.const_int(TypeId::I64, 0);
        let is_bad = fb.icmp(ICmpPred::Eq, b, z);
        fb.branch(is_bad, cold_bb, ok_bb);

        fb.switch_to_block(cold_bb);
        let _ = fb.call(cold_panic, &[], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(ok_bb);
        fb.ret(&[acc]);
        fb.finish();
    }

    let base = mb.finish();
    assert!(base.functions.len() >= 32);
    let total_insts: usize = base.functions.iter().map(|f| f.insts.len()).sum();
    assert!(total_insts >= 2048);

    let build_pipe = |threads: usize| {
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target)
            .with_threads(threads);
        cfg.verify_each = false;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(crate::passes::TailRecPass);
        pipe.add_function_pass(crate::passes::LicmPass);
        pipe.add_function_pass(crate::passes::HeapOptPass);
        pipe.add_function_pass(crate::passes::PrefixScanPass);
        pipe.add_function_pass(crate::passes::ByteReductionsPass);
        pipe.add_function_pass(crate::passes::ScanUnrollPass);
        pipe
    };

    let mut m1 = base.clone();
    let s1 = build_pipe(1).run_module(&mut m1, None).unwrap();
    wz_ir::verify_module(&m1).unwrap();

    let mut m4 = base.clone();
    let s4 = build_pipe(4).run_module(&mut m4, None).unwrap();
    wz_ir::verify_module(&m4).unwrap();

    assert_eq!(s1, s4);
    assert_eq!(m1, m4, "parallel execution of all 6 newly unlocked passes must match 1-thread");

    // Confirm `tail_rec` actually marked `TailCall` in parallel mode.
    let tc = m4.defined_func(tail_caller).unwrap();
    let has_tail_call = (0..tc.blocks.len()).any(|bi| {
        tc.block_insts(wz_ir::BlockId::from_usize(bi))
            .any(|iid| tc.insts[iid.index()].op == Opcode::TailCall)
    });
    assert!(has_tail_call, "parallel TailRecPass must mark TailCall using precomputed func_sigs");
}

#[test]
fn arm64_o3_omits_multiversion_and_trailing_gvn_dirty_gates_clean_functions() {
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let x86 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();

    let arm_pipe = OptPipeline::for_level(OptLevel::Aggressive, arm64);
    let x86_pipe = OptPipeline::for_level(OptLevel::Aggressive, x86);

    let has_multiversion = |pipe: &OptPipeline| {
        pipe.stages.iter().any(|s| match s {
            PipelineStage::Module(p) | PipelineStage::ModuleThenCleanup { pass: p, .. } => {
                p.name() == "multiversion-x86"
            }
            _ => false,
        })
    };
    assert!(
        !has_multiversion(&arm_pipe),
        "ARM64 -O3 pipeline must omit MultiversionX86Pass"
    );
    assert!(
        has_multiversion(&x86_pipe),
        "x86-64 -O3 pipeline must retain MultiversionX86Pass"
    );

    let has_dirty_gated_trailing_gvn = arm_pipe.stages.iter().any(|s| match s {
        PipelineStage::FunctionThenCleanup { pass, cleanup } => {
            pass.name() == "instcombine"
                && cleanup.iter().any(|p| p.name() == "gvn")
        }
        _ => false,
    });
    assert!(
        has_dirty_gated_trailing_gvn,
        "-O3 pipeline must dirty-gate trailing GvnPass behind InstCombinePass"
    );
}

#[test]
fn post_lto_pipeline_skips_early_canon_and_retains_hot_passes() {
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let full = OptPipeline::for_level(OptLevel::Aggressive, arm64);
    let post = OptPipeline::for_post_lto(OptLevel::Aggressive, arm64);

    assert!(
        post.stages.len() < full.stages.len(),
        "post-LTO pipeline must skip duplicate early canonicalization"
    );
    let inline_rounds = post
        .stages
        .iter()
        .filter(|s| matches!(
            s,
            PipelineStage::Module(p) | PipelineStage::ModuleThenCleanup { pass: p, .. }
            if p.name() == "inline"
        ))
        .count();
    assert_eq!(
        inline_rounds, 3,
        "post-LTO -O3 must run post-import inline, conditional post-ConstSpecialize inline, and conditional post-HotFastPathSplit inline"
    );

    let has_switch_lut_cleanup = post.stages.iter().any(|s| match s {
        PipelineStage::ModuleThenCleanup { pass, cleanup, .. } => {
            pass.name() == "switch-lut"
                && cleanup.len() == 2
                && cleanup[0].name() == "cfg-simplify"
                && cleanup[1].name() == "dse-adce"
        }
        _ => false,
    });
    assert!(has_switch_lut_cleanup, "SwitchLutPass must dirty-gate late CfgSimplify+DseAdce");

    let invoke_before_switch_lut = post.stages.windows(2).any(|w| {
        matches!(
            (&w[0], &w[1]),
            (
                PipelineStage::Module(p0),
                PipelineStage::ModuleThenCleanup { pass: p1, .. }
            ) if p0.name() == "invoke-to-call" && p1.name() == "switch-lut"
        )
    });
    assert!(
        invoke_before_switch_lut,
        "post-LTO late pipeline must run InvokeToCallPass immediately before SwitchLutPass"
    );

    for pass_name in ["prefix-scan", "fill-memset", "instcombine"] {
        let has_gvn_cleanup = post.stages.iter().any(|s| match s {
            PipelineStage::FunctionThenCleanup { pass, cleanup } => {
                pass.name() == pass_name && cleanup.iter().any(|p| p.name() == "gvn")
            }
            _ => false,
        });
        assert!(has_gvn_cleanup, "{pass_name} must dirty-gate GvnPass under -O3");
    }
}

#[test]
fn slots_get_a_last_promotion_before_addresses_are_folded() {
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let promotes_before_folding = |level| {
        let post = OptPipeline::for_post_lto(level, arm64);
        post.stages.windows(2).any(|w| {
            matches!(
                (&w[0], &w[1]),
                (
                    PipelineStage::FunctionThenCleanup { pass: p0, cleanup },
                    PipelineStage::FunctionThenCleanup { pass: p1, .. }
                ) if p0.name() == "sroa-mem2reg"
                    && cleanup.iter().any(|p| p.name() == "gvn")
                    && p1.name() == "index-bias"
            )
        })
    };
    assert!(promotes_before_folding(OptLevel::Aggressive));
    assert!(promotes_before_folding(OptLevel::Default));
    assert!(!promotes_before_folding(OptLevel::Less));
}

#[test]
fn materialize_cold_blocks_marks_unlikely_and_panic_blocks_cold() {
    use wz_ir::{ICmpPred, Signature};

    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(arm64);
    let panic_fn = mb.declare_extern(
        "core::panicking::panic",
        Signature::new(Vec::new(), Vec::new(), CallingConv::C),
    );
    let fid = mb.declare_function(
        "hot_and_cold",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (entry, cold_bb, hot_bb);
    {
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        entry = fb.create_block();
        cold_bb = fb.create_block();
        hot_bb = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_bad = fb.icmp(ICmpPred::Eq, x, zero);
        fb.set_branch_weight(entry, 1, 2000);
        fb.branch(is_bad, cold_bb, hot_bb);

        fb.switch_to_block(cold_bb);
        let _ = fb.call(panic_fn, &[], TypeId::VOID, None, None);
        fb.unreachable();

        fb.switch_to_block(hot_bb);
        let one = fb.const_int(TypeId::I64, 1);
        let out = fb.add(x, one);
        fb.ret(&[out]);
        fb.finish();
    }
    let mut m = mb.finish();
    assert!(!m.defined_func(fid).unwrap().blocks[cold_bb.index()].cold);

    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, arm64));
    pipe.add_function_pass(MaterializeColdBlocksPass);
    pipe.run_module(&mut m, None).unwrap();
    wz_ir::verify_module(&m).unwrap();

    let f = m.defined_func(fid).unwrap();
    assert!(!f.blocks[entry.index()].cold, "entry block must remain hot");
    assert!(!f.blocks[hot_bb.index()].cold, "hot path block must remain non-cold");
    assert!(
        f.blocks[cold_bb.index()].cold,
        "cold panic/unlikely block must be materialized onto Block::cold"
    );
}

#[test]
fn inline_threshold_tightens_aggressive_default_and_preserves_hot() {
    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let tm = TargetCostModel::from_target(arm64);
    assert_eq!(tm.inline_threshold(OptLevel::Aggressive, Tier::Default, 650), 75);
    assert_eq!(tm.inline_threshold(OptLevel::Aggressive, Tier::Hot, 650), 340);
    assert_eq!(tm.inline_threshold(OptLevel::Default, Tier::Default, 220), 65);
    assert_eq!(tm.inline_threshold(OptLevel::Default, Tier::Hot, 220), 220);
}

#[test]
fn clean_pass_tracking_skips_redundant_runs_and_invalidates_on_effects_or_mutation() {
    struct CountingPass {
        name: &'static str,
        return_preserved: PreservedAnalyses,
        calls: Arc<Mutex<usize>>,
    }
    impl FunctionPass for CountingPass {
        fn name(&self) -> &'static str {
            self.name
        }
        fn allow_fast_reject(&self) -> bool {
            false
        }
        fn run(
            &self,
            _func: &mut Function,
            _module: Option<&Module>,
            _cfg: &OptPipelineConfig,
            _analyses: &mut FunctionAnalysisCache,
        ) -> Result<PreservedAnalyses, String> {
            *self.calls.lock().unwrap() += 1;
            Ok(self.return_preserved)
        }
    }
    struct InvalidateEffectsModPass;
    impl ModulePass for InvalidateEffectsModPass {
        fn name(&self) -> &'static str {
            "inv-effects"
        }
        fn run(
            &self,
            _module: &mut Module,
            _cfg: &OptPipelineConfig,
            _analyses: &mut AnalysisCache,
            _wfc6: Option<&ContentCache>,
        ) -> Result<PreservedAnalyses, String> {
            // Preserves per-function caches (function untouched) while invalidating EFFECTS.
            Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::FUNC_CACHES_MANAGED))
        }
    }

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        fb.ret(&[p0]);
        fb.finish();
    }
    let mut m = mb.finish();

    let ic_calls = Arc::new(Mutex::new(0usize));
    let dse_calls = Arc::new(Mutex::new(0usize));
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    // 1. Run instcombine (clean) + dse-adce (clean).
    pipe.add_function_pass(CountingPass {
        name: "instcombine",
        return_preserved: PreservedAnalyses::ALL,
        calls: Arc::clone(&ic_calls),
    });
    pipe.add_function_pass(CountingPass {
        name: "dse-adce",
        return_preserved: PreservedAnalyses::ALL,
        calls: Arc::clone(&dse_calls),
    });
    // 2. Repeat both immediately -> BOTH must be skipped!
    pipe.add_function_pass(CountingPass {
        name: "instcombine",
        return_preserved: PreservedAnalyses::ALL,
        calls: Arc::clone(&ic_calls),
    });
    pipe.add_function_pass(CountingPass {
        name: "dse-adce",
        return_preserved: PreservedAnalyses::ALL,
        calls: Arc::clone(&dse_calls),
    });
    // 3. ModulePass invalidates EFFECTS only (function untouched) -> dse-adce re-runs, instcombine stays skipped!
    pipe.add_module_pass(InvalidateEffectsModPass);
    pipe.add_function_pass(CountingPass {
        name: "instcombine",
        return_preserved: PreservedAnalyses::ALL,
        calls: Arc::clone(&ic_calls),
    });
    pipe.add_function_pass(CountingPass {
        name: "dse-adce",
        return_preserved: PreservedAnalyses::ALL,
        calls: Arc::clone(&dse_calls),
    });
    // 4. Another pass mutates the function -> instcombine MUST re-run!
    pipe.add_function_pass(CountingPass {
        name: "reassoc",
        return_preserved: PreservedAnalyses::CFG_ONLY,
        calls: Arc::new(Mutex::new(0)),
    });
    pipe.add_function_pass(CountingPass {
        name: "instcombine",
        return_preserved: PreservedAnalyses::ALL,
        calls: Arc::clone(&ic_calls),
    });

    pipe.run_module(&mut m, None).unwrap();
    assert_eq!(
        *ic_calls.lock().unwrap(),
        2,
        "instcombine should run initially, skip repeats + effects invalidation, and re-run after mutation"
    );
    assert_eq!(
        *dse_calls.lock().unwrap(),
        2,
        "dse-adce should run initially, skip repeat, and re-run after EFFECTS invalidation"
    );
}

#[test]
fn o1_pipelines_split_early_canon_from_late_icf_and_cold_materialize() {
    use wz_ir::{FunctionMeta, ICmpPred, Linkage, Signature};

    let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let stage_names = |pipe: &OptPipeline| -> Vec<&'static str> {
        pipe.stages
            .iter()
            .map(|s| match s {
                PipelineStage::Function(p) | PipelineStage::FunctionThenCleanup { pass: p, .. } => {
                    p.name()
                }
                PipelineStage::Module(p) | PipelineStage::ModuleThenCleanup { pass: p, .. } => {
                    p.name()
                }
            })
            .collect()
    };

    let o0_late = OptPipeline::for_post_lto_late(OptLevel::None, arm64);
    assert!(o0_late.stages.is_empty(), "-O0 post-LTO late must remain empty");

    let early_names = stage_names(&OptPipeline::for_post_lto_early(OptLevel::Less, arm64));
    let late_names = stage_names(&OptPipeline::for_post_lto_late(OptLevel::Less, arm64));
    let full_names = stage_names(&OptPipeline::for_level(OptLevel::Less, arm64));
    let post_names = stage_names(&OptPipeline::for_post_lto(OptLevel::Less, arm64));

    assert!(
        !early_names.contains(&"bisimulation-icf")
            && !early_names.contains(&"materialize-cold-blocks"),
        "-O1 post-LTO early must keep only canonicalization passes: {early_names:?}"
    );
    assert_eq!(
        late_names,
        vec!["bisimulation-icf", "materialize-cold-blocks"],
        "-O1 post-LTO late must run ICF and cold block materialization"
    );
    let mut combined = early_names.clone();
    combined.extend_from_slice(&late_names);
    assert_eq!(full_names, combined, "-O1 for_level must match early + late without duplication");
    assert_eq!(post_names, combined, "-O1 for_post_lto must match early + late without duplication");

    // End-to-end check: `for_post_lto_late(OptLevel::Less)` actually folds duplicate
    // unnamed-addr functions and materializes cold panic blocks at -O1.
    let mut mb = ModuleBuilder::new(arm64);
    let panic_fn = mb.declare_extern(
        "core::panicking::panic",
        Signature::new(Vec::new(), Vec::new(), CallingConv::C),
    );
    let mut build_checked = |name: &str| {
        let mut meta = FunctionMeta::new(arm64.features);
        meta.linkage = Linkage::External;
        meta.address_significant = false;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let entry = fb.create_block();
        let cold_bb = fb.create_block();
        let hot_bb = fb.create_block();
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let is_bad = fb.icmp(ICmpPred::Eq, x, zero);
        fb.set_branch_weight(entry, 1, 2000);
        fb.branch(is_bad, cold_bb, hot_bb);
        fb.switch_to_block(cold_bb);
        let _ = fb.call(panic_fn, &[], TypeId::VOID, None, None);
        fb.unreachable();
        fb.switch_to_block(hot_bb);
        let one = fb.const_int(TypeId::I64, 1);
        let out = fb.add(x, one);
        fb.ret(&[out]);
        fb.finish();
        (fid, cold_bb)
    };
    let (_f1, cold_bb) = build_checked("o1_dup_a");
    let (_f2, _) = build_checked("o1_dup_b");
    let mut m = mb.finish();

    let mut late = OptPipeline::for_post_lto_late(OptLevel::Less, arm64);
    late.config_mut().verify_each = true;
    late.run_module(&mut m, None).unwrap();
    wz_ir::verify_module(&m).unwrap();

    assert_eq!(m.functions.len(), 1, "-O1 late pipeline must fold duplicate functions");
    assert!(m.find_alias_by_name("o1_dup_b").is_some());
    assert!(
        m.functions[0].blocks[cold_bb.index()].cold,
        "-O1 late pipeline must materialize cold panic blocks onto Block::cold"
    );
}
