//! Regression test for GitHub issue #23: combined stack-coloring (`SlotId`) and
//! ICF global (`FuncId`) compaction at `-O3` (`OptLevel::Aggressive`) must leave
//! zero out-of-bounds `SlotId` or `FuncId` references when encoding/decoding WZIR.

use wz_ir::{
    CallingConv, Linkage, ModuleBuilder, TypeId, decode_module, encode_module, verify_module,
};
use wz_opt::OptPipeline;
use wz_target::{OptLevel, TargetSpec};

#[test]
fn issue_23_o3_stack_coloring_and_icf_compaction_roundtrip_wzir_in_bounds() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // Two identical internal helper functions eligible for BisimulationIcfPass folding.
    let helper_a = mb.declare_function("helper_a", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(helper_a);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let c = fb.const_int(TypeId::I64, 7);
        let r = fb.add(x, c);
        fb.ret(&[r]);
        fb.finish();
    }

    let helper_b = mb.declare_function("helper_b", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(helper_b);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let c = fb.const_int(TypeId::I64, 7);
        let r = fb.add(x, c);
        fb.ret(&[r]);
        fb.finish();
    }

    // Caller with non-overlapping stack slots (merged by StackColoringPass) and both
    // live and dead `AddrOfGlobal` references to the ICF-folded helpers.
    let entry_fn = mb.declare_function("caller_entry", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    {
        let mut fb = mb.build_function(entry_fn);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);

        let s0 = fb.create_slot(32, 8);
        let s1 = fb.create_slot(32, 8);
        let s2 = fb.create_slot(32, 8);
        fb.lifetime_start(s0);
        let p0 = fb.addr_of_slot(s0);
        fb.store(p0, x, 8);
        let v0 = fb.load(p0, TypeId::I64, 8);
        fb.lifetime_end(s0);
        // Redundant lifetime_end on s0 exercises detached-record scrubbing.
        fb.lifetime_end(s0);

        fb.lifetime_start(s1);
        let p1 = fb.addr_of_slot(s1);
        fb.store(p1, v0, 8);
        let v1 = fb.load(p1, TypeId::I64, 8);
        fb.lifetime_end(s1);

        fb.lifetime_start(s2);
        let p2 = fb.addr_of_slot(s2);
        fb.store(p2, v1, 8);
        let v2 = fb.load(p2, TypeId::I64, 8);
        fb.lifetime_end(s2);

        // Unused AddrOfGlobal to helper_b becomes detached during DCE/ICF compaction.
        let _dead_ref = fb.addr_of_func(helper_b);
        let a = fb.call(helper_a, &[v2], TypeId::I64, None, None).unwrap();
        let b = fb.call(helper_b, &[a], TypeId::I64, None, None).unwrap();
        fb.ret(&[b]);
        fb.finish();
    }

    let mut module = mb.finish();
    module.defined_func_mut(helper_a).unwrap().meta.linkage = Linkage::Internal;
    module.defined_func_mut(helper_b).unwrap().meta.linkage = Linkage::Internal;
    verify_module(&module).expect("input IR valid");
    OptPipeline::for_level(OptLevel::Aggressive, target)
        .run_module(&mut module, None)
        .expect("-O3 optimization succeeds");
    verify_module(&module).expect("post-O3 IR valid");

    let encoded = encode_module(&module);
    let decoded = decode_module(&encoded).expect("WZIR decode must not hit out-of-bounds FuncId/SlotId");
    verify_module(&decoded).expect("decoded IR valid");
}
