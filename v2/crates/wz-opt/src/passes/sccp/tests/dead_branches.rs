use super::*;

#[test]
fn sccp_folds_dead_branch_phi_and_switch() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let fid = mb.declare_function("sccp_const", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb_t = fb.create_block();
        let bb_f = fb.create_block();
        let bb_m = fb.create_block();
        let bb_s0 = fb.create_block();
        let bb_s1 = fb.create_block();
        let bb_end = fb.create_block();

        fb.switch_to_block(bb0);
        let a = fb.const_int(TypeId::I64, 12);
        let b = fb.const_int(TypeId::I64, 30);
        let sum = fb.add(a, b);
        let c42 = fb.const_int(TypeId::I64, 42);
        let cond = fb.icmp(ICmpPred::Eq, sum, c42);
        fb.set_branch_weight(bb0, 99, 1);
        fb.branch(cond, bb_t, bb_f);

        fb.switch_to_block(bb_t);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(bb_m);

        fb.switch_to_block(bb_f);
        let nine = fb.const_int(TypeId::I64, 9);
        fb.jump(bb_m);

        fb.switch_to_block(bb_m);
        let (_, key) = fb.phi(TypeId::I64, &[(bb_t, one), (bb_f, nine)]);
        fb.switch(key, bb_s0, vec![(1, bb_s1)]);

        fb.switch_to_block(bb_s0);
        let bad = fb.const_int(TypeId::I64, 999);
        fb.jump(bb_end);

        fb.switch_to_block(bb_s1);
        let good = fb.const_int(TypeId::I64, 777);
        fb.jump(bb_end);

        fb.switch_to_block(bb_end);
        let (_, res) = fb.phi(TypeId::I64, &[(bb_s0, bad), (bb_s1, good)]);
        fb.ret(&[res]);
        fb.finish();
    }
    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &SccpPass,
        fid,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("diff_check_pass must pass");

    let f = after.defined_func(fid).unwrap();
    assert_eq!(f.insts[f.blocks[0].last_inst.index()].op, Opcode::Jump);
    assert!(f.branch_weights.is_empty(), "folded branch weights must be scrubbed");
    assert_eq!(f.insts[f.blocks[3].last_inst.index()].op, Opcode::Jump);
}
