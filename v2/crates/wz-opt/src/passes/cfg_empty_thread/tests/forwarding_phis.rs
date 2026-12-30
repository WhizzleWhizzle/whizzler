use super::*;

#[test]
fn forwarding_phi_blocks_expose_a_constant_tag_to_the_compare_behind_them() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let read = mb.declare_extern(
        "read_payload",
        wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let fid = mb.declare_function(
        "tag_behind_forwarding_block",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let (raw, other) = (fb.param(0), fb.param(1));
        let entry = fb.create_block();
        let split = fb.create_block();
        let table = fb.create_block();
        let string = fb.create_block();
        let float = fb.create_block();
        let forward = fb.create_block();
        let merge = fb.create_block();
        let is_table = fb.create_block();
        let is_other = fb.create_block();

        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let two = fb.const_int(TypeId::I64, 2);
        let five = fb.const_int(TypeId::I64, 5);
        let is_float = fb.icmp(ICmpPred::Eq, raw, zero);
        fb.branch(is_float, float, split);

        fb.switch_to_block(split);
        let picks_table = fb.icmp(ICmpPred::Eq, raw, one);
        fb.branch(picks_table, table, string);

        fb.switch_to_block(table);
        let table_payload = fb.call(read, &[other], TypeId::I64, None, None).unwrap();
        fb.jump(forward);
        fb.switch_to_block(string);
        let string_payload = fb.call(read, &[other], TypeId::I64, None, None).unwrap();
        fb.jump(forward);
        fb.switch_to_block(float);
        let float_payload = fb.call(read, &[other], TypeId::I64, None, None).unwrap();
        fb.jump(merge);

        fb.switch_to_block(forward);
        let (_, tag) = fb.phi(TypeId::I64, &[(table, five), (string, two)]);
        let (_, payload) =
            fb.phi(TypeId::I64, &[(table, table_payload), (string, string_payload)]);
        fb.jump(merge);

        fb.switch_to_block(merge);
        let (_, merged_tag) = fb.phi(TypeId::I64, &[(forward, tag), (float, two)]);
        let (_, merged) = fb.phi(TypeId::I64, &[(forward, payload), (float, float_payload)]);
        let matches = fb.icmp(ICmpPred::Eq, merged_tag, five);
        fb.branch(matches, is_table, is_other);

        fb.switch_to_block(is_table);
        fb.ret(&[merged]);
        fb.switch_to_block(is_other);
        let negated = fb.binop(Opcode::Sub, InstFlags::NONE, zero, merged);
        fb.ret(&[negated]);
    }
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = FunctionAnalysisCache::default();
    CfgSimplifyPass
        .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut cache)
        .unwrap();
    verify_module(&module).unwrap();

    let func = module.defined_func(fid).unwrap();
    let reachable = crate::analysis::CfgInfo::compute(func);
    let tag_compares = reachable
        .rpo()
        .iter()
        .flat_map(|&bb| func.block_insts(bb))
        .filter(|iid| func.insts[iid.index()].op == Opcode::ICmp)
        .count();
    let dump = wz_ir::print::print_function(&module, func);
    assert!(tag_compares <= 2, "the tag compare must thread away:\n{dump}");
}

#[test]
fn threads_shared_empty_switch_trampolines_and_collapses_f64_classify() {
    // Exact CFG shape of `serde_json::Serializer::serialize_f64` after mem2reg:
    // bb1 splits on mant == 0 -> (bb2, bb3); bb2 tests exp == 0x7ff0 -> (bb4->bb6, bb5);
    // bb3 and bb5 are switches sharing multi-pred empty trampolines bb7(->bb12) & bb8(->bb6),
    // plus single-pred empty trampolines bb9(->bb12) & bb11(->bb12).
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "serialize_f64_classify_shape",
        vec![TypeId::F64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let f = fb.param(0);
        let bb1 = fb.create_block();
        let bb2 = fb.create_block();
        let bb3 = fb.create_block();
        let bb4 = fb.create_block();
        let bb5 = fb.create_block();
        let bb6 = fb.create_block();
        let bb7 = fb.create_block();
        let bb8 = fb.create_block();
        let bb9 = fb.create_block();
        let bb11 = fb.create_block();
        let bb12 = fb.create_block();

        fb.switch_to_block(bb1);
        let bits = fb.cast(Opcode::Bitcast, f, TypeId::I64);
        let man_m = fb.const_int(TypeId::I64, 0x000f_ffff_ffff_ffff);
        let exp_m = fb.const_int(TypeId::I64, 0x7ff0_0000_0000_0000);
        let zero = fb.const_int(TypeId::I64, 0);
        let mant = fb.binop(Opcode::And, InstFlags::NONE, bits, man_m);
        let exp = fb.binop(Opcode::And, InstFlags::NONE, bits, exp_m);
        let mant_z = fb.icmp(ICmpPred::Eq, mant, zero);
        fb.branch(mant_z, bb2, bb3);

        fb.switch_to_block(bb2);
        let is_inf = fb.icmp(ICmpPred::Eq, exp, exp_m);
        fb.branch(is_inf, bb4, bb5);

        fb.switch_to_block(bb3);
        fb.switch(exp, bb7, vec![(0x7ff0_0000_0000_0000, bb8), (0, bb11)]);

        fb.switch_to_block(bb4);
        fb.jump(bb6);

        fb.switch_to_block(bb5);
        fb.switch(exp, bb7, vec![(0x7ff0_0000_0000_0000, bb8), (0, bb9)]);

        fb.switch_to_block(bb7);
        fb.jump(bb12);

        fb.switch_to_block(bb8);
        fb.jump(bb6);

        fb.switch_to_block(bb9);
        fb.jump(bb12);

        fb.switch_to_block(bb11);
        fb.jump(bb12);

        fb.switch_to_block(bb6);
        let r0 = fb.const_int(TypeId::I64, 0);
        fb.ret(&[r0]);

        fb.switch_to_block(bb12);
        let r1 = fb.const_int(TypeId::I64, 1);
        fb.ret(&[r1]);
    }
    let mut m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = FunctionAnalysisCache::new();
    let mut func = m.defined_func(fid).unwrap().clone();
    CfgSimplifyPass
        .run(&mut func, Some(&m), &cfg, &mut cache)
        .unwrap();
    *m.defined_func_mut(fid).unwrap() = func;
    verify_module(&m).unwrap();

    let f = m.defined_func(fid).unwrap();
    let branch_or_switch_count = (0..f.blocks.len())
        .filter(|&bi| {
            let last = f.blocks[bi].last_inst;
            last.is_valid()
                && matches!(f.insts[last.index()].op, Opcode::Branch | Opcode::Switch)
        })
        .count();
    assert_eq!(
        branch_or_switch_count, 1,
        "entire f64::classify diamond must collapse into a single is_finite branch"
    );
}
