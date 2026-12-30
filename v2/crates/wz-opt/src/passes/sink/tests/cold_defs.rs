use super::*;

#[test]
fn sink_cold_defs_sinks_conditional_branch_addr_but_keeps_loop_spine_hoisted() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let hot_data = mb.add_data("HOT_TBL", 1, DataSection::Rodata, vec![1, 2, 3, 4]);
    let cold_data = mb.add_data("COLD_LIT", 1, DataSection::Rodata, vec![9, 9]);
    let fid = mb.declare_function(
        "loop_with_cold_arm",
        vec![TypeId::I64],
        vec![TypeId::I8],
        CallingConv::Rust,
    );
    let (bb0, bb_loop, bb_cold, bb_latch, bb_exit);
    {
        let mut fb = mb.build_function(fid);
        let n = fb.param(0);
        [bb0, bb_loop, bb_cold, bb_latch, bb_exit] = std::array::from_fn(|_| fb.create_block());

        fb.switch_to_block(bb0);
        let [p_hot, p_cold] = [hot_data, cold_data].map(|d| fb.addr_of_data(d));
        let [zero, one, mask3] = [0u128, 1, 3].map(|v| fb.const_int(TypeId::I64, v));
        let two = fb.const_int(TypeId::I8, 2);
        fb.jump(bb_loop);

        fb.switch_to_block(bb_loop);
        let (i_phi_inst, i_phi) = fb.phi(TypeId::I64, &[(bb0, zero)]);
        let idx = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, i_phi, mask3);
        let elem_ptr = fb.ptr_offset(p_hot, idx);
        let v = fb.load(elem_ptr, TypeId::I8, 1);
        let is_cold = fb.icmp(ICmpPred::Eq, v, two);
        fb.branch(is_cold, bb_cold, bb_latch);

        fb.switch_to_block(bb_cold);
        let cv = fb.load(p_cold, TypeId::I8, 1);
        fb.ret(&[cv]);

        fb.switch_to_block(bb_latch);
        let next_i = fb.add(i_phi, one);
        let cont = fb.icmp(ICmpPred::Ult, next_i, n);
        fb.branch(cont, bb_loop, bb_exit);

        fb.switch_to_block(bb_exit);
        fb.ret(&[v]);

        fb.add_phi_incoming(i_phi_inst, bb_latch, next_i);
        fb.finish();
    }

    let mut module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut analyses = FunctionAnalysisCache::default();
    SinkColdDefsPass
        .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut analyses)
        .expect("SinkColdDefsPass must succeed");
    verify_module(&module).expect("module after SinkColdDefsPass must verify");

    let f = module.defined_func(fid).unwrap();
    let bb0_globals: Vec<u32> = f
        .block_insts(bb0)
        .filter_map(|iid| {
            let inst = f.insts[iid.index()];
            (inst.op == Opcode::AddrOfGlobal).then(|| f.inst_raw_operands(&inst)[0])
        })
        .collect();
    let cold_globals: Vec<u32> = f
        .block_insts(bb_cold)
        .filter_map(|iid| {
            let inst = f.insts[iid.index()];
            (inst.op == Opcode::AddrOfGlobal).then(|| f.inst_raw_operands(&inst)[0])
        })
        .collect();
    assert_eq!(bb0_globals, vec![hot_data.raw()], "hot loop-spine global must remain hoisted in bb0");
    assert_eq!(cold_globals, vec![cold_data.raw()], "cold branch global must sink into bb_cold");
}
