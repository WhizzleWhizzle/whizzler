use super::*;

#[test]
fn a_constant_shared_with_later_blocks_does_not_stop_a_known_branch_from_being_skipped() {
    for escaping_sum in [false, true] {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "ask_again",
            vec![TypeId::I1, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let [entry, first, merge, yes, no] = std::array::from_fn(|_| fb.create_block());
            let (cond, x) = (fb.param(0), fb.param(1));
            fb.switch_to_block(entry);
            fb.branch(cond, first, merge);
            fb.switch_to_block(first);
            let slot = fb.create_slot(8, 8);
            let local = fb.addr_of_slot(slot);
            fb.store(local, x, 8);
            fb.jump(merge);
            fb.switch_to_block(merge);
            let mask = fb.const_int(TypeId::I64, 0xffff);
            let sum = fb.add(x, mask);
            fb.branch(cond, yes, no);
            fb.switch_to_block(yes);
            let r = fb.sub(x, mask);
            fb.ret(&[r]);
            fb.switch_to_block(no);
            let r = fb.mul(if escaping_sum { sum } else { x }, mask);
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        for cond_bit in [0u128, 1] {
            let after = diff_check_pass(
                &module,
                &CfgSimplifyPass,
                fid,
                &[InterpValue::int(cond_bit, 1), InterpValue::int(50, 64)],
                OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host()),
                InterpConfig::default(),
            )
            .expect("diff_check_pass must pass");
            let f = after.defined_func(fid).unwrap();
            let branches = (0..f.blocks.len())
                .flat_map(|bb| f.block_insts(BlockId::from_usize(bb)))
                .filter(|iid| f.insts[iid.index()].op == Opcode::Branch)
                .count();
            assert!(escaping_sum || branches == 1, "the second test repeats the first");
        }
    }
}

#[test]
fn cfg_simplify_preserves_invoke_landingpad_and_collapses_normal_chain() {
    let mut mb = ModuleBuilder::new(TargetSpec::host());
    let pers = mb.declare_extern(
        "__gxx_personality_v0",
        wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let callee = mb.declare_function("leaf", vec![], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut fb = mb.build_function(callee);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let c = fb.const_int(TypeId::I64, 42);
        fb.ret(&[c]);
        fb.finish();
    }

    let mut meta = wz_ir::FunctionMeta::new(TargetSpec::host().features);
    meta.personality = Some(pers);
    let fid = mb.declare_function_with_meta(
        "eh_caller",
        wz_ir::Signature::new(vec![], vec![TypeId::I64], CallingConv::Rust),
        meta,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb_norm = fb.create_block();
        let bb_next = fb.create_block();
        let bb_lpad = fb.create_block();

        fb.switch_to_block(bb0);
        let (_, inv_val) = fb.invoke(callee, &[], TypeId::I64, bb_norm, bb_lpad, None, None);
        let inv_val = inv_val.unwrap();

        fb.switch_to_block(bb_norm);
        fb.jump(bb_next);

        fb.switch_to_block(bb_next);
        let one = fb.const_int(TypeId::I64, 1);
        let res = fb.add(inv_val, one);
        fb.ret(&[res]);

        fb.switch_to_block(bb_lpad);
        let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, exn) = fb.landingpad(lpad_ty, pers, true, vec![]);
        fb.resume(exn);
        fb.finish();
    }
    let module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
    let after = diff_check_pass(
        &module,
        &CfgSimplifyPass,
        fid,
        &[],
        cfg,
        InterpConfig::default(),
    )
    .expect("EH invoke + landingpad must remain valid after CFG simplification");

    let f = after.defined_func(fid).unwrap();
    assert_eq!(
        f.blocks.len(),
        3,
        "bb_norm -> bb_next merges while bb0 (invoke) and bb_lpad (landingpad) remain intact"
    );
}
