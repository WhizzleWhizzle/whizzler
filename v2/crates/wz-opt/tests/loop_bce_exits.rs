use wz_ir::{
    CallingConv, FunctionMeta, ICmpPred, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId,
    verify_module,
};
use wz_opt::passes::range_inclusive::LoopBceVersionPass;
use wz_opt::{OptLevel, OptPipeline, OptPipelineConfig};

// Like collecting pairs from two slices into a Vec. On a bounds panic, cleanup
// must see the initialized length from the checked loop, even after versioning.
#[test]
fn versioned_loop_keeps_checked_length_on_unwind() {
    check_length(false);
}

#[test]
fn shared_return_rewrites_only_the_normal_phi_edge() {
    check_length(true);
}

fn check_length(shared_return: bool) {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let personality = mb.declare_extern(
        "personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let fail = mb.declare_extern(
        "panic_bounds_check",
        Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust),
    );
    let mut meta = FunctionMeta::new(target.features);
    meta.personality = Some(personality);
    let fid = mb.declare_function_with_meta(
        "collect_pairs",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        ),
        meta,
    );
    let mut fb = mb.build_function(fid);
    let (out, end, left, right) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
    let entry = fb.create_block();
    let header = fb.create_block();
    let first = fb.create_block();
    let second = fb.create_block();
    let latch = fb.create_block();
    let exit = fb.create_block();
    let panic = fb.create_block();
    let never = fb.create_block();
    let unwind = fb.create_block();
    let join = shared_return.then(|| fb.create_block());

    fb.switch_to_block(entry);
    let zero = fb.const_int(TypeId::I64, 0);
    let one = fb.const_int(TypeId::I64, 1);
    fb.jump(header);
    fb.switch_to_block(header);
    let (phi, len) = fb.phi(TypeId::I64, &[(entry, zero)]);
    let more = fb.icmp(ICmpPred::Ult, len, end);
    fb.branch(more, first, exit);
    fb.switch_to_block(first);
    let ok = fb.icmp(ICmpPred::Ult, len, left);
    fb.branch(ok, second, panic);
    fb.switch_to_block(second);
    let ok = fb.icmp(ICmpPred::Ult, len, right);
    fb.branch(ok, latch, panic);
    fb.switch_to_block(latch);
    let next = fb.add(len, one);
    fb.jump(header);
    fb.add_phi_incoming(phi, latch, next);

    fb.switch_to_block(exit);
    if let Some(join) = join {
        fb.jump(join);
    } else {
        fb.ret(&[len]);
    }
    fb.switch_to_block(panic);
    fb.set_block_cold(panic, true);
    fb.invoke(fail, &[len], TypeId::VOID, never, unwind, None, None);
    fb.switch_to_block(never);
    fb.unreachable();
    fb.switch_to_block(unwind);
    let (_, exception) = fb.landingpad(TypeId::PTR, personality, true, vec![]);
    let save = fb.store(out, len, 8);
    if let Some(join) = join {
        fb.jump(join);
        fb.switch_to_block(join);
        let (_, result) = fb.phi(TypeId::I64, &[(exit, len), (unwind, len)]);
        fb.ret(&[result]);
    } else {
        fb.resume(exception);
    }
    fb.finish();

    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_function_pass(LoopBceVersionPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();
    let f = module.defined_func(fid).unwrap();
    let merge = &f.insts[f.blocks[exit.index()].first_inst.index()];
    assert_eq!(
        merge.op,
        Opcode::Phi,
        "normal exit must merge both versions"
    );
    assert_eq!(f.phi_incomings(merge).len(), 2);
    assert_eq!(f.inst_raw_operands(&f.insts[save.index()])[1], len.raw());
    if let Some(join) = join {
        let result = &f.insts[f.blocks[join.index()].first_inst.index()];
        assert_eq!(
            f.phi_incomings(result),
            [(exit, merge.result), (unwind, len)]
        );
    }
}
