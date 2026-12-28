use wz_ir::{
    CallingConv, FunctionMeta, ICmpPred, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId,
    verify_module,
};
use wz_opt::passes::{CfgSimplifyPass, GvnPass, TinyConstLoopUnrollPass};
use wz_opt::{OptLevel, OptPipeline, OptPipelineConfig};

fn pipeline(target: TargetSpec) -> OptPipeline {
    OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target))
}

#[test]
fn load_pre_materializes_the_merge_address_on_the_missing_edge() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "partial_load",
        vec![TypeId::PTR, TypeId::I1, TypeId::I1],
        vec![TypeId::I8],
        CallingConv::Rust,
    );
    let mut fb = mb.build_function(fid);
    let (base, take, side) = (fb.param(0), fb.param(1), fb.param(2));
    let entry = fb.create_block();
    let read = fb.create_block();
    let left = fb.create_block();
    let right = fb.create_block();
    let missing = fb.create_block();
    let merge = fb.create_block();
    fb.switch_to_block(entry);
    let offset = fb.const_int(TypeId::I64, 32);
    fb.branch(take, read, missing);
    fb.switch_to_block(read);
    let ptr = fb.ptr_offset(base, offset);
    fb.load(ptr, TypeId::I8, 1);
    fb.branch(side, left, right);
    for block in [left, right, missing] {
        fb.switch_to_block(block);
        fb.jump(merge);
    }
    fb.switch_to_block(merge);
    let local = fb.ptr_offset(base, offset);
    let value = fb.load(local, TypeId::I8, 1);
    fb.ret(&[value]);
    fb.finish();
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let mut pipe = pipeline(target);
    pipe.add_function_pass(GvnPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();
    let f = module.defined_func(fid).unwrap();
    let loads = |bb| {
        f.block_insts(bb)
            .filter(|id| f.insts[id.index()].op == Opcode::Load)
            .count()
    };
    assert_eq!(loads(missing), 1);
    assert_eq!(loads(merge), 0);
}

#[test]
fn sparse_switch_exit_cannot_bypass_a_live_header_value() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "switch_live_out",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut fb = mb.build_function(fid);
    let (key, limit) = (fb.param(0), fb.param(1));
    let entry = fb.create_block();
    let header = fb.create_block();
    let body = fb.create_block();
    let other = fb.create_block();
    let latch = fb.create_block();
    let exit = fb.create_block();
    fb.switch_to_block(entry);
    let zero = fb.const_int(TypeId::I64, 0);
    let one = fb.const_int(TypeId::I64, 1);
    fb.jump(header);
    fb.switch_to_block(header);
    let (phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
    fb.switch(key, body, vec![(1, other), (6, exit), (7, exit)]);
    fb.switch_to_block(body);
    let stop = fb.icmp(ICmpPred::Eq, i, limit);
    fb.branch(stop, exit, latch);
    fb.switch_to_block(other);
    let stop = fb.icmp(ICmpPred::Uge, i, limit);
    fb.branch(stop, exit, latch);
    fb.switch_to_block(latch);
    let next = fb.add(i, one);
    fb.jump(header);
    fb.add_phi_incoming(phi, latch, next);
    fb.switch_to_block(exit);
    fb.ret(&[i]);
    fb.finish();
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let mut pipe = pipeline(target);
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();
}

#[test]
fn unrolled_panic_edges_supply_the_cleanup_phi() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let personality = mb.declare_extern(
        "personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let panic = mb.declare_extern(
        "panic",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
    );
    let mut meta = FunctionMeta::new(target.features);
    meta.personality = Some(personality);
    let fid = mb.declare_function_with_meta(
        "guarded_pair",
        Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        meta,
    );
    let mut fb = mb.build_function(fid);
    let (base, out) = (fb.param(0), fb.param(1));
    let entry = fb.create_block();
    let header = fb.create_block();
    let body = fb.create_block();
    let latch = fb.create_block();
    let exit = fb.create_block();
    let fail = fb.create_block();
    let never = fb.create_block();
    let unwind = fb.create_block();
    fb.switch_to_block(entry);
    let one = fb.const_int(TypeId::I64, 1);
    let two = fb.const_int(TypeId::I64, 2);
    let end = fb.ptr_offset(base, two);
    fb.jump(header);
    fb.switch_to_block(header);
    let (phi, cursor) = fb.phi(TypeId::PTR, &[(entry, base)]);
    let done = fb.icmp(ICmpPred::Eq, cursor, end);
    fb.branch(done, exit, body);
    fb.switch_to_block(body);
    let ok = fb.load(cursor, TypeId::I1, 1);
    fb.branch(ok, latch, fail);
    fb.switch_to_block(latch);
    let next = fb.ptr_offset(cursor, one);
    fb.jump(header);
    fb.add_phi_incoming(phi, latch, next);
    fb.switch_to_block(exit);
    fb.ret(&[]);
    fb.switch_to_block(fail);
    fb.set_block_cold(fail, true);
    let saved = fb.ptr_offset(cursor, one);
    fb.invoke(panic, &[cursor], TypeId::VOID, never, unwind, None, None);
    fb.switch_to_block(never);
    fb.unreachable();
    fb.switch_to_block(unwind);
    let (cleanup, value) = fb.phi(TypeId::PTR, &[(fail, saved)]);
    let (_, exception) = fb.landingpad(TypeId::PTR, personality, true, vec![]);
    fb.store(out, value, 8);
    fb.resume(exception);
    fb.finish();
    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let mut pipe = pipeline(target);
    pipe.add_function_pass(TinyConstLoopUnrollPass);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();
    let f = module.defined_func(fid).unwrap();
    assert_eq!(f.phi_incomings(&f.insts[cleanup.index()]), [(fail, saved)]);
    let merged = &f.insts[f.blocks[fail.index()].first_inst.index()];
    assert_eq!(merged.op, Opcode::Phi);
    let inputs = f.phi_incomings(merged);
    assert_eq!(inputs.len(), 3, "original edge and both unrolled copies");
    assert_eq!(inputs[0], (body, cursor));
    assert_eq!(inputs[1].1, base);
    let def = f.value_meta(inputs[2].1).unwrap().def as usize;
    assert_eq!(f.insts[def].op, Opcode::PtrOffset);
    assert_eq!(f.inst_links[def].block, inputs[2].0);
    let invoke = &f.insts[f.blocks[fail.index()].last_inst.index()];
    assert_eq!(
        f.inst_raw_operands(invoke),
        [never.raw(), unwind.raw(), merged.result.raw()]
    );
}
