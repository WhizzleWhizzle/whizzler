use super::*;
use crate::pipeline::OptPipeline;
use wz_ir::{CallingConv, FunctionMeta, ModuleBuilder, Signature, verify_module};
use wz_target::TargetSpec;

#[test]
fn preserves_cold_invoke_destinations_and_remaps_each_argument() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (cold, shared_phi, divisor, count, expected) in [
        (true, false, true, 9, 9),
        (false, false, true, 9, 1),
        (true, true, true, 9, 1),
        (true, false, false, 9, 1),
        (true, false, true, 17, 1),
    ] {
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let fail = mb.declare_extern(
            "fail",
            Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust),
        );
        let mut meta = FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let fid = mb.declare_function_with_meta(
            "iterate",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let limit = fb.param(0);
        let entry = fb.create_block();
        let header = fb.create_block();
        let body = fb.create_block();
        let latch = fb.create_block();
        let exit = fb.create_block();
        let panic = fb.create_block();
        let never = fb.create_block();
        let unwind = fb.create_block();
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let three = fb.const_int(TypeId::I64, 3);
        let end = fb.const_int(TypeId::I64, count);
        fb.jump(header);
        fb.switch_to_block(header);
        let (phi, iv) = fb.phi(TypeId::I64, &[]);
        let go = fb.icmp(ICmpPred::Slt, iv, end);
        fb.branch(go, body, exit);
        fb.switch_to_block(body);
        let index = if divisor {
            fb.binop(Opcode::SDiv, InstFlags::NONE, iv, three)
        } else {
            iv
        };
        let ok = fb.icmp(ICmpPred::Ult, index, limit);
        fb.branch(ok, latch, panic);
        fb.switch_to_block(latch);
        let step = fb.add(iv, one);
        fb.jump(header);
        fb.add_phi_incoming(phi, entry, zero);
        fb.add_phi_incoming(phi, latch, step);
        fb.switch_to_block(exit);
        fb.ret(&[iv]);
        fb.switch_to_block(panic);
        fb.set_block_cold(panic, cold);
        fb.invoke(fail, &[iv], TypeId::VOID, never, unwind, None, None);
        fb.switch_to_block(never);
        if shared_phi {
            fb.phi(TypeId::I64, &[(panic, iv)]);
        }
        fb.unreachable();
        fb.switch_to_block(unwind);
        let (_, lp) = fb.landingpad(TypeId::PTR, pers, true, vec![]);
        fb.resume(lp);
        fb.finish();
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SmallConstLoopUnrollPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let mut args = vec![];
        for &bb in CfgInfo::compute(f).rpo() {
            for iid in f.block_insts(bb) {
                let inst = &f.insts[iid.index()];
                if inst.op == Opcode::Invoke {
                    let ops = f.inst_raw_operands(inst);
                    assert_eq!(&ops[..2], &[never.raw(), unwind.raw()]);
                    args.push(const_int_of(f, ValueId::new(ops[2])).map(|v| v.0));
                }
            }
        }
        assert_eq!(
            args.len(),
            expected,
            "{cold} {shared_phi} {divisor} {count}"
        );
        if expected > 1 {
            args.sort();
            assert_eq!(args, (0..count).map(Some).collect::<Vec<_>>());
        }
    }
}

#[test]
fn only_a_single_direct_body_recursion_is_eligible() {
    use crate::fuzz::diff_check_pass;
    use wz_ir::{InterpConfig, InterpValue};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (header_call, repeat) in [(false, false), (true, false), (false, true)] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "descend",
            vec![TypeId::I64; 2],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (depth, seed) = (b.param(0), b.param(1));
        let entry = b.create_block();
        let leaf = b.create_block();
        let pre = b.create_block();
        let header = b.create_block();
        let body = b.create_block();
        let exit = b.create_block();
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let n = b.const_int(TypeId::I64, 3);
        let done = b.icmp(ICmpPred::Eq, depth, zero);
        b.branch(done, leaf, pre);
        b.switch_to_block(leaf);
        b.ret(&[seed]);
        b.switch_to_block(pre);
        let child = b.binop(Opcode::Sub, InstFlags::NONE, depth, one);
        b.jump(header);
        b.switch_to_block(header);
        let (id, iv) = b.phi(TypeId::I64, &[]);
        let (acc_id, acc) = b.phi(TypeId::I64, &[]);
        if header_call {
            b.call(fid, &[child, iv], TypeId::I64, None, None);
        }
        let cond = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(cond, body, exit);
        b.switch_to_block(body);
        let ret = if header_call {
            iv
        } else {
            b.call(fid, &[child, iv], TypeId::I64, None, None).unwrap()
        };
        if repeat {
            b.call(fid, &[child, seed], TypeId::I64, None, None);
        }
        let total = b.add(ret, acc);
        let next = b.add(iv, one);
        b.jump(header);
        b.add_phi_incoming(id, pre, zero);
        b.add_phi_incoming(id, body, next);
        b.add_phi_incoming(acc_id, pre, seed);
        b.add_phi_incoming(acc_id, body, total);
        b.switch_to_block(exit);
        b.ret(&[acc]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        let after = diff_check_pass(
            &m,
            &SmallConstLoopUnrollPass,
            fid,
            &[InterpValue::i64(3), InterpValue::i64(19)],
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(fid).unwrap();
        let graph = CfgInfo::compute(f);
        let calls = graph
            .rpo()
            .iter()
            .flat_map(|&bb| f.block_insts(bb))
            .filter(|id| f.insts[id.index()].op == Opcode::Call)
            .count();
        assert_eq!(
            calls,
            if repeat {
                2
            } else if header_call {
                1
            } else {
                3
            }
        );
    }
}

#[test]
fn nested_unroll_keeps_dead_inner_edge_only_on_original_exit() {
    use crate::fuzz::diff_check_pass;
    use wz_ir::InterpConfig;

    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let ty = TypeId::I64;
    let fid = mb.declare_function("nested", vec![], vec![ty], CallingConv::C);
    let mut b = mb.build_function(fid);
    let [entry, outer, inner, latch, exit] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(entry);
    let zero = b.const_int(ty, 0);
    let one = b.const_int(ty, 1);
    let two = b.const_int(ty, 2);
    let nine = b.const_int(ty, 9);
    b.jump(outer);

    b.switch_to_block(outer);
    let (i_phi, i) = b.phi(ty, &[(entry, zero)]);
    let (sum_phi, sum) = b.phi(ty, &[(entry, zero)]);
    b.jump(inner);

    b.switch_to_block(inner);
    let (j_phi, j) = b.phi(ty, &[(outer, zero)]);
    let next_j = b.add(j, one);
    b.add_phi_incoming(j_phi, inner, next_j);
    let more = b.icmp(ICmpPred::Ult, next_j, two);
    b.branch(more, inner, latch);

    b.switch_to_block(latch);
    let (exit_phi, last_j) = b.phi(ty, &[(inner, j)]);
    // Nine trips require the division exception, available only after inner unrolling.
    let half = b.binop(Opcode::UDiv, InstFlags::NONE, i, two);
    let term = b.add(half, last_j);
    let total = b.add(sum, term);
    let next_i = b.add(i, one);
    b.add_phi_incoming(i_phi, latch, next_i);
    b.add_phi_incoming(sum_phi, latch, total);
    let more = b.icmp(ICmpPred::Ult, next_i, nine);
    b.branch(more, outer, exit);
    b.switch_to_block(exit);
    b.ret(&[total]);
    b.finish();

    let before = mb.finish();
    verify_module(&before).unwrap();
    let after = diff_check_pass(
        &before,
        &SmallConstLoopUnrollPass,
        fid,
        &[],
        OptPipelineConfig::for_level(OptLevel::Aggressive, target),
        InterpConfig::default(),
    )
    .unwrap();
    let f = after.defined_func(fid).unwrap();
    let cfg = CfgInfo::compute(f);
    assert!(!cfg_has_rpo_back_edge(&cfg));
    let original = f.phi_incomings(&f.insts[exit_phi.index()]);
    assert_eq!(original.len(), 2);
    assert!(original.contains(&(inner, j)));

    let mut clones = 0;
    for &bb in cfg.rpo() {
        for id in f.block_insts(bb) {
            let inst = &f.insts[id.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let incoming = f.phi_incomings(inst);
            assert_eq!(incoming.len(), 1);
            assert_eq!(cfg.preds(bb), &[incoming[0].0]);
            assert_eq!(const_int_of(f, incoming[0].1), Some((1, 64)));
            clones += 1;
        }
    }
    assert_eq!(clones, 9);
}

#[test]
fn recursive_break_preserves_each_incoming_value() {
    use crate::fuzz::diff_check_pass;
    use wz_ir::{InterpConfig, InterpValue};
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for stop in [0, 1, 2, 9] {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "descend",
            vec![TypeId::I64; 2],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (depth, seed) = (b.param(0), b.param(1));
        let entry = b.create_block();
        let leaf = b.create_block();
        let pre = b.create_block();
        let header = b.create_block();
        let body = b.create_block();
        let back = b.create_block();
        let quit = b.create_block();
        let normal = b.create_block();
        let exit = b.create_block();
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let n = b.const_int(TypeId::I64, 3);
        let limit = b.const_int(TypeId::I64, stop);
        let done = b.icmp(ICmpPred::Eq, depth, zero);
        b.branch(done, leaf, pre);
        b.switch_to_block(leaf);
        b.ret(&[seed]);
        b.switch_to_block(pre);
        let child = b.binop(Opcode::Sub, InstFlags::NONE, depth, one);
        b.jump(header);
        b.switch_to_block(header);
        let (id, iv) = b.phi(TypeId::I64, &[]);
        let (acc_id, acc) = b.phi(TypeId::I64, &[]);
        let cond = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(cond, body, normal);
        b.switch_to_block(body);
        let ret = b.call(fid, &[child, iv], TypeId::I64, None, None).unwrap();
        let total = b.add(ret, acc);
        let early = b.icmp(ICmpPred::Eq, iv, limit);
        b.branch(early, quit, back);
        b.switch_to_block(quit);
        b.jump(exit);
        b.switch_to_block(back);
        let next = b.add(iv, one);
        b.jump(header);
        b.add_phi_incoming(id, pre, zero);
        b.add_phi_incoming(id, back, next);
        b.add_phi_incoming(acc_id, pre, seed);
        b.add_phi_incoming(acc_id, back, total);
        b.switch_to_block(normal);
        b.jump(exit);
        b.switch_to_block(exit);
        let (_, v) = b.phi(TypeId::I64, &[(normal, acc), (quit, total)]);
        b.ret(&[v]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        let after = diff_check_pass(
            &m,
            &SmallConstLoopUnrollPass,
            fid,
            &[InterpValue::i64(3), InterpValue::i64(19)],
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(fid).unwrap();
        let graph = CfgInfo::compute(f);
        let calls = graph
            .rpo()
            .iter()
            .flat_map(|&bb| f.block_insts(bb))
            .filter(|id| f.insts[id.index()].op == Opcode::Call)
            .count();
        assert_eq!(calls, 3);
    }
}
