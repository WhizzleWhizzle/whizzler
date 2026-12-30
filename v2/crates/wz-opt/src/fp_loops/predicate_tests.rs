use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::{OptLevel, TargetSpec};

#[test]
fn conditional_increment_preserves_signed_boundaries_and_effects() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for effect in [false, true] {
        let ty = TypeId::I64;
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("interval", vec![ty, ty], vec![ty], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let [pre, head, up, down, accept, reject, latch, exit] =
            std::array::from_fn(|_| b.create_block());
        let (x, y) = (b.param(0), b.param(1));
        let slot = b.create_slot(8, 8);
        b.switch_to_block(pre);
        let addr = b.addr_of_slot(slot);
        let zero = b.const_int(ty, 0);
        let one = b.const_int(ty, 1);
        let stop = b.const_int(ty, 18);
        b.jump(head);
        b.switch_to_block(head);
        let (step, i) = b.phi(ty, &[(pre, zero)]);
        let (count, n) = b.phi(ty, &[(pre, zero)]);
        let next = b.add(i, one);
        let asc = b.icmp(ICmpPred::Slt, x, y);
        b.branch(asc, up, down);
        b.switch_to_block(up);
        let above = b.icmp(ICmpPred::Sgt, i, x);
        b.branch(above, accept, reject);
        b.switch_to_block(down);
        let above = b.icmp(ICmpPred::Sgt, i, y);
        b.branch(above, accept, reject);
        b.switch_to_block(accept);
        let (_, bound) = b.phi(ty, &[(up, y), (down, x)]);
        let below = b.icmp(ICmpPred::Slt, i, bound);
        let inc = b.add(n, one);
        if effect {
            b.store(addr, inc, 8);
        }
        let value = b.select(below, inc, n);
        b.jump(latch);
        b.switch_to_block(reject);
        b.jump(latch);
        b.switch_to_block(latch);
        let (_, updated) = b.phi(ty, &[(accept, value), (reject, n)]);
        b.add_phi_incoming(step, latch, next);
        b.add_phi_incoming(count, latch, updated);
        let more = b.icmp(ICmpPred::Slt, next, stop);
        b.branch(more, head, exit);
        b.switch_to_block(exit);
        b.ret(&[updated]);
        b.finish();
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let args = |x, y| [InterpValue::i64(x), InterpValue::i64(y)];
        let after =
            diff_check_pass(&m, &FpLoops, fid, &args(3, 7), cfg, InterpConfig::default()).unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            f.insts[f.blocks[head.index()].last_inst.index()].op,
            if effect { Opcode::Branch } else { Opcode::Jump }
        );
        for a in [i64::MIN, -1, 0, 1, 8, 17, i64::MAX] {
            for b in [i64::MIN, -1, 0, 1, 8, 17, i64::MAX] {
                diff_check_module(&m, &after, fid, &args(a, b), InterpConfig::default()).unwrap();
            }
        }
    }
}

#[test]
fn flattened_and_branch_tree_preserves_signed_boundaries() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let ty = TypeId::I64;
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("interval_and", vec![ty, ty], vec![ty], CallingConv::Rust);
    let mut b = mb.build_function(fid);
    let [pre, head, up, down, accept, reject, latch, exit] =
        std::array::from_fn(|_| b.create_block());
    let (x, y) = (b.param(0), b.param(1));
    b.switch_to_block(pre);
    let zero = b.const_int(ty, 0);
    let one = b.const_int(ty, 1);
    let stop = b.const_int(ty, 16);
    b.jump(head);
    b.switch_to_block(head);
    let (step, i) = b.phi(ty, &[(pre, zero)]);
    let (count, n) = b.phi(ty, &[(pre, zero)]);
    let next = b.add(i, one);
    let asc = b.icmp(ICmpPred::Slt, x, y);
    b.branch(asc, up, down);
    b.switch_to_block(up);
    let above = b.icmp(ICmpPred::Sgt, i, x);
    let below_y = b.icmp(ICmpPred::Slt, i, y);
    let both_up = b.binop(Opcode::And, InstFlags::NONE, above, below_y);
    b.branch(both_up, accept, reject);
    b.switch_to_block(down);
    let above_y = b.icmp(ICmpPred::Sgt, i, y);
    let below_x = b.icmp(ICmpPred::Slt, i, x);
    let both_dn = b.binop(Opcode::And, InstFlags::NONE, above_y, below_x);
    b.branch(both_dn, accept, reject);
    b.switch_to_block(accept);
    let inc = b.add(n, one);
    b.jump(latch);
    b.switch_to_block(reject);
    b.jump(latch);
    b.switch_to_block(latch);
    let (_, updated) = b.phi(ty, &[(accept, inc), (reject, n)]);
    b.add_phi_incoming(step, latch, next);
    b.add_phi_incoming(count, latch, updated);
    let more = b.icmp(ICmpPred::Slt, next, stop);
    b.branch(more, head, exit);
    b.switch_to_block(exit);
    b.ret(&[updated]);
    b.finish();
    let m = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let args = |x, y| [InterpValue::i64(x), InterpValue::i64(y)];
    let after =
        diff_check_pass(&m, &FpLoops, fid, &args(2, 10), cfg, InterpConfig::default()).unwrap();
    verify_module(&after).unwrap();
    let f = after.defined_func(fid).unwrap();
    assert_eq!(
        f.insts[f.blocks[head.index()].last_inst.index()].op,
        Opcode::Jump
    );
    for a in [i64::MIN, -1, 0, 1, 8, 15, i64::MAX] {
        for c in [i64::MIN, -1, 0, 1, 8, 15, i64::MAX] {
            diff_check_module(&m, &after, fid, &args(a, c), InterpConfig::default()).unwrap();
        }
    }
}
