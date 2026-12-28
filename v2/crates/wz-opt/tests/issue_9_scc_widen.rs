//! Regression tests for GitHub issue #9: recursive SCC `param_write_end` widening.
//!
//! Ensures `compute_module_effects` and full `OptPipeline` terminate immediately and soundly
//! widen `param_write_end` to `None` (unbounded) when recursive calls advance a pointer offset
//! across iterations, while keeping exact finite bounds for non-advancing recursion.

use wz_ir::{CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
use wz_opt::analysis::compute_module_effects;
use wz_opt::{CallGraph, OptPipeline};
use wz_target::{OptLevel, TargetSpec};

fn test_target() -> TargetSpec {
    TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
}

/// Issue #9 reproducer: `fill(buf, n)` writes `[0, 16)` and recurses on `fill(buf + 16, n - 1)`.
#[test]
fn self_recursive_advancing_slice_widens_param_write_end_and_terminates() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "fill",
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    let mut fb = mb.build_function(fid);
    let (buf, n) = (fb.param(0), fb.param(1));
    let entry = fb.create_block();
    let body = fb.create_block();
    let exit = fb.create_block();

    fb.switch_to_block(entry);
    let zero = fb.const_int(TypeId::I64, 0);
    let cond = fb.icmp(ICmpPred::Ne, n, zero);
    fb.branch(cond, body, exit);

    fb.switch_to_block(body);
    let fill_byte = fb.const_int(TypeId::I8, 1);
    let sixteen = fb.const_int(TypeId::I64, 16);
    fb.memset(buf, fill_byte, sixteen, 1, false);
    let next_buf = fb.ptr_offset(buf, sixteen);
    let one = fb.const_int(TypeId::I64, 1);
    let next_n = fb.binop(Opcode::Sub, InstFlags::NONE, n, one);
    fb.call(fid, &[next_buf, next_n], TypeId::VOID, None, None);
    fb.jump(exit);

    fb.switch_to_block(exit);
    fb.ret(&[]);
    fb.finish();

    let mut module = mb.finish();
    verify_module(&module).unwrap();

    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);
    let sum = &effects[&fid];
    assert!(!sum.readonly);
    assert_eq!(
        sum.param_write_end[0], None,
        "advancing self-recursion must widen param_write_end[0] to unbounded (None), got {:?}",
        sum.param_write_end
    );

    let pipe = OptPipeline::for_level(OptLevel::Aggressive, target);
    pipe.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();
}

/// Mutual recursion advancing a pointer (`ping(p + 8) <-> pong(q + 8)`): must terminate and widen
/// BOTH functions' `param_write_end[0]` to `None` (never stopping with an underestimated bound).
#[test]
fn mutually_recursive_advancing_slice_widens_both_sccs_to_none() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let ping = mb.declare_function("ping", vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);
    let pong = mb.declare_function("pong", vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);

    for (me, other, write_val) in [(ping, pong, 1u128), (pong, ping, 2u128)] {
        let mut fb = mb.build_function(me);
        let (p, n) = (fb.param(0), fb.param(1));
        let entry = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let cond = fb.icmp(ICmpPred::Ne, n, zero);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let v = fb.const_int(TypeId::I64, write_val);
        fb.store(p, v, 8);
        let eight = fb.const_int(TypeId::I64, 8);
        let next_p = fb.ptr_offset(p, eight);
        let one = fb.const_int(TypeId::I64, 1);
        let next_n = fb.binop(Opcode::Sub, InstFlags::NONE, n, one);
        fb.call(other, &[next_p, next_n], TypeId::VOID, None, None);
        fb.jump(exit);

        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);
    assert_eq!(effects[&ping].param_write_end[0], None);
    assert_eq!(effects[&pong].param_write_end[0], None);
}

/// Non-advancing mutual recursion (`a(p)` writes `[0, 8)` and calls `b(p)`; `b(p)` writes `[0, 16)`
/// and calls `a(p)`) has a finite fixed point and MUST preserve the exact `Some(16)` bound.
#[test]
fn non_advancing_mutual_recursion_preserves_exact_finite_write_bound() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let fa = mb.declare_function("fa", vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);
    let fb_id = mb.declare_function("fb", vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);

    for (me, other, len) in [(fa, fb_id, 8u128), (fb_id, fa, 16u128)] {
        let mut fb = mb.build_function(me);
        let (p, n) = (fb.param(0), fb.param(1));
        let entry = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        let zero = fb.const_int(TypeId::I64, 0);
        let cond = fb.icmp(ICmpPred::Ne, n, zero);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let b = fb.const_int(TypeId::I8, 7);
        let sz = fb.const_int(TypeId::I64, len);
        fb.memset(p, b, sz, 1, false);
        let one = fb.const_int(TypeId::I64, 1);
        let next_n = fb.binop(Opcode::Sub, InstFlags::NONE, n, one);
        fb.call(other, &[p, next_n], TypeId::VOID, None, None);
        fb.jump(exit);

        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);
    assert_eq!(effects[&fa].param_write_end[0], Some(16));
    assert_eq!(effects[&fb_id].param_write_end[0], Some(16));
}

/// Mixed parameters in a recursive function: param 0 advances (`p + 16`) -> widens to `None`,
/// while param 1 writes `[0, 8)` at fixed offset 0 -> retains exact `Some(8)`.
#[test]
fn mixed_advancing_and_fixed_params_widen_selectively() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "mixed",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    let mut fb = mb.build_function(fid);
    let (adv, fixed, n) = (fb.param(0), fb.param(1), fb.param(2));
    let entry = fb.create_block();
    let body = fb.create_block();
    let exit = fb.create_block();

    fb.switch_to_block(entry);
    let zero = fb.const_int(TypeId::I64, 0);
    let cond = fb.icmp(ICmpPred::Ne, n, zero);
    fb.branch(cond, body, exit);

    fb.switch_to_block(body);
    let b = fb.const_int(TypeId::I8, 1);
    let sixteen = fb.const_int(TypeId::I64, 16);
    fb.memset(adv, b, sixteen, 1, false);
    let tag = fb.const_int(TypeId::I64, 99);
    fb.store(fixed, tag, 8);
    let next_adv = fb.ptr_offset(adv, sixteen);
    let one = fb.const_int(TypeId::I64, 1);
    let next_n = fb.binop(Opcode::Sub, InstFlags::NONE, n, one);
    fb.call(fid, &[next_adv, fixed, next_n], TypeId::VOID, None, None);
    fb.jump(exit);

    fb.switch_to_block(exit);
    fb.ret(&[]);
    fb.finish();

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cg = CallGraph::compute(&module);
    let effects = compute_module_effects(&module, &cg);
    assert_eq!(effects[&fid].param_write_end[0], None);
    assert_eq!(effects[&fid].param_write_end[1], Some(8));
}
