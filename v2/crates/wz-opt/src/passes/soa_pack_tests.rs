use wz_ir::{Opcode, TypeId, parse_module, verify_module};
use wz_target::OptLevel;

use super::CoAllocatedArrayPackPass;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

fn run_soa_pack(ir: &str) -> wz_ir::Module {
    let mut module = parse_module(ir).unwrap_or_else(|e| panic!("parse failed: {e:?}"));
    verify_module(&module).unwrap_or_else(|e| panic!("pre-verify failed: {e:?}"));
    let before = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    for func in &mut module.functions {
        CoAllocatedArrayPackPass
            .run(func, Some(&before), &cfg, &mut FunctionAnalysisCache::new())
            .unwrap();
    }
    verify_module(&module).unwrap_or_else(|e| panic!("post-verify failed: {e:?}"));
    module
}

#[test]
fn packs_dijkstra_cost_and_prev_arrays_and_coalesces_paired_stores() {
    let ir = r#"target = "aarch64-apple-darwin"
extern func @___rust_alloc_zeroed(i64, i64) -> ptr [cc=c linkage=external vis=default]
extern func @___rust_dealloc(ptr, i64, i64) [cc=c linkage=external vis=default]
func @relax(%n: i64, %u_raw: i64, %v: i64, %dv: i64) -> i64 {
bb0:
  %three: i64 = const.i64 3
  %eight: i64 = const.i64 8
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %inf: i64 = const.i64 4294967295
  %bytes: i64 = shl %n, %three
  %cost: ptr = call @___rust_alloc_zeroed(%bytes, %eight)
  %prev: ptr = call @___rust_alloc_zeroed(%bytes, %eight)
  jmp bb1
bb1:
  %i: i64 = phi [bb0: %zero], [bb2: %i_next]
  %more: i1 = icmp.ult %i, %n
  br %more, bb2, bb3
bb2:
  %ioff: i64 = shl %i, %three
  %cp: ptr = ptr_offset %cost, %ioff
  store %cp, %inf, align 8
  %i_next: i64 = add %i, %one
  jmp bb1
bb3:
  %u: i64 = and %u_raw, %inf
  %voff: i64 = shl %v, %three
  %cvp: ptr = ptr_offset %cost, %voff
  %old_c: i64 = load %cvp, align 8
  %better: i1 = icmp.ult %dv, %old_c
  br %better, bb4, bb5
bb4:
  store %cvp, %dv, align 8
  %pvp: ptr = ptr_offset %prev, %voff
  store %pvp, %u, align 8
  jmp bb5
bb5:
  %c_out: i64 = load %cvp, align 8
  %pvp2: ptr = ptr_offset %prev, %voff
  %p_out: i64 = load %pvp2, align 8
  call @___rust_dealloc(%prev, %bytes, %eight)
  call @___rust_dealloc(%cost, %bytes, %eight)
  %res: i64 = add %c_out, %p_out
  ret %res
}
"#;
    let out = run_soa_pack(ir);
    let func = &out.functions[0];
    // Only one alloc_zeroed call should remain (prev's allocation was removed).
    let alloc_calls = func
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(bi, _)| func.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter(|&iid| func.insts[iid.index()].op == Opcode::Call)
        .count();
    assert_eq!(alloc_calls, 2, "expected 1 alloc_zeroed + 1 dealloc left, got {alloc_calls}");
    // Paired store in bb4 must coalesce into an i64 Or + Store, while loads become i32.
    assert!(
        func.insts.iter().any(|i| i.op == Opcode::Load && func.value_type(i.result) == Some(TypeId::I32)),
        "expected narrowed i32 loads"
    );
    assert!(
        func.insts.iter().any(|i| i.op == Opcode::Or),
        "expected coalesced (prev << 32) | cost packed store"
    );
}

#[test]
fn rejects_unbounded_u64_store_values() {
    let ir = r#"target = "aarch64-apple-darwin"
extern func @___rust_alloc_zeroed(i64, i64) -> ptr [cc=c linkage=external vis=default]
extern func @___rust_dealloc(ptr, i64, i64) [cc=c linkage=external vis=default]
func @unbounded(%n: i64, %v: i64, %big: i64) -> i64 {
bb0:
  %three: i64 = const.i64 3
  %eight: i64 = const.i64 8
  %bytes: i64 = shl %n, %three
  %a: ptr = call @___rust_alloc_zeroed(%bytes, %eight)
  %b: ptr = call @___rust_alloc_zeroed(%bytes, %eight)
  %off: i64 = shl %v, %three
  %ap: ptr = ptr_offset %a, %off
  %bp: ptr = ptr_offset %b, %off
  store %ap, %big, align 8
  store %bp, %eight, align 8
  %x: i64 = load %ap, align 8
  %y: i64 = load %bp, align 8
  call @___rust_dealloc(%b, %bytes, %eight)
  call @___rust_dealloc(%a, %bytes, %eight)
  %sum: i64 = add %x, %y
  ret %sum
}
"#;
    let out = run_soa_pack(ir);
    let func = &out.functions[0];
    let has_i32_load = func
        .insts
        .iter()
        .any(|i| i.op == Opcode::Load && func.value_type(i.result) == Some(TypeId::I32));
    assert!(!has_i32_load, "must NOT pack when stored values can exceed u32::MAX");
}

#[test]
fn rejects_mismatched_allocation_lengths() {
    let ir = r#"target = "aarch64-apple-darwin"
extern func @___rust_alloc_zeroed(i64, i64) -> ptr [cc=c linkage=external vis=default]
extern func @___rust_dealloc(ptr, i64, i64) [cc=c linkage=external vis=default]
func @mismatch(%n: i64, %m: i64, %v: i64) -> i64 {
bb0:
  %three: i64 = const.i64 3
  %eight: i64 = const.i64 8
  %bn: i64 = shl %n, %three
  %bm: i64 = shl %m, %three
  %a: ptr = call @___rust_alloc_zeroed(%bn, %eight)
  %b: ptr = call @___rust_alloc_zeroed(%bm, %eight)
  %off: i64 = shl %v, %three
  %ap: ptr = ptr_offset %a, %off
  %bp: ptr = ptr_offset %b, %off
  store %ap, %eight, align 8
  store %bp, %three, align 8
  %x: i64 = load %ap, align 8
  %y: i64 = load %bp, align 8
  call @___rust_dealloc(%b, %bm, %eight)
  call @___rust_dealloc(%a, %bn, %eight)
  %sum: i64 = add %x, %y
  ret %sum
}
"#;
    let out = run_soa_pack(ir);
    let func = &out.functions[0];
    let has_i32_load = func
        .insts
        .iter()
        .any(|i| i.op == Opcode::Load && func.value_type(i.result) == Some(TypeId::I32));
    assert!(!has_i32_load, "must NOT pack buffers with different element counts");
}

#[test]
fn packs_when_keeper_has_vectorized_v128_splat_fill_stores() {
    let ir = r#"target = "aarch64-apple-darwin"
extern func @___rust_alloc_zeroed(i64, i64) -> ptr [cc=c linkage=external vis=default]
extern func @___rust_dealloc(ptr, i64, i64) [cc=c linkage=external vis=default]
func @vec_fill(%n: i64, %v: i64) -> i64 {
bb0:
  %three: i64 = const.i64 3
  %eight: i64 = const.i64 8
  %sixteen: i64 = const.i64 16
  %zero: i64 = const.i64 0
  %four: i64 = const.i64 4
  %inf: i64 = const.i64 4294967295
  %bytes: i64 = shl %n, %three
  %cost: ptr = call @___rust_alloc_zeroed(%bytes, %eight)
  %prev: ptr = call @___rust_alloc_zeroed(%bytes, %eight)
  %splat: v128<i64> = vec_splat %inf
  jmp bb1
bb1:
  %i: i64 = phi [bb0: %zero], [bb1: %inext]
  %ioff: i64 = shl %i, %three
  %p0: ptr = ptr_offset %cost, %ioff
  store %p0, %splat, align 8
  %p1: ptr = ptr_offset %p0, %sixteen
  store %p1, %splat, align 8
  %inext: i64 = add %i, %four
  %more: i1 = icmp.ult %inext, %n
  br %more, bb1, bb2
bb2:
  %voff: i64 = shl %v, %three
  %cvp: ptr = ptr_offset %cost, %voff
  %pvp: ptr = ptr_offset %prev, %voff
  store %cvp, %zero, align 8
  store %pvp, %four, align 8
  %c_out: i64 = load %cvp, align 8
  %p_out: i64 = load %pvp, align 8
  call @___rust_dealloc(%prev, %bytes, %eight)
  call @___rust_dealloc(%cost, %bytes, %eight)
  %res: i64 = add %c_out, %p_out
  ret %res
}
"#;
    let out = run_soa_pack(ir);
    let func = &out.functions[0];
    let has_v128_store = func.blocks.iter().enumerate().any(|(bi, _)| {
        func.block_insts(wz_ir::BlockId::from_usize(bi)).any(|iid| {
            let inst = &func.insts[iid.index()];
            inst.op == Opcode::Store
                && func
                    .inst_raw_operands(inst)
                    .get(1)
                    .and_then(|&w| func.value_type(wz_ir::ValueId::new(w)))
                    == Some(TypeId::V128_I64)
        })
    });
    assert!(!has_v128_store, "v128<i64> splat stores must be split into 32-bit lane stores");
    assert!(
        func.insts
            .iter()
            .any(|i| i.op == Opcode::Load && func.value_type(i.result) == Some(TypeId::I32)),
        "expected packed i32 loads"
    );
}
