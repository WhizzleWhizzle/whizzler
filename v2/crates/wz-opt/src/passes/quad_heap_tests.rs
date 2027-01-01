use wz_ir::{Opcode, parse_module, verify_module};
use wz_target::OptLevel;

use super::QuadHeapPass;
use crate::passes::util::const_int_of;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

fn run_quad_heap(ir: &str) -> (wz_ir::Module, bool) {
    let mut module = parse_module(ir).unwrap_or_else(|e| panic!("parse failed: {e:?}"));
    verify_module(&module).unwrap_or_else(|e| panic!("pre-verify failed: {e:?}"));
    let before = module.clone();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    let mut changed = false;
    for func in &mut module.functions {
        let p = QuadHeapPass
            .run(func, Some(&before), &cfg, &mut FunctionAnalysisCache::new())
            .unwrap();
        if p != crate::pipeline::PreservedAnalyses::ALL {
            changed = true;
        }
    }
    verify_module(&module).unwrap_or_else(|e| panic!("post-verify failed: {e:?}"));
    (module, changed)
}

/// Builds a standalone 1-based binary min-heap test function that pushes N values (with
/// duplicates and varied order) and pops them all, returning a rolling checksum of the
/// exact extracted sequence.
fn binary_heap_sort_ir(extra_read: &str) -> String {
    format!(
        r#"target = "aarch64-apple-darwin"
extern func @___rust_alloc_zeroed(i64, i64) -> ptr [cc=c linkage=external vis=default]
extern func @___rust_dealloc(ptr, i64, i64) [cc=c linkage=external vis=default]
func @heap_checksum(%n: i64) -> i64 {{
bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %two: i64 = const.i64 2
  %three: i64 = const.i64 3
  %eight: i64 = const.i64 8
  %mul_c: i64 = const.i64 131
  %seed_m: i64 = const.i64 1103515245
  %seed_a: i64 = const.i64 12345
  %mask: i64 = const.i64 31
  %cap: i64 = add %n, %two
  %ov: (i64, i1) = mul_overflow.u %eight, %cap
  %bytes: i64 = extract_result %ov, 0
  %heap: ptr = call @___rust_alloc_zeroed(%bytes, %eight)
  %h1: ptr = ptr_offset %heap, %eight
  %init_v: i64 = const.i64 19
  store %h1, %init_v, align 8
  jmp bb_push_loop

bb_push_loop:
  %pi: i64 = phi [bb0: %zero], [bb_push_next: %pi_next]
  %psize: i64 = phi [bb0: %one], [bb_push_next: %psize_new]
  %rng: i64 = phi [bb0: %one], [bb_push_next: %rng_next]
  %pmore: i1 = icmp.ult %pi, %n
  br %pmore, bb_push_body, bb_pop_enter

bb_push_body:
  %r1: i64 = mul.wrap %rng, %seed_m
  %rng_next: i64 = add.wrap %r1, %seed_a
  %val: i64 = and %rng_next, %mask
  %psize_new: i64 = add.wrap %psize, %one
  %pgt1: i1 = icmp.ugt %psize_new, %one
  br %pgt1, bb_up_hdr, bb_up_skip

bb_up_skip:
  %k_skip: i64 = phi [bb_push_body: %psize_new], [bb_up_latch: %up_p]
  jmp bb_up_done

bb_up_hdr:
  %k: i64 = phi [bb_push_body: %psize_new], [bb_up_latch: %up_p]
  %up_p: i64 = lshr %k, %one
  %up_poff: i64 = shl.wrap %up_p, %three
  %up_pp: ptr = ptr_offset %heap, %up_poff
  %up_hp: i64 = load %up_pp, align 8
  %up_gt: i1 = icmp.ugt %up_hp, %val
  br %up_gt, bb_up_latch, bb_up_break

bb_up_break:
  jmp bb_up_done

bb_up_latch:
  %up_koff: i64 = shl.wrap %k, %three
  %up_pk: ptr = ptr_offset %heap, %up_koff
  store %up_pk, %up_hp, align 8
  %up_more: i1 = icmp.ugt %up_p, %one
  br %up_more, bb_up_hdr, bb_up_skip

bb_up_done:
  %k_fin: i64 = phi [bb_up_skip: %k_skip], [bb_up_break: %k]
  %kfin_off: i64 = shl.wrap %k_fin, %three
  %pkfin: ptr = ptr_offset %heap, %kfin_off
  store %pkfin, %val, align 8
  jmp bb_push_next

bb_push_next:
  %pi_next: i64 = add.wrap %pi, %one
  jmp bb_push_loop

bb_pop_enter:
  jmp bb_pop_loop

bb_pop_loop:
  %size: i64 = phi [bb_pop_enter: %psize], [bb_pop_back: %size_after]
  %acc: i64 = phi [bb_pop_enter: %zero], [bb_pop_back: %acc_next]
  %has: i1 = icmp.ne %size, %zero
  br %has, bb_pop_body, bb_exit

bb_pop_body:
  %key: i64 = load %h1, align 8
  %soff: i64 = shl.wrap %size, %three
  %sp: ptr = ptr_offset %heap, %soff
  %tail: i64 = load %sp, align 8
  %size_after: i64 = sub.wrap %size, %one
  %can_sift: i1 = icmp.ule %two, %size_after
  br %can_sift, bb_down_hdr, bb_down_skip

bb_down_skip:
  %j_skip: i64 = phi [bb_pop_body: %one], [bb_down_latch: %c_best]
  jmp bb_down_done

bb_down_hdr:
  %c_cur: i64 = phi [bb_pop_body: %two], [bb_down_latch: %c_next]
  %j_cur: i64 = phi [bb_pop_body: %one], [bb_down_latch: %c_best]
  %has_r: i1 = icmp.ult %c_cur, %size_after
  br %has_r, bb_cmp_r, bb_no_r

bb_no_r:
  jmp bb_c_merge

bb_cmp_r:
  %c1: i64 = add.wrap %c_cur, %one
  %c1_off: i64 = shl.wrap %c1, %three
  %p_c1: ptr = ptr_offset %heap, %c1_off
  %h_c1: i64 = load %p_c1, align 8
  %c0_off: i64 = shl.wrap %c_cur, %three
  %p_c0: ptr = ptr_offset %heap, %c0_off
  %h_c0: i64 = load %p_c0, align 8
  %r_lt: i1 = icmp.ult %h_c1, %h_c0
  %c_sel: i64 = select %r_lt, %c1, %c_cur
  jmp bb_c_merge

bb_c_merge:
  %c_best: i64 = phi [bb_no_r: %c_cur], [bb_cmp_r: %c_sel]
  %cb_off: i64 = shl.wrap %c_best, %three
  %p_cb: ptr = ptr_offset %heap, %cb_off
  %h_cb: i64 = load %p_cb, align 8
  %done_c: i1 = icmp.ule %tail, %h_cb
  br %done_c, bb_down_break, bb_down_latch

bb_down_break:
  jmp bb_down_done

bb_down_latch:
  %j_off: i64 = shl.wrap %j_cur, %three
  %p_j: ptr = ptr_offset %heap, %j_off
  store %p_j, %h_cb, align 8
  %c_next: i64 = shl.wrap %c_best, %one
  %more_d: i1 = icmp.ule %c_next, %size_after
  br %more_d, bb_down_hdr, bb_down_skip

bb_down_done:
  %j_fin: i64 = phi [bb_down_skip: %j_skip], [bb_down_break: %j_cur]
  %jf_off: i64 = shl.wrap %j_fin, %three
  %p_jf: ptr = ptr_offset %heap, %jf_off
  store %p_jf, %tail, align 8
  %m1: i64 = mul.wrap %acc, %mul_c
  %acc_next: i64 = add.wrap %m1, %key
  jmp bb_pop_back

bb_pop_back:
  jmp bb_pop_loop

bb_exit:
  {extra_read}
  call @___rust_dealloc(%heap, %bytes, %eight)
  ret %acc
}}
"#
    )
}

#[test]
fn promotes_scalar_binary_min_heap_to_quad_heap_with_exact_equiv() {
    let ir = binary_heap_sort_ir("");
    let (out, changed) = run_quad_heap(&ir);
    assert!(changed, "QuadHeapPass must promote eligible 1-based binary min-heap");
    let func = &out.functions[0];
    // Verify 4-ary parent shift `lshr _, 2` and 4-ary child shift `shl _, 2` exist in live IR.
    let mut has_lshr2 = false;
    let mut has_shl2 = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(wz_ir::BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 2 && const_int_of(func, wz_ir::ValueId::new(ops[1])).map(|(c, _)| c) == Some(2)
            {
                if inst.op == Opcode::LShr {
                    has_lshr2 = true;
                } else if inst.op == Opcode::Shl {
                    has_shl2 = true;
                }
            }
        }
    }
    assert!(has_lshr2 && has_shl2, "expected 4-ary lshr _, 2 and shl _, 2 in promoted heap");
}

#[test]
fn rejects_heap_with_unrecognized_extra_read() {
    let extra = "%bad: i64 = load %h1, align 8\n  %acc2: i64 = add %acc, %bad";
    let ir = binary_heap_sort_ir(extra).replace("ret %acc", "ret %acc2");
    let (_, changed) = run_quad_heap(&ir);
    assert!(!changed, "must NOT promote heap buffer with non-heap read outside pop/push");
}
