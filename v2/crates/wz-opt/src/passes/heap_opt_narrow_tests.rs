use wz_ir::{Opcode, TypeId, parse_module, verify_module};
use wz_target::OptLevel;

use super::NarrowLoopArrayPass;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

/// Whether an array of `n` words that a loop allocates is narrowed, when `n` is read from a slot
/// in the loop, which also stores to `target`. `before` and `within` are extra instructions.
fn narrows(target: &str, before: &str, within: &str) -> bool {
    let text = format!(
        r#"target = "aarch64-apple-darwin"
extern func @___rust_alloc(i64, i64) -> ptr [cc=c linkage=external vis=default]
extern func @___rust_dealloc(ptr, i64, i64) [cc=c linkage=external vis=default]
extern func @share(ptr) [cc=c linkage=external vis=default]
func @fill(%n: i64, %idx: i64, %reps: i64, %flag: ptr) -> i64 {{
  slot %s0: size 32, align 8
  slot %s1: size 32, align 8
bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %three: i64 = const.i64 3
  %eight: i64 = const.i64 8
  %ff: i8 = const.i8 255
  %len: ptr = slot_addr %s0
  %other: ptr = slot_addr %s1
  store %len, %n, align 8
  {before}
  jmp bb1
bb1:
  %i: i64 = phi [bb0: %zero], [bb4: %next]
  %sum: i64 = phi [bb0: %zero], [bb4: %total]
  %more: i1 = icmp.ult %i, %reps
  br %more, bb2, bb5
bb2:
  {within}
  %count: i64 = load %len, align 8
  %bytes: i64 = shl %count, %three
  %array: ptr = call @___rust_alloc(%bytes, %eight)
  memset %array, %ff, %bytes, align 8
  %inside: i1 = icmp.ult %idx, %count
  br %inside, bb3, bb4
bb3:
  %step: i64 = shl %idx, %three
  %place: ptr = ptr_offset %array, %step
  store %place, %idx, align 8
  %seen: i64 = load %place, align 8
  %elsewhere: ptr = ptr_offset {target}, %step
  store %elsewhere, %one, align 8
  jmp bb4
bb4:
  %got: i64 = phi [bb2: %zero], [bb3: %seen]
  call @___rust_dealloc(%array, %bytes, %eight)
  %next: i64 = add %i, %one
  %total: i64 = add %sum, %got
  jmp bb1
bb5:
  ret %sum
}}
"#
    );
    let mut module = parse_module(&text).unwrap_or_else(|err| panic!("{err:?}"));
    verify_module(&module).unwrap();
    let before = module.clone();
    let config = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    let func = module
        .functions
        .iter_mut()
        .find(|f| f.name == "fill")
        .unwrap();
    NarrowLoopArrayPass
        .run(
            func,
            Some(&before),
            &config,
            &mut FunctionAnalysisCache::new(),
        )
        .unwrap();
    func.insts
        .iter()
        .any(|inst| inst.op == Opcode::Load && func.value_type(inst.result) == Some(TypeId::I32))
}

#[test]
fn a_length_no_store_can_reach_is_read_before_the_loop() {
    assert!(narrows("%other", "", ""));
}

#[test]
fn a_length_stored_to_at_a_variable_offset_stays_in_the_loop() {
    assert!(!narrows("%len", "", ""));
}

#[test]
fn a_shared_length_is_read_again_after_waiting_for_another_thread() {
    let narrows_after = |order: &str| {
        let load = format!("%state: i64 = atomic_load.{order} %flag, align 8");
        narrows("%other", "call @share(%len)", &load)
    };
    assert!(narrows_after("relaxed"));
    assert!(!narrows_after("acquire"));
    assert!(!narrows_after("seqcst"));
}
