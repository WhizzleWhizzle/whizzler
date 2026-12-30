use wz_ir::{BlockId, Opcode, parse_module, verify_module};
use wz_target::{OptLevel, TargetSpec};

use crate::passes::{GvnPass, InlinePass};
use crate::pipeline::{OptPipeline, OptPipelineConfig};

/// `Clone` of a pointer-sized reference: raise the count behind it, then copy the pointer.
fn loads_left(place: &str, order: &str) -> usize {
    loads_left_after(place, order, order)
}

fn loads_left_after(place: &str, load: &str, store: &str) -> usize {
    let text = format!(
        r#"target = "aarch64-apple-darwin"
func @clone(%place: ptr [{place}]) -> ptr [cc=rust linkage=internal] {{
bb0:
  %count: ptr = load %place, align 8
  %old: i64 = atomic_load.{load} %count, align 8
  %one: i64 = const.i64 1
  %new: i64 = add %old, %one
  atomic_store.{store} %count, %new, align 8
  %copy: ptr = load %place, align 8
  ret %copy
}}
func @caller(%places: ptr [nonnull]) -> ptr {{
bb0:
  %place: ptr = load %places, align 8
  %copy: ptr = call @clone(%place)
  ret %copy
}}
"#
    );
    loads_in_caller(&text)
}

fn loads_in_caller(text: &str) -> usize {
    let mut m = parse_module(text).unwrap_or_else(|err| panic!("{err:?}"));
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    pipe.add_function_pass(GvnPass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();
    let caller = m.functions.iter().find(|f| f.name == "caller").unwrap();
    let ops: Vec<Opcode> = (0..caller.blocks.len())
        .flat_map(|block| caller.block_insts(BlockId::from_usize(block)))
        .map(|id| caller.insts[id.index()].op)
        .collect();
    assert!(ops.contains(&Opcode::AtomicStore), "the call was not inlined");
    ops.iter().filter(|&&op| op == Opcode::Load).count()
}

#[test]
fn a_relaxed_count_does_not_change_the_reference_it_belongs_to() {
    assert_eq!(loads_left("noalias readonly nonnull", "relaxed"), 2);
}

#[test]
fn a_reference_that_may_alias_its_count_is_read_again() {
    assert_eq!(loads_left("nonnull", "relaxed"), 3);
}

#[test]
fn an_ordered_count_may_publish_a_change_to_the_reference() {
    for (load, store) in [("acquire", "relaxed"), ("relaxed", "release"), ("seq_cst", "seq_cst")] {
        let places = "noalias nonnull";
        assert_eq!(loads_left_after(places, load, store), 3, "{load} {store}");
    }
}

/// A list that grows through a helper call, then counts a reference and reads its length again.
fn length_loads(keeps_the_list: bool) -> usize {
    length_loads_with(keeps_the_list, "internal")
}

fn length_loads_with(keeps_the_list: bool, linkage: &str) -> usize {
    let kept = if keeps_the_list { "store %place, %list, align 8" } else { "" };
    loads_in_caller(&format!(
        r#"target = "aarch64-apple-darwin"
func @grow(%list: ptr [noalias nonnull], %place: ptr) [cc=rust linkage={linkage} cold=true no_inline=true] {{
bb0:
  %more: i64 = const.i64 64
  store %list, %more, align 8
  {kept}
  ret
}}
func @push(%list: ptr [noalias nonnull], %place: ptr, %bits: i64, %full: i1) -> i64 [cc=rust linkage=internal] {{
bb0:
  %before: i64 = load %list, align 8
  br %full, bb1, bb2
bb1:
  call @grow(%list, %place)
  ret %before
bb2:
  %count: ptr = inttoptr %bits
  %old: i64 = atomic_load.relaxed %count, align 8
  %one: i64 = const.i64 1
  %new: i64 = add %old, %one
  atomic_store.relaxed %count, %new, align 8
  %after: i64 = load %list, align 8
  %sum: i64 = add %before, %after
  ret %sum
}}
func @caller(%places: ptr [nonnull], %bits: i64, %full: i1) -> i64 {{
bb0:
  %list: ptr = load %places, align 8
  %sum: i64 = call @push(%list, %places, %bits, %full)
  ret %sum
}}
"#
    ))
}

#[test]
fn a_list_that_a_helper_only_grows_stays_apart_from_a_count() {
    assert_eq!(length_loads(false), 2);
}

#[test]
fn a_list_that_a_helper_keeps_may_hold_the_count() {
    assert_eq!(length_loads(true), 3);
}

#[test]
fn a_helper_that_another_object_may_replace_may_keep_the_list() {
    for linkage in ["weak_any", "linkonce_any"] {
        assert_eq!(length_loads_with(false, linkage), 3, "{linkage}");
    }
}
