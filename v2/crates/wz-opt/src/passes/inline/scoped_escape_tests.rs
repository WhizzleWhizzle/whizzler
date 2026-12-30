use wz_ir::{CallTarget, InterpConfig, InterpValue, Interpreter, Module, parse_module};
use wz_target::{OptLevel, TargetSpec};

use crate::diff_check_module;
use crate::passes::{DseAdcePass, GvnPass, InlinePass, LicmPass};
use crate::pipeline::{OptPipeline, OptPipelineConfig};

const HELPERS: &str = r#"
func @see(%value: i64) -> i64 [cc=rust linkage=internal no_inline=true] {
bb0:
  ret %value
}
func @same(%list: ptr) -> ptr [cc=rust linkage=internal no_inline=true] {
bb0:
  ret %list
}
func @keep(%from: ptr, %place: ptr) [cc=rust linkage=internal no_inline=true] {
bb0:
  %back: i64 = const.i64 -8
  %start: ptr = ptr_offset %from, %back
  store %place, %start, align 8
  ret
}
func @keep_later(%list: ptr, %place: ptr, %turns: i64) [cc=rust linkage=internal no_inline=true] {
bb0:
  %zero: i64 = const.i64 0
  %done: i1 = icmp.eq %turns, %zero
  br %done, bb1, bb2
bb1:
  store %place, %list, align 8
  ret
bb2:
  call @keep_later_too(%list, %place, %turns)
  ret
}
func @keep_later_too(%list: ptr, %place: ptr, %turns: i64) [cc=rust linkage=internal no_inline=true] {
bb0:
  %one: i64 = const.i64 1
  %left: i64 = sub %turns, %one
  call @keep_later(%list, %place, %left)
  ret
}
"#;

fn pipelines() -> Vec<OptPipeline> {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut scoped = OptPipeline::empty(config);
    scoped.add_module_pass(InlinePass);
    scoped.add_function_pass(GvnPass);
    scoped.add_function_pass(LicmPass);
    scoped.add_function_pass(DseAdcePass);
    vec![scoped, OptPipeline::for_level(OptLevel::Aggressive, target)]
}

fn run_both_ways(text: &str) {
    let before: Module = parse_module(text).unwrap_or_else(|err| panic!("{err:?}\n{text}"));
    let entry = before.functions.iter().find(|f| f.name == "main").unwrap().id;
    let args: [InterpValue; 0] = [];
    let expected = Interpreter::new(&before, InterpConfig::default()).run(entry, &args);
    assert!(expected.is_ok(), "{expected:?}\n{text}");
    for pipeline in pipelines() {
        let mut after = before.clone();
        pipeline.run_module(&mut after, None).unwrap();
        assert!(!calls_the_scoped_function(&after), "the call was not inlined\n{text}");
        diff_check_module(&before, &after, entry, &args, InterpConfig::default())
            .unwrap_or_else(|err| panic!("{err:?}\n{text}"));
    }
}

fn calls_the_scoped_function(module: &Module) -> bool {
    module.functions.iter().flat_map(|f| &f.aux_calls).any(|call| match call.target {
        CallTarget::Direct(id) => matches!(module.func_name(id), Some("twice" | "turn")),
        CallTarget::Indirect(_) => false,
    })
}

/// Reads a list, writes it through a pointer that `derive` builds from it, and reads it again.
fn write_through(derive: &str, order: &str) {
    run_both_ways(&format!(
        r#"target = "aarch64-apple-darwin"
{HELPERS}
func @twice(%list: ptr [noalias nonnull], %place: ptr) -> i64 [cc=rust linkage=internal] {{
bb0:
  %eight: i64 = const.i64 8
  %one: i64 = const.i64 1
  %three: i64 = const.i64 3
  %mask: i64 = const.i64 -8
  %before: i64 = load %list, align 8
{derive}
  %old: i64 = atomic_load.{load} %count, align 8
  %new: i64 = add %old, %eight
  atomic_store.{store} %count, %new, align 8
  %after: i64 = load %list, align 8
  %tens: i64 = shl %before, %eight
  %sum: i64 = add %tens, %after
  ret %sum
}}
func @caller(%places: ptr [nonnull]) -> i64 [no_inline=true] {{
bb0:
  %list: ptr = load %places, align 8
  %sum: i64 = call @twice(%list, %places)
  ret %sum
}}
func @main() -> i64 {{
  slot %s0: size 16, align 8
  slot %s1: size 8, align 8
bb0:
  %five: i64 = const.i64 5
  %list: ptr = slot_addr %s0
  %places: ptr = slot_addr %s1
  store %list, %five, align 8
  store %places, %list, align 8
  %sum: i64 = call @caller(%places)
  ret %sum
}}
"#,
        load = if order == "relaxed" { "relaxed" } else { "acquire" },
        store = if order == "relaxed" { "relaxed" } else { "release" },
    ));
}

#[test]
fn a_write_through_a_pointer_derived_from_the_list_is_seen() {
    let derivations = [
        "  %bits: i64 = ptrtoint %list\n  %count: ptr = inttoptr %bits",
        "  %bits: i64 = ptrtoint %list\n  %tagged: i64 = or %bits, %three\n  %seen: i64 = call @see(%tagged)\n  %clean: i64 = and %seen, %mask\n  %count: ptr = inttoptr %clean",
        "  %count: ptr = call @same(%list)",
        "  %inner: ptr = ptr_offset %list, %eight\n  call @keep(%inner, %place)\n  %count: ptr = load %place, align 8",
        "  call @keep_later(%list, %place, %three)\n  %count: ptr = load %place, align 8",
    ];
    for derive in derivations {
        for order in ["relaxed", "ordered"] {
            write_through(derive, order);
        }
    }
}

/// Turn 0 writes `a` without reading it through the `noalias` list, turn 1 reads it that way.
fn turns_of_a_loop(write: &str) {
    run_both_ways(&format!(
        r#"target = "aarch64-apple-darwin"
func @turn(%list: ptr [noalias nonnull], %count: ptr, %reads: i1, %value: i64) -> i64 [cc=rust linkage=internal] {{
bb0:
  %zero: i64 = const.i64 0
  br %reads, bb1, bb2
bb1:
  %seen: i64 = load %list, align 8
  jmp bb2
bb2:
  %got: i64 = phi [bb0: %zero], [bb1: %seen]
  {write} %count, %value, align 8
  ret %got
}}
func @caller(%places: ptr [nonnull], %turns: i64) -> i64 [no_inline=true] {{
bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %eight: i64 = const.i64 8
  %nine: i64 = const.i64 9
  %list: ptr = load %places, align 8
  %first: i64 = load %list, align 8
  jmp bb1
bb1:
  %i: i64 = phi [bb0: %zero], [bb1: %next]
  %total: i64 = phi [bb0: %first], [bb1: %more]
  %at: i64 = mul %i, %eight
  %from: ptr = ptr_offset %places, %at
  %count: ptr = load %from, align 8
  %reads: i1 = icmp.eq %i, %one
  %value: i64 = add %i, %nine
  %got: i64 = call @turn(%list, %count, %reads, %value)
  %more: i64 = add %total, %got
  %next: i64 = add %i, %one
  %again: i1 = icmp.ult %next, %turns
  br %again, bb1, bb2
bb2:
  ret %more
}}
func @main() -> i64 {{
  slot %s0: size 8, align 8
  slot %s1: size 8, align 8
  slot %s2: size 16, align 8
bb0:
  %two: i64 = const.i64 2
  %eight: i64 = const.i64 8
  %a: ptr = slot_addr %s0
  %b: ptr = slot_addr %s1
  %places: ptr = slot_addr %s2
  %later: ptr = ptr_offset %places, %eight
  store %a, %two, align 8
  store %b, %two, align 8
  store %places, %a, align 8
  store %later, %b, align 8
  %sum: i64 = call @caller(%places, %two)
  ret %sum
}}
"#
    ));
}

#[test]
fn a_scope_does_not_reach_into_the_next_turn() {
    for write in ["store", "atomic_store.relaxed", "atomic_store.seqcst"] {
        turns_of_a_loop(write);
    }
}

/// The call that unwinds keeps the list, and the landing pad counts through what it kept.
#[test]
fn an_unwinding_helper_that_keeps_the_list_is_seen() {
    run_both_ways(&format!(
        r#"target = "aarch64-apple-darwin"
extern func @rust_eh_personality() [cc=c linkage=external vis=default]
{HELPERS}
func @twice(%list: ptr [noalias nonnull], %place: ptr) -> i64 [cc=rust linkage=internal personality=@rust_eh_personality] {{
bb0:
  %eight: i64 = const.i64 8
  %inner: ptr = ptr_offset %list, %eight
  invoke @keep(%inner, %place) to bb1 unwind bb2
bb1:
  %before: i64 = load %list, align 8
  %count: ptr = load %place, align 8
  %old: i64 = atomic_load.relaxed %count, align 8
  %new: i64 = add %old, %eight
  atomic_store.relaxed %count, %new, align 8
  %after: i64 = load %list, align 8
  %sum: i64 = add %before, %after
  ret %sum
bb2:
  %exn: ptr = landingpad personality=@rust_eh_personality cleanup=true []
  %late: i64 = load %list, align 8
  store %place, %late, align 8
  resume %exn
}}
func @caller(%places: ptr [nonnull]) -> i64 [no_inline=true] {{
bb0:
  %list: ptr = load %places, align 8
  %sum: i64 = call @twice(%list, %places)
  ret %sum
}}
func @main() -> i64 {{
  slot %s0: size 16, align 8
  slot %s1: size 8, align 8
bb0:
  %five: i64 = const.i64 5
  %list: ptr = slot_addr %s0
  %places: ptr = slot_addr %s1
  store %list, %five, align 8
  store %places, %list, align 8
  %sum: i64 = call @caller(%places)
  ret %sum
}}
"#
    ));
}
