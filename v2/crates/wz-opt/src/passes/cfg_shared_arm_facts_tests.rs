use wz_ir::{
    InterpConfig, InterpStatus, InterpValue, Interpreter, Module, Opcode, TargetSpec, ValueFlags,
    parse_module, verify_module,
};
use wz_target::OptLevel;

use crate::passes::{CfgSimplifyPass, GvnPass, InlinePass, InstCombinePass, MergeColdPanicsPass};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipeline, OptPipelineConfig};

const BRANCH: (&str, &str, &str) = ("i1", "br %c, bb1, bb2", "%taken: i1 = const.i1 0");
const SWITCH: (&str, &str, &str) = (
    "i64",
    "switch %c, default bb4 [0 -> bb1, 1 -> bb2]",
    "%taken: i64 = const.i64 1",
);

fn parse(text: &str) -> Module {
    let mut module = parse_module(text).unwrap_or_else(|err| panic!("{err:?}"));
    for func in &mut module.functions {
        func.meta.no_inline = func.name != "exclusive";
    }
    verify_module(&module).unwrap();
    module
}

fn run(module: &Module) -> Vec<InterpValue> {
    let main = module
        .functions
        .iter()
        .find(|f| f.name == "main")
        .unwrap()
        .id;
    match Interpreter::new(module, InterpConfig::default())
        .run(main, &[])
        .unwrap()
        .status
    {
        InterpStatus::Returned(values) => values,
        other => panic!("{other:?}"),
    }
}

fn pipeline() -> OptPipeline {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target))
}

fn assert_folded_alike(text: &str, mut passes: OptPipeline) {
    let mut module = parse(text);
    let expected = run(&module);
    let blocks = |m: &Module| {
        let func = m.functions.iter().find(|f| f.name == "f").unwrap();
        (0..func.blocks.len())
            .filter(|&bb| func.blocks[bb].first_inst.is_valid())
            .count()
    };
    passes.run_module(&mut module, None).unwrap();
    verify_module(&module).unwrap();
    assert!(
        blocks(&module) < blocks(&parse(text)),
        "the arms were not merged"
    );
    assert_eq!(run(&module), expected);
}

#[test]
fn merged_arms_are_non_null_only_if_both_were() {
    for (ty, choose, taken) in [BRANCH, SWITCH] {
        let text = format!(
            r#"target = "aarch64-apple-darwin"
func @f(%c: {ty}, %p: ptr) -> i64 {{
bb0:
  {choose}
bb1:
  %a: ptr [nonnull] = load %p, align 8
  jmp bb3
bb2:
  %b: ptr = load %p, align 8
  jmp bb3
bb4:
  %other: i64 = const.i64 5
  ret %other
bb3:
  %r: ptr = phi [bb1: %a], [bb2: %b]
  %null: ptr = const_zero
  %is: i1 = icmp.eq %r, %null
  %wide: i64 = zext %is
  ret %wide
}}
func @main() -> i64 {{
  slot %s0: size 8, align 8
bb0:
  {taken}
  %x: ptr = slot_addr %s0
  %null: ptr = const_zero
  store %x, %null, align 8
  %r: i64 = call @f(%taken, %x)
  ret %r
}}
"#
        );
        let mut passes = pipeline();
        passes.add_function_pass(CfgSimplifyPass);
        passes.add_function_pass(InstCombinePass);
        assert_folded_alike(&text, passes);
    }
}

#[test]
fn merged_arms_keep_alias_scopes_only_if_both_had_them() {
    for (ty, choose, taken) in [BRANCH, SWITCH] {
        let text = format!(
            r#"target = "aarch64-apple-darwin"
func @exclusive(%p: ptr [noalias nonnull], %q: ptr [noalias nonnull]) -> i64 [cc=rust linkage=internal] {{
bb0:
  %one: i64 = const.i64 1
  %two: i64 = const.i64 2
  store %q, %one, align 8
  store %p, %two, align 8
  %v: i64 = load %q, align 8
  ret %v
}}
func @f(%c: {ty}, %p: ptr, %q: ptr) -> i64 {{
bb0:
  {choose}
bb1:
  %a: i64 = call @exclusive(%p, %q)
  jmp bb3
bb2:
  %one: i64 = const.i64 1
  %two: i64 = const.i64 2
  store %q, %one, align 8
  store %p, %two, align 8
  %b: i64 = load %q, align 8
  jmp bb3
bb4:
  %other: i64 = const.i64 5
  ret %other
bb3:
  %r: i64 = phi [bb1: %a], [bb2: %b]
  ret %r
}}
func @main() -> i64 {{
  slot %s0: size 8, align 8
bb0:
  {taken}
  %x: ptr = slot_addr %s0
  %r: i64 = call @f(%taken, %x, %x)
  ret %r
}}
"#
        );
        let mut passes = pipeline();
        passes.add_module_pass(InlinePass);
        passes.add_function_pass(CfgSimplifyPass);
        passes.add_function_pass(GvnPass);
        assert_folded_alike(&text, passes);
    }
}

#[test]
fn merged_cold_errors_are_non_null_only_if_all_were() {
    for codes in [[7, 7, 7], [7, 8, 9]] {
        let error = |bb: usize, code: i32, promise: &str| {
            format!(
                "bb{bb} [cold]:\n  %p{bb}: ptr{promise} = load %place, align 8\n  %c{bb}: i64 = const.i64 {code}\n  \
                 %e{bb}: i64 = call @report(%p{bb}, %c{bb})\n  jmp bb5\n"
            )
        };
        let text = format!(
            r#"target = "aarch64-apple-darwin"
extern func @report(ptr, i64) -> i64 [cc=c linkage=external vis=default]
func @f(%which: i64, %place: ptr) -> i64 {{
bb0:
  switch %which, default bb4 [0 -> bb1, 1 -> bb2, 2 -> bb3]
{}{}{}bb4:
  %fine: i64 = const.i64 0
  ret %fine
bb5:
  %r: i64 = phi [bb1: %e1], [bb2: %e2], [bb3: %e3]
  ret %r
}}
"#,
            error(1, codes[0], " [nonnull]"),
            error(2, codes[1], ""),
            error(3, codes[2], " [nonnull]"),
        );
        let mut module = parse(&text);
        let config = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
        let func = module.functions.iter_mut().find(|f| f.name == "f").unwrap();
        MergeColdPanicsPass
            .run(func, None, &config, &mut FunctionAnalysisCache::new())
            .unwrap();
        verify_module(&module).unwrap();
        let func = module.functions.iter().find(|f| f.name == "f").unwrap();
        let loads: Vec<_> = (0..func.blocks.len())
            .flat_map(|bb| func.block_insts(wz_ir::BlockId::from_usize(bb)))
            .map(|iid| func.insts[iid.index()])
            .filter(|inst| inst.op == Opcode::Load)
            .collect();
        assert_eq!(loads.len(), 1, "the errors were not merged");
        assert!(
            !func.values[loads[0].result.index()]
                .flags
                .contains(ValueFlags::NON_NULL)
        );
    }
}
