use wz_ir::{Module, Opcode, parse_module, verify_module};
use wz_target::OptLevel;

use super::FreshCopyPass;
use crate::analysis::CfgInfo;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

/// Copies `%n` bytes from a loaded address into the memory `alloc` returns, through the jumps
/// and the unused address that inlined iterators leave behind, with `before` ahead of the load.
fn copy_into(alloc: &str, before: &str) -> Module {
    let text = format!(
        r#"target = "aarch64-apple-darwin"
extern func @__rust_alloc(i64, i64) -> ptr [cc=rust linkage=external vis=default]
extern func @pool(i64, i64) -> ptr [cc=rust linkage=external vis=default]
extern func @keep(ptr) [cc=rust linkage=external vis=default]
func @copied(%holder: ptr [nonnull], %n: i64) -> ptr {{
bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %raw: ptr = call @{alloc}(%n, %one)
{before}  %src: ptr = load %holder, align 8
  jmp bb1
bb1:
  %unused: i64 = ptrtoint %raw
  jmp bb2
bb2:
  %i: i64 = phi [bb1: %zero], [bb7: %next]
  jmp bb3
bb3:
  %more: i1 = icmp.ult %i, %n
  br %more, bb4, bb8
bb4:
  jmp bb5
bb5:
  %from: ptr = ptr_offset %src, %i
  %to: ptr = ptr_offset %raw, %i
  jmp bb6
bb6:
  %byte: i8 = load %from, align 1
  store %to, %byte, align 1
  jmp bb7
bb7:
  %next: i64 = add.wrap %i, %one
  jmp bb2
bb8:
  ret %raw
}}
"#
    );
    parse_module(&text).unwrap_or_else(|err| panic!("{err:?}\n{text}"))
}

fn config(module: &Module) -> OptPipelineConfig {
    OptPipelineConfig::for_level(OptLevel::Aggressive, module.target)
}

fn optimised(before: &Module) -> Module {
    let mut module = before.clone();
    FreshCopyPass
        .run(
            &mut module.functions[0],
            Some(before),
            &config(before),
            &mut FunctionAnalysisCache::new(),
        )
        .unwrap();
    verify_module(&module).unwrap();
    module
}

fn count(module: &Module, op: Opcode) -> usize {
    let func = &module.functions[0];
    CfgInfo::compute(func)
        .rpo()
        .iter()
        .flat_map(|&bb| func.block_insts(bb))
        .filter(|iid| func.insts[iid.index()].op == op)
        .count()
}

#[test]
fn a_copy_into_a_new_allocation_is_found_before_the_ir_is_clean() {
    let module = optimised(&copy_into("__rust_alloc", ""));
    assert_eq!(count(&module, Opcode::Memcpy), 1);
    assert_eq!(count(&module, Opcode::Store), 0);
}

#[test]
fn a_function_without_a_copy_to_lower_is_left_as_it_is() {
    for before in [
        copy_into("pool", ""),
        copy_into("__rust_alloc", "  call @keep(%raw)\n"),
    ] {
        let after = optimised(&before);
        assert_eq!(count(&after, Opcode::Memcpy), 0);
        assert_eq!(
            wz_ir::print::print_function(&after, &after.functions[0]),
            wz_ir::print::print_function(&before, &before.functions[0]),
        );
    }
}
