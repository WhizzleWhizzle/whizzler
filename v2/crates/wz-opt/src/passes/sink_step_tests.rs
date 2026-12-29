use wz_ir::{BlockId, Module, Opcode, parse_module, verify_module};
use wz_target::OptLevel;

use super::SinkStepPass;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

/// Walks `%end` items; `early` runs right after the step in the header.
fn walk(early: &str) -> Module {
    let text = format!(
        r#"target = "aarch64-apple-darwin"
extern func @see(i64) [cc=rust linkage=external vis=default]
func @walk(%items: ptr [nonnull], %end: i64) {{
bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %three: i64 = const.i64 3
  jmp bb1
bb1:
  %i: i64 = phi [bb0: %zero], [bb3: %next]
  %next: i64 = add.wrap %i, %one
{early}  %bytes: i64 = shl %i, %three
  %place: ptr = ptr_offset %items, %bytes
  %item: i64 = load %place, align 8
  %skip: i1 = icmp.eq %item, %zero
  br %skip, bb3, bb2
bb2:
  call @see(%item)
  jmp bb3
bb3:
  %done: i1 = icmp.eq %next, %end
  br %done, bb4, bb1
bb4:
  ret
}}
"#
    );
    parse_module(&text).unwrap_or_else(|err| panic!("{err:?}\n{text}"))
}

/// The block that steps the counter once the pass has run.
fn step_block(before: &Module) -> BlockId {
    let mut module = before.clone();
    let config = OptPipelineConfig::for_level(OptLevel::Aggressive, before.target);
    SinkStepPass
        .run(
            &mut module.functions[0],
            None,
            &config,
            &mut FunctionAnalysisCache::new(),
        )
        .unwrap();
    verify_module(&module).unwrap();
    let func = &module.functions[0];
    (0..func.blocks.len())
        .map(BlockId::from_usize)
        .find(|&block| {
            func.block_insts(block)
                .any(|iid| func.insts[iid.index()].op == Opcode::Add)
        })
        .unwrap()
}

#[test]
fn a_step_only_the_latch_needs_moves_there() {
    assert_eq!(step_block(&walk("")), BlockId::new(3));
}

#[test]
fn a_step_something_else_needs_stays() {
    assert_eq!(step_block(&walk("  call @see(%next)\n")), BlockId::new(1));
}
