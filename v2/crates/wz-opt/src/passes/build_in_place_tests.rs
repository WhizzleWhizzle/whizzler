use wz_ir::{Module, Opcode, parse_module, verify_module};
use wz_target::OptLevel;

use super::BuildInPlacePass;
use crate::analysis::CfgInfo;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

/// Fills a slot with a count and `%value`'s 32 bytes, allocates, and copies the slot over.
/// `between` runs after the slot is filled, `after` once it was copied.
fn boxed(value: &str, between: &str, after: &str) -> Module {
    let text = format!(
        r#"target = "aarch64-apple-darwin"
extern func @take(i64) -> ptr [cc=c linkage=external vis=default]
extern func @look(ptr) [cc=rust linkage=external vis=default]
func @boxed(%value: ptr [{value}], %other: ptr [nonnull]) -> ptr {{
  slot %s0: size 40, align 8
bb0:
  %null: ptr = const_zero
  %one: i64 = const.i64 1
  %eight: i64 = const.i64 8
  %rest: i64 = const.i64 32
  %all: i64 = const.i64 40
  %local: ptr = slot_addr %s0
  store %local, %one, align 8
  %inner: ptr = ptr_offset %local, %eight
  memcpy %inner, %value, %rest, align 8
{between}  %new: ptr = call @take(%all)
  %failed: i1 = icmp.eq %new, %null
  br %failed, bb1, bb2
bb1:
  trap.abort
bb2:
  memcpy %new, %local, %all, align 8
{after}  ret %new
}}
"#
    );
    parse_module(&text).unwrap_or_else(|err| panic!("{err:?}\n{text}"))
}

/// Runs the pass and returns how many copies are left and whether the slot is still used.
fn left_over(before: &Module) -> (usize, bool) {
    let mut module = before.clone();
    let config = OptPipelineConfig::for_level(OptLevel::Aggressive, before.target);
    BuildInPlacePass
        .run(
            &mut module.functions[0],
            Some(before),
            &config,
            &mut FunctionAnalysisCache::new(),
        )
        .unwrap();
    verify_module(&module).unwrap();
    let func = &module.functions[0];
    let slot_values: Vec<_> = func
        .insts
        .iter()
        .filter(|inst| matches!(inst.op, Opcode::AddrOfSlot))
        .map(|inst| inst.result)
        .collect();
    let mut copies = 0;
    let mut slot_used = false;
    for &block in CfgInfo::compute(func).rpo() {
        for iid in func.block_insts(block) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            copies += usize::from(inst.op == Opcode::Memcpy);
            slot_used |= matches!(inst.op, Opcode::Store | Opcode::Memcpy)
                && slot_values.iter().any(|value| ops[..2].contains(&value.raw()));
        }
    }
    (copies, slot_used)
}

#[test]
fn an_owned_value_goes_straight_into_the_allocation() {
    assert_eq!(left_over(&boxed("nonnull noalias", "", "")), (1, false));
}

#[test]
fn a_value_others_can_reach_is_copied_before_the_call() {
    assert_eq!(left_over(&boxed("nonnull", "", "")), (2, true));
}

#[test]
fn a_source_that_changes_after_its_copy_is_read_in_time() {
    let changed = "  store %value, %one, align 8\n";
    assert_eq!(left_over(&boxed("nonnull noalias", changed, "")), (2, true));
}

#[test]
fn a_slot_that_is_read_again_keeps_its_value() {
    let read = "  %again: i64 = load %local, align 8\n  store %other, %again, align 8\n";
    assert_eq!(left_over(&boxed("nonnull noalias", "", read)), (2, true));
}

#[test]
fn a_slot_that_a_call_sees_is_left_alone() {
    let seen = "  call @look(%local)\n";
    assert_eq!(left_over(&boxed("nonnull noalias", seen, "")), (2, true));
}
