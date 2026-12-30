//! Lets a remainder and a later division by the same constant share one quotient.
//!
//! `x % 10` computes `x / 10` on the way. When the division itself comes in a later block, as in
//! a loop that writes digits, value numbering meets the remainder first and has nothing to reuse.

use wz_ir::{BlockId, Function, InstFlags, InstId, Opcode, TypeId, ValueId};

use super::gvn_side_block::{forget_all_facts, move_before};
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{const_int_of, sign_extend_bits};

/// Remainders one function is searched for.
const MAX_REMAINDERS: usize = 32;

struct Division {
    inst: InstId,
    block: BlockId,
    by: ValueId,
    key: (bool, TypeId, ValueId, u128),
}

/// Moves each division next to the remainder that always runs before it.
pub(super) fn hoist_to_remainders(func: &mut Function, flow: &CfgInfo, dom: &DomTree) -> bool {
    let mut remainders = Vec::new();
    let mut divisions = Vec::new();
    for &block in flow.rpo() {
        for iid in func.block_insts(block) {
            match func.insts[iid.index()].op {
                Opcode::URem | Opcode::SRem => remainders.extend(by_constant(func, iid, block)),
                Opcode::UDiv | Opcode::SDiv => divisions.extend(by_constant(func, iid, block)),
                _ => {}
            }
        }
    }
    remainders.truncate(MAX_REMAINDERS);
    let mut changed = false;
    for remainder in &remainders {
        let shares = |division: &&Division| {
            division.key == remainder.key && dom.dominates(remainder.block, division.block)
        };
        let known = divisions.iter().any(|division| {
            division.key == remainder.key && dom.dominates(division.block, remainder.block)
        });
        let Some(division) = divisions.iter().find(shares).filter(|_| !known) else {
            continue;
        };
        hoist(func, division, remainder);
        let moved = division.inst;
        divisions
            .iter_mut()
            .filter(|division| division.inst == moved)
            .for_each(|division| division.block = remainder.block);
        changed = true;
    }
    changed
}

fn by_constant(func: &Function, inst: InstId, block: BlockId) -> Option<Division> {
    let operation = func.insts[inst.index()];
    let ops = func.inst_raw_operands(&operation);
    let (value, by) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let (constant, bits) = const_int_of(func, by)?;
    let signed = matches!(operation.op, Opcode::SDiv | Opcode::SRem);
    let multiplies = if signed {
        let constant = sign_extend_bits(constant, bits);
        constant != 0 && constant != -1 && !constant.unsigned_abs().is_power_of_two()
    } else {
        constant != 0 && !constant.is_power_of_two()
    };
    let ty = func.value_type(operation.result)?;
    multiplies.then_some(Division { inst, block, by, key: (signed, ty, value, constant) })
}

fn hoist(func: &mut Function, division: &Division, remainder: &Division) {
    let inst = &mut func.insts[division.inst.index()];
    inst.flags = InstFlags(inst.flags.raw() & !InstFlags::EXACT.raw());
    let (result, start) = (inst.result, inst.ops_start as usize);
    func.operand_pool[start + 1] = remainder.by.raw();
    forget_all_facts(func, result);
    move_before(func, division.inst, remainder.inst);
}

#[cfg(test)]
mod tests {
    use wz_ir::{InterpConfig, InterpValue, Opcode, parse_module};
    use wz_target::OptLevel;

    use crate::analysis::CfgInfo;
    use crate::fuzz::diff_check_pass;
    use crate::passes::GvnPass;
    use crate::pipeline::OptPipelineConfig;

    /// Counts the divisions and remainders left when `%x` is divided `where` after its remainder.
    fn left_over(last: &str, inputs: &[u64]) -> usize {
        let text = format!(
            r#"target = "aarch64-apple-darwin"
func @digits(%x: i64) -> i64 {{
bb0:
  %zero: i64 = const.i64 0
  %five: i64 = const.i64 5
  %ten: i64 = const.i64 10
  %digit: i64 = urem %x, %ten
  %small: i1 = icmp.ult %digit, %five
  br %small, bb1, bb2
bb1:
  %again: i64 = const.i64 10
  %rest: i64 = udiv {last}
  %sum: i64 = add.wrap %rest, %digit
  ret %sum
bb2:
  ret %digit
}}
"#
        );
        let module = parse_module(&text).unwrap_or_else(|err| panic!("{err:?}"));
        let config = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
        let mut left = 0;
        for &x in inputs {
            let args = [InterpValue::Int { bits: u128::from(x), width: 64 }];
            let id = module.find_func_by_name("digits").unwrap();
            let after =
                diff_check_pass(&module, &GvnPass, id, &args, config.clone(), InterpConfig::default())
                    .unwrap();
            let func = after.defined_func(id).unwrap();
            left = CfgInfo::compute(func)
                .rpo()
                .iter()
                .flat_map(|&block| func.block_insts(block))
                .filter(|iid| {
                    matches!(func.insts[iid.index()].op, Opcode::UDiv | Opcode::URem)
                })
                .count();
        }
        left
    }

    #[test]
    fn a_division_in_a_later_block_shares_the_quotient() {
        assert_eq!(left_over("%x, %again", &[0, 7, 12, 1_234_567, u64::MAX]), 1);
    }

    #[test]
    fn a_division_of_something_else_stays() {
        assert_eq!(left_over("%digit, %again", &[0, 7, 12, u64::MAX]), 2);
    }
}
