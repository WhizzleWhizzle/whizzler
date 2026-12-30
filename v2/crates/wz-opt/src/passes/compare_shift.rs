//! Gives a compare its own copy of a shifted operand when every other reader of the shift runs in
//! another block.
//!
//! `cmp x1, x0, lsr #48` shifts for free, but only a shift with no other reader folds into it. With
//! the copy the compare folds, and `SinkColdDefsPass` moves the original into the arm that reads it.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use super::util::{const_int_of, for_each_inst_value_use};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

pub(crate) struct CompareShiftPass;

impl FunctionPass for CompareShiftPass {
    fn name(&self) -> &'static str {
        "compare-shift"
    }

    fn run(
        &self,
        func: &mut Function,
        _: Option<&Module>,
        cfg: &OptPipelineConfig,
        _: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || cfg.target.target.arch != Arch::AArch64
        {
            return Ok(PreservedAnalyses::ALL);
        }
        Ok(if copy_shifts_into_compares(func) {
            PreservedAnalyses::CFG
        } else {
            PreservedAnalyses::ALL
        })
    }
}

/// How the shift of one compare is read: `local` counts the readers in the block of the shift.
#[derive(Default)]
struct Readers {
    local: u32,
    total: u32,
}

fn copy_shifts_into_compares(func: &mut Function) -> bool {
    let compares: Vec<(InstId, usize)> = (0..func.blocks.len())
        .filter_map(|bb| compare_of_branch(func, BlockId::from_usize(bb)))
        .filter_map(|compare| Some((compare, shifted_operand(func, compare)?)))
        .collect();
    if compares.is_empty() {
        return false;
    }
    let mut readers: FxHashMap<ValueId, Readers> =
        compares.iter().map(|&(compare, side)| (operand(func, compare, side), Readers::default())).collect();
    count_readers(func, &mut readers);

    let mut changed = false;
    for (compare, side) in compares {
        let shift = operand(func, compare, side);
        let read = &readers[&shift];
        if read.local == 1 && read.total > 1 {
            copy_before(func, compare, side);
            changed = true;
        }
    }
    changed
}

/// The compare that decides the branch at the end of `bb`, when it is in `bb` too.
fn compare_of_branch(func: &Function, bb: BlockId) -> Option<InstId> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() || func.insts[last.index()].op != Opcode::Branch {
        return None;
    }
    let cond = ValueId::new(*func.inst_raw_operands(&func.insts[last.index()]).first()?);
    let compare = defining_inst(func, cond)?;
    (func.insts[compare.index()].op == Opcode::ICmp && func.inst_links[compare.index()].block == bb)
        .then_some(compare)
}

/// Which operand of `compare` is a shift by a constant in the same block that would fold. The other
/// one has to need a register anyway, or an immediate would already take its place.
fn shifted_operand(func: &Function, compare: InstId) -> Option<usize> {
    let block = func.inst_links[compare.index()].block;
    (0..2).find(|&side| {
        let other = operand(func, compare, 1 - side);
        !const_int_of(func, other).is_some_and(|(value, bits)| is_compare_immediate(value, bits))
            && defining_inst(func, operand(func, compare, side))
                .is_some_and(|def| func.inst_links[def.index()].block == block && is_constant_shift(func, def))
    })
}

fn is_constant_shift(func: &Function, def: InstId) -> bool {
    let inst = func.insts[def.index()];
    let &[value, amount] = func.inst_raw_operands(&inst) else {
        return false;
    };
    matches!(inst.op, Opcode::Shl | Opcode::LShr | Opcode::AShr)
        && matches!(func.value_type(inst.result), Some(TypeId::I32 | TypeId::I64))
        && const_int_of(func, ValueId::new(value)).is_none()
        && const_int_of(func, ValueId::new(amount)).is_some_and(|(by, bits)| (1..u128::from(bits)).contains(&by))
}

/// Whether `cmp` or `cmn` takes `value` as an immediate: 12 bits, or 12 bits times 4096.
fn is_compare_immediate(value: u128, bits: u8) -> bool {
    let mask = if bits >= 128 { u128::MAX } else { (1 << bits) - 1 };
    [value & mask, value.wrapping_neg() & mask]
        .iter()
        .any(|v| *v < 4096 || (v % 4096 == 0 && *v < 4096 * 4096))
}

/// A phi reads its value at the end of the block it comes from.
fn count_readers(func: &Function, readers: &mut FxHashMap<ValueId, Readers>) {
    let home = |value| defining_inst(func, value).map(|def| func.inst_links[def.index()].block);
    for bb in (0..func.blocks.len()).map(BlockId::from_usize) {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            let mut read = |at, value| {
                if let Some(readers) = readers.get_mut(&value) {
                    readers.total += 1;
                    readers.local += u32::from(home(value) == Some(at));
                }
            };
            if inst.op == Opcode::Phi {
                func.for_each_phi_incoming(inst, read);
            } else {
                for_each_inst_value_use(func, inst, |value| read(bb, value));
            }
        }
    }
}

fn operand(func: &Function, inst: InstId, side: usize) -> ValueId {
    ValueId::new(func.inst_raw_operands(&func.insts[inst.index()])[side])
}

fn defining_inst(func: &Function, value: ValueId) -> Option<InstId> {
    let meta = func.value_meta(value)?;
    (!meta.flags.contains(ValueFlags::IS_PARAM)).then(|| InstId::new(meta.def))
}

fn copy_before(func: &mut Function, compare: InstId, side: usize) {
    let shift = operand(func, compare, side);
    let Some(def) = defining_inst(func, shift) else { return };
    let inst = func.insts[def.index()];
    let ty = func.values[shift.index()].ty;
    let copied: Vec<u32> = func.inst_raw_operands(&inst).to_vec();
    let (ops_start, ops_len) = func.push_operands(&copied);
    let result = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    func.insert_inst_before(
        compare,
        Inst { op: inst.op, flags: InstFlags::NONE, aux: inst.aux, ops_len, ops_start, result },
    );
    let mut compared = [operand(func, compare, 0).raw(), operand(func, compare, 1).raw()];
    compared[side] = result.raw();
    let (ops_start, _) = func.push_operands(&compared);
    func.insts[compare.index()].ops_start = ops_start;
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{FuncId, InterpConfig, InterpValue, Interpreter, parse_module, verify_module};

    /// Runs the pass on `body`, checks that the results stay the same and counts the shifts left.
    fn shifts_after(body: &str) -> usize {
        let source = format!(
            "target = \"aarch64-apple-darwin\"\nfunc @f(%x: i64, %y: i64) -> i64 {{\n{body}\n}}"
        );
        let original = parse_module(&source).unwrap();
        let mut module = original.clone();
        let id = FuncId::new(0);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
        let func = module.defined_func_mut(id).unwrap();
        CompareShiftPass.run(func, None, &cfg, &mut FunctionAnalysisCache::new()).unwrap();
        verify_module(&module).unwrap();
        for x in [0, 0xffff_0000_0000_0001, 0x1234_0000_0000_0000, u128::from(u64::MAX)] {
            for y in [0, 0xffff, 0x1234] {
                let args = [InterpValue::int(x, 64), InterpValue::int(y, 64)];
                let result = |m: &Module| {
                    let outcome = Interpreter::new(m, InterpConfig::default()).run(id, &args);
                    outcome.ok().map(|outcome| outcome.status)
                };
                let before = result(&original);
                assert!(before.is_none() || before == result(&module), "{x:#x} {y:#x}");
            }
        }
        let func = module.defined_func(id).unwrap();
        (0..func.blocks.len())
            .flat_map(|bb| func.block_insts(BlockId::from_usize(bb)))
            .filter(|iid| matches!(func.insts[iid.index()].op, Opcode::LShr | Opcode::Shl | Opcode::AShr))
            .count()
    }

    fn tag_check(shift: &str, tag: &str, extra: &str, arm: &str) -> usize {
        shifts_after(&format!(
            "bb0:
  %k: i64 = const.i64 48
  %t: i64 = {tag}
  %s: i64 = {shift}
  {extra}
  %e: i1 = icmp.eq %s, %t
  br %e, bb1, bb2
bb1:
  ret %x
bb2:
  %r: i64 = add.wrap {arm}, %y
  ret %r"
        ))
    }

    const NO_EXTRA: &str = "%z: i64 = xor %x, %y";

    #[test]
    fn a_compare_gets_its_own_shift_when_only_other_blocks_read_it() {
        assert_eq!(tag_check("lshr %x, %k", "const.i64 65535", NO_EXTRA, "%s"), 2);
        assert_eq!(tag_check("ashr %x, %k", "xor %y, %k", NO_EXTRA, "%s"), 2);
        assert_eq!(tag_check("shl.wrap %x, %k", "xor %y, %k", NO_EXTRA, "%s"), 2);
    }

    #[test]
    fn a_shift_that_would_not_pay_stays_shared() {
        let shift = "lshr %x, %k";
        assert_eq!(tag_check(shift, "const.i64 65535", NO_EXTRA, "%x"), 1);
        assert_eq!(tag_check(shift, "const.i64 7", NO_EXTRA, "%s"), 1);
        assert_eq!(tag_check(shift, "const.i64 32768", NO_EXTRA, "%s"), 1);
        assert_eq!(tag_check(shift, "const.i64 -7", NO_EXTRA, "%s"), 1);
        assert_eq!(tag_check(shift, "const.i64 65535", "%z: i64 = xor %s, %y", "%s"), 1);
        assert_eq!(tag_check("lshr %x, %y", "const.i64 65535", NO_EXTRA, "%s"), 1);
        assert_eq!(tag_check("lshr %k, %k", "const.i64 65535", NO_EXTRA, "%s"), 1);
    }

    #[test]
    fn a_shift_read_at_the_end_of_its_block_stays_shared() {
        let text = "bb0:
  %k: i64 = const.i64 48
  %t: i64 = const.i64 65535
  %s: i64 = lshr %x, %k
  %e: i1 = icmp.eq %s, %t
  br %e, bb1, bb2
bb1:
  jmp bb2
bb2:
  %r: i64 = phi [bb0: %s], [bb1: %y]
  ret %r";
        assert_eq!(shifts_after(text), 1);
    }
}
