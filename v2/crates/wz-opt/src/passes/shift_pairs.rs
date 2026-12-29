//! Keeps the two halves of a field extraction together (AArch64 `-O3`).
//!
//! `(x << 16) >> 16` is one `sbfx` or `ubfx` when both shifts are in one block and the left one
//! has no other use. Value numbering shares the left shift between branches, or it is computed
//! ahead of a check that the right shift waits for, and each half becomes an instruction. Every
//! right shift gets its own left shift back here.

use wz_ir::{BlockId, Function, InstId, Module, Opcode, ValueFlags, ValueId};
use wz_target::{Arch, OptLevel};

use crate::passes::util::{batch_unlink_insts_clean, const_int_of, for_each_inst_value_use};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

pub(crate) struct ShiftPairsPass;

impl FunctionPass for ShiftPairsPass {
    fn name(&self) -> &'static str {
        "shift-pairs"
    }

    fn run(
        &self,
        func: &mut Function,
        _: Option<&Module>,
        cfg: &OptPipelineConfig,
        _: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        let is_wanted = cfg.level == OptLevel::Aggressive
            && cfg.target.target.arch == Arch::AArch64
            && !crate::optimize_for_size(cfg.level);
        if is_wanted && pair_up(func) {
            Ok(PreservedAnalyses::CFG)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn pair_up(func: &mut Function) -> bool {
    let users = users_of_left_shifts(func);
    let mut dead = Vec::new();
    for (left, users) in users {
        let is_paired = users.len() == 1 && block_of(func, users[0]) == block_of(func, left);
        if users.is_empty() || is_paired {
            continue;
        }
        if !users.iter().all(|&right| {
            is_extraction(func, left, right) && !merges_into_its_user(func, right)
        }) {
            continue;
        }
        for right in users {
            give_own_left_shift(func, left, right);
        }
        dead.push(left);
    }
    batch_unlink_insts_clean(func, &dead);
    !dead.is_empty()
}

/// Every constant left shift with the instructions that use it, in block order.
fn users_of_left_shifts(func: &Function) -> Vec<(InstId, Vec<InstId>)> {
    let mut shifts: Vec<(InstId, Vec<InstId>)> = Vec::new();
    let mut slot_of = vec![u32::MAX; func.values.len()];
    for_each_live_inst(func, |iid| {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Shl && shift_amount(func, iid).is_some() {
            slot_of[inst.result.index()] = shifts.len() as u32;
            shifts.push((iid, Vec::new()));
        }
    });
    if !shifts.is_empty() {
        for_each_live_inst(func, |iid| {
            for_each_inst_value_use(func, &func.insts[iid.index()], |v| {
                if let Some(&slot) = slot_of.get(v.index())
                    && slot != u32::MAX
                {
                    shifts[slot as usize].1.push(iid);
                }
            });
        });
    }
    shifts
}

fn for_each_live_inst(func: &Function, mut visit: impl FnMut(InstId)) {
    for bi in 0..func.blocks.len() {
        func.block_insts(BlockId::from_usize(bi)).for_each(&mut visit);
    }
}

fn block_of(func: &Function, iid: InstId) -> BlockId {
    func.inst_links[iid.index()].block
}

/// The constant amount of a 32-bit or 64-bit shift.
fn shift_amount(func: &Function, iid: InstId) -> Option<u128> {
    let inst = func.insts[iid.index()];
    let bits = func.value_type(inst.result)?.int_bits()?;
    let &[_, amount] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let (amount, _) = const_int_of(func, ValueId::new(amount))?;
    (matches!(bits, 32 | 64) && amount > 0 && amount < u128::from(bits)).then_some(amount)
}

fn is_extraction(func: &Function, left: InstId, right: InstId) -> bool {
    let inst = func.insts[right.index()];
    matches!(inst.op, Opcode::AShr | Opcode::LShr)
        && func.inst_raw_operands(&inst)[0] == func.insts[left.index()].result.raw()
        && shift_amount(func, left) <= shift_amount(func, right)
}

/// Whether the right shift is likely to disappear into the shifted operand of an addition,
/// comparison or logical instruction, where a shared left shift costs less than one each.
fn merges_into_its_user(func: &Function, right: InstId) -> bool {
    let result = func.insts[right.index()].result;
    let mut users = Vec::new();
    for iid in func.block_insts(block_of(func, right)) {
        for_each_inst_value_use(func, &func.insts[iid.index()], |v| {
            if v == result {
                users.push(iid);
            }
        });
    }
    let &[user] = &users[..] else {
        return false;
    };
    let user = func.insts[user.index()];
    let takes_shifted_operand = matches!(
        user.op,
        Opcode::Add | Opcode::Sub | Opcode::And | Opcode::Or | Opcode::Xor | Opcode::ICmp
    );
    let &[first, second] = func.inst_raw_operands(&user) else {
        return false;
    };
    let other_is_shifted = || {
        let other = ValueId::new(second);
        func.value_meta(other)
            .and_then(|meta| func.insts.get(meta.def as usize))
            .is_some_and(|def| def.result == other && matches!(def.op, Opcode::AShr | Opcode::LShr))
    };
    takes_shifted_operand && !(first == result.raw() && other_is_shifted())
}

fn give_own_left_shift(func: &mut Function, left: InstId, right: InstId) {
    let mut own = func.insts[left.index()];
    let ops: Vec<u32> = func.inst_raw_operands(&own).to_vec();
    let ty = func.value_type(own.result).unwrap();
    own.result = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    (own.ops_start, own.ops_len) = func.push_operands(&ops);
    func.insert_inst_before(right, own);
    let start = func.insts[right.index()].ops_start as usize;
    func.operand_pool[start] = own.result.raw();
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        BlockId, CallingConv, FunctionBuilder, ICmpPred, InstFlags, InterpConfig, InterpValue,
        ModuleBuilder, Opcode, TargetSpec, TypeId, ValueId,
    };
    use wz_target::OptLevel;

    use super::ShiftPairsPass;
    use crate::fuzz::diff_check_pass;
    use crate::pipeline::OptPipelineConfig;

    /// Shifts left in the entry block and returns the number of left shifts there and behind the
    /// branch once `then` and `other` have used the result.
    fn left_shifts(
        then: impl Fn(&mut FunctionBuilder<'_>, ValueId, ValueId) -> ValueId,
        other: impl Fn(&mut FunctionBuilder<'_>, ValueId, ValueId) -> ValueId,
    ) -> [usize; 3] {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let params = vec![TypeId::I64, TypeId::I64];
        let fid = mb.declare_function("f", params, vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let (x, y) = (b.param(0), b.param(1));
        let [entry, then_block, other_block] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let sixteen = b.const_int(TypeId::I64, 16);
        let left = b.binop(Opcode::Shl, InstFlags::NONE, x, sixteen);
        let less = b.icmp(ICmpPred::Slt, x, y);
        b.branch(less, then_block, other_block);
        b.switch_to_block(then_block);
        let result = then(&mut b, left, y);
        b.ret(&[result]);
        b.switch_to_block(other_block);
        let result = other(&mut b, left, y);
        b.ret(&[result]);
        b.finish();
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut counts = [0; 3];
        for (x, y) in [(5, 9), (9, 5), (1 << 47, 0), (u64::MAX, 3), (0x1234_8000_0000_0001, 7)] {
            let args = [x, y].map(|v| InterpValue::Int { bits: u128::from(v), width: 64 });
            let config = InterpConfig::default();
            let after = diff_check_pass(&module, &ShiftPairsPass, fid, &args, cfg.clone(), config);
            let after = after.unwrap();
            let func = after.defined_func(fid).unwrap();
            counts = std::array::from_fn(|bi| {
                func.block_insts(BlockId::from_usize(bi))
                    .filter(|iid| func.insts[iid.index()].op == Opcode::Shl)
                    .count()
            });
        }
        counts
    }

    fn right(b: &mut FunctionBuilder<'_>, op: Opcode, left: ValueId, amount: u128) -> ValueId {
        let amount = b.const_int(TypeId::I64, amount);
        b.binop(op, InstFlags::NONE, left, amount)
    }

    #[test]
    fn every_right_shift_gets_its_own_left_shift() {
        let counts = left_shifts(
            |b, left, _| right(b, Opcode::AShr, left, 16),
            |b, left, _| right(b, Opcode::LShr, left, 40),
        );
        assert_eq!(counts, [0, 1, 1]);
    }

    #[test]
    fn a_left_shift_with_another_use_stays() {
        let counts = left_shifts(|b, left, _| right(b, Opcode::AShr, left, 16), |_, left, _| left);
        assert_eq!(counts, [1, 0, 0]);
    }

    #[test]
    fn a_right_shift_that_keeps_low_zeros_leaves_the_left_shift() {
        let counts = left_shifts(
            |b, left, _| right(b, Opcode::AShr, left, 8),
            |b, left, _| right(b, Opcode::AShr, left, 16),
        );
        assert_eq!(counts, [1, 0, 0]);
    }

    #[test]
    fn a_right_shift_that_becomes_a_shifted_operand_leaves_the_left_shift() {
        let counts = left_shifts(
            |b, left, y| {
                let field = right(b, Opcode::AShr, left, 16);
                b.add(y, field)
            },
            |b, left, _| right(b, Opcode::AShr, left, 16),
        );
        assert_eq!(counts, [1, 0, 0]);
    }
}
