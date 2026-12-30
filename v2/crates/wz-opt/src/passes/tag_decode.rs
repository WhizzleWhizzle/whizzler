//! Compares a packed tag with the one value it can have instead of with a number decoded from it.
//!
//! A NaN-boxed or bit-packed enum first rules out some tags and then assembles a variant number
//! out of a few scattered bits of the rest: `tag != 0xffff`, `tag & 0x7fff >= 0x7ff9`,
//! `(tag & 7) | ((tag >> 12) & 8) == 3`. Under the first two checks only `tag == 0x7ffb` passes
//! the third, so the number never has to be assembled. When a failed check leads to the same place
//! as a failed compare, the check is not needed either.

use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::OptLevel;

use super::tag_phis::{merged_values_from, same_values};
use super::util::{const_int_of, insert_const_int_before, mask_bits};
use crate::analysis::{CfgInfo, DomTree};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

const MAX_DEPTH: u8 = 8;
const MAX_TAG_BITS: u8 = 16;
const MAX_CHECKS: usize = 8;
const MAX_CASES: usize = 3;
const MAX_REPEATED_INSTS: usize = 16;

pub(crate) struct TagDecodePass;

impl FunctionPass for TagDecodePass {
    fn name(&self) -> &'static str {
        "tag-decode"
    }

    fn run(
        &self,
        func: &mut Function,
        _: Option<&Module>,
        cfg: &OptPipelineConfig,
        _: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        let is_enabled = matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive);
        if !is_enabled || crate::optimize_for_size(cfg.level) || !compare_decoded_tags(func) {
            return Ok(PreservedAnalyses::ALL);
        }
        Ok(PreservedAnalyses::NONE)
    }
}

/// A value whose bits are constants or bits of `root`.
struct Decoded {
    root: ValueId,
    /// Per result bit, lowest first.
    bits: Vec<BitSource>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BitSource {
    Constant(bool),
    Root(u8),
}

/// The bits of a value that are certain: those set in `mask` are as in `value`.
#[derive(Clone, Copy, Debug)]
struct Known {
    mask: u128,
    value: u128,
    bits: u8,
}

/// The top bits of `root`, from bit `shift` up.
#[derive(Clone, Copy)]
struct Tag {
    root: ValueId,
    ty: TypeId,
    shift: u8,
    bits: u8,
}

struct Rewrite {
    block: BlockId,
    inst: InstId,
    tag: Tag,
    /// The tags that match, one for a compare and one per case for a switch.
    matching: Vec<u128>,
}

fn compare_decoded_tags(func: &mut Function) -> bool {
    let candidates = collect_candidates(func);
    if candidates.is_empty() {
        return false;
    }
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let mut changed = false;
    for (block, inst) in candidates {
        if !cfg.is_reachable(block) {
            continue;
        }
        let Some(rewrite) = plan(func, &cfg, &dom, block, inst) else {
            continue;
        };
        apply(func, &rewrite);
        drop_implied_checks(func, &cfg, &rewrite);
        changed = true;
    }
    changed
}

/// Equality compares and small switches on an `Or`, which is how a number is assembled.
fn collect_candidates(func: &Function) -> Vec<(BlockId, InstId)> {
    let mut found = Vec::new();
    for bi in 0..func.blocks.len() {
        let block = BlockId::from_usize(bi);
        for iid in func.block_insts(block) {
            let inst = func.insts[iid.index()];
            let is_candidate = match inst.op {
                Opcode::ICmp => {
                    matches!(ICmpPred::from_u16(inst.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
                }
                Opcode::Switch => (1..=MAX_CASES).contains(&distinct_cases(func, &inst).len()),
                _ => false,
            };
            if is_candidate && compared_number(func, &inst).is_some() {
                found.push((block, iid));
            }
        }
    }
    found
}

/// The assembled number that a compare or switch looks at, and the constants it looks for.
fn compared_number(func: &Function, inst: &Inst) -> Option<(ValueId, Vec<u128>)> {
    let words = func.inst_raw_operands(inst);
    let (number, constants) = if inst.op == Opcode::Switch {
        let cases = distinct_cases(func, inst);
        (ValueId::new(words[0]), cases.into_iter().map(|(case, _)| case).collect())
    } else {
        let (lhs, rhs) = (ValueId::new(words[0]), ValueId::new(words[1]));
        match (const_int_of(func, lhs), const_int_of(func, rhs)) {
            (None, Some((constant, _))) => (lhs, vec![constant]),
            (Some((constant, _)), None) => (rhs, vec![constant]),
            _ => return None,
        }
    };
    let assembled = defining_inst(func, number)?;
    (assembled.op == Opcode::Or).then_some((number, constants))
}

/// The cases of a switch that lead somewhere else than its default.
fn distinct_cases(func: &Function, switch: &Inst) -> Vec<(u128, BlockId)> {
    let default = BlockId::new(func.inst_raw_operands(switch)[1]);
    let cases = &func.aux_switches[switch.aux as usize].cases;
    cases.iter().copied().filter(|&(_, target)| target != default).collect()
}

fn defining_inst(func: &Function, value: ValueId) -> Option<Inst> {
    let meta = func.value_meta(value)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize).copied()
}

fn plan(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    block: BlockId,
    inst: InstId,
) -> Option<Rewrite> {
    let (number, constants) = compared_number(func, &func.insts[inst.index()])?;
    let decoded = decode(func, number, MAX_DEPTH)?;
    let ty = func.value_type(decoded.root)?;
    let root_bits = ty.int_bits().filter(|&bits| bits <= 64)?;
    let lowest = decoded.bits.iter().filter_map(|bit| match bit {
        BitSource::Root(source) => Some(*source),
        BitSource::Constant(_) => None,
    });
    let shift = lowest.min()?;
    let bits = root_bits - shift;
    if bits > MAX_TAG_BITS || decoded.root == number {
        return None;
    }
    let tag = Tag { root: decoded.root, ty, shift, bits };
    let checks = checks_before(func, cfg, dom, block, tag.root);
    let matching = constants
        .iter()
        .map(|&constant| only_match(func, &decoded, &tag, &checks, constant))
        .collect::<Option<Vec<_>>>()?;
    Some(Rewrite { block, inst, tag, matching })
}

/// Follows shifts, masks and `Or`s down to the one value they all read.
fn decode(func: &Function, value: ValueId, depth: u8) -> Option<Decoded> {
    let bits = func.value_type(value)?.int_bits().filter(|&bits| bits <= 64)?;
    if let Some((constant, _)) = const_int_of(func, value) {
        let bits = (0..bits).map(|bit| BitSource::Constant(constant >> bit & 1 == 1)).collect();
        return Some(Decoded { root: ValueId::INVALID, bits });
    }
    let combined = depth.checked_sub(1).and_then(|depth| decode_op(func, value, bits, depth));
    Some(combined.unwrap_or_else(|| Decoded {
        root: value,
        bits: (0..bits).map(BitSource::Root).collect(),
    }))
}

fn decode_op(func: &Function, value: ValueId, bits: u8, depth: u8) -> Option<Decoded> {
    let inst = defining_inst(func, value)?;
    let words = func.inst_raw_operands(&inst);
    let operand = |index: usize| ValueId::new(words[index]);
    let zero = BitSource::Constant(false);
    match inst.op {
        Opcode::And | Opcode::Or => {
            let left = decode(func, operand(0), depth)?;
            let right = decode(func, operand(1), depth)?;
            let root = match (left.root.is_valid(), right.root.is_valid()) {
                (true, true) if left.root != right.root => return None,
                (true, _) => left.root,
                _ => right.root,
            };
            let absorbing = BitSource::Constant(inst.op == Opcode::Or);
            let neutral = BitSource::Constant(inst.op == Opcode::And);
            let bits = left
                .bits
                .iter()
                .zip(&right.bits)
                .map(|(&left, &right)| match (left, right) {
                    (one, other) if one == absorbing || other == absorbing => Some(absorbing),
                    (one, other) if one == neutral || one == other => Some(other),
                    (one, other) if other == neutral => Some(one),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            Some(Decoded { root, bits })
        }
        Opcode::Shl | Opcode::LShr => {
            let (amount, _) = const_int_of(func, operand(1))?;
            let amount = usize::try_from(amount).ok().filter(|&amount| amount < bits as usize)?;
            let from = decode(func, operand(0), depth)?;
            let zeros = std::iter::repeat_n(zero, amount);
            let kept = bits as usize - amount;
            let bits = if inst.op == Opcode::Shl {
                zeros.chain(from.bits[..kept].iter().copied()).collect()
            } else {
                from.bits[amount..].iter().copied().chain(zeros).collect()
            };
            Some(Decoded { root: from.root, bits })
        }
        Opcode::ZExt | Opcode::Trunc => {
            let mut from = decode(func, operand(0), depth)?;
            from.bits.resize(bits as usize, zero);
            Some(from)
        }
        _ => None,
    }
}

/// The branches that `block` is only reached through, each with the outcome that leads to it.
fn checks_before(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    block: BlockId,
    root: ValueId,
) -> Vec<(ValueId, bool)> {
    let mut checks = Vec::new();
    let mut current = block;
    while let Some(above) = dom.idom(current)
        && checks.len() < MAX_CHECKS
    {
        if let Some((condition, on_true, on_false)) = branch_of(func, above)
            && reads(func, condition, root, MAX_DEPTH)
        {
            for (target, outcome) in [(on_true, true), (on_false, false)] {
                if cfg.preds(target) == [above] && dom.dominates(target, block) {
                    checks.push((condition, outcome));
                }
            }
        }
        current = above;
    }
    checks
}

/// The condition and the two different targets of the branch that ends `block`.
fn branch_of(func: &Function, block: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let last = func.blocks[block.index()].last_inst;
    let inst = last.is_valid().then(|| func.insts[last.index()])?;
    if inst.op != Opcode::Branch {
        return None;
    }
    let &[condition, on_true, on_false] = func.inst_raw_operands(&inst) else {
        return None;
    };
    let (on_true, on_false) = (BlockId::new(on_true), BlockId::new(on_false));
    (on_true != on_false).then_some((ValueId::new(condition), on_true, on_false))
}

fn reads(func: &Function, value: ValueId, root: ValueId, depth: u8) -> bool {
    if value == root {
        return true;
    }
    let Some((depth, inst)) = depth.checked_sub(1).zip(defining_inst(func, value)) else {
        return false;
    };
    is_understood(inst.op)
        && func
            .inst_raw_operands(&inst)
            .iter()
            .any(|&word| reads(func, ValueId::new(word), root, depth))
}

fn is_understood(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::Add
            | Opcode::Sub
            | Opcode::ZExt
            | Opcode::Trunc
            | Opcode::ICmp
    )
}

/// The only tag that passes `checks` and decodes to `constant`.
fn only_match(
    func: &Function,
    decoded: &Decoded,
    tag: &Tag,
    checks: &[(ValueId, bool)],
    constant: u128,
) -> Option<u128> {
    let mut fixed = 0u128;
    let mut fixed_value = 0u128;
    for (index, &source) in decoded.bits.iter().enumerate() {
        let wanted = constant >> index & 1;
        match source {
            BitSource::Constant(bit) if u128::from(bit) == wanted => {}
            BitSource::Constant(_) => return None,
            BitSource::Root(source) => {
                let bit = 1 << (source - tag.shift);
                if fixed & bit != 0 && (fixed_value & bit != 0) != (wanted == 1) {
                    return None;
                }
                fixed |= bit;
                fixed_value |= wanted << (source - tag.shift);
            }
        }
    }
    let free = mask_bits(u128::MAX, tag.bits) & !fixed;
    if free != 0 && checks.is_empty() {
        return None;
    }
    let mut only = None;
    let mut chosen = 0u128;
    loop {
        let candidate = fixed_value | chosen;
        let passes = checks.iter().all(|&(condition, outcome)| {
            evaluate(func, condition, tag, candidate, MAX_DEPTH).truth() != Some(!outcome)
        });
        if passes && only.replace(candidate).is_some() {
            return None;
        }
        chosen = chosen.wrapping_sub(free) & free;
        if chosen == 0 {
            return only;
        }
    }
}

impl Known {
    fn nothing(bits: u8) -> Self {
        Self { mask: 0, value: 0, bits }
    }

    fn all(value: u128, bits: u8) -> Self {
        Self { mask: mask_bits(u128::MAX, bits), value: mask_bits(value, bits), bits }
    }

    fn new(mask: u128, value: u128, bits: u8) -> Self {
        let mask = mask_bits(mask, bits);
        Self { mask, value: value & mask, bits }
    }

    fn exact(self) -> Option<u128> {
        (self.mask == mask_bits(u128::MAX, self.bits)).then_some(self.value)
    }

    fn truth(self) -> Option<bool> {
        self.exact().map(|value| value != 0)
    }

    fn at_most(self) -> u128 {
        self.value | mask_bits(!self.mask, self.bits)
    }

    /// Swaps the order of negative and positive numbers, so that an unsigned compare of two
    /// results is a signed compare of the inputs.
    fn with_flipped_sign(self) -> Self {
        let sign = 1u128 << (self.bits - 1);
        Self::new(self.mask, self.value ^ sign, self.bits)
    }

    fn is_below(self, other: Self) -> Option<bool> {
        if self.at_most() < other.value {
            Some(true)
        } else if self.value >= other.at_most() {
            Some(false)
        } else {
            None
        }
    }

    fn equals(self, other: Self) -> Option<bool> {
        if (self.value ^ other.value) & self.mask & other.mask != 0 {
            Some(false)
        } else {
            self.exact().zip(other.exact()).map(|(left, right)| left == right)
        }
    }
}

/// What is certain about `value` when the tag is `wanted`.
fn evaluate(func: &Function, value: ValueId, tag: &Tag, wanted: u128, depth: u8) -> Known {
    let Some(bits) = func.value_type(value).and_then(TypeId::int_bits) else {
        return Known::nothing(1);
    };
    if value == tag.root {
        let mask = mask_bits(u128::MAX, tag.bits) << tag.shift;
        return Known::new(mask, wanted << tag.shift, bits);
    }
    if let Some((constant, _)) = const_int_of(func, value) {
        return Known::all(constant, bits);
    }
    let known = depth.checked_sub(1).zip(defining_inst(func, value)).and_then(|(depth, inst)| {
        if !is_understood(inst.op) {
            return None;
        }
        let words = func.inst_raw_operands(&inst);
        let operand = |index: usize| {
            evaluate(func, ValueId::new(words[index]), tag, wanted, depth)
        };
        evaluate_op(&inst, bits, operand)
    });
    known.unwrap_or(Known::nothing(bits))
}

fn evaluate_op(inst: &Inst, bits: u8, operand: impl Fn(usize) -> Known) -> Option<Known> {
    let left = operand(0);
    let known = match inst.op {
        Opcode::Not => Known::new(left.mask, !left.value, bits),
        Opcode::Trunc => Known::new(left.mask, left.value, bits),
        Opcode::ZExt => {
            let extended = !mask_bits(u128::MAX, left.bits);
            Known::new(left.mask | extended, left.value, bits)
        }
        Opcode::And => {
            let right = operand(1);
            let zeros = (left.mask & !left.value) | (right.mask & !right.value);
            Known::new((left.mask & right.mask) | zeros, left.value & right.value, bits)
        }
        Opcode::Or => {
            let right = operand(1);
            let ones = left.value | right.value;
            Known::new((left.mask & right.mask) | ones, ones, bits)
        }
        Opcode::Xor => {
            let right = operand(1);
            Known::new(left.mask & right.mask, left.value ^ right.value, bits)
        }
        Opcode::Add => Known::all(left.exact()?.wrapping_add(operand(1).exact()?), bits),
        Opcode::Sub => Known::all(left.exact()?.wrapping_sub(operand(1).exact()?), bits),
        Opcode::Shl | Opcode::LShr => {
            let amount = operand(1).exact().filter(|&amount| amount < u128::from(bits))? as u32;
            let all = mask_bits(u128::MAX, bits);
            if inst.op == Opcode::Shl {
                let filled = (1u128 << amount) - 1;
                Known::new(left.mask << amount | filled, left.value << amount, bits)
            } else {
                Known::new(left.mask >> amount | !(all >> amount), left.value >> amount, bits)
            }
        }
        Opcode::ICmp => {
            let holds = compare(ICmpPred::from_u16(inst.aux)?, left, operand(1))?;
            Known::all(u128::from(holds), bits)
        }
        _ => return None,
    };
    Some(known)
}

fn compare(pred: ICmpPred, left: Known, right: Known) -> Option<bool> {
    if left.bits != right.bits {
        return None;
    }
    let is_below = Known::is_below;
    match pred {
        ICmpPred::Eq => left.equals(right),
        ICmpPred::Ne => left.equals(right).map(|equal| !equal),
        ICmpPred::Ult => is_below(left, right),
        ICmpPred::Uge => is_below(left, right).map(|below| !below),
        ICmpPred::Ugt => is_below(right, left),
        ICmpPred::Ule => is_below(right, left).map(|below| !below),
        ICmpPred::Slt | ICmpPred::Sge | ICmpPred::Sgt | ICmpPred::Sle => {
            let sign = 1u128 << (left.bits - 1);
            if left.mask & right.mask & sign == 0 {
                return None;
            }
            let (left, right) = (left.with_flipped_sign(), right.with_flipped_sign());
            match pred {
                ICmpPred::Slt => is_below(left, right),
                ICmpPred::Sge => is_below(left, right).map(|below| !below),
                ICmpPred::Sgt => is_below(right, left),
                _ => is_below(right, left).map(|below| !below),
            }
        }
    }
}

fn apply(func: &mut Function, rewrite: &Rewrite) {
    let Rewrite { inst, tag, ref matching, .. } = *rewrite;
    let compared = if tag.shift == 0 {
        tag.root
    } else {
        let amount = insert_const_int_before(func, inst, tag.ty, u128::from(tag.shift));
        let result = func.alloc_value(func.insts.len() as u32, tag.ty, ValueFlags::NONE);
        let (ops_start, ops_len) = func.push_operands(&[tag.root.raw(), amount.raw()]);
        func.insert_inst_before(
            inst,
            Inst {
                op: Opcode::LShr,
                flags: InstFlags::NONE,
                result,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        result
    };
    let current = func.insts[inst.index()];
    if current.op == Opcode::Switch {
        let targets = distinct_cases(func, &current).into_iter().map(|(_, target)| target);
        let cases = matching.iter().copied().zip(targets).collect();
        func.operand_pool[current.ops_start as usize] = compared.raw();
        func.aux_switches[current.aux as usize].cases = cases;
    } else {
        let constant = insert_const_int_before(func, inst, tag.ty, matching[0]);
        let (ops_start, ops_len) = func.push_operands(&[compared.raw(), constant.raw()]);
        let compare = &mut func.insts[inst.index()];
        compare.ops_start = ops_start;
        compare.ops_len = ops_len;
        compare.flags = InstFlags::NONE;
    }
}

/// Removes checks above a rewritten compare that send every tag they reject where the compare
/// sends it as well.
fn drop_implied_checks(func: &mut Function, cfg: &CfgInfo, rewrite: &Rewrite) {
    let Some(rejecting) = rejecting_target(func, rewrite) else {
        return;
    };
    let rejected = destination(func, rewrite.block, rejecting);
    let mut current = rewrite.block;
    while let &[above] = cfg.preds(current)
        && above != current
        && is_repeatable(func, current)
        && let Some((condition, on_true, on_false)) = branch_of(func, above)
    {
        let (outcome, elsewhere) =
            if on_true == current { (true, on_false) } else { (false, on_true) };
        let other = destination(func, above, elsewhere);
        let is_same_place = other.0 == rejected.0
            && same_values(
                func,
                &merged_values_from(func, other.1, other.0),
                &merged_values_from(func, rejected.1, rejected.0),
            );
        let is_implied = rewrite.matching.iter().all(|&tag| {
            evaluate(func, condition, &rewrite.tag, tag, MAX_DEPTH).truth() == Some(outcome)
        });
        if !is_same_place || !is_implied {
            return;
        }
        let branch = func.blocks[above.index()].last_inst;
        let always = insert_const_int_before(func, branch, TypeId::I1, u128::from(outcome));
        let first = func.insts[branch.index()].ops_start as usize;
        func.operand_pool[first] = always.raw();
        current = above;
    }
}

/// Where the block goes for every tag that does not match, when it ends in the rewritten test.
fn rejecting_target(func: &Function, rewrite: &Rewrite) -> Option<BlockId> {
    let inst = func.insts[rewrite.inst.index()];
    if inst.op == Opcode::Switch {
        return Some(BlockId::new(func.inst_raw_operands(&inst)[1]));
    }
    let (condition, on_true, on_false) = branch_of(func, rewrite.block)?;
    if condition != inst.result {
        return None;
    }
    let is_equality = ICmpPred::from_u16(inst.aux) == Some(ICmpPred::Eq);
    Some(if is_equality { on_false } else { on_true })
}

/// The block reached from `from` through `target` and the last block before it, looking through
/// one block that does nothing.
fn destination(func: &Function, from: BlockId, target: BlockId) -> (BlockId, BlockId) {
    let block = &func.blocks[target.index()];
    let only = func.insts[block.first_inst.index()];
    if block.first_inst == block.last_inst && only.op == Opcode::Jump {
        (BlockId::new(func.inst_raw_operands(&only)[0]), target)
    } else {
        (target, from)
    }
}

/// Whether running `block` more often changes nothing but the time it takes.
fn is_repeatable(func: &Function, block: BlockId) -> bool {
    let mut count = 0;
    let last = func.blocks[block.index()].last_inst;
    func.block_insts(block).all(|iid| {
        let op = func.insts[iid.index()].op;
        count += 1;
        count <= MAX_REPEATED_INSTS
            && (iid == last
                || is_understood(op)
                || matches!(op, Opcode::ConstInt | Opcode::ConstZero | Opcode::Phi))
    })
}

#[cfg(test)]
#[path = "tag_decode_tests.rs"]
mod tests;
