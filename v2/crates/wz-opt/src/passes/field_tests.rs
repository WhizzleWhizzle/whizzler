//! Merges the tests of one small bit field into the fewest compares.
//!
//! `match value.kind() { Kind::Table(..) => .., _ => .. }` on a packed word first asks whether the
//! tag bits name a heap object, then rebuilds a dense index out of them and compares it with one
//! constant. Both branches depend on nothing but the same narrow field, so the pair is decided by
//! listing every value of the field: often a single one leads to the arm that is wanted.

use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};

use super::util::{
    const_int_of, insert_const_int_before, mask_bits, operand_pool_span, remove_phi_incoming,
    rename_phi_pred, sign_extend_bits, value_use_counts,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

const MAX_FIELD_BITS: u8 = 16;
const MAX_STEPS: usize = 16;
const MAX_FACTS: usize = 4;
const MAX_LISTINGS: usize = 256;

#[derive(Copy, Clone, Debug, Default)]
pub struct FieldTestsPass;

impl FunctionPass for FieldTestsPass {
    fn name(&self) -> &'static str {
        "field-tests"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        _cfg: &OptPipelineConfig,
        _analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if merge_field_tests(func) {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// A conditional branch with two different targets.
#[derive(Clone, Copy)]
struct Fork {
    term: InstId,
    cond: ValueId,
    targets: [BlockId; 2],
}

impl Fork {
    fn at(func: &Function, block: BlockId) -> Option<Self> {
        let term = func.blocks[block.index()].last_inst;
        let inst = func.insts.get(term.index()).filter(|_| term.is_valid())?;
        if inst.op != Opcode::Branch {
            return None;
        }
        let &[cond, yes, no] = func.inst_raw_operands(inst).get(..3)? else {
            return None;
        };
        (yes != no).then(|| Self {
            term,
            cond: ValueId::new(cond),
            targets: [BlockId::new(yes), BlockId::new(no)],
        })
    }
}

pub(super) fn merge_field_tests(func: &mut Function) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    func.recompute_cfg();
    let mut use_counts = value_use_counts(func);
    let mut listings = 0;
    let mut has_changed = false;
    for bi in 1..func.blocks.len() {
        let block = BlockId::from_usize(bi);
        while listings < MAX_LISTINGS && merge_with_pred(func, block, &use_counts, &mut listings) {
            has_changed = true;
            func.recompute_cfg();
            use_counts = value_use_counts(func);
        }
    }
    has_changed
}

/// Decides the branches at the end of `block` and of its only predecessor together.
fn merge_with_pred(
    func: &mut Function,
    block: BlockId,
    use_counts: &[u32],
    listings: &mut usize,
) -> bool {
    let Some(second) = Fork::at(func, block) else {
        return false;
    };
    let Some((pred, first)) = only_pred_fork(func, block) else {
        return false;
    };
    let Some((field, bits, second_test)) = field_test(func, first.cond, second.cond) else {
        return false;
    };
    *listings += 1;
    let Some(first_test) = FieldExpr::of(func, first.cond, field) else {
        return false;
    };
    let mut is_reached = first_test.list(bits);
    if first.targets[1] == block {
        is_reached.iter_mut().for_each(|value| *value ^= 1);
    }
    let known = facts_before(func, pred, field, bits);
    let answers = second_test.list(bits);

    if let Some((shared, wanted_arm)) = shared_target(first, second, block) {
        let wanted_answer = u64::from(wanted_arm == 0);
        let outcome = |value: usize| {
            (known[value] != 0)
                .then(|| is_reached[value] != 0 && answers[value] == wanted_answer)
        };
        let wanted = second.targets[wanted_arm];
        if let Some(test) = FieldCompare::separating(bits, outcome)
            && test.cost() <= first_test.cost()
            && is_only_a_test(func, block, second.term, use_counts)
            && phi_values_match(func, shared, pred, block)
        {
            fork_to(func, pred, first, field, test, [wanted, shared]);
            rename_phi_pred(func, wanted, block, pred);
            remove_phi_incoming(func, shared, block);
            retire_block(func, second.term);
            return true;
        }
    }

    let outcome = |value: usize| {
        (known[value] != 0 && is_reached[value] != 0).then(|| answers[value] != 0)
    };
    match FieldCompare::separating(bits, outcome) {
        Some(test) if test.cost() < second_test.cost() => {
            fork_to(func, block, second, field, test, second.targets);
            true
        }
        _ => false,
    }
}

fn only_pred_fork(func: &Function, block: BlockId) -> Option<(BlockId, Fork)> {
    let &[pred] = func.block_preds(block) else {
        return None;
    };
    let starts_with_phi = func
        .block_insts(block)
        .next()
        .is_some_and(|iid| func.insts[iid.index()].op == Opcode::Phi);
    if pred == block || block == BlockId::new(0) || starts_with_phi {
        return None;
    }
    Some((pred, Fork::at(func, pred)?))
}

/// Which values of the field can arrive at `block`, judged by the branches that lead to it.
fn facts_before(func: &Function, block: BlockId, field: ValueId, bits: u8) -> Vec<u64> {
    let mut known = vec![1; 1 << bits];
    let mut below = block;
    for _ in 0..MAX_FACTS {
        let Some((above, fork)) = only_pred_fork(func, below) else {
            break;
        };
        if let Some(test) = FieldExpr::of(func, fork.cond, field) {
            let taken = u64::from(fork.targets[0] == below);
            for (known, answer) in known.iter_mut().zip(test.list(bits)) {
                *known &= u64::from(answer == taken);
            }
        }
        below = above;
    }
    known
}

/// The target both forks have in common, and which arm of `second` leads to the other one.
fn shared_target(first: Fork, second: Fork, block: BlockId) -> Option<(BlockId, usize)> {
    let shared = first.targets[usize::from(first.targets[0] == block)];
    let wanted_arm = match second.targets.iter().position(|&target| target == shared)? {
        0 => 1,
        _ => 0,
    };
    (second.targets[wanted_arm] != block).then_some((shared, wanted_arm))
}

/// Whether `block` does nothing but compute the condition of its branch.
fn is_only_a_test(func: &Function, block: BlockId, term: InstId, use_counts: &[u32]) -> bool {
    let mut local_uses = vec![term];
    for iid in func.block_insts(block).filter(|&iid| iid != term) {
        let inst = func.insts[iid.index()];
        let is_step = matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero) || is_field_step(inst.op);
        if !is_step || inst.result.is_invalid() {
            return false;
        }
        local_uses.push(iid);
    }
    let count_local = |value: ValueId| {
        local_uses
            .iter()
            .flat_map(|iid| {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                if inst.op == Opcode::Branch { &ops[..1] } else { ops }
            })
            .filter(|&&word| word == value.raw())
            .count()
    };
    local_uses[1..].iter().all(|iid| {
        let result = func.insts[iid.index()].result;
        use_counts.get(result.index()).copied().unwrap_or(0) as usize == count_local(result)
    })
}

fn phi_values_match(func: &Function, target: BlockId, one: BlockId, other: BlockId) -> bool {
    func.block_insts(target)
        .map(|iid| func.insts[iid.index()])
        .take_while(|inst| inst.op == Opcode::Phi)
        .all(|phi| {
            let mut from = [None, None];
            func.for_each_phi_incoming(&phi, |pred, value| {
                if pred == one {
                    from[0] = Some(value);
                } else if pred == other {
                    from[1] = Some(value);
                }
            });
            from[0].is_some() && from[0] == from[1]
        })
}

/// Makes `fork` go to `targets[0]` when `test` holds for the field and to `targets[1]` otherwise.
fn fork_to(
    func: &mut Function,
    block: BlockId,
    fork: Fork,
    field: ValueId,
    test: FieldCompare,
    targets: [BlockId; 2],
) {
    let cond = test.emit_before(func, fork.term, field);
    let (start, _) = operand_pool_span(func, &func.insts[fork.term.index()].clone());
    func.operand_pool[start] = cond.raw();
    func.operand_pool[start + 1] = targets[0].raw();
    func.operand_pool[start + 2] = targets[1].raw();
    if targets != fork.targets {
        func.branch_weights.retain(|&(weighted, _, _)| weighted != block);
    }
}

fn retire_block(func: &mut Function, term: InstId) {
    let inst = &mut func.insts[term.index()];
    inst.op = Opcode::Unreachable;
    inst.flags = InstFlags::NONE;
    inst.aux = 0;
    inst.ops_len = 0;
    inst.ops_start = 0;
}

/// The narrow value that both conditions are computed from, its width and the second test.
fn field_test(
    func: &Function,
    first: ValueId,
    second: ValueId,
) -> Option<(ValueId, u8, FieldExpr)> {
    let mut candidates = Vec::new();
    let mut pending = vec![second];
    let mut visited = 0;
    while let Some(value) = pending.pop() {
        visited += 1;
        if visited > MAX_STEPS * 2 {
            return None;
        }
        if let Some(bits) = field_bits(func, value)
            && !candidates.contains(&(value, bits))
        {
            candidates.push((value, bits));
        }
        if let Some(inst) = defining_step(func, value) {
            pending.extend(func.inst_raw_operands(&inst).iter().map(|&word| ValueId::new(word)));
        }
    }
    candidates.into_iter().rev().find_map(|(field, bits)| {
        let test = FieldExpr::of(func, second, field)?;
        let other = FieldExpr::of(func, first, field)?;
        let is_simple = test.cost() + other.cost() <= 1;
        (!is_simple).then_some((field, bits, test))
    })
}

/// How many low bits of `value` can be set, when that is few enough to list every value.
fn field_bits(func: &Function, value: ValueId) -> Option<u8> {
    let width = func.value_type(value).and_then(TypeId::int_bits)?;
    if width == 1 || const_int_of(func, value).is_some() {
        return None;
    }
    if width <= MAX_FIELD_BITS {
        return Some(width);
    }
    let inst = defining_step(func, value)?;
    let operand = |index: usize| {
        func.inst_raw_operands(&inst).get(index).map(|&word| ValueId::new(word))
    };
    let bits = match inst.op {
        Opcode::ZExt => func.value_type(operand(0)?).and_then(TypeId::int_bits)?,
        Opcode::LShr => {
            let (amount, _) = const_int_of(func, operand(1)?)?;
            width - u8::try_from(amount).ok().filter(|&amount| amount < width)?
        }
        Opcode::And => {
            let mask = [operand(0)?, operand(1)?]
                .into_iter()
                .find_map(|value| const_int_of(func, value))?;
            (128 - mask.0.leading_zeros()) as u8
        }
        _ => return None,
    };
    (1..=MAX_FIELD_BITS).contains(&bits).then_some(bits)
}

fn is_field_step(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::ICmp
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
    )
}

fn defining_step(func: &Function, value: ValueId) -> Option<Inst> {
    let meta = func.value_meta(value)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = *func.insts.get(meta.def as usize)?;
    is_field_step(inst.op).then_some(inst)
}

#[derive(Clone, Copy, Debug)]
enum Term {
    Field,
    Const(u64),
    Step(usize),
}

#[derive(Clone, Copy, Debug)]
struct Step {
    op: Opcode,
    pred: Option<ICmpPred>,
    /// Width of the operands, which for a compare or a cast differs from the result's.
    from_bits: u8,
    bits: u8,
    terms: [Term; 2],
}

/// An integer expression of one field and constants, in evaluation order.
#[derive(Clone, Debug, Default)]
struct FieldExpr {
    steps: Vec<Step>,
    values: Vec<ValueId>,
}

impl FieldExpr {
    fn of(func: &Function, value: ValueId, field: ValueId) -> Option<Self> {
        let mut expr = Self::default();
        matches!(expr.term(func, value, field)?, Term::Step(_)).then_some(expr)
    }

    fn term(&mut self, func: &Function, value: ValueId, field: ValueId) -> Option<Term> {
        if value == field {
            return Some(Term::Field);
        }
        if let Some((constant, _)) = const_int_of(func, value) {
            return u64::try_from(constant).ok().map(Term::Const);
        }
        if let Some(known) = self.values.iter().position(|&known| known == value) {
            return Some(Term::Step(known));
        }
        let inst = defining_step(func, value)?;
        let ops = func.inst_raw_operands(&inst);
        let bits = func.value_type(value).and_then(TypeId::int_bits).filter(|&bits| bits <= 64)?;
        let lhs = ValueId::new(*ops.first()?);
        let from_bits = func.value_type(lhs).and_then(TypeId::int_bits).filter(|&bits| bits <= 64)?;
        let first = self.term(func, lhs, field)?;
        let second = match ops.get(1) {
            Some(&word) => self.term(func, ValueId::new(word), field)?,
            None => Term::Const(0),
        };
        if matches!(inst.op, Opcode::Shl | Opcode::LShr)
            && !matches!(second, Term::Const(amount) if amount < u64::from(bits))
        {
            return None;
        }
        let pred = match inst.op {
            Opcode::ICmp => Some(ICmpPred::from_u16(inst.aux)?),
            _ => None,
        };
        if self.steps.len() >= MAX_STEPS {
            return None;
        }
        self.steps.push(Step { op: inst.op, pred, from_bits, bits, terms: [first, second] });
        self.values.push(value);
        Some(Term::Step(self.steps.len() - 1))
    }

    fn cost(&self) -> usize {
        self.steps.len()
    }

    /// The value of the expression for each value of a field of `bits` bits.
    fn list(&self, bits: u8) -> Vec<u64> {
        let count = 1usize << bits;
        let mut columns: Vec<Vec<u64>> = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let column = (0..count)
                .map(|value| {
                    let [lhs, rhs] = step.terms.map(|term| match term {
                        Term::Field => value as u64,
                        Term::Const(constant) => constant,
                        Term::Step(index) => columns[index][value],
                    });
                    step.eval(lhs, rhs)
                })
                .collect();
            columns.push(column);
        }
        columns.pop().unwrap_or_default()
    }
}

impl Step {
    fn eval(self, lhs: u64, rhs: u64) -> u64 {
        let signed = |value: u64| sign_extend_bits(u128::from(value), self.from_bits);
        let wide = match self.op {
            Opcode::And => lhs & rhs,
            Opcode::Or => lhs | rhs,
            Opcode::Xor => lhs ^ rhs,
            Opcode::Add => lhs.wrapping_add(rhs),
            Opcode::Sub => lhs.wrapping_sub(rhs),
            Opcode::Shl => lhs << rhs,
            Opcode::LShr => lhs >> rhs,
            Opcode::SExt => signed(lhs) as u64,
            Opcode::ICmp => u64::from(match self.pred {
                Some(ICmpPred::Eq) | None => lhs == rhs,
                Some(ICmpPred::Ne) => lhs != rhs,
                Some(ICmpPred::Ult) => lhs < rhs,
                Some(ICmpPred::Ule) => lhs <= rhs,
                Some(ICmpPred::Ugt) => lhs > rhs,
                Some(ICmpPred::Uge) => lhs >= rhs,
                Some(ICmpPred::Slt) => signed(lhs) < signed(rhs),
                Some(ICmpPred::Sle) => signed(lhs) <= signed(rhs),
                Some(ICmpPred::Sgt) => signed(lhs) > signed(rhs),
                Some(ICmpPred::Sge) => signed(lhs) >= signed(rhs),
            }),
            _ => lhs,
        };
        mask_bits(u128::from(wide), self.bits) as u64
    }
}

/// A test of the field itself: `field - base` compared with `limit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FieldCompare {
    base: u64,
    pred: ICmpPred,
    limit: u64,
}

impl FieldCompare {
    /// The cheapest compare that agrees with `outcome` wherever that is known.
    fn separating(bits: u8, outcome: impl Fn(usize) -> Option<bool>) -> Option<Self> {
        let mut yes = Span::default();
        let mut no = Span::default();
        for value in 0..1usize << bits {
            match outcome(value) {
                Some(true) => yes.add(value as u64),
                Some(false) => no.add(value as u64),
                None => {}
            }
        }
        if yes.count == 0 || no.count == 0 {
            return None;
        }
        let direct = |pred, limit| Some(Self { base: 0, pred, limit });
        if yes.count == 1 {
            return direct(ICmpPred::Eq, yes.low);
        }
        if no.count == 1 {
            return direct(ICmpPred::Ne, no.low);
        }
        if yes.high < no.low {
            return direct(ICmpPred::Ult, no.low);
        }
        if no.high < yes.low {
            return direct(ICmpPred::Uge, yes.low);
        }
        let is_clear = |span: Span, answer: bool| {
            (span.low..=span.high).all(|value| outcome(value as usize) != Some(!answer))
        };
        if is_clear(yes, true) {
            let limit = yes.high - yes.low + 1;
            return Some(Self { base: yes.low, pred: ICmpPred::Ult, limit });
        }
        is_clear(no, false).then(|| {
            let limit = no.high - no.low + 1;
            Self { base: no.low, pred: ICmpPred::Uge, limit }
        })
    }

    fn cost(self) -> usize {
        if self.base == 0 { 1 } else { 2 }
    }

    fn emit_before(self, func: &mut Function, before: InstId, field: ValueId) -> ValueId {
        let ty = func.value_type(field).unwrap_or(TypeId::I64);
        let mut tested = field;
        if self.base != 0 {
            let base = insert_const_int_before(func, before, ty, u128::from(self.base));
            tested = insert_before(func, before, Opcode::Sub, 0, ty, [field, base]);
        }
        let limit = insert_const_int_before(func, before, ty, u128::from(self.limit));
        insert_before(func, before, Opcode::ICmp, self.pred as u16, TypeId::I1, [tested, limit])
    }
}

fn insert_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    aux: u16,
    ty: TypeId,
    operands: [ValueId; 2],
) -> ValueId {
    let result = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&operands.map(ValueId::raw));
    let inst = Inst { op, flags: InstFlags::NONE, aux, ops_len, ops_start, result };
    func.insert_inst_before(before, inst);
    result
}

/// The lowest and highest value seen, and how many there were.
#[derive(Clone, Copy, Debug)]
struct Span {
    low: u64,
    high: u64,
    count: usize,
}

impl Default for Span {
    fn default() -> Self {
        Self { low: u64::MAX, high: 0, count: 0 }
    }
}

impl Span {
    fn add(&mut self, value: u64) {
        self.low = self.low.min(value);
        self.high = self.high.max(value);
        self.count += 1;
    }
}

#[cfg(test)]
#[path = "field_tests_tests.rs"]
mod tests;
