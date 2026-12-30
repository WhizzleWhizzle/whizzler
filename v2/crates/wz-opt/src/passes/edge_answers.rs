//! Answers "how does this merged value compare with that constant?" for one incoming edge.
//!
//! `Ord::cmp` produces -1, 0 or 1 out of selects over compares of the same two operands. Asking
//! whether that number is negative, or whether it is the niche that stands for `None`, needs no
//! number at all: the answer is a constant or a single compare of the original operands.

use wz_ir::{
    BlockId, FCmpPred, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};

use super::cfg_simplify::swap_icmp_pred;
use super::util::{const_int_of, mask_bits, sign_extend_bits};

const MAX_EXPR_DEPTH: u8 = 6;
const MAX_MERGE_DEPTH: usize = 3;
const MAX_INNER_EDGES: usize = 16;

/// How the merged value is widened before it is compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Widening {
    None,
    Zero,
    Sign,
}

/// A compare of a merged value of `from_bits` bits with a constant at `bits` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Question {
    pub(super) pred: ICmpPred,
    pub(super) constant: u128,
    pub(super) widening: Widening,
    pub(super) from_bits: u8,
    pub(super) bits: u8,
}

impl Question {
    /// Reads the question asked by a compare of `value`, which is the merged value itself or its
    /// extension from `from_bits` bits.
    pub(super) fn from_compare(
        func: &Function,
        compare: &Inst,
        value: ValueId,
        widening: Widening,
        from_bits: u8,
    ) -> Option<Self> {
        let &[lhs, rhs] = func.inst_raw_operands(compare) else {
            return None;
        };
        let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
        let pred = ICmpPred::from_u16(compare.aux)?;
        let (pred, constant) = if lhs == value {
            (pred, const_int_of(func, rhs)?.0)
        } else {
            (swap_icmp_pred(pred), const_int_of(func, lhs)?.0)
        };
        let bits = func.value_type(value)?.int_bits()?;
        Some(Self { pred, constant: mask_bits(constant, bits), widening, from_bits, bits })
    }

    pub(super) fn answer(self, merged: u128) -> bool {
        let narrow = mask_bits(merged, self.from_bits);
        let value = match self.widening {
            Widening::None | Widening::Zero => narrow,
            Widening::Sign => mask_bits(sign_extend_bits(narrow, self.from_bits) as u128, self.bits),
        };
        let outcome = if value == self.constant {
            Outcome::Equal
        } else {
            let signed = (
                sign_extend_bits(value, self.bits),
                sign_extend_bits(self.constant, self.bits),
            );
            let is_less = match signedness(self.pred) {
                Some(true) => signed.0 < signed.1,
                _ => value < self.constant,
            };
            if is_less { Outcome::Less } else { Outcome::Greater }
        };
        int_pred_holds(self.pred, outcome)
    }
}

/// The answer to a [`Question`] for one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Answer {
    Known(bool),
    /// An existing `i1` holds the answer.
    Same(ValueId),
    /// An existing `i1` holds the opposite of the answer.
    Opposite(ValueId),
    /// One new compare gives the answer.
    Compare { op: Opcode, pred: u16, lhs: ValueId, rhs: ValueId },
    /// The value is itself merged, and every edge into it has an answer.
    Merged(InstId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Less,
    Equal,
    Greater,
    Unordered,
}

const ORDERED: &[Outcome] = &[Outcome::Less, Outcome::Equal, Outcome::Greater];
const WITH_UNORDERED: &[Outcome] =
    &[Outcome::Less, Outcome::Equal, Outcome::Greater, Outcome::Unordered];

/// What the value of an expression is taken to depend on.
#[derive(Clone, Copy)]
enum Basis {
    /// The order of two integers under one signedness.
    Ints { lhs: ValueId, rhs: ValueId, is_signed: bool },
    /// The order of two floats, which can also be unordered.
    Floats { lhs: ValueId, rhs: ValueId },
}

impl Basis {
    fn operands(self) -> (ValueId, ValueId) {
        match self {
            Self::Ints { lhs, rhs, .. } | Self::Floats { lhs, rhs } => (lhs, rhs),
        }
    }

    fn outcomes(self) -> &'static [Outcome] {
        match self {
            Self::Ints { .. } => ORDERED,
            Self::Floats { .. } => WITH_UNORDERED,
        }
    }

    /// Whether the compare `op`/`pred` of the basis operands holds under `outcome`, or `None`
    /// when the outcome does not decide it.
    fn holds(self, op: Opcode, pred: u16, outcome: Outcome) -> Option<bool> {
        match self {
            Self::Ints { is_signed, .. } => {
                let pred = ICmpPred::from_u16(pred).filter(|_| op == Opcode::ICmp)?;
                signedness(pred)
                    .is_none_or(|needed| needed == is_signed)
                    .then(|| int_pred_holds(pred, outcome))
            }
            Self::Floats { .. } => {
                let pred = FCmpPred::from_u16(pred).filter(|_| op == Opcode::FCmp)?;
                Some(float_pred_holds(pred, outcome))
            }
        }
    }

    /// The compare of the basis operands that holds exactly when `wanted` says so.
    fn compare_for(self, wanted: &[bool]) -> Option<(Opcode, u16)> {
        let (op, preds): (Opcode, Vec<u16>) = match self {
            Self::Ints { .. } => (Opcode::ICmp, ICmpPred::ALL.map(|pred| pred as u16).to_vec()),
            Self::Floats { .. } => (Opcode::FCmp, FCmpPred::ALL.map(|pred| pred as u16).to_vec()),
        };
        let is_match = |pred: &u16| {
            self.outcomes()
                .iter()
                .zip(wanted)
                .all(|(&outcome, &want)| self.holds(op, *pred, outcome) == Some(want))
        };
        preds.into_iter().find(is_match).map(|pred| (op, pred))
    }
}

/// `Some(true)` for signed orderings, `Some(false)` for unsigned ones, `None` for `Eq`/`Ne`.
fn signedness(pred: ICmpPred) -> Option<bool> {
    match pred {
        ICmpPred::Eq | ICmpPred::Ne => None,
        ICmpPred::Slt | ICmpPred::Sle | ICmpPred::Sgt | ICmpPred::Sge => Some(true),
        ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge => Some(false),
    }
}

fn int_pred_holds(pred: ICmpPred, outcome: Outcome) -> bool {
    match pred {
        ICmpPred::Eq => outcome == Outcome::Equal,
        ICmpPred::Ne => outcome != Outcome::Equal,
        ICmpPred::Slt | ICmpPred::Ult => outcome == Outcome::Less,
        ICmpPred::Sle | ICmpPred::Ule => outcome != Outcome::Greater,
        ICmpPred::Sgt | ICmpPred::Ugt => outcome == Outcome::Greater,
        ICmpPred::Sge | ICmpPred::Uge => outcome != Outcome::Less,
    }
}

fn float_pred_holds(pred: FCmpPred, outcome: Outcome) -> bool {
    use Outcome::{Equal, Greater, Less, Unordered};
    match pred {
        FCmpPred::Oeq => outcome == Equal,
        FCmpPred::One => matches!(outcome, Less | Greater),
        FCmpPred::Olt => outcome == Less,
        FCmpPred::Ole => matches!(outcome, Less | Equal),
        FCmpPred::Ogt => outcome == Greater,
        FCmpPred::Oge => matches!(outcome, Greater | Equal),
        FCmpPred::Ord => outcome != Unordered,
        FCmpPred::Ueq => matches!(outcome, Equal | Unordered),
        FCmpPred::Une => outcome != Equal,
        FCmpPred::Ult => matches!(outcome, Less | Unordered),
        FCmpPred::Ule => outcome != Greater,
        FCmpPred::Ugt => matches!(outcome, Greater | Unordered),
        FCmpPred::Uge => outcome != Less,
        FCmpPred::Uno => outcome == Unordered,
    }
}

/// Whether [`answer_for`] could have an answer for `value`, judged by its definition alone.
pub(super) fn may_have_answer(func: &Function, value: ValueId) -> bool {
    const_int_of(func, value).is_some()
        || defining_inst(func, value).is_some_and(|def| {
            matches!(def.op, Opcode::Select | Opcode::ZExt | Opcode::SExt | Opcode::Phi)
        })
}

/// Answers `question` for `value`. `merges` holds the phis being answered already.
pub(super) fn answer_for(
    func: &Function,
    question: Question,
    value: ValueId,
    merges: &mut Vec<InstId>,
) -> Option<Answer> {
    if let Some((constant, _)) = const_int_of(func, value) {
        return Some(Answer::Known(question.answer(constant)));
    }
    if defining_inst(func, value)?.op == Opcode::Phi {
        return answer_for_merge(func, question, value, merges);
    }
    answer_by_order(func, question, value).or_else(|| answer_by_condition(func, question, value))
}

fn answer_for_merge(
    func: &Function,
    question: Question,
    value: ValueId,
    merges: &mut Vec<InstId>,
) -> Option<Answer> {
    let phi_id = InstId::new(func.value_meta(value)?.def);
    if merges.contains(&phi_id) || merges.len() >= MAX_MERGE_DEPTH {
        return None;
    }
    let mut incomings = Vec::new();
    func.for_each_phi_incoming(&func.insts[phi_id.index()], |_, incoming| {
        incomings.push(incoming);
    });
    if incomings.len() > MAX_INNER_EDGES {
        return None;
    }
    merges.push(phi_id);
    let answers: Option<Vec<Answer>> = incomings
        .into_iter()
        .map(|incoming| answer_for(func, question, incoming, merges))
        .collect();
    merges.pop();
    let answers = answers?;
    match answers.first()? {
        &known @ Answer::Known(_) if answers.iter().all(|answer| *answer == known) => Some(known),
        _ => Some(Answer::Merged(phi_id)),
    }
}

/// Answers through the order of the two operands that every compare in `value` looks at.
fn answer_by_order(func: &Function, question: Question, value: ValueId) -> Option<Answer> {
    let basis = basis_of(func, value)?;
    let mut answers = Vec::with_capacity(4);
    for &outcome in basis.outcomes() {
        let merged = value_under(func, value, basis, outcome, MAX_EXPR_DEPTH)?;
        answers.push(question.answer(merged));
    }
    if answers.iter().all(|&answer| answer == answers[0]) {
        return Some(Answer::Known(answers[0]));
    }
    let (op, pred) = basis.compare_for(&answers)?;
    let (lhs, rhs) = basis.operands();
    let existing = find_compare(func, value, MAX_EXPR_DEPTH, &|def| {
        def.op == op
            && def.aux == pred
            && def.flags == InstFlags::NONE
            && func.inst_raw_operands(def) == [lhs.raw(), rhs.raw()]
    });
    Some(existing.map_or(Answer::Compare { op, pred, lhs, rhs }, Answer::Same))
}

/// Answers through the one `i1` that `value` selects on or extends.
fn answer_by_condition(func: &Function, question: Question, value: ValueId) -> Option<Answer> {
    let def = defining_inst(func, value)?;
    let (condition, if_true, if_false) = match (def.op, func.inst_raw_operands(def)) {
        (Opcode::Select, &[condition, if_true, if_false]) => {
            let answer = |arm| match const_int_of(func, ValueId::new(arm)) {
                Some((constant, _)) => Some(question.answer(constant)),
                None => match answer_by_order(func, question, ValueId::new(arm))? {
                    Answer::Known(known) => Some(known),
                    _ => None,
                },
            };
            (ValueId::new(condition), answer(if_true)?, answer(if_false)?)
        }
        (Opcode::ZExt | Opcode::SExt, &[condition]) => {
            let set = if def.op == Opcode::ZExt { 1 } else { u128::MAX };
            (ValueId::new(condition), question.answer(set), question.answer(0))
        }
        _ => return None,
    };
    if func.value_type(condition) != Some(TypeId::I1) {
        return None;
    }
    Some(match (if_true, if_false) {
        (true, false) => Answer::Same(condition),
        (false, true) => Answer::Opposite(condition),
        (known, _) => Answer::Known(known),
    })
}

/// The operands of the first ordering compare in `value`, or of its first equality compare.
fn basis_of(func: &Function, value: ValueId) -> Option<Basis> {
    let is_ordering = |def: &Inst| {
        def.op == Opcode::FCmp || ICmpPred::from_u16(def.aux).and_then(signedness).is_some()
    };
    let found = find_compare(func, value, MAX_EXPR_DEPTH, &is_ordering)
        .or_else(|| find_compare(func, value, MAX_EXPR_DEPTH, &|_| true))?;
    let def = defining_inst(func, found)?;
    let &[lhs, rhs] = func.inst_raw_operands(def) else {
        return None;
    };
    let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
    let ty = func.value_type(lhs)?;
    if func.value_type(rhs) != Some(ty) {
        return None;
    }
    if def.op == Opcode::FCmp {
        return matches!(ty, TypeId::F32 | TypeId::F64).then_some(Basis::Floats { lhs, rhs });
    }
    let is_signed = ICmpPred::from_u16(def.aux).and_then(signedness).unwrap_or(false);
    ty.int_bits()
        .is_some_and(|bits| (2..=64).contains(&bits))
        .then_some(Basis::Ints { lhs, rhs, is_signed })
}

/// The first compare inside the expression `value` that `accept` takes.
fn find_compare(
    func: &Function,
    value: ValueId,
    depth: u8,
    accept: &dyn Fn(&Inst) -> bool,
) -> Option<ValueId> {
    if depth == 0 {
        return None;
    }
    let def = defining_inst(func, value)?;
    match def.op {
        Opcode::ICmp | Opcode::FCmp => accept(def).then_some(value),
        Opcode::Select
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not => func
            .inst_raw_operands(def)
            .iter()
            .find_map(|&operand| find_compare(func, ValueId::new(operand), depth - 1, accept)),
        _ => None,
    }
}

/// The bits of `value` when the basis operands are ordered as `outcome`, or `None` when that
/// alone does not decide them.
fn value_under(
    func: &Function,
    value: ValueId,
    basis: Basis,
    outcome: Outcome,
    depth: u8,
) -> Option<u128> {
    if let Some((constant, _)) = const_int_of(func, value) {
        return Some(constant);
    }
    if depth == 0 {
        return None;
    }
    let bits = func.value_type(value)?.int_bits()?;
    let def = defining_inst(func, value)?;
    let ops = func.inst_raw_operands(def);
    let under = |operand: u32| value_under(func, ValueId::new(operand), basis, outcome, depth - 1);
    let raw = match (def.op, ops) {
        (Opcode::ICmp | Opcode::FCmp, &[lhs, rhs]) => {
            if def.flags != InstFlags::NONE {
                return None;
            }
            let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
            let (first, second) = basis.operands();
            let outcome = if same_operand(func, lhs, first) && same_operand(func, rhs, second) {
                outcome
            } else if same_operand(func, lhs, second) && same_operand(func, rhs, first) {
                match outcome {
                    Outcome::Less => Outcome::Greater,
                    Outcome::Greater => Outcome::Less,
                    same => same,
                }
            } else {
                return None;
            };
            u128::from(basis.holds(def.op, def.aux, outcome)?)
        }
        (Opcode::Select, &[condition, if_true, if_false]) => {
            under(if under(condition)? & 1 == 1 { if_true } else { if_false })?
        }
        (Opcode::ZExt | Opcode::Trunc, &[operand]) => under(operand)?,
        (Opcode::SExt, &[operand]) => {
            let from_bits = func.value_type(ValueId::new(operand))?.int_bits()?;
            sign_extend_bits(under(operand)?, from_bits) as u128
        }
        (Opcode::Not, &[operand]) => !under(operand)?,
        (Opcode::And, &[a, b]) => under(a)? & under(b)?,
        (Opcode::Or, &[a, b]) => under(a)? | under(b)?,
        (Opcode::Xor, &[a, b]) => under(a)? ^ under(b)?,
        _ => return None,
    };
    Some(mask_bits(raw, bits))
}

fn defining_inst(func: &Function, value: ValueId) -> Option<&Inst> {
    let meta = func.value_meta(value)?;
    let id = InstId::new(meta.def);
    let is_live = !meta.flags.contains(ValueFlags::IS_PARAM)
        && func.inst_links.get(id.index()).is_some_and(|links| links.block.is_valid());
    is_live.then(|| &func.insts[id.index()])
}

fn same_operand(func: &Function, a: ValueId, b: ValueId) -> bool {
    a == b
        || func.value_type(a) == func.value_type(b)
            && const_int_of(func, a).is_some()
            && const_int_of(func, a) == const_int_of(func, b)
}

/// Every incoming edge of `phi_id` with its answer to `question`.
pub(super) fn answers_per_edge(
    func: &Function,
    question: Question,
    phi_id: InstId,
) -> Option<Vec<(BlockId, Answer)>> {
    let mut merges = vec![phi_id];
    let mut edges = Vec::new();
    func.for_each_phi_incoming(&func.insts[phi_id.index()], |from, value| {
        edges.push((from, value));
    });
    edges
        .into_iter()
        .map(|(from, value)| Some((from, answer_for(func, question, value, &mut merges)?)))
        .collect()
}
