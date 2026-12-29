//! Simplifies the merged tag and payload of an inlined enum constructor.
//!
//! `match value.kind() { Kind::Int(int) => .., _ => .. }` inlines to one arm per variant, each
//! with a constant tag and its own payload, merged into two `Phi`s. Usually only one variant is
//! asked for, so most payloads are never read and most tags are only told apart from one constant.
//!
//! A merged `Ordering` is the same thing with computed tags: `a.cmp(&b)` on one edge, `None` on
//! another. Its compares are answered per edge as well, by [`super::edge_answers`].

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId,
};

use super::cfg_simplify::LazyValUses;
use super::edge_answers::{Answer, Question, Widening, answers_per_edge, may_have_answer};
use super::util::{
    batch_replace_uses, batch_unlink_insts_clean, block_starts_with_catchswitch, const_int_of,
    insert_const_int_at_block_top, operand_pool_span, remove_phi_incoming,
};
use crate::analysis::{CfgInfo, DomTree};

const MAX_TAG_COMPARES: usize = 4;

struct TagPhi {
    block: BlockId,
    inst: InstId,
    tags: FxHashMap<BlockId, u128>,
}

pub(super) fn simplify_tag_phis(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let tag_phis = collect_tag_phis(func);
    if !tag_phis.is_empty() {
        let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        if clear_unread_payloads(func, cfg, dom, shared_val_uses, &tag_phis) {
            return true;
        }
    }
    if replace_tags_with_answers(func, shared_cfg, shared_dom, shared_val_uses) {
        return true;
    }
    merge_identical_switch_arms(func, shared_cfg)
}

fn collect_tag_phis(func: &Function) -> Vec<TagPhi> {
    let mut found = Vec::new();
    for bi in 1..func.blocks.len() {
        let block = BlockId::from_usize(bi);
        for iid in func.block_insts(block) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let is_int = func
                .value_type(inst.result)
                .and_then(TypeId::int_bits)
                .is_some_and(|bits| (2..=64).contains(&bits));
            if !is_int {
                continue;
            }
            let mut tags = FxHashMap::default();
            let mut all_const = true;
            func.for_each_phi_incoming(&inst, |pred, value| match const_int_of(func, value) {
                Some((bits, _)) => {
                    tags.insert(pred, bits);
                }
                None => all_const = false,
            });
            if all_const && tags.len() >= 2 {
                found.push(TagPhi { block, inst: iid, tags });
            }
        }
    }
    found
}

/// Every compare of `tag` (or of its extension) against a constant, and whether nothing else
/// that is still needed uses the tag.
fn tag_questions(
    func: &Function,
    uses: &[Vec<(BlockId, InstId)>],
    tag: ValueId,
) -> (Vec<(InstId, Question)>, bool) {
    let mut questions = Vec::new();
    let mut only_compares = true;
    let from_bits = func.value_type(tag).and_then(TypeId::int_bits).unwrap_or(64);
    let mut pending = vec![(tag, Widening::None)];
    while let Some((value, widening)) = pending.pop() {
        for &(_, user) in users_of(uses, value) {
            let inst = func.insts[user.index()];
            match inst.op {
                Opcode::ZExt if value == tag => pending.push((inst.result, Widening::Zero)),
                Opcode::SExt if value == tag => pending.push((inst.result, Widening::Sign)),
                Opcode::Phi if users_of(uses, inst.result).is_empty() => {}
                Opcode::ICmp => {
                    match Question::from_compare(func, &inst, value, widening, from_bits) {
                        Some(question) => questions.push((user, question)),
                        None => only_compares = false,
                    }
                }
                _ => only_compares = false,
            }
        }
    }
    (questions, only_compares)
}

fn users_of(uses: &[Vec<(BlockId, InstId)>], value: ValueId) -> &[(BlockId, InstId)] {
    uses.get(value.index()).map_or(&[], Vec::as_slice)
}

/// Replaces a payload with zero on every edge whose tag proves that nothing reads it.
fn clear_unread_payloads(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    shared_val_uses: &mut LazyValUses,
    tag_phis: &[TagPhi],
) -> bool {
    let mut cleared: Vec<(InstId, BlockId, TypeId)> = Vec::new();
    {
        let uses = shared_val_uses.get_or_build(func);
        for tag_phi in tag_phis {
            let tag = func.insts[tag_phi.inst.index()].result;
            let proven = proven_edges(func, cfg, uses, tag);
            if proven.is_empty() {
                continue;
            }
            for iid in func.block_insts(tag_phi.block) {
                let phi = func.insts[iid.index()];
                if phi.op != Opcode::Phi {
                    break;
                }
                let Some(ty) = func.value_type(phi.result) else {
                    continue;
                };
                if iid == tag_phi.inst
                    || !(ty.int_bits().is_some()
                        || matches!(ty, TypeId::PTR | TypeId::F32 | TypeId::F64))
                {
                    continue;
                }
                let Some(read_for) = tags_that_read(func, dom, uses, phi.result, &proven) else {
                    continue;
                };
                func.for_each_phi_incoming(&phi, |pred, value| {
                    let is_unread = tag_phi
                        .tags
                        .get(&pred)
                        .is_some_and(|tag| !read_for.contains(tag));
                    if is_unread && !is_constant(func, value) {
                        cleared.push((iid, pred, ty));
                    }
                });
            }
        }
    }
    let mut zeros: FxHashMap<TypeId, ValueId> = FxHashMap::default();
    for &(phi, pred, ty) in &cleared {
        let zero = *zeros
            .entry(ty)
            .or_insert_with(|| insert_const_int_at_block_top(func, BlockId::new(0), ty, 0));
        let inst = func.insts[phi.index()];
        let (start, len) = operand_pool_span(func, &inst);
        for slot in (0..len).step_by(2) {
            if func.operand_pool[start + slot] == pred.raw() {
                func.operand_pool[start + slot + 1] = zero.raw();
            }
        }
    }
    !cleared.is_empty()
}

fn is_constant(func: &Function, value: ValueId) -> bool {
    func.value_meta(value).is_some_and(|meta| {
        !meta.flags.contains(ValueFlags::IS_PARAM)
            && func.insts.get(meta.def as usize).is_some_and(|def| {
                matches!(
                    def.op,
                    Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat
                        | Opcode::ConstUndef | Opcode::ConstPoison
                )
            })
    })
}

/// Blocks entered only when the tag equals a known constant.
fn proven_edges(
    func: &Function,
    cfg: &CfgInfo,
    uses: &[Vec<(BlockId, InstId)>],
    tag: ValueId,
) -> Vec<(BlockId, u128)> {
    let mut proven = Vec::new();
    let (questions, _) = tag_questions(func, uses, tag);
    for (compare, Question { pred, constant, widening, .. }) in questions {
        if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) || widening == Widening::Sign {
            continue;
        }
        let answer = func.insts[compare.index()].result;
        for &(block, user) in uses.get(answer.index()).map_or(&[][..], Vec::as_slice) {
            let term = func.insts[user.index()];
            let ops = func.inst_raw_operands(&term);
            if term.op != Opcode::Branch || ops.len() < 3 || ops[1] == ops[2] {
                continue;
            }
            let equal = BlockId::new(if pred == ICmpPred::Eq { ops[1] } else { ops[2] });
            if cfg.preds(equal) == [block] {
                proven.push((equal, constant));
            }
        }
    }
    proven
}

/// The tags under which `payload` is read, or `None` when some read has no such proof.
fn tags_that_read(
    func: &Function,
    dom: &DomTree,
    uses: &[Vec<(BlockId, InstId)>],
    payload: ValueId,
    proven: &[(BlockId, u128)],
) -> Option<FxHashSet<u128>> {
    let mut read_for = FxHashSet::default();
    let mut read_at = |place: BlockId| {
        let tag = proven.iter().find(|(edge, _)| dom.dominates(*edge, place));
        tag.map(|&(_, tag)| read_for.insert(tag)).is_some()
    };
    for &(block, user) in uses.get(payload.index()).map_or(&[][..], Vec::as_slice) {
        let inst = func.insts[user.index()];
        let mut is_proven = true;
        if inst.op == Opcode::Phi {
            func.for_each_phi_incoming(&inst, |pred, value| {
                if value == payload {
                    is_proven &= read_at(pred);
                }
            });
        } else {
            is_proven = read_at(block);
        }
        if !is_proven {
            return None;
        }
    }
    Some(read_for)
}

/// One `i1` phi per merge the answer to a question passes through, innermost first.
type AnswerMerges = Vec<(InstId, Vec<(BlockId, Answer)>)>;

/// Replaces a tag that is only ever compared with constants by the answers to those compares.
fn replace_tags_with_answers(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let candidates = collect_answerable_phis(func);
    if candidates.is_empty() {
        return false;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let uses = shared_val_uses.get_or_build(func);
    let plans: Vec<(ValueId, InstId, AnswerMerges)> = candidates
        .into_iter()
        .filter_map(|phi| plan_answers(func, dom, uses, phi))
        .flatten()
        .collect();
    if plans.is_empty() {
        return false;
    }
    let no = insert_const_int_at_block_top(func, BlockId::new(0), TypeId::I1, 0);
    let yes = insert_const_int_at_block_top(func, BlockId::new(0), TypeId::I1, 1);
    let mut emitted: Vec<(BlockId, Answer, ValueId)> = Vec::new();
    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead = Vec::new();
    for (result, compare, merges) in plans {
        let mut merged: FxHashMap<InstId, ValueId> = FxHashMap::default();
        for (phi, edges) in merges {
            let mut words = Vec::with_capacity(edges.len() * 2);
            for (from, answer) in edges {
                let value = match answer {
                    Answer::Known(known) => if known { yes } else { no },
                    Answer::Same(existing) => existing,
                    Answer::Merged(inner) => merged[&inner],
                    Answer::Opposite(_) | Answer::Compare { .. } => {
                        emit_answer(func, &mut emitted, from, answer)
                    }
                };
                words.extend([from.raw(), value.raw()]);
            }
            let value = insert_i1_before(func, phi, Opcode::Phi, 0, &words);
            merged.insert(phi, value);
            replacements.insert(result, value);
        }
        dead.push(compare);
    }
    batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead);
    true
}

/// Integer phis whose incoming values are all constants, selects, extensions or phis.
fn collect_answerable_phis(func: &Function) -> Vec<InstId> {
    let mut found = Vec::new();
    for bi in 1..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let is_int = func
                .value_type(inst.result)
                .and_then(TypeId::int_bits)
                .is_some_and(|bits| (2..=64).contains(&bits));
            let mut answerable = is_int && inst.ops_len >= 4;
            if answerable {
                func.for_each_phi_incoming(&inst, |_, value| {
                    answerable = answerable && may_have_answer(func, value);
                });
            }
            if answerable {
                found.push(iid);
            }
        }
    }
    found
}

/// The replacement of every compare of `phi`, or `None` when one of them has to stay.
fn plan_answers(
    func: &Function,
    dom: &DomTree,
    uses: &[Vec<(BlockId, InstId)>],
    phi: InstId,
) -> Option<Vec<(ValueId, InstId, AnswerMerges)>> {
    let (questions, only_compares) = tag_questions(func, uses, func.insts[phi.index()].result);
    if !only_compares || questions.is_empty() || questions.len() > MAX_TAG_COMPARES {
        return None;
    }
    let mut computed = Vec::new();
    questions
        .into_iter()
        .map(|(compare, question)| {
            let mut merges = AnswerMerges::new();
            plan_merge(func, question, phi, &mut merges)?;
            for (merge, edges) in &merges {
                let is_affordable = edges
                    .iter()
                    .all(|&(from, answer)| can_compute(func, dom, *merge, from, answer, &mut computed));
                if !is_affordable || *merge != phi && !is_only_merged_or_compared(func, uses, *merge) {
                    return None;
                }
            }
            Some((func.insts[compare.index()].result, compare, merges))
        })
        .collect()
}

fn plan_merge(
    func: &Function,
    question: Question,
    phi: InstId,
    merges: &mut AnswerMerges,
) -> Option<()> {
    if merges.iter().any(|(planned, _)| *planned == phi) {
        return Some(());
    }
    let edges = answers_per_edge(func, question, phi)?;
    for &(_, answer) in &edges {
        if let Answer::Merged(inner) = answer {
            plan_merge(func, question, inner, merges)?;
        }
    }
    merges.push((phi, edges));
    Some(())
}

/// Allows one new instruction per predecessor, and no new compare on a loop's back edge: that one
/// could itself ask about a merged value of the previous iteration, without end.
fn can_compute(
    func: &Function,
    dom: &DomTree,
    merge: InstId,
    from: BlockId,
    answer: Answer,
    computed: &mut Vec<(BlockId, Answer)>,
) -> bool {
    match answer {
        Answer::Known(_) | Answer::Same(_) | Answer::Merged(_) => return true,
        Answer::Compare { .. } if dom.dominates(func.inst_links[merge.index()].block, from) => {
            return false;
        }
        Answer::Opposite(_) | Answer::Compare { .. } => {}
    }
    if block_starts_with_catchswitch(func, from) {
        return false;
    }
    match computed.iter().find(|(block, _)| *block == from) {
        Some((_, existing)) => *existing == answer,
        None => {
            computed.push((from, answer));
            true
        }
    }
}

fn is_only_merged_or_compared(
    func: &Function,
    uses: &[Vec<(BlockId, InstId)>],
    phi: InstId,
) -> bool {
    users_of(uses, func.insts[phi.index()].result).iter().all(|&(_, user)| {
        matches!(
            func.insts[user.index()].op,
            Opcode::Phi | Opcode::ICmp | Opcode::ZExt | Opcode::SExt
        )
    })
}

/// Computes `answer` at the end of `from`, once per block.
fn emit_answer(
    func: &mut Function,
    emitted: &mut Vec<(BlockId, Answer, ValueId)>,
    from: BlockId,
    answer: Answer,
) -> ValueId {
    if let Some(&(_, _, value)) =
        emitted.iter().find(|(block, computed, _)| *block == from && *computed == answer)
    {
        return value;
    }
    let before = func.blocks[from.index()].last_inst;
    let value = match answer {
        Answer::Compare { op, pred, lhs, rhs } => {
            insert_i1_before(func, before, op, pred, &[lhs.raw(), rhs.raw()])
        }
        Answer::Opposite(existing) => {
            insert_i1_before(func, before, Opcode::Not, 0, &[existing.raw()])
        }
        Answer::Known(_) | Answer::Same(_) | Answer::Merged(_) => {
            unreachable!("nothing to compute for {answer:?}")
        }
    };
    emitted.push((from, answer, value));
    value
}

fn insert_i1_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    aux: u16,
    words: &[u32],
) -> ValueId {
    let result = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(words);
    func.insert_inst_before(
        before,
        Inst { op, flags: InstFlags::NONE, result, ops_start, ops_len, aux },
    );
    result
}

/// Sends every case of a switch that leads through an empty block to the same place with the same
/// merged values through a single one of those blocks.
fn merge_identical_switch_arms(func: &mut Function, shared_cfg: &mut Option<CfgInfo>) -> bool {
    let switches: Vec<(BlockId, InstId)> = (0..func.blocks.len())
        .map(BlockId::from_usize)
        .filter_map(|block| {
            let last = func.blocks[block.index()].last_inst;
            let is_switch = last.is_valid() && func.insts[last.index()].op == Opcode::Switch;
            is_switch.then_some((block, last))
        })
        .collect();
    if switches.is_empty() {
        return false;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut changed = false;
    for (block, last) in switches {
        if !cfg.is_reachable(block) {
            continue;
        }
        let term = func.insts[last.index()];
        let mut kept: Vec<(BlockId, BlockId, Vec<ValueId>)> = Vec::new();
        let mut merged: FxHashMap<BlockId, BlockId> = FxHashMap::default();
        let mut seen = FxHashSet::default();
        for arm in func.terminator_succs(&term) {
            if !seen.insert(arm) || cfg.preds(arm).iter().any(|&pred| pred != block) {
                continue;
            }
            let arm_block = &func.blocks[arm.index()];
            let only = func.insts[arm_block.first_inst.index()];
            if arm_block.first_inst != arm_block.last_inst || only.op != Opcode::Jump {
                continue;
            }
            let target = BlockId::new(func.inst_raw_operands(&only)[0]);
            let values = merged_values_from(func, arm, target);
            match kept.iter().find(|(_, to, with)| *to == target && same_values(func, with, &values))
            {
                Some(&(keep, _, _)) => {
                    merged.insert(arm, keep);
                    remove_phi_incoming(func, target, arm);
                }
                None => kept.push((arm, target, values)),
            }
        }
        if merged.is_empty() {
            continue;
        }
        let default_slot = term.ops_start as usize + 1;
        let default_arm = BlockId::new(func.operand_pool[default_slot]);
        if let Some(keep) = merged.get(&default_arm) {
            func.operand_pool[default_slot] = keep.raw();
        }
        for (_, arm) in &mut func.aux_switches[term.aux as usize].cases {
            if let Some(&keep) = merged.get(arm) {
                *arm = keep;
            }
        }
        changed = true;
    }
    changed
}

pub(super) fn merged_values_from(func: &Function, from: BlockId, target: BlockId) -> Vec<ValueId> {
    func.block_insts(target)
        .map(|iid| func.insts[iid.index()])
        .take_while(|inst| inst.op == Opcode::Phi)
        .map(|phi| {
            let mut found = ValueId::INVALID;
            func.for_each_phi_incoming(&phi, |pred, value| {
                if pred == from {
                    found = value;
                }
            });
            found
        })
        .collect()
}

pub(super) fn same_values(func: &Function, left: &[ValueId], right: &[ValueId]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(&a, &b)| {
            a.is_valid()
                && b.is_valid()
                && (a == b
                    || const_int_of(func, a).is_some()
                        && const_int_of(func, a) == const_int_of(func, b)
                        && func.value_type(a) == func.value_type(b))
        })
}

#[cfg(test)]
#[path = "edge_answers_tests.rs"]
mod edge_answers_tests;

#[cfg(test)]
mod tests {
    use super::super::cfg_simplify::CfgSimplifyPass;
    use crate::analysis::CfgInfo;
    use crate::passes::dce_dse::DseAdcePass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn asking_for_one_variant_removes_the_switch_over_the_others() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let read = mb.declare_extern(
            "read",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let fid = mb.declare_function(
            "int_or_zero",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (kind, raw) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let arms: Vec<_> = (0..5).map(|_| fb.create_block()).collect();
            let merge = fb.create_block();
            let later = fb.create_block();
            let int = fb.create_block();
            let other = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let two = fb.const_int(TypeId::I64, 2);
            let tags: Vec<_> = (2..7).map(|tag| fb.const_int(TypeId::I64, tag)).collect();
            let cases = (0..4).map(|case| (case as u128, arms[case])).collect();
            fb.switch(kind, arms[4], cases);
            let mut payloads = Vec::new();
            for (index, &arm) in arms.iter().enumerate() {
                fb.switch_to_block(arm);
                payloads.push(fb.binop(Opcode::Xor, InstFlags::NONE, raw, tags[index]));
                fb.jump(merge);
            }
            fb.switch_to_block(merge);
            let incoming = |values: &[wz_ir::ValueId]| -> Vec<_> {
                arms.iter().copied().zip(values.iter().copied()).collect()
            };
            let (_, tag) = fb.phi(TypeId::I64, &incoming(&tags));
            let (_, payload) = fb.phi(TypeId::I64, &incoming(&payloads));
            let seen = fb.call(read, &[raw], TypeId::I64, None, None).unwrap();
            fb.jump(later);
            fb.switch_to_block(later);
            let is_int = fb.icmp(ICmpPred::Eq, tag, two);
            fb.branch(is_int, int, other);
            fb.switch_to_block(int);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, payload, seen);
            fb.ret(&[sum]);
            fb.switch_to_block(other);
            fb.ret(&[zero]);
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for _ in 0..3 {
            let mut cache = FunctionAnalysisCache::default();
            let func = module.defined_func_mut(fid).unwrap();
            CfgSimplifyPass.run(func, None, &cfg, &mut cache).unwrap();
            DseAdcePass
                .run(func, None, &cfg, &mut FunctionAnalysisCache::default())
                .unwrap();
        }
        verify_module(&module).unwrap();
        let func = module.defined_func(fid).unwrap();
        let reachable = CfgInfo::compute(func);
        let payloads = reachable
            .rpo()
            .iter()
            .flat_map(|&block| func.block_insts(block))
            .filter(|iid| func.insts[iid.index()].op == Opcode::Xor)
            .count();
        let dump = wz_ir::print::print_function(&module, func);
        assert_eq!(payloads, 1, "only the integer payload is ever read:\n{dump}");
    }
}
