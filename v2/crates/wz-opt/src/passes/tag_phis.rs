//! Simplifies the merged tag and payload of an inlined enum constructor.
//!
//! `match value.kind() { Kind::Int(int) => .., _ => .. }` inlines to one arm per variant, each
//! with a constant tag and its own payload, merged into two `Phi`s. Usually only one variant is
//! asked for, so most payloads are never read and most tags are only told apart from one constant.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId,
};

use super::cfg_simplify::LazyValUses;
use super::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of,
    insert_const_int_at_block_top, mask_bits, operand_pool_span, remove_phi_incoming,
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
    let mut changed = false;
    if !tag_phis.is_empty() {
        let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
        let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        changed |= clear_unread_payloads(func, cfg, dom, shared_val_uses, &tag_phis);
        if changed {
            return true;
        }
        changed |= replace_tags_with_answers(func, shared_val_uses, &tag_phis);
        if changed {
            return true;
        }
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

/// Every compare of `tag` (or of its zero-extension) against a constant, or `None` when the tag
/// is also used in some other way.
fn tag_compares(
    func: &Function,
    uses: &[Vec<(BlockId, InstId)>],
    tag: ValueId,
) -> (Vec<(InstId, ICmpPred, u128, u8)>, bool) {
    let mut compares = Vec::new();
    let mut only_compares = true;
    let mut pending = vec![tag];
    while let Some(value) = pending.pop() {
        let bits = func.value_type(value).and_then(TypeId::int_bits).unwrap_or(64);
        for &(_, user) in uses.get(value.index()).map_or(&[][..], Vec::as_slice) {
            let inst = func.insts[user.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::ZExt if value == tag => pending.push(inst.result),
                Opcode::ICmp if ops.len() >= 2 => {
                    let (lhs, rhs) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    let pred = ICmpPred::from_u16(inst.aux);
                    match (pred, const_int_of(func, rhs)) {
                        (Some(pred @ (ICmpPred::Eq | ICmpPred::Ne)), Some((constant, _)))
                            if lhs == value =>
                        {
                            compares.push((user, pred, mask_bits(constant, bits), bits));
                        }
                        _ => only_compares = false,
                    }
                }
                _ => only_compares = false,
            }
        }
    }
    (compares, only_compares)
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
    let (compares, _) = tag_compares(func, uses, tag);
    for (compare, pred, constant, _) in compares {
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

/// Replaces a tag that is only ever compared with constants by the answers to those compares.
fn replace_tags_with_answers(
    func: &mut Function,
    shared_val_uses: &mut LazyValUses,
    tag_phis: &[TagPhi],
) -> bool {
    let mut plans = Vec::new();
    {
        let uses = shared_val_uses.get_or_build(func);
        for (index, tag_phi) in tag_phis.iter().enumerate() {
            let tag = func.insts[tag_phi.inst.index()].result;
            let (compares, only_compares) = tag_compares(func, uses, tag);
            if only_compares && !compares.is_empty() && compares.len() <= MAX_TAG_COMPARES {
                plans.push((index, compares));
            }
        }
    }
    let mut answers: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead = Vec::new();
    for (index, compares) in &plans {
        let tag_phi = &tag_phis[*index];
        let source = func.insts[tag_phi.inst.index()];
        let tag_bits = func.value_type(source.result).and_then(TypeId::int_bits).unwrap_or(64);
        for &(compare, pred, constant, _) in compares {
            let result = func.insts[compare.index()].result;
            let no = insert_const_int_at_block_top(func, BlockId::new(0), TypeId::I1, 0);
            let yes = insert_const_int_at_block_top(func, BlockId::new(0), TypeId::I1, 1);
            let mut words = Vec::with_capacity(source.ops_len as usize);
            func.for_each_phi_incoming(&source, |from, _| {
                let is_equal = mask_bits(tag_phi.tags[&from], tag_bits) == constant;
                let answer = if is_equal == (pred == ICmpPred::Eq) { yes } else { no };
                words.extend([from.raw(), answer.raw()]);
            });
            let value = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insert_inst_before(
                tag_phi.inst,
                Inst {
                    op: Opcode::Phi,
                    flags: InstFlags::NONE,
                    result: value,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            answers.insert(result, value);
            dead.push(compare);
        }
    }
    batch_replace_uses(func, &answers);
    batch_unlink_insts_clean(func, &dead);
    !dead.is_empty()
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

fn merged_values_from(func: &Function, from: BlockId, target: BlockId) -> Vec<ValueId> {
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

fn same_values(func: &Function, left: &[ValueId], right: &[ValueId]) -> bool {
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
