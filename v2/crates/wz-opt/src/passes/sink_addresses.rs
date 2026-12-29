//! Compute the address of a field where it is passed on instead of where it is first named.
//!
//! Loads and stores reach a field through the object pointer and an offset, so an address that is
//! also passed to a call on a rarely taken path is computed for that call alone. This pass
//! recreates it there from the object pointer.

use super::*;
use crate::passes::util::{insert_const_int_before, replace_use_in_inst};

const MAX_OFFSET: u128 = 4095;
const MAX_COPIES: usize = 4;

/// A pointer that is a constant number of bytes past another one.
#[derive(Clone, Copy)]
struct Field {
    base: ValueId,
    offset: u128,
}

/// The instructions that need a field address in a register, with the block that needs it.
type RegisterUses = FxHashMap<ValueId, Vec<(BlockId, InstId)>>;

pub(super) fn sink(func: &mut Function, cfg: &CfgInfo, dom: &DomTree, loops: &LoopForest) -> bool {
    let fields = collect_fields(func, cfg);
    if fields.is_empty() {
        return false;
    }
    let mut uses = collect_register_uses(func, cfg, &fields);
    let mut changed = false;
    for &bb in cfg.rpo() {
        let named: Vec<InstId> = func
            .block_insts(bb)
            .filter(|id| {
                let value = func.insts[id.index()].result;
                fields.contains_key(&value) && uses.contains_key(&value)
            })
            .collect();
        for id in named {
            let value = func.insts[id.index()].result;
            let Some((root, offset)) = root_of(func, &fields, &uses, value) else {
                continue;
            };
            if let Some(places) = places_for(func, bb, &uses[&value], dom, loops) {
                for (place, users) in places {
                    let copy = insert_field(func, value, root, offset, place);
                    for (at, user) in users {
                        replace_use(func, at, user, value, copy);
                    }
                }
                uses.remove(&value);
                changed = true;
            } else if fields[&value].base != root {
                let copy = insert_field(func, value, root, offset, id);
                crate::passes::util::replace_all_uses_with(func, value, copy);
                changed = true;
            }
        }
    }
    changed
}

fn collect_fields(func: &Function, cfg: &CfgInfo) -> FxHashMap<ValueId, Field> {
    let mut fields = FxHashMap::default();
    for &bb in cfg.rpo() {
        for id in func.block_insts(bb) {
            let inst = &func.insts[id.index()];
            if inst.op != Opcode::PtrOffset || !inst.result.is_valid() {
                continue;
            }
            let &[base, offset] = func.inst_raw_operands(inst) else {
                continue;
            };
            let Some((offset, _)) = const_int_of(func, ValueId::new(offset)) else {
                continue;
            };
            if offset <= MAX_OFFSET {
                fields.insert(inst.result, Field { base: ValueId::new(base), offset });
            }
        }
    }
    fields
}

fn collect_register_uses(
    func: &Function,
    cfg: &CfgInfo,
    fields: &FxHashMap<ValueId, Field>,
) -> RegisterUses {
    let mut uses = RegisterUses::default();
    for &bb in cfg.rpo() {
        for id in func.block_insts(bb) {
            let inst = &func.insts[id.index()];
            let ops = func.inst_raw_operands(inst);
            if inst.op == Opcode::Phi {
                func.for_each_phi_incoming(inst, |pred, value| {
                    if fields.contains_key(&value) && cfg.is_reachable(pred) {
                        uses.entry(value).or_default().push((pred, id));
                    }
                });
                continue;
            }
            let is_offset_base = |value: ValueId| match inst.op {
                Opcode::Load => ops[0] == value.raw(),
                Opcode::Store => ops[0] == value.raw() && ops[1] != value.raw(),
                Opcode::PtrOffset => fields.contains_key(&inst.result),
                _ => false,
            };
            for_each_safe_inst_use(func, inst, |value| {
                if fields.contains_key(&value) && !is_offset_base(value) {
                    let list = uses.entry(value).or_default();
                    if !list.contains(&(bb, id)) {
                        list.push((bb, id));
                    }
                }
            });
        }
    }
    uses
}

/// The nearest pointer behind `value` that is in a register anyway, and the distance from it.
/// `None` for slots and globals, whose addresses are cheap everywhere.
fn root_of(
    func: &Function,
    fields: &FxHashMap<ValueId, Field>,
    uses: &RegisterUses,
    value: ValueId,
) -> Option<(ValueId, u128)> {
    let first = fields[&value];
    let (mut root, mut offset) = (first.base, first.offset);
    while !uses.contains_key(&root)
        && let Some(next) = fields.get(&root)
        && offset + next.offset <= MAX_OFFSET
    {
        root = next.base;
        offset += next.offset;
    }
    let meta = func.value_meta(root)?;
    let is_param = meta.flags.contains(ValueFlags::IS_PARAM);
    let is_cheap = !is_param
        && matches!(
            func.insts[meta.def as usize].op,
            Opcode::AddrOfSlot | Opcode::AddrOfGlobal
        );
    (!is_cheap).then_some((root, offset))
}

type Places = Vec<(InstId, Vec<(BlockId, InstId)>)>;

/// Where to compute an address named in `def` so that every use is reached by one computation and
/// none runs more often than `def`. `None` when `def` or a block on every way out of it needs it.
fn places_for(
    func: &Function,
    def: BlockId,
    uses: &[(BlockId, InstId)],
    dom: &DomTree,
    loops: &LoopForest,
) -> Option<Places> {
    let mut blocks: Vec<BlockId> = Vec::new();
    for &(bb, _) in uses {
        if bb == def
            || !dom.dominates(def, bb)
            || loops.loop_depth(bb) > loops.loop_depth(def)
            || !is_non_eh_block(func, bb)
        {
            return None;
        }
        if !blocks.contains(&bb) {
            blocks.push(bb);
        }
    }
    let tops: Vec<BlockId> = blocks
        .iter()
        .copied()
        .filter(|&bb| !blocks.iter().any(|&other| other != bb && dom.dominates(other, bb)))
        .collect();
    if tops.is_empty() || tops.len() > MAX_COPIES {
        return None;
    }
    tops.into_iter()
        .map(|top| {
            let users: Vec<_> =
                uses.iter().copied().filter(|&(bb, _)| dom.dominates(top, bb)).collect();
            let first = func.block_insts(top).find(|&id| {
                func.insts[id.index()].op != Opcode::Phi && users.contains(&(top, id))
            });
            let place = first.unwrap_or(func.blocks[top.index()].last_inst);
            place.is_valid().then_some((place, users))
        })
        .collect()
}

/// Emits `root + offset` before `place` with the type of `value`.
fn insert_field(
    func: &mut Function,
    value: ValueId,
    root: ValueId,
    offset: u128,
    place: InstId,
) -> ValueId {
    let source = func.insts[func.values[value.index()].def as usize];
    let ops = func.inst_raw_operands(&source);
    let bytes_ty = func.values[ops[1] as usize].ty;
    let flags = if ops[0] == root.raw() { source.flags } else { InstFlags::NONE };
    let bytes = insert_const_int_before(func, place, bytes_ty, offset);
    let result = func.alloc_value(func.insts.len() as u32, func.values[value.index()].ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[root.raw(), bytes.raw()]);
    func.insert_inst_before(
        place,
        Inst { op: Opcode::PtrOffset, flags, result, ops_start, ops_len, aux: source.aux },
    );
    result
}

fn replace_use(func: &mut Function, at: BlockId, user: InstId, old: ValueId, new: ValueId) {
    if func.insts[user.index()].op == Opcode::Phi {
        replace_phi_incoming_val(func, user, at, old, new);
    } else {
        replace_use_in_inst(func, user, old, new);
    }
}

#[cfg(test)]
#[path = "sink_addresses_tests.rs"]
mod tests;
