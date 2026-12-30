//! Builds values straight in the memory they end up in.
//!
//! `Box::new(value)` and `Rc::new(value)` fill a local slot, allocate, and copy the slot into the
//! new memory. When nothing else looks at the slot, the writes can happen where the copy is and go
//! to the copy's destination, which leaves neither the slot nor the copy.

use wz_ir::{
    BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, SlotId, TypeId, ValueFlags,
    ValueId,
};
use wz_target::OptLevel;

use crate::analysis::alias::{
    AliasResult, alias_with_module, compute_escape_map, compute_noalias_param_safe, ptr_base_param,
    ptr_base_slot,
};
use crate::analysis::{CfgInfo, EscapeKind};
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, for_each_inst_value_use, insert_const_int_before,
    operand_pool_span,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Blocks before the one with the copy that are searched for the writes.
const MAX_BLOCKS: usize = 4;
/// Writes that are moved for one copy.
const MAX_WRITES: usize = 48;
/// Computed values that may stay live until the copy; more would spill around the allocation.
const MAX_HELD: usize = 8;

/// Redirects the writes of a slot that is only copied once to the destination of that copy.
#[derive(Copy, Clone, Debug, Default)]
pub struct BuildInPlacePass;

impl FunctionPass for BuildInPlacePass {
    fn name(&self) -> &'static str {
        "build-in-place"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg.level, OptLevel::None | OptLevel::Less) || func.slots.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let copies = whole_slot_copies(func);
        if copies.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let mut changed = false;
        let mut escapes = compute_escape_map(func, None);
        for copy in copies {
            let plan = plan(func, module, analyses.cfg(func), &escapes, &copy, ptr_bytes);
            if let Some(plan) = plan {
                apply(func, &copy, plan);
                escapes = compute_escape_map(func, None);
                changed = true;
            }
        }
        Ok(if changed {
            PreservedAnalyses::NONE
        } else {
            PreservedAnalyses::ALL
        })
    }
}

/// A `Memcpy` of a local slot into other memory.
struct SlotCopy {
    inst: InstId,
    slot: SlotId,
    from: i128,
    len: i128,
}

/// A write into the copied slot, with the place it has in the copy.
struct Write {
    inst: InstId,
    at: i128,
}

struct Plan {
    writes: Vec<Write>,
    markers: Vec<InstId>,
}

fn whole_slot_copies(func: &Function) -> Vec<SlotCopy> {
    let mut copies = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Memcpy || inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            let Some((slot, from)) = slot_place(func, ValueId::new(ops[1])) else {
                continue;
            };
            let Some((len, _)) = const_int_of(func, ValueId::new(ops[2])) else {
                continue;
            };
            copies.push(SlotCopy { inst: iid, slot, from, len: len as i128 });
        }
    }
    copies
}

/// The slot `ptr` points into and the constant distance from its start.
fn slot_place(func: &Function, mut ptr: ValueId) -> Option<(SlotId, i128)> {
    let mut offset = 0i128;
    for _ in 0..16 {
        let inst = definition(func, ptr)?;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => return Some((SlotId::new(ops[0]), offset)),
            Opcode::PtrOffset if ops.len() == 2 => {
                let (step, bits) = const_int_of(func, ValueId::new(ops[1]))?;
                if bits != 64 {
                    return None;
                }
                offset += i128::from(step as u64 as i64);
                ptr = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

fn definition(func: &Function, value: ValueId) -> Option<Inst> {
    let meta = func.value_meta(value)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize).copied()
}

fn plan(
    func: &Function,
    module: Option<&Module>,
    cfg: &CfgInfo,
    escapes: &[EscapeKind],
    copy: &SlotCopy,
    ptr_bytes: u32,
) -> Option<Plan> {
    if escapes.get(copy.slot.index()) != Some(&EscapeKind::NoEscape) {
        return None;
    }
    let target = ValueId::new(func.inst_raw_operands(&func.insts[copy.inst.index()])[0]);
    if ptr_base_slot(func, target) == Some(copy.slot) {
        return None;
    }
    let path = path_to(func, cfg, copy.inst);
    let mut writes = Vec::new();
    let mut markers = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            if iid == copy.inst || !touches(func, iid, copy.slot) {
                continue;
            }
            if is_marker(func.insts[iid.index()].op) {
                markers.push(iid);
                continue;
            }
            let at = path.iter().position(|&step| step == iid)?;
            writes.push((at, write_into(func, iid, copy, ptr_bytes)?));
        }
    }
    writes.sort_by_key(|&(at, _)| at);
    let ready = !writes.is_empty()
        && writes.len() <= MAX_WRITES
        && held_values(func, &writes) <= MAX_HELD
        && writes
            .iter()
            .all(|(at, write)| can_wait(func, module, escapes, write.inst, &path[at + 1..], copy.slot, ptr_bytes));
    ready.then(|| Plan {
        writes: writes.into_iter().map(|(_, write)| write).collect(),
        markers,
    })
}

/// The instructions that always run, in this order, right before `copy`: those of its block and of
/// the blocks that are the only way into it.
fn path_to(func: &Function, cfg: &CfgInfo, copy: InstId) -> Vec<InstId> {
    let last = func.inst_links[copy.index()].block;
    let mut blocks = vec![last];
    while blocks.len() <= MAX_BLOCKS {
        match cfg.preds(blocks[blocks.len() - 1]) {
            &[before] if !blocks.contains(&before) => blocks.push(before),
            _ => break,
        }
    }
    blocks
        .iter()
        .rev()
        .flat_map(|&block| func.block_insts(block))
        .take_while(|&iid| iid != copy)
        .collect()
}

/// Whether `iid` uses `slot` other than by computing an address in it.
fn touches(func: &Function, iid: InstId, slot: SlotId) -> bool {
    let inst = func.insts[iid.index()];
    match inst.op {
        Opcode::AddrOfSlot | Opcode::PtrOffset => false,
        op if is_marker(op) => func.inst_raw_operands(&inst)[0] == slot.raw(),
        _ => {
            let mut used = false;
            for_each_inst_value_use(func, &inst, |value| {
                used |= ptr_base_slot(func, value) == Some(slot);
            });
            used
        }
    }
}

const fn is_marker(op: Opcode) -> bool {
    matches!(op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
}

/// `iid` as a write that stays inside the copied part of the slot and uses the slot for nothing else.
fn write_into(func: &Function, iid: InstId, copy: &SlotCopy, ptr_bytes: u32) -> Option<Write> {
    let inst = func.insts[iid.index()];
    if inst.flags.contains(InstFlags::VOLATILE) {
        return None;
    }
    let size = written_bytes(func, &inst, ptr_bytes)?;
    let ops = func.inst_raw_operands(&inst);
    let (slot, offset) = slot_place(func, ValueId::new(ops[0]))?;
    let at = offset - copy.from;
    let source_is_slot = ptr_base_slot(func, ValueId::new(ops[1])) == Some(copy.slot);
    (slot == copy.slot && !source_is_slot && at >= 0 && at + size <= copy.len)
        .then_some(Write { inst: iid, at })
}

fn written_bytes(func: &Function, inst: &Inst, ptr_bytes: u32) -> Option<i128> {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Store => {
            let ty = func.value_type(ValueId::new(ops[1]))?;
            ty.byte_size(ptr_bytes).map(i128::from)
        }
        Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
            const_int_of(func, ValueId::new(ops[2])).map(|(len, _)| len as i128)
        }
        _ => None,
    }
}

fn held_values(func: &Function, writes: &[(usize, Write)]) -> usize {
    writes
        .iter()
        .filter(|(_, write)| {
            let inst = func.insts[write.inst.index()];
            let value = ValueId::new(func.inst_raw_operands(&inst)[1]);
            inst.op == Opcode::Store
                && !definition(func, value).is_some_and(|def| {
                    matches!(def.op, Opcode::ConstInt | Opcode::ConstZero | Opcode::AddrOfGlobal)
                })
        })
        .count()
}

/// Whether `write` means the same after `later` has run. A store does, because nothing else sees
/// the slot; a copy into the slot also needs its source to stay as it is.
fn can_wait(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    write: InstId,
    later: &[InstId],
    built: SlotId,
    ptr_bytes: u32,
) -> bool {
    let inst = func.insts[write.index()];
    if !matches!(inst.op, Opcode::Memcpy | Opcode::Memmove) {
        return true;
    }
    let ops = func.inst_raw_operands(&inst);
    let source = ValueId::new(ops[1]);
    let Some(size) = written_bytes(func, &inst, ptr_bytes) else {
        return false;
    };
    let source_slot = ptr_base_slot(func, source);
    let private = source_slot
        .is_some_and(|slot| escapes.get(slot.index()) == Some(&EscapeKind::NoEscape));
    let owned = owned_param(func, source);
    later.iter().all(|&iid| {
        let next = func.insts[iid.index()];
        let next_ops = func.inst_raw_operands(&next);
        match next.op {
            Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                let into = ValueId::new(next_ops[0]);
                ptr_base_slot(func, into) == Some(built)
                    || written_bytes(func, &next, ptr_bytes).is_some_and(|written| {
                        alias_with_module(
                            func,
                            module,
                            escapes,
                            source,
                            size as u64,
                            into,
                            written as u64,
                        ) == AliasResult::NoAlias
                    })
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                source_slot.is_none_or(|slot| slot.raw() != next_ops[0])
            }
            Opcode::Call => private || (owned.is_some() && !mentions_param(func, &next, owned)),
            op => private || only_computes(op),
        }
    })
}

/// The parameter `source` points into, if only this function has its address.
fn owned_param(func: &Function, source: ValueId) -> Option<u32> {
    let param = ptr_base_param(func, source)?;
    let safe = compute_noalias_param_safe(func, None);
    (safe.get(param as usize) == Some(&true)).then_some(param)
}

fn mentions_param(func: &Function, inst: &Inst, param: Option<u32>) -> bool {
    let mut mentioned = false;
    for_each_inst_value_use(func, inst, |value| {
        mentioned |= param.is_some() && ptr_base_param(func, value) == param;
    });
    mentioned
}

const fn only_computes(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::PtrOffset
            | Opcode::Load
            | Opcode::ICmp
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Select
            | Opcode::Phi
            | Opcode::Bitcast
            | Opcode::PtrToInt
            | Opcode::IntToPtr
            | Opcode::Jump
            | Opcode::Branch
            | Opcode::Switch
    )
}

fn apply(func: &mut Function, copy: &SlotCopy, plan: Plan) {
    let copy_inst = func.insts[copy.inst.index()];
    let copy_ops = func.inst_raw_operands(&copy_inst);
    let (target, copy_align) = (ValueId::new(copy_ops[0]), copy_ops[3].max(1));
    let mut dead = plan.markers;
    for write in plan.writes {
        let place = place_in(func, copy.inst, target, write.at);
        let mut moved = func.insts[write.inst.index()];
        let (start, len) = operand_pool_span(func, &moved);
        let mut ops: Vec<u32> = func.operand_pool[start..start + len].to_vec();
        ops[0] = place.raw();
        let align = ops.len() - 1;
        ops[align] = ops[align].min(copy_align).max(1);
        moved.ops_start = func.operand_pool.len() as u32;
        func.operand_pool.extend(ops);
        func.insert_inst_before(copy.inst, moved);
        dead.push(write.inst);
    }
    dead.push(copy.inst);
    batch_unlink_insts_clean(func, &dead);
}

fn place_in(func: &mut Function, before: InstId, target: ValueId, at: i128) -> ValueId {
    if at == 0 {
        return target;
    }
    let step = insert_const_int_before(func, before, TypeId::I64, at as u128);
    let result = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
    let ops_start = func.operand_pool.len() as u32;
    func.operand_pool.extend([target.raw(), step.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::PtrOffset,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len: 2,
            ops_start,
            result,
        },
    );
    result
}

#[cfg(test)]
#[path = "build_in_place_tests.rs"]
mod tests;
