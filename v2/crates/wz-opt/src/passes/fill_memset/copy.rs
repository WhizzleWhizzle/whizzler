//! Byte copy loops to `Opcode::Memcpy`, and the null exits that hide them.
//!
//! `for (slot, byte) in dst.iter_mut().zip(src) { slot.write(*byte) }` becomes a loop that
//! tests `dst + i` against null in every iteration, because `Option<&mut T>` spells `None`
//! as a null pointer. [`drop_dead_null_exits`] removes that test and [`lower_copy_loops`]
//! turns what is left into one `Memcpy` when both ranges are proven disjoint.

use super::*;
use crate::analysis::{
    AliasResult, AllocatorKind, alias_scope_valid_mask_for_loop, alias_with_module,
    classify_callee_allocator, scoped_noalias_with_mask,
};
use crate::passes::util::{
    for_each_inst_value_use, replace_terminator_target, replace_use_in_inst, unlink_inst_clean,
};
use rustc_hash::FxHashMap;
use wz_ir::{CallTarget, FuncId};

const MAX_LOOP_BLOCKS: usize = 4;
const MAX_PTR_STEPS: usize = 32;

struct DeadExit {
    block: BlockId,
    keep: BlockId,
    drop: BlockId,
}

/// Turns exits taken when the address of a loop access is null into plain jumps, in loops
/// that store.
///
/// The first address is a non-null base. Every later one follows an access in the iteration
/// before it that ended right below it, so a null address would mean that access touched the
/// last byte of the address space, which no allocation contains.
pub(super) fn drop_dead_null_exits(
    func: &mut Function,
    analyses: &mut FunctionAnalysisCache,
    ptr_bytes: u32,
) -> bool {
    let (_, dom, loops) = analyses.cfg_dom_loops(func);
    let mut dead = Vec::new();
    for lp in &loops.loops {
        if lp.children.is_empty()
            && lp.latches.len() == 1
            && lp.blocks.len() <= MAX_LOOP_BLOCKS
            && has_plain_store(func, lp)
        {
            let exits = lp.blocks.iter();
            dead.extend(exits.filter_map(|&bb| match_dead_null_exit(func, dom, lp, bb, ptr_bytes)));
        }
    }
    for &DeadExit { block, keep, drop } in &dead {
        let term = func.blocks[block.index()].last_inst;
        remove_phi_incoming(func, drop, block);
        unlink_inst_clean(func, term);
        append_jump(func, block, keep);
    }
    if dead.is_empty() {
        return false;
    }
    func.recompute_cfg();
    true
}

fn has_plain_store(func: &Function, lp: &LoopInfo) -> bool {
    lp.blocks
        .iter()
        .flat_map(|&bb| func.block_insts(bb))
        .map(|iid| func.insts[iid.index()])
        .any(|inst| inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE))
}

fn match_dead_null_exit(
    func: &Function,
    dom: &DomTree,
    lp: &LoopInfo,
    block: BlockId,
    ptr_bytes: u32,
) -> Option<DeadExit> {
    let preheader = lp.preheader?;
    let latch = lp.latches[0];
    let term = last_inst(func, block)?;
    if term.op != Opcode::Branch {
        return None;
    }
    let &[cond, on_true, on_false] = func.inst_raw_operands(&term) else {
        return None;
    };
    let cmp = def_inst(func, ValueId::new(cond))?;
    let ptr = null_compared_ptr(func, &cmp)?;
    let (drop, keep) = match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => (BlockId::new(on_true), BlockId::new(on_false)),
        ICmpPred::Ne => (BlockId::new(on_false), BlockId::new(on_true)),
        _ => return None,
    };
    if lp.blocks.contains(&drop) || !lp.blocks.contains(&keep) {
        return None;
    }
    let loop_defs = loop_defs(func, lp);
    lp.blocks
        .iter()
        .filter(|&&bb| dom.dominates(bb, latch))
        .flat_map(|&bb| func.block_insts(bb))
        .find_map(|iid| {
            let access = func.insts[iid.index()];
            if plain_access_ptr(func, &access)? != ptr {
                return None;
            }
            let width = access_width(func, &access, ptr_bytes)?;
            let iv = func
                .block_insts(lp.header)
                .take_while(|id| func.insts[id.index()].op == Opcode::Phi)
                .map(|id| func.insts[id.index()].result)
                .find(|&iv| counts_from_zero(func, iv, preheader, latch))?;
            let base = match_indexed_ptr(func, ptr, iv, width, &loop_defs)?;
            base_is_nonnull(func, dom, base, preheader, ptr_bytes).then_some(())
        })?;
    Some(DeadExit { block, keep, drop })
}

/// Whether `base` is flagged non-null, or an access that ran before the loop ended right
/// below it.
fn base_is_nonnull(
    func: &Function,
    dom: &DomTree,
    base: ValueId,
    preheader: BlockId,
    ptr_bytes: u32,
) -> bool {
    if func
        .value_meta(base)
        .is_some_and(|meta| meta.flags.contains(ValueFlags::NON_NULL))
    {
        return true;
    }
    let Some((root, offset)) = const_ptr_root(func, base) else {
        return false;
    };
    (0..func.blocks.len())
        .map(BlockId::from_usize)
        .filter(|&bb| dom.dominates(bb, preheader))
        .flat_map(|bb| func.block_insts(bb))
        .any(|iid| {
            let access = func.insts[iid.index()];
            plain_access_ptr(func, &access)
                .and_then(|ptr| const_ptr_root(func, ptr))
                .zip(access_width(func, &access, ptr_bytes))
                .is_some_and(|((at, start), width)| {
                    at == root && start.wrapping_add(width) == offset
                })
        })
}

struct CopyPlan {
    preheader: BlockId,
    header: BlockId,
    exit: BlockId,
    iv: ValueId,
    dst: ValueId,
    src: ValueId,
    count: ValueId,
    iv_uses: Vec<InstId>,
    exit_phis: Vec<(InstId, ValueId)>,
}

/// Replaces loops that only copy `count` bytes between disjoint ranges by one `Memcpy`.
pub(super) fn lower_copy_loops(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if is_copy_routine(&func.name) {
        return false;
    }
    let (cfg_info, dom, loops) = analyses.cfg_dom_loops(func);
    let mut plans = Vec::new();
    let mut escapes = None;
    for lp in &loops.loops {
        if let Some((plan, store, load)) = match_copy_loop(func, cfg_info, dom, lp) {
            let escapes = escapes.get_or_insert_with(|| compute_escape_map(func, None));
            let scopes = alias_scope_valid_mask_for_loop(func, dom, lp.header);
            if scoped_noalias_with_mask(func, scopes, store, load)
                || ranges_disjoint(func, module, escapes, cfg_info, &plan)
            {
                plans.push(plan);
            }
        }
    }
    let changed = !plans.is_empty();
    resolve_counters(&mut plans);
    for plan in plans {
        lower_copy_loop(func, plan);
    }
    if changed {
        func.recompute_cfg();
    }
    changed
}

/// Whether `name` is a copy routine that a `Memcpy` may be lowered to a call of.
fn is_copy_routine(name: &str) -> bool {
    name.contains("memcpy") || name.contains("memmove")
}

/// Replaces the counter of one planned loop by its count wherever another plan reads it, as
/// when the first loop's final counter bounds the second loop.
fn resolve_counters(plans: &mut [CopyPlan]) {
    let counts: FxHashMap<ValueId, ValueId> =
        plans.iter().map(|plan| (plan.iv, plan.count)).collect();
    let resolve = |value: &mut ValueId| {
        while let Some(&count) = counts.get(value) {
            *value = count;
        }
    };
    for plan in plans {
        resolve(&mut plan.count);
        for (_, value) in &mut plan.exit_phis {
            resolve(value);
        }
    }
}

fn match_copy_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> Option<(CopyPlan, InstId, InstId)> {
    if !lp.children.is_empty()
        || lp.latches.len() != 1
        || !(2..=MAX_LOOP_BLOCKS).contains(&lp.blocks.len())
        || lp
            .blocks
            .iter()
            .any(|bb| func.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let (preheader, header, latch) = (lp.preheader?, lp.header, lp.latches[0]);
    if last_inst(func, preheader)?.op != Opcode::Jump || cfg_info.preds(header).len() != 2 {
        return None;
    }
    let test = last_inst(func, header)?;
    let &[cond, on_true, on_false] = func.inst_raw_operands(&test) else {
        return None;
    };
    let (on_true, on_false) = (BlockId::new(on_true), BlockId::new(on_false));
    if test.op != Opcode::Branch || lp.blocks.contains(&on_true) == lp.blocks.contains(&on_false) {
        return None;
    }
    let continues_on_true = lp.blocks.contains(&on_true);
    let exit = if continues_on_true { on_false } else { on_true };
    if lp
        .blocks
        .iter()
        .any(|&bb| bb != header && last_inst(func, bb).is_none_or(|t| t.op != Opcode::Jump))
    {
        return None;
    }

    let loop_defs = loop_defs(func, lp);
    let (load, store) = only_load_and_store(func, lp)?;
    let (load_inst, store_inst) = (func.insts[load.index()], func.insts[store.index()]);
    if ValueId::new(func.inst_raw_operands(&store_inst)[1]) != load_inst.result
        || func.value_type(load_inst.result) != Some(TypeId::I8)
    {
        return None;
    }

    let (iv, count) = match_count(func, ValueId::new(cond), continues_on_true, &loop_defs)?;
    if func.value_type(iv) != Some(TypeId::I64) || !counts_from_zero(func, iv, preheader, latch) {
        return None;
    }
    let dst = match_indexed_ptr(
        func,
        plain_access_ptr(func, &store_inst)?,
        iv,
        1,
        &loop_defs,
    )?;
    let src = match_indexed_ptr(func, plain_access_ptr(func, &load_inst)?, iv, 1, &loop_defs)?;
    if [dst, src, count]
        .iter()
        .any(|&v| !value_dominates_block(func, dom, v, preheader))
    {
        return None;
    }

    let iv_uses = outside_uses_of_iv(func, lp, iv, &loop_defs)?;
    let mut exit_phis = Vec::new();
    for iid in func
        .block_insts(exit)
        .take_while(|id| func.insts[id.index()].op == Opcode::Phi)
    {
        let (_, value) = func
            .phi_incomings(&func.insts[iid.index()])
            .into_iter()
            .find(|&(pred, _)| pred == header)?;
        let value = if value == iv { count } else { value };
        if !value_dominates_block(func, dom, value, preheader) {
            return None;
        }
        exit_phis.push((iid, value));
    }
    let plan = CopyPlan {
        preheader,
        header,
        exit,
        iv,
        dst,
        src,
        count,
        iv_uses,
        exit_phis,
    };
    Some((plan, store, load))
}

/// The one load and the one store of a loop whose other instructions are pure. Neither may
/// sit in the header, which also runs when the loop ends.
fn only_load_and_store(func: &Function, lp: &LoopInfo) -> Option<(InstId, InstId)> {
    let (mut load, mut store) = (None, None);
    let insts = lp
        .blocks
        .iter()
        .flat_map(|&bb| func.block_insts(bb).map(move |iid| (bb, iid)));
    for (bb, iid) in insts {
        let inst = func.insts[iid.index()];
        let slot = match inst.op {
            Opcode::Load => &mut load,
            Opcode::Store => &mut store,
            _ if !inst.op.is_eh_pad()
                && classify_inst_effect(func, &inst, None) == EffectKind::Pure =>
            {
                continue;
            }
            _ => return None,
        };
        if bb == lp.header
            || inst.flags.contains(InstFlags::VOLATILE)
            || slot.replace(iid).is_some()
        {
            return None;
        }
    }
    load.zip(store)
}

/// Matches the header test `iv < count` or `iv != count` in either operand order.
fn match_count(
    func: &Function,
    cond: ValueId,
    continues_on_true: bool,
    loop_defs: &FxHashSet<ValueId>,
) -> Option<(ValueId, ValueId)> {
    let cmp = def_inst(func, cond)?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let &[lhs, rhs] = func.inst_raw_operands(&cmp) else {
        return None;
    };
    let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
    let (iv_first, iv_last) = if continues_on_true {
        (ICmpPred::Ult, ICmpPred::Ugt)
    } else {
        (ICmpPred::Uge, ICmpPred::Ule)
    };
    let differs = if continues_on_true {
        ICmpPred::Ne
    } else {
        ICmpPred::Eq
    };
    let pred = ICmpPred::from_u16(cmp.aux)?;
    if loop_defs.contains(&lhs) && !loop_defs.contains(&rhs) {
        (pred == iv_first || pred == differs).then_some((lhs, rhs))
    } else if loop_defs.contains(&rhs) && !loop_defs.contains(&lhs) {
        (pred == iv_last || pred == differs).then_some((rhs, lhs))
    } else {
        None
    }
}

/// Instructions after the loop that read the counter, or `None` when they read anything else
/// the loop defines.
fn outside_uses_of_iv(
    func: &Function,
    lp: &LoopInfo,
    iv: ValueId,
    loop_defs: &FxHashSet<ValueId>,
) -> Option<Vec<InstId>> {
    let mut uses = Vec::new();
    for bb in (0..func.blocks.len()).map(BlockId::from_usize) {
        if lp.blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let (mut reads_iv, mut reads_other) = (false, false);
            for_each_inst_value_use(func, &func.insts[iid.index()], |v| {
                reads_iv |= v == iv;
                reads_other |= v != iv && loop_defs.contains(&v);
            });
            if reads_other {
                return None;
            }
            if reads_iv {
                uses.push(iid);
            }
        }
    }
    Some(uses)
}

fn ranges_disjoint(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    cfg_info: &CfgInfo,
    plan: &CopyPlan,
) -> bool {
    let unknown = u64::MAX;
    alias_with_module(func, module, escapes, plan.dst, unknown, plan.src, unknown)
        == AliasResult::NoAlias
        || module.is_some_and(|module| {
            only_fresh_pointer(func, module, cfg_info, plan.header, plan.dst, plan.src)
                || only_fresh_pointer(func, module, cfg_info, plan.header, plan.src, plan.dst)
        })
}

/// Whether `fresh` points into a heap allocation whose address nothing but pointers derived
/// from it can hold when control reaches `header`, and `other` is not derived from it.
fn only_fresh_pointer(
    func: &Function,
    module: &Module,
    cfg_info: &CfgInfo,
    header: BlockId,
    fresh: ValueId,
    other: ValueId,
) -> bool {
    let Some(alloc) = heap_alloc_root(func, module, fresh) else {
        return false;
    };
    let derived = derived_pointers(func, alloc);
    let Some(meta) = func.value_meta(alloc) else {
        return false;
    };
    let alloc_block = func.inst_links[meta.def as usize].block;
    if derived.contains(&other) || !alloc_block.is_valid() {
        return false;
    }

    let mut seen: FxHashSet<BlockId> = FxHashSet::from_iter([header, alloc_block]);
    let mut work = vec![header];
    while let Some(bb) = work.pop() {
        for &pred in cfg_info.preds(bb) {
            if seen.insert(pred) {
                work.push(pred);
            }
        }
    }
    seen.iter()
        .flat_map(|&bb| func.block_insts(bb))
        .all(|iid| keeps_address_private(func, &func.insts[iid.index()], &derived))
}

fn heap_alloc_root(func: &Function, module: &Module, mut ptr: ValueId) -> Option<ValueId> {
    for _ in 0..MAX_PTR_STEPS {
        let inst = def_inst(func, ptr)?;
        match inst.op {
            Opcode::PtrOffset => ptr = ValueId::new(*func.inst_raw_operands(&inst).first()?),
            Opcode::Call => {
                let CallTarget::Direct(callee) = func.aux_calls.get(inst.aux as usize)?.target
                else {
                    return None;
                };
                return allocates_memory(module, callee).then_some(ptr);
            }
            _ => return None,
        }
    }
    None
}

/// Whether `callee` is a declared allocator whose result nothing else points to.
pub(super) fn allocates_memory(module: &Module, callee: FuncId) -> bool {
    matches!(
        classify_callee_allocator(module, callee),
        Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
    )
}

fn derived_pointers(func: &Function, root: ValueId) -> FxHashSet<ValueId> {
    let mut derived = FxHashSet::from_iter([root]);
    let steps: Vec<Inst> = (0..func.blocks.len())
        .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)))
        .map(|iid| func.insts[iid.index()])
        .filter(forwards_pointer)
        .collect();
    loop {
        let before = derived.len();
        for step in &steps {
            if uses_any(func, step, &derived) {
                derived.insert(step.result);
            }
        }
        if derived.len() == before {
            return derived;
        }
    }
}

fn forwards_pointer(inst: &Inst) -> bool {
    matches!(inst.op, Opcode::PtrOffset | Opcode::Phi | Opcode::Select)
}

fn uses_any(func: &Function, inst: &Inst, values: &FxHashSet<ValueId>) -> bool {
    let mut used = false;
    for_each_inst_value_use(func, inst, |v| used |= values.contains(&v));
    used
}

/// Whether `inst` leaves every pointer in `derived` out of memory, calls and integers.
fn keeps_address_private(func: &Function, inst: &Inst, derived: &FxHashSet<ValueId>) -> bool {
    if forwards_pointer(inst) || !uses_any(func, inst, derived) {
        return true;
    }
    match inst.op {
        Opcode::Load | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove => true,
        Opcode::Store => func
            .inst_raw_operands(inst)
            .get(1)
            .is_some_and(|&value| !derived.contains(&ValueId::new(value))),
        Opcode::ICmp => null_compared_ptr(func, inst).is_some(),
        _ => false,
    }
}

fn lower_copy_loop(func: &mut Function, plan: CopyPlan) {
    let CopyPlan {
        preheader,
        header,
        exit,
        iv,
        dst,
        src,
        count,
        iv_uses,
        exit_phis,
    } = plan;
    let jump = func.blocks[preheader.index()].last_inst;
    let (ops_start, ops_len) = func.push_operands(&[dst.raw(), src.raw(), count.raw(), 1]);
    func.insert_inst_before(
        jump,
        Inst {
            op: Opcode::Memcpy,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len,
            ops_start,
            result: ValueId::INVALID,
        },
    );
    for iid in iv_uses {
        replace_use_in_inst(func, iid, iv, count);
    }
    for (phi, value) in exit_phis {
        let inst = func.insts[phi.index()];
        let mut words: Vec<u32> = func
            .phi_incomings(&inst)
            .into_iter()
            .flat_map(|(pred, v)| [pred.raw(), v.raw()])
            .collect();
        words.extend([preheader.raw(), value.raw()]);
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[phi.index()].ops_start = ops_start;
        func.insts[phi.index()].ops_len = ops_len;
    }
    remove_phi_incoming(func, header, preheader);
    replace_terminator_target(func, preheader, header, exit);
}

fn def_inst(func: &Function, v: ValueId) -> Option<Inst> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    func.insts.get(meta.def as usize).copied()
}

fn last_inst(func: &Function, bb: BlockId) -> Option<Inst> {
    let last = func.blocks[bb.index()].last_inst;
    last.is_valid().then(|| func.insts[last.index()])
}

fn loop_defs(func: &Function, lp: &LoopInfo) -> FxHashSet<ValueId> {
    lp.blocks
        .iter()
        .flat_map(|&bb| func.block_insts(bb))
        .map(|iid| func.insts[iid.index()].result)
        .filter(|v| v.is_valid())
        .collect()
}

fn counts_from_zero(func: &Function, iv: ValueId, preheader: BlockId, latch: BlockId) -> bool {
    match_simple_loop_phi(func, iv, preheader, latch).is_some_and(|(init, next)| {
        const_int_of(func, init).is_some_and(|(start, _)| start == 0)
            && is_unit_int_step(func, next, iv)
    })
}

/// The pointer that `inst` compares with null.
fn null_compared_ptr(func: &Function, inst: &Inst) -> Option<ValueId> {
    if inst.op != Opcode::ICmp {
        return None;
    }
    let &[lhs, rhs] = func.inst_raw_operands(inst) else {
        return None;
    };
    let is_null = |v: ValueId| {
        func.value_type(v) == Some(TypeId::PTR)
            && def_inst(func, v).is_some_and(|def| def.op == Opcode::ConstZero)
    };
    let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
    if is_null(rhs) {
        Some(lhs)
    } else {
        is_null(lhs).then_some(rhs)
    }
}

/// The address of a non-volatile `Load` or `Store`.
fn plain_access_ptr(func: &Function, inst: &Inst) -> Option<ValueId> {
    if !matches!(inst.op, Opcode::Load | Opcode::Store) || inst.flags.contains(InstFlags::VOLATILE)
    {
        return None;
    }
    func.inst_raw_operands(inst)
        .first()
        .map(|&ptr| ValueId::new(ptr))
}

/// The number of bytes a `Load` or `Store` of an integer or pointer covers.
fn access_width(func: &Function, inst: &Inst, ptr_bytes: u32) -> Option<u64> {
    let value = match inst.op {
        Opcode::Load => inst.result,
        Opcode::Store => ValueId::new(*func.inst_raw_operands(inst).get(1)?),
        _ => return None,
    };
    let ty = func.value_type(value)?;
    let whole_bytes = ty == TypeId::PTR || ty.int_bits().is_some_and(|bits| bits % 8 == 0);
    whole_bytes
        .then(|| ty.byte_size(ptr_bytes).map(u64::from))
        .flatten()
        .filter(|&width| width > 0)
}

/// Splits `ptr` into the pointer under its constant 64-bit offsets and their sum.
fn const_ptr_root(func: &Function, mut ptr: ValueId) -> Option<(ValueId, u64)> {
    let mut offset = 0u64;
    for _ in 0..MAX_PTR_STEPS {
        let step = def_inst(func, ptr).filter(|inst| inst.op == Opcode::PtrOffset);
        let Some(inst) = step else {
            return Some((ptr, offset));
        };
        let &[base, by] = func.inst_raw_operands(&inst) else {
            return None;
        };
        let by = ValueId::new(by);
        if func.value_type(by) != Some(TypeId::I64) {
            return Some((ptr, offset));
        }
        let Some((bits, _)) = const_int_of(func, by) else {
            return Some((ptr, offset));
        };
        offset = offset.wrapping_add(bits as u64);
        ptr = ValueId::new(base);
    }
    None
}

#[cfg(test)]
#[path = "copy_tests.rs"]
mod tests;
