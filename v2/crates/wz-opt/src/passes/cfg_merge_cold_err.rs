//! Cold error-return block tail-merging for [`MergeColdPanicsPass`](super::MergeColdPanicsPass).
//!
//! Collapses groups of non-loop error blocks that execute the exact same sequence of
//! instructions (including at least one direct `Call`, e.g., `Error::duplicate_field`,
//! `Error::missing_field`, or `StrRead::error` followed by writing an `Err` tag to an
//! `SRet` pointer and jumping to a shared cleanup/return block), differing in at most
//! two constant/global/external argument values.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, ConstData, Function, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{for_each_inst_value_use, keep_shared_facts, replace_terminator_target};

#[derive(Clone, PartialEq, Eq, Hash)]
enum OpKey {
    /// Refers to the result of an earlier template instruction `idx` inside the same block.
    Local(u16),
    /// Refers to an instruction-immediate word (e.g., load/store alignment, global id).
    Imm(u32),
    /// Refers to a value defined outside the block, or a local constant/global that may
    /// either match identically or be parameterized into a `Phi` slot.
    Slot(u16),
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct InstShape {
    op: Opcode,
    flags: InstFlags,
    aux_tag: u32,
    res_ty: Option<TypeId>,
    ops: Vec<OpKey>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TargetPhiKey {
    /// Value defined outside the candidate block.
    External(ValueId),
    /// Result of template instruction `idx` inside the candidate block.
    LocalTemplate(u16),
    /// Local pure constant/global/slot producer inside the candidate block.
    LocalConst { ty: TypeId, kind: LocalConstKind },
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct BlockTemplateKey {
    target_bb: BlockId,
    /// Incoming values supplied by this block to `target_bb`'s leading `Phi`s.
    target_phi_vals: Vec<TargetPhiKey>,
    /// Structural shape of non-producer instructions in the block (excluding trailing `Jump`).
    shapes: Vec<InstShape>,
}

/// A value supplied to one operand slot of a candidate block.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum SlotSupply {
    /// Defined outside the block (already dominates the block).
    External(ValueId),
    /// Local `ConstInt` / `ConstZero` / `AddrOfGlobal` producer inside the block.
    LocalConst {
        val: ValueId,
        iid: InstId,
        ty: TypeId,
        kind: LocalConstKind,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum LocalConstKind {
    Int(u128),
    Zero,
    Global { id: u32, flags: InstFlags },
    Slot(u32),
}

struct CandBlock {
    bb: BlockId,
    key: BlockTemplateKey,
    has_direct_call: bool,
    /// Slot values in deterministic encounter order (indexed by `OpKey::Slot(idx)`).
    slots: Vec<SlotSupply>,
    /// Non-producer template instructions in the block (excluding trailing `Jump`/`Return`).
    template_iids: Vec<InstId>,
    /// All local producer instructions in the block.
    producer_iids: Vec<InstId>,
    /// Ignored `LifetimeEnd` markers in void-`Return` / return-tail blocks (unlinked on merge).
    lifetime_end_iids: Vec<InstId>,
    /// For each leading `Phi` in `target_bb`, `(val, producer_iid)` when incoming from `bb`
    /// is a local constant/global/slot producer.
    target_phi_local_consts: Vec<Option<(ValueId, InstId)>>,
}

/// Returns `true` when `bb` only executes `LifetimeEnd` markers and returns void immediately.
fn is_pure_void_return_block(func: &Function, bb: BlockId) -> bool {
    if !bb.is_valid() || func.blocks[bb.index()].region.is_valid() {
        return false;
    }
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid()
        || func.insts[last.index()].op != Opcode::Return
        || !func.inst_raw_operands(&func.insts[last.index()]).is_empty()
    {
        return false;
    }
    func.block_insts(bb)
        .all(|iid| iid == last || func.insts[iid.index()].op == Opcode::LifetimeEnd)
}

fn classify_local_producer(func: &Function, inst: &Inst) -> Option<LocalConstKind> {
    match inst.op {
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Int(v) => Some(LocalConstKind::Int(*v)),
            _ => None,
        },
        Opcode::ConstZero => Some(LocalConstKind::Zero),
        Opcode::AddrOfGlobal => {
            let id = *func.inst_raw_operands(inst).first()?;
            Some(LocalConstKind::Global {
                id,
                flags: inst.flags,
            })
        }
        Opcode::AddrOfSlot => {
            let id = *func.inst_raw_operands(inst).first()?;
            Some(LocalConstKind::Slot(id))
        }
        _ => None,
    }
}

fn slot_type(func: &Function, s: SlotSupply) -> Option<TypeId> {
    match s {
        SlotSupply::External(v) => func.value_type(v),
        SlotSupply::LocalConst { ty, .. } => Some(ty),
    }
}

fn slot_value_id(s: SlotSupply) -> ValueId {
    match s {
        SlotSupply::External(v) => v,
        SlotSupply::LocalConst { val, .. } => val,
    }
}

/// Checks if two `SlotSupply` values represent the exact same compile-time value (so they
/// do NOT require a `Phi` parameter in the merged block).
fn supplies_equal(a: SlotSupply, b: SlotSupply) -> bool {
    match (a, b) {
        (SlotSupply::External(va), SlotSupply::External(vb)) => va == vb,
        (
            SlotSupply::LocalConst {
                ty: ta, kind: ka, ..
            },
            SlotSupply::LocalConst {
                ty: tb, kind: kb, ..
            },
        ) => ta == tb && ka == kb,
        _ => false,
    }
}

fn inst_value_operand_count(op: Opcode, ops_len: usize) -> Option<usize> {
    match op {
        Opcode::Call => Some(ops_len),
        Opcode::Load => Some(1),
        Opcode::Store => Some(2),
        Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => Some(3),
        Opcode::PtrOffset
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::ICmp
        | Opcode::Select => Some(ops_len),
        Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::Bitcast
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::Not
        | Opcode::Neg => Some(ops_len),
        Opcode::LifetimeStart | Opcode::LifetimeEnd => Some(0),
        _ => None,
    }
}

fn analyze_candidate(
    func: &Function,
    bb: BlockId,
    cfg: &CfgInfo,
    loops: &LoopForest,
    use_counts: &[u32],
    target_phis_cache: &mut FxHashMap<BlockId, Vec<InstId>>,
) -> Option<CandBlock> {
    if bb.index() == 0
        || cfg.preds(bb).is_empty()
        || func.blocks[bb.index()].region.is_valid()
    {
        return None;
    }
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let target_bb = match func.insts[last.index()].op {
        Opcode::Jump => {
            let t = BlockId::new(*func.inst_raw_operands(&func.insts[last.index()]).first()?);
            if t == bb || t.index() == 0 {
                return None;
            }
            // Only merge non-loop blocks or loop-exit blocks (never hot inner-loop bodies).
            let d_bb = loops.loop_depth(bb);
            let d_tgt = loops.loop_depth(t);
            if d_bb > 0 && d_tgt >= d_bb {
                return None;
            }
            t
        }
        Opcode::Return if func.inst_raw_operands(&func.insts[last.index()]).is_empty() => {
            BlockId::INVALID
        }
        _ => return None,
    };

    let drops_lifetime_ends =
        target_bb.is_invalid() || is_pure_void_return_block(func, target_bb);
    let iids: Vec<InstId> = func.block_insts(bb).collect();
    if iids.len() < 2 {
        return None;
    }

    // Collect local definitions and verify zero values escape outside `bb`.
    let mut local_defs: FxHashSet<ValueId> = FxHashSet::default();
    let mut local_use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut local_producers: FxHashMap<ValueId, (InstId, TypeId, LocalConstKind)> =
        FxHashMap::default();
    let mut producer_iids: Vec<InstId> = Vec::new();
    let mut template_iids: Vec<InstId> = Vec::new();
    let mut lifetime_end_iids: Vec<InstId> = Vec::new();
    let mut has_direct_call = false;
    let mut has_store = false;

    for &iid in &iids[..iids.len() - 1] {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi || inst.op.is_eh_pad() {
            return None;
        }
        if inst.flags.contains(InstFlags::VOLATILE) {
            return None;
        }
        if drops_lifetime_ends && inst.op == Opcode::LifetimeEnd {
            lifetime_end_iids.push(iid);
            continue;
        }
        if inst.result.is_valid() {
            local_defs.insert(inst.result);
        }
        if let Some(kind) = classify_local_producer(func, &inst) {
            let ty = func.value_type(inst.result)?;
            local_producers.insert(inst.result, (iid, ty, kind));
            producer_iids.push(iid);
            continue;
        }
        if inst.op == Opcode::Call {
            let cd = func.aux_calls.get(inst.aux as usize)?;
            if cd.funclet.is_some() || !matches!(cd.target, CallTarget::Direct(_)) {
                return None;
            }
            has_direct_call = true;
        } else if inst_value_operand_count(inst.op, inst.ops_len as usize).is_none() {
            return None;
        } else if matches!(inst.op, Opcode::Store | Opcode::Memset | Opcode::Memcpy) {
            has_store = true;
        }
        for_each_inst_value_use(func, &inst, |u| {
            *local_use_counts.entry(u).or_insert(0) += 1;
        });
        template_iids.push(iid);
    }
    if iids.len() - lifetime_end_iids.len() > 24
        || template_iids.is_empty()
        || (!has_direct_call && !(has_store && (2..=12).contains(&template_iids.len())))
    {
        return None;
    }
    // Collect `target_bb`'s leading `Phi` incoming values from `bb`. Block-local values may
    // escape ONLY into `target_bb`'s leading Phis along edge `bb` (never into any other block
    // or other predecessor edge).
    let target_phis = if target_bb.is_valid() {
        target_phis_cache
            .entry(target_bb)
            .or_insert_with(|| {
                func.block_insts(target_bb)
                    .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                    .collect()
            })
            .as_slice()
    } else {
        &[]
    };
    let mut target_phi_inc = Vec::with_capacity(target_phis.len());
    let mut phi_edge_uses: FxHashMap<ValueId, u32> = FxHashMap::default();
    for &phi_iid in target_phis.iter() {
        let phi_inst = func.insts[phi_iid.index()];
        let mut inc_v = ValueId::INVALID;
        let mut hits = 0u32;
        let mut bad_other_pred = false;
        func.for_each_phi_incoming(&phi_inst, |p, v| {
            if p == bb {
                inc_v = v;
                hits += 1;
            } else if local_defs.contains(&v) {
                bad_other_pred = true;
            }
        });
        if hits != 1 || !inc_v.is_valid() || bad_other_pred {
            return None;
        }
        *phi_edge_uses.entry(inc_v).or_insert(0) += 1;
        target_phi_inc.push(inc_v);
    }

    // Reject if any value defined in `bb` escapes anywhere other than `target_bb`'s Phis.
    for &v in &local_defs {
        let total = use_counts.get(v.index()).copied().unwrap_or(0);
        let inside = local_use_counts.get(&v).copied().unwrap_or(0);
        let via_phi = phi_edge_uses.get(&v).copied().unwrap_or(0);
        if total != inside + via_phi {
            return None;
        }
    }

    // Build structural template shapes and ordered slot supplies.
    let mut template_pos: FxHashMap<ValueId, u16> = FxHashMap::default();
    let mut slots: Vec<SlotSupply> = Vec::new();
    let mut shapes: Vec<InstShape> = Vec::with_capacity(template_iids.len());

    for (ti, &iid) in template_iids.iter().enumerate() {
        let inst = func.insts[iid.index()];
        let raw_ops = func.inst_raw_operands(&inst);
        let n_val_ops = inst_value_operand_count(inst.op, raw_ops.len())?;
        let aux_tag = if inst.op == Opcode::Call {
            match func.aux_calls[inst.aux as usize].target {
                CallTarget::Direct(fid) => fid.raw(),
                CallTarget::Indirect(_) => return None,
            }
        } else {
            u32::from(inst.aux)
        };
        let mut op_keys = Vec::with_capacity(raw_ops.len());
        for (oi, &w) in raw_ops.iter().enumerate() {
            if oi < n_val_ops {
                let v = ValueId::new(w);
                if let Some(&loc_idx) = template_pos.get(&v) {
                    op_keys.push(OpKey::Local(loc_idx));
                } else if let Some(&(p_iid, p_ty, p_kind)) = local_producers.get(&v) {
                    let sidx = slots.len() as u16;
                    slots.push(SlotSupply::LocalConst {
                        val: v,
                        iid: p_iid,
                        ty: p_ty,
                        kind: p_kind,
                    });
                    op_keys.push(OpKey::Slot(sidx));
                } else if local_defs.contains(&v) {
                    return None;
                } else {
                    let sidx = slots.len() as u16;
                    slots.push(SlotSupply::External(v));
                    op_keys.push(OpKey::Slot(sidx));
                }
            } else {
                op_keys.push(OpKey::Imm(w));
            }
        }
        let res_ty = if inst.result.is_valid() {
            template_pos.insert(inst.result, ti as u16);
            Some(func.value_type(inst.result)?)
        } else {
            None
        };
        shapes.push(InstShape {
            op: inst.op,
            flags: inst.flags,
            aux_tag,
            res_ty,
            ops: op_keys,
        });
    }

    let mut target_phi_vals = Vec::with_capacity(target_phi_inc.len());
    let mut target_phi_local_consts = Vec::with_capacity(target_phi_inc.len());
    for inc_v in target_phi_inc {
        if let Some(&ti) = template_pos.get(&inc_v) {
            target_phi_vals.push(TargetPhiKey::LocalTemplate(ti));
            target_phi_local_consts.push(None);
        } else if let Some(&(p_iid, p_ty, p_kind)) = local_producers.get(&inc_v) {
            target_phi_vals.push(TargetPhiKey::LocalConst {
                ty: p_ty,
                kind: p_kind,
            });
            target_phi_local_consts.push(Some((inc_v, p_iid)));
        } else if local_defs.contains(&inc_v) {
            return None;
        } else {
            target_phi_vals.push(TargetPhiKey::External(inc_v));
            target_phi_local_consts.push(None);
        }
    }

    Some(CandBlock {
        bb,
        key: BlockTemplateKey {
            target_bb,
            target_phi_vals,
            shapes,
        },
        has_direct_call,
        slots,
        template_iids,
        producer_iids,
        lifetime_end_iids,
        target_phi_local_consts,
    })
}

/// Merges duplicate or constant-parametric cold error-return blocks that share the same
/// direct-call template and `Jump(target_bb)` cleanup destination.
pub(super) fn merge_cold_error_jump_blocks(
    func: &mut Function,
    cfg: &CfgInfo,
    seh_colors: &Option<Vec<Option<Option<ValueId>>>>,
    use_counts: &[u32],
) -> bool {
    let dom = DomTree::compute(func, cfg);
    let loops = LoopForest::compute(func, cfg, &dom);
    let mut target_phis_cache: FxHashMap<BlockId, Vec<InstId>> = FxHashMap::default();
    let mut groups: FxHashMap<BlockTemplateKey, Vec<CandBlock>> = FxHashMap::default();

    for bi in 1..func.blocks.len() {
        if let Some(colors) = seh_colors
            && colors.get(bi).copied().flatten().flatten().is_some()
        {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        if let Some(cand) = analyze_candidate(
            func,
            bb,
            cfg,
            &loops,
            use_counts,
            &mut target_phis_cache,
        ) {
            groups.entry(cand.key.clone()).or_default().push(cand);
        }
    }

    let mut changed = false;
    let mut dead_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut merged_members: FxHashSet<BlockId> = FxHashSet::default();
    let mut merged_targets: FxHashSet<BlockId> = FxHashSet::default();

    // Sort groups deterministically by lowest member BlockId.
    let mut ordered_groups: Vec<Vec<CandBlock>> = groups
        .into_values()
        .filter(|g| g.len() >= 2)
        .collect();
    ordered_groups.sort_by_key(|g| g[0].bb.index());

    for mut group in ordered_groups {
        group.sort_by_key(|c| c.bb.index());
        let target_bb = group[0].key.target_bb;
        if target_bb.is_valid()
            && (dead_blocks.contains(&target_bb) || merged_members.contains(&target_bb))
        {
            continue;
        }
        // Skip if any member block was already merged or targeted by an earlier group.
        if group.iter().any(|c| {
            dead_blocks.contains(&c.bb)
                || merged_members.contains(&c.bb)
                || merged_targets.contains(&c.bb)
        }) {
            continue;
        }
        let n_slots = group[0].slots.len();
        let mut group_changed = false;

        // Partition `group` into exact-identical sub-groups in O(G) using a hash key
        // (preserving deterministic first-seen bucket order via `exact_buckets`), then
        // merge remaining representatives that differ in 1..=3 scalar/ptr slots (`>= 3` blocks).
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum ExactSupplyKey {
            External(ValueId),
            LocalConst(TypeId, LocalConstKind),
        }
        let mut exact_index: FxHashMap<Vec<ExactSupplyKey>, usize> = FxHashMap::default();
        let mut exact_buckets: Vec<Vec<CandBlock>> = Vec::new();
        for cand in group {
            let ek: Vec<ExactSupplyKey> = cand
                .slots
                .iter()
                .map(|&s| match s {
                    SlotSupply::External(v) => ExactSupplyKey::External(v),
                    SlotSupply::LocalConst { ty, kind, .. } => {
                        ExactSupplyKey::LocalConst(ty, kind)
                    }
                })
                .collect();
            if let Some(&bi) = exact_index.get(&ek) {
                exact_buckets[bi].push(cand);
            } else {
                let bi = exact_buckets.len();
                exact_index.insert(ek, bi);
                exact_buckets.push(vec![cand]);
            }
        }

        // Phase 1: 0-Phi exact merges within each exact bucket (`len >= 2`).
        let mut reps: Vec<CandBlock> = Vec::with_capacity(exact_buckets.len());
        for mut bucket in exact_buckets {
            if bucket.len() >= 2 {
                let keep = bucket.remove(0);
                let mut removed_bbs: FxHashSet<BlockId> = FxHashSet::default();
                for dup in &bucket {
                    for &p in cfg.preds(dup.bb) {
                        if !dead_blocks.contains(&p) {
                            replace_terminator_target(func, p, dup.bb, keep.bb);
                        }
                    }
                    keep_shared_facts(func, &keep.template_iids, &dup.template_iids);
                    removed_bbs.insert(dup.bb);
                    dead_blocks.insert(dup.bb);
                }
                // Unlink ignored per-path `LifetimeEnd` markers from the shared return tail.
                for &liid in &keep.lifetime_end_iids {
                    func.unlink_inst(liid);
                }
                // Strip removed duplicate blocks from `target_bb`'s leading Phis.
                if target_bb.is_valid() {
                    strip_phi_preds(func, target_bb, &removed_bbs);
                }
                if (target_bb.is_invalid() || is_pure_void_return_block(func, target_bb))
                    && bucket.len() >= 2
                    && !keep.has_direct_call
                {
                    // Shared multi-site store+ret error tail (e.g. `ParseError` returns): mark cold
                    // so all hot checks fall straight through without jumping over inline error stores.
                    func.blocks[keep.bb.index()].cold = true;
                }
                changed = true;
                group_changed = true;
                reps.push(keep);
            } else {
                reps.push(bucket.remove(0));
            }
        }

        // Phase 2: 1..=3-Phi parametric merge across distinct representatives (`len >= 3`,
        // template has >= 2 instructions or a >= 2-operand direct call).
        if reps.len() < 3
            || (reps[0].template_iids.len() < 2
                && !(reps[0].template_iids.len() == 1 && reps[0].slots.len() >= 2))
        {
            if group_changed {
                if target_bb.is_valid() {
                    merged_targets.insert(target_bb);
                }
                for rep in &reps {
                    merged_members.insert(rep.bb);
                }
            }
            continue;
        }
        // Deduplicate differing slots whose per-rep value vectors are identical (e.g., a
        // scratch slot pointer passed to both `Store(slot, code)` and `Call(err, self, slot)`
        // needs only ONE shared `Phi` instead of two!).
        let mut diff_groups: Vec<Vec<usize>> = Vec::new();
        let mut types_ok = true;
        for si in 0..n_slots {
            let s0 = reps[0].slots[si];
            let all_same = reps[1..].iter().all(|c| supplies_equal(s0, c.slots[si]));
            if !all_same {
                let Some(t0) = slot_type(func, s0) else {
                    types_ok = false;
                    break;
                };
                if !(t0.is_int() || t0.is_ptr()) || t0 == TypeId::I128 {
                    types_ok = false;
                    break;
                }
                if !reps[1..]
                    .iter()
                    .all(|c| slot_type(func, c.slots[si]) == Some(t0))
                {
                    types_ok = false;
                    break;
                }
                if let Some(grp) = diff_groups.iter_mut().find(|g| {
                    let g0 = g[0];
                    reps.iter()
                        .all(|c| supplies_equal(c.slots[g0], c.slots[si]))
                }) {
                    grp.push(si);
                } else {
                    diff_groups.push(vec![si]);
                }
            }
        }
        let max_phis = if !reps[0].has_direct_call {
            if reps[0].template_iids.len() >= 3 { 1 } else { 0 }
        } else if reps.len() >= 4 && reps[0].template_iids.len() >= 3 {
            3
        } else {
            2
        };
        if !types_ok || diff_groups.is_empty() || diff_groups.len() > max_phis {
            if group_changed {
                if target_bb.is_valid() {
                    merged_targets.insert(target_bb);
                }
                for rep in &reps {
                    merged_members.insert(rep.bb);
                }
            }
            continue;
        }

        // Verify profitability: each block turns into a trampoline with `diff_groups.len()`
        // producers + `Jump(merged_bb)`, saving `(reps.len() - 1) * template_len`.
        let merged_bb = func.create_block();
        func.blocks[merged_bb.index()].cold = reps[0].has_direct_call
            || target_bb.is_invalid()
            || reps.iter().all(|r| func.blocks[r.bb.index()].cold);

        let mut slot_to_phi: FxHashMap<usize, ValueId> = FxHashMap::default();
        let mut needed_producers: FxHashSet<InstId> = FxHashSet::default();
        for grp in &diff_groups {
            let rep_si = grp[0];
            let ty = slot_type(func, reps[0].slots[rep_si]).unwrap();
            let mut words: Vec<u32> = Vec::with_capacity(reps.len() * 2);
            for rep in &reps {
                let sup = rep.slots[rep_si];
                if let SlotSupply::LocalConst { iid, .. } = sup {
                    needed_producers.insert(iid);
                }
                words.push(rep.bb.raw());
                words.push(slot_value_id(sup).raw());
            }
            let (ops_start, ops_len) = func.push_operands(&words);
            let iid = InstId::from_usize(func.insts.len());
            let phi_v = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
            func.append_inst(
                merged_bb,
                Inst {
                    op: Opcode::Phi,
                    flags: InstFlags::NONE,
                    result: phi_v,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            for &si in grp {
                slot_to_phi.insert(si, phi_v);
            }
        }

        // Emit invariant local producers from `reps[0]` into `merged_bb`, then move `reps[0]`'s
        // template instructions + `Jump(target_bb)` into `merged_bb`.
        let mut invariant_val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        for (si, &slot_sup) in reps[0].slots.iter().enumerate() {
            if slot_to_phi.contains_key(&si) {
                continue;
            }
            if let SlotSupply::LocalConst { val, iid, ty, .. } = slot_sup {
                if invariant_val_map.contains_key(&val) {
                    continue;
                }
                let new_v = clone_local_producer(func, val, iid, ty, merged_bb);
                invariant_val_map.insert(val, new_v);
            }
        }
        // Resolve incoming values for `target_bb`'s leading `Phi`s from `merged_bb`.
        let mut merged_phi_vals: Vec<ValueId> =
            Vec::with_capacity(reps[0].key.target_phi_vals.len());
        for (pi, &key) in reps[0].key.target_phi_vals.iter().enumerate() {
            let v = match key {
                TargetPhiKey::External(v) => v,
                TargetPhiKey::LocalTemplate(ti) => {
                    func.insts[reps[0].template_iids[ti as usize].index()].result
                }
                TargetPhiKey::LocalConst { ty, .. } => {
                    let (src_val, src_iid) = reps[0].target_phi_local_consts[pi].unwrap();
                    if let Some(&existing) = invariant_val_map.get(&src_val) {
                        existing
                    } else {
                        let new_v = clone_local_producer(func, src_val, src_iid, ty, merged_bb);
                        invariant_val_map.insert(src_val, new_v);
                        new_v
                    }
                }
            };
            merged_phi_vals.push(v);
        }

        // Move `reps[0]`'s template instructions into `merged_bb` and rewrite their operands.
        let mut slot_replacements: Vec<(usize, ValueId, ValueId)> = Vec::new();
        for (si, &slot_sup) in reps[0].slots.iter().enumerate() {
            let old_v = slot_value_id(slot_sup);
            if let Some(&phi_v) = slot_to_phi.get(&si) {
                slot_replacements.push((si, old_v, phi_v));
            } else if let Some(&inv_v) = invariant_val_map.get(&old_v) {
                slot_replacements.push((si, old_v, inv_v));
            }
        }
        for rep in &reps[1..] {
            keep_shared_facts(func, &reps[0].template_iids, &rep.template_iids);
        }
        for (ti, &iid) in reps[0].template_iids.iter().enumerate() {
            func.unlink_inst(iid);
            // Re-insert `iid` at the end of `merged_bb` while preserving its `InstId` & result!
            append_existing_inst(func, merged_bb, iid);
            let shape = &reps[0].key.shapes[ti];
            for (oi, ok) in shape.ops.iter().enumerate() {
                if let OpKey::Slot(si) = *ok {
                    let si = si as usize;
                    if let Some(&(_, _, new_v)) = slot_replacements.iter().find(|r| r.0 == si) {
                        let inst = &func.insts[iid.index()];
                        let mut raw = func.inst_raw_operands(inst).to_vec();
                        raw[oi] = new_v.raw();
                        let (ops_start, ops_len) = func.push_operands(&raw);
                        func.insts[iid.index()].ops_start = ops_start;
                        func.insts[iid.index()].ops_len = ops_len;
                    }
                }
            }
        }
        if target_bb.is_valid() {
            let (js, jl) = func.push_operands(&[target_bb.raw()]);
            func.append_inst(
                merged_bb,
                Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: js,
                    ops_len: jl,
                    aux: 0,
                },
            );
        } else {
            func.append_inst(
                merged_bb,
                Inst {
                    op: Opcode::Return,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
            );
        }

        // Trim every rep block down to only its needed differing producers + `Jump(merged_bb)`.
        let mut rep_bb_set: FxHashSet<BlockId> = FxHashSet::default();
        for (ri, rep) in reps.iter().enumerate() {
            rep_bb_set.insert(rep.bb);
            if ri > 0 {
                for &iid in &rep.template_iids {
                    func.unlink_inst(iid);
                }
            }
            for &piid in &rep.producer_iids {
                if !needed_producers.contains(&piid) {
                    func.unlink_inst(piid);
                }
            }
            for &liid in &rep.lifetime_end_iids {
                func.unlink_inst(liid);
            }
            let last = func.blocks[rep.bb.index()].last_inst;
            let (mjs, mjl) = func.push_operands(&[merged_bb.raw()]);
            func.insts[last.index()].op = Opcode::Jump;
            func.insts[last.index()].ops_start = mjs;
            func.insts[last.index()].ops_len = mjl;
        }

        // Update `target_bb`'s leading Phis: replace all `rep.bb` entries with one `(merged_bb, v)`.
        if target_bb.is_valid() {
            let target_phis: Vec<InstId> = func
                .block_insts(target_bb)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            for (pi, phi_iid) in target_phis.into_iter().enumerate() {
                let inst = func.insts[phi_iid.index()];
                let mut new_words: Vec<u32> = Vec::new();
                func.for_each_phi_incoming(&inst, |p, v| {
                    if !rep_bb_set.contains(&p) {
                        new_words.push(p.raw());
                        new_words.push(v.raw());
                    }
                });
                new_words.push(merged_bb.raw());
                new_words.push(merged_phi_vals[pi].raw());
                let (ops_start, ops_len) = func.push_operands(&new_words);
                func.insts[phi_iid.index()].ops_start = ops_start;
                func.insts[phi_iid.index()].ops_len = ops_len;
            }
            merged_targets.insert(target_bb);
        }
        for rep in &reps {
            merged_members.insert(rep.bb);
        }
        changed = true;
    }

    changed
}

fn clone_local_producer(
    func: &mut Function,
    src_val: ValueId,
    src_iid: InstId,
    ty: TypeId,
    dst_bb: BlockId,
) -> ValueId {
    let src_inst = func.insts[src_iid.index()];
    let flags = func.values[src_val.index()].flags;
    let new_iid = InstId::from_usize(func.insts.len());
    let new_v = func.alloc_value(new_iid.raw(), ty, flags);
    let cloned = match src_inst.op {
        Opcode::ConstInt => {
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts
                .push(func.aux_consts[src_inst.ops_start as usize]);
            Inst {
                op: Opcode::ConstInt,
                flags: src_inst.flags,
                result: new_v,
                ops_start: cidx,
                ops_len: 0,
                aux: src_inst.aux,
            }
        }
        Opcode::ConstZero => Inst {
            op: Opcode::ConstZero,
            flags: src_inst.flags,
            result: new_v,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
        Opcode::AddrOfGlobal | Opcode::AddrOfSlot => {
            let raw = func.inst_raw_operands(&src_inst).to_vec();
            let (ops_start, ops_len) = func.push_operands(&raw);
            Inst {
                op: src_inst.op,
                flags: src_inst.flags,
                result: new_v,
                ops_start,
                ops_len,
                aux: src_inst.aux,
            }
        }
        _ => unreachable!(),
    };
    func.append_inst(dst_bb, cloned);
    new_v
}

fn append_existing_inst(func: &mut Function, bb: BlockId, iid: InstId) {
    let last = func.blocks[bb.index()].last_inst;
    func.inst_links[iid.index()].block = bb;
    func.inst_links[iid.index()].prev = last;
    func.inst_links[iid.index()].next = InstId::INVALID;
    if last.is_valid() {
        func.inst_links[last.index()].next = iid;
    } else {
        func.blocks[bb.index()].first_inst = iid;
    }
    func.blocks[bb.index()].last_inst = iid;
}

fn strip_phi_preds(func: &mut Function, target_bb: BlockId, removed: &FxHashSet<BlockId>) {
    let phis: Vec<InstId> = func
        .block_insts(target_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in phis {
        let inst = func.insts[phi_iid.index()];
        let mut new_words: Vec<u32> = Vec::new();
        func.for_each_phi_incoming(&inst, |p, v| {
            if !removed.contains(&p) {
                new_words.push(p.raw());
                new_words.push(v.raw());
            }
        });
        let (ops_start, ops_len) = func.push_operands(&new_words);
        func.insts[phi_iid.index()].ops_start = ops_start;
        func.insts[phi_iid.index()].ops_len = ops_len;
    }
}

#[cfg(test)]
mod tests {
    use crate::passes::cfg_simplify::MergeColdPanicsPass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::interp::{InterpConfig, InterpValue, Interpreter};
    use wz_ir::{CallingConv, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    #[test]
    fn merges_exact_and_parametric_cold_error_blocks_feeding_target_phis_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Helper callee: `make_err(ctx: i64, slot: ptr) -> i64` returns `ctx + *slot`.
        let err_fn = mb.declare_function(
            "make_err",
            vec![TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(err_fn);
            let ctx = fb.param(0);
            let slot = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let code = fb.load(slot, TypeId::I64, 8);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, ctx, code);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Caller switches on `sel`:
        // - 0: fast path returns 0
        // - 1, 2: EXACT duplicate error blocks (same slot0 + code 11) -> Phase 1 exact merge
        // - 3, 4, 5: distinct codes (11, 22, 33) stored to distinct slots (s0, s1, s2) and
        //   passed to `make_err(ctx, slot)` -> `diff_groups` dedups the repeated slot arg into
        //   1 Phi + 1 code Phi = 2 Phis total, and `Call` result + local `ConstInt(1)` feed
        //   `err_join`'s Phis (`TargetPhiKey::LocalTemplate` + `TargetPhiKey::LocalConst`).
        let fid = mb.declare_function(
            "dispatch_err",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let sel = fb.param(0);
            let ctx = fb.param(1);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let s2 = fb.create_slot(8, 8);

            let entry = fb.create_block();
            let ok_bb = fb.create_block();
            let e1 = fb.create_block();
            let e2 = fb.create_block();
            let e3 = fb.create_block();
            let e4 = fb.create_block();
            let e5 = fb.create_block();
            let err_join = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(sel, ok_bb, vec![(1, e1), (2, e2), (3, e3), (4, e4), (5, e5)]);

            fb.switch_to_block(ok_bb);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);

            let mut phi_err_in = Vec::new();
            let mut phi_tag_in = Vec::new();
            for (bb, slot, code) in [
                (e1, s0, 11u128),
                (e2, s0, 11u128),
                (e3, s0, 11u128),
                (e4, s1, 22u128),
                (e5, s2, 33u128),
            ] {
                fb.switch_to_block(bb);
                fb.set_block_cold(bb, true);
                let sp = fb.addr_of_slot(slot);
                let cv = fb.const_int(TypeId::I64, code);
                fb.store(sp, cv, 8);
                let ev = fb.call(err_fn, &[ctx, sp], TypeId::I64, None, None).unwrap();
                let tag = fb.const_int(TypeId::I64, 1000);
                fb.jump(err_join);
                phi_err_in.push((bb, ev));
                phi_tag_in.push((bb, tag));
            }

            fb.switch_to_block(err_join);
            let (_, p_err) = fb.phi(TypeId::I64, &phi_err_in);
            let (_, p_tag) = fb.phi(TypeId::I64, &phi_tag_in);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, p_err, p_tag);
            fb.ret(&[out]);
            fb.finish();
        }

        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        MergeColdPanicsPass
            .run(
                opt.defined_func_mut(fid).unwrap(),
                Some(&orig),
                &cfg,
                &mut FunctionAnalysisCache::new(),
            )
            .unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let calls: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Call)
            .count();
        assert_eq!(calls, 1, "5 duplicate/parametric error calls must collapse to 1");

        for sel in 0..=6i64 {
            let args = [InterpValue::i64(sel), InterpValue::i64(100)];
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(fid, &args).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(fid, &args).unwrap().status,
                "mismatch for sel={sel}"
            );
        }
    }

    #[test]
    fn merges_void_return_error_blocks_across_distinct_lifetime_end_markers() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_err_void",
            vec![TypeId::I64, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let sel = fb.param(0);
            let out = fb.param(1);
            let tmp0 = fb.create_slot(8, 8);
            let tmp1 = fb.create_slot(8, 8);
            let tmp2 = fb.create_slot(8, 8);

            let entry = fb.create_block();
            let ok_bb = fb.create_block();
            let e0 = fb.create_block();
            let e1 = fb.create_block();
            let e2 = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(sel, ok_bb, vec![(1, e0), (2, e1), (3, e2)]);

            fb.switch_to_block(ok_bb);
            let ok_v = fb.const_int(TypeId::I64, 0);
            fb.store(out, ok_v, 8);
            fb.ret(&[]);

            for (bb, slot) in [(e0, tmp0), (e1, tmp1), (e2, tmp2)] {
                fb.switch_to_block(bb);
                fb.set_block_cold(bb, true);
                let tag = fb.const_int(TypeId::I64, 1);
                let off8 = fb.const_int(TypeId::I64, 8);
                let out8 = fb.ptr_offset(out, off8);
                let code = fb.const_int(TypeId::I64, 3);
                fb.store(out, tag, 8);
                fb.store(out8, code, 8);
                fb.lifetime_end(slot);
                fb.ret(&[]);
            }
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        MergeColdPanicsPass
            .run(
                opt.defined_func_mut(fid).unwrap(),
                Some(&orig),
                &cfg,
                &mut FunctionAnalysisCache::new(),
            )
            .unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        let rets: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Return)
            .count();
        assert_eq!(rets, 2, "3 duplicate void-Return error blocks with distinct LifetimeEnds must merge into 1 (+ ok_bb)");
    }
}
