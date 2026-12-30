//! Per-lifetime sparse-init `Memcpy` narrowing, same-block `Memcpy` copy-chain forwarding,
//! and same-block small `Memcpy`-to-`Load` scalarization.
//!
//! Complements `sroa_copy_elide.rs`:
//! 1. **Per-lifetime sparse-init narrowing**: when a `NoEscape` stack slot (e.g. a 496-byte
//!    Rust async `Option<Future>` slot reused across disjoint lifetimes after stack coloring)
//!    starts a fresh lifetime via a dominating `LifetimeStart(slot)` and only a small subset
//!    of bytes is written along all paths from `LifetimeStart` to `Memcpy(dst, &slot, N)`,
//!    narrows the copy to only the initialized chunks (turning `in_flight = None`'s 496-byte
//!    `memcpy` into a single 8-byte `Load + Store`, which SROA then folds to `Store(dst, 0)`).
//! 2. **Same-block `Memcpy` copy-chain forwarding**: `Memcpy(tmp, src, N); ...; Memcpy(dst2, tmp, M)`
//!    -> `Memcpy(dst2, src, M)` when both `tmp` and `src` are `NoEscape` slots and neither slice
//!    is modified between the two copies, letting DSE eliminate intermediate staging copies.
//! 3. **Same-block small `Memcpy`-to-`Load` forwarding**: `Memcpy(slot + o1, src, N, align A);
//!    ...; Load(ty, slot + o2)` -> direct `Load(ty, src + (o2 - o1), align A')` for scalar
//!    types (e.g. `core::hash::sip::u8to64_le` / `u32::from_le_bytes` reusing one stack slot
//!    for mixed 4-byte and 2-byte unaligned loads), eliminating stack bounce and unlocking DSE.

use std::collections::VecDeque;

use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::forget_alias_scopes_through;

/// Forwards same-block `Memcpy(slot + o1, src, N, align A); ...; Load(scalar_ty, slot + o2)`
/// directly to `Load(scalar_ty, src + (o2 - o1), align A')` when `slot` is `NoEscape`, `!base_dq`,
/// non-scalable, and neither `slot[o2..o2+sz]` nor `src` can be mutated between the two ops.
///
/// Eliminates the stack bounce in `u16/u32/u64::from_le_bytes` and `core::hash::sip::u8to64_le`
/// even when stack coloring reuses a single slot for mixed 4-byte and 2-byte copies.
pub(super) fn forward_same_block_small_memcpy_to_load(
    func: &mut Function,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let mut loads_by_bb: FxHashMap<BlockId, Vec<(InstId, SlotPtrInfo, u64)>> = FxHashMap::default();
    let mut blocks_with_mc: FxHashSet<BlockId> = FxHashSet::default();
    for &iid in live_insts {
        let bb = func.inst_links[iid.index()].block;
        if !bb.is_valid() {
            continue;
        }
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Memcpy && !inst.flags.contains(InstFlags::VOLATILE) {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 4
                && let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                && di.offset >= 0
                && escapes[di.slot.index()] == EscapeKind::NoEscape
                && !base_dq[di.slot.index()]
                && !func.slots[di.slot.index()].scalable
            {
                blocks_with_mc.insert(bb);
            }
        } else if inst.op == Opcode::Load && !inst.flags.contains(InstFlags::VOLATILE) {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 2
                && let Some(&li) = ptr_map.get(&ValueId::new(ops[0]))
                && li.offset >= 0
                && escapes[li.slot.index()] == EscapeKind::NoEscape
                && !base_dq[li.slot.index()]
                && !func.slots[li.slot.index()].scalable
                && let Some(ty) = func.value_type(inst.result)
                && matches!(
                    ty,
                    TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::F32 | TypeId::F64
                )
                && let Some(sz) = ty.byte_size(8)
            {
                loads_by_bb.entry(bb).or_default().push((iid, li, u64::from(sz)));
            }
        }
    }
    if blocks_with_mc.is_empty() || loads_by_bb.is_empty() {
        return false;
    }

    let mut rewrites: Vec<(InstId, ValueId, u64, u32)> = Vec::new();
    for (bb, loads) in loads_by_bb {
        if !blocks_with_mc.contains(&bb) {
            continue;
        }
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut pos_of: FxHashMap<InstId, usize> = FxHashMap::default();
        for (idx, &id) in bb_insts.iter().enumerate() {
            pos_of.insert(id, idx);
        }

        for (ld_iid, li, sz) in loads {
            let Some(&ld_pos) = pos_of.get(&ld_iid) else {
                continue;
            };
            let ld_lo = li.offset as u64;
            let ld_hi = ld_lo.saturating_add(sz);
            let slot = li.slot;

            let mut found_mc: Option<(usize, ValueId, u64, u32)> = None;
            for idx in (0..ld_pos).rev() {
                let id = bb_insts[idx];
                let inst = func.insts[id.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Memcpy if ops.len() >= 4 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == slot
                        {
                            let Some(len) = const_int_of(func, ValueId::new(ops[2]))
                                .and_then(|(lb, _)| u64::try_from(lb).ok())
                            else {
                                break;
                            };
                            if di.offset < 0 {
                                break;
                            }
                            let d_lo = di.offset as u64;
                            let d_hi = d_lo.saturating_add(len);
                            let src = ValueId::new(ops[1]);
                            if !inst.flags.contains(InstFlags::VOLATILE)
                                && len <= 64
                                && d_lo <= ld_lo
                                && ld_hi <= d_hi
                                && ptr_map.get(&src).is_none_or(|si| si.slot != slot)
                            {
                                found_mc = Some((idx, src, ld_lo - d_lo, ops[3].max(1)));
                                break;
                            }
                            if d_lo < ld_hi && ld_lo < d_hi {
                                break;
                            }
                        }
                    }
                    Opcode::Store if ops.len() >= 2 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == slot
                        {
                            let wsz = func
                                .value_type(ValueId::new(ops[1]))
                                .and_then(|t| t.byte_size(8))
                                .map_or(0, u64::from);
                            if wsz == 0 || di.offset < 0 {
                                break;
                            }
                            let lo = di.offset as u64;
                            let hi = lo.saturating_add(wsz);
                            if lo < ld_hi && ld_lo < hi {
                                break;
                            }
                        }
                    }
                    Opcode::Memset if ops.len() >= 3 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == slot
                        {
                            break;
                        }
                    }
                    Opcode::Memmove if ops.len() >= 4 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == slot
                        {
                            break;
                        }
                    }
                    Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                        if ops.first().copied() == Some(slot.raw()) {
                            break;
                        }
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::VecMaskedStore => break,
                    _ => {}
                }
            }

            let Some((mc_pos, src, delta, mc_align)) = found_mc else {
                continue;
            };

            // Verify `src` cannot be written between `mc_pos` and `ld_pos`.
            let src_local_slot = ptr_map
                .get(&src)
                .filter(|si| {
                    escapes[si.slot.index()] == EscapeKind::NoEscape && !base_dq[si.slot.index()]
                })
                .map(|si| si.slot);
            let mut src_clean = true;
            for &id in &bb_insts[(mc_pos + 1)..ld_pos] {
                let inst = func.insts[id.index()];
                let ops = func.inst_raw_operands(&inst);
                if let Some(s_slot) = src_local_slot {
                    match inst.op {
                        Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                            if let Some(&raw_dst) = ops.first()
                                && ptr_map
                                    .get(&ValueId::new(raw_dst))
                                    .is_some_and(|di| di.slot == s_slot)
                            {
                                src_clean = false;
                                break;
                            }
                        }
                        Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                            if ops.first().copied() == Some(s_slot.raw()) {
                                src_clean = false;
                                break;
                            }
                        }
                        Opcode::InlineAsm
                        | Opcode::InlineAsmBr
                        | Opcode::VecMaskedStore
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                        | Opcode::Fence => {
                            src_clean = false;
                            break;
                        }
                        _ => {}
                    }
                } else {
                    // `src` may point to escaped/param memory: allow writes ONLY to provably
                    // `NoEscape && !base_dq` stack slots.
                    let writes_only_noescape_slot = |raw_dst: u32| -> bool {
                        ptr_map.get(&ValueId::new(raw_dst)).is_some_and(|di| {
                            escapes[di.slot.index()] == EscapeKind::NoEscape
                                && !base_dq[di.slot.index()]
                        })
                    };
                    match inst.op {
                        Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                            if !ops.first().copied().is_some_and(writes_only_noescape_slot) {
                                src_clean = false;
                                break;
                            }
                        }
                        Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                            let slot = ops[0] as usize;
                            let is_private =
                                escapes[slot] == EscapeKind::NoEscape && !base_dq[slot];
                            let is_other =
                                ptr_map.get(&src).is_some_and(|si| si.slot.index() != slot);
                            if !is_private && !is_other {
                                src_clean = false;
                                break;
                            }
                        }
                        Opcode::Call
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::Invoke
                        | Opcode::InlineAsm
                        | Opcode::InlineAsmBr
                        | Opcode::VecMaskedStore
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                        | Opcode::Fence => {
                            src_clean = false;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            if !src_clean {
                continue;
            }

            let new_align = if delta == 0 {
                mc_align
            } else {
                (delta.isolate_lowest_one() as u32).min(mc_align).max(1)
            };
            rewrites.push((ld_iid, src, delta, new_align));
        }
    }

    if rewrites.is_empty() {
        return false;
    }

    for (ld_iid, src, delta, new_align) in rewrites {
        let new_ptr = if delta == 0 {
            src
        } else {
            emit_ptr_off_before(func, ld_iid, src, delta)
        };
        let base_idx = func.insts[ld_iid.index()].ops_start as usize;
        func.operand_pool[base_idx] = new_ptr.raw();
        func.operand_pool[base_idx + 1] = new_align;
        func.clear_inst_alias_scope(ld_iid);
    }
    true
}

/// Forwards same-block `Memcpy(tmp + o1, src, N); ...; Memcpy(dst2, tmp + o2, M)` (with
/// `o1 <= o2` and `o2 + M <= o1 + N`) directly to `Memcpy(dst2, src + (o2 - o1), M)` when
/// both `tmp` and `src` are `NoEscape`, `!base_dq`, and untouched on the copied subrange.
pub(super) fn forward_same_block_memcpy_chain(
    func: &mut Function,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let mut memcpys_by_bb: FxHashMap<BlockId, Vec<InstId>> = FxHashMap::default();
    for &iid in live_insts {
        if func.insts[iid.index()].op == Opcode::Memcpy {
            let bb = func.inst_links[iid.index()].block;
            if bb.is_valid() {
                memcpys_by_bb.entry(bb).or_default().push(iid);
            }
        }
    }

    let mut rewrites: Vec<(InstId, ValueId, u64, u32)> = Vec::new();
    let mut seen_mc2: FxHashSet<InstId> = FxHashSet::default();

    for (bb, mcs) in memcpys_by_bb {
        if mcs.len() < 2 {
            continue;
        }
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut pos_of: FxHashMap<InstId, usize> = FxHashMap::default();
        for (idx, &id) in bb_insts.iter().enumerate() {
            pos_of.insert(id, idx);
        }

        for &mc2 in &mcs {
            if seen_mc2.contains(&mc2) {
                continue;
            }
            let i2 = func.insts[mc2.index()];
            if i2.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let ops2 = func.inst_raw_operands(&i2);
            if ops2.len() < 4 {
                continue;
            }
            let dst2 = ValueId::new(ops2[0]);
            let src2 = ValueId::new(ops2[1]);
            let Some(len2) = const_int_of(func, ValueId::new(ops2[2]))
                .and_then(|(lb, _)| u64::try_from(lb).ok())
            else {
                continue;
            };
            if len2 < 16 {
                continue;
            }
            let Some(&s2_info) = ptr_map.get(&src2) else {
                continue;
            };
            let tmp_slot = s2_info.slot;
            if s2_info.offset < 0
                || escapes[tmp_slot.index()] != EscapeKind::NoEscape
                || base_dq[tmp_slot.index()]
                || func.slots[tmp_slot.index()].scalable
            {
                continue;
            }
            let Some(&p2) = pos_of.get(&mc2) else {
                continue;
            };
            let s2_lo = s2_info.offset as u64;
            let s2_hi = s2_lo.saturating_add(len2);

            // Search backward in `bb` for the nearest dominating `mc1: Memcpy(tmp + o1, src1, len1)`
            // covering `[s2_lo, s2_hi)` with no intervening write to `tmp[s2_lo..s2_hi)`.
            let mut found_mc1: Option<(usize, ValueId, SlotPtrInfo, u64, u32)> = None;
            for idx in (0..p2).rev() {
                let id = bb_insts[idx];
                let inst = func.insts[id.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Memcpy if ops.len() >= 4 => {
                        let d1 = ValueId::new(ops[0]);
                        let s1 = ValueId::new(ops[1]);
                        if let Some(&d1_info) = ptr_map.get(&d1)
                            && d1_info.slot == tmp_slot
                        {
                            let Some(len1) = const_int_of(func, ValueId::new(ops[2]))
                                .and_then(|(lb, _)| u64::try_from(lb).ok())
                            else {
                                break;
                            };
                            if d1_info.offset < 0 {
                                break;
                            }
                            let d1_lo = d1_info.offset as u64;
                            let d1_hi = d1_lo.saturating_add(len1);
                            if !inst.flags.contains(InstFlags::VOLATILE)
                                && d1_lo <= s2_lo
                                && s2_hi <= d1_hi
                                && let Some(&s1_info) = ptr_map.get(&s1)
                                && s1_info.slot != tmp_slot
                                && s1_info.offset >= 0
                                && escapes[s1_info.slot.index()] == EscapeKind::NoEscape
                                && !base_dq[s1_info.slot.index()]
                                && !func.slots[s1_info.slot.index()].scalable
                            {
                                found_mc1 = Some((idx, s1, s1_info, s2_lo - d1_lo, ops[3].max(1)));
                                break;
                            }
                            if d1_lo < s2_hi && s2_lo < d1_hi {
                                break;
                            }
                        }
                    }
                    Opcode::Store if ops.len() >= 2 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == tmp_slot
                        {
                            let sz = func
                                .value_type(ValueId::new(ops[1]))
                                .and_then(|t| t.byte_size(8))
                                .map_or(0, u64::from);
                            if sz == 0 || di.offset < 0 {
                                break;
                            }
                            let lo = di.offset as u64;
                            let hi = lo.saturating_add(sz);
                            if lo < s2_hi && s2_lo < hi {
                                break;
                            }
                        }
                    }
                    Opcode::Memset if ops.len() >= 3 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == tmp_slot
                        {
                            break;
                        }
                    }
                    Opcode::Memmove if ops.len() >= 4 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == tmp_slot
                        {
                            break;
                        }
                    }
                    Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                        if ops.first().copied() == Some(tmp_slot.raw()) {
                            break;
                        }
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr => break,
                    _ => {}
                }
            }

            let Some((p1, src1, s1_info, delta, align1)) = found_mc1 else {
                continue;
            };
            // Destination of `mc2` must be disjoint from `src1`'s `NoEscape` slot.
            if ptr_map.get(&dst2).is_some_and(|d| d.slot == s1_info.slot) {
                continue;
            }
            // Verify `src1`'s copied subrange is untouched between `p1` and `p2`.
            let src_lo = (s1_info.offset as u64).saturating_add(delta);
            let src_hi = src_lo.saturating_add(len2);
            let mut src_clean = true;
            for &id in &bb_insts[(p1 + 1)..p2] {
                let inst = func.insts[id.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Store if ops.len() >= 2 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == s1_info.slot
                        {
                            let sz = func
                                .value_type(ValueId::new(ops[1]))
                                .and_then(|t| t.byte_size(8))
                                .map_or(0, u64::from);
                            if sz == 0 || di.offset < 0 {
                                src_clean = false;
                                break;
                            }
                            let lo = di.offset as u64;
                            let hi = lo.saturating_add(sz);
                            if lo < src_hi && src_lo < hi {
                                src_clean = false;
                                break;
                            }
                        }
                    }
                    Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == s1_info.slot
                        {
                            src_clean = false;
                            break;
                        }
                    }
                    Opcode::Memset if ops.len() >= 3 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                            && di.slot == s1_info.slot
                        {
                            src_clean = false;
                            break;
                        }
                    }
                    Opcode::LifetimeStart | Opcode::LifetimeEnd
                        if ops.first().copied() == Some(s1_info.slot.raw()) =>
                    {
                        src_clean = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !src_clean {
                continue;
            }

            let align2 = ops2[3].max(1);
            let delta_align = if delta == 0 {
                align1
            } else {
                (delta.isolate_lowest_one() as u32).min(align1).max(1)
            };
            let new_align = delta_align.min(align2).max(1);
            seen_mc2.insert(mc2);
            rewrites.push((mc2, src1, delta, new_align));
        }
    }

    if rewrites.is_empty() {
        return false;
    }

    for (mc2, src1, delta, new_align) in rewrites {
        let new_src = if delta == 0 {
            src1
        } else {
            emit_ptr_off_before(func, mc2, src1, delta)
        };
        let base_idx = func.insts[mc2.index()].ops_start as usize;
        func.operand_pool[base_idx + 1] = new_src.raw();
        func.operand_pool[base_idx + 3] = new_align;
        func.clear_inst_alias_scope(mc2);
    }
    true
}

/// Narrows `Memcpy(dst, &slot + 0, N)` when a dominating `LifetimeStart(slot)` resets `slot`
/// to `undef` and only a small subset of `[0, N)` is written on all paths between that
/// `LifetimeStart` and the `Memcpy` (even if `slot` has other disjoint lifetimes elsewhere).
pub(super) fn narrow_lifetime_sparse_slot_memcpys(
    func: &mut Function,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    if num_slots == 0 {
        return false;
    }

    let mut dq = base_dq.to_vec();
    for (si, slot) in func.slots.iter().enumerate() {
        if slot.size < 32 || slot.scalable || escapes[si] != EscapeKind::NoEscape {
            dq[si] = true;
        }
    }

    let mut slot_ls: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); num_slots];
    let mut slot_writes: Vec<Vec<(BlockId, InstId, u64, u64)>> = vec![Vec::new(); num_slots];
    let mut cands: Vec<(InstId, BlockId, SlotId, ValueId, ValueId, u64, u32)> = Vec::new();

    for &iid in live_insts {
        let bb = func.inst_links[iid.index()].block;
        if !bb.is_valid() {
            continue;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::LifetimeEnd => {}
            Opcode::LifetimeStart => {
                if let Some(&raw) = ops.first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots && !dq[s.index()] {
                        slot_ls[s.index()].push((bb, iid));
                    }
                }
            }
            Opcode::Load if !ops.is_empty() => {}
            Opcode::Store if ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&info) = ptr_map.get(&val) {
                    dq[info.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&dst) {
                    let s = info.slot.index();
                    let sz = func
                        .value_type(val)
                        .and_then(|t| t.byte_size(8))
                        .map_or(0, u64::from);
                    if sz > 0 && info.offset >= 0 {
                        let lo = info.offset as u64;
                        let hi = lo.saturating_add(sz).min(u64::from(func.slots[s].size));
                        slot_writes[s].push((bb, iid, lo, hi));
                    } else {
                        dq[s] = true;
                    }
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                let dst = ValueId::new(ops[0]);
                if let Some(&info) = ptr_map.get(&dst) {
                    let s = info.slot.index();
                    if let Some((lb, _)) = const_int_of(func, ValueId::new(ops[2]))
                        && let Ok(n) = u64::try_from(lb)
                        && info.offset >= 0
                    {
                        let lo = info.offset as u64;
                        let hi = lo.saturating_add(n).min(u64::from(func.slots[s].size));
                        slot_writes[s].push((bb, iid, lo, hi));
                    } else {
                        dq[s] = true;
                    }
                }
            }
            Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let align = ops[3].max(1);
                let const_len =
                    const_int_of(func, len_v).and_then(|(lb, _)| u64::try_from(lb).ok());
                if let Some(&di) = ptr_map.get(&dst) {
                    let s = di.slot.index();
                    if let Some(n) = const_len
                        && di.offset >= 0
                    {
                        let lo = di.offset as u64;
                        let hi = lo.saturating_add(n).min(u64::from(func.slots[s].size));
                        slot_writes[s].push((bb, iid, lo, hi));
                    } else {
                        dq[s] = true;
                    }
                }
                if inst.op == Opcode::Memcpy
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && let Some(&si) = ptr_map.get(&src)
                    && si.offset == 0
                    && let Some(n) = const_len
                    && n >= 32
                    && n <= u64::from(func.slots[si.slot.index()].size)
                    && !dq[si.slot.index()]
                    && ptr_map.get(&dst).is_none_or(|d| d.slot != si.slot)
                {
                    cands.push((iid, bb, si.slot, dst, src, n, align));
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        dq[info.slot.index()] = true;
                    }
                });
            }
        }
    }

    // Filter to candidates whose slot actually has at least one `LifetimeStart`.
    cands.retain(|c| !dq[c.2.index()] && !slot_ls[c.2.index()].is_empty());
    if cands.is_empty() {
        return false;
    }

    let mut pos_cache: FxHashMap<BlockId, FxHashMap<InstId, usize>> = FxHashMap::default();
    let get_pos = |func: &Function,
                   cache: &mut FxHashMap<BlockId, FxHashMap<InstId, usize>>,
                   bb: BlockId,
                   iid: InstId|
     -> usize {
        *cache
            .entry(bb)
            .or_insert_with(|| {
                func.block_insts(bb)
                    .enumerate()
                    .map(|(i, id)| (id, i))
                    .collect()
            })
            .get(&iid)
            .unwrap_or(&usize::MAX)
    };

    let cfg = CfgInfo::compute(func);
    let dom = analyses.dom_tree(func);
    #[allow(clippy::type_complexity)]
    let mut rewrites: Vec<(InstId, ValueId, ValueId, u32, Vec<(u64, u64)>)> = Vec::new();

    for (mc_iid, mc_bb, src_slot, dst, src, copy_len, align) in cands {
        let s = src_slot.index();
        if dq[s] || !cfg.is_reachable(mc_bb) {
            continue;
        }
        let mc_pos = get_pos(func, &mut pos_cache, mc_bb, mc_iid);

        // Find the closest dominating `LifetimeStart(src_slot)` preceding `mc_iid`.
        let mut best_ls: Option<(BlockId, InstId, usize)> = None;
        for &(ls_bb, ls_iid) in &slot_ls[s] {
            if !cfg.is_reachable(ls_bb) {
                continue;
            }
            let ls_pos = get_pos(func, &mut pos_cache, ls_bb, ls_iid);
            if ls_bb == mc_bb {
                if ls_pos >= mc_pos {
                    continue;
                }
            } else if !dom.dominates(ls_bb, mc_bb) {
                continue;
            }
            match best_ls {
                None => best_ls = Some((ls_bb, ls_iid, ls_pos)),
                Some((cur_bb, _, cur_pos)) => {
                    if (ls_bb == cur_bb && ls_pos > cur_pos)
                        || (ls_bb != cur_bb && dom.dominates(cur_bb, ls_bb))
                    {
                        best_ls = Some((ls_bb, ls_iid, ls_pos));
                    }
                }
            }
        }
        let Some((ls_bb, ls_iid, ls_pos)) = best_ls else {
            continue;
        };

        // Backward BFS from `mc_bb`'s predecessors stopping at `ls_bb` collects every block
        // that can execute strictly between `ls_bb` and `mc_bb` without re-executing `ls_bb`.
        let mut between: FxHashSet<BlockId> = FxHashSet::default();
        if ls_bb != mc_bb {
            let mut q = VecDeque::new();
            for &pred in cfg.preds(mc_bb) {
                if pred != ls_bb && cfg.is_reachable(pred) && between.insert(pred) {
                    q.push_back(pred);
                }
            }
            while let Some(cur) = q.pop_front() {
                for &pred in cfg.preds(cur) {
                    if pred != ls_bb && cfg.is_reachable(pred) && between.insert(pred) {
                        q.push_back(pred);
                    }
                }
            }
        }
        let mc_in_subloop = between.contains(&mc_bb);

        // Conservative: skip if another `LifetimeStart(src_slot)` lies in `between`.
        let has_other_ls = slot_ls[s].iter().any(|&(b, id)| id != ls_iid && between.contains(&b));
        if has_other_ls {
            continue;
        }

        // Collect all writes to `src_slot` that can reach `mc_iid` since `ls_iid`.
        let mut ivs: Vec<(u64, u64)> = Vec::new();
        for &(w_bb, w_iid, lo, hi) in &slot_writes[s] {
            let relevant = if ls_bb == mc_bb {
                if w_bb == ls_bb {
                    let wp = get_pos(func, &mut pos_cache, w_bb, w_iid);
                    wp > ls_pos && wp < mc_pos
                } else {
                    false
                }
            } else if w_bb == ls_bb {
                get_pos(func, &mut pos_cache, w_bb, w_iid) > ls_pos
            } else if w_bb == mc_bb {
                mc_in_subloop || get_pos(func, &mut pos_cache, w_bb, w_iid) < mc_pos
            } else {
                between.contains(&w_bb)
            };
            if relevant {
                let c_lo = lo.min(copy_len);
                let c_hi = hi.min(copy_len);
                if c_lo < c_hi {
                    ivs.push((c_lo, c_hi));
                }
            }
        }
        if ivs.is_empty() {
            continue;
        }

        ivs.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (lo, hi) in ivs {
            if let Some(last) = merged.last_mut()
                && lo <= last.1.saturating_add(16)
            {
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }
        if merged.len() > 3 {
            continue;
        }
        let written_bytes: u64 = merged.iter().map(|&(lo, hi)| hi - lo).sum();
        let saved = copy_len.saturating_sub(written_bytes);
        if saved < 64 && !(written_bytes <= 8 && copy_len >= 32) {
            continue;
        }
        rewrites.push((mc_iid, dst, src, align, merged));
    }

    if rewrites.is_empty() {
        return false;
    }

    let mut dead = Vec::with_capacity(rewrites.len());
    for (mc_iid, dst, src, align, chunks) in rewrites {
        for (lo, hi) in chunks {
            let len = hi - lo;
            let chunk_align = if lo == 0 {
                align
            } else {
                let lowbit = lo.isolate_lowest_one();
                (lowbit as u32).min(align).max(1)
            };
            let dp = if lo == 0 {
                dst
            } else {
                emit_ptr_off_before(func, mc_iid, dst, lo)
            };
            let sp = if lo == 0 {
                src
            } else {
                emit_ptr_off_before(func, mc_iid, src, lo)
            };
            let scalar_ty = match len {
                1 => Some(TypeId::I8),
                2 => Some(TypeId::I16),
                4 => Some(TypeId::I32),
                8 => Some(TypeId::I64),
                _ => None,
            };
            if let Some(ty) = scalar_ty {
                let (ls, ll) = func.push_operands(&[sp.raw(), chunk_align]);
                let lid = func.insts.len() as u32;
                let lv = func.alloc_value(lid, ty, ValueFlags::NONE);
                func.insert_inst_before(
                    mc_iid,
                    Inst {
                        op: Opcode::Load,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: ls,
                        ops_len: ll,
                        result: lv,
                    },
                );
                let (ss, sl) = func.push_operands(&[dp.raw(), lv.raw(), chunk_align]);
                func.insert_inst_before(
                    mc_iid,
                    Inst {
                        op: Opcode::Store,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: ss,
                        ops_len: sl,
                        result: ValueId::INVALID,
                    },
                );
            } else {
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(wz_ir::ConstData::Int(u128::from(len)));
                let cid = func.insts.len() as u32;
                let lv = func.alloc_value(cid, TypeId::I64, ValueFlags::CONST);
                func.insert_inst_before(
                    mc_iid,
                    Inst {
                        op: Opcode::ConstInt,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: cidx,
                        ops_len: 0,
                        result: lv,
                    },
                );
                let (ms, ml) = func.push_operands(&[dp.raw(), sp.raw(), lv.raw(), chunk_align]);
                func.insert_inst_before(
                    mc_iid,
                    Inst {
                        op: Opcode::Memcpy,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: ms,
                        ops_len: ml,
                        result: ValueId::INVALID,
                    },
                );
            }
        }
        dead.push(mc_iid);
    }
    batch_unlink_insts_clean(func, &dead);
    true
}

fn emit_ptr_off_before(func: &mut Function, before: InstId, base: ValueId, off: u64) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(wz_ir::ConstData::Int(u128::from(off)));
    let cid = func.insts.len() as u32;
    let cv = func.alloc_value(cid, TypeId::I64, ValueFlags::CONST);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: cidx,
            ops_len: 0,
            result: cv,
        },
    );
    let (ps, pl) = func.push_operands(&[base.raw(), cv.raw()]);
    let pid = func.insts.len() as u32;
    let pv = func.alloc_value(pid, TypeId::PTR, ValueFlags::NON_NULL);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::PtrOffset,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: ps,
            ops_len: pl,
            result: pv,
        },
    );
    pv
}

/// Straight-line staging-slot subslice copy elision into an escaped or `base_dq` destination
/// slot (e.g. `http::query` constructing a 208B `RequestBuilder` in a `NoEscape` temporary
/// and immediately `Memcpy`-ing it into a `GlobalEscape` slot whose `&mut field` is stored
/// into `UrlQuery` in a later block).
///
/// Soundness: when `src_slot` is `NoEscape`, `!base_dq`, single-block, and dead after `mc_iid`,
/// and `[first_src_pos, mc_pos)` contains zero calls/traps/atomics/inline-asm AND every
/// memory operand in `[first_src_pos, mc_pos)` traces directly to `Param`, `Global`, or a
/// distinct local `Slot(s != dst_slot)`, writing directly into `dst_slot + dst_off` is
/// observationally identical and eliminates both the large `Memcpy` and narrow-store -> wide-load
/// STLF stalls.
pub(super) fn forward_into_escaped_slot_subslice(
    func: &mut Function,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    if num_slots < 2 {
        return false;
    }
    let trace_slot_const_off = |mut p: ValueId| -> Option<(SlotId, i128)> {
        let mut off: i128 = 0;
        for _ in 0..8 {
            let meta = func.value_meta(p)?;
            if meta.flags.contains(ValueFlags::IS_PARAM) { return None; }
            let inst = func.insts.get(meta.def as usize)?;
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::AddrOfSlot if !ops.is_empty() => {
                    let s = SlotId::new(ops[0]);
                    return (s.index() < num_slots).then_some((s, off));
                }
                Opcode::Bitcast if !ops.is_empty() => p = ValueId::new(ops[0]),
                Opcode::PtrOffset if ops.len() >= 2 => {
                    let (c, w) = const_int_of(func, ValueId::new(ops[1]))?;
                    let sh = if w == 0 || w >= 128 { 0 } else { 128 - u32::from(w) };
                    off = off.checked_add(((c << sh) as i128) >> sh)?;
                    p = ValueId::new(ops[0]);
                }
                _ => return None,
            }
        }
        None
    };

    let mut slot_addrs: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    let mut slot_uses: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    let mut is_compared = vec![false; num_slots];
    let mut cands: Vec<(InstId, SlotId, SlotId, i128)> = Vec::new();

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&raw) = ops.first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots {
                        slot_addrs[s.index()].push(iid);
                    }
                }
            }
            Opcode::PtrOffset | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                if let Some(&di) = ptr_map.get(&dst) {
                    slot_uses[di.slot.index()].push(iid);
                }
                if let Some(&si) = ptr_map.get(&src) {
                    slot_uses[si.slot.index()].push(iid);
                }
                if let Some(&li) = ptr_map.get(&len_v) {
                    slot_uses[li.slot.index()].push(iid);
                }
                if !inst.flags.contains(InstFlags::VOLATILE)
                    && let Some(&si) = ptr_map.get(&src)
                    && si.offset == 0
                    && escapes[si.slot.index()] == EscapeKind::NoEscape
                    && !base_dq[si.slot.index()]
                    && !func.slots[si.slot.index()].scalable
                    && let Some(n) =
                        const_int_of(func, len_v).and_then(|(lb, _)| u32::try_from(lb).ok())
                    && n > 0
                    && func.slots[si.slot.index()].size == n
                    && let Some((dst_slot, dst_off)) = trace_slot_const_off(dst)
                    && dst_slot != si.slot
                    && (escapes[dst_slot.index()] == EscapeKind::GlobalEscape
                        || base_dq[dst_slot.index()])
                    && !func.slots[dst_slot.index()].scalable
                    && dst_off >= 0
                    && (dst_off as u64) + u64::from(n)
                        <= u64::from(func.slots[dst_slot.index()].size)
                    && (dst_off as u64)
                        .is_multiple_of(u64::from(func.slots[si.slot.index()].align.max(1)))
                {
                    cands.push((iid, si.slot, dst_slot, dst_off));
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        slot_uses[info.slot.index()].push(iid);
                        is_compared[info.slot.index()] |=
                            matches!(inst.op, Opcode::ICmp | Opcode::PtrToInt);
                    }
                });
            }
        }
    }

    if cands.is_empty() {
        return false;
    }

    let mut block_pos_cache: FxHashMap<BlockId, FxHashMap<InstId, usize>> = FxHashMap::default();
    let mut chosen: Option<(InstId, SlotId, SlotId, i128)> = None;

    for (mc_iid, src_slot, dst_slot, dst_off) in cands {
        let mc_bb = func.inst_links[mc_iid.index()].block;
        if !mc_bb.is_valid() || is_compared[src_slot.index()] {
            continue;
        }
        let pos_map = block_pos_cache.entry(mc_bb).or_insert_with(|| {
            func.block_insts(mc_bb)
                .enumerate()
                .map(|(i, id)| (id, i))
                .collect()
        });
        let Some(&mc_pos) = pos_map.get(&mc_iid) else {
            continue;
        };

        // Every accessing use of `src_slot` in the entire function must lie in `mc_bb` at `<= mc_pos`.
        let mut first_src_pos = mc_pos;
        let mut src_ok = true;
        for &u_iid in &slot_uses[src_slot.index()] {
            if func.inst_links[u_iid.index()].block != mc_bb {
                src_ok = false;
                break;
            }
            let Some(&p) = pos_map.get(&u_iid) else {
                src_ok = false;
                break;
            };
            if p > mc_pos {
                src_ok = false;
                break;
            }
            if p < first_src_pos {
                first_src_pos = p;
            }
        }
        if !src_ok || first_src_pos == mc_pos {
            continue;
        }

        // `dst_slot` cannot be read by an unknown `Load` in `[first_src_pos, mc_pos)` if its
        // lifetime starts in `mc_bb` at `<= first_src_pos` and never escapes before `mc_pos`.
        let mut saw_ls = false;
        let mut dst_esc = false;
        for (idx, id) in func.block_insts(mc_bb).enumerate().take(mc_pos) {
            let mi = &func.insts[id.index()];
            let mops = func.inst_raw_operands(mi);
            if mi.op == Opcode::LifetimeStart && mops.first() == Some(&dst_slot.raw()) && idx <= first_src_pos {
                saw_ls = true;
                dst_esc = false;
            } else if saw_ls {
                let is_dst = |v: ValueId| matches!(trace_ptr_root(func, v), Some(PtrRoot::Slot(s)) if s == dst_slot);
                let bad = match mi.op {
                    Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Bitcast | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd | Opcode::Load | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove => false,
                    Opcode::Store if mops.len() >= 2 => is_dst(ValueId::new(mops[1])),
                    _ => { let mut u = false; for_each_inst_value_use(func, mi, |v| u |= is_dst(v)); u }
                };
                if bad { dst_esc = true; break; }
            }
        }
        let dst_fresh_nonescaped_before_mc = saw_ls && !dst_esc;

        // Require zero calls/traps/atomics/inline-asm in `[first_src_pos, mc_pos)` and require
        // every memory operand in `[first_src_pos, mc_pos)` to trace directly to `Param`, `Global`,
        // or a distinct local `Slot(s != dst_slot)` (allowing unknown `Load`s when `dst_slot`
        // has not escaped before `mc_pos`).
        let mut span_safe = true;
        let ptr_disjoint_from_dst = |p: ValueId, is_load: bool| -> bool {
            match trace_ptr_root(func, p) {
                Some(PtrRoot::Param | PtrRoot::Global) => true,
                Some(PtrRoot::Slot(s)) => s != dst_slot,
                None => is_load && dst_fresh_nonescaped_before_mc,
            }
        };
        for (idx, id) in func.block_insts(mc_bb).enumerate() {
            if idx < first_src_pos || idx >= mc_pos {
                continue;
            }
            let mi = &func.insts[id.index()];
            let mops = func.inst_raw_operands(mi);
            match mi.op {
                Opcode::Call
                | Opcode::Invoke
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::Trap
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore
                | Opcode::SveOp => {
                    span_safe = false;
                    break;
                }
                Opcode::Load => {
                    if !mops
                        .first()
                        .is_some_and(|&r| ptr_disjoint_from_dst(ValueId::new(r), true))
                    {
                        span_safe = false;
                        break;
                    }
                }
                Opcode::Store | Opcode::Memset => {
                    if !mops
                        .first()
                        .is_some_and(|&r| ptr_disjoint_from_dst(ValueId::new(r), false))
                    {
                        span_safe = false;
                        break;
                    }
                }
                Opcode::Memcpy | Opcode::Memmove
                    if mops.len() < 2
                        || !ptr_disjoint_from_dst(ValueId::new(mops[0]), false)
                        || !ptr_disjoint_from_dst(ValueId::new(mops[1]), true) =>
                {
                    span_safe = false;
                    break;
                }
                _ => {}
            }
        }
        if !span_safe {
            continue;
        }
        chosen = Some((mc_iid, src_slot, dst_slot, dst_off));
        break;
    }

    let Some((mc_iid, src_slot, dst_slot, dst_off)) = chosen else {
        return false;
    };
    let req_align = func.slots[src_slot.index()].align.max(1);
    func.slots[dst_slot.index()].align = func.slots[dst_slot.index()].align.max(req_align);

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_addrs: Vec<InstId> = Vec::new();
    for &addr_iid in &slot_addrs[src_slot.index()] {
        let res = func.insts[addr_iid.index()].result;
        if res.is_valid() {
            let base = insert_addr_of_slot_before(func, addr_iid, dst_slot);
            let replacement = if dst_off == 0 {
                base
            } else {
                let off_c = insert_const_int_before(func, addr_iid, TypeId::I64, dst_off as u128);
                let ptr_id = func.insts.len() as u32;
                let ptr_v = func.alloc_value(ptr_id, TypeId::PTR, ValueFlags::NONE);
                let (os, ol) = func.push_operands(&[base.raw(), off_c.raw()]);
                let pid = func.insert_inst_before(
                    addr_iid,
                    Inst {
                        op: Opcode::PtrOffset,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: os,
                        ops_len: ol,
                        result: ptr_v,
                    },
                );
                func.values[ptr_v.index()].def = pid.raw();
                ptr_v
            };
            replacements.insert(res, replacement);
        }
        dead_addrs.push(addr_iid);
    }
    batch_unlink_insts_clean(func, &[mc_iid]);
    if !replacements.is_empty() {
        forget_alias_scopes_through(func, replacements.keys().copied());
        batch_replace_uses(func, &replacements);
    }
    batch_unlink_insts_clean(func, &dead_addrs);
    strip_slot_lifetimes(func, &[src_slot, dst_slot]);
    true
}

pub(super) fn is_mem_barrier_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke | Opcode::InlineAsm
            | Opcode::InlineAsmBr | Opcode::SveOp | Opcode::WasmSimd | Opcode::MemGrow
            | Opcode::AtomicLoad | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicCmpXchg
            | Opcode::AtomicWait | Opcode::AtomicNotify | Opcode::Fence | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore | Opcode::VaStart | Opcode::Trap | Opcode::Unreachable
            | Opcode::Return | Opcode::Resume | Opcode::CatchRet | Opcode::CleanupRet
    ) || op.is_eh_pad()
}

fn forwardable_store_bytes(ty: TypeId) -> Option<u64> {
    if let Some((w, _, _)) = ty.vec_info() {
        return (w.bytes() == 16).then_some(16);
    }
    match ty {
        TypeId::I128 | TypeId::F128 => Some(16),
        TypeId::I64 | TypeId::F64 => Some(8),
        TypeId::I32 | TypeId::F32 => Some(4),
        TypeId::I16 | TypeId::F16 => Some(2),
        TypeId::I8 => Some(1),
        _ => None,
    }
}

/// Forwards same-block `Store(slot + off, val); ...; Memcpy(dst, slot + off, N, align A)`
/// directly to `Store(dst, val, align A)` when `N` matches `val`'s exact byte width
/// (`1/2/4/8/16`, including `V128_*` and `I128`) and `slot[off..off+N]` is unmodified in between.
pub(super) fn forward_same_block_store_to_memcpy(
    func: &mut Function,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    #[allow(clippy::type_complexity)]
    let mut mcs_by_bb: FxHashMap<BlockId, Vec<(InstId, ValueId, SlotPtrInfo, u64, u32)>> = FxHashMap::default();
    let mut blocks_with_store: FxHashSet<BlockId> = FxHashSet::default();
    for &iid in live_insts {
        let bb = func.inst_links[iid.index()].block;
        if !bb.is_valid() { continue; }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        if inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 {
            if let Some(&di) = ptr_map.get(&ValueId::new(ops[0]))
                && di.offset >= 0 && escapes[di.slot.index()] == EscapeKind::NoEscape
                && !base_dq[di.slot.index()] && !func.slots[di.slot.index()].scalable
            {
                blocks_with_store.insert(bb);
            }
        } else if inst.op == Opcode::Memcpy && !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 4 {
            let (dst, src) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some(&si) = ptr_map.get(&src)
                && si.offset >= 0 && escapes[si.slot.index()] == EscapeKind::NoEscape
                && !base_dq[si.slot.index()] && !func.slots[si.slot.index()].scalable
                && ptr_map.get(&dst).is_none_or(|di| di.slot != si.slot)
                && let Some((len, _)) = const_int_of(func, ValueId::new(ops[2]))
                && matches!(len, 1 | 2 | 4 | 8 | 16)
            {
                mcs_by_bb.entry(bb).or_default().push((iid, dst, si, len as u64, ops[3].max(1)));
            }
        }
    }
    if blocks_with_store.is_empty() || mcs_by_bb.is_empty() { return false; }
    let mut rewrites: Vec<(InstId, ValueId, ValueId, u32)> = Vec::new();
    for (bb, mcs) in mcs_by_bb {
        if !blocks_with_store.contains(&bb) { continue; }
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        let pos_of: FxHashMap<InstId, usize> = bb_insts.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        for (mc_iid, dst, si, len, mc_align) in mcs {
            let Some(&mc_pos) = pos_of.get(&mc_iid) else { continue };
            let (mc_lo, mc_hi) = (si.offset as u64, (si.offset as u64).saturating_add(len));
            for idx in (0..mc_pos).rev() {
                let inst = func.insts[bb_insts[idx].index()];
                let ops = func.inst_raw_operands(&inst);
                if is_mem_barrier_op(inst.op) { break; }
                match inst.op {
                    Opcode::Store if ops.len() >= 2 => {
                        if let Some(&di) = ptr_map.get(&ValueId::new(ops[0])) && di.slot == si.slot {
                            let val = ValueId::new(ops[1]);
                            let ty = func.value_type(val);
                            let wsz = ty.and_then(|t| t.byte_size(8)).map_or(0, u64::from);
                            if di.offset < 0 || wsz == 0 { break; }
                            let (lo, hi) = (di.offset as u64, (di.offset as u64).saturating_add(wsz));
                            if !inst.flags.contains(InstFlags::VOLATILE) && lo == mc_lo && hi == mc_hi
                                && ty.and_then(forwardable_store_bytes) == Some(len)
                            {
                                rewrites.push((mc_iid, dst, val, mc_align));
                                break;
                            }
                            if lo < mc_hi && mc_lo < hi { break; }
                        }
                    }
                    Opcode::Memcpy | Opcode::Memmove | Opcode::Memset if !ops.is_empty() => {
                        if ptr_map.get(&ValueId::new(ops[0])).is_some_and(|di| di.slot == si.slot) { break; }
                    }
                    Opcode::LifetimeStart | Opcode::LifetimeEnd
                        if ops.first().copied() == Some(si.slot.raw()) =>
                    {
                        break;
                    }
                    _ => {}
                }
            }
        }
    }
    if rewrites.is_empty() { return false; }
    let mut dead_mcs = Vec::with_capacity(rewrites.len());
    for (mc_iid, dst, val, mc_align) in rewrites {
        let (ss, sl) = func.push_operands(&[dst.raw(), val.raw(), mc_align]);
        func.insert_inst_before(mc_iid, Inst {
            op: Opcode::Store, flags: InstFlags::NONE, aux: 0, ops_start: ss, ops_len: sl, result: ValueId::INVALID,
        });
        dead_mcs.push(mc_iid);
    }
    batch_unlink_insts_clean(func, &dead_mcs);
    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        BlockId, CallingConv, DataId, DataSection, FunctionBuilder, ICmpPred, InterpConfig,
        InterpStatus, InterpValue, Interpreter, ModuleBuilder, Opcode, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::fuzz::diff_check_module;
    use crate::passes::{DseAdcePass, SroaMem2RegPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn narrows_reused_slot_lifetime_496b_none_memcpy_to_8b_store_into_loaded_heap_ptr() {
        // Models `hyper::Dispatcher::poll_write`: a 496B stack slot `%s` is reused across
        // two disjoint lifetimes (Lifetime 1 writes only [0..8] then copies 496B into a
        // pointer loaded from a struct field; Lifetime 2 writes [0..192] on a sibling arm).
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "set_in_flight_none_or_other",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let field_ptr = b.param(0);
            let mode = b.param(1);
            let src192 = b.param(2);
            let s = b.create_slot(496, 8);

            let entry = b.create_block();
            let arm_none = b.create_block();
            let arm_copy = b.create_block();
            let arm_other = b.create_block();
            let done = b.create_block();

            b.switch_to_block(entry);
            let c0 = b.const_int(TypeId::I64, 0);
            let c192 = b.const_int(TypeId::I64, 192);
            let c496 = b.const_int(TypeId::I64, 496);
            let is_none = b.icmp(ICmpPred::Eq, mode, c0);
            b.branch(is_none, arm_none, arm_other);

            b.switch_to_block(arm_none);
            b.lifetime_start(s);
            let sp1 = b.addr_of_slot(s);
            b.store(sp1, c0, 8);
            // Pointer loaded from a struct field (trace_ptr_root returns None!).
            let dst_heap = b.load(field_ptr, TypeId::PTR, 8);
            b.jump(arm_copy);

            b.switch_to_block(arm_copy);
            b.memcpy(dst_heap, sp1, c496, 8, false);
            b.lifetime_end(s);
            b.jump(done);

            b.switch_to_block(arm_other);
            b.lifetime_start(s);
            let sp2 = b.addr_of_slot(s);
            b.memcpy(sp2, src192, c192, 8, false);
            let dst_heap2 = b.load(field_ptr, TypeId::PTR, 8);
            b.memcpy(dst_heap2, sp2, c192, 8, false);
            b.lifetime_end(s);
            b.jump(done);

            b.switch_to_block(done);
            let out_p = b.load(field_ptr, TypeId::PTR, 8);
            let tag = b.load(out_p, TypeId::I64, 8);
            b.ret(&[tag]);
            b.finish();
        }

        let drv = mb.declare_function(
            "drv_sparse",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(drv);
            let mode = b.param(0);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let target_buf = b.create_slot(496, 8);
            let holder = b.create_slot(8, 8);
            let src_buf = b.create_slot(192, 8);
            let tp = b.addr_of_slot(target_buf);
            let hp = b.addr_of_slot(holder);
            let sp = b.addr_of_slot(src_buf);
            let c42 = b.const_int(TypeId::I64, 42);
            let c77 = b.const_int(TypeId::I64, 77);
            b.store(tp, c77, 8);
            b.store(sp, c42, 8);
            b.store(hp, tp, 8);
            let r = b
                .call(fid, &[hp, mode, sp], TypeId::I64, None, None)
                .unwrap();
            b.ret(&[r]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let has_496_mc = (0..f.blocks.len()).any(|bi| {
            f.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = &f.insts[iid.index()];
                inst.op == Opcode::Memcpy
                    && crate::passes::util::const_int_of(
                        f,
                        wz_ir::ValueId::new(f.inst_raw_operands(inst)[2]),
                    ) == Some((496, 64))
            })
        });
        assert!(
            !has_496_mc,
            "496B sparse-init memcpy must narrow to 8B store; IR:\n{}",
            wz_ir::print_module(&after)
        );

        for mode in [0i64, 1i64] {
            diff_check_module(
                &before,
                &after,
                drv,
                &[InterpValue::i64(mode)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn forwards_same_block_staging_memcpy_chain_and_preserves_parity() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "chain_copy_168",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let out_ptr = b.param(0);
            let v = b.param(1);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let s_src = b.create_slot(168, 8);
            let s_tmp = b.create_slot(488, 8);
            let p_src = b.addr_of_slot(s_src);
            let p_tmp = b.addr_of_slot(s_tmp);
            let c0 = b.const_int(TypeId::I8, 0);
            let c168 = b.const_int(TypeId::I64, 168);
            let c480 = b.const_int(TypeId::I64, 480);
            b.memset(p_src, c0, c168, 8, false);
            b.store(p_src, v, 8);
            b.memcpy(p_tmp, p_src, c168, 8, false);
            let p_tag = b.ptr_offset(p_tmp, c480);
            b.store(p_tag, c0, 1);
            b.memcpy(out_ptr, p_tmp, c168, 8, false);
            let r = b.load(out_ptr, TypeId::I64, 8);
            b.ret(&[r]);
            b.finish();
        }
        let drv = mb.declare_function(
            "drv_chain",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(drv);
            let v = b.param(0);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let out = b.create_slot(168, 8);
            let op = b.addr_of_slot(out);
            let r = b.call(fid, &[op, v], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let mc_count: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(
            mc_count,
            1,
            "intermediate 168B copy into s_tmp must be eliminated; IR:\n{}",
            wz_ir::print_module(&after)
        );
        diff_check_module(
            &before,
            &after,
            drv,
            &[InterpValue::i64(0x1234_5678)],
            InterpConfig::default(),
        )
        .unwrap();
    }

    #[test]
    fn folds_reused_slot_u8to64_le_mixed_width_memcpy_load_to_direct_unaligned_loads() {
        // Models `core::hash::sip::u8to64_le`: a single 4B stack slot `%s` is reused in
        // bb1 for `memcpy(4) + load i32` and in bb2 for `memcpy(2) + load i16`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "read_u32_and_u16_le",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let buf = b.param(0);
            let mode = b.param(1);
            let s = b.create_slot(4, 4);
            let [b0, b1, b2, b_end] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c2 = b.const_int(TypeId::I64, 2);
            let c4 = b.const_int(TypeId::I64, 4);
            let is0 = b.icmp(ICmpPred::Eq, mode, c0);
            b.branch(is0, b1, b2);

            b.switch_to_block(b1);
            b.lifetime_start(s);
            let sp1 = b.addr_of_slot(s);
            b.memcpy(sp1, buf, c4, 1, false);
            let v32 = b.load(sp1, TypeId::I32, 4);
            b.lifetime_end(s);
            let z32 = b.cast(Opcode::ZExt, v32, TypeId::I64);
            b.jump(b_end);

            b.switch_to_block(b2);
            b.lifetime_start(s);
            let sp2 = b.addr_of_slot(s);
            let p2 = b.ptr_offset(buf, c2);
            b.memcpy(sp2, p2, c2, 1, false);
            let v16 = b.load(sp2, TypeId::I16, 2);
            b.lifetime_end(s);
            let z16 = b.cast(Opcode::ZExt, v16, TypeId::I64);
            b.jump(b_end);

            b.switch_to_block(b_end);
            let (_, res) = b.phi(TypeId::I64, &[(b1, z32), (b2, z16)]);
            b.ret(&[res]);
            b.finish();
        }

        let drv = mb.declare_function(
            "drv_u8to64",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(drv);
            let mode = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let arr = b.create_slot(8, 8);
            let ap = b.addr_of_slot(arr);
            let pat = b.const_int(TypeId::I64, 0x8877_6655_4433_2211);
            b.store(ap, pat, 8);
            let off1 = b.const_int(TypeId::I64, 1);
            let unaligned = b.ptr_offset(ap, off1);
            let r = b
                .call(fid, &[unaligned, mode], TypeId::I64, None, None)
                .unwrap();
            b.ret(&[r]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let mc_count: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(
            mc_count,
            0,
            "both reused-slot small memcpy+load pairs must fold to direct unaligned loads; IR:\n{}",
            wz_ir::print_module(&after)
        );

        for mode in [0i64, 1i64] {
            diff_check_module(
                &before,
                &after,
                drv,
                &[InterpValue::i64(mode)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn forwards_staging_slot_copy_into_global_escape_dst_slot() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "build_req_into_global_escape",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (out_ptr, v) = (b.param(0), b.param(1));
            let tmp = b.create_slot(64, 8);
            let dst = b.create_slot(64, 8);
            let holder = b.create_slot(8, 8);
            let [b0, b1] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b0);
            let tp = b.addr_of_slot(tmp);
            let dp = b.addr_of_slot(dst);
            let c8 = b.const_int(TypeId::I64, 8);
            let c64 = b.const_int(TypeId::I64, 64);
            let tp8 = b.ptr_offset(tp, c8);
            b.store(tp, v, 8);
            b.store(tp8, c64, 8);
            b.memcpy(dp, tp, c64, 8, false);
            b.jump(b1);

            // Later block stores `&dst` into `holder` (making `dst` GlobalEscape!).
            b.switch_to_block(b1);
            let hp = b.addr_of_slot(holder);
            b.store(hp, dp, 8);
            b.store(out_ptr, dp, 8);
            let loaded_p = b.load(hp, TypeId::PTR, 8);
            let r0 = b.load(loaded_p, TypeId::I64, 8);
            let r8p = b.ptr_offset(loaded_p, c8);
            let r1 = b.load(r8p, TypeId::I64, 8);
            let sum = b.add(r0, r1);
            b.ret(&[sum]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();
        let f = after.defined_func(fid).unwrap();
        let mc_count = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(mc_count, 0, "staging Memcpy into GlobalEscape dst_slot must be elided");
    }

    /// Runs SROA over a function that may keep the address of a slot in `kept`.
    fn returns_41_after_sroa(build: impl Fn(&mut FunctionBuilder<'_>, DataId)) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let kept = mb.add_data("kept", 8, DataSection::Data, vec![0; 8]);
        let word = || vec![TypeId::I64];
        let fid = mb.declare_function("run", word(), word(), CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let entry = b.create_block();
        b.switch_to_block(entry);
        build(&mut b, kept);
        b.finish();
        let before = mb.finish();
        let mut after = before.clone();
        let config = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(config);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut after, None).unwrap();
        for module in [&before, &after] {
            let run = Interpreter::new(module, InterpConfig::default())
                .run(fid, &[InterpValue::i64(41)])
                .unwrap();
            assert_eq!(run.status, InterpStatus::Returned(vec![InterpValue::i64(41)]));
        }
    }

    #[test]
    fn keeps_loads_off_a_source_whose_lifetime_ended() {
        returns_41_after_sroa(|b, kept| {
            let (from, to) = (b.create_slot(8, 8), b.create_slot(16, 8));
            b.lifetime_start(from);
            let source = b.addr_of_slot(from);
            let copy = b.addr_of_slot(to);
            b.store(source, b.param(0), 8);
            let place = b.addr_of_data(kept);
            b.store(place, source, 8);
            let len = b.const_int(TypeId::I64, 8);
            b.memcpy(copy, source, len, 8, false);
            b.lifetime_end(from);
            let result = b.load(copy, TypeId::I64, 8);
            b.ret(&[result]);
        });
    }

    #[test]
    fn slots_with_compared_addresses_keep_their_own_space() {
        returns_41_after_sroa(|b, kept| {
            let (from, to) = (b.create_slot(8, 8), b.create_slot(8, 8));
            let source = b.addr_of_slot(from);
            let copy = b.addr_of_slot(to);
            b.store(source, b.param(0), 8);
            let is_same = b.icmp(ICmpPred::Eq, source, copy);
            let len = b.const_int(TypeId::I64, 8);
            b.memcpy(copy, source, len, 8, false);
            let place = b.addr_of_data(kept);
            b.store(place, copy, 8);
            let zero = b.const_int(TypeId::I64, 0);
            let result = b.select(is_same, zero, b.param(0));
            b.ret(&[result]);
        });
    }

    #[test]
    fn elides_cross_block_moved_arg_memcpy_and_rejects_intervening_aliasing_store() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let build = |with_alias_store: bool| {
            let mut mb = ModuleBuilder::new(target);
            let consume = mb.declare_function(
                "consume_256",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut b = mb.build_function(consume);
                let p = b.param(0);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let c8 = b.const_int(TypeId::I64, 8);
                let v0 = b.load(p, TypeId::I64, 8);
                let p8 = b.ptr_offset(p, c8);
                let v1 = b.load(p8, TypeId::I64, 8);
                let s = b.add(v0, v1);
                b.ret(&[s]);
                b.finish();
            }
            let fid = mb.declare_function(
                "cross_block_move",
                vec![TypeId::PTR, TypeId::I1, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut b = mb.build_function(fid);
                let (init_p, flag, ext_p, x) = (b.param(0), b.param(1), b.param(2), b.param(3));
                let src = b.create_slot(256, 8);
                let arg = b.create_slot(256, 8);
                let bb0 = b.create_block();
                let bb1 = b.create_block();
                let bb2 = b.create_block();
                b.switch_to_block(bb0);
                let sp = b.addr_of_slot(src);
                let ap = b.addr_of_slot(arg);
                let c256 = b.const_int(TypeId::I64, 256);
                b.memcpy(sp, init_p, c256, 8, false);
                b.jump(bb1);
                b.switch_to_block(bb1);
                b.memcpy(ap, sp, c256, 8, false);
                if with_alias_store {
                    b.store(ext_p, x, 8);
                }
                b.branch(flag, bb2, bb2);
                b.switch_to_block(bb2);
                let r = b.call(consume, &[ap], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            (mb.finish(), fid)
        };

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        // Positive: cross-block moved-arg Memcpy is eliminated (only init_p -> src remains).
        let (orig_ok, fid_ok) = build(false);
        verify_module(&orig_ok).unwrap();
        let mut opt_ok = orig_ok.clone();
        let mut pipe = OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt_ok, None).unwrap();
        verify_module(&opt_ok).unwrap();
        let f_ok = opt_ok.defined_func(fid_ok).unwrap();
        let mc_ok = (0..f_ok.blocks.len())
            .flat_map(|bi| f_ok.block_insts(BlockId::from_usize(bi)))
            .filter(|&i| f_ok.insts[i.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(mc_ok, 1, "cross-block moved-arg 256B Memcpy must be elided (leaving only init copy)");
        let init_buf: Vec<u8> = (0..=255u8).collect();
        let run = |m: &wz_ir::Module, fid: wz_ir::FuncId| {
            let mut interp = wz_ir::Interpreter::new(m, InterpConfig::default());
            let ip = interp.memory_mut().alloc_external(&init_buf, 8, false);
            let ep = interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
            let res = interp.run(fid, &[
                InterpValue::Ptr(ip), InterpValue::bool_val(true),
                InterpValue::Ptr(ep), InterpValue::i64(77),
            ]).unwrap();
            (res.status, res.memory_digest)
        };
        assert_eq!(run(&opt_ok, fid_ok), run(&orig_ok, fid_ok));

        // Negative: intervening unknown Store blocks cross-block move elision (both copies stay).
        let (orig_bad, fid_bad) = build(true);
        verify_module(&orig_bad).unwrap();
        let mut opt_bad = orig_bad.clone();
        let mut pipe2 = OptPipeline::empty(cfg);
        pipe2.add_function_pass(SroaMem2RegPass);
        pipe2.run_module(&mut opt_bad, None).unwrap();
        verify_module(&opt_bad).unwrap();
        let f_bad = opt_bad.defined_func(fid_bad).unwrap();
        let mc_bad = (0..f_bad.blocks.len())
            .flat_map(|bi| f_bad.block_insts(BlockId::from_usize(bi)))
            .filter(|&i| f_bad.insts[i.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(mc_bad, 2, "intervening unknown store must block cross-block move elision");
        assert_eq!(run(&opt_bad, fid_bad), run(&orig_bad, fid_bad));
    }

    #[test]
    fn forwards_v128_store_to_16b_memcpy_directly() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "uuid_v128_store_mc",
            vec![TypeId::PTR, TypeId::I1, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (dst, fast, fallback) = (b.param(0), b.param(1), b.param(2));
            let slot = b.create_slot(16, 16);
            let [bb0, bb_fast, bb_slow] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(bb0);
            b.branch(fast, bb_fast, bb_slow);
            b.switch_to_block(bb_fast);
            let sp = b.addr_of_slot(slot);
            let v = b.const_vec(TypeId::V128_I8, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
            let c16 = b.const_int(TypeId::I64, 16);
            b.store(sp, v, 16);
            b.memcpy(dst, sp, c16, 1, false);
            b.ret(&[]);
            b.switch_to_block(bb_slow);
            let sp2 = b.addr_of_slot(slot);
            let c8 = b.const_int(TypeId::I64, 8);
            b.store(sp2, fallback, 8);
            let sp2_8 = b.ptr_offset(sp2, c8);
            b.store(sp2_8, fallback, 8);
            b.ret(&[]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();
        let f = opt.defined_func(fid).unwrap();
        let has_mc = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .any(|i| f.insts[i.index()].op == Opcode::Memcpy);
        assert!(!has_mc, "V128 Store + 16B Memcpy must forward directly to V128 Store");
        let has_v128_dst_store = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .any(|i| {
                let inst = f.insts[i.index()];
                let ops = f.inst_raw_operands(&inst);
                inst.op == Opcode::Store && ops.first().copied() == Some(f.params[0].raw())
                    && f.value_type(wz_ir::ValueId::new(ops[1])) == Some(TypeId::V128_I8)
            });
        assert!(has_v128_dst_store, "dst must receive direct V128_I8 Store");
        let run = |m: &wz_ir::Module, fast: bool| {
            let mut interp = wz_ir::Interpreter::new(m, InterpConfig::default());
            let dp = interp.memory_mut().alloc_external(&[0u8; 16], 1, true);
            let r = interp.run(fid, &[InterpValue::Ptr(dp), InterpValue::bool_val(fast), InterpValue::i64(42)]).unwrap();
            (r.status, r.memory_digest)
        };
        assert_eq!(run(&opt, true), run(&orig, true));
        assert_eq!(run(&opt, false), run(&orig, false));
    }
}
