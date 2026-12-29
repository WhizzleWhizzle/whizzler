//! Shrink-wrapping for functions whose cold calls are the only code that needs a frame.
//!
//! The prologue moves to the block `save` that dominates every block using the frame and lies
//! outside every loop. The frame stays up in the region between `save` and those blocks, and
//! is torn down on each edge that leaves the region, so the remaining paths never touch it.

use wz_regalloc::{AllocOutput, Edit, Inst, InstPoint, Operand, RematKind};

use super::ShrinkWrapPlan;
use crate::enc::{A64Inst, AddrMode, Gpr, PairMode, RegExtend};
use crate::isel::Lowered;
use crate::vcode::{MBase, MBlock, MKind, VBlock, VCode, is_dce_safe_kind};

/// Most frame teardowns a plan may add at region exits.
const MAX_TEARDOWNS: usize = 8;

const UNREACHED: u32 = u32::MAX;

/// Memory touched by one machine instruction.
enum Access {
    None,
    /// Every address operand, as indices into the instruction's operands.
    At([Option<usize>; 2]),
    Unknown,
}

/// Plans a prologue at the head of the smallest single-entry region that needs the frame.
///
/// The caller guarantees that the function saves no callee-saved registers. Returns `None`
/// unless a returning path that is not cold avoids the frame.
pub(super) fn plan(l: &Lowered, alloc: &AllocOutput) -> Option<ShrinkWrapPlan> {
    let vc = &l.vcode;
    let n = vc.blocks.len();
    if n < 2
        || l.has_inline_asm
        || l.force_fp
        || l.is_naked
        || !l.landing_pads.is_empty()
        || vc.variadic.is_some()
        || !vc.seh_invoke_states.is_empty()
        || !vc.pinned_mblocks.is_empty()
        || vc.record_block_offsets
        || vc.blocks.iter().any(|b| b.start == b.end)
    {
        return None;
    }
    let needs_frame = blocks_needing_frame(vc, alloc);
    if needs_frame[0] || !needs_frame.contains(&true) {
        return None;
    }

    let save = save_block(vc, &needs_frame)?;
    let mut framed = framed_region(vc, save, &needs_frame)?;
    keep_frame_in_dead_ends(vc, &mut framed);
    let (head_teardowns, tail_teardowns) = region_exits(vc, &framed)?;
    if head_teardowns.len() + tail_teardowns.len() > MAX_TEARDOWNS
        || !hot_exit_avoids(vc, save)
    {
        return None;
    }
    Some(ShrinkWrapPlan {
        slow_bb: save as MBlock,
        framed,
        head_teardowns,
        tail_teardowns,
    })
}

fn last_kind<'a>(vc: &'a VCode, block: &VBlock) -> &'a MKind {
    &vc.insts[block.end as usize - 1].kind
}

/// Marks every block that reads or writes the frame, makes a call, or may access a frame
/// object through a pointer.
fn blocks_needing_frame(vc: &VCode, alloc: &AllocOutput) -> Vec<bool> {
    let mut needs = Vec::with_capacity(vc.blocks.len());
    let mut takes_address = vec![false; vc.blocks.len()];
    for (b, block) in vc.blocks.iter().enumerate() {
        let mut uses_frame = false;
        for i in block.start..block.end {
            let vi = &vc.insts[i as usize];
            uses_frame |= vi.is_call || !runs_without_frame(&vi.kind);
            takes_address[b] |= matches!(vi.kind, MKind::FrameAddr { .. });
            for point in [InstPoint::use_pt(Inst(i)), InstPoint::def_pt(Inst(i))] {
                for placed in alloc.edits_at(point) {
                    match placed.edit {
                        Edit::Spill { .. } | Edit::Reload { .. } => uses_frame = true,
                        Edit::Remat { kind: RematKind::StackSlotAddr(_), .. } => {
                            takes_address[b] = true;
                        }
                        Edit::Move { .. } | Edit::Remat { .. } => {}
                    }
                }
            }
        }
        needs.push(uses_frame || takes_address[b]);
    }
    if takes_address.contains(&true) {
        mark_possible_frame_accesses(vc, &takes_address, &mut needs);
    }
    needs
}

/// Whether the code emitted for `kind` leaves `sp`, `x29` and `x30` alone.
fn runs_without_frame(kind: &MKind) -> bool {
    match kind {
        MKind::Real(inst) => !matches!(
            inst,
            A64Inst::B { .. }
                | A64Inst::Bl { .. }
                | A64Inst::Br { .. }
                | A64Inst::Blr { .. }
                | A64Inst::Ret { .. }
                | A64Inst::BCond { .. }
                | A64Inst::Cbz { .. }
                | A64Inst::Tbz { .. }
                | A64Inst::Svc { .. }
                | A64Inst::Hint { .. }
                | A64Inst::Msr { .. }
                | A64Inst::MsrImm { .. }
                | A64Inst::RawWord(_)
        ),
        MKind::Mem { base, .. } => matches!(base, MBase::Reg),
        MKind::Const { .. }
        | MKind::FConst { .. }
        | MKind::VConst { .. }
        | MKind::VecTbl2
        | MKind::VecLdStruct { .. }
        | MKind::VecStStruct { .. }
        | MKind::SymAddr { .. }
        | MKind::Args
        | MKind::Nop
        | MKind::Ret
        | MKind::TailCall { .. }
        | MKind::Jump { .. }
        | MKind::BrFlags { .. }
        | MKind::BrZero { .. }
        | MKind::BrBit { .. }
        | MKind::JumpTable(_)
        | MKind::SwitchChain(_)
        | MKind::Trap { .. }
        | MKind::Unreachable { .. } => true,
        _ => false,
    }
}

/// Marks blocks that access memory through an address that may point into the frame.
///
/// Before the first instruction that takes the address of a frame object runs, no value can
/// hold one. Afterwards only arguments, constants, symbol addresses and values computed from
/// those are known to point elsewhere; anything loaded or returned by a call is not.
fn mark_possible_frame_accesses(vc: &VCode, takes_address: &[bool], needs: &mut [bool]) {
    let exposed = reachable(vc, (0..vc.blocks.len()).filter(|&b| takes_address[b]), None);
    let mut may_point = vec![false; vc.classes.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for (b, block) in vc.blocks.iter().enumerate() {
            if !exposed[b] {
                continue;
            }
            for (k, phi) in block.phis.iter().enumerate() {
                if !may_point[phi.index()]
                    && block.phi_inputs.iter().any(|edge| may_point[edge[k].index()])
                {
                    may_point[phi.index()] = true;
                    changed = true;
                }
            }
            for i in block.start as usize..block.end as usize {
                if !may_yield_frame_address(vc, i, &may_point) {
                    continue;
                }
                for op in vc.inst_ops(i) {
                    if op.is_def()
                        && let Some(v) = op.vreg()
                        && !may_point[v.index()]
                    {
                        may_point[v.index()] = true;
                        changed = true;
                    }
                }
            }
        }
    }
    for (b, block) in vc.blocks.iter().enumerate() {
        if !exposed[b] || needs[b] {
            continue;
        }
        needs[b] = (block.start as usize..block.end as usize).any(|i| {
            match access(&vc.insts[i].kind) {
                Access::None => false,
                Access::At(addrs) => addrs.into_iter().flatten().any(|k| {
                    vc.inst_ops(i)
                        .get(k)
                        .and_then(Operand::vreg)
                        .is_none_or(|v| may_point[v.index()])
                }),
                Access::Unknown => true,
            }
        });
    }
}

/// Whether a value defined by instruction `i` may hold the address of a frame object.
fn may_yield_frame_address(vc: &VCode, i: usize, may_point: &[bool]) -> bool {
    match &vc.insts[i].kind {
        MKind::Args
        | MKind::Const { .. }
        | MKind::FConst { .. }
        | MKind::VConst { .. }
        | MKind::SymAddr { .. } => false,
        kind if is_dce_safe_kind(kind) && !matches!(kind, MKind::FrameAddr { .. }) => {
            vc.inst_ops(i).iter().any(|op| {
                op.is_use() && op.vreg().is_none_or(|v| may_point[v.index()])
            })
        }
        kind if matches!(access(kind), Access::None) => vc
            .inst_ops(i)
            .iter()
            .any(|op| op.is_use() && op.vreg().is_none_or(|v| may_point[v.index()])),
        _ => true,
    }
}

fn access(kind: &MKind) -> Access {
    match kind {
        MKind::Mem { load, base: MBase::Reg, zero, volatile: false, .. } => {
            Access::At([Some(usize::from(*load || !*zero)), None])
        }
        MKind::Real(inst) => real_access(inst),
        MKind::Const { .. }
        | MKind::FConst { .. }
        | MKind::VConst { .. }
        | MKind::VecTbl2
        | MKind::SymAddr { .. }
        | MKind::Args
        | MKind::Nop
        | MKind::Ret
        | MKind::TailCall { .. }
        | MKind::Jump { .. }
        | MKind::BrFlags { .. }
        | MKind::BrZero { .. }
        | MKind::BrBit { .. }
        | MKind::JumpTable(_)
        | MKind::SwitchChain(_)
        | MKind::Trap { .. }
        | MKind::Unreachable { .. } => Access::None,
        _ => Access::Unknown,
    }
}

fn real_access(inst: &A64Inst) -> Access {
    let base = |rn: Gpr| Access::At([Some(rn.index() as usize), None]);
    match *inst {
        A64Inst::LoadStore { rn, mode, .. } | A64Inst::LoadStoreFp { rn, mode, .. } => {
            match mode {
                AddrMode::Scaled(_) | AddrMode::Unscaled(_) => base(rn),
                AddrMode::Reg { rm, extend, shifted } => {
                    let whole_pointer =
                        !shifted && matches!(extend, RegExtend::Lsl | RegExtend::Sxtx);
                    Access::At([
                        Some(rn.index() as usize),
                        whole_pointer.then(|| rm.index() as usize),
                    ])
                }
                AddrMode::PreIndex(_) | AddrMode::PostIndex(_) => Access::Unknown,
            }
        }
        A64Inst::LoadStorePair { rn, mode: PairMode::Offset, .. }
        | A64Inst::LoadStorePairFp { rn, mode: PairMode::Offset, .. } => base(rn),
        A64Inst::AddSubImm { .. }
        | A64Inst::AddSubShifted { .. }
        | A64Inst::AddSubExtended { .. }
        | A64Inst::AddSubCarry { .. }
        | A64Inst::LogicalShifted { .. }
        | A64Inst::LogicalImm { .. }
        | A64Inst::CondCompare { .. }
        | A64Inst::FpCmp { .. }
        | A64Inst::Prfm { .. } => Access::None,
        _ if is_dce_safe_kind(&MKind::Real(*inst)) => Access::None,
        _ => Access::Unknown,
    }
}

/// Blocks reachable from `from`, including those blocks, along paths that avoid `avoid`.
fn reachable(
    vc: &VCode,
    from: impl Iterator<Item = usize>,
    avoid: Option<usize>,
) -> Vec<bool> {
    let mut seen = vec![false; vc.blocks.len()];
    let mut work: Vec<usize> = from.collect();
    while let Some(b) = work.pop() {
        if Some(b) == avoid || std::mem::replace(&mut seen[b], true) {
            continue;
        }
        work.extend(vc.blocks[b].succs.iter().map(|s| s.index()));
    }
    seen
}

/// Immediate dominator of every block (the entry is its own), or `None` when some block is
/// unreachable.
fn immediate_dominators(vc: &VCode) -> Option<(Vec<u32>, Vec<u32>)> {
    let n = vc.blocks.len();
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some((b, next)) = stack.last_mut() {
        if let Some(s) = vc.blocks[*b].succs.get(*next) {
            *next += 1;
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push((s.index(), 0));
            }
        } else {
            order.push(*b);
            stack.pop();
        }
    }
    if order.len() != n {
        return None;
    }
    order.reverse();
    let mut rank = vec![0u32; n];
    for (r, &b) in order.iter().enumerate() {
        rank[b] = r as u32;
    }
    let mut idom = vec![UNREACHED; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let new = vc.blocks[b]
                .preds
                .iter()
                .map(|p| p.0)
                .filter(|&p| idom[p as usize] != UNREACHED)
                .reduce(|x, y| common_dominator(&idom, &rank, x, y))?;
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    Some((idom, rank))
}

fn common_dominator(idom: &[u32], rank: &[u32], mut a: u32, mut b: u32) -> u32 {
    while a != b {
        while rank[a as usize] > rank[b as usize] {
            a = idom[a as usize];
        }
        while rank[b as usize] > rank[a as usize] {
            b = idom[b as usize];
        }
    }
    a
}

/// The nearest block that dominates every block needing the frame and lies in no loop.
fn save_block(vc: &VCode, needs_frame: &[bool]) -> Option<usize> {
    let (idom, rank) = immediate_dominators(vc)?;
    let mut save = (0..needs_frame.len() as u32)
        .filter(|&b| needs_frame[b as usize])
        .reduce(|a, b| common_dominator(&idom, &rank, a, b))? as usize;
    while save != 0 {
        let after = vc.blocks[save].succs.iter().map(|s| s.index());
        if !reachable(vc, after, None)[save] {
            return Some(save);
        }
        save = idom[save] as usize;
    }
    None
}

/// Blocks on a path from `save` to a block needing the frame.
///
/// Unwind tables describe the frame in address order, so the prologue must come first.
fn framed_region(vc: &VCode, save: usize, needs_frame: &[bool]) -> Option<Vec<bool>> {
    let from_save = reachable(vc, std::iter::once(save), None);
    let mut framed = vec![false; vc.blocks.len()];
    let mut work: Vec<usize> = (0..needs_frame.len()).filter(|&b| needs_frame[b]).collect();
    while let Some(b) = work.pop() {
        if !from_save[b] || std::mem::replace(&mut framed[b], true) {
            continue;
        }
        work.extend(vc.blocks[b].preds.iter().map(|p| p.index()));
    }
    let single_entry = (0..framed.len()).filter(|&b| framed[b]).all(|b| {
        b >= save && vc.blocks[b].preds.iter().all(|p| framed[p.index()] == (b != save))
    });
    (single_entry && framed[save]).then_some(framed)
}

/// Keeps the frame up in trapping blocks entered only from the region.
fn keep_frame_in_dead_ends(vc: &VCode, framed: &mut [bool]) {
    let save = framed.iter().position(|&f| f).unwrap_or(framed.len());
    for (b, block) in vc.blocks.iter().enumerate().skip(save) {
        if !framed[b]
            && matches!(last_kind(vc, block), MKind::Trap { .. } | MKind::Unreachable { .. })
            && block.preds.iter().all(|p| framed[p.index()])
        {
            framed[b] = true;
        }
    }
}

/// Where to tear the frame down on edges leaving the region: at the head of a block entered
/// only from the region, or before the jump that ends a region block. `None` when an edge
/// allows neither.
fn region_exits(vc: &VCode, framed: &[bool]) -> Option<(Vec<MBlock>, Vec<MBlock>)> {
    let mut heads = Vec::new();
    let mut tails = Vec::new();
    for (b, block) in vc.blocks.iter().enumerate() {
        if !framed[b] {
            if block.preds.iter().any(|p| framed[p.index()])
                && block.preds.iter().all(|p| framed[p.index()])
            {
                heads.push(b as MBlock);
            }
            continue;
        }
        for s in &block.succs {
            let target = &vc.blocks[s.index()];
            if framed[s.index()] || target.preds.iter().all(|p| framed[p.index()]) {
                continue;
            }
            if !matches!(last_kind(vc, block), MKind::Jump { .. }) {
                return None;
            }
            tails.push(b as MBlock);
        }
    }
    Some((heads, tails))
}

/// Whether some returning path that is not cold runs without entering `save`.
fn hot_exit_avoids(vc: &VCode, save: usize) -> bool {
    let without_save = reachable(vc, std::iter::once(0), Some(save));
    vc.blocks.iter().zip(without_save).any(|(block, reached)| {
        reached
            && !block.cold
            && matches!(last_kind(vc, block), MKind::Ret | MKind::TailCall { .. })
    })
}

#[cfg(test)]
#[path = "region_tests.rs"]
mod tests;
