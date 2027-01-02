//! VCode loop-invariant 64-bit immediate (`movabs`) hoisting for x86-64.
//!
//! Granlund–Montgomery magic division/remainder lowering materializes 64-bit `movabs`
//! multipliers (`MKind::MovImm { size: B64, imm }` where `imm` does not fit in `u32` or
//! sign-extended `i32`) inside loop bodies. Because each such `VReg` carries
//! `RematKind::ConstInt(imm)`, hoisting and deduplicating it into entry `Block(0)` lets
//! `wz-regalloc` keep the multiplier in a free GPR across the entire loop when register
//! pressure permits, while still rematerializing cleanly without spilling under high pressure.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_regalloc::{Constraint, Operand, RematKind, VReg};

use crate::enc::regs::GprSize;
use crate::vcode::{MInst, MKind, VCode};

/// Maximum number of distinct 64-bit `movabs` immediates hoisted per function.
const MAX_HOISTED_MOVABS: usize = 6;

#[inline]
fn is_movabs_imm64(size: GprSize, imm: u64) -> bool {
    size == GprSize::B64 && imm > u64::from(u32::MAX) && i32::try_from(imm as i64).is_err()
}

/// Propagates `RematKind` through single-def `MKind::Copy` instructions and identical-remat
/// `Phi` nodes so copied constants/slot-addresses/global-addresses rematerialize instead of
/// occupying stack spill slots under register pressure.
pub(crate) fn propagate_copy_remat(vcode: &mut VCode) {
    let n_vregs = vcode.classes.len();
    if n_vregs == 0 || !vcode.remat.iter().any(Option::is_some) {
        return;
    }
    let mut def_counts = vec![0u32; n_vregs];
    for blk in &vcode.blocks {
        for &p in &blk.phis {
            if let Some(c) = def_counts.get_mut(p.index()) {
                *c = c.saturating_add(1);
            }
        }
        for idx in blk.start..blk.end {
            let inst = &vcode.insts[idx as usize];
            let s = inst.ops_start as usize;
            let e = s + inst.ops_len as usize;
            for op in &vcode.ops[s..e] {
                if let Some(v) = op.vreg()
                    && op.is_def()
                    && let Some(c) = def_counts.get_mut(v.index())
                {
                    *c = c.saturating_add(1);
                }
            }
        }
    }
    for _ in 0..2 {
        let mut changed = false;
        for inst in &vcode.insts {
            if matches!(inst.kind, MKind::Copy)
                && let Some((dst, src)) = inst.is_move
                && def_counts.get(dst.index()).copied().unwrap_or(0) == 1
                && vcode.remat[dst.index()].is_none()
                && vcode.classes[dst.index()] == vcode.classes[src.index()]
                && let Some(rk) = vcode.remat[src.index()]
            {
                vcode.remat[dst.index()] = Some(rk);
                changed = true;
            }
        }
        for blk in &vcode.blocks {
            if blk.phi_inputs.is_empty() {
                continue;
            }
            for (pi, &phi_v) in blk.phis.iter().enumerate() {
                if def_counts.get(phi_v.index()).copied().unwrap_or(0) != 1
                    || vcode.remat[phi_v.index()].is_some()
                {
                    continue;
                }
                let mut common: Option<RematKind> = None;
                let mut all_match = true;
                for pred_ins in &blk.phi_inputs {
                    let Some(&in_v) = pred_ins.get(pi) else {
                        all_match = false;
                        break;
                    };
                    if in_v == phi_v {
                        continue;
                    }
                    let Some(rk) = vcode.remat.get(in_v.index()).copied().flatten() else {
                        all_match = false;
                        break;
                    };
                    if vcode.classes[in_v.index()] != vcode.classes[phi_v.index()] {
                        all_match = false;
                        break;
                    }
                    match common {
                        None => common = Some(rk),
                        Some(prev) if prev == rk => {}
                        Some(_) => {
                            all_match = false;
                            break;
                        }
                    }
                }
                if all_match && let Some(rk) = common {
                    vcode.remat[phi_v.index()] = Some(rk);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Finds the deepest `loop_depth == 0` non-cold block that strictly dominates every
/// `loop_depth > 0` block in `vcode` by walking from `Block(0)` down single-predecessor
/// edges, stepping past early-exit `Jcc` branches whose other arm cannot reach any loop.
fn find_movabs_hoist_block(vcode: &VCode) -> Option<usize> {
    let nb = vcode.blocks.len();
    // Reverse BFS from all `loop_depth > 0` blocks to mark every block that can reach a loop.
    let mut can_reach_loop = vec![false; nb];
    let mut stack: Vec<usize> = Vec::new();
    for bi in 0..nb {
        if vcode.blocks[bi].loop_depth > 0 {
            can_reach_loop[bi] = true;
            stack.push(bi);
        }
    }
    if stack.is_empty() {
        return None;
    }
    while let Some(b) = stack.pop() {
        for &p in &vcode.blocks[b].preds {
            let pi = p.index();
            if pi < nb && !can_reach_loop[pi] {
                can_reach_loop[pi] = true;
                stack.push(pi);
            }
        }
    }
    let mut cur = 0usize;
    let mut visited = vec![false; nb];
    visited[0] = true;
    loop {
        let blk = &vcode.blocks[cur];
        if blk.end <= blk.start {
            break;
        }
        let term = &vcode.insts[(blk.end - 1) as usize];
        let next = match term.kind {
            MKind::Jmp { target } => Some(target as usize),
            MKind::Jcc { taken, not_taken, .. } => {
                let (t, nt) = (taken as usize, not_taken as usize);
                let rt = t < nb && can_reach_loop[t];
                let rnt = nt < nb && can_reach_loop[nt];
                match (rt, rnt) {
                    (true, false) => Some(t),
                    (false, true) => Some(nt),
                    _ => None,
                }
            }
            _ => None,
        };
        let Some(n) = next else {
            break;
        };
        if n >= nb
            || visited[n]
            || vcode.blocks[n].loop_depth != 0
            || vcode.blocks[n].cold
            || vcode.blocks[n].preds.len() != 1
            || vcode.blocks[n].preds[0].index() != cur
        {
            break;
        }
        let n_end = vcode.blocks[n].end;
        let n_start = vcode.blocks[n].start;
        if n_end <= n_start || vcode.insts[(n_end - 1) as usize].is_call {
            break;
        }
        visited[n] = true;
        cur = n;
    }
    let cblk = &vcode.blocks[cur];
    if cblk.end <= cblk.start || vcode.insts[(cblk.end - 1) as usize].is_call {
        return None;
    }
    Some(cur)
}

/// Hoists and deduplicates rematerializable 64-bit `MKind::MovImm` instructions from hot
/// loop blocks (`loop_depth > 0 && !cold`) into the deepest dominating preheader block
/// (skipping early-exit fast paths) right before its terminator.
pub(crate) fn hoist_loop_movabs(vcode: &mut VCode) {
    if vcode.blocks.len() < 2 {
        return;
    }
    let Some(hoist_bi) = find_movabs_hoist_block(vcode) else {
        return;
    };

    // Count definitions per VReg so we only hoist strict single-def SSA constants.
    let mut def_counts = vec![0u32; vcode.classes.len()];
    for blk in &vcode.blocks {
        for &p in &blk.phis {
            if let Some(c) = def_counts.get_mut(p.index()) {
                *c = c.saturating_add(1);
            }
        }
        for idx in blk.start..blk.end {
            let inst = &vcode.insts[idx as usize];
            let s = inst.ops_start as usize;
            let e = s + inst.ops_len as usize;
            for op in &vcode.ops[s..e] {
                if let Some(v) = op.vreg()
                    && op.is_def()
                    && let Some(c) = def_counts.get_mut(v.index())
                {
                    *c = c.saturating_add(1);
                }
            }
        }
    }

    // Identify hoistable 64-bit `MovImm` instructions in hot loop blocks.
    let mut imm_to_vreg: FxHashMap<u64, VReg> = FxHashMap::default();
    let mut hoisted_list: Vec<(u64, VReg)> = Vec::new();
    let mut remap: FxHashMap<VReg, VReg> = FxHashMap::default();
    let mut drop_insts: FxHashSet<u32> = FxHashSet::default();

    for bi in 1..vcode.blocks.len() {
        let blk = &vcode.blocks[bi];
        if blk.loop_depth == 0 || blk.cold {
            continue;
        }
        for idx in blk.start..blk.end {
            let inst = &vcode.insts[idx as usize];
            let MKind::MovImm { size, imm } = inst.kind else {
                continue;
            };
            if !is_movabs_imm64(size, imm) || inst.ops_len != 1 {
                continue;
            }
            let op = vcode.ops[inst.ops_start as usize];
            let Operand::Def(v, Constraint::AnyReg) = op else {
                continue;
            };
            if def_counts.get(v.index()).copied().unwrap_or(0) != 1
                || vcode.remat.get(v.index()).copied().flatten() != Some(RematKind::ConstInt(imm))
            {
                continue;
            }
            if let Some(&existing) = imm_to_vreg.get(&imm) {
                remap.insert(v, existing);
                drop_insts.insert(idx);
            } else if hoisted_list.len() < MAX_HOISTED_MOVABS {
                imm_to_vreg.insert(imm, v);
                hoisted_list.push((imm, v));
                drop_insts.insert(idx);
            }
        }
    }

    if hoisted_list.is_empty() {
        return;
    }

    // Rewrite uses of deduplicated VRegs across ops, phi inputs, moves, and lea_remat.
    if !remap.is_empty() {
        let map_v = |v: VReg| remap.get(&v).copied().unwrap_or(v);
        for op in &mut vcode.ops {
            match op {
                Operand::Use(v, _)
                | Operand::Def(v, _)
                | Operand::EarlyClobber(v, _) => *v = map_v(*v),
                Operand::CallClobberSet(_) => {}
            }
        }
        for inst in &mut vcode.insts {
            if let Some((dst, src)) = inst.is_move {
                inst.is_move = Some((map_v(dst), map_v(src)));
            }
        }
        for blk in &mut vcode.blocks {
            for inputs in &mut blk.phi_inputs {
                for v in inputs {
                    *v = map_v(*v);
                }
            }
        }
        for desc in vcode.lea_remat.iter_mut().flatten() {
            desc.index = map_v(desc.index);
            if let Some(b) = desc.base {
                desc.base = Some(map_v(b));
            }
        }
    }

    // Rebuild `vcode.insts` and block `[start, end)` spans, inserting hoisted `MovImm`s
    // in `Block(0)` before its terminator (and before any immediately preceding flag-setting
    // compare or `FixedUses` so `Cmp+Jcc` macro-fusion and terminator constraints stay intact),
    // and remapping EH invoke instruction indices (`seh_invoke_states` / `itanium_invokes`).
    let old_insts = std::mem::take(&mut vcode.insts);
    let mut old_to_new = vec![0u32; old_insts.len()];
    let mut new_insts = Vec::with_capacity(old_insts.len());
    for bi in 0..vcode.blocks.len() {
        let old_start = vcode.blocks[bi].start;
        let old_end = vcode.blocks[bi].end;
        let new_start = new_insts.len() as u32;
        if bi == hoist_bi {
            let mut insert_at = old_end - 1;
            while insert_at > old_start
                && matches!(
                    old_insts[(insert_at - 1) as usize].kind,
                    MKind::FixedUses
                        | MKind::Cmp { .. }
                        | MKind::Test { .. }
                        | MKind::Bt { .. }
                        | MKind::VecTestZero { .. }
                        | MKind::Ucomi { .. }
                        | MKind::UcomiMem { .. }
                )
            {
                insert_at -= 1;
            }
            for idx in old_start..insert_at {
                old_to_new[idx as usize] = new_insts.len() as u32;
                new_insts.push(old_insts[idx as usize].clone());
            }
            for &(imm, v) in &hoisted_list {
                let ops_start = vcode.ops.len() as u32;
                vcode.ops.push(Operand::Def(v, Constraint::AnyReg));
                new_insts.push(MInst {
                    kind: MKind::MovImm {
                        size: GprSize::B64,
                        imm,
                    },
                    ops_start,
                    ops_len: 1,
                    is_call: false,
                    is_move: None,
                    ir_inst: None,
                });
            }
            for idx in insert_at..old_end {
                old_to_new[idx as usize] = new_insts.len() as u32;
                new_insts.push(old_insts[idx as usize].clone());
            }
        } else {
            for idx in old_start..old_end {
                if !drop_insts.contains(&idx) {
                    old_to_new[idx as usize] = new_insts.len() as u32;
                    new_insts.push(old_insts[idx as usize].clone());
                }
            }
        }
        vcode.blocks[bi].start = new_start;
        vcode.blocks[bi].end = new_insts.len() as u32;
    }
    for (inst_id, _) in &mut vcode.seh_invoke_states {
        inst_id.0 = old_to_new[inst_id.0 as usize];
    }
    for (inst_id, _, _) in &mut vcode.itanium_invokes {
        inst_id.0 = old_to_new[inst_id.0 as usize];
    }
    vcode.insts = new_insts;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::AbiKind;
    use crate::enc::regs::Gpr;
    use crate::regs::{env_for_func, preg_gpr};
    use wz_regalloc::{AllocOutput, RegClass, RegallocOptions, allocate_into};
    use wz_target::{CallingConv, X86_64Features};

    #[test]
    fn hoists_and_dedups_loop_movabs_with_valid_regalloc() {
        let mut vc = VCode::new();
        let x = vc.new_vreg(RegClass::Gpr64);
        let km = vc.new_vreg(RegClass::Gpr64);
        let lo = vc.new_vreg(RegClass::Gpr64);
        let hi = vc.new_vreg(RegClass::Gpr64);
        let magic: u64 = 0x8970_5F31_12A2_8FE5;

        let b0 = vc.begin_block(0);
        vc.push_inst(
            MKind::MovImm { size: GprSize::B64, imm: 42 },
            &[Operand::Def(x, Constraint::AnyReg)],
        );
        vc.push_inst(MKind::Jmp { target: 1 }, &[]);
        vc.end_block(b0, &[1]);

        let b1 = vc.begin_block(1);
        vc.push_inst(
            MKind::MovImm { size: GprSize::B64, imm: magic },
            &[Operand::Def(km, Constraint::AnyReg)],
        );
        vc.set_remat(km, RematKind::ConstInt(magic));
        vc.push_inst(
            MKind::ImulWide { signed: true, size: GprSize::B64 },
            &[
                Operand::Use(x, Constraint::Fixed(preg_gpr(Gpr::Rax))),
                Operand::Use(km, Constraint::AnyReg),
                Operand::Def(lo, Constraint::Fixed(preg_gpr(Gpr::Rax))),
                Operand::Def(hi, Constraint::Fixed(preg_gpr(Gpr::Rdx))),
            ],
        );
        vc.push_inst(
            MKind::Cmp { size: GprSize::B64, imm: Some(0) },
            &[Operand::Use(hi, Constraint::AnyReg)],
        );
        vc.push_inst(
            MKind::Jcc { cc: crate::enc::Cc::Ne, taken: 2, not_taken: 3 },
            &[],
        );
        vc.end_block(b1, &[2, 3]);

        let b_latch = vc.begin_block(1);
        vc.push_inst(MKind::Jmp { target: b1 }, &[]);
        vc.end_block(b_latch, &[b1]);

        let b2 = vc.begin_block(0);
        vc.push_inst(MKind::FixedUses, &[Operand::Use(hi, Constraint::Fixed(preg_gpr(Gpr::Rax)))]);
        vc.push_inst(MKind::Ret, &[]);
        vc.end_block(b2, &[]);
        vc.finalize_preds();

        hoist_loop_movabs(&mut vc);

        // `magic` must now live in `b0`, not `b1`.
        let b0_has_magic = (vc.blocks[0].start..vc.blocks[0].end)
            .any(|i| matches!(vc.insts[i as usize].kind, MKind::MovImm { imm, .. } if imm == magic));
        let b1_has_magic = (vc.blocks[1].start..vc.blocks[1].end)
            .any(|i| matches!(vc.insts[i as usize].kind, MKind::MovImm { imm, .. } if imm == magic));
        assert!(b0_has_magic, "expected 64-bit magic MovImm hoisted to Block(0)");
        assert!(!b1_has_magic, "expected magic MovImm removed from loop Block(1)");

        let env = env_for_func(AbiKind::Win64, CallingConv::C, X86_64Features::default(), false);
        let opts = RegallocOptions { verify: true, ..RegallocOptions::default() };
        let mut out = AllocOutput::default();
        allocate_into(&vc, &env, &opts, &mut out)
            .expect("hoisted VCode must pass wz-regalloc verifier");
    }

    #[test]
    fn hoists_movabs_past_early_exit_branch_into_loop_preheader() {
        let mut vc = VCode::new();
        let len = vc.new_vreg(RegClass::Gpr64);
        let km = vc.new_vreg(RegClass::Gpr64);
        let magic: u64 = 0x0000_0001_4A7F_E880;

        // b0: if len < 256 goto b_early else b_pre
        let b0 = vc.begin_block(0);
        vc.push_inst(
            MKind::MovImm { size: GprSize::B64, imm: 10 },
            &[Operand::Def(len, Constraint::AnyReg)],
        );
        vc.push_inst(
            MKind::Cmp { size: GprSize::B64, imm: Some(256) },
            &[Operand::Use(len, Constraint::AnyReg)],
        );
        vc.push_inst(
            MKind::Jcc { cc: crate::enc::Cc::B, taken: 1, not_taken: 2 },
            &[],
        );
        vc.end_block(b0, &[1, 2]);

        // b1: early exit (cannot reach loop)
        let b1 = vc.begin_block(0);
        vc.push_inst(MKind::Ret, &[]);
        vc.end_block(b1, &[]);

        // b2: preheader (strictly dominates loop b3)
        let b2 = vc.begin_block(0);
        vc.push_inst(MKind::Jmp { target: 3 }, &[]);
        vc.end_block(b2, &[3]);

        // b3: hot loop using 64-bit magic movabs
        let b3 = vc.begin_block(1);
        vc.push_inst(
            MKind::MovImm { size: GprSize::B64, imm: magic },
            &[Operand::Def(km, Constraint::AnyReg)],
        );
        vc.set_remat(km, RematKind::ConstInt(magic));
        vc.push_inst(
            MKind::Cmp { size: GprSize::B64, imm: Some(0) },
            &[Operand::Use(km, Constraint::AnyReg)],
        );
        vc.push_inst(
            MKind::Jcc { cc: crate::enc::Cc::Ne, taken: 3, not_taken: 1 },
            &[],
        );
        vc.end_block(b3, &[3, 1]);
        vc.finalize_preds();

        hoist_loop_movabs(&mut vc);

        let has_magic = |bi: usize| {
            (vc.blocks[bi].start..vc.blocks[bi].end)
                .any(|i| matches!(vc.insts[i as usize].kind, MKind::MovImm { imm, .. } if imm == magic))
        };
        assert!(!has_magic(0), "early-exit entry block must not execute loop movabs");
        assert!(has_magic(2), "loop movabs must hoist into preheader b2");
        assert!(!has_magic(3), "loop movabs must be removed from loop b3");
    }
}
