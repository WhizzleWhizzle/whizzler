//! Expose frameless exits before allocation. Otherwise a payload used across
//! a call can force a callee-saved register definition into the guard itself.

use wz_regalloc::{Block, Constraint, Operand, RegClass, VReg};

use crate::enc::{A64Inst, Gpr, LogicImmOp, Size};
use crate::isel::Lowered;
use crate::regs::is_callee_saved;
use crate::vcode::{MBase, MKind, MemOp, VCode, VInst};

fn plain_load(kind: &MKind) -> bool {
    matches!(
        kind,
        MKind::Mem {
            load: true,
            op: MemOp::Int(_),
            base: MBase::Reg,
            volatile: false,
            zero: false,
            ..
        }
    )
}

fn bare_terminator(vc: &VCode, b: usize) -> bool {
    let block = &vc.blocks[b];
    block.end == block.start + 1
        && block.phis.is_empty()
        && vc.insts[block.start as usize].ops_len == 0
}

// Return (fast, work). The work block must immediately follow the guard
// or its single-instruction exit, both for rotation and for linear CFI.
fn guard(l: &Lowered) -> Option<(usize, usize)> {
    let vc = &l.vcode;
    let entry = vc.blocks.first()?;
    if !l.has_calls
        || l.has_inline_asm
        || l.force_fp
        || l.is_naked
        || !l.landing_pads.is_empty()
        || entry.end < 3
        || !matches!(vc.insts[0].kind, MKind::Args)
        || !plain_load(&vc.insts[1].kind)
    {
        return None;
    }
    let branch = entry.end as usize - 1;
    if !matches!(
        vc.insts[branch].kind,
        MKind::BrBit { .. } | MKind::BrZero { .. }
    ) {
        return None;
    }
    let [Operand::Def(flag, _), _] = vc.inst_ops(1) else {
        return None;
    };
    if !matches!(vc.inst_ops(branch), [Operand::Use(v, _)] if v == flag) {
        return None;
    }
    let &[a, b] = entry.succs.as_slice() else {
        return None;
    };
    if a == b {
        return None;
    }
    for (fast, work) in [(a.index(), b.index()), (b.index(), a.index())] {
        let f = &vc.blocks[fast];
        let w = &vc.blocks[work];
        if (work == 1 || (fast == 1 && work == 2))
            && !f.cold
            && f.preds == [Block(0)]
            && bare_terminator(vc, fast)
            && w.preds == [Block(0)]
            && w.phis.is_empty()
            && w.loop_depth == 0
            && matches!(
                vc.insts[f.start as usize].kind,
                MKind::Ret | MKind::Jump { .. }
            )
        {
            return Some((fast, work));
        }
    }
    None
}

pub(super) fn short_guard(l: &Lowered) -> bool {
    l.vcode.blocks.first().is_some_and(|b| b.end == 3) && guard(l).is_some()
}

pub(crate) fn prepare(l: &mut Lowered) {
    if let Some((fast, work)) = guard(l) {
        prepare_short_guard(l, fast, work);
    }
    split_entry_live_for_shrink_wrap(l);
}

fn prepare_short_guard(l: &mut Lowered, fast: usize, work: usize) {
    let vc = &mut l.vcode;
    let branch = vc.blocks[0].end as usize - 1;
    if branch == 2 {
        return;
    }
    // SSA: the branch reads the first load, and the exit has no uses.
    // Keep the suffix in order, crossing only the branch. In particular
    // don't sink volatile loads, atomics, stores or flag-setting operations.
    for i in 2..branch {
        let inst = &vc.insts[i];
        if inst.is_call
            || !(plain_load(&inst.kind)
                || matches!(
                    inst.kind,
                    MKind::Real(A64Inst::LogicalImm {
                        op: LogicImmOp::And,
                        ..
                    })
                ))
            || !matches!(
                vc.inst_ops(i),
                [
                    Operand::Def(_, Constraint::AnyReg),
                    Operand::Use(_, Constraint::AnyReg)
                ]
            )
        {
            return;
        }
    }

    // A split edge to a shared void return needs its own unframed RET.
    // Preserve the allocator's earlier-predecessor invariant at the join.
    let exit = vc.blocks[fast].start as usize;
    if let MKind::Jump { target } = vc.insts[exit].kind {
        let join = target as usize;
        let dst = &vc.blocks[join];
        if !bare_terminator(vc, join)
            || !matches!(vc.insts[dst.start as usize].kind, MKind::Ret)
            || !dst
                .preds
                .iter()
                .any(|p| p.index() != fast && p.index() < join)
        {
            return;
        }
        let Some(pos) = dst.preds.iter().position(|p| p.index() == fast) else {
            return;
        };
        vc.blocks[join].preds.remove(pos);
        vc.blocks[join].phi_inputs.remove(pos);
        vc.blocks[fast].succs.clear();
        vc.insts[exit].kind = MKind::Ret;
    }

    let moved = (branch - 2) as u32;
    let end = vc.blocks[work].start as usize;
    vc.insts[2..end].rotate_left(moved as usize);
    vc.blocks[0].end -= moved;
    if fast == 1 {
        vc.blocks[fast].start -= moved;
        vc.blocks[fast].end -= moved;
    }
    vc.blocks[work].start -= moved;
}

fn block_clean_for_pre_regalloc_sw(vc: &VCode, b: usize) -> bool {
    let blk = &vc.blocks[b];
    if !blk.phis.is_empty() {
        return false;
    }
    for i in blk.start..blk.end {
        let vi = &vc.insts[i as usize];
        if vi.is_call {
            return false;
        }
        match vi.kind {
            MKind::InlineAsm(_)
            | MKind::InlineAsmBr(_)
            | MKind::Sve(_)
            | MKind::TailCall { .. }
            | MKind::FrameAddr { .. }
            | MKind::Mem {
                base: MBase::Frame(_) | MBase::OutArg | MBase::InArg,
                ..
            } => return false,
            _ => {}
        }
        for op in vc.inst_ops(i as usize) {
            if let Some(Constraint::Fixed(p)) = op.constraint()
                && is_callee_saved(p)
            {
                return false;
            }
        }
    }
    true
}

/// Splits GPR64 vregs defined in entry block `0` and live into `work` (e.g. `x0` in
/// `bytes::shared_v_drop` / `Arc::drop` / `MutexGuard::drop`) via a non-coalescable
/// `MovReg` at the start of `work`. This keeps block `0` free of callee-saved copies
/// so `FrameLayout::compute` can shrink-wrap the fast path into frameless code.
fn split_entry_live_for_shrink_wrap(l: &mut Lowered) {
    if !l.has_calls
        || l.has_inline_asm
        || l.force_fp
        || l.is_naked
        || !l.landing_pads.is_empty()
    {
        return;
    }
    let vc = &mut l.vcode;
    if !vc.seh_invoke_states.is_empty() || vc.blocks.len() < 3 {
        return;
    }
    if vc.blocks[0].start != 0
        || vc.blocks.last().map_or(0, |b| b.end as usize) != vc.insts.len()
        || !vc.blocks.windows(2).all(|w| w[0].end == w[1].start)
    {
        return;
    }
    let entry = &vc.blocks[0];
    let &[a, b] = entry.succs.as_slice() else {
        return;
    };
    if a == b || !block_clean_for_pre_regalloc_sw(vc, 0) {
        return;
    }
    let mut found: Option<(usize, usize)> = None;
    for (fast, work) in [(a.index(), b.index()), (b.index(), a.index())] {
        if !(work == 1 || (fast == 1 && work == 2)) {
            continue;
        }
        let f = &vc.blocks[fast];
        let w = &vc.blocks[work];
        if f.cold
            || f.preds != [Block(0)]
            || !f.succs.is_empty()
            || f.end <= f.start
            || !matches!(vc.insts[f.end as usize - 1].kind, MKind::Ret)
            || w.preds != [Block(0)]
            || !w.phis.is_empty()
            || w.loop_depth != 0
        {
            continue;
        }
        if !block_clean_for_pre_regalloc_sw(vc, fast) {
            continue;
        }
        found = Some((fast, work));
        break;
    }
    let Some((fast, work)) = found else {
        return;
    };

    // Collect non-remat GPR64 vregs defined in block `0`.
    let mut entry_defs: Vec<VReg> = Vec::new();
    for i in vc.blocks[0].start..vc.blocks[0].end {
        for &op in vc.inst_ops(i as usize) {
            if op.is_def()
                && let Some(v) = op.vreg()
                && vc.classes.get(v.index()) == Some(&RegClass::Gpr64)
                && vc.remat.get(v.index()).copied().flatten().is_none()
                && !entry_defs.contains(&v)
            {
                entry_defs.push(v);
            }
        }
    }
    if entry_defs.is_empty() {
        return;
    }

    // Filter to those actually used in `b != 0 && b != fast` (which `work` strictly dominates).
    let mut live_in_work: Vec<VReg> = Vec::new();
    for b_idx in 1..vc.blocks.len() {
        if b_idx == fast {
            continue;
        }
        let blk = &vc.blocks[b_idx];
        for i in blk.start..blk.end {
            for &op in vc.inst_ops(i as usize) {
                if let Operand::Use(v, _) = op
                    && entry_defs.contains(&v)
                    && !live_in_work.contains(&v)
                {
                    live_in_work.push(v);
                }
            }
        }
        for edge in &blk.phi_inputs {
            for &v in edge {
                if entry_defs.contains(&v) && !live_in_work.contains(&v) {
                    live_in_work.push(v);
                }
            }
        }
    }
    if live_in_work.is_empty() || live_in_work.len() > 6 {
        return;
    }

    let mut remap: Vec<(VReg, VReg)> = Vec::with_capacity(live_in_work.len());
    let mut copies: Vec<VInst> = Vec::with_capacity(live_in_work.len());
    for v in live_in_work {
        let v_work = vc.new_vreg(RegClass::Gpr64);
        let ops_start = vc.ops.len() as u32;
        vc.ops.push(Operand::Def(v_work, Constraint::AnyReg));
        vc.ops.push(Operand::Use(v, Constraint::AnyReg));
        copies.push(VInst {
            kind: MKind::Real(A64Inst::mov(Size::X, Gpr::new(0), Gpr::new(1))),
            ops_start,
            ops_len: 2,
            is_call: false,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: None,
        });
        remap.push((v, v_work));
    }

    let lookup = |v: VReg| -> Option<VReg> {
        remap.iter().find_map(|&(old, new_v)| (old == v).then_some(new_v))
    };
    for b_idx in 1..vc.blocks.len() {
        if b_idx == fast {
            continue;
        }
        let start = vc.blocks[b_idx].start as usize;
        let end = vc.blocks[b_idx].end as usize;
        for i in start..end {
            let os = vc.insts[i].ops_start as usize;
            let ol = vc.insts[i].ops_len as usize;
            for op in &mut vc.ops[os..os + ol] {
                if let Operand::Use(v, c) = *op
                    && let Some(nv) = lookup(v)
                {
                    *op = Operand::Use(nv, c);
                }
            }
        }
        for edge in &mut vc.blocks[b_idx].phi_inputs {
            for v in edge {
                if let Some(nv) = lookup(*v) {
                    *v = nv;
                }
            }
        }
    }

    let k = copies.len() as u32;
    let insert_at = vc.blocks[work].start as usize;
    vc.insts.splice(insert_at..insert_at, copies);
    vc.blocks[work].end += k;
    for blk in &mut vc.blocks[work + 1..] {
        blk.start += k;
        blk.end += k;
    }
}

#[cfg(test)]
mod tests {
    use crate::enc::SymRef;
    use crate::{CompiledFunction, ModuleCtx, compile_module_with_opt};
    use wz_ir::{FunctionBuilder, InstFlags, Module, Opcode, Signature, TypeId};
    use wz_obj::{CfiOp, UnwindRecord};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    fn compile(flags: InstFlags, return_payload: bool) -> (Vec<u32>, UnwindRecord) {
        let mut m = Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let callee = m.declare_extern_func(
            "destination",
            Signature::new(vec![], vec![TypeId::PTR], CallingConv::C),
        );
        let returns = if return_payload {
            vec![TypeId::I8]
        } else {
            vec![]
        };
        let sig = Signature::new(vec![TypeId::PTR], returns, CallingConv::C);
        let id = m.define_function("guard", sig, None);
        let mut fb = FunctionBuilder::new(m.defined_func_mut(id).unwrap());
        let entry = fb.create_block();
        let work = fb.create_block();
        let fast = fb.create_block();
        let done = fb.create_block();
        fb.switch_to_block(entry);
        let src = fb.param(0);
        let one = fb.const_int(TypeId::I64, 1);
        let raw = fb.load(src, TypeId::I8, 1);
        let next = fb.ptr_offset(src, one);
        let byte = fb.load_with_flags(next, TypeId::I8, 1, flags);
        let mask = fb.const_int(TypeId::I8, 1);
        let tag = fb.binop(Opcode::And, InstFlags::NONE, raw, mask);
        let cond = fb.cast(Opcode::Trunc, raw, TypeId::I1);
        fb.branch(cond, work, fast);
        fb.switch_to_block(work);
        let dst = fb.call(callee, &[], TypeId::PTR, None, None).unwrap();
        fb.store(dst, tag, 1);
        let tail = fb.ptr_offset(dst, one);
        fb.store(tail, byte, 1);
        fb.jump(done);
        fb.switch_to_block(fast);
        fb.jump(done);
        fb.switch_to_block(done);
        if return_payload {
            fb.ret(&[byte]);
        } else {
            fb.ret(&[]);
        }

        let ctx = ModuleCtx {
            func_syms: &[SymRef(0), SymRef(1)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mut module = compile_module_with_opt(&m, &ctx, OptLevel::Aggressive).unwrap();
        let CompiledFunction { bytes, unwind, .. } = module.functions.remove(0);
        let (words, tail) = bytes.as_chunks::<4>();
        assert!(tail.is_empty());
        let words = words.iter().copied().map(u32::from_le_bytes).collect();
        (words, unwind)
    }

    #[test]
    fn shared_void_exit_avoids_frame_and_payload() {
        let (w, unwind) = compile(InstFlags::NONE, false);
        assert_eq!(w[0] & 0xffff_fc00, 0x3940_0000, "expected ldrb: {w:x?}");
        assert_eq!(w[1] & 0xfef8_0000, 0x3600_0000, "expected tbz/tbnz bit 0");
        assert_eq!(w[0] & 31, w[1] & 31);
        let target = 1 + ((w[1] >> 5) & 0x3fff) as usize;
        let (fast, slow) = if w[1] & (1 << 24) == 0 {
            (target, 2)
        } else {
            (2, target)
        };
        assert_eq!(w[fast], 0xd65f_03c0);
        assert!(
            w[slow..]
                .iter()
                .any(|word| word & 0xffff_fc00 == 0x3940_0400)
        );
        let UnwindRecord::MachoCompact {
            fallback_cfi: Some(cfi),
            ..
        } = unwind
        else {
            panic!("expected shrink-wrapped DWARF unwind");
        };
        assert_eq!(cfi[0], CfiOp::AdvanceLoc(4 * slow as u32));
    }

    #[test]
    fn volatile_or_returned_payload_stays_before_branch() {
        for (flags, returned) in [(InstFlags::VOLATILE, false), (InstFlags::NONE, true)] {
            let (w, _) = compile(flags, returned);
            let branch = w
                .iter()
                .position(|word| word & 0xfef8_0000 == 0x3600_0000)
                .unwrap();
            assert!(
                w[..branch]
                    .iter()
                    .any(|word| word & 0xffff_fc00 == 0x3940_0400)
            );
        }
    }

    #[test]
    fn shared_v_drop_like_atomic_guard_shrink_wraps_frameless() {
        let mut m = Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let dealloc = m.declare_extern_func(
            "slow_dealloc",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let sig = Signature::new(vec![TypeId::PTR], vec![], CallingConv::C);
        let id = m.define_function("shared_v_drop_like", sig, None);
        let mut fb = FunctionBuilder::new(m.defined_func_mut(id).unwrap());
        let [b0, b_ret, b_slow] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(b0);
        let p = fb.param(0);
        let c32 = fb.const_int(TypeId::I64, 32);
        let c1 = fb.const_int(TypeId::I64, 1);
        let rc_ptr = fb.ptr_offset(p, c32);
        let old = fb.atomic_rmw(
            wz_ir::AtomicRmwOp::Sub,
            rc_ptr,
            c1,
            8,
            wz_ir::AtomicOrder::Release,
        );
        let is_last = fb.icmp(wz_ir::ICmpPred::Eq, old, c1);
        fb.branch(is_last, b_slow, b_ret);
        fb.switch_to_block(b_ret);
        fb.ret(&[]);
        fb.switch_to_block(b_slow);
        let _ = fb.call(dealloc, &[p], TypeId::VOID, None, None);
        let _ = fb.call(dealloc, &[p], TypeId::VOID, None, None);
        fb.ret(&[]);

        let ctx = ModuleCtx {
            func_syms: &[SymRef(0), SymRef(1)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mut module = compile_module_with_opt(&m, &ctx, OptLevel::Aggressive).unwrap();
        let CompiledFunction { bytes, unwind, .. } = module.functions.remove(0);
        let (words, tail) = bytes.as_chunks::<4>();
        assert!(tail.is_empty());
        let words: Vec<u32> = words.iter().copied().map(u32::from_le_bytes).collect();
        let UnwindRecord::MachoCompact {
            fallback_cfi: Some(cfi),
            ..
        } = unwind
        else {
            panic!("expected shrink-wrapped DWARF unwind; words={words:x?}");
        };
        assert!(
            matches!(cfi.first(), Some(CfiOp::AdvanceLoc(off)) if *off >= 16),
            "prologue must be deferred past atomic guard fast path: {cfi:?}"
        );
    }
}
