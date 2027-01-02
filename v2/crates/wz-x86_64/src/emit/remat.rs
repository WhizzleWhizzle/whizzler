//! Post-allocation `lea` rematerialization tracking, register-allocator `Edit`
//! lowering (`Move`, `Spill`, `Reload`, `Remat`), and aligned/unaligned vector
//! spill/reload helpers for x86-64.

use wz_regalloc::{
    AllocOutput, Edit, EditPhase, Inst, InstPoint, Loc, Operand, PReg, PlacedEdit, RegClass,
    RematKind, SpillSlot, VReg,
};

use super::{
    EmitConfig, emit_lea_sym, emit_mov_imm_gpr, emit_reg_move, emit_slot_addr_into, emit_vec_zero,
    gpr_from_preg, kreg_from_preg, vec_from_preg,
};
use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::{AluOp as EncAluOp, EvexConfig};
use crate::enc::regs::{Gpr, GprSize, KReg, Mem, Scale, VecReg, VecRm, VecWidth};
use crate::frame::FrameLayout;
use crate::regs::{SCRATCH_GPR_EMIT, gpr_of, vec_reg_of};
use crate::vcode::{AluOp, MKind, VCode};

/// Returns `true` if `EFLAGS` is provably dead across `start_idx..blk_end` (no instruction
/// reads `EFLAGS` before either an unconditional flag overwrite or the end of the block;
/// `wz-x86_64` never carries live `EFLAGS` across basic-block boundaries).
pub(super) fn eflags_dead_from(vcode: &VCode, start_idx: u32, blk_end: u32) -> bool {
    for j in start_idx..blk_end {
        match &vcode.insts[j as usize].kind {
            MKind::Jcc { .. }
            | MKind::JccPair { .. }
            | MKind::CmovCc { .. }
            | MKind::SetCc { .. }
            | MKind::SetCc8 { .. }
            | MKind::AddCarry { .. }
            | MKind::SubBorrow { .. }
            | MKind::MaterializeCarry { .. }
            | MKind::InlineAsm(_)
            | MKind::InlineAsmBr(_) => return false,
            MKind::Cmp { .. }
            | MKind::CmpMemImm { .. }
            | MKind::CmpMemReg { .. }
            | MKind::Test { .. }
            | MKind::Bt { .. }
            | MKind::LockCmpXchg { .. }
            | MKind::LockCmpXchg16B { .. }
            | MKind::VecTestZero { .. }
            | MKind::Ucomi { .. }
            | MKind::UcomiImm { .. }
            | MKind::UcomiMem { .. }
            | MKind::AluRR {
                op: AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor,
                ..
            }
            | MKind::AluRI {
                op: AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor,
                ..
            } => return true,
            MKind::AluRI {
                op: AluOp::Shl | AluOp::Shr | AluOp::Sar,
                size,
                imm,
            } if ((*imm as u32) & if *size == GprSize::B64 { 63 } else { 31 }) != 0 => return true,
            MKind::AluMem {
                op: AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor,
                ..
            }
            | MKind::CallDirect { .. }
            | MKind::CallIndirect { .. }
            | MKind::InvokeDirect { .. }
            | MKind::InvokeIndirect { .. }
            | MKind::TailCallDirect { .. }
            | MKind::TailCallIndirect { .. }
            | MKind::Ret
            | MKind::Jmp { .. }
            | MKind::SwitchJumpTable(_)
            | MKind::Switch128(_)
            | MKind::Trap { .. }
            | MKind::Ud2
            | MKind::SehCatchRet { .. } => return true,
            _ => {}
        }
    }
    true
}

/// Returns `true` if `inst_idx` (a single-def pure constant such as `MovImm`,
/// `ScalarFpConst`, `VecConst`, or `Lea*`) writes a GPR or vector register that is provably
/// dead before any read: either overwritten later in the same basic block, or not live-in
/// (nor read by `EdgeIn`/passthrough `EdgeOut` edits) across any successor block (e.g. a
/// hoisted `movabs` or `lea` whose uses all switched to `Edit::Remat`).
pub(super) fn is_dead_pure_const_in_block(
    vcode: &VCode,
    alloc: &AllocOutput,
    blk_idx: usize,
    inst_idx: u32,
    blk_end: u32,
) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum TrackedReg {
        Gpr(Gpr),
        Vec(u8),
    }
    let reg_of = |p: PReg| -> Option<TrackedReg> {
        if let Some(g) = gpr_of(p) {
            Some(TrackedReg::Gpr(g))
        } else {
            vec_reg_of(p).map(|(v, _)| TrackedReg::Vec(v.enc()))
        }
    };
    let inst_id = Inst(inst_idx);
    let ops = vcode.inst_ops(inst_id);
    let mut def_k = None;
    for (k, op) in ops.iter().enumerate() {
        if op.is_def() {
            if op.is_use() || def_k.is_some() {
                return false;
            }
            def_k = Some(k);
        }
    }
    let Some(def_k) = def_k else {
        return false;
    };
    let Some(&dst_p) = alloc.inst_allocs(inst_id).get(def_k) else {
        return false;
    };
    let Some(dst_reg) = reg_of(dst_p) else {
        return false;
    };
    let check_edits = |edits: &[PlacedEdit]| -> Option<bool> {
        for pe in edits {
            match pe.edit {
                Edit::Move { from, to, .. } => {
                    if reg_of(from) == Some(dst_reg) {
                        return Some(false);
                    }
                    if reg_of(to) == Some(dst_reg) {
                        return Some(true);
                    }
                }
                Edit::Spill { src, .. } => {
                    if reg_of(src) == Some(dst_reg) {
                        return Some(false);
                    }
                }
                Edit::Reload { dst, .. } | Edit::Remat { dst, .. } => {
                    if reg_of(dst) == Some(dst_reg) {
                        return Some(true);
                    }
                }
            }
        }
        None
    };

    let mut cursor = alloc.edit_cursor_at(InstPoint::def_pt(inst_id));
    if let Some(res) = check_edits(alloc.edits_from(&mut cursor, InstPoint::def_pt(inst_id))) {
        return res;
    }
    for j in (inst_idx + 1)..blk_end {
        let j_id = Inst(j);
        if let Some(res) = check_edits(alloc.edits_from(&mut cursor, InstPoint::use_pt(j_id))) {
            return res;
        }
        let kind = &vcode.insts[j as usize].kind;
        if matches!(
            kind,
            MKind::InlineAsm(_)
                | MKind::InlineAsmBr(_)
                | MKind::CallDirect { .. }
                | MKind::CallIndirect { .. }
                | MKind::InvokeDirect { .. }
                | MKind::InvokeIndirect { .. }
                | MKind::TailCallDirect { .. }
                | MKind::TailCallIndirect { .. }
                | MKind::Ret
                | MKind::DivRem { .. }
                | MKind::DivRem128 { .. }
                | MKind::ImulWide { .. }
                | MKind::DoubleShiftCl { .. }
                | MKind::InlineFill { .. }
                | MKind::InlineFillDyn { .. }
                | MKind::InlineCopy { .. }
                | MKind::InlineCopyDyn { .. }
                | MKind::CpuidXgetbvProbe { .. }
                | MKind::SwitchJumpTable(_)
                | MKind::Switch128(_)
                | MKind::TlsAddr { .. }
        ) {
            return false;
        }
        let j_ops = vcode.inst_ops(j_id);
        let j_allocs = alloc.inst_allocs(j_id);
        for (k, op) in j_ops.iter().enumerate() {
            if op.is_use() && j_allocs.get(k).and_then(|&p| reg_of(p)) == Some(dst_reg) {
                return false;
            }
        }
        for (k, op) in j_ops.iter().enumerate() {
            if op.is_def()
                && !op.is_use()
                && j_allocs.get(k).and_then(|&p| reg_of(p)) == Some(dst_reg)
            {
                return true;
            }
        }
        if let Some(res) = check_edits(alloc.edits_from(&mut cursor, InstPoint::def_pt(j_id))) {
            return res;
        }
    }
    // Reached `blk_end` with no read/overwrite in `blk_idx` (and no call/ret/asm/switch).
    // When full regalloc populated `block_entry_locs`, check whether `dst_reg` is dead on
    // every outgoing edge into every successor block.
    if alloc.stats.fast_path || blk_idx >= vcode.blocks.len() {
        return false;
    }
    let succs = &vcode.blocks[blk_idx].succs;
    if succs.is_empty() {
        return false;
    }
    for &succ_blk in succs {
        let succ = succ_blk.index();
        if succ == 0
            || succ >= vcode.blocks.len()
            || succ + 1 >= alloc.block_entry_start.len()
        {
            return false;
        }
        let sblk = &vcode.blocks[succ];
        if sblk.start >= sblk.end {
            return false;
        }
        let is_single_inst = sblk.end == sblk.start + 1;
        let head_edits = alloc.edits_at(InstPoint::use_pt(Inst(sblk.start)));
        let mut overwritten_on_edge = false;
        for pe in head_edits {
            let phase = pe.phase();
            if phase != EditPhase::EdgeIn && !(is_single_inst && phase == EditPhase::EdgeOut) {
                continue;
            }
            match pe.edit {
                Edit::Move { from, to, .. } => {
                    if reg_of(from) == Some(dst_reg) {
                        return false;
                    }
                    if reg_of(to) == Some(dst_reg) {
                        overwritten_on_edge = true;
                        break;
                    }
                }
                Edit::Spill { src, .. } => {
                    if reg_of(src) == Some(dst_reg) {
                        return false;
                    }
                }
                Edit::Reload { dst, .. } | Edit::Remat { dst, .. } => {
                    if reg_of(dst) == Some(dst_reg) {
                        overwritten_on_edge = true;
                        break;
                    }
                }
            }
        }
        if overwritten_on_edge {
            continue;
        }
        for &(_, loc) in alloc.entry_locs(succ_blk) {
            if let Loc::Reg(p) = loc
                && reg_of(p) == Some(dst_reg)
            {
                return false;
            }
        }
    }
    true
}

/// Per-block live-value tracker enabling safe post-allocation index-shift `lea`
/// rematerialization during emission without breaking `wz-regalloc` verification.
pub(super) struct LeaRematTracker {
    gpr_vreg: [Option<VReg>; 16],
    slot_vreg: Vec<Option<VReg>>,
    slot_overlap: Vec<Vec<u32>>,
}

impl LeaRematTracker {
    pub(super) fn new(spills: &wz_regalloc::SpillSlotTable) -> Self {
        let slot_overlap = spills
            .slots
            .iter()
            .enumerate()
            .map(|(i, a)| {
                spills
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|&(j, b)| {
                        j != i
                            && a.offset < b.offset + b.size as i32
                            && b.offset < a.offset + a.size as i32
                    })
                    .map(|(j, _)| j as u32)
                    .collect()
            })
            .collect();
        Self {
            gpr_vreg: [None; 16],
            slot_vreg: vec![None; spills.slots.len()],
            slot_overlap,
        }
    }

    pub(super) fn clear(&mut self) {
        self.gpr_vreg = [None; 16];
        self.slot_vreg.fill(None);
    }

    pub(super) fn reset_from_entry(&mut self, alloc: &AllocOutput, block: wz_regalloc::Block) {
        self.clear();
        for &(v, loc) in alloc.entry_locs(block) {
            match loc {
                Loc::Reg(p) => {
                    if let Some(g) = gpr_of(p) {
                        self.gpr_vreg[g.enc() as usize] = Some(v);
                    }
                }
                Loc::Stack(s) if s.index() < self.slot_vreg.len() => {
                    self.slot_vreg[s.index()] = Some(v);
                }
                _ => {}
            }
        }
    }

    fn find_gpr(&self, v: VReg) -> Option<Gpr> {
        for (i, &cell) in self.gpr_vreg.iter().enumerate() {
            if cell == Some(v) {
                return Gpr::from_enc(i as u8);
            }
        }
        None
    }

    fn write_gpr(&mut self, p: PReg, v: Option<VReg>) {
        if let Some(g) = gpr_of(p) {
            self.gpr_vreg[g.enc() as usize] = v;
        }
    }

    fn write_slot(&mut self, s: SpillSlot, v: Option<VReg>) {
        let si = s.index();
        if si >= self.slot_vreg.len() {
            return;
        }
        for &o in &self.slot_overlap[si] {
            self.slot_vreg[o as usize] = None;
        }
        self.slot_vreg[si] = v;
    }

    pub(super) fn apply_inst(&mut self, vcode: &VCode, alloc: &AllocOutput, inst: Inst) {
        let kind = &vcode.insts[inst.index()].kind;
        if matches!(
            kind,
            MKind::InlineAsm(_)
                | MKind::InlineAsmBr(_)
                | MKind::InlineFill { .. }
                | MKind::InlineFillDyn { .. }
                | MKind::InlineCopy { .. }
                | MKind::InlineCopyDyn { .. }
                | MKind::CpuidXgetbvProbe { .. }
                | MKind::SwitchJumpTable(_)
                | MKind::Switch128(_)
                | MKind::TlsAddr { .. }
                | MKind::VaStart
                | MKind::DivRem { .. }
                | MKind::DivRem128 { .. }
                | MKind::ImulWide { .. }
                | MKind::Atomic128MinMaxLibcall { .. }
                | MKind::LockRmw { .. }
                | MKind::LockRmw128 { .. }
                | MKind::LockStore16B { .. }
        ) {
            self.gpr_vreg = [None; 16];
        }
        let ops = vcode.inst_ops(inst);
        let regs = alloc.inst_allocs(inst);
        for op in ops {
            if let Operand::CallClobberSet(mask) = *op {
                for p in mask.iter() {
                    self.write_gpr(p, None);
                }
            }
        }
        for (op, &r) in ops.iter().zip(regs) {
            if let Operand::Def(v, _) | Operand::EarlyClobber(v, _) = *op {
                // Invalidate any stale copies of `v` in other GPRs or spill slots before recording
                // the new definition (keeps tracker sound even if a VReg is redefined mid-block).
                for cell in &mut self.gpr_vreg {
                    if *cell == Some(v) {
                        *cell = None;
                    }
                }
                for cell in &mut self.slot_vreg {
                    if *cell == Some(v) {
                        *cell = None;
                    }
                }
                self.write_gpr(r, Some(v));
            }
        }
    }

    fn try_remat_lea(&self, vcode: &VCode, slot: SpillSlot) -> Option<(VReg, Mem)> {
        let v = self.slot_vreg.get(slot.index()).copied().flatten()?;
        let desc = vcode.lea_remat.get(v.index()).copied().flatten()?;
        let idx_gpr = self.find_gpr(desc.index)?;
        if idx_gpr == Gpr::Rsp {
            return None;
        }
        let mem = match desc.base {
            Some(base_v) => {
                let base_gpr = self.find_gpr(base_v)?;
                Mem::BaseIndex {
                    base: base_gpr,
                    index: idx_gpr,
                    scale: desc.scale,
                    disp: desc.disp,
                    seg: None,
                }
            }
            None => {
                if desc.scale == Scale::S2 {
                    Mem::BaseIndex {
                        base: idx_gpr,
                        index: idx_gpr,
                        scale: Scale::S1,
                        disp: desc.disp,
                        seg: None,
                    }
                } else {
                    Mem::IndexDisp {
                        index: idx_gpr,
                        scale: desc.scale,
                        disp: desc.disp,
                        seg: None,
                    }
                }
            }
        };
        Some((v, mem))
    }
}

/// Applies all register-allocator edits placed at one program point, optionally skipping
/// `skip_idx` (when a non-`EdgeIn` `Edit::Move` was fused into a 3-operand `lea`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_edits_skip(
    asm: &mut Assembler,
    vcode: &VCode,
    edits: &[PlacedEdit],
    skip_idx: Option<usize>,
    frame: &FrameLayout,
    cfg: &EmitConfig,
    mut tracker: Option<&mut LeaRematTracker>,
    can_clobber_eflags: bool,
) -> Result<(), CodegenError> {
    if let Some(k) = skip_idx {
        emit_edits(asm, vcode, &edits[..k], frame, cfg, tracker.as_deref_mut(), can_clobber_eflags)?;
        emit_edits(asm, vcode, &edits[k + 1..], frame, cfg, tracker, can_clobber_eflags)
    } else {
        emit_edits(asm, vcode, edits, frame, cfg, tracker, can_clobber_eflags)
    }
}

/// Applies all register-allocator edits placed at one program point.
pub(super) fn emit_edits(
    asm: &mut Assembler,
    vcode: &VCode,
    edits: &[PlacedEdit],
    frame: &FrameLayout,
    cfg: &EmitConfig,
    mut tracker: Option<&mut LeaRematTracker>,
    can_clobber_eflags: bool,
) -> Result<(), CodegenError> {
    for placed in edits {
        match placed.edit {
            Edit::Move { from, to, class } => {
                if class == RegClass::Gpr64
                    && let Some(tr) = tracker.as_deref_mut()
                {
                    let val = gpr_of(from).and_then(|g| tr.gpr_vreg[g.enc() as usize]);
                    let dst_val = gpr_of(to).and_then(|g| tr.gpr_vreg[g.enc() as usize]);
                    if val.is_some() && val == dst_val {
                        continue;
                    }
                    emit_reg_move(asm, cfg, from, to, class)?;
                    tr.write_gpr(to, val);
                } else {
                    emit_reg_move(asm, cfg, from, to, class)?;
                }
            }
            Edit::Spill { src, slot, class } => {
                if let Some(tr) = tracker.as_deref_mut() {
                    let val = if class == RegClass::Gpr64 {
                        gpr_of(src).and_then(|g| tr.gpr_vreg[g.enc() as usize])
                    } else {
                        None
                    };
                    if val.is_some()
                        && tr.slot_vreg.get(slot.index()).copied().flatten() == val
                    {
                        continue;
                    }
                    let mem = spill_slot_mem(frame, slot)?;
                    emit_spill(asm, cfg, frame, src, mem, class)?;
                    tr.write_slot(slot, val);
                } else {
                    let mem = spill_slot_mem(frame, slot)?;
                    emit_spill(asm, cfg, frame, src, mem, class)?;
                }
            }
            Edit::Reload { slot, dst, class } => {
                if class == RegClass::Gpr64
                    && let Some(tr) = tracker.as_deref_mut()
                {
                    let slot_val = tr.slot_vreg.get(slot.index()).copied().flatten();
                    if let Some(v) = slot_val
                        && let Some(live_gpr) = tr.find_gpr(v)
                    {
                        let d = gpr_from_preg(dst)?;
                        if d != live_gpr {
                            asm.mov_rr(GprSize::B64, d, live_gpr)?;
                            tr.write_gpr(dst, Some(v));
                        }
                        continue;
                    }
                    if let Some((v, lea_mem)) = tr.try_remat_lea(vcode, slot) {
                        let d = gpr_from_preg(dst)?;
                        asm.lea(GprSize::B64, d, lea_mem)?;
                        tr.write_gpr(dst, Some(v));
                        continue;
                    }
                    let mem = spill_slot_mem(frame, slot)?;
                    emit_reload(asm, cfg, frame, dst, mem, class)?;
                    tr.write_gpr(dst, slot_val);
                } else {
                    let mem = spill_slot_mem(frame, slot)?;
                    emit_reload(asm, cfg, frame, dst, mem, class)?;
                }
            }
            Edit::Remat {
                kind,
                dst,
                class,
                vreg,
            } => {
                emit_remat(asm, vcode, frame, cfg, kind, dst, class, can_clobber_eflags)?;
                if let Some(tr) = tracker.as_deref_mut()
                    && class == RegClass::Gpr64
                {
                    tr.write_gpr(dst, Some(vreg));
                }
            }
        }
    }
    Ok(())
}

/// Resolves the stack-memory operand for a `wz-regalloc` [`SpillSlot`].
fn spill_slot_mem(frame: &FrameLayout, slot: SpillSlot) -> Result<Mem, CodegenError> {
    let off = *frame.spill_slot_offsets.get(slot.index()).ok_or_else(|| {
        CodegenError::new(format!(
            "wz-x86_64: spill slot {} out of bounds (table len {})",
            slot.0,
            frame.spill_slot_offsets.len()
        ))
    })?;
    Ok(Mem::base(Gpr::Rsp, off))
}

/// Emits an opmask register-to-register move (`kmovq` on AVX-512BW, `kmovw` on AVX-512F).
pub(super) fn emit_k_move(asm: &mut Assembler, cfg: &EmitConfig, dst: KReg, src: KReg) {
    if cfg.features.avx512bw {
        asm.kmovq_kk(dst, src);
    } else {
        asm.kmovw_kk(dst, src);
    }
}

/// Emits a register spill store to `mem`. Uses aligned `vmovdqa`/`vmovdqa64` whenever
/// dynamic stack realignment guarantees the vector spill slot's alignment, and unaligned
/// stores otherwise so 16B-aligned frames and 8B-aligned red-zone leaves never `#GP` fault.
fn emit_spill(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    frame: &FrameLayout,
    src: PReg,
    mem: Mem,
    class: RegClass,
) -> Result<(), CodegenError> {
    match class {
        RegClass::Gpr64 => {
            asm.mov_mr(GprSize::B64, mem, gpr_from_preg(src)?)?;
        }
        RegClass::Vec128 => {
            let (sv, _) = vec_from_preg(src)?;
            if frame.stack_realign >= 16 {
                emit_vec_store_aligned(asm, cfg, VecWidth::V128, mem, sv)?;
            } else {
                emit_vec_store_unaligned(asm, cfg, VecWidth::V128, mem, sv)?;
            }
        }
        RegClass::Vec256 => {
            let (sv, _) = vec_from_preg(src)?;
            if frame.stack_realign >= 32 {
                emit_vec_store_aligned(asm, cfg, VecWidth::V256, mem, sv)?;
            } else {
                emit_vec_store_unaligned(asm, cfg, VecWidth::V256, mem, sv)?;
            }
        }
        RegClass::Vec512 => {
            let (sv, _) = vec_from_preg(src)?;
            if frame.stack_realign >= 64 {
                emit_vec_store_aligned(asm, cfg, VecWidth::V512, mem, sv)?;
            } else {
                emit_vec_store_unaligned(asm, cfg, VecWidth::V512, mem, sv)?;
            }
        }
        RegClass::Predicate => {
            let sk = kreg_from_preg(src)?;
            if cfg.features.avx512bw {
                asm.kmovq_mk(mem, sk)?;
            } else {
                asm.kmovw_mk(mem, sk)?;
            }
        }
        RegClass::ScalableVec => {
            return Err(CodegenError::unsupported(
                "scalable vector spill on x86-64",
            ));
        }
    }
    Ok(())
}

/// Emits a register reload from `mem` (aligned when dynamic stack realignment guarantees alignment).
fn emit_reload(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    frame: &FrameLayout,
    dst: PReg,
    mem: Mem,
    class: RegClass,
) -> Result<(), CodegenError> {
    match class {
        RegClass::Gpr64 => {
            asm.mov_rm(GprSize::B64, gpr_from_preg(dst)?, mem)?;
        }
        RegClass::Vec128 => {
            let (dv, _) = vec_from_preg(dst)?;
            if frame.stack_realign >= 16 {
                emit_vec_load_aligned(asm, cfg, VecWidth::V128, dv, mem)?;
            } else {
                emit_vec_load_unaligned(asm, cfg, VecWidth::V128, dv, mem)?;
            }
        }
        RegClass::Vec256 => {
            let (dv, _) = vec_from_preg(dst)?;
            if frame.stack_realign >= 32 {
                emit_vec_load_aligned(asm, cfg, VecWidth::V256, dv, mem)?;
            } else {
                emit_vec_load_unaligned(asm, cfg, VecWidth::V256, dv, mem)?;
            }
        }
        RegClass::Vec512 => {
            let (dv, _) = vec_from_preg(dst)?;
            if frame.stack_realign >= 64 {
                emit_vec_load_aligned(asm, cfg, VecWidth::V512, dv, mem)?;
            } else {
                emit_vec_load_unaligned(asm, cfg, VecWidth::V512, dv, mem)?;
            }
        }
        RegClass::Predicate => {
            let dk = kreg_from_preg(dst)?;
            if cfg.features.avx512bw {
                asm.kmovq_km(dk, mem)?;
            } else {
                asm.kmovw_km(dk, mem)?;
            }
        }
        RegClass::ScalableVec => {
            return Err(CodegenError::unsupported(
                "scalable vector reload on x86-64",
            ));
        }
    }
    Ok(())
}

pub(super) fn emit_vec_store_aligned(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    width: VecWidth,
    mem: Mem,
    src: VecReg,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 || src.enc() >= 16 {
        asm.evex_vmovdqa64_mr(EvexConfig::new(width), mem, src)?;
    } else if width == VecWidth::V256 || cfg.features.supports_avx() {
        asm.vmovdqa_mr(width, mem, src)?;
    } else {
        asm.movdqa_mr(mem, src)?;
    }
    Ok(())
}

pub(super) fn emit_vec_load_aligned(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    width: VecWidth,
    dst: VecReg,
    mem: Mem,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 || dst.enc() >= 16 {
        asm.evex_vmovdqa64_rm(EvexConfig::new(width), dst, VecRm::Mem(mem))?;
    } else if width == VecWidth::V256 || cfg.features.supports_avx() {
        asm.vmovdqa_rm(width, dst, VecRm::Mem(mem))?;
    } else {
        asm.movdqa_rm(dst, VecRm::Mem(mem))?;
    }
    Ok(())
}

pub(super) fn emit_vec_store_unaligned(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    width: VecWidth,
    mem: Mem,
    src: VecReg,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 || src.enc() >= 16 {
        asm.evex_vmovdqu64_mr(EvexConfig::new(width), mem, src)?;
    } else if width == VecWidth::V256 || cfg.features.supports_avx() {
        asm.vmovdqu_mr(width, mem, src)?;
    } else {
        asm.movdqu_mr(mem, src)?;
    }
    Ok(())
}

pub(super) fn emit_vec_load_unaligned(
    asm: &mut Assembler,
    cfg: &EmitConfig,
    width: VecWidth,
    dst: VecReg,
    mem: Mem,
) -> Result<(), CodegenError> {
    if width == VecWidth::V512 || dst.enc() >= 16 {
        asm.evex_vmovdqu64_rm(EvexConfig::new(width), dst, VecRm::Mem(mem))?;
    } else if width == VecWidth::V256 || cfg.features.supports_avx() {
        asm.vmovdqu_rm(width, dst, VecRm::Mem(mem))?;
    } else {
        asm.movdqu_rm(dst, VecRm::Mem(mem))?;
    }
    Ok(())
}

/// Emits a rematerialization edit (`ConstInt`, `ConstF32`, `ConstF64`, `StackSlotAddr`, `GlobalAddr`)
/// using strictly flag-preserving instructions so live `EFLAGS.CF` carry chains are never clobbered.
#[allow(clippy::too_many_arguments)]
fn emit_remat(
    asm: &mut Assembler,
    vcode: &VCode,
    frame: &FrameLayout,
    cfg: &EmitConfig,
    kind: RematKind,
    dst: PReg,
    class: RegClass,
    can_clobber_eflags: bool,
) -> Result<(), CodegenError> {
    match kind {
        RematKind::ConstInt(imm) => match class {
            RegClass::Gpr64 => {
                let d = gpr_from_preg(dst)?;
                if imm == 0 && can_clobber_eflags {
                    asm.alu_rr(EncAluOp::Xor, GprSize::B32, d, d)?;
                } else {
                    emit_mov_imm_gpr(asm, GprSize::B64, d, imm);
                }
            }
            RegClass::Vec128 | RegClass::Vec256 | RegClass::Vec512 => {
                let (dv, _) = vec_from_preg(dst)?;
                let width = match class {
                    RegClass::Vec128 => VecWidth::V128,
                    RegClass::Vec256 => VecWidth::V256,
                    _ => VecWidth::V512,
                };
                if imm == 0 {
                    emit_vec_zero(asm, cfg, width, dv)?;
                } else {
                    let mut buf = vec![0u8; width.bytes() as usize];
                    buf[..8].copy_from_slice(&imm.to_le_bytes());
                    let lbl = asm.add_const_pool(16, buf);
                    emit_vec_load_unaligned(asm, cfg, width, dv, Mem::rip_label(lbl))?;
                }
            }
            RegClass::Predicate => {
                let dk = kreg_from_preg(dst)?;
                if imm == 0 {
                    if cfg.features.avx512bw {
                        asm.kxorq(dk, dk, dk);
                    } else {
                        asm.kxorw(dk, dk, dk);
                    }
                } else {
                    emit_mov_imm_gpr(asm, GprSize::B64, SCRATCH_GPR_EMIT, imm);
                    if cfg.features.avx512bw {
                        asm.kmovq_kr(dk, SCRATCH_GPR_EMIT);
                    } else {
                        asm.kmovw_kr(dk, SCRATCH_GPR_EMIT);
                    }
                }
            }
            RegClass::ScalableVec => {
                return Err(CodegenError::unsupported(
                    "scalable vector constant remat on x86-64",
                ));
            }
        },
        RematKind::ConstF32(bits) => match class {
            RegClass::Vec128 => {
                let (dv, _) = vec_from_preg(dst)?;
                if bits == 0 {
                    emit_vec_zero(asm, cfg, VecWidth::V128, dv)?;
                } else if dv.enc() < 16 {
                    let lbl = asm.add_const_pool(4, bits.to_le_bytes().to_vec());
                    asm.movss_rm_vex(dv, Mem::rip_label(lbl), cfg.features.supports_avx())?;
                } else {
                    let mut buf = vec![0u8; 16];
                    buf[..4].copy_from_slice(&bits.to_le_bytes());
                    let lbl = asm.add_const_pool(16, buf);
                    asm.evex_vmovdqu32_rm(
                        EvexConfig::new(VecWidth::V128),
                        dv,
                        VecRm::Mem(Mem::rip_label(lbl)),
                    )?;
                }
            }
            RegClass::Gpr64 => {
                let d = gpr_from_preg(dst)?;
                emit_mov_imm_gpr(asm, GprSize::B32, d, u64::from(bits));
            }
            _ => {
                return Err(CodegenError::new(format!(
                    "wz-x86_64: unsupported RematKind::ConstF32 for class {class:?}"
                )));
            }
        },
        RematKind::ConstF64(bits) => match class {
            RegClass::Vec128 => {
                let (dv, _) = vec_from_preg(dst)?;
                if bits == 0 {
                    emit_vec_zero(asm, cfg, VecWidth::V128, dv)?;
                } else if dv.enc() < 16 {
                    let lbl = asm.add_const_pool(8, bits.to_le_bytes().to_vec());
                    asm.movsd_rm_vex(dv, Mem::rip_label(lbl), cfg.features.supports_avx())?;
                } else {
                    let mut buf = vec![0u8; 16];
                    buf[..8].copy_from_slice(&bits.to_le_bytes());
                    let lbl = asm.add_const_pool(16, buf);
                    asm.evex_vmovdqu64_rm(
                        EvexConfig::new(VecWidth::V128),
                        dv,
                        VecRm::Mem(Mem::rip_label(lbl)),
                    )?;
                }
            }
            RegClass::Gpr64 => {
                let d = gpr_from_preg(dst)?;
                emit_mov_imm_gpr(asm, GprSize::B64, d, bits);
            }
            _ => {
                return Err(CodegenError::new(format!(
                    "wz-x86_64: unsupported RematKind::ConstF64 for class {class:?}"
                )));
            }
        },
        RematKind::ConstVecByte(byte) => match class {
            RegClass::Vec128 | RegClass::Vec256 | RegClass::Vec512 => {
                let (dv, _) = vec_from_preg(dst)?;
                let width = match class {
                    RegClass::Vec128 => VecWidth::V128,
                    RegClass::Vec256 => VecWidth::V256,
                    _ => VecWidth::V512,
                };
                if byte == 0 {
                    emit_vec_zero(asm, cfg, width, dv)?;
                } else {
                    let buf = vec![byte; width.bytes() as usize];
                    let lbl = asm.add_const_pool(16, buf);
                    emit_vec_load_unaligned(asm, cfg, width, dv, Mem::rip_label(lbl))?;
                }
            }
            RegClass::Gpr64 => {
                let d = gpr_from_preg(dst)?;
                emit_mov_imm_gpr(asm, GprSize::B64, d, u64::from_ne_bytes([byte; 8]));
            }
            _ => {
                return Err(CodegenError::new(format!(
                    "wz-x86_64: unsupported RematKind::ConstVecByte for class {class:?}"
                )));
            }
        },
        RematKind::StackSlotAddr(idx) => {
            let d = gpr_from_preg(dst)?;
            let &(slot, addend) = vcode.remat_tables.slots.get(idx as usize).ok_or_else(|| {
                CodegenError::new(format!(
                    "wz-x86_64: RematKind::StackSlotAddr({idx}) out of bounds"
                ))
            })?;
            emit_slot_addr_into(asm, d, frame, slot, addend)?;
        }
        RematKind::GlobalAddr(idx) => {
            let d = gpr_from_preg(dst)?;
            let &(sym, reloc, addend) =
                vcode.remat_tables.syms.get(idx as usize).ok_or_else(|| {
                    CodegenError::new(format!(
                        "wz-x86_64: RematKind::GlobalAddr({idx}) out of bounds"
                    ))
                })?;
            emit_lea_sym(asm, d, sym, reloc, addend)?;
        }
    }
    Ok(())
}

/// Matches a non-`EdgeIn` `Edit::Move { from, to }` in `use_edits` (scanning backwards while
/// subsequent edits neither read `to` nor write `from`/`to`) feeding a flag-dead 2-address tied
/// `AluRI` (`Add`/`Sub`/`Shl 1..=3`) or `AluRR(Add)` (`B32`/`B64`), returning
/// `(skip_idx, size, dst, mem)` so the emitter skips that move and emits one 3-operand `lea`.
pub(super) fn match_fused_use_move_lea(
    vcode: &VCode,
    alloc: &AllocOutput,
    inst_idx: u32,
    blk_end: u32,
    use_edits: &[PlacedEdit],
    is_blk_start: bool,
) -> Option<(usize, GprSize, Gpr, Mem)> {
    if use_edits.is_empty() || !eflags_dead_from(vcode, inst_idx + 1, blk_end) {
        return None;
    }
    let inst_id = Inst(inst_idx);
    let allocs = alloc.inst_allocs(inst_id);
    let to_p = match vcode.insts[inst_idx as usize].kind {
        MKind::AluRI {
            op: AluOp::Add | AluOp::Sub | AluOp::Shl,
            size,
            ..
        } if matches!(size, GprSize::B32 | GprSize::B64)
            && allocs.len() >= 2
            && allocs[0] == allocs[1] =>
        {
            allocs[0]
        }
        MKind::AluRR {
            op: AluOp::Add,
            size,
        } if matches!(size, GprSize::B32 | GprSize::B64)
            && allocs.len() >= 3
            && allocs[0] == allocs[2]
            && allocs[1] != allocs[0] =>
        {
            allocs[0]
        }
        _ => return None,
    };
    let dst = gpr_of(to_p)?;
    let mut matched_move = None;
    for edit_idx in (0..use_edits.len()).rev() {
        let pe = &use_edits[edit_idx];
        if is_blk_start && pe.phase() == wz_regalloc::EditPhase::EdgeIn {
            break;
        }
        if let Edit::Move {
            from: from_p,
            to,
            class: RegClass::Gpr64,
        } = pe.edit
            && to == to_p
            && from_p != to_p
        {
            let later_safe = use_edits[edit_idx + 1..].iter().all(|later| match later.edit {
                Edit::Move { from, to, .. } => from != to_p && to != to_p && to != from_p,
                Edit::Spill { src, .. } => src != to_p,
                Edit::Reload { dst, .. } | Edit::Remat { dst, .. } => dst != to_p && dst != from_p,
            });
            if later_safe {
                matched_move = Some((edit_idx, gpr_of(from_p)?));
            }
            break;
        }
        // Stop scanning if an intervening edit reads or writes `to_p`.
        let touches_to = match pe.edit {
            Edit::Move { from, to, .. } => from == to_p || to == to_p,
            Edit::Spill { src, .. } => src == to_p,
            Edit::Reload { dst, .. } | Edit::Remat { dst, .. } => dst == to_p,
        };
        if touches_to {
            break;
        }
    }
    let (skip_idx, orig_src) = matched_move?;
    match vcode.insts[inst_idx as usize].kind {
        MKind::AluRI { op, size, imm } => {
            let mem = match op {
                AluOp::Add => Mem::base(orig_src, imm),
                AluOp::Sub => Mem::base(orig_src, imm.checked_neg()?),
                AluOp::Shl if orig_src != Gpr::Rsp => match imm {
                    1 => Mem::BaseIndex {
                        base: orig_src,
                        index: orig_src,
                        scale: Scale::S1,
                        disp: 0,
                        seg: None,
                    },
                    2 => Mem::IndexDisp {
                        index: orig_src,
                        scale: Scale::S4,
                        disp: 0,
                        seg: None,
                    },
                    3 => Mem::IndexDisp {
                        index: orig_src,
                        scale: Scale::S8,
                        disp: 0,
                        seg: None,
                    },
                    _ => return None,
                },
                _ => return None,
            };
            Some((skip_idx, size, dst, mem))
        }
        MKind::AluRR {
            op: AluOp::Add,
            size,
        } => {
            let rhs = gpr_of(allocs[1])?;
            let (base, index) = if rhs == Gpr::Rsp {
                if orig_src == Gpr::Rsp {
                    return None;
                }
                (rhs, orig_src)
            } else {
                (orig_src, rhs)
            };
            Some((
                skip_idx,
                size,
                dst,
                Mem::BaseIndex {
                    base,
                    index,
                    scale: Scale::S1,
                    disp: 0,
                    seg: None,
                },
            ))
        }
        _ => None,
    }
}

/// Emits a non-coalesced (`dst != src`) flag-dead `Add`/`Sub`/`Shl 1..=3` `AluRI` as a single
/// 3-operand `lea` instruction instead of `mov dst, src; op dst, imm`.
pub(super) fn try_emit_alu_ri_as_lea(
    asm: &mut Assembler,
    vcode: &VCode,
    alloc: &AllocOutput,
    inst_idx: u32,
    blk_end: u32,
    kind: &MKind,
) -> Result<bool, CodegenError> {
    let MKind::AluRI { op, size, imm } = *kind else {
        return Ok(false);
    };
    if !matches!(size, GprSize::B32 | GprSize::B64) {
        return Ok(false);
    }
    let inst_id = Inst(inst_idx);
    let allocs = alloc.inst_allocs(inst_id);
    if allocs.len() < 2 {
        return Ok(false);
    }
    let (Some(src), Some(dst)) = (gpr_of(allocs[0]), gpr_of(allocs[1])) else {
        return Ok(false);
    };
    if dst == src || !eflags_dead_from(vcode, inst_idx + 1, blk_end) {
        return Ok(false);
    }
    let mem = match op {
        AluOp::Add => Mem::base(src, imm),
        AluOp::Sub => match imm.checked_neg() {
            Some(neg) => Mem::base(src, neg),
            None => return Ok(false),
        },
        AluOp::Shl if src != Gpr::Rsp => match imm {
            1 => Mem::BaseIndex { base: src, index: src, scale: Scale::S1, disp: 0, seg: None },
            2 => Mem::IndexDisp { index: src, scale: Scale::S4, disp: 0, seg: None },
            3 => Mem::IndexDisp { index: src, scale: Scale::S8, disp: 0, seg: None },
            _ => return Ok(false),
        },
        _ => return Ok(false),
    };
    asm.lea(size, dst, mem)?;
    Ok(true)
}

/// Active `EFLAGS` state from a recently emitted `MKind::Cmp` instruction, used to
/// eliminate duplicate `cmp` instructions across single-predecessor fallthrough blocks
/// (e.g. `cmp rbx, 0xfd; ja ...; cmp rbx, 0xfd; je ...` in `Uts46::process_innermost`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ActiveFlags {
    CmpRegImm { size: GprSize, reg: Gpr, imm: i32 },
    CmpRegReg { size: GprSize, lhs: Gpr, rhs: Gpr },
}

impl ActiveFlags {
    fn from_cmp(vcode: &VCode, alloc: &AllocOutput, inst: Inst, kind: &MKind) -> Option<Self> {
        let MKind::Cmp { size, imm } = *kind else {
            return None;
        };
        let ops = vcode.inst_ops(inst);
        let allocs = alloc.inst_allocs(inst);
        let mut uses = [None; 2];
        let mut u = 0usize;
        for (k, op) in ops.iter().enumerate() {
            if op.is_use() && u < 2 {
                uses[u] = allocs.get(k).and_then(|&p| gpr_of(p));
                u += 1;
            }
        }
        match imm {
            Some(v) => Some(Self::CmpRegImm { size, reg: uses[0]?, imm: v }),
            None => Some(Self::CmpRegReg { size, lhs: uses[0]?, rhs: uses[1]? }),
        }
    }

    fn clobbered_by_gpr(self, g: Gpr) -> bool {
        match self {
            Self::CmpRegImm { reg, .. } => reg == g,
            Self::CmpRegReg { lhs, rhs, .. } => lhs == g || rhs == g,
        }
    }
}

/// Keeps `active_flags` across a block boundary ONLY when `bi` is a single-predecessor
/// fallthrough successor of the immediately preceding emitted block `prev_bi` with no
/// intervening trampolines or shrink-wrap prologues.
#[allow(clippy::too_many_arguments)]
pub(super) fn filter_active_flags_at_block_entry(
    active_flags: &mut Option<ActiveFlags>,
    vcode: &VCode,
    emit_order: &[usize],
    emit_pos: usize,
    bi: usize,
    skip_empty_jmp: &[bool],
    jcc_trampoline_override: &[Option<(crate::vcode::MBlock, crate::vcode::MBlock)>],
    jcc_promoted_override: &[Option<(crate::vcode::MBlock, crate::vcode::MBlock)>],
    has_shrink_wrap: bool,
) {
    if active_flags.is_none() {
        return;
    }
    if emit_pos == 0 || has_shrink_wrap {
        *active_flags = None;
        return;
    }
    let prev_bi = emit_order[emit_pos - 1];
    let mb = bi as crate::vcode::MBlock;
    let prev_mb = prev_bi as crate::vcode::MBlock;
    let ok = !skip_empty_jmp[prev_bi]
        && !skip_empty_jmp[bi]
        && jcc_trampoline_override[prev_bi].is_none()
        && jcc_promoted_override[prev_bi].is_none()
        && vcode.blocks[bi].preds.as_slice() == [wz_regalloc::Block(prev_mb)]
        && vcode.blocks[prev_bi].end > vcode.blocks[prev_bi].start
        && match vcode.insts[(vcode.blocks[prev_bi].end - 1) as usize].kind {
            MKind::Jcc { taken, not_taken, .. } => taken == mb || not_taken == mb,
            MKind::Jmp { target } => target == mb,
            _ => false,
        };
    if !ok {
        *active_flags = None;
    }
}

/// Returns `true` if `kind` is an `MKind::Cmp` whose flags are already live in `active_flags`
/// (so emission can be skipped). Otherwise updates `active_flags` to reflect emitting `kind`.
pub(super) fn check_and_update_active_flags(
    active_flags: &mut Option<ActiveFlags>,
    vcode: &VCode,
    alloc: &AllocOutput,
    inst: Inst,
    kind: &MKind,
    emitted_as_xor: bool,
) -> bool {
    if let Some(cmp_state) = ActiveFlags::from_cmp(vcode, alloc, inst, kind) {
        if *active_flags == Some(cmp_state) {
            return true;
        }
        *active_flags = Some(cmp_state);
        return false;
    }
    let Some(cur) = *active_flags else {
        return false;
    };
    if emitted_as_xor {
        *active_flags = None;
        return false;
    }
    let preserves_flags = matches!(
        kind,
        MKind::Jcc { .. }
            | MKind::Jmp { .. }
            | MKind::Nop
            | MKind::FixedUses
            | MKind::Store { .. }
            | MKind::StoreImm { .. }
            | MKind::Load { .. }
            | MKind::MovImm { .. }
            | MKind::MovExtend { .. }
            | MKind::LeaSlot { .. }
            | MKind::LeaMem { .. }
            | MKind::LeaSym { .. }
            | MKind::LeaRip { .. }
    );
    if !preserves_flags {
        *active_flags = None;
        return false;
    }
    let ops = vcode.inst_ops(inst);
    let allocs = alloc.inst_allocs(inst);
    for (k, op) in ops.iter().enumerate() {
        if op.is_def()
            && let Some(g) = allocs.get(k).and_then(|&p| gpr_of(p))
            && cur.clobbered_by_gpr(g)
        {
            *active_flags = None;
            break;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcode::{MInst, VAddr, VBlock};
    use wz_regalloc::{AllocOutput, Block, Constraint, Operand, PRegSet, VReg};

    #[test]
    fn skips_dead_leamem_and_fallthrough_redundant_cmp() {
        let mut vc = VCode::default();
        vc.blocks.push(VBlock {
            start: 0,
            end: 3,
            preds: vec![],
            succs: vec![Block(1)],
            ..Default::default()
        });
        vc.blocks.push(VBlock {
            start: 3,
            end: 5,
            preds: vec![Block(0)],
            succs: vec![],
            ..Default::default()
        });

        let r_base = VReg(0);
        let r_dst = VReg(1);
        let r_val = VReg(2);

        let mut push_inst = |kind: MKind, ops: &[Operand]| {
            let start = vc.ops.len() as u32;
            vc.ops.extend_from_slice(ops);
            vc.insts.push(MInst {
                kind,
                ops_start: start,
                ops_len: ops.len() as u16,
                is_call: false,
                is_move: None,
                ir_inst: None,
            });
        };

        push_inst(
            MKind::LeaMem { addr: VAddr::BaseDisp { base_op: 0, disp: 16, seg: None } },
            &[Operand::Use(r_base, Constraint::AnyReg), Operand::Def(r_dst, Constraint::AnyReg)],
        );
        push_inst(
            MKind::MovImm { size: GprSize::B64, imm: 7 },
            &[Operand::Def(r_dst, Constraint::AnyReg)],
        );
        push_inst(
            MKind::Cmp { size: GprSize::B64, imm: Some(0xFD) },
            &[Operand::Use(r_val, Constraint::AnyReg)],
        );
        push_inst(
            MKind::Cmp { size: GprSize::B64, imm: Some(0xFD) },
            &[Operand::Use(r_val, Constraint::AnyReg)],
        );
        push_inst(MKind::Ret, &[]);

        let p_rbx = crate::regs::preg_gpr(Gpr::Rbx);
        let p_r10 = crate::regs::preg_gpr(Gpr::R10);
        let alloc = AllocOutput {
            inst_op_start: vec![0, 2, 3, 4, 5, 5],
            allocs: vec![p_rbx, p_r10, p_r10, p_rbx, p_rbx],
            edits: vec![],
            spill_slots: Default::default(),
            clobbered_callee_saved: PRegSet::empty(),
            block_entry_start: vec![0, 0, 0],
            block_entry_locs: vec![],
            stats: Default::default(),
        };
        assert!(is_dead_pure_const_in_block(&vc, &alloc, 0, 0, 3));

        // Verify cross-block dead pure const detection: b0 defines r10 (not live-in to b1)
        // and rbx (live-in to b1 via block_entry_locs) before jumping to b1.
        let mut vc2 = VCode::new();
        let v_dead = vc2.new_vreg(RegClass::Gpr64);
        let v_live = vc2.new_vreg(RegClass::Gpr64);
        let b0 = vc2.begin_block(0);
        vc2.push_inst(
            MKind::MovImm { size: GprSize::B64, imm: 0x1122_3344_5566_7788 },
            &[Operand::Def(v_dead, Constraint::AnyReg)],
        );
        vc2.push_inst(
            MKind::MovImm { size: GprSize::B64, imm: 99 },
            &[Operand::Def(v_live, Constraint::AnyReg)],
        );
        vc2.push_inst(MKind::Jmp { target: 1 }, &[]);
        vc2.end_block(b0, &[1]);
        let b1 = vc2.begin_block(0);
        vc2.push_inst(MKind::Ret, &[]);
        vc2.end_block(b1, &[]);
        vc2.finalize_preds();
        let alloc2 = AllocOutput {
            inst_op_start: vec![0, 1, 2, 2, 2],
            allocs: vec![p_r10, p_rbx],
            edits: vec![],
            spill_slots: Default::default(),
            clobbered_callee_saved: PRegSet::empty(),
            block_entry_start: vec![0, 0, 1],
            block_entry_locs: vec![(v_live, Loc::Reg(p_rbx))],
            stats: Default::default(),
        };
        assert!(is_dead_pure_const_in_block(&vc2, &alloc2, 0, 0, 3));
        assert!(!is_dead_pure_const_in_block(&vc2, &alloc2, 0, 1, 3));

        // Verify ActiveFlags skips duplicate cmp across fallthrough b0 -> b1.
        let mut af = None;
        assert!(!check_and_update_active_flags(&mut af, &vc, &alloc, Inst(2), &vc.insts[2].kind, false));
        assert!(af.is_some());
        assert!(check_and_update_active_flags(&mut af, &vc, &alloc, Inst(3), &vc.insts[3].kind, false));
    }
}
