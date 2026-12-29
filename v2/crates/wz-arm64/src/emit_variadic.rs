//! ARM64 C-variadic prologue/epilogue/`VaStart` emission helpers.

use crate::enc::{
    A64Inst, AddSubOp, AddrMode, Assembler, FpMemSize, Gpr, LdStOp, PairMode, PairOp, Size,
    VReg, materialize_imm64,
};
use crate::frame::FrameLayout;
use crate::vcode::VariadicInfo;

const X16: Gpr = Gpr::new(16);
const X17: Gpr = Gpr::new(17);

/// Windows ARM64 variadic pre-prologue: reserves 64 bytes right below caller's stack args
/// and homes `x0..x7` contiguously so `va_list` (`char*`) walks registers into stack args.
pub(super) fn emit_win_varargs_home_prologue(a: &mut Assembler, variadic: Option<VariadicInfo>) {
    if let Some(VariadicInfo::WindowsArm64 { .. }) = variadic {
        a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, Gpr::SP, Gpr::SP, 64));
        for pair in 0..4u8 {
            let r0 = Gpr::new(pair * 2);
            let r1 = Gpr::new(pair * 2 + 1);
            a.emit(A64Inst::LoadStorePair {
                op: PairOp::StpX,
                rt: r0,
                rt2: r1,
                rn: Gpr::SP,
                mode: PairMode::Offset,
                offset: i16::from(pair) * 16,
            });
        }
    }
}

/// Windows ARM64 variadic post-epilogue: releases the 64-byte register home area before `ret`.
pub(super) fn emit_win_varargs_home_epilogue(a: &mut Assembler, layout: &FrameLayout) {
    if layout.win_varargs_home_size > 0 {
        a.emit(A64Inst::add_imm(
            AddSubOp::Add,
            Size::X,
            Gpr::SP,
            Gpr::SP,
            layout.win_varargs_home_size as u16,
        ));
    }
}

/// Linux AAPCS64 variadic register-save prologue emitted immediately after `prologue()`:
/// saves unused `x{ngrn}..x7` and `q{nsrn}..q7` into `save_obj`.
pub(super) fn emit_linux_varargs_save(
    a: &mut Assembler,
    variadic: Option<VariadicInfo>,
    layout: &FrameLayout,
) {
    let Some(VariadicInfo::LinuxAapcs64 {
        fixed_ngrn,
        fixed_nsrn,
        save_obj,
        vr_bytes,
        gr_bytes,
        ..
    }) = variadic
    else {
        return;
    };
    let base = layout.obj_offsets[save_obj as usize];
    let vr_top = base + u64::from(vr_bytes);
    let gr_top = vr_top + u64::from(gr_bytes);

    // Save unused GP argument registers `x{fixed_ngrn}..x7` at `[sp + gr_top - (8 - i)*8]`.
    for i in fixed_ngrn..8 {
        let off = gr_top - u64::from(8 - i) * 8;
        emit_str_sp_x(a, Gpr::new(i), off);
    }
    // Save unused VR argument registers `q{fixed_nsrn}..q7` at `[sp + vr_top - (8 - i)*16]`.
    for i in fixed_nsrn..8 {
        let off = vr_top - u64::from(8 - i) * 16;
        emit_str_sp_q(a, VReg::new(i), off);
    }
}

fn emit_add_imm_u64(a: &mut Assembler, dst: Gpr, base: Gpr, off: u64) {
    if off == 0 {
        if dst != base {
            a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, dst, base, 0));
        }
    } else if off < 4096 {
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, dst, base, off as u16));
    } else {
        for &inst in materialize_imm64(X17, off, Size::X).iter() {
            a.emit(inst);
        }
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, dst, base, X17));
    }
}

fn emit_str_sp_x(a: &mut Assembler, rt: Gpr, off: u64) {
    if off < 4096 * 8 && off.is_multiple_of(8) {
        a.emit(A64Inst::LoadStore {
            op: LdStOp::StrX,
            rt,
            rn: Gpr::SP,
            mode: AddrMode::Scaled(off as u32),
        });
    } else {
        emit_add_imm_u64(a, X16, Gpr::SP, off);
        a.emit(A64Inst::LoadStore {
            op: LdStOp::StrX,
            rt,
            rn: X16,
            mode: AddrMode::Scaled(0),
        });
    }
}

fn emit_str_sp_q(a: &mut Assembler, rt: VReg, off: u64) {
    if off < 4096 * 16 && off.is_multiple_of(16) {
        a.emit(A64Inst::LoadStoreFp {
            load: false,
            size: FpMemSize::Q,
            rt,
            rn: Gpr::SP,
            mode: AddrMode::Scaled(off as u32),
        });
    } else {
        emit_add_imm_u64(a, X16, Gpr::SP, off);
        a.emit(A64Inst::LoadStoreFp {
            load: false,
            size: FpMemSize::Q,
            rt,
            rn: X16,
            mode: AddrMode::Scaled(0),
        });
    }
}

/// Emits `MKind::VaStart` initializing the `va_list` storage pointed to by `ptr`.
pub(super) fn emit_va_start(
    a: &mut Assembler,
    ptr: Gpr,
    variadic: Option<VariadicInfo>,
    layout: &FrameLayout,
) {
    let Some(info) = variadic else {
        return;
    };
    match info {
        VariadicInfo::DarwinAapcs64 { fixed_stack_off } => {
            // Apple Darwin: `*ptr = x29 + 16 + fixed_stack_off`.
            let off = 16u64 + u64::from(fixed_stack_off);
            emit_add_imm_u64(a, X16, Gpr::FP, off);
            a.emit(A64Inst::LoadStore {
                op: LdStOp::StrX,
                rt: X16,
                rn: ptr,
                mode: AddrMode::Scaled(0),
            });
        }
        VariadicInfo::WindowsArm64 {
            fixed_ngrn,
            fixed_stack_off,
        } => {
            // Windows ARM64: homed `x0..x7` live at `[x29 + 16 .. x29 + 80)`, followed
            // contiguously by incoming stack args at `[x29 + 80 ..]`.
            let off = if fixed_ngrn < 8 {
                16u64 + u64::from(fixed_ngrn) * 8
            } else {
                80u64 + u64::from(fixed_stack_off)
            };
            emit_add_imm_u64(a, X16, Gpr::FP, off);
            a.emit(A64Inst::LoadStore {
                op: LdStOp::StrX,
                rt: X16,
                rn: ptr,
                mode: AddrMode::Scaled(0),
            });
        }
        VariadicInfo::LinuxAapcs64 {
            fixed_ngrn,
            fixed_nsrn,
            fixed_stack_off,
            save_obj,
            vr_bytes,
            gr_bytes,
        } => {
            // struct __va_list {
            //   void *__stack;  // +0  = x29 + 16 + fixed_stack_off
            //   void *__gr_top; // +8  = sp + base + vr_bytes + gr_bytes
            //   void *__vr_top; // +16 = sp + base + vr_bytes
            //   int   __gr_offs;// +24 = -((8 - fixed_ngrn) * 8)
            //   int   __vr_offs;// +28 = -((8 - fixed_nsrn) * 16)
            // }
            let base = layout.obj_offsets[save_obj as usize];
            let vr_top = base + u64::from(vr_bytes);
            let gr_top = vr_top + u64::from(gr_bytes);
            let stack_off = 16u64 + u64::from(fixed_stack_off);
            let gr_offs = -(i32::from(8 - fixed_ngrn) * 8);
            let vr_offs = -(i32::from(8 - fixed_nsrn) * 16);

            emit_add_imm_u64(a, X16, Gpr::FP, stack_off);
            a.emit(A64Inst::LoadStore {
                op: LdStOp::StrX,
                rt: X16,
                rn: ptr,
                mode: AddrMode::Scaled(0),
            });
            emit_add_imm_u64(a, X16, Gpr::SP, gr_top);
            a.emit(A64Inst::LoadStore {
                op: LdStOp::StrX,
                rt: X16,
                rn: ptr,
                mode: AddrMode::Scaled(8),
            });
            emit_add_imm_u64(a, X16, Gpr::SP, vr_top);
            a.emit(A64Inst::LoadStore {
                op: LdStOp::StrX,
                rt: X16,
                rn: ptr,
                mode: AddrMode::Scaled(16),
            });
            for &inst in materialize_imm64(X16, u64::from(gr_offs as u32), Size::W).iter() {
                a.emit(inst);
            }
            a.emit(A64Inst::LoadStore {
                op: LdStOp::StrW,
                rt: X16,
                rn: ptr,
                mode: AddrMode::Scaled(24),
            });
            for &inst in materialize_imm64(X16, u64::from(vr_offs as u32), Size::W).iter() {
                a.emit(inst);
            }
            a.emit(A64Inst::LoadStore {
                op: LdStOp::StrW,
                rt: X16,
                rn: ptr,
                mode: AddrMode::Scaled(28),
            });
        }
    }
}
