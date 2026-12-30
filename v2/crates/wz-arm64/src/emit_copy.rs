//! Dynamic-length inline `memcpy` emission (`0..=128` bytes inline via NEON `ldp`/`stp`,
//! falling back to libc `memcpy` for `len > 128`) and frameless `__wz_copy_dyn_32` stub
//! (`0..=512` bytes inline with a 64B NEON loop + tail for `129..=512`).

use wz_obj::{UNWIND_ARM64_MODE_FRAMELESS, UnwindRecord, WinArm64UnwindData};
use wz_target::ObjectFormat;

use crate::enc::{
    A64Inst, AddSubOp, AddrMode, Assembler, Cond, FpMemSize, Gpr, Label, LdStOp, PairMode,
    RegExtend, Size, SymRef, VReg,
};
use crate::{CodegenError, OutlinedFunction};

const X16: Gpr = Gpr::IP0;
const X17: Gpr = Gpr::IP1;

/// Emits a fast dynamic-length `memcpy(dst, src, len)` inline:
/// - `0`: immediate exit
/// - `1..=3`: branchless 3-byte overlapping copy
/// - `4..=7`, `8..=15`, `16..=32`: two overlapping loads before two stores
/// - `33..=64`: two overlapping 32-byte NEON `ldp q`/`stp q` pairs (`q0..q3`)
/// - `65..=128`: four overlapping 32-byte NEON `ldp q`/`stp q` pairs (`q0..q7`)
/// - `129..=512` (frameless stub, `tail_branch = true`): 64-byte NEON `ldp q`/`stp q` loop
///   + overlapping 64-byte tail (preserves `dst` in `x0`)
/// - `> 512` (frameless stub) or `> 128` (inline / `memmove`): tail-branch or call to libc
///   with `x0..x2` untouched
///
/// Relies on AAPCS64 caller-saved volatile registers `x3..x5`, `x16..x17`, `q0..q7`.
pub(crate) fn emit_copy_dyn_32_body(
    a: &mut Assembler,
    dst: Gpr,
    src: Gpr,
    len: Gpr,
    sym: SymRef,
    tail_branch: bool,
    non_invoke_call_labels: Option<&mut Vec<Label>>,
) {
    let q0 = VReg::new(0);
    let q1 = VReg::new(1);
    let q2 = VReg::new(2);
    let q3 = VReg::new(3);
    let q4 = VReg::new(4);
    let q5 = VReg::new(5);
    let q6 = VReg::new(6);
    let q7 = VReg::new(7);
    let t3 = Gpr::new(3);
    let t4 = Gpr::new(4);
    let t5 = Gpr::new(5);

    let done = a.new_label();
    let gt32 = a.new_label();
    let gt64 = a.new_label();
    let slow = a.new_label();
    let ge8 = a.new_label();
    let ge4 = a.new_label();
    let ge16 = a.new_label();

    // Binary split at 8B: 1..=3B falls straight through with 0 taken branches and skips `cmp #32`;
    // 4..=7B and 8..=15B take 1 branch and skip `cmp #32`; 16..=32B and >32B check `#32` under `ge16`.
    a.cbz(Size::X, len, done);
    a.emit(A64Inst::cmp_imm(Size::X, len, 8));
    a.b_cond(Cond::Hs, ge8);
    a.emit(A64Inst::cmp_imm(Size::X, len, 4));
    a.b_cond(Cond::Hs, ge4);

    // 1..=3 bytes: branchless 3-byte overlapping copy (offsets 0, len>>1, len-1).
    a.emit(A64Inst::ldst(LdStOp::Ldrb, t3, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::lsr_imm(Size::X, X16, len, 1));
    a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, X17, len, 1));
    a.emit(A64Inst::ldst(
        LdStOp::Ldrb,
        t4,
        src,
        AddrMode::Reg {
            rm: X16,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(
        LdStOp::Ldrb,
        t5,
        src,
        AddrMode::Reg {
            rm: X17,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(LdStOp::Strb, t3, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::ldst(
        LdStOp::Strb,
        t4,
        dst,
        AddrMode::Reg {
            rm: X16,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    a.emit(A64Inst::ldst(
        LdStOp::Strb,
        t5,
        dst,
        AddrMode::Reg {
            rm: X17,
            extend: RegExtend::Lsl,
            shifted: false,
        },
    ));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 4..=7 bytes: two overlapping 4B loads before two 4B stores.
    a.bind(ge4);
    a.emit(A64Inst::ldst(LdStOp::LdrW, X16, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, src, len));
    a.emit(A64Inst::ldst(LdStOp::LdrW, X17, X17, AddrMode::Unscaled(-4)));
    a.emit(A64Inst::ldst(LdStOp::StrW, X16, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, dst, len));
    a.emit(A64Inst::ldst(LdStOp::StrW, X17, X16, AddrMode::Unscaled(-4)));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 8..=15 bytes: two overlapping 8B loads before two 8B stores.
    a.bind(ge8);
    a.emit(A64Inst::cmp_imm(Size::X, len, 16));
    a.b_cond(Cond::Hs, ge16);
    a.emit(A64Inst::ldst(LdStOp::LdrX, X16, src, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, src, len));
    a.emit(A64Inst::ldst(LdStOp::LdrX, X17, X17, AddrMode::Unscaled(-8)));
    a.emit(A64Inst::ldst(LdStOp::StrX, X16, dst, AddrMode::Scaled(0)));
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, dst, len));
    a.emit(A64Inst::ldst(LdStOp::StrX, X17, X16, AddrMode::Unscaled(-8)));
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 16..=32 bytes: two overlapping 16B NEON loads before two 16B stores.
    a.bind(ge16);
    a.emit(A64Inst::cmp_imm(Size::X, len, 32));
    a.b_cond(Cond::Hi, gt32);
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::Q,
        rt: q0,
        rn: src,
        mode: AddrMode::Scaled(0),
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
    a.emit(A64Inst::LoadStoreFp {
        load: true,
        size: FpMemSize::Q,
        rt: q1,
        rn: X16,
        mode: AddrMode::Unscaled(-16),
    });
    a.emit(A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: q0,
        rn: dst,
        mode: AddrMode::Scaled(0),
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
    a.emit(A64Inst::LoadStoreFp {
        load: false,
        size: FpMemSize::Q,
        rt: q1,
        rn: X17,
        mode: AddrMode::Unscaled(-16),
    });
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 33..=128 bytes: overlapping NEON `ldp q`/`stp q` without calling libc `memcpy`.
    a.bind(gt32);
    a.emit(A64Inst::cmp_imm(Size::X, len, 128));
    a.b_cond(Cond::Hi, slow);
    a.emit(A64Inst::cmp_imm(Size::X, len, 64));
    a.b_cond(Cond::Hi, gt64);

    // 33..=64 bytes: two overlapping 32B NEON pairs.
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q0,
        rt2: q1,
        rn: src,
        mode: PairMode::Offset,
        offset: 0,
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q2,
        rt2: q3,
        rn: X16,
        mode: PairMode::Offset,
        offset: -32,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q0,
        rt2: q1,
        rn: dst,
        mode: PairMode::Offset,
        offset: 0,
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q2,
        rt2: q3,
        rn: X17,
        mode: PairMode::Offset,
        offset: -32,
    });
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // 65..=128 bytes: four overlapping 32B NEON pairs.
    a.bind(gt64);
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q0,
        rt2: q1,
        rn: src,
        mode: PairMode::Offset,
        offset: 0,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q2,
        rt2: q3,
        rn: src,
        mode: PairMode::Offset,
        offset: 32,
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q4,
        rt2: q5,
        rn: X16,
        mode: PairMode::Offset,
        offset: -64,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: true,
        size: FpMemSize::Q,
        rt: q6,
        rt2: q7,
        rn: X16,
        mode: PairMode::Offset,
        offset: -32,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q0,
        rt2: q1,
        rn: dst,
        mode: PairMode::Offset,
        offset: 0,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q2,
        rt2: q3,
        rn: dst,
        mode: PairMode::Offset,
        offset: 32,
    });
    a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q4,
        rt2: q5,
        rn: X17,
        mode: PairMode::Offset,
        offset: -64,
    });
    a.emit(A64Inst::LoadStorePairFp {
        load: false,
        size: FpMemSize::Q,
        rt: q6,
        rt2: q7,
        rn: X17,
        mode: PairMode::Offset,
        offset: -32,
    });
    if tail_branch {
        a.emit(A64Inst::ret());
    } else {
        a.b(done);
    }

    // len > 128:
    // - Frameless `__wz_copy_dyn_32` stub (`tail_branch = true`, non-overlapping `memcpy`):
    //   64B NEON `ldp`/`stp` loop + overlapping 64B tail for `129..=512` (preserving `x0`),
    //   falling out to `b memcpy` for `len > 512` with `x0..x2` untouched.
    // - Inline callers (`tail_branch = false`, including overlap-safe `memmove`): `bl sym`.
    a.bind(slow);
    if tail_branch {
        let memcpy_fallback = a.new_label();
        let loop64 = a.new_label();
        a.emit(A64Inst::cmp_imm(Size::X, len, 512));
        a.b_cond(Cond::Hi, memcpy_fallback);
        // End pointers (`src + len`, `dst + len`) for the final overlapping 64B tail.
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X16, src, len));
        a.emit(A64Inst::add_reg(AddSubOp::Add, Size::X, X17, dst, len));
        // Loop cursors: `t3 = dst_p`, `t4 = src_p`, `t5 = len - 64` (keeps `x0` intact).
        a.emit(A64Inst::mov(Size::X, t3, dst));
        a.emit(A64Inst::mov(Size::X, t4, src));
        a.emit(A64Inst::add_imm(AddSubOp::Sub, Size::X, t5, len, 64));

        a.bind(loop64);
        emit_pair_q(a, true, q0, q1, t4, 0);
        emit_pair_q(a, true, q2, q3, t4, 32);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, t4, t4, 64));
        emit_pair_q(a, false, q0, q1, t3, 0);
        emit_pair_q(a, false, q2, q3, t3, 32);
        a.emit(A64Inst::add_imm(AddSubOp::Add, Size::X, t3, t3, 64));
        a.emit(A64Inst::add_imm(AddSubOp::Subs, Size::X, t5, t5, 64));
        a.b_cond(Cond::Hi, loop64);

        // Overlapping 64B tail `[len - 64 .. len)` (safe for non-overlapping `memcpy`).
        emit_pair_q(a, true, q0, q1, X16, -64);
        emit_pair_q(a, true, q2, q3, X16, -32);
        emit_pair_q(a, false, q0, q1, X17, -64);
        emit_pair_q(a, false, q2, q3, X17, -32);
        a.emit(A64Inst::ret());

        a.bind(memcpy_fallback);
        a.b_sym(sym, 0);
    } else {
        if let Some(labels) = non_invoke_call_labels {
            let lbl = a.new_label();
            a.bind(lbl);
            labels.push(lbl);
        }
        a.bl_sym(sym, 0);
    }

    a.bind(done);
    if tail_branch {
        a.emit(A64Inst::ret());
    }
}

fn emit_pair_q(a: &mut Assembler, load: bool, rt: VReg, rt2: VReg, rn: Gpr, offset: i16) {
    a.emit(A64Inst::LoadStorePairFp {
        load,
        size: FpMemSize::Q,
        rt,
        rt2,
        rn,
        mode: PairMode::Offset,
        offset,
    });
}

/// Emits the shared frameless module-local `__wz_copy_dyn_32` helper stub:
/// handles `0..=512` byte copies inline (with a 64B NEON `ldp`/`stp` loop + tail for
/// `129..=512`) and tail-branches (`b memcpy`) for `len > 512`, preserving `x0` and `x30`
/// with zero stack frame.
pub(crate) fn emit_copy_dyn_32_stub(
    format: ObjectFormat,
    sym: SymRef,
    memcpy_sym: SymRef,
) -> Result<OutlinedFunction, CodegenError> {
    let mut a = Assembler::new();
    emit_copy_dyn_32_body(
        &mut a,
        Gpr::new(0),
        Gpr::new(1),
        Gpr::new(2),
        memcpy_sym,
        true,
        None,
    );
    let asm = a
        .finish()
        .map_err(|err| CodegenError::new(format!("wz-arm64: __wz_copy_dyn_32 asm error: {err:?}")))?;
    let relocs = asm.obj_relocs_for(format);
    let unwind = match format {
        ObjectFormat::MachO => UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAMELESS,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        },
        ObjectFormat::Elf => UnwindRecord::DwarfCfi {
            cfi_ops: Vec::new(),
            lsda: None,
            personality: None,
        },
        ObjectFormat::Coff => UnwindRecord::WinArm64Unwind {
            packed_or_xdata: WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: Vec::new(),
                unwind_codes: vec![0xE4], // END
            },
            handler: None,
            seh_func_info: None,
        },
        ObjectFormat::Wasm => {
            return Err(CodegenError::unsupported("Wasm object format in wz-arm64"));
        }
    };
    Ok(OutlinedFunction {
        sym,
        name: "__wz_copy_dyn_32".to_owned(),
        bytes: asm.code,
        relocs,
        align: asm.align.max(4),
        unwind,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::encode;

    const SRC_BASE: u64 = 0x1000_0000;
    const DST_BASE: u64 = 0x2000_0000;
    const GUARD: usize = 16;

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    enum SimOutcome {
        Returned,
        TailCallMemcpy,
    }

    fn sign_ext(val: u32, bits: u32) -> i64 {
        let shift = 64 - bits;
        ((u64::from(val) << shift) as i64) >> shift
    }

    fn assert_caller_saved_gpr(r: usize) {
        assert!(r <= 17, "frameless stub must only write x0..x17, wrote x{r}");
    }

    fn assert_caller_saved_vreg(v: usize) {
        assert!(v <= 7 || (16..=30).contains(&v), "frameless stub wrote callee-saved v{v}");
    }

    fn read_mem(src: &[u8], len: usize, addr: u64, size: usize) -> &[u8] {
        let lo = SRC_BASE + GUARD as u64;
        let hi = lo + len as u64;
        assert!(addr >= lo && addr + size as u64 <= hi, "OOB read at {addr:#x} len={len}");
        let off = (addr - SRC_BASE) as usize;
        &src[off..off + size]
    }

    fn write_mem(dst: &mut [u8], len: usize, addr: u64, bytes: &[u8]) {
        let lo = DST_BASE + GUARD as u64;
        let hi = lo + len as u64;
        assert!(addr >= lo && addr + bytes.len() as u64 <= hi, "OOB write at {addr:#x} len={len}");
        let off = (addr - DST_BASE) as usize;
        dst[off..off + bytes.len()].copy_from_slice(bytes);
    }

    fn sim_stub(
        words: &[u32],
        reloc_off: usize,
        src: &[u8],
        dst: &mut [u8],
        len: usize,
    ) -> (SimOutcome, [u64; 31]) {
        let mut x = [0u64; 31];
        let mut q = [[0u8; 16]; 32];
        let (mut flag_z, mut flag_c) = (false, false);
        x[0] = DST_BASE + GUARD as u64;
        x[1] = SRC_BASE + GUARD as u64;
        x[2] = len as u64;
        let mut pc = 0usize;
        for _ in 0..2_000 {
            let w = words[pc / 4];
            if w == 0xD65F_03C0 {
                return (SimOutcome::Returned, x);
            } else if (w & 0xFC00_0000) == 0x1400_0000 {
                if pc == reloc_off {
                    return (SimOutcome::TailCallMemcpy, x);
                }
                let disp = sign_ext(w & 0x03ff_ffff, 26) * 4;
                pc = (pc as isize + disp as isize) as usize;
                continue;
            } else if (w & 0xFF00_0010) == 0x5400_0000 {
                let taken = match w & 0xf {
                    2 => flag_c,
                    8 => flag_c && !flag_z,
                    c => panic!("unexpected b.cond {c} at pc={pc}"),
                };
                if taken {
                    let disp = sign_ext((w >> 5) & 0x7_ffff, 19) * 4;
                    pc = (pc as isize + disp as isize) as usize;
                    continue;
                }
            } else if (w & 0xFF00_0000) == 0xB400_0000 {
                if x[(w & 31) as usize] == 0 {
                    let disp = sign_ext((w >> 5) & 0x7_ffff, 19) * 4;
                    pc = (pc as isize + disp as isize) as usize;
                    continue;
                }
            } else if (w & 0x9FC0_0000) == 0x9100_0000 {
                let is_sub = ((w >> 30) & 1) != 0;
                let sets_flags = ((w >> 29) & 1) != 0;
                let imm = u64::from((w >> 10) & 0xfff);
                let rn = ((w >> 5) & 31) as usize;
                let rd = (w & 31) as usize;
                let (res, c_out) = if is_sub {
                    let (r, borrow) = x[rn].overflowing_sub(imm);
                    (r, !borrow)
                } else {
                    x[rn].overflowing_add(imm)
                };
                if sets_flags {
                    flag_z = res == 0;
                    flag_c = c_out;
                }
                if rd != 31 {
                    assert_caller_saved_gpr(rd);
                    x[rd] = res;
                }
            } else if (w & 0xFFE0_FC00) == 0x8B00_0000 {
                let (rm, rn, rd) = (
                    ((w >> 16) & 31) as usize,
                    ((w >> 5) & 31) as usize,
                    (w & 31) as usize,
                );
                assert_caller_saved_gpr(rd);
                x[rd] = x[rn].wrapping_add(x[rm]);
            } else if (w & 0xFFE0_FFE0) == 0xAA00_03E0 {
                let (rm, rd) = (((w >> 16) & 31) as usize, (w & 31) as usize);
                assert_caller_saved_gpr(rd);
                x[rd] = x[rm];
            } else if (w & 0xFFC0_0000) == 0xD340_0000 {
                assert_eq!((w >> 10) & 63, 63, "unexpected ubfm imms");
                let (immr, rn, rd) = ((w >> 16) & 63, ((w >> 5) & 31) as usize, (w & 31) as usize);
                assert_caller_saved_gpr(rd);
                x[rd] = x[rn] >> immr;
            } else if (w & 0xFF80_0000) == 0xAD00_0000 {
                let is_load = ((w >> 22) & 1) != 0;
                let off = sign_ext((w >> 15) & 0x7f, 7) * 16;
                let (rt2, rn, rt) = (
                    ((w >> 10) & 31) as usize,
                    ((w >> 5) & 31) as usize,
                    (w & 31) as usize,
                );
                let addr = (x[rn] as i64).wrapping_add(off) as u64;
                if is_load {
                    assert_caller_saved_vreg(rt);
                    assert_caller_saved_vreg(rt2);
                    q[rt].copy_from_slice(read_mem(src, len, addr, 16));
                    q[rt2].copy_from_slice(read_mem(src, len, addr + 16, 16));
                } else {
                    write_mem(dst, len, addr, &q[rt]);
                    write_mem(dst, len, addr + 16, &q[rt2]);
                }
            } else {
                let is_scaled = (w & 0x3B00_0000) == 0x3900_0000;
                let is_unscaled = (w & 0x3B20_0C00) == 0x3800_0000;
                let is_reg = (w & 0x3B20_0C00) == 0x3820_0800;
                assert!(is_scaled || is_unscaled || is_reg, "unhandled A64 {w:#010x} at pc={pc}");
                let (op_size, is_fp, opc) = ((w >> 30) & 3, ((w >> 26) & 1) != 0, (w >> 22) & 3);
                let (rn, rt) = (((w >> 5) & 31) as usize, (w & 31) as usize);
                let (bytes, is_load) = if is_fp {
                    assert_eq!(op_size, 0);
                    (16usize, (opc & 1) != 0)
                } else {
                    (1usize << op_size, opc == 1)
                };
                let addr = if is_scaled {
                    x[rn] + u64::from((w >> 10) & 0xfff) * bytes as u64
                } else if is_unscaled {
                    (x[rn] as i64).wrapping_add(sign_ext((w >> 12) & 0x1ff, 9)) as u64
                } else {
                    x[rn].wrapping_add(x[((w >> 16) & 31) as usize])
                };
                if is_fp {
                    if is_load {
                        assert_caller_saved_vreg(rt);
                        q[rt].copy_from_slice(read_mem(src, len, addr, 16));
                    } else {
                        write_mem(dst, len, addr, &q[rt]);
                    }
                } else if is_load {
                    assert_caller_saved_gpr(rt);
                    let mut buf = [0u8; 8];
                    buf[..bytes].copy_from_slice(read_mem(src, len, addr, bytes));
                    x[rt] = u64::from_le_bytes(buf);
                } else {
                    write_mem(dst, len, addr, &x[rt].to_le_bytes()[..bytes]);
                }
            }
            pc += 4;
        }
        panic!("stub simulation exceeded step budget for len={len}");
    }

    #[test]
    fn copy_dyn_32_stub_handles_129_to_512_loop_tail_and_falls_back_above_512() {
        let stub = emit_copy_dyn_32_stub(ObjectFormat::MachO, SymRef(10), SymRef(3))
            .expect("stub must assemble cleanly");
        assert!(stub.bytes.len().is_multiple_of(4));
        assert_eq!(stub.relocs.len(), 1);
        let reloc_off = stub.relocs[0].offset as usize;
        let words: Vec<u32> = stub
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();

        assert!(words.contains(&encode(&A64Inst::cmp_imm(Size::X, Gpr::new(2), 512))));
        assert!(words.contains(&encode(&A64Inst::add_imm(
            AddSubOp::Subs,
            Size::X,
            Gpr::new(5),
            Gpr::new(5),
            64,
        ))));
        assert!(words.contains(&encode(&A64Inst::ret())));
        assert_eq!(words[reloc_off / 4], encode(&A64Inst::B { offset: 0 }));

        // Inline (`tail_branch = false`) callers stay at the 128B cutoff (overlap-safe & compact).
        let mut inline_asm = Assembler::new();
        emit_copy_dyn_32_body(
            &mut inline_asm,
            Gpr::new(0),
            Gpr::new(1),
            Gpr::new(2),
            SymRef(3),
            false,
            None,
        );
        let inline_out = inline_asm.finish().expect("inline body must assemble");
        let inline_words: Vec<u32> = inline_out
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert!(inline_words.contains(&encode(&A64Inst::cmp_imm(Size::X, Gpr::new(2), 128))));
        assert!(!inline_words.contains(&encode(&A64Inst::cmp_imm(Size::X, Gpr::new(2), 512))));

        for len in [
            0usize, 1, 2, 3, 4, 7, 8, 15, 16, 32, 33, 64, 65, 127, 128, 129, 130, 172, 191, 192,
            193, 202, 255, 256, 257, 384, 511, 512, 513, 1024,
        ] {
            let mut src = vec![0xEEu8; len + 2 * GUARD];
            for (i, b) in src[GUARD..GUARD + len].iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37).wrapping_add(13)) & 0xff) as u8;
            }
            let mut dst = vec![0xA5u8; len + 2 * GUARD];
            dst[GUARD..GUARD + len].fill(0x5A);

            let (outcome, regs) = sim_stub(&words, reloc_off, &src, &mut dst, len);
            assert_eq!(dst[..GUARD], [0xA5u8; GUARD], "leading guard clobbered len={len}");
            assert_eq!(dst[GUARD + len..], [0xA5u8; GUARD], "trailing guard clobbered len={len}");
            assert_eq!(regs[0], DST_BASE + GUARD as u64, "x0 not preserved len={len}");
            if len <= 512 {
                assert_eq!(outcome, SimOutcome::Returned, "expected inline return len={len}");
                assert_eq!(dst[GUARD..GUARD + len], src[GUARD..GUARD + len], "mismatch len={len}");
            } else {
                assert_eq!(outcome, SimOutcome::TailCallMemcpy, "expected memcpy tail len={len}");
                assert_eq!(regs[1], SRC_BASE + GUARD as u64, "x1 clobbered before memcpy");
                assert_eq!(regs[2], len as u64, "x2 clobbered before memcpy");
                assert!(dst[GUARD..GUARD + len].iter().all(|&b| b == 0x5A));
            }
        }
    }
}
