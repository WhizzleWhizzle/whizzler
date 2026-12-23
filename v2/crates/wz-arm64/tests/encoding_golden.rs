//! Golden disassembly tests for the A64 encoder.
//!
//! Every case pairs an [`A64Inst`] with a hand-written expected disassembly
//! (llvm-objdump Apple syntax). Each group is encoded into one function,
//! wrapped in a Mach-O `.o` via `wz_obj::write_object`, and disassembled with
//! `llvm-objdump -d --mattr=+lse,+fullfp16,+dotprod,+crc`. The disassembler
//! output is checked in under `tests/goldens/<group>.txt`.
//!
//! Offline (default): encoded words must equal the golden words, and the
//! golden disassembly must equal each case's expectation.
//!
//! - `WZ_REGEN_GOLDENS=1`: re-run the disassembler and rewrite the goldens
//!   (then the offline checks run against the fresh goldens).
//! - `WZ_LIVE_DISASM=1`: re-run the disassembler and fail if its output
//!   differs from the checked-in goldens.
//!
//! The disassembler is located via `WZ_LLVM_OBJDUMP`, else the pinned
//! toolchain's `llvm-objdump`, else `llvm-objdump` on `PATH`.
//!
//! Expected-text templates: `PC+N` / `PC-N` expand to the absolute target
//! address `0x...` of a PC-relative operand (the instruction sits at
//! `4 * index`); `PAGE+N` expands to `(pc & !0xfff) + N * 4096`.

use std::path::{Path, PathBuf};
use std::process::Command;

use wz_arm64::enc::*;
use wz_obj::{
    DebugFormat, DefinedFunction, Linkage, ObjSymbolId, ObjectModule, ObjectOptions, SymbolDecl,
    SymbolKind, Visibility, write_object,
};
use wz_target::TargetSpec;

type Case = (A64Inst, &'static str);

const W: Size = Size::W;
const X: Size = Size::X;
const SP: Gpr = Gpr::SP;
const ZR: Gpr = Gpr::ZR;

fn r(n: u8) -> Gpr {
    x(n)
}

// ------------------------------------------------------------------ cases

fn int_arith() -> Vec<Case> {
    use AddSubOp::*;
    let imm = |op, size, rd, rn, imm12, lsl12| A64Inst::AddSubImm {
        op,
        size,
        rd,
        rn,
        imm12,
        lsl12,
    };
    let sh = |op, size, rd, rn, rm, shift, amount| A64Inst::AddSubShifted {
        op,
        size,
        rd,
        rn,
        rm,
        shift,
        amount,
    };
    let ext = |op, size, rd, rn, rm, extend, amount| A64Inst::AddSubExtended {
        op,
        size,
        rd,
        rn,
        rm,
        extend,
        amount,
    };
    let car = |op, size, rd, rn, rm| A64Inst::AddSubCarry { op, size, rd, rn, rm };
    vec![
        (imm(Add, X, r(0), r(1), 0, false), "add x0, x1, #0x0"),
        (imm(Add, X, r(0), r(1), 4095, false), "add x0, x1, #0xfff"),
        (imm(Add, X, r(0), r(1), 1, true), "add x0, x1, #0x1, lsl #12"),
        (imm(Add, X, r(30), r(29), 4095, true), "add x30, x29, #0xfff, lsl #12"),
        (imm(Add, W, r(3), r(4), 7, false), "add w3, w4, #0x7"),
        (imm(Add, X, SP, SP, 16, false), "add sp, sp, #0x10"),
        (imm(Sub, X, SP, SP, 4095, false), "sub sp, sp, #0xfff"),
        (imm(Sub, X, SP, SP, 1, true), "sub sp, sp, #0x1, lsl #12"),
        (imm(Add, X, r(29), SP, 0, false), "mov x29, sp"),
        (imm(Add, W, SP, r(1), 0, false), "mov wsp, w1"),
        (imm(Sub, W, r(5), r(6), 100, false), "sub w5, w6, #0x64"),
        (imm(Adds, X, r(0), r(1), 2, false), "adds x0, x1, #0x2"),
        (imm(Subs, X, r(0), SP, 2, false), "subs x0, sp, #0x2"),
        (imm(Subs, X, ZR, r(1), 42, false), "cmp x1, #0x2a"),
        (imm(Subs, W, ZR, r(1), 4095, false), "cmp w1, #0xfff"),
        (imm(Adds, X, ZR, r(2), 1, true), "cmn x2, #0x1, lsl #12"),
        (A64Inst::cmp_imm(X, SP, 0), "cmp sp, #0x0"),
        (A64Inst::cmn_imm(W, r(9), 5), "cmn w9, #0x5"),
        (sh(Add, X, r(0), r(1), r(2), Shift::Lsl, 0), "add x0, x1, x2"),
        (sh(Add, X, r(0), r(1), r(2), Shift::Lsl, 63), "add x0, x1, x2, lsl #63"),
        (sh(Add, W, r(0), r(1), r(2), Shift::Lsr, 31), "add w0, w1, w2, lsr #31"),
        (sh(Sub, X, r(10), r(11), r(12), Shift::Asr, 7), "sub x10, x11, x12, asr #7"),
        (sh(Adds, X, r(0), r(1), ZR, Shift::Lsl, 0), "adds x0, x1, xzr"),
        (sh(Subs, W, r(0), r(1), r(2), Shift::Lsl, 3), "subs w0, w1, w2, lsl #3"),
        (sh(Sub, X, r(0), ZR, r(2), Shift::Lsl, 0), "neg x0, x2"),
        (sh(Sub, W, r(0), ZR, r(2), Shift::Lsr, 4), "neg w0, w2, lsr #4"),
        (A64Inst::negs(X, r(1), r(3)), "negs x1, x3"),
        (A64Inst::cmp(X, r(1), r(2)), "cmp x1, x2"),
        (A64Inst::cmn(W, r(1), r(2)), "cmn w1, w2"),
        (sh(Subs, X, ZR, r(1), r(2), Shift::Asr, 63), "cmp x1, x2, asr #63"),
        (ext(Add, X, r(0), r(1), r(2), Extend::Uxtb, 0), "add x0, x1, w2, uxtb"),
        (ext(Add, X, r(0), r(1), r(2), Extend::Uxth, 1), "add x0, x1, w2, uxth #1"),
        (ext(Add, X, r(0), r(1), r(2), Extend::Uxtw, 2), "add x0, x1, w2, uxtw #2"),
        (ext(Add, X, r(0), r(1), r(2), Extend::Uxtx, 3), "add x0, x1, x2, uxtx #3"),
        (ext(Add, X, r(0), r(1), r(2), Extend::Sxtb, 4), "add x0, x1, w2, sxtb #4"),
        (ext(Sub, X, r(0), r(1), r(2), Extend::Sxth, 0), "sub x0, x1, w2, sxth"),
        (ext(Sub, X, r(0), r(1), r(2), Extend::Sxtw, 3), "sub x0, x1, w2, sxtw #3"),
        (ext(Sub, X, r(0), r(1), r(2), Extend::Sxtx, 0), "sub x0, x1, x2, sxtx"),
        (ext(Add, X, SP, SP, r(9), Extend::Uxtx, 0), "add sp, sp, x9"),
        (ext(Sub, X, SP, SP, r(9), Extend::Uxtx, 4), "sub sp, sp, x9, lsl #4"),
        (ext(Add, X, r(0), SP, r(3), Extend::Sxtw, 0), "add x0, sp, w3, sxtw"),
        (ext(Add, W, r(0), r(1), r(2), Extend::Uxtb, 0), "add w0, w1, w2, uxtb"),
        (ext(Adds, X, r(0), SP, r(2), Extend::Uxtx, 0), "adds x0, sp, x2"),
        (ext(Subs, X, ZR, r(1), r(2), Extend::Sxtw, 0), "cmp x1, w2, sxtw"),
        (car(CarryOp::Adc, X, r(0), r(1), r(2)), "adc x0, x1, x2"),
        (car(CarryOp::Adcs, W, r(0), r(1), r(2)), "adcs w0, w1, w2"),
        (car(CarryOp::Sbc, X, r(3), r(4), r(5)), "sbc x3, x4, x5"),
        (car(CarryOp::Sbcs, X, r(3), r(4), r(5)), "sbcs x3, x4, x5"),
        (A64Inst::mov(X, r(0), r(1)), "mov x0, x1"),
        (A64Inst::mov(W, r(7), r(30)), "mov w7, w30"),
        (A64Inst::mov(X, SP, r(29)), "mov sp, x29"),
        (A64Inst::mov(X, r(0), ZR), "mov x0, xzr"),
    ]
}

fn int_logic() -> Vec<Case> {
    use LogicOp::*;
    let sh = |op, size, rd, rn, rm, shift, amount| A64Inst::LogicalShifted {
        op,
        size,
        rd,
        rn,
        rm,
        shift,
        amount,
    };
    let li = |op, size, rd, rn, v| A64Inst::logic_imm(op, size, rd, rn, v).expect("bitmask");
    vec![
        (sh(And, X, r(0), r(1), r(2), Shift::Lsl, 0), "and x0, x1, x2"),
        (sh(Bic, X, r(0), r(1), r(2), Shift::Lsl, 1), "bic x0, x1, x2, lsl #1"),
        (sh(Orr, W, r(0), r(1), r(2), Shift::Lsr, 31), "orr w0, w1, w2, lsr #31"),
        (sh(Orn, X, r(0), r(1), r(2), Shift::Asr, 63), "orn x0, x1, x2, asr #63"),
        (sh(Eor, X, r(0), r(1), r(2), Shift::Ror, 13), "eor x0, x1, x2, ror #13"),
        (sh(Eon, W, r(0), r(1), r(2), Shift::Ror, 0), "eon w0, w1, w2, ror #0"),
        (sh(Ands, X, r(0), r(1), r(2), Shift::Lsl, 0), "ands x0, x1, x2"),
        (sh(Bics, X, r(0), r(1), r(2), Shift::Lsl, 0), "bics x0, x1, x2"),
        (A64Inst::tst(X, r(3), r(4)), "tst x3, x4"),
        (sh(Ands, W, ZR, r(3), r(4), Shift::Lsr, 2), "tst w3, w4, lsr #2"),
        (A64Inst::mvn(X, r(0), r(1)), "mvn x0, x1"),
        (sh(Orn, W, r(0), ZR, r(1), Shift::Lsl, 5), "mvn w0, w1, lsl #5"),
        (sh(Orr, X, r(0), ZR, r(1), Shift::Lsl, 3), "orr x0, xzr, x1, lsl #3"),
        (li(LogicImmOp::And, X, r(0), r(1), 0xff), "and x0, x1, #0xff"),
        (li(LogicImmOp::And, W, r(0), r(1), 0xff), "and w0, w1, #0xff"),
        (li(LogicImmOp::And, X, r(0), r(1), 1), "and x0, x1, #0x1"),
        (li(LogicImmOp::And, X, r(0), r(1), 0x8000_0000_0000_0000), "and x0, x1, #0x8000000000000000"),
        (li(LogicImmOp::And, X, r(0), r(1), 0x7fff_ffff_ffff_ffff), "and x0, x1, #0x7fffffffffffffff"),
        (li(LogicImmOp::And, X, r(0), r(1), 0xffff_ffff_ffff_fffe), "and x0, x1, #0xfffffffffffffffe"),
        (li(LogicImmOp::Orr, X, r(0), r(1), 0x5555_5555_5555_5555), "orr x0, x1, #0x5555555555555555"),
        (li(LogicImmOp::Eor, X, r(0), r(1), 0xaaaa_aaaa_aaaa_aaaa), "eor x0, x1, #0xaaaaaaaaaaaaaaaa"),
        (li(LogicImmOp::Eor, W, r(0), r(1), 0x8000_0001), "eor w0, w1, #0x80000001"),
        (li(LogicImmOp::Orr, W, r(0), r(1), 0x0f0f_0f0f), "orr w0, w1, #0xf0f0f0f"),
        (li(LogicImmOp::And, X, r(0), r(1), 0x00ff_00ff_00ff_00ff), "and x0, x1, #0xff00ff00ff00ff"),
        (li(LogicImmOp::And, X, r(0), r(1), 0xffff_0000_0000_ffff), "and x0, x1, #0xffff00000000ffff"),
        (li(LogicImmOp::And, X, r(0), r(1), 0x0000_0ff0_0000_0000), "and x0, x1, #0xff000000000"),
        (li(LogicImmOp::Ands, X, r(0), r(1), 0x3c), "ands x0, x1, #0x3c"),
        (li(LogicImmOp::Ands, W, ZR, r(1), 0x8), "tst w1, #0x8"),
        (li(LogicImmOp::And, X, SP, r(1), 0xffff_ffff_ffff_fff0), "and sp, x1, #0xfffffffffffffff0"),
        (li(LogicImmOp::Orr, X, r(0), ZR, 0x5555_5555_5555_5555), "mov x0, #0x5555555555555555"),
        (li(LogicImmOp::Orr, W, r(0), ZR, 0xff00_ff00), "mov w0, #-0xff0100"),
        (li(LogicImmOp::Orr, X, r(0), ZR, 0xff), "orr x0, xzr, #0xff"),
        (li(LogicImmOp::Orr, X, SP, ZR, 0x0f0f_0f0f_0f0f_0f0f), "mov sp, #0xf0f0f0f0f0f0f0f"),
    ]
}

fn int_move() -> Vec<Case> {
    use MovWideOp::*;
    let m = |op, size, rd, imm16, shift| A64Inst::MovWide {
        op,
        size,
        rd,
        imm16,
        shift,
    };
    vec![
        (m(Movz, X, r(0), 0, 0), "mov x0, #0x0"),
        (m(Movz, X, r(0), 0xffff, 0), "mov x0, #0xffff"),
        (m(Movz, X, r(0), 1, 16), "mov x0, #0x10000"),
        (m(Movz, X, r(1), 0xffff, 48), "mov x1, #-0x1000000000000"),
        (m(Movz, X, r(1), 0x1234, 32), "mov x1, #0x123400000000"),
        (m(Movz, W, r(2), 0xffff, 16), "mov w2, #-0x10000"),
        (m(Movz, X, r(1), 0, 16), "movz x1, #0x0, lsl #16"),
        (m(Movn, X, r(0), 0, 0), "mov x0, #-0x1"),
        (m(Movn, X, r(0), 0x1234, 0), "mov x0, #-0x1235"),
        (m(Movn, W, r(0), 0, 0), "mov w0, #-0x1"),
        (m(Movn, W, r(0), 0xffff, 0), "movn w0, #0xffff"),
        (m(Movn, X, r(3), 0xffff, 48), "mov x3, #0xffffffffffff"),
        (m(Movk, X, r(0), 0, 0), "movk x0, #0x0"),
        (m(Movk, X, r(0), 0xbeef, 16), "movk x0, #0xbeef, lsl #16"),
        (m(Movk, X, r(0), 0xdead, 32), "movk x0, #0xdead, lsl #32"),
        (m(Movk, X, r(30), 0xffff, 48), "movk x30, #0xffff, lsl #48"),
        (m(Movk, W, r(7), 0x8000, 16), "movk w7, #0x8000, lsl #16"),
        (m(Movz, X, ZR, 5, 0), "mov xzr, #0x5"),
    ]
}

fn int_muldiv() -> Vec<Case> {
    use DataProc2Op::*;
    use DataProc3Op::*;
    let d3 = |op, size, rd, rn, rm, ra| A64Inst::DataProc3 {
        op,
        size,
        rd,
        rn,
        rm,
        ra,
    };
    let d2 = |op, size, rd, rn, rm| A64Inst::DataProc2 { op, size, rd, rn, rm };
    vec![
        (d3(Madd, X, r(0), r(1), r(2), r(3)), "madd x0, x1, x2, x3"),
        (d3(Madd, W, r(0), r(1), r(2), r(3)), "madd w0, w1, w2, w3"),
        (d3(Msub, X, r(0), r(1), r(2), r(3)), "msub x0, x1, x2, x3"),
        (A64Inst::mul(X, r(4), r(5), r(6)), "mul x4, x5, x6"),
        (A64Inst::mul(W, r(4), r(5), r(6)), "mul w4, w5, w6"),
        (A64Inst::mneg(X, r(4), r(5), r(6)), "mneg x4, x5, x6"),
        (d3(Smaddl, X, r(0), r(1), r(2), r(3)), "smaddl x0, w1, w2, x3"),
        (d3(Smsubl, X, r(0), r(1), r(2), r(3)), "smsubl x0, w1, w2, x3"),
        (d3(Umaddl, X, r(0), r(1), r(2), r(3)), "umaddl x0, w1, w2, x3"),
        (d3(Umsubl, X, r(0), r(1), r(2), r(3)), "umsubl x0, w1, w2, x3"),
        (A64Inst::mull(true, r(0), r(1), r(2)), "smull x0, w1, w2"),
        (A64Inst::mull(false, r(0), r(1), r(2)), "umull x0, w1, w2"),
        (d3(Smsubl, X, r(0), r(1), r(2), ZR), "smnegl x0, w1, w2"),
        (A64Inst::mulh(true, r(0), r(1), r(2)), "smulh x0, x1, x2"),
        (A64Inst::mulh(false, r(9), r(10), r(11)), "umulh x9, x10, x11"),
        (d2(Udiv, X, r(0), r(1), r(2)), "udiv x0, x1, x2"),
        (d2(Sdiv, W, r(0), r(1), r(2)), "sdiv w0, w1, w2"),
        (d2(Sdiv, X, r(28), r(27), r(26)), "sdiv x28, x27, x26"),
        (d2(Lslv, X, r(0), r(1), r(2)), "lsl x0, x1, x2"),
        (d2(Lsrv, W, r(0), r(1), r(2)), "lsr w0, w1, w2"),
        (d2(Asrv, X, r(0), r(1), r(2)), "asr x0, x1, x2"),
        (A64Inst::shift_reg(Shift::Ror, X, r(0), r(1), r(2)), "ror x0, x1, x2"),
        (d2(Crc32b, W, r(0), r(1), r(2)), "crc32b w0, w1, w2"),
        (d2(Crc32h, W, r(0), r(1), r(2)), "crc32h w0, w1, w2"),
        (d2(Crc32w, W, r(0), r(1), r(2)), "crc32w w0, w1, w2"),
        (d2(Crc32x, X, r(0), r(1), r(2)), "crc32x w0, w1, x2"),
        (d2(Crc32cb, W, r(0), r(1), r(2)), "crc32cb w0, w1, w2"),
        (d2(Crc32ch, W, r(0), r(1), r(2)), "crc32ch w0, w1, w2"),
        (d2(Crc32cw, W, r(0), r(1), r(2)), "crc32cw w0, w1, w2"),
        (d2(Crc32cx, X, r(0), r(1), r(2)), "crc32cx w0, w1, x2"),
    ]
}

fn int_bits() -> Vec<Case> {
    use DataProc1Op::*;
    let d1 = |op, size, rd, rn| A64Inst::DataProc1 { op, size, rd, rn };
    let bf = |op, size, rd, rn, immr, imms| A64Inst::Bitfield {
        op,
        size,
        rd,
        rn,
        immr,
        imms,
    };
    vec![
        (A64Inst::lsl_imm(X, r(0), r(1), 1), "lsl x0, x1, #1"),
        (A64Inst::lsl_imm(X, r(0), r(1), 63), "lsl x0, x1, #63"),
        (A64Inst::lsl_imm(W, r(0), r(1), 31), "lsl w0, w1, #31"),
        (A64Inst::lsr_imm(X, r(0), r(1), 1), "lsr x0, x1, #1"),
        (A64Inst::lsr_imm(X, r(0), r(1), 63), "lsr x0, x1, #63"),
        (A64Inst::lsr_imm(W, r(0), r(1), 0), "lsr w0, w1, #0"),
        (A64Inst::asr_imm(X, r(0), r(1), 7), "asr x0, x1, #7"),
        (A64Inst::asr_imm(W, r(0), r(1), 31), "asr w0, w1, #31"),
        (A64Inst::ror_imm(X, r(0), r(1), 5), "ror x0, x1, #0x5"),
        (A64Inst::ror_imm(W, r(0), r(1), 31), "ror w0, w1, #0x1f"),
        (A64Inst::Extr { size: X, rd: r(0), rn: r(1), rm: r(2), lsb: 63 }, "extr x0, x1, x2, #0x3f"),
        (A64Inst::Extr { size: W, rd: r(0), rn: r(1), rm: r(2), lsb: 0 }, "extr w0, w1, w2, #0x0"),
        (A64Inst::ubfx(X, r(0), r(1), 4, 8), "ubfx x0, x1, #4, #8"),
        (A64Inst::ubfx(X, r(0), r(1), 32, 32), "lsr x0, x1, #32"),
        (A64Inst::sbfx(W, r(0), r(1), 3, 5), "sbfx w0, w1, #3, #5"),
        (A64Inst::ubfiz(X, r(0), r(1), 3, 10), "ubfiz x0, x1, #3, #10"),
        (A64Inst::sbfiz(X, r(0), r(1), 2, 32), "sbfiz x0, x1, #2, #32"),
        (A64Inst::bfi(X, r(0), r(1), 8, 16), "bfi x0, x1, #8, #16"),
        (A64Inst::bfi(W, r(0), r(1), 31, 1), "bfi w0, w1, #31, #1"),
        (A64Inst::bfxil(X, r(0), r(1), 0, 8), "bfxil x0, x1, #0, #8"),
        (A64Inst::sext(X, r(0), r(1), 8), "sxtb x0, w1"),
        (A64Inst::sext(X, r(0), r(1), 16), "sxth x0, w1"),
        (A64Inst::sext(X, r(0), r(1), 32), "sxtw x0, w1"),
        (A64Inst::sext(W, r(0), r(1), 8), "sxtb w0, w1"),
        (A64Inst::zext(r(0), r(1), 8), "uxtb w0, w1"),
        (A64Inst::zext(r(0), r(1), 16), "uxth w0, w1"),
        (bf(BitfieldOp::Ubfm, X, r(0), r(1), 0, 63), "lsr x0, x1, #0"),
        (bf(BitfieldOp::Sbfm, X, r(5), r(6), 63, 62), "sbfiz x5, x6, #1, #63"),
        (bf(BitfieldOp::Bfm, X, r(0), r(1), 63, 0), "bfi x0, x1, #1, #1"),
        (d1(Clz, X, r(0), r(1)), "clz x0, x1"),
        (d1(Clz, W, r(0), r(1)), "clz w0, w1"),
        (d1(Cls, X, r(0), r(1)), "cls x0, x1"),
        (d1(Rbit, X, r(0), r(1)), "rbit x0, x1"),
        (d1(Rbit, W, r(0), r(1)), "rbit w0, w1"),
        (d1(Rev, X, r(0), r(1)), "rev x0, x1"),
        (d1(Rev, W, r(0), r(1)), "rev w0, w1"),
        (d1(Rev16, X, r(0), r(1)), "rev16 x0, x1"),
        (d1(Rev16, W, r(0), r(1)), "rev16 w0, w1"),
        (d1(Rev32, X, r(0), r(1)), "rev32 x0, x1"),
    ]
}

fn int_cond() -> Vec<Case> {
    use CondSelOp::*;
    let cc = |op, size, rn, rhs, nzcv, cond| A64Inst::CondCompare {
        op,
        size,
        rn,
        rhs,
        nzcv,
        cond,
    };
    let mut v = vec![
        (A64Inst::csel(Csel, X, r(0), r(1), r(2), Cond::Eq), "csel x0, x1, x2, eq"),
        (A64Inst::csel(Csel, W, r(0), r(1), r(2), Cond::Ne), "csel w0, w1, w2, ne"),
        (A64Inst::csel(Csinc, X, r(0), r(1), r(2), Cond::Hs), "csinc x0, x1, x2, hs"),
        (A64Inst::csel(Csinv, X, r(0), r(1), r(2), Cond::Lo), "csinv x0, x1, x2, lo"),
        (A64Inst::csel(Csneg, X, r(0), r(1), r(2), Cond::Mi), "csneg x0, x1, x2, mi"),
        (A64Inst::cset(X, r(0), Cond::Eq), "cset x0, eq"),
        (A64Inst::cset(W, r(0), Cond::Hi), "cset w0, hi"),
        (A64Inst::csetm(X, r(0), Cond::Lt), "csetm x0, lt"),
        (A64Inst::cinc(X, r(0), r(1), Cond::Ge), "cinc x0, x1, ge"),
        (A64Inst::cneg(X, r(0), r(1), Cond::Lt), "cneg x0, x1, lt"),
        (A64Inst::csel(Csinc, X, r(0), r(1), r(2), Cond::Al), "csinc x0, x1, x2, al"),
        (cc(CondCmpOp::Ccmp, X, r(0), CcmpRhs::Reg(r(1)), 0, Cond::Eq), "ccmp x0, x1, #0x0, eq"),
        (cc(CondCmpOp::Ccmp, W, r(0), CcmpRhs::Reg(r(1)), 15, Cond::Ne), "ccmp w0, w1, #0xf, ne"),
        (cc(CondCmpOp::Ccmp, X, r(0), CcmpRhs::Imm(31), 4, Cond::Gt), "ccmp x0, #0x1f, #0x4, gt"),
        (cc(CondCmpOp::Ccmn, X, r(3), CcmpRhs::Imm(0), 2, Cond::Le), "ccmn x3, #0x0, #0x2, le"),
        (cc(CondCmpOp::Ccmn, W, r(3), CcmpRhs::Reg(r(4)), 8, Cond::Vs), "ccmn w3, w4, #0x8, vs"),
    ];
    let names = ["eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"];
    for (i, n) in names.iter().enumerate() {
        let s: &'static str = Box::leak(format!("csel x5, x6, x7, {n}").into_boxed_str());
        v.push((A64Inst::csel(Csel, X, r(5), r(6), r(7), Cond::from_bits(i as u8)), s));
    }
    v
}

fn mem() -> Vec<Case> {
    use LdStOp::*;
    let l = |op, rt, rn, mode| A64Inst::LoadStore { op, rt, rn, mode };
    let f = |load, size, rt, rn, mode| A64Inst::LoadStoreFp {
        load,
        size,
        rt,
        rn,
        mode,
    };
    let p = |op, rt, rt2, rn, mode, offset| A64Inst::LoadStorePair {
        op,
        rt,
        rt2,
        rn,
        mode,
        offset,
    };
    let pf = |load, size, rt, rt2, rn, mode, offset| A64Inst::LoadStorePairFp {
        load,
        size,
        rt,
        rt2,
        rn,
        mode,
        offset,
    };
    let rg = |rm, extend, shifted| AddrMode::Reg { rm, extend, shifted };
    use AddrMode::*;
    use FpMemSize as F;
    use PairMode as PM;
    use PairOp::*;
    vec![
        (l(LdrX, r(0), r(1), Scaled(0)), "ldr x0, [x1]"),
        (l(LdrX, r(0), r(1), Scaled(8)), "ldr x0, [x1, #0x8]"),
        (l(LdrX, r(0), SP, Scaled(32760)), "ldr x0, [sp, #0x7ff8]"),
        (l(LdrW, r(0), r(1), Scaled(16380)), "ldr w0, [x1, #0x3ffc]"),
        (l(Ldrh, r(0), r(1), Scaled(8190)), "ldrh w0, [x1, #0x1ffe]"),
        (l(Ldrb, r(0), r(1), Scaled(4095)), "ldrb w0, [x1, #0xfff]"),
        (l(LdrsbW, r(0), r(1), Scaled(1)), "ldrsb w0, [x1, #0x1]"),
        (l(LdrsbX, r(0), r(1), Scaled(1)), "ldrsb x0, [x1, #0x1]"),
        (l(LdrshW, r(0), r(1), Scaled(2)), "ldrsh w0, [x1, #0x2]"),
        (l(LdrshX, r(0), r(1), Scaled(2)), "ldrsh x0, [x1, #0x2]"),
        (l(Ldrsw, r(0), r(1), Scaled(4)), "ldrsw x0, [x1, #0x4]"),
        (l(StrX, r(0), r(1), Scaled(16)), "str x0, [x1, #0x10]"),
        (l(StrW, ZR, SP, Scaled(4)), "str wzr, [sp, #0x4]"),
        (l(Strh, r(2), r(3), Scaled(0)), "strh w2, [x3]"),
        (l(Strb, r(2), r(3), Scaled(7)), "strb w2, [x3, #0x7]"),
        (l(LdrX, r(0), r(1), Unscaled(-256)), "ldur x0, [x1, #-0x100]"),
        (l(LdrX, r(0), r(1), Unscaled(255)), "ldur x0, [x1, #0xff]"),
        (l(LdrW, r(0), r(1), Unscaled(-1)), "ldur w0, [x1, #-0x1]"),
        (l(StrX, r(0), SP, Unscaled(-8)), "stur x0, [sp, #-0x8]"),
        (l(Ldrsw, r(0), r(1), Unscaled(3)), "ldursw x0, [x1, #0x3]"),
        (l(LdrshX, r(0), r(1), Unscaled(-2)), "ldursh x0, [x1, #-0x2]"),
        (l(Strb, r(0), r(1), Unscaled(1)), "sturb w0, [x1, #0x1]"),
        (l(LdrX, r(0), r(1), PreIndex(16)), "ldr x0, [x1, #0x10]!"),
        (l(LdrX, r(0), r(1), PostIndex(-256)), "ldr x0, [x1], #-0x100"),
        (l(StrX, r(30), SP, PreIndex(-16)), "str x30, [sp, #-0x10]!"),
        (l(StrW, r(2), r(3), PostIndex(255)), "str w2, [x3], #0xff"),
        (l(Ldrb, r(2), r(3), PostIndex(1)), "ldrb w2, [x3], #0x1"),
        (l(LdrX, r(0), r(1), rg(r(2), RegExtend::Lsl, false)), "ldr x0, [x1, x2]"),
        (l(LdrX, r(0), r(1), rg(r(2), RegExtend::Lsl, true)), "ldr x0, [x1, x2, lsl #3]"),
        (l(LdrW, r(0), r(1), rg(r(2), RegExtend::Uxtw, true)), "ldr w0, [x1, w2, uxtw #2]"),
        (l(LdrW, r(0), r(1), rg(r(2), RegExtend::Sxtw, false)), "ldr w0, [x1, w2, sxtw]"),
        (l(Ldrh, r(0), r(1), rg(r(2), RegExtend::Sxtx, true)), "ldrh w0, [x1, x2, sxtx #1]"),
        (l(Ldrb, r(0), r(1), rg(r(2), RegExtend::Lsl, true)), "ldrb w0, [x1, x2, lsl #0]"),
        (l(StrX, r(0), SP, rg(r(2), RegExtend::Uxtw, true)), "str x0, [sp, w2, uxtw #3]"),
        (l(Ldrsw, r(0), r(1), rg(r(2), RegExtend::Lsl, true)), "ldrsw x0, [x1, x2, lsl #2]"),
        (f(true, F::B, v(0), r(1), Scaled(1)), "ldr b0, [x1, #0x1]"),
        (f(true, F::H, v(0), r(1), Scaled(2)), "ldr h0, [x1, #0x2]"),
        (f(true, F::S, v(0), r(1), Scaled(16380)), "ldr s0, [x1, #0x3ffc]"),
        (f(true, F::D, v(31), SP, Scaled(32760)), "ldr d31, [sp, #0x7ff8]"),
        (f(true, F::Q, v(0), r(1), Scaled(65520)), "ldr q0, [x1, #0xfff0]"),
        (f(false, F::Q, v(1), SP, Scaled(16)), "str q1, [sp, #0x10]"),
        (f(false, F::D, v(1), r(2), Unscaled(-8)), "stur d1, [x2, #-0x8]"),
        (f(true, F::Q, v(1), r(2), PostIndex(16)), "ldr q1, [x2], #0x10"),
        (f(false, F::S, v(1), r(2), PreIndex(-4)), "str s1, [x2, #-0x4]!"),
        (f(true, F::D, v(1), r(2), rg(r(3), RegExtend::Lsl, true)), "ldr d1, [x2, x3, lsl #3]"),
        (f(true, F::Q, v(1), r(2), rg(r(3), RegExtend::Lsl, true)), "ldr q1, [x2, x3, lsl #4]"),
        (p(LdpX, r(29), r(30), SP, PM::PostIndex, 16), "ldp x29, x30, [sp], #0x10"),
        (p(StpX, r(29), r(30), SP, PM::PreIndex, -16), "stp x29, x30, [sp, #-0x10]!"),
        (p(StpX, r(19), r(20), SP, PM::Offset, 504), "stp x19, x20, [sp, #0x1f8]"),
        (p(LdpX, r(19), r(20), SP, PM::Offset, -512), "ldp x19, x20, [sp, #-0x200]"),
        (p(LdpW, r(0), r(1), r(2), PM::Offset, 252), "ldp w0, w1, [x2, #0xfc]"),
        (p(StpW, r(0), r(1), r(2), PM::Offset, -256), "stp w0, w1, [x2, #-0x100]"),
        (p(Ldpsw, r(0), r(1), r(2), PM::Offset, 8), "ldpsw x0, x1, [x2, #0x8]"),
        (p(StpX, ZR, ZR, r(0), PM::Offset, 0), "stp xzr, xzr, [x0]"),
        (pf(true, F::D, v(8), v(9), SP, PM::Offset, 16), "ldp d8, d9, [sp, #0x10]"),
        (pf(false, F::D, v(8), v(9), SP, PM::PreIndex, -512), "stp d8, d9, [sp, #-0x200]!"),
        (pf(true, F::S, v(0), v(1), r(0), PM::PostIndex, 8), "ldp s0, s1, [x0], #0x8"),
        (pf(false, F::Q, v(0), v(1), r(0), PM::Offset, 1008), "stp q0, q1, [x0, #0x3f0]"),
        (pf(true, F::Q, v(2), v(3), r(0), PM::Offset, -1024), "ldp q2, q3, [x0, #-0x400]"),
        (A64Inst::LoadLiteral { op: LitOp::X, rt: r(0), offset: 8 }, "ldr x0, PC+8"),
        (A64Inst::LoadLiteral { op: LitOp::W, rt: r(1), offset: 1048572 }, "ldr w1, PC+1048572"),
        (A64Inst::LoadLiteral { op: LitOp::Sw, rt: r(2), offset: 0 }, "ldrsw x2, PC+0"),
        (A64Inst::LoadLiteralFp { size: F::D, rt: v(0), offset: 16 }, "ldr d0, PC+16"),
        (A64Inst::LoadLiteralFp { size: F::Q, rt: v(1), offset: 32 }, "ldr q1, PC+32"),
        (A64Inst::LoadLiteralFp { size: F::S, rt: v(2), offset: 4 }, "ldr s2, PC+4"),
        (A64Inst::Adr { rd: r(0), offset: 0 }, "adr x0, PC+0"),
        (A64Inst::Adr { rd: r(0), offset: 1048575 }, "adr x0, PC+1048575"),
        (A64Inst::Adr { rd: r(1), offset: 3 }, "adr x1, PC+3"),
        (A64Inst::Adrp { rd: r(0), pages: 0 }, "adrp x0, PAGE+0"),
        (A64Inst::Adrp { rd: r(16), pages: 1 }, "adrp x16, PAGE+1"),
        (A64Inst::Adrp { rd: r(16), pages: 1048575 }, "adrp x16, PAGE+1048575"),
    ]
}

fn branch() -> Vec<Case> {
    let mut v = vec![
        (A64Inst::B { offset: 0 }, "b PC+0"),
        (A64Inst::B { offset: 4 }, "b PC+4"),
        (A64Inst::B { offset: 134217724 }, "b PC+134217724"),
        (A64Inst::Bl { offset: 64 }, "bl PC+64"),
        (A64Inst::Bl { offset: 1024 }, "bl PC+1024"),
        (A64Inst::BCond { cond: Cond::Ne, offset: 8 }, "b.ne PC+8"),
        (A64Inst::BCond { cond: Cond::Eq, offset: 1048572 }, "b.eq PC+1048572"),
        (A64Inst::Cbz { nonzero: false, size: X, rt: r(0), offset: 12 }, "cbz x0, PC+12"),
        (A64Inst::Cbz { nonzero: true, size: W, rt: r(3), offset: 1048572 }, "cbnz w3, PC+1048572"),
        (A64Inst::Cbz { nonzero: false, size: W, rt: ZR, offset: 4 }, "cbz wzr, PC+4"),
        (A64Inst::Tbz { nonzero: false, rt: r(0), bit: 0, offset: 8 }, "tbz w0, #0x0, PC+8"),
        (A64Inst::Tbz { nonzero: true, rt: r(1), bit: 31, offset: 32764 }, "tbnz w1, #0x1f, PC+32764"),
        (A64Inst::Tbz { nonzero: false, rt: r(2), bit: 32, offset: 4 }, "tbz x2, #0x20, PC+4"),
        (A64Inst::Tbz { nonzero: true, rt: r(3), bit: 63, offset: 16 }, "tbnz x3, #0x3f, PC+16"),
        (A64Inst::Br { rn: r(16) }, "br x16"),
        (A64Inst::Blr { rn: r(8) }, "blr x8"),
        (A64Inst::ret(), "ret"),
        (A64Inst::Ret { rn: r(1) }, "ret x1"),
    ];
    let names = ["eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al"];
    for (i, n) in names.iter().enumerate() {
        let s: &'static str = Box::leak(format!("b.{n} PC+{}", 4 * (i + 1)).into_boxed_str());
        v.push((A64Inst::BCond { cond: Cond::from_bits(i as u8), offset: 4 * (i as i32 + 1) }, s));
    }
    // Backward branches (targets stay non-negative within the function).
    v.push((A64Inst::B { offset: -4 }, "b PC-4"));
    v.push((A64Inst::Bl { offset: -8 }, "bl PC-8"));
    v.push((A64Inst::BCond { cond: Cond::Gt, offset: -12 }, "b.gt PC-12"));
    v.push((A64Inst::Cbz { nonzero: true, size: X, rt: r(9), offset: -16 }, "cbnz x9, PC-16"));
    v.push((A64Inst::Tbz { nonzero: false, rt: r(9), bit: 5, offset: -20 }, "tbz w9, #0x5, PC-20"));
    v
}

fn fp_scalar() -> Vec<Case> {
    use FpSize::*;
    use FpUnaryOp as U;
    let un = |op, size, rd, rn| A64Inst::FpUnary { op, size, rd, rn };
    let bin = |op, size, rd, rn, rm| A64Inst::FpBinary { op, size, rd, rn, rm };
    let tern = |op, size, rd, rn, rm, ra| A64Inst::FpTernary {
        op,
        size,
        rd,
        rn,
        rm,
        ra,
    };
    let cvt = |from, to, rd, rn| A64Inst::FpCvt { from, to, rd, rn };
    let fi = |op, size, int_size, rd, rn| A64Inst::FpToInt {
        op,
        size,
        int_size,
        rd,
        rn,
    };
    let itf = |signed, int_size, size, rd, rn| A64Inst::IntToFp {
        signed,
        int_size,
        size,
        rd,
        rn,
    };
    vec![
        (un(U::Fmov, D, v(0), v(1)), "fmov d0, d1"),
        (un(U::Fmov, S, v(0), v(1)), "fmov s0, s1"),
        (un(U::Fmov, H, v(0), v(1)), "fmov h0, h1"),
        (un(U::Fabs, D, v(2), v(3)), "fabs d2, d3"),
        (un(U::Fneg, S, v(2), v(3)), "fneg s2, s3"),
        (un(U::Fsqrt, D, v(2), v(3)), "fsqrt d2, d3"),
        (un(U::Fsqrt, H, v(2), v(3)), "fsqrt h2, h3"),
        (un(U::Frintn, D, v(0), v(1)), "frintn d0, d1"),
        (un(U::Frintp, D, v(0), v(1)), "frintp d0, d1"),
        (un(U::Frintm, S, v(0), v(1)), "frintm s0, s1"),
        (un(U::Frintz, S, v(0), v(1)), "frintz s0, s1"),
        (un(U::Frinta, D, v(0), v(1)), "frinta d0, d1"),
        (un(U::Frintx, D, v(0), v(1)), "frintx d0, d1"),
        (un(U::Frinti, D, v(0), v(1)), "frinti d0, d1"),
        (cvt(S, D, v(0), v(1)), "fcvt d0, s1"),
        (cvt(D, S, v(0), v(1)), "fcvt s0, d1"),
        (cvt(H, S, v(0), v(1)), "fcvt s0, h1"),
        (cvt(H, D, v(0), v(1)), "fcvt d0, h1"),
        (cvt(S, H, v(0), v(1)), "fcvt h0, s1"),
        (cvt(D, H, v(0), v(1)), "fcvt h0, d1"),
        (bin(FpBinOp::Fadd, D, v(0), v(1), v(2)), "fadd d0, d1, d2"),
        (bin(FpBinOp::Fsub, S, v(0), v(1), v(2)), "fsub s0, s1, s2"),
        (bin(FpBinOp::Fmul, D, v(0), v(1), v(31)), "fmul d0, d1, d31"),
        (bin(FpBinOp::Fdiv, D, v(0), v(1), v(2)), "fdiv d0, d1, d2"),
        (bin(FpBinOp::Fadd, H, v(0), v(1), v(2)), "fadd h0, h1, h2"),
        (bin(FpBinOp::Fmax, D, v(0), v(1), v(2)), "fmax d0, d1, d2"),
        (bin(FpBinOp::Fmin, S, v(0), v(1), v(2)), "fmin s0, s1, s2"),
        (bin(FpBinOp::Fmaxnm, D, v(0), v(1), v(2)), "fmaxnm d0, d1, d2"),
        (bin(FpBinOp::Fminnm, D, v(0), v(1), v(2)), "fminnm d0, d1, d2"),
        (bin(FpBinOp::Fnmul, D, v(0), v(1), v(2)), "fnmul d0, d1, d2"),
        (tern(FpTernOp::Fmadd, D, v(0), v(1), v(2), v(3)), "fmadd d0, d1, d2, d3"),
        (tern(FpTernOp::Fmsub, S, v(0), v(1), v(2), v(3)), "fmsub s0, s1, s2, s3"),
        (tern(FpTernOp::Fnmadd, D, v(0), v(1), v(2), v(3)), "fnmadd d0, d1, d2, d3"),
        (tern(FpTernOp::Fnmsub, D, v(0), v(1), v(2), v(3)), "fnmsub d0, d1, d2, d3"),
        (A64Inst::FpCmp { size: D, signaling: false, rn: v(0), rm: Some(v(1)) }, "fcmp d0, d1"),
        (A64Inst::FpCmp { size: S, signaling: false, rn: v(0), rm: None }, "fcmp s0, #0.0"),
        (A64Inst::FpCmp { size: D, signaling: true, rn: v(0), rm: Some(v(1)) }, "fcmpe d0, d1"),
        (A64Inst::FpCmp { size: D, signaling: true, rn: v(5), rm: None }, "fcmpe d5, #0.0"),
        (A64Inst::FpCmp { size: H, signaling: false, rn: v(0), rm: Some(v(1)) }, "fcmp h0, h1"),
        (A64Inst::FpCsel { size: D, rd: v(0), rn: v(1), rm: v(2), cond: Cond::Gt }, "fcsel d0, d1, d2, gt"),
        (A64Inst::FpCsel { size: S, rd: v(0), rn: v(1), rm: v(2), cond: Cond::Mi }, "fcsel s0, s1, s2, mi"),
        (A64Inst::FpMovImm { size: D, rd: v(0), imm8: fp_imm8_from_f64(1.0).unwrap() }, "fmov d0, #1.00000000"),
        (A64Inst::FpMovImm { size: S, rd: v(0), imm8: fp_imm8_from_f64(-2.5).unwrap() }, "fmov s0, #-2.50000000"),
        (A64Inst::FpMovImm { size: D, rd: v(0), imm8: fp_imm8_from_f64(0.125).unwrap() }, "fmov d0, #0.12500000"),
        (A64Inst::FpMovImm { size: D, rd: v(0), imm8: fp_imm8_from_f64(31.0).unwrap() }, "fmov d0, #31.00000000"),
        (A64Inst::FpMovImm { size: H, rd: v(0), imm8: fp_imm8_from_f64(0.5).unwrap() }, "fmov h0, #0.50000000"),
        (A64Inst::FmovToGpr { size: S, int_size: W, rd: r(0), rn: v(1) }, "fmov w0, s1"),
        (A64Inst::FmovToGpr { size: D, int_size: X, rd: r(0), rn: v(1) }, "fmov x0, d1"),
        (A64Inst::FmovToGpr { size: H, int_size: W, rd: r(0), rn: v(1) }, "fmov w0, h1"),
        (A64Inst::FmovFromGpr { size: S, int_size: W, rd: v(0), rn: r(1) }, "fmov s0, w1"),
        (A64Inst::FmovFromGpr { size: D, int_size: X, rd: v(0), rn: r(1) }, "fmov d0, x1"),
        (A64Inst::FmovFromGpr { size: D, int_size: X, rd: v(0), rn: ZR }, "fmov d0, xzr"),
        (A64Inst::FmovFromGpr { size: H, int_size: X, rd: v(0), rn: r(1) }, "fmov h0, x1"),
        (A64Inst::FmovToGprHigh { rd: r(0), rn: v(1) }, "fmov.d x0, v1[1]"),
        (A64Inst::FmovFromGprHigh { rd: v(0), rn: r(1) }, "fmov.d v0[1], x1"),
        (fi(FpToIntOp::Fcvtzs, D, X, r(0), v(1)), "fcvtzs x0, d1"),
        (fi(FpToIntOp::Fcvtzs, S, W, r(0), v(1)), "fcvtzs w0, s1"),
        (fi(FpToIntOp::Fcvtzu, D, W, r(0), v(1)), "fcvtzu w0, d1"),
        (fi(FpToIntOp::Fcvtzu, S, X, r(0), v(1)), "fcvtzu x0, s1"),
        (fi(FpToIntOp::Fcvtzs, H, X, r(0), v(1)), "fcvtzs x0, h1"),
        (fi(FpToIntOp::Fcvtns, D, X, r(0), v(1)), "fcvtns x0, d1"),
        (fi(FpToIntOp::Fcvtnu, D, X, r(0), v(1)), "fcvtnu x0, d1"),
        (fi(FpToIntOp::Fcvtps, D, X, r(0), v(1)), "fcvtps x0, d1"),
        (fi(FpToIntOp::Fcvtpu, D, X, r(0), v(1)), "fcvtpu x0, d1"),
        (fi(FpToIntOp::Fcvtms, D, X, r(0), v(1)), "fcvtms x0, d1"),
        (fi(FpToIntOp::Fcvtmu, D, X, r(0), v(1)), "fcvtmu x0, d1"),
        (fi(FpToIntOp::Fcvtas, D, X, r(0), v(1)), "fcvtas x0, d1"),
        (fi(FpToIntOp::Fcvtau, S, W, r(0), v(1)), "fcvtau w0, s1"),
        (itf(true, X, D, v(0), r(1)), "scvtf d0, x1"),
        (itf(true, W, S, v(0), r(1)), "scvtf s0, w1"),
        (itf(false, X, S, v(0), r(1)), "ucvtf s0, x1"),
        (itf(false, W, D, v(0), r(1)), "ucvtf d0, w1"),
        (itf(true, W, H, v(0), r(1)), "scvtf h0, w1"),
        (A64Inst::LoadStoreFp { load: true, size: FpMemSize::S, rt: v(3), rn: r(0), mode: AddrMode::Scaled(4) }, "ldr s3, [x0, #0x4]"),
        (A64Inst::LoadStoreFp { load: false, size: FpMemSize::D, rt: v(3), rn: r(0), mode: AddrMode::Scaled(8) }, "str d3, [x0, #0x8]"),
    ]
}

fn neon() -> Vec<Case> {
    use VArr::*;
    use VecBinOp as B;
    use VecUnOp as U;
    let b = A64Inst::vec;
    let u = A64Inst::vec_un;
    let acr = |op, arr, rd, rn| A64Inst::VecAcross { op, arr, rd, rn };
    let shf = |op, arr, rd, rn, shift| A64Inst::VecShiftImm {
        op,
        arr,
        rd,
        rn,
        shift,
    };
    let movi = |arr, rd, imm8, shift, invert| A64Inst::VecMovi {
        arr,
        rd,
        imm8,
        shift,
        invert,
    };
    let ld1 = |load, arr, rt, regs, rn, post| A64Inst::VecLdSt1 {
        load,
        arr,
        rt,
        regs,
        rn,
        post,
    };
    vec![
        (b(B::Add, B16, v(0), v(1), v(2)), "add.16b v0, v1, v2"),
        (b(B::Add, B8, v(0), v(1), v(2)), "add.8b v0, v1, v2"),
        (b(B::Add, H8, v(0), v(1), v(2)), "add.8h v0, v1, v2"),
        (b(B::Add, S4, v(0), v(1), v(2)), "add.4s v0, v1, v2"),
        (b(B::Add, D2, v(0), v(1), v(2)), "add.2d v0, v1, v2"),
        (b(B::Sub, S2, v(0), v(1), v(2)), "sub.2s v0, v1, v2"),
        (b(B::Sub, D2, v(29), v(30), v(31)), "sub.2d v29, v30, v31"),
        (b(B::Mul, S4, v(0), v(1), v(2)), "mul.4s v0, v1, v2"),
        (b(B::Mul, H4, v(0), v(1), v(2)), "mul.4h v0, v1, v2"),
        (b(B::Mul, B16, v(0), v(1), v(2)), "mul.16b v0, v1, v2"),
        (b(B::Mla, S4, v(0), v(1), v(2)), "mla.4s v0, v1, v2"),
        (b(B::Mls, H8, v(0), v(1), v(2)), "mls.8h v0, v1, v2"),
        (b(B::And, B16, v(0), v(1), v(2)), "and.16b v0, v1, v2"),
        (b(B::Orr, B16, v(0), v(1), v(2)), "orr.16b v0, v1, v2"),
        (A64Inst::vmov(v(0), v(1)), "mov.16b v0, v1"),
        (b(B::Eor, B8, v(0), v(1), v(2)), "eor.8b v0, v1, v2"),
        (b(B::Bic, B16, v(0), v(1), v(2)), "bic.16b v0, v1, v2"),
        (b(B::Orn, B16, v(0), v(1), v(2)), "orn.16b v0, v1, v2"),
        (b(B::Bsl, B16, v(0), v(1), v(2)), "bsl.16b v0, v1, v2"),
        (b(B::Bit, B16, v(0), v(1), v(2)), "bit.16b v0, v1, v2"),
        (b(B::Bif, B8, v(0), v(1), v(2)), "bif.8b v0, v1, v2"),
        (u(U::Not, B16, v(0), v(1)), "mvn.16b v0, v1"),
        (b(B::Cmeq, S4, v(0), v(1), v(2)), "cmeq.4s v0, v1, v2"),
        (b(B::Cmeq, D2, v(0), v(1), v(2)), "cmeq.2d v0, v1, v2"),
        (b(B::Cmgt, B16, v(0), v(1), v(2)), "cmgt.16b v0, v1, v2"),
        (b(B::Cmge, H8, v(0), v(1), v(2)), "cmge.8h v0, v1, v2"),
        (b(B::Cmhi, S4, v(0), v(1), v(2)), "cmhi.4s v0, v1, v2"),
        (b(B::Cmhs, D2, v(0), v(1), v(2)), "cmhs.2d v0, v1, v2"),
        (b(B::Cmtst, B16, v(0), v(1), v(2)), "cmtst.16b v0, v1, v2"),
        (b(B::Sqadd, B16, v(0), v(1), v(2)), "sqadd.16b v0, v1, v2"),
        (b(B::Uqadd, H8, v(0), v(1), v(2)), "uqadd.8h v0, v1, v2"),
        (b(B::Sqsub, S4, v(0), v(1), v(2)), "sqsub.4s v0, v1, v2"),
        (b(B::Uqsub, D2, v(0), v(1), v(2)), "uqsub.2d v0, v1, v2"),
        (b(B::Sshl, S4, v(0), v(1), v(2)), "sshl.4s v0, v1, v2"),
        (b(B::Ushl, D2, v(0), v(1), v(2)), "ushl.2d v0, v1, v2"),
        (b(B::Smax, S4, v(0), v(1), v(2)), "smax.4s v0, v1, v2"),
        (b(B::Smin, B16, v(0), v(1), v(2)), "smin.16b v0, v1, v2"),
        (b(B::Umax, H8, v(0), v(1), v(2)), "umax.8h v0, v1, v2"),
        (b(B::Umin, S2, v(0), v(1), v(2)), "umin.2s v0, v1, v2"),
        (b(B::Addp, B16, v(0), v(1), v(2)), "addp.16b v0, v1, v2"),
        (b(B::Fadd, S4, v(0), v(1), v(2)), "fadd.4s v0, v1, v2"),
        (b(B::Fadd, D2, v(0), v(1), v(2)), "fadd.2d v0, v1, v2"),
        (b(B::Fadd, H8, v(0), v(1), v(2)), "fadd.8h v0, v1, v2"),
        (b(B::Fsub, S2, v(0), v(1), v(2)), "fsub.2s v0, v1, v2"),
        (b(B::Fsub, H4, v(0), v(1), v(2)), "fsub.4h v0, v1, v2"),
        (b(B::Fmul, D2, v(0), v(1), v(2)), "fmul.2d v0, v1, v2"),
        (b(B::Fmul, H8, v(0), v(1), v(2)), "fmul.8h v0, v1, v2"),
        (b(B::Fdiv, S4, v(0), v(1), v(2)), "fdiv.4s v0, v1, v2"),
        (b(B::Fdiv, H8, v(0), v(1), v(2)), "fdiv.8h v0, v1, v2"),
        (b(B::Fmax, S4, v(0), v(1), v(2)), "fmax.4s v0, v1, v2"),
        (b(B::Fmin, D2, v(0), v(1), v(2)), "fmin.2d v0, v1, v2"),
        (b(B::Fmaxnm, S4, v(0), v(1), v(2)), "fmaxnm.4s v0, v1, v2"),
        (b(B::Fminnm, S4, v(0), v(1), v(2)), "fminnm.4s v0, v1, v2"),
        (b(B::Fmla, S4, v(0), v(1), v(2)), "fmla.4s v0, v1, v2"),
        (b(B::Fmla, H8, v(0), v(1), v(2)), "fmla.8h v0, v1, v2"),
        (b(B::Fmls, D2, v(0), v(1), v(2)), "fmls.2d v0, v1, v2"),
        (b(B::Faddp, S4, v(0), v(1), v(2)), "faddp.4s v0, v1, v2"),
        (b(B::Fcmeq, S4, v(0), v(1), v(2)), "fcmeq.4s v0, v1, v2"),
        (b(B::Fcmge, D2, v(0), v(1), v(2)), "fcmge.2d v0, v1, v2"),
        (b(B::Fcmgt, S4, v(0), v(1), v(2)), "fcmgt.4s v0, v1, v2"),
        (b(B::Fcmgt, H8, v(0), v(1), v(2)), "fcmgt.8h v0, v1, v2"),
        (b(B::Fmax, H4, v(0), v(1), v(2)), "fmax.4h v0, v1, v2"),
        (b(B::Fminnm, H8, v(0), v(1), v(2)), "fminnm.8h v0, v1, v2"),
        (b(B::Fcmge, H8, v(0), v(1), v(2)), "fcmge.8h v0, v1, v2"),
        (b(B::Zip1, B16, v(0), v(1), v(2)), "zip1.16b v0, v1, v2"),
        (b(B::Zip2, S4, v(0), v(1), v(2)), "zip2.4s v0, v1, v2"),
        (b(B::Uzp1, H8, v(0), v(1), v(2)), "uzp1.8h v0, v1, v2"),
        (b(B::Uzp2, D2, v(0), v(1), v(2)), "uzp2.2d v0, v1, v2"),
        (b(B::Trn1, B8, v(0), v(1), v(2)), "trn1.8b v0, v1, v2"),
        (b(B::Trn2, S2, v(0), v(1), v(2)), "trn2.2s v0, v1, v2"),
        (b(B::Sdot, S4, v(0), v(1), v(2)), "sdot.4s v0, v1, v2"),
        (b(B::Udot, S2, v(0), v(1), v(2)), "udot.2s v0, v1, v2"),
        (u(U::Cnt, B16, v(0), v(1)), "cnt.16b v0, v1"),
        (u(U::Cnt, B8, v(0), v(1)), "cnt.8b v0, v1"),
        (u(U::Abs, S4, v(0), v(1)), "abs.4s v0, v1"),
        (u(U::Neg, D2, v(0), v(1)), "neg.2d v0, v1"),
        (u(U::Clz, H8, v(0), v(1)), "clz.8h v0, v1"),
        (u(U::Cls, B16, v(0), v(1)), "cls.16b v0, v1"),
        (u(U::Rev16, B16, v(0), v(1)), "rev16.16b v0, v1"),
        (u(U::Rev32, H8, v(0), v(1)), "rev32.8h v0, v1"),
        (u(U::Rev64, S4, v(0), v(1)), "rev64.4s v0, v1"),
        (u(U::CmeqZero, S4, v(0), v(1)), "cmeq.4s v0, v1, #0"),
        (u(U::CmgeZero, B16, v(0), v(1)), "cmge.16b v0, v1, #0"),
        (u(U::CmgtZero, D2, v(0), v(1)), "cmgt.2d v0, v1, #0"),
        (u(U::CmleZero, H8, v(0), v(1)), "cmle.8h v0, v1, #0"),
        (u(U::CmltZero, B16, v(0), v(1)), "cmlt.16b v0, v1, #0"),
        (u(U::Xtn, B8, v(0), v(1)), "xtn.8b v0, v1"),
        (u(U::Xtn, H8, v(0), v(1)), "xtn2.8h v0, v1"),
        (u(U::Xtn, S2, v(0), v(1)), "xtn.2s v0, v1"),
        (u(U::Sqxtn, H4, v(0), v(1)), "sqxtn.4h v0, v1"),
        (u(U::Uqxtn, B16, v(0), v(1)), "uqxtn2.16b v0, v1"),
        (u(U::Fabs, S4, v(0), v(1)), "fabs.4s v0, v1"),
        (u(U::Fneg, D2, v(0), v(1)), "fneg.2d v0, v1"),
        (u(U::Fsqrt, S4, v(0), v(1)), "fsqrt.4s v0, v1"),
        (u(U::Frintn, S4, v(0), v(1)), "frintn.4s v0, v1"),
        (u(U::Frintm, D2, v(0), v(1)), "frintm.2d v0, v1"),
        (u(U::Frintp, S2, v(0), v(1)), "frintp.2s v0, v1"),
        (u(U::Frintz, S4, v(0), v(1)), "frintz.4s v0, v1"),
        (u(U::Frinta, D2, v(0), v(1)), "frinta.2d v0, v1"),
        (u(U::Frintx, S4, v(0), v(1)), "frintx.4s v0, v1"),
        (u(U::Frinti, S4, v(0), v(1)), "frinti.4s v0, v1"),
        (u(U::Fcvtzs, S4, v(0), v(1)), "fcvtzs.4s v0, v1"),
        (u(U::Fcvtzu, D2, v(0), v(1)), "fcvtzu.2d v0, v1"),
        (u(U::Scvtf, S4, v(0), v(1)), "scvtf.4s v0, v1"),
        (u(U::Ucvtf, D2, v(0), v(1)), "ucvtf.2d v0, v1"),
        (acr(VecAcrossOp::Addv, B16, v(0), v(1)), "addv.16b b0, v1"),
        (acr(VecAcrossOp::Addv, B8, v(0), v(1)), "addv.8b b0, v1"),
        (acr(VecAcrossOp::Addv, H8, v(0), v(1)), "addv.8h h0, v1"),
        (acr(VecAcrossOp::Addv, S4, v(0), v(1)), "addv.4s s0, v1"),
        (acr(VecAcrossOp::Umaxv, B16, v(0), v(1)), "umaxv.16b b0, v1"),
        (acr(VecAcrossOp::Uminv, H4, v(0), v(1)), "uminv.4h h0, v1"),
        (acr(VecAcrossOp::Smaxv, S4, v(0), v(1)), "smaxv.4s s0, v1"),
        (acr(VecAcrossOp::Sminv, B8, v(0), v(1)), "sminv.8b b0, v1"),
        (shf(VecShiftOp::Shl, B16, v(0), v(1), 0), "shl.16b v0, v1, #0x0"),
        (shf(VecShiftOp::Shl, B16, v(0), v(1), 7), "shl.16b v0, v1, #0x7"),
        (shf(VecShiftOp::Shl, H8, v(0), v(1), 15), "shl.8h v0, v1, #0xf"),
        (shf(VecShiftOp::Shl, S4, v(0), v(1), 31), "shl.4s v0, v1, #0x1f"),
        (shf(VecShiftOp::Shl, D2, v(0), v(1), 63), "shl.2d v0, v1, #0x3f"),
        (shf(VecShiftOp::Sshr, B16, v(0), v(1), 7), "sshr.16b v0, v1, #0x7"),
        (shf(VecShiftOp::Sshr, S4, v(0), v(1), 1), "sshr.4s v0, v1, #0x1"),
        (shf(VecShiftOp::Sshr, D2, v(0), v(1), 64), "sshr.2d v0, v1, #0x40"),
        (shf(VecShiftOp::Ushr, H8, v(0), v(1), 16), "ushr.8h v0, v1, #0x10"),
        (shf(VecShiftOp::Ushr, S2, v(0), v(1), 3), "ushr.2s v0, v1, #0x3"),
        (shf(VecShiftOp::Sshll, B8, v(0), v(1), 0), "sshll.8h v0, v1, #0x0"),
        (shf(VecShiftOp::Sshll, H8, v(0), v(1), 0), "sshll2.4s v0, v1, #0x0"),
        (shf(VecShiftOp::Ushll, S2, v(0), v(1), 0), "ushll.2d v0, v1, #0x0"),
        (shf(VecShiftOp::Ushll, B16, v(0), v(1), 3), "ushll2.8h v0, v1, #0x3"),
        (shf(VecShiftOp::Shrn, B8, v(0), v(1), 4), "shrn.8b v0, v1, #0x4"),
        (shf(VecShiftOp::Shrn, S4, v(0), v(1), 32), "shrn2.4s v0, v1, #0x20"),
        (A64Inst::VecDupElement { arr: S4, rd: v(0), rn: v(1), index: 3 }, "dup.4s v0, v1[3]"),
        (A64Inst::VecDupElement { arr: B16, rd: v(0), rn: v(1), index: 15 }, "dup.16b v0, v1[15]"),
        (A64Inst::VecDupElement { arr: D2, rd: v(0), rn: v(1), index: 1 }, "dup.2d v0, v1[1]"),
        (A64Inst::VecDupElement { arr: H4, rd: v(0), rn: v(1), index: 7 }, "dup.4h v0, v1[7]"),
        (A64Inst::VecDupGpr { arr: S4, rd: v(0), rn: r(1) }, "dup.4s v0, w1"),
        (A64Inst::VecDupGpr { arr: D2, rd: v(0), rn: r(1) }, "dup.2d v0, x1"),
        (A64Inst::VecDupGpr { arr: B8, rd: v(0), rn: r(1) }, "dup.8b v0, w1"),
        (A64Inst::VecInsGpr { elem: ElemSize::S, rd: v(0), index: 1, rn: r(2) }, "mov.s v0[1], w2"),
        (A64Inst::VecInsGpr { elem: ElemSize::D, rd: v(0), index: 1, rn: r(2) }, "mov.d v0[1], x2"),
        (A64Inst::VecInsGpr { elem: ElemSize::B, rd: v(0), index: 15, rn: r(2) }, "mov.b v0[15], w2"),
        (A64Inst::VecInsElement { elem: ElemSize::S, rd: v(0), dst_index: 1, rn: v(1), src_index: 3 }, "mov.s v0[1], v1[3]"),
        (A64Inst::VecInsElement { elem: ElemSize::H, rd: v(0), dst_index: 7, rn: v(1), src_index: 0 }, "mov.h v0[7], v1[0]"),
        (A64Inst::VecUmov { elem: ElemSize::B, rd: r(0), rn: v(1), index: 15 }, "umov.b w0, v1[15]"),
        (A64Inst::VecUmov { elem: ElemSize::H, rd: r(0), rn: v(1), index: 0 }, "umov.h w0, v1[0]"),
        (A64Inst::VecUmov { elem: ElemSize::S, rd: r(0), rn: v(1), index: 2 }, "mov.s w0, v1[2]"),
        (A64Inst::VecUmov { elem: ElemSize::D, rd: r(0), rn: v(1), index: 1 }, "mov.d x0, v1[1]"),
        (A64Inst::VecSmov { elem: ElemSize::B, size: W, rd: r(0), rn: v(1), index: 3 }, "smov.b w0, v1[3]"),
        (A64Inst::VecSmov { elem: ElemSize::H, size: X, rd: r(0), rn: v(1), index: 3 }, "smov.h x0, v1[3]"),
        (A64Inst::VecSmov { elem: ElemSize::S, size: X, rd: r(0), rn: v(1), index: 3 }, "smov.s x0, v1[3]"),
        (A64Inst::VecExt { q: true, rd: v(0), rn: v(1), rm: v(2), index: 15 }, "ext.16b v0, v1, v2, #0xf"),
        (A64Inst::VecExt { q: false, rd: v(0), rn: v(1), rm: v(2), index: 3 }, "ext.8b v0, v1, v2, #0x3"),
        (A64Inst::VecTbl { q: true, tbx: false, rd: v(0), rn: v(1), regs: 1, rm: v(2) }, "tbl.16b v0, { v1 }, v2"),
        (A64Inst::VecTbl { q: true, tbx: false, rd: v(0), rn: v(30), regs: 4, rm: v(2) }, "tbl.16b v0, { v30, v31, v0, v1 }, v2"),
        (A64Inst::VecTbl { q: false, tbx: true, rd: v(0), rn: v(4), regs: 2, rm: v(2) }, "tbx.8b v0, { v4, v5 }, v2"),
        (movi(B16, v(0), 0xff, 0, false), "movi.16b v0, #0xff"),
        (movi(B8, v(0), 0x01, 0, false), "movi.8b v0, #0x1"),
        (movi(H8, v(0), 0x80, 8, false), "movi.8h v0, #0x80, lsl #8"),
        (movi(H4, v(0), 0x7f, 0, true), "mvni.4h v0, #0x7f"),
        (movi(S4, v(0), 0x12, 24, false), "movi.4s v0, #0x12, lsl #24"),
        (movi(S2, v(0), 0x12, 16, true), "mvni.2s v0, #0x12, lsl #16"),
        (movi(D2, v(0), 0x00, 0, false), "movi.2d v0, #0000000000000000"),
        (movi(D2, v(0), 0x81, 0, false), "movi.2d v0, #0xff000000000000ff"),
        (movi(D1, v(0), 0xff, 0, false), "movi d0, #0xffffffffffffffff"),
        (A64Inst::VecFmovImm { arr: S4, rd: v(0), imm8: fp_imm8_from_f64(1.0).unwrap() }, "fmov.4s v0, #1.00000000"),
        (A64Inst::VecFmovImm { arr: D2, rd: v(0), imm8: fp_imm8_from_f64(-0.5).unwrap() }, "fmov.2d v0, #-0.50000000"),
        (ld1(true, S4, v(0), 1, r(0), None), "ld1.4s { v0 }, [x0]"),
        (ld1(true, B16, v(0), 2, r(0), None), "ld1.16b { v0, v1 }, [x0]"),
        (ld1(false, D2, v(1), 3, SP, None), "st1.2d { v1, v2, v3 }, [sp]"),
        (ld1(false, H8, v(28), 4, r(3), None), "st1.8h { v28, v29, v30, v31 }, [x3]"),
        (ld1(true, D1, v(0), 1, r(0), None), "ld1.1d { v0 }, [x0]"),
        (ld1(true, S4, v(0), 2, r(0), Some(PostInc::Imm)), "ld1.4s { v0, v1 }, [x0], #32"),
        (ld1(false, B8, v(0), 1, r(0), Some(PostInc::Imm)), "st1.8b { v0 }, [x0], #8"),
        (ld1(true, B16, v(0), 1, r(0), Some(PostInc::Reg(r(5)))), "ld1.16b { v0 }, [x0], x5"),
    ]
}

fn atomics() -> Vec<Case> {
    use MemSize::*;
    let rmw = |op, size, acquire, release, rs, rt, rn| A64Inst::AtomicRmw {
        op,
        size,
        acquire,
        release,
        rs,
        rt,
        rn,
    };
    let cas = |size, acquire, release, rs, rt, rn| A64Inst::Cas {
        size,
        acquire,
        release,
        rs,
        rt,
        rn,
    };
    vec![
        (A64Inst::LoadExclusive { acquire: false, size: X, rt: r(0), rn: r(1) }, "ldxr x0, [x1]"),
        (A64Inst::LoadExclusive { acquire: true, size: W, rt: r(0), rn: r(1) }, "ldaxr w0, [x1]"),
        (A64Inst::LoadExclusive { acquire: true, size: B, rt: r(0), rn: SP }, "ldaxrb w0, [sp]"),
        (A64Inst::LoadExclusive { acquire: false, size: H, rt: r(0), rn: r(1) }, "ldxrh w0, [x1]"),
        (A64Inst::StoreExclusive { release: false, size: X, rs: r(2), rt: r(0), rn: r(1) }, "stxr w2, x0, [x1]"),
        (A64Inst::StoreExclusive { release: true, size: W, rs: r(2), rt: r(0), rn: r(1) }, "stlxr w2, w0, [x1]"),
        (A64Inst::StoreExclusive { release: true, size: B, rs: r(2), rt: r(0), rn: r(1) }, "stlxrb w2, w0, [x1]"),
        (A64Inst::StoreExclusive { release: false, size: H, rs: r(2), rt: r(0), rn: r(1) }, "stxrh w2, w0, [x1]"),
        (A64Inst::LoadExclusivePair { acquire: false, size: Size::X, rt: r(0), rt2: r(1), rn: r(2) }, "ldxp x0, x1, [x2]"),
        (A64Inst::LoadExclusivePair { acquire: true, size: Size::W, rt: r(0), rt2: r(1), rn: r(2) }, "ldaxp w0, w1, [x2]"),
        (A64Inst::StoreExclusivePair { release: true, size: Size::X, rs: r(3), rt: r(0), rt2: r(1), rn: r(2) }, "stlxp w3, x0, x1, [x2]"),
        (A64Inst::StoreExclusivePair { release: false, size: Size::W, rs: r(3), rt: r(0), rt2: r(1), rn: r(2) }, "stxp w3, w0, w1, [x2]"),
        (A64Inst::LoadAcquire { size: X, rt: r(0), rn: r(1) }, "ldar x0, [x1]"),
        (A64Inst::LoadAcquire { size: W, rt: r(0), rn: r(1) }, "ldar w0, [x1]"),
        (A64Inst::LoadAcquire { size: H, rt: r(0), rn: r(1) }, "ldarh w0, [x1]"),
        (A64Inst::LoadAcquire { size: B, rt: r(0), rn: SP }, "ldarb w0, [sp]"),
        (A64Inst::StoreRelease { size: X, rt: r(0), rn: r(1) }, "stlr x0, [x1]"),
        (A64Inst::StoreRelease { size: W, rt: ZR, rn: r(1) }, "stlr wzr, [x1]"),
        (A64Inst::StoreRelease { size: H, rt: r(0), rn: r(1) }, "stlrh w0, [x1]"),
        (A64Inst::StoreRelease { size: B, rt: r(0), rn: r(1) }, "stlrb w0, [x1]"),
        (cas(X, false, false, r(0), r(1), r(2)), "cas x0, x1, [x2]"),
        (cas(X, true, false, r(0), r(1), r(2)), "casa x0, x1, [x2]"),
        (cas(X, false, true, r(0), r(1), r(2)), "casl x0, x1, [x2]"),
        (cas(X, true, true, r(0), r(1), r(2)), "casal x0, x1, [x2]"),
        (cas(W, true, true, r(0), r(1), r(2)), "casal w0, w1, [x2]"),
        (cas(H, true, false, r(0), r(1), r(2)), "casah w0, w1, [x2]"),
        (cas(B, false, true, r(0), r(1), SP), "caslb w0, w1, [sp]"),
        (cas(B, false, false, r(0), r(1), r(2)), "casb w0, w1, [x2]"),
        (A64Inst::Casp { size: Size::X, acquire: true, release: true, rs: r(0), rt: r(2), rn: r(4) }, "caspal x0, x1, x2, x3, [x4]"),
        (A64Inst::Casp { size: Size::W, acquire: false, release: false, rs: r(4), rt: r(6), rn: r(8) }, "casp w4, w5, w6, w7, [x8]"),
        (rmw(AtomicOp::Add, X, false, false, r(0), r(1), r(2)), "ldadd x0, x1, [x2]"),
        (rmw(AtomicOp::Add, X, true, true, r(0), r(1), r(2)), "ldaddal x0, x1, [x2]"),
        (rmw(AtomicOp::Add, W, true, false, r(0), r(1), r(2)), "ldadda w0, w1, [x2]"),
        (rmw(AtomicOp::Add, B, false, true, r(0), r(1), r(2)), "ldaddlb w0, w1, [x2]"),
        (rmw(AtomicOp::Add, X, false, false, r(0), ZR, r(2)), "stadd x0, [x2]"),
        (rmw(AtomicOp::Clr, X, true, true, r(0), r(1), r(2)), "ldclral x0, x1, [x2]"),
        (rmw(AtomicOp::Eor, H, true, true, r(0), r(1), r(2)), "ldeoralh w0, w1, [x2]"),
        (rmw(AtomicOp::Set, W, false, true, r(0), r(1), r(2)), "ldsetl w0, w1, [x2]"),
        (rmw(AtomicOp::Smax, X, true, false, r(0), r(1), r(2)), "ldsmaxa x0, x1, [x2]"),
        (rmw(AtomicOp::Smin, X, false, false, r(0), r(1), r(2)), "ldsmin x0, x1, [x2]"),
        (rmw(AtomicOp::Umax, B, true, true, r(0), r(1), r(2)), "ldumaxalb w0, w1, [x2]"),
        (rmw(AtomicOp::Umin, W, true, true, r(0), r(1), SP), "lduminal w0, w1, [sp]"),
        (rmw(AtomicOp::Swp, X, false, false, r(0), r(1), r(2)), "swp x0, x1, [x2]"),
        (rmw(AtomicOp::Swp, X, true, true, r(0), r(1), r(2)), "swpal x0, x1, [x2]"),
        (rmw(AtomicOp::Swp, H, true, false, r(0), r(1), r(2)), "swpah w0, w1, [x2]"),
        (rmw(AtomicOp::Swp, B, false, true, r(0), r(1), r(2)), "swplb w0, w1, [x2]"),
        (A64Inst::dmb(BarrierOpt::Ish), "dmb ish"),
        (A64Inst::dmb(BarrierOpt::IshLd), "dmb ishld"),
        (A64Inst::dmb(BarrierOpt::IshSt), "dmb ishst"),
        (A64Inst::dmb(BarrierOpt::Sy), "dmb sy"),
        (A64Inst::Barrier { kind: BarrierKind::Dsb, opt: BarrierOpt::Ish }, "dsb ish"),
        (A64Inst::Barrier { kind: BarrierKind::Dsb, opt: BarrierOpt::Sy }, "dsb sy"),
        (A64Inst::Isb, "isb"),
        (A64Inst::Clrex, "clrex"),
    ]
}

fn system() -> Vec<Case> {
    vec![
        (A64Inst::Nop, "nop"),
        (A64Inst::Hint { imm: 0 }, "nop"),
        (A64Inst::Hint { imm: 34 }, "hint #0x22"),
        (A64Inst::Hint { imm: 36 }, "hint #0x24"),
        (A64Inst::Hint { imm: 38 }, "hint #0x26"),
        (A64Inst::Brk { imm: 0 }, "brk #0"),
        (A64Inst::Brk { imm: 0xf000 }, "brk #0xf000"),
        (A64Inst::Brk { imm: 1 }, "brk #0x1"),
        (A64Inst::Udf { imm: 0 }, "udf #0x0"),
        (A64Inst::Udf { imm: 0xffff }, "udf #0xffff"),
        (A64Inst::Svc { imm: 0x80 }, "svc #0x80"),
        (A64Inst::Mrs { rt: r(0), reg: SysReg::TpidrEl0 }, "mrs x0, TPIDR_EL0"),
        (A64Inst::Mrs { rt: r(1), reg: SysReg::TpidrroEl0 }, "mrs x1, TPIDRRO_EL0"),
        (A64Inst::Mrs { rt: r(2), reg: SysReg::Nzcv }, "mrs x2, NZCV"),
        (A64Inst::Mrs { rt: r(3), reg: SysReg::Fpcr }, "mrs x3, FPCR"),
        (A64Inst::Mrs { rt: r(3), reg: SysReg::Fpsr }, "mrs x3, FPSR"),
        (A64Inst::Mrs { rt: r(4), reg: SysReg::CntvctEl0 }, "mrs x4, CNTVCT_EL0"),
        (A64Inst::Mrs { rt: r(4), reg: SysReg::CntfrqEl0 }, "mrs x4, CNTFRQ_EL0"),
        (A64Inst::Msr { reg: SysReg::TpidrEl0, rt: r(5) }, "msr TPIDR_EL0, x5"),
        (A64Inst::Msr { reg: SysReg::Nzcv, rt: r(6) }, "msr NZCV, x6"),
        (A64Inst::Msr { reg: SysReg::Fpcr, rt: ZR }, "msr FPCR, xzr"),
    ]
}

fn groups() -> Vec<(&'static str, Vec<Case>)> {
    vec![
        ("int_arith", int_arith()),
        ("int_logic", int_logic()),
        ("int_move", int_move()),
        ("int_muldiv", int_muldiv()),
        ("int_bits", int_bits()),
        ("int_cond", int_cond()),
        ("mem", mem()),
        ("branch", branch()),
        ("fp_scalar", fp_scalar()),
        ("neon", neon()),
        ("atomics", atomics()),
        ("system", system()),
    ]
}

// ---------------------------------------------------------------- harness

#[derive(Clone, Debug, PartialEq, Eq)]
struct Line {
    offset: u32,
    word: u32,
    text: String,
}

fn goldens_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("goldens")
}

fn objdump_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("WZ_LLVM_OBJDUMP") {
        return Some(PathBuf::from(p));
    }
    if let Ok(home) = std::env::var("HOME") {
        let tc = Path::new(&home).join(".rustup/toolchains");
        if let Ok(rd) = std::fs::read_dir(&tc) {
            let mut cands: Vec<PathBuf> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("nightly-2026-11-13"))
                })
                .map(|p| p.join("lib/rustlib/aarch64-apple-darwin/bin/llvm-objdump"))
                .filter(|p| p.exists())
                .collect();
            cands.sort();
            if let Some(p) = cands.into_iter().next() {
                return Some(p);
            }
        }
    }
    Some(PathBuf::from("llvm-objdump"))
}

fn build_object(name: &str, words: &[u32]) -> Vec<u8> {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut module = ObjectModule::new(target);
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    module.functions.push(DefinedFunction {
        symbol: SymbolDecl {
            id: ObjSymbolId(1),
            name: format!("wz_golden_{name}"),
            linkage: Linkage::Global,
            visibility: Visibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        },
        bytes,
        align: 4,
        relocs: Vec::new(),
        unwind: None,
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });
    let opts = ObjectOptions {
        unwind_info: false,
        fold_identical: false,
        fold_rodata: false,
        cold_section_split: false,
        emit_addrsig: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    write_object(&target, &module, &opts).expect("object emission")
}

/// Normalizes one llvm-objdump instruction text: drops `<sym+off>`
/// annotations and `;` comments, collapses whitespace.
fn normalize(text: &str) -> String {
    let mut s = text.to_owned();
    if let Some(i) = s.find(" <") {
        s.truncate(i);
    }
    if let Some(i) = s.find(" //") {
        s.truncate(i);
    }
    if let Some(i) = s.find(';') {
        s.truncate(i);
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn run_disassembler(name: &str, words: &[u32]) -> Vec<Line> {
    let obj = build_object(name, words);
    let dir = std::env::temp_dir().join(format!("wz_arm64_golden_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.o"));
    std::fs::write(&path, &obj).unwrap();
    let tool = objdump_path().unwrap();
    let out = Command::new(&tool)
        .args(["-d", "--mattr=+lse,+fullfp16,+dotprod,+crc"])
        .arg(&path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", tool.display()));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "disassembler failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut lines = Vec::new();
    for l in stdout.lines() {
        // "      2c: 1e6e1000     \tfmov\td0, #1.00000000"
        let t = l.trim_start();
        let Some((off, rest)) = t.split_once(':') else { continue };
        let Ok(offset) = u32::from_str_radix(off, 16) else { continue };
        let rest = rest.trim_start();
        let (hex, text) = rest.split_at(rest.find(char::is_whitespace).unwrap_or(rest.len()));
        if hex.len() != 8 {
            continue;
        }
        let Ok(word) = u32::from_str_radix(hex, 16) else { continue };
        lines.push(Line {
            offset,
            word,
            text: normalize(text),
        });
    }
    lines
}

fn format_golden(lines: &[Line]) -> String {
    let mut s = String::new();
    for l in lines {
        s.push_str(&format!("{:05x} {:08x} {}\n", l.offset, l.word, l.text));
    }
    s
}

fn parse_golden(text: &str) -> Vec<Line> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.splitn(3, ' ');
            let offset = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
            let word = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
            let text = it.next().unwrap_or("").to_owned();
            Line { offset, word, text }
        })
        .collect()
}

/// Expands `PC±N` and `PAGE+N` templates for an instruction at `pc`.
fn expand(expect: &str, pc: u32) -> String {
    let mut out = Vec::new();
    for tok in expect.split(' ') {
        let (core, trail) = match tok.strip_suffix(',') {
            Some(c) => (c, ","),
            None => (tok, ""),
        };
        let num = |n: &str| n.parse::<i64>().unwrap();
        let v = core
            .strip_prefix("PC+")
            .map(|n| i64::from(pc) + num(n))
            .or_else(|| core.strip_prefix("PC-").map(|n| i64::from(pc) - num(n)))
            .or_else(|| core.strip_prefix("PAGE+").map(|n| i64::from(pc & !0xfff) + num(n) * 4096));
        match v {
            Some(v) => out.push(format!("0x{:x}{trail}", v as u64)),
            None => out.push(tok.to_owned()),
        }
    }
    out.join(" ")
}

#[test]
fn golden_disassembly() {
    let regen = std::env::var_os("WZ_REGEN_GOLDENS").is_some_and(|v| v == "1");
    let live = std::env::var_os("WZ_LIVE_DISASM").is_some_and(|v| v == "1");
    let mut failures = Vec::new();
    let mut total = 0usize;
    for (name, cases) in groups() {
        let words: Vec<u32> = cases.iter().map(|(i, _)| encode(i)).collect();
        for ((inst, _), w) in cases.iter().zip(&words) {
            assert_eq!(try_encode(inst), Ok(*w), "try_encode disagrees for {inst:?}");
        }
        total += words.len();
        let path = goldens_dir().join(format!("{name}.txt"));
        if regen {
            let lines = run_disassembler(name, &words);
            std::fs::create_dir_all(goldens_dir()).unwrap();
            std::fs::write(&path, format_golden(&lines)).unwrap();
        }
        let golden_text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing golden {} ({e}); run with WZ_REGEN_GOLDENS=1", path.display()));
        let golden = parse_golden(&golden_text);
        if live && !regen {
            let lines = run_disassembler(name, &words);
            if lines != golden {
                failures.push(format!(
                    "[{name}] live disassembly differs from golden:\n--- golden\n{}--- live\n{}",
                    format_golden(&golden),
                    format_golden(&lines)
                ));
            }
        }
        if golden.len() != words.len() {
            failures.push(format!("[{name}] golden has {} lines, expected {}", golden.len(), words.len()));
            continue;
        }
        for (i, ((inst, expect), w)) in cases.iter().zip(&words).enumerate() {
            let g = &golden[i];
            let pc = 4 * i as u32;
            if g.offset != pc || g.word != *w {
                failures.push(format!("[{name}#{i}] word {w:08x} != golden {:08x} for {inst:?}", g.word));
                continue;
            }
            let want = normalize(&expand(expect, pc));
            if g.text != want {
                failures.push(format!("[{name}#{i}] {w:08x}: disassembler says `{}`, expected `{want}` for {inst:?}", g.text));
            }
        }
    }
    assert!(failures.is_empty(), "{} golden failures:\n{}", failures.len(), failures.join("\n"));
    eprintln!("golden_disassembly: {total} instruction forms checked");
}
