//! Out-of-range / invalid operand rejection: `try_encode` reports an error
//! and `encode` trips its `debug_assert!` (debug builds).

use wz_arm64::enc::*;

const X: Size = Size::X;
const W: Size = Size::W;

fn bad() -> Vec<(A64Inst, &'static str)> {
    let r = x;
    vec![
        (A64Inst::AddSubImm { op: AddSubOp::Add, size: X, rd: r(0), rn: r(1), imm12: 4096, lsl12: false }, "imm12 4096"),
        (A64Inst::AddSubImm { op: AddSubOp::Add, size: X, rd: r(0), rn: Gpr::ZR, imm12: 1, lsl12: false }, "zr as add-imm rn"),
        (A64Inst::AddSubImm { op: AddSubOp::Adds, size: X, rd: Gpr::SP, rn: r(1), imm12: 1, lsl12: false }, "sp as adds rd"),
        (A64Inst::AddSubShifted { op: AddSubOp::Add, size: W, rd: r(0), rn: r(1), rm: r(2), shift: Shift::Lsl, amount: 32 }, "w shift 32"),
        (A64Inst::AddSubShifted { op: AddSubOp::Add, size: X, rd: r(0), rn: r(1), rm: r(2), shift: Shift::Lsl, amount: 64 }, "x shift 64"),
        (A64Inst::AddSubShifted { op: AddSubOp::Add, size: X, rd: r(0), rn: r(1), rm: r(2), shift: Shift::Ror, amount: 1 }, "add ror"),
        (A64Inst::AddSubShifted { op: AddSubOp::Add, size: X, rd: Gpr::SP, rn: r(1), rm: r(2), shift: Shift::Lsl, amount: 0 }, "sp in shifted add"),
        (A64Inst::AddSubExtended { op: AddSubOp::Add, size: X, rd: r(0), rn: r(1), rm: r(2), extend: Extend::Uxtw, amount: 5 }, "extend shift 5"),
        (A64Inst::LogicalShifted { op: LogicOp::And, size: W, rd: r(0), rn: r(1), rm: r(2), shift: Shift::Lsl, amount: 40 }, "logic w shift"),
        (A64Inst::LogicalImm { op: LogicImmOp::And, size: W, rd: r(0), rn: r(1), imm: BitmaskImm::new(1 << 40, X).unwrap() }, "64-bit bitmask on w op"),
        (A64Inst::MovWide { op: MovWideOp::Movz, size: W, rd: r(0), imm16: 1, shift: 32 }, "movz w lsl 32"),
        (A64Inst::MovWide { op: MovWideOp::Movz, size: X, rd: r(0), imm16: 1, shift: 8 }, "movz lsl 8"),
        (A64Inst::Bitfield { op: BitfieldOp::Ubfm, size: W, rd: r(0), rn: r(1), immr: 32, imms: 0 }, "ubfm w immr 32"),
        (A64Inst::Bitfield { op: BitfieldOp::Ubfm, size: X, rd: r(0), rn: r(1), immr: 0, imms: 64 }, "ubfm imms 64"),
        (A64Inst::Extr { size: W, rd: r(0), rn: r(1), rm: r(2), lsb: 32 }, "extr w lsb 32"),
        (A64Inst::DataProc1 { op: DataProc1Op::Rev32, size: W, rd: r(0), rn: r(1) }, "rev32 w"),
        (A64Inst::DataProc2 { op: DataProc2Op::Crc32x, size: W, rd: r(0), rn: r(1), rm: r(2) }, "crc32x w"),
        (A64Inst::DataProc3 { op: DataProc3Op::Smulh, size: W, rd: r(0), rn: r(1), rm: r(2), ra: Gpr::ZR }, "smulh w"),
        (A64Inst::CondCompare { op: CondCmpOp::Ccmp, size: X, rn: r(0), rhs: CcmpRhs::Imm(32), nzcv: 0, cond: Cond::Eq }, "ccmp imm 32"),
        (A64Inst::CondCompare { op: CondCmpOp::Ccmp, size: X, rn: r(0), rhs: CcmpRhs::Imm(1), nzcv: 16, cond: Cond::Eq }, "nzcv 16"),
        (A64Inst::Adr { rd: r(0), offset: 1 << 20 }, "adr +1MiB"),
        (A64Inst::Adr { rd: r(0), offset: -(1 << 20) - 1 }, "adr -1MiB-1"),
        (A64Inst::Adrp { rd: r(0), pages: 1 << 20 }, "adrp +4GiB"),
        (A64Inst::LoadStore { op: LdStOp::LdrX, rt: r(0), rn: r(1), mode: AddrMode::Scaled(4) }, "ldr x misaligned scaled"),
        (A64Inst::LoadStore { op: LdStOp::LdrX, rt: r(0), rn: r(1), mode: AddrMode::Scaled(32768) }, "ldr x scaled > 4095*8"),
        (A64Inst::LoadStore { op: LdStOp::Ldrb, rt: r(0), rn: r(1), mode: AddrMode::Scaled(4096) }, "ldrb 4096"),
        (A64Inst::LoadStore { op: LdStOp::LdrX, rt: r(0), rn: r(1), mode: AddrMode::Unscaled(256) }, "ldur 256"),
        (A64Inst::LoadStore { op: LdStOp::LdrX, rt: r(0), rn: r(1), mode: AddrMode::PreIndex(-257) }, "pre -257"),
        (A64Inst::LoadStore { op: LdStOp::LdrX, rt: r(1), rn: r(1), mode: AddrMode::PostIndex(8) }, "writeback rt == rn"),
        (A64Inst::LoadStore { op: LdStOp::LdrX, rt: Gpr::SP, rn: r(1), mode: AddrMode::Scaled(0) }, "sp as rt"),
        (A64Inst::LoadStore { op: LdStOp::LdrX, rt: r(0), rn: Gpr::ZR, mode: AddrMode::Scaled(0) }, "zr as base"),
        (A64Inst::LoadStoreFp { load: true, size: FpMemSize::Q, rt: v(0), rn: r(1), mode: AddrMode::Scaled(8) }, "ldr q misaligned"),
        (A64Inst::LoadStorePair { op: PairOp::LdpX, rt: r(0), rt2: r(1), rn: r(2), mode: PairMode::Offset, offset: 512 }, "ldp +512"),
        (A64Inst::LoadStorePair { op: PairOp::LdpX, rt: r(0), rt2: r(1), rn: r(2), mode: PairMode::Offset, offset: -520 }, "ldp -520"),
        (A64Inst::LoadStorePair { op: PairOp::LdpX, rt: r(0), rt2: r(1), rn: r(2), mode: PairMode::Offset, offset: 4 }, "ldp misaligned"),
        (A64Inst::LoadStorePair { op: PairOp::LdpX, rt: r(3), rt2: r(3), rn: r(2), mode: PairMode::Offset, offset: 0 }, "ldp rt == rt2"),
        (A64Inst::LoadStorePairFp { load: true, size: FpMemSize::B, rt: v(0), rt2: v(1), rn: r(2), mode: PairMode::Offset, offset: 0 }, "ldp b"),
        (A64Inst::LoadLiteral { op: LitOp::X, rt: r(0), offset: 2 }, "literal misaligned"),
        (A64Inst::LoadLiteral { op: LitOp::X, rt: r(0), offset: 1 << 20 }, "literal +1MiB"),
        (A64Inst::B { offset: 1 << 27 }, "b +128MiB"),
        (A64Inst::B { offset: 6 }, "b misaligned"),
        (A64Inst::Bl { offset: -(1 << 27) - 4 }, "bl -128MiB-4"),
        (A64Inst::BCond { cond: Cond::Eq, offset: 1 << 20 }, "b.cond +1MiB"),
        (A64Inst::Cbz { nonzero: false, size: X, rt: r(0), offset: -(1 << 20) - 4 }, "cbz -1MiB-4"),
        (A64Inst::Tbz { nonzero: false, rt: r(0), bit: 0, offset: 1 << 15 }, "tbz +32KiB"),
        (A64Inst::Tbz { nonzero: false, rt: r(0), bit: 64, offset: 0 }, "tbz bit 64"),
        (A64Inst::Br { rn: Gpr::SP }, "br sp"),
        (A64Inst::Casp { size: X, acquire: false, release: false, rs: r(1), rt: r(2), rn: r(4) }, "casp odd rs"),
        (A64Inst::FpCvt { from: FpSize::D, to: FpSize::D, rd: v(0), rn: v(1) }, "fcvt d->d"),
        (A64Inst::FmovToGpr { size: FpSize::D, int_size: W, rd: r(0), rn: v(1) }, "fmov w, d"),
        (A64Inst::VecBinary { op: VecBinOp::Mul, arr: VArr::D2, rd: v(0), rn: v(1), rm: v(2) }, "mul 2d"),
        (A64Inst::VecBinary { op: VecBinOp::Add, arr: VArr::D1, rd: v(0), rn: v(1), rm: v(2) }, "add 1d"),
        (A64Inst::VecBinary { op: VecBinOp::And, arr: VArr::S4, rd: v(0), rn: v(1), rm: v(2) }, "and 4s"),
        (A64Inst::VecBinary { op: VecBinOp::Fadd, arr: VArr::B16, rd: v(0), rn: v(1), rm: v(2) }, "fadd 16b"),
        (A64Inst::VecBinary { op: VecBinOp::Sdot, arr: VArr::H8, rd: v(0), rn: v(1), rm: v(2) }, "sdot 8h"),
        (A64Inst::VecUnary { op: VecUnOp::Cnt, arr: VArr::H8, rd: v(0), rn: v(1) }, "cnt 8h"),
        (A64Inst::VecUnary { op: VecUnOp::Xtn, arr: VArr::D2, rd: v(0), rn: v(1) }, "xtn 2d"),
        (A64Inst::VecAcross { op: VecAcrossOp::Addv, arr: VArr::S2, rd: v(0), rn: v(1) }, "addv 2s"),
        (A64Inst::VecShiftImm { op: VecShiftOp::Shl, arr: VArr::S4, rd: v(0), rn: v(1), shift: 32 }, "shl 4s #32"),
        (A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::S4, rd: v(0), rn: v(1), shift: 0 }, "ushr #0"),
        (A64Inst::VecShiftImm { op: VecShiftOp::Sshr, arr: VArr::B16, rd: v(0), rn: v(1), shift: 9 }, "sshr 16b #9"),
        (A64Inst::VecDupElement { arr: VArr::S4, rd: v(0), rn: v(1), index: 4 }, "dup s[4]"),
        (A64Inst::VecUmov { elem: ElemSize::D, rd: r(0), rn: v(1), index: 2 }, "umov d[2]"),
        (A64Inst::VecSmov { elem: ElemSize::S, size: W, rd: r(0), rn: v(1), index: 0 }, "smov w, s"),
        (A64Inst::VecExt { q: false, rd: v(0), rn: v(1), rm: v(2), index: 8 }, "ext 8b #8"),
        (A64Inst::VecTbl { q: true, tbx: false, rd: v(0), rn: v(1), regs: 5, rm: v(2) }, "tbl 5 regs"),
        (A64Inst::VecMovi { arr: VArr::S4, rd: v(0), imm8: 1, shift: 4, invert: false }, "movi 4s lsl 4"),
        (A64Inst::VecMovi { arr: VArr::B16, rd: v(0), imm8: 1, shift: 0, invert: true }, "mvni 16b"),
        (A64Inst::VecLdSt1 { load: true, arr: VArr::S4, rt: v(0), regs: 0, rn: r(0), post: None }, "ld1 0 regs"),
        (A64Inst::Hint { imm: 128 }, "hint 128"),
    ]
}

#[test]
fn out_of_range_operands_are_rejected() {
    let cases = bad();
    for (inst, what) in &cases {
        assert!(try_encode(inst).is_err(), "{what}: expected rejection of {inst:?}");
    }
    eprintln!("{} invalid forms rejected", cases.len());
}

#[cfg(debug_assertions)]
#[test]
fn encode_debug_asserts_on_every_invalid_form() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let missed: Vec<_> = bad()
        .into_iter()
        .filter(|(inst, _)| std::panic::catch_unwind(|| encode(inst)).is_ok())
        .collect();
    std::panic::set_hook(hook);
    assert!(missed.is_empty(), "encode did not debug_assert for: {missed:?}");
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "add/sub immediate exceeds 4095")]
fn encode_panics_with_message() {
    encode(&A64Inst::add_imm(AddSubOp::Add, X, x(0), x(1), 5000));
}

#[test]
fn boundary_values_are_accepted() {
    let r = x;
    let ok = [
        A64Inst::AddSubImm { op: AddSubOp::Add, size: X, rd: Gpr::SP, rn: Gpr::SP, imm12: 4095, lsl12: true },
        A64Inst::Adr { rd: r(0), offset: (1 << 20) - 1 },
        A64Inst::Adr { rd: r(0), offset: -(1 << 20) },
        A64Inst::Adrp { rd: r(0), pages: -(1 << 20) },
        A64Inst::B { offset: (1 << 27) - 4 },
        A64Inst::B { offset: -(1 << 27) },
        A64Inst::BCond { cond: Cond::Eq, offset: -(1 << 20) },
        A64Inst::Tbz { nonzero: false, rt: r(0), bit: 63, offset: -(1 << 15) },
        A64Inst::LoadStore { op: LdStOp::LdrX, rt: r(0), rn: r(1), mode: AddrMode::Scaled(4095 * 8) },
        A64Inst::LoadStore { op: LdStOp::LdrX, rt: r(0), rn: r(1), mode: AddrMode::Unscaled(-256) },
        A64Inst::LoadStorePair { op: PairOp::LdpX, rt: r(0), rt2: r(1), rn: r(2), mode: PairMode::Offset, offset: -512 },
        A64Inst::LoadStorePairFp { load: true, size: FpMemSize::Q, rt: v(0), rt2: v(1), rn: r(2), mode: PairMode::Offset, offset: 1008 },
        A64Inst::VecShiftImm { op: VecShiftOp::Sshr, arr: VArr::D2, rd: v(0), rn: v(1), shift: 64 },
        A64Inst::VecTbl { q: true, tbx: true, rd: v(0), rn: v(31), regs: 4, rm: v(2) },
    ];
    for i in &ok {
        assert!(try_encode(i).is_ok(), "{i:?} should encode");
    }
}

#[test]
#[should_panic(expected = "0..=30")]
fn gpr_constructor_rejects_31() {
    let _ = Gpr::new(31);
}
