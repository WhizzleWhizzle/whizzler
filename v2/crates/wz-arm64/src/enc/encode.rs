//! A64 instruction encoder: [`A64Inst`] -> 32-bit instruction word.
//!
//! Every field is range-checked. [`encode`] reports violations through
//! `debug_assert!` (zero silent truncation in debug builds); [`try_encode`]
//! returns them as an [`EncodeError`] so callers can probe encodability.

use core::fmt;

use super::inst::*;
use super::regs::{ElemSize, FpMemSize, FpSize, Gpr, Size, VArr, VReg};

/// A field that does not fit its encoding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EncodeError {
    /// Human-readable description of the violated constraint.
    pub what: &'static str,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid AArch64 operand: {}", self.what)
    }
}

impl std::error::Error for EncodeError {}

/// Field checker shared by [`encode`] and [`try_encode`].
struct Chk {
    err: Option<EncodeError>,
}

impl Chk {
    #[inline]
    fn fail(&mut self, what: &'static str) {
        if self.err.is_none() {
            self.err = Some(EncodeError { what });
        }
    }

    #[inline]
    fn req(&mut self, ok: bool, what: &'static str) {
        if !ok {
            self.fail(what);
        }
    }

    /// Unsigned field of `bits` width.
    #[inline]
    fn u(&mut self, v: u64, bits: u32, what: &'static str) -> u32 {
        if v >> bits != 0 {
            self.fail(what);
        }
        (v & ((1u64 << bits) - 1)) as u32
    }

    /// Signed field of `bits` width (two's complement).
    #[inline]
    fn s(&mut self, v: i64, bits: u32, what: &'static str) -> u32 {
        let lim = 1i64 << (bits - 1);
        if v < -lim || v >= lim {
            self.fail(what);
        }
        ((v as u64) & ((1u64 << bits) - 1)) as u32
    }

    /// Signed byte offset that must be a multiple of `1 << log2`, scaled into
    /// a `bits`-wide field.
    #[inline]
    fn s_scaled(&mut self, v: i64, log2: u32, bits: u32, what: &'static str) -> u32 {
        if v & ((1i64 << log2) - 1) != 0 {
            self.fail(what);
        }
        self.s(v >> log2, bits, what)
    }

    /// Register in a position where 31 means the stack pointer.
    #[inline]
    fn sp(&mut self, r: Gpr) -> u32 {
        if r.is_zr() {
            self.fail("zero register used where 31 encodes SP");
        }
        r.hw()
    }

    /// Register in a position where 31 means the zero register.
    #[inline]
    fn zr(&mut self, r: Gpr) -> u32 {
        if r.is_sp() {
            self.fail("SP used where 31 encodes the zero register");
        }
        r.hw()
    }

    /// Register that must be a real general register (`x0..x30`).
    #[inline]
    fn gp(&mut self, r: Gpr) -> u32 {
        if r.is_sp() || r.is_zr() {
            self.fail("SP/ZR not allowed here");
        }
        r.hw()
    }
}

/// Encodes `inst`. Field violations trigger a `debug_assert!`; in release
/// builds the offending fields are masked (use [`try_encode`] to check).
pub fn encode(inst: &A64Inst) -> u32 {
    let mut c = Chk { err: None };
    let word = enc(inst, &mut c);
    debug_assert!(c.err.is_none(), "{} in {:?}", c.err.unwrap(), inst);
    word
}

/// Encodes `inst`, returning the first violated constraint as an error.
pub fn try_encode(inst: &A64Inst) -> Result<u32, EncodeError> {
    let mut c = Chk { err: None };
    let word = enc(inst, &mut c);
    match c.err {
        None => Ok(word),
        Some(e) => Err(e),
    }
}

fn shift_amount(c: &mut Chk, size: Size, amount: u8) -> u32 {
    c.u(u64::from(amount), if size == Size::X { 6 } else { 5 }, "shift amount exceeds register width")
}

#[allow(clippy::too_many_arguments)]
fn ldst_fields(op_size: u32, v: u32, opc: u32, scale_log2: u32, rt: u32, rn: Gpr, mode: AddrMode, c: &mut Chk) -> u32 {
    let base = (op_size << 30) | (0b111 << 27) | (v << 26) | (opc << 22);
    let rn = c.sp(rn);
    match mode {
        AddrMode::Scaled(off) => {
            let off = u64::from(off);
            if off & ((1 << scale_log2) - 1) != 0 {
                c.fail("scaled offset is not a multiple of the access size");
            }
            let imm12 = c.u(off >> scale_log2, 12, "scaled offset exceeds 4095 * size");
            base | (1 << 24) | (imm12 << 10) | (rn << 5) | rt
        }
        AddrMode::Unscaled(off) | AddrMode::PreIndex(off) | AddrMode::PostIndex(off) => {
            let idx = match mode {
                AddrMode::Unscaled(_) => 0b00,
                AddrMode::PostIndex(_) => 0b01,
                _ => 0b11,
            };
            let imm9 = c.s(i64::from(off), 9, "simm9 offset out of range -256..=255");
            base | (imm9 << 12) | (idx << 10) | (rn << 5) | rt
        }
        AddrMode::Reg { rm, extend, shifted } => {
            let rm = c.zr(rm);
            base | (1 << 21)
                | (rm << 16)
                | (extend.option() << 13)
                | (u32::from(shifted) << 12)
                | (0b10 << 10)
                | (rn << 5)
                | rt
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pair_fields(opc: u32, v: u32, l: u32, scale_log2: u32, rt: u32, rt2: u32, rn: Gpr, mode: PairMode, off: i16, c: &mut Chk) -> u32 {
    let m = match mode {
        PairMode::PostIndex => 0b001,
        PairMode::Offset => 0b010,
        PairMode::PreIndex => 0b011,
    };
    let rn = c.sp(rn);
    let imm7 = c.s_scaled(i64::from(off), scale_log2, 7, "pair offset not a scaled simm7");
    (opc << 30) | (0b101 << 27) | (v << 26) | (m << 23) | (l << 22) | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt
}

fn fp_mem_fields(size: FpMemSize, load: bool) -> (u32, u32) {
    // (size, opc) for SIMD&FP single-register loads/stores.
    let l = u32::from(load);
    match size {
        FpMemSize::B => (0, l),
        FpMemSize::H => (1, l),
        FpMemSize::S => (2, l),
        FpMemSize::D => (3, l),
        FpMemSize::Q => (0, 0b10 | l),
    }
}

/// `imm5` for a vector element index.
fn elem_imm5(c: &mut Chk, elem: ElemSize, index: u8) -> u32 {
    let l = elem.log2();
    let idx = c.u(u64::from(index), 4 - l, "vector element index out of range");
    (idx << (l + 1)) | (1 << l)
}

fn need_vec_arr(c: &mut Chk, arr: VArr) {
    c.req(arr != VArr::D1, "1D arrangement not allowed for this vector operation");
}

fn need_bytes_arr(c: &mut Chk, arr: VArr) {
    c.req(matches!(arr, VArr::B8 | VArr::B16), "bitwise vector operation requires 8B/16B");
}

fn three_same(q: u32, u: u32, size: u32, opcode: u32, rd: VReg, rn: VReg, rm: VReg) -> u32 {
    0x0E20_0400 | (q << 30) | (u << 29) | (size << 22) | (rm.hw() << 16) | (opcode << 11) | (rn.hw() << 5) | rd.hw()
}

fn two_misc(q: u32, u: u32, size: u32, opcode: u32, rd: VReg, rn: VReg) -> u32 {
    0x0E20_0800 | (q << 30) | (u << 29) | (size << 22) | (opcode << 12) | (rn.hw() << 5) | rd.hw()
}

fn enc_vec_binary(c: &mut Chk, op: VecBinOp, arr: VArr, rd: VReg, rn: VReg, rm: VReg) -> u32 {
    use VecBinOp::*;
    let q = arr.q();
    let size = arr.size();
    // Integer three-same: (U, opcode, allow_d)
    let int = match op {
        Add => Some((0, 0b10000, true)),
        Sub => Some((1, 0b10000, true)),
        Mul => Some((0, 0b10011, false)),
        Sqdmulh => Some((0, 0b10110, false)),
        Sqrdmulh => Some((1, 0b10110, false)),
        Mla => Some((0, 0b10010, false)),
        Mls => Some((1, 0b10010, false)),
        Cmeq => Some((1, 0b10001, true)),
        Cmtst => Some((0, 0b10001, true)),
        Cmgt => Some((0, 0b00110, true)),
        Cmhi => Some((1, 0b00110, true)),
        Cmge => Some((0, 0b00111, true)),
        Cmhs => Some((1, 0b00111, true)),
        Sqadd => Some((0, 0b00001, true)),
        Uqadd => Some((1, 0b00001, true)),
        Urhadd => Some((1, 0b00010, false)),
        Sqsub => Some((0, 0b00101, true)),
        Uqsub => Some((1, 0b00101, true)),
        Sshl => Some((0, 0b01000, true)),
        Ushl => Some((1, 0b01000, true)),
        Smax => Some((0, 0b01100, false)),
        Umax => Some((1, 0b01100, false)),
        Smin => Some((0, 0b01101, false)),
        Umin => Some((1, 0b01101, false)),
        Sabd => Some((0, 0b01110, false)),
        Uabd => Some((1, 0b01110, false)),
        Smaxp => Some((0, 0b10100, false)),
        Umaxp => Some((1, 0b10100, false)),
        Sminp => Some((0, 0b10101, false)),
        Uminp => Some((1, 0b10101, false)),
        Addp => Some((0, 0b10111, true)),
        _ => None,
    };
    if let Some((u, opcode, allow_d)) = int {
        need_vec_arr(c, arr);
        if !allow_d {
            c.req(arr.elem() != ElemSize::D, "operation has no 64-bit element form");
        }
        return three_same(q, u, size, opcode, rd, rn, rm);
    }
    // Bitwise: size field selects the op.
    let logic = match op {
        And => Some((0, 0b00)),
        Bic => Some((0, 0b01)),
        Orr => Some((0, 0b10)),
        Orn => Some((0, 0b11)),
        Eor => Some((1, 0b00)),
        Bsl => Some((1, 0b01)),
        Bit => Some((1, 0b10)),
        Bif => Some((1, 0b11)),
        _ => None,
    };
    if let Some((u, sz)) = logic {
        need_bytes_arr(c, arr);
        return three_same(q, u, sz, 0b00011, rd, rn, rm);
    }
    // Floating point: (U, a, opcode5, fp16 opcode3)
    let fp = match op {
        Fadd => Some((0, 0, 0b11010, 0b010)),
        Fsub => Some((0, 1, 0b11010, 0b010)),
        Fmul => Some((1, 0, 0b11011, 0b011)),
        Fdiv => Some((1, 0, 0b11111, 0b111)),
        Fmax => Some((0, 0, 0b11110, 0b110)),
        Fmin => Some((0, 1, 0b11110, 0b110)),
        Fmaxnm => Some((0, 0, 0b11000, 0b000)),
        Fminnm => Some((0, 1, 0b11000, 0b000)),
        Fmaxp => Some((1, 0, 0b11110, 0b110)),
        Fminp => Some((1, 1, 0b11110, 0b110)),
        Fmaxnmp => Some((1, 0, 0b11000, 0b000)),
        Fminnmp => Some((1, 1, 0b11000, 0b000)),
        Fmla => Some((0, 0, 0b11001, 0b001)),
        Fmls => Some((0, 1, 0b11001, 0b001)),
        Faddp => Some((1, 0, 0b11010, 0b010)),
        Frecps => Some((0, 0, 0b11111, 0b111)),
        Frsqrts => Some((0, 1, 0b11111, 0b111)),
        Fcmeq => Some((0, 0, 0b11100, 0b100)),
        Fcmge => Some((1, 0, 0b11100, 0b100)),
        Fcmgt => Some((1, 1, 0b11100, 0b100)),
        _ => None,
    };
    if let Some((u, a, opcode, op3)) = fp {
        return match arr {
            VArr::H4 | VArr::H8 => {
                0x0E40_0400 | (q << 30) | (u << 29) | (a << 23) | (rm.hw() << 16) | (op3 << 11) | (rn.hw() << 5) | rd.hw()
            }
            VArr::S2 | VArr::S4 | VArr::D2 => {
                let sz = u32::from(arr == VArr::D2);
                three_same(q, u, (a << 1) | sz, opcode, rd, rn, rm)
            }
            _ => {
                c.fail("FP vector operation requires 4H/8H/2S/4S/2D");
                0
            }
        };
    }
    let perm = match op {
        Uzp1 => Some(0b001),
        Trn1 => Some(0b010),
        Zip1 => Some(0b011),
        Uzp2 => Some(0b101),
        Trn2 => Some(0b110),
        Zip2 => Some(0b111),
        _ => None,
    };
    if let Some(opcode) = perm {
        need_vec_arr(c, arr);
        return 0x0E00_0800 | (q << 30) | (size << 22) | (rm.hw() << 16) | (opcode << 12) | (rn.hw() << 5) | rd.hw();
    }
    // Widening multiply-accumulate (`smlal`/`umlal`/`smlsl`/`umlsl`) and widening multiply (`smull`/`umull`).
    let wide_mla = match op {
        Smlal => Some((0u32, 0u32, 0b1000u32)),
        Smlal2 => Some((1, 0, 0b1000)),
        Umlal => Some((0, 1, 0b1000)),
        Umlal2 => Some((1, 1, 0b1000)),
        Smlsl => Some((0, 0, 0b1010)),
        Smlsl2 => Some((1, 0, 0b1010)),
        Umlsl => Some((0, 1, 0b1010)),
        Umlsl2 => Some((1, 1, 0b1010)),
        Smull => Some((0, 0, 0b1100)),
        Smull2 => Some((1, 0, 0b1100)),
        Umull => Some((0, 1, 0b1100)),
        Umull2 => Some((1, 1, 0b1100)),
        _ => None,
    };
    if let Some((wq, u, opcode)) = wide_mla {
        c.req(size <= 2, "widening MLA source element must be B/H/S");
        return 0x0E20_0000
            | (wq << 30)
            | (u << 29)
            | (size << 22)
            | (rm.hw() << 16)
            | (opcode << 12)
            | (rn.hw() << 5)
            | rd.hw();
    }
    // Dot product.
    let u = u32::from(op == Udot);
    c.req(matches!(arr, VArr::S2 | VArr::S4), "dot product destination must be 2S/4S");
    0x0E80_9400 | (q << 30) | (u << 29) | (rm.hw() << 16) | (rn.hw() << 5) | rd.hw()
}

fn enc_vec_indexed(
    c: &mut Chk,
    op: VecIndexedOp,
    arr: VArr,
    rd: VReg,
    rn: VReg,
    rm: VReg,
    index: u8,
) -> u32 {
    use VecIndexedOp::*;
    let (u, opcode, is_fp) = match op {
        Mul => (0u32, 0b1000u32, false),
        Mla => (1, 0b0000, false),
        Mls => (1, 0b0100, false),
        Sqdmulh => (0, 0b1100, false),
        Sqrdmulh => (0, 0b1101, false),
        Fmul => (0, 0b1001, true),
        Fmla => (0, 0b0001, true),
        Fmls => (0, 0b0101, true),
    };
    let q = arr.q();
    let (size, l, m, rm4, h) = match arr {
        VArr::H4 | VArr::H8 if !is_fp => {
            c.req(rm.hw() < 16, "halfword indexed vector operand requires v0..=v15");
            c.req(index < 8, "halfword vector element index out of 0..=7");
            let idx = u32::from(index);
            // ARMv8-A `index = H:L:M` (`idx[2]:idx[1]:idx[0]`).
            (1u32, (idx >> 1) & 1, idx & 1, rm.hw() & 0xf, (idx >> 2) & 1)
        }
        VArr::S2 | VArr::S4 => {
            c.req(index < 4, "singleword vector element index out of 0..=3");
            let idx = u32::from(index);
            // ARMv8-A `index = H:L` (`idx[1]:idx[0]`), `M = rm[4]`.
            (2u32, idx & 1, (rm.hw() >> 4) & 1, rm.hw() & 0xf, (idx >> 1) & 1)
        }
        VArr::D2 if is_fp => {
            c.req(index < 2, "doubleword vector element index out of 0..=1");
            let idx = u32::from(index);
            // ARMv8-A `size = 11, L = 0, H = idx[0], M = rm[4]`.
            (3u32, 0u32, (rm.hw() >> 4) & 1, rm.hw() & 0xf, idx & 1)
        }
        _ => {
            c.fail("unsupported arrangement for indexed vector operation");
            return 0;
        }
    };
    0x0F00_0000
        | (q << 30)
        | (u << 29)
        | (size << 22)
        | (l << 21)
        | (m << 20)
        | (rm4 << 16)
        | (opcode << 12)
        | (h << 11)
        | (rn.hw() << 5)
        | rd.hw()
}

fn enc_vec_unary(c: &mut Chk, op: VecUnOp, arr: VArr, rd: VReg, rn: VReg) -> u32 {
    use VecUnOp::*;
    let q = arr.q();
    let size = arr.size();
    if op == Rbit {
        need_bytes_arr(c, arr);
        return two_misc(q, 1, 0b01, 0b00101, rd, rn);
    }
    let int = match op {
        Cnt => Some((0, 0b00101, 0)),
        Not => Some((1, 0b00101, 0)),
        Abs => Some((0, 0b01011, 3)),
        Neg => Some((1, 0b01011, 3)),
        Clz => Some((1, 0b00100, 2)),
        Cls => Some((0, 0b00100, 2)),
        Rev16 => Some((0, 0b00001, 0)),
        Rev32 => Some((1, 0b00000, 1)),
        Rev64 => Some((0, 0b00000, 2)),
        CmeqZero => Some((0, 0b01001, 3)),
        CmgeZero => Some((1, 0b01000, 3)),
        CmgtZero => Some((0, 0b01000, 3)),
        CmleZero => Some((1, 0b01001, 3)),
        CmltZero => Some((0, 0b01010, 3)),
        _ => None,
    };
    if let Some((u, opcode, max_size)) = int {
        need_vec_arr(c, arr);
        c.req(size <= max_size, "element size not supported by this vector operation");
        if matches!(op, Cnt | Not) {
            return two_misc(q, u, 0, opcode, rd, rn);
        }
        return two_misc(q, u, size, opcode, rd, rn);
    }
    let narrow = match op {
        Xtn => Some((0, 0b10010)),
        Sqxtn => Some((0, 0b10100)),
        Uqxtn => Some((1, 0b10100)),
        _ => None,
    };
    if let Some((u, opcode)) = narrow {
        c.req(arr.elem() != ElemSize::D, "narrowing destination cannot be 64-bit elements");
        return two_misc(q, u, size, opcode, rd, rn);
    }
    if matches!(op, Fcvtl | Fcvtl2) {
        c.req(matches!(arr, VArr::S4 | VArr::D2), "fcvtl/fcvtl2 destination must be 4S or 2D");
        let sz = u32::from(arr == VArr::D2);
        return two_misc(u32::from(op == Fcvtl2), 0, sz, 0b10111, rd, rn);
    }
    if matches!(op, Fcvtn | Fcvtn2) {
        let ok = match op {
            Fcvtn => matches!(arr, VArr::H4 | VArr::S2),
            Fcvtn2 => matches!(arr, VArr::H8 | VArr::S4),
            _ => false,
        };
        c.req(ok, "fcvtn requires 4H/2S and fcvtn2 requires 8H/4S");
        let sz = u32::from(matches!(arr, VArr::S2 | VArr::S4));
        return two_misc(u32::from(op == Fcvtn2), 0, sz, 0b10110, rd, rn);
    }
    // FP: (U, size_hi, opcode); size = size_hi:sz
    let (u, hi, opcode) = match op {
        Fabs => (0, 1, 0b01111),
        Fneg => (1, 1, 0b01111),
        Fsqrt => (1, 1, 0b11111),
        Frintn => (0, 0, 0b11000),
        Frintm => (0, 0, 0b11001),
        Frintp => (0, 1, 0b11000),
        Frintz => (0, 1, 0b11001),
        Frinta => (1, 0, 0b11000),
        Frintx => (1, 0, 0b11001),
        Frinti => (1, 1, 0b11001),
        Fcvtzs => (0, 1, 0b11011),
        Fcvtzu => (1, 1, 0b11011),
        Fcvtns => (0, 0, 0b11010),
        Fcvtnu => (1, 0, 0b11010),
        Fcvtas => (0, 0, 0b11100),
        Fcvtau => (1, 0, 0b11100),
        Fcvtms => (0, 0, 0b11011),
        Fcvtmu => (1, 0, 0b11011),
        Fcvtps => (0, 1, 0b11010),
        Fcvtpu => (1, 1, 0b11010),
        Scvtf => (0, 0, 0b11101),
        Ucvtf => (1, 0, 0b11101),
        Frecpe => (0, 1, 0b11101),
        Frsqrte => (1, 1, 0b11101),
        FcmeqZero => (0, 1, 0b01101),
        FcmgtZero => (0, 1, 0b01100),
        FcmgeZero => (1, 1, 0b01100),
        FcmltZero => (0, 1, 0b01110),
        FcmleZero => (1, 1, 0b01101),
        _ => unreachable!(),
    };
    if matches!(arr, VArr::H4 | VArr::H8) {
        // FP16 two-register miscellaneous shifts the 2S base by `0x0058_0000`.
        return two_misc(q, u, hi << 1, opcode, rd, rn) | 0x0058_0000;
    }
    c.req(matches!(arr, VArr::S2 | VArr::S4 | VArr::D2), "FP vector operation requires 4H/8H/2S/4S/2D");
    let sz = u32::from(arr == VArr::D2);
    two_misc(q, u, (hi << 1) | sz, opcode, rd, rn)
}

fn enc_vec_shift(c: &mut Chk, op: VecShiftOp, arr: VArr, rd: VReg, rn: VReg, shift: u8) -> u32 {
    use VecShiftOp::*;
    let q = arr.q();
    let esize = arr.elem().bits();
    let shift = u32::from(shift);
    let (u, opcode, immhb) = match op {
        Shl => {
            need_vec_arr(c, arr);
            c.req(shift < esize, "shl amount must be < element size");
            (0, 0b01010, esize + shift)
        }
        Sshr | Ushr => {
            need_vec_arr(c, arr);
            c.req(shift >= 1 && shift <= esize, "right shift amount must be in 1..=esize");
            (u32::from(op == Ushr), 0b00000, 2 * esize - shift)
        }
        Ssra | Usra => {
            need_vec_arr(c, arr);
            c.req(shift >= 1 && shift <= esize, "shift-accumulate amount must be in 1..=esize");
            (u32::from(op == Usra), 0b00010, 2 * esize - shift)
        }
        Sri => {
            need_vec_arr(c, arr);
            c.req(shift >= 1 && shift <= esize, "sri amount must be in 1..=esize");
            (1, 0b01000, 2 * esize - shift)
        }
        Sshll | Ushll => {
            c.req(arr.elem() != ElemSize::D, "widening source cannot be 64-bit elements");
            c.req(shift < esize, "widening shift must be < source element size");
            (u32::from(op == Ushll), 0b10100, esize + shift)
        }
        Shrn => {
            c.req(arr.elem() != ElemSize::D, "narrowing destination cannot be 64-bit elements");
            c.req(shift >= 1 && shift <= esize, "shrn amount must be in 1..=esize");
            (0, 0b10000, 2 * esize - shift)
        }
    };
    let immhb = immhb & 0x7f;
    0x0F00_0400 | (q << 30) | (u << 29) | (immhb << 16) | (opcode << 11) | (rn.hw() << 5) | rd.hw()
}

fn enc_movi(c: &mut Chk, arr: VArr, rd: VReg, imm8: u8, shift: u8, invert: bool) -> u32 {
    let (op, cmode) = match arr.elem() {
        ElemSize::B => {
            c.req(shift == 0 && !invert, "8-bit movi takes no shift and no inversion");
            (0, 0b1110)
        }
        ElemSize::H => {
            c.req(shift == 0 || shift == 8, "16-bit movi shift must be 0 or 8");
            (u32::from(invert), 0b1000 | (u32::from((shift / 8) & 1) << 1))
        }
        ElemSize::S => {
            c.req(shift.is_multiple_of(8) && shift <= 24, "32-bit movi shift must be 0/8/16/24");
            (u32::from(invert), (u32::from(shift / 8) & 3) << 1)
        }
        ElemSize::D => {
            c.req(shift == 0 && !invert, "64-bit movi takes a byte mask, no shift");
            (1, 0b1110)
        }
    };
    mod_imm(arr.q(), op, cmode, 0, imm8, rd)
}

fn enc_vec_orr_bic_imm(
    c: &mut Chk,
    arr: VArr,
    rd: VReg,
    imm8: u8,
    shift: u8,
    is_bic: bool,
) -> u32 {
    let cmode = match arr {
        VArr::H4 | VArr::H8 => {
            c.req(shift == 0 || shift == 8, "16-bit orr/bic imm shift must be 0 or 8");
            0b1001 | (u32::from((shift / 8) & 1) << 1)
        }
        VArr::S2 | VArr::S4 => {
            c.req(shift.is_multiple_of(8) && shift <= 24, "32-bit orr/bic imm shift must be 0/8/16/24");
            (u32::from((shift / 8) & 3) << 1) | 1
        }
        _ => {
            c.fail("vector orr/bic immediate requires 4H/8H/2S/4S");
            0
        }
    };
    mod_imm(arr.q(), u32::from(is_bic), cmode, 0, imm8, rd)
}

fn mod_imm(q: u32, op: u32, cmode: u32, o2: u32, imm8: u8, rd: VReg) -> u32 {
    let imm8 = u32::from(imm8);
    0x0F00_0400 | (q << 30) | (op << 29) | ((imm8 >> 5) << 16) | (cmode << 12) | (o2 << 11) | ((imm8 & 0x1f) << 5) | rd.hw()
}

fn enc(inst: &A64Inst, c: &mut Chk) -> u32 {
    use A64Inst::*;
    match *inst {
        // ------------------------------------------------------- integer
        AddSubImm {
            op,
            size,
            rd,
            rn,
            imm12,
            lsl12,
        } => {
            let (o, s) = op.op_s();
            let rd = if s == 1 { c.zr(rd) } else { c.sp(rd) };
            let rn = c.sp(rn);
            let imm = c.u(u64::from(imm12), 12, "add/sub immediate exceeds 4095");
            (size.sf() << 31) | (o << 30) | (s << 29) | (0b100010 << 23) | (u32::from(lsl12) << 22) | (imm << 10) | (rn << 5) | rd
        }
        AddSubShifted {
            op,
            size,
            rd,
            rn,
            rm,
            shift,
            amount,
        } => {
            let (o, s) = op.op_s();
            c.req(shift != super::regs::Shift::Ror, "add/sub cannot use ROR");
            let amt = shift_amount(c, size, amount);
            (size.sf() << 31)
                | (o << 30)
                | (s << 29)
                | (0b01011 << 24)
                | (shift.enc() << 22)
                | (c.zr(rm) << 16)
                | (amt << 10)
                | (c.zr(rn) << 5)
                | c.zr(rd)
        }
        AddSubExtended {
            op,
            size,
            rd,
            rn,
            rm,
            extend,
            amount,
        } => {
            let (o, s) = op.op_s();
            let rd = if s == 1 { c.zr(rd) } else { c.sp(rd) };
            let amt = c.u(u64::from(amount), 3, "extend shift exceeds 4");
            c.req(amount <= 4, "extend shift exceeds 4");
            (size.sf() << 31)
                | (o << 30)
                | (s << 29)
                | (0b01011001 << 21)
                | (c.zr(rm) << 16)
                | (extend.enc() << 13)
                | (amt << 10)
                | (c.sp(rn) << 5)
                | rd
        }
        AddSubCarry { op, size, rd, rn, rm } => {
            let (o, s) = match op {
                CarryOp::Adc => (0, 0),
                CarryOp::Adcs => (0, 1),
                CarryOp::Sbc => (1, 0),
                CarryOp::Sbcs => (1, 1),
            };
            (size.sf() << 31) | (o << 30) | (s << 29) | (0b11010000 << 21) | (c.zr(rm) << 16) | (c.zr(rn) << 5) | c.zr(rd)
        }
        LogicalShifted {
            op,
            size,
            rd,
            rn,
            rm,
            shift,
            amount,
        } => {
            let (opc, n) = op.opc_n();
            let amt = shift_amount(c, size, amount);
            (size.sf() << 31)
                | (opc << 29)
                | (0b01010 << 24)
                | (shift.enc() << 22)
                | (n << 21)
                | (c.zr(rm) << 16)
                | (amt << 10)
                | (c.zr(rn) << 5)
                | c.zr(rd)
        }
        LogicalImm { op, size, rd, rn, imm } => {
            let opc = match op {
                LogicImmOp::And => 0,
                LogicImmOp::Orr => 1,
                LogicImmOp::Eor => 2,
                LogicImmOp::Ands => 3,
            };
            c.req(size == Size::X || imm.n() == 0, "64-bit bitmask immediate used with 32-bit op");
            let rd = if opc == 3 { c.zr(rd) } else { c.sp(rd) };
            (size.sf() << 31)
                | (opc << 29)
                | (0b100100 << 23)
                | (u32::from(imm.n()) << 22)
                | (u32::from(imm.immr()) << 16)
                | (u32::from(imm.imms()) << 10)
                | (c.zr(rn) << 5)
                | rd
        }
        MovWide {
            op,
            size,
            rd,
            imm16,
            shift,
        } => {
            let opc = match op {
                MovWideOp::Movn => 0b00,
                MovWideOp::Movz => 0b10,
                MovWideOp::Movk => 0b11,
            };
            c.req(shift.is_multiple_of(16), "move-wide shift must be a multiple of 16");
            let hw = u32::from(shift / 16);
            c.req(hw < if size == Size::X { 4 } else { 2 }, "move-wide shift exceeds register width");
            (size.sf() << 31) | (opc << 29) | (0b100101 << 23) | ((hw & 3) << 21) | (u32::from(imm16) << 5) | c.zr(rd)
        }
        DataProc3 {
            op,
            size,
            rd,
            rn,
            rm,
            ra,
        } => {
            let (op31, o0) = match op {
                DataProc3Op::Madd => (0b000, 0),
                DataProc3Op::Msub => (0b000, 1),
                DataProc3Op::Smaddl => (0b001, 0),
                DataProc3Op::Smsubl => (0b001, 1),
                DataProc3Op::Smulh => (0b010, 0),
                DataProc3Op::Umaddl => (0b101, 0),
                DataProc3Op::Umsubl => (0b101, 1),
                DataProc3Op::Umulh => (0b110, 0),
            };
            if op31 != 0 {
                c.req(size == Size::X, "long/high multiply is 64-bit only");
            }
            if matches!(op, DataProc3Op::Smulh | DataProc3Op::Umulh) {
                c.req(ra.is_zr(), "smulh/umulh take no accumulator");
            }
            (size.sf() << 31)
                | (0b11011 << 24)
                | (op31 << 21)
                | (c.zr(rm) << 16)
                | (o0 << 15)
                | (c.zr(ra) << 10)
                | (c.zr(rn) << 5)
                | c.zr(rd)
        }
        DataProc2 { op, size, rd, rn, rm } => {
            use DataProc2Op::*;
            let opcode = match op {
                Udiv => 0b000010,
                Sdiv => 0b000011,
                Lslv => 0b001000,
                Lsrv => 0b001001,
                Asrv => 0b001010,
                Rorv => 0b001011,
                Crc32b => 0b010000,
                Crc32h => 0b010001,
                Crc32w => 0b010010,
                Crc32x => 0b010011,
                Crc32cb => 0b010100,
                Crc32ch => 0b010101,
                Crc32cw => 0b010110,
                Crc32cx => 0b010111,
            };
            if opcode & 0b010000 != 0 {
                let want_x = matches!(op, Crc32x | Crc32cx);
                c.req((size == Size::X) == want_x, "crc32 operand size mismatch");
            }
            (size.sf() << 31) | (0b11010110 << 21) | (c.zr(rm) << 16) | (opcode << 10) | (c.zr(rn) << 5) | c.zr(rd)
        }
        DataProc1 { op, size, rd, rn } => {
            let opcode = match (op, size) {
                (DataProc1Op::Rbit, _) => 0b000000,
                (DataProc1Op::Rev16, _) => 0b000001,
                (DataProc1Op::Rev32, Size::X) => 0b000010,
                (DataProc1Op::Rev32, Size::W) => {
                    c.fail("rev32 is 64-bit only (use rev for 32-bit)");
                    0b000010
                }
                (DataProc1Op::Rev, Size::W) => 0b000010,
                (DataProc1Op::Rev, Size::X) => 0b000011,
                (DataProc1Op::Clz, _) => 0b000100,
                (DataProc1Op::Cls, _) => 0b000101,
            };
            (size.sf() << 31) | (0b1011010110 << 21) | (opcode << 10) | (c.zr(rn) << 5) | c.zr(rd)
        }
        Bitfield {
            op,
            size,
            rd,
            rn,
            immr,
            imms,
        } => {
            let opc = match op {
                BitfieldOp::Sbfm => 0,
                BitfieldOp::Bfm => 1,
                BitfieldOp::Ubfm => 2,
            };
            let bits = if size == Size::X { 6 } else { 5 };
            let immr = c.u(u64::from(immr), bits, "bitfield immr exceeds register width");
            let imms = c.u(u64::from(imms), bits, "bitfield imms exceeds register width");
            (size.sf() << 31) | (opc << 29) | (0b100110 << 23) | (size.sf() << 22) | (immr << 16) | (imms << 10) | (c.zr(rn) << 5) | c.zr(rd)
        }
        Extr { size, rd, rn, rm, lsb } => {
            let bits = if size == Size::X { 6 } else { 5 };
            let lsb = c.u(u64::from(lsb), bits, "extr lsb exceeds register width");
            (size.sf() << 31) | (0b100111 << 23) | (size.sf() << 22) | (c.zr(rm) << 16) | (lsb << 10) | (c.zr(rn) << 5) | c.zr(rd)
        }
        CondSelect {
            op,
            size,
            rd,
            rn,
            rm,
            cond,
        } => {
            let (o, o2) = match op {
                CondSelOp::Csel => (0, 0),
                CondSelOp::Csinc => (0, 1),
                CondSelOp::Csinv => (1, 0),
                CondSelOp::Csneg => (1, 1),
            };
            (size.sf() << 31) | (o << 30) | (0b11010100 << 21) | (c.zr(rm) << 16) | (cond.enc() << 12) | (o2 << 10) | (c.zr(rn) << 5) | c.zr(rd)
        }
        CondCompare {
            op,
            size,
            rn,
            rhs,
            nzcv,
            cond,
        } => {
            let o = u32::from(op == CondCmpOp::Ccmp);
            let nzcv = c.u(u64::from(nzcv), 4, "nzcv exceeds 4 bits");
            let (field, imm) = match rhs {
                CcmpRhs::Reg(rm) => (c.zr(rm), 0),
                CcmpRhs::Imm(i) => (c.u(u64::from(i), 5, "ccmp immediate exceeds 31"), 1),
            };
            (size.sf() << 31) | (o << 30) | (1 << 29) | (0b11010010 << 21) | (field << 16) | (cond.enc() << 12) | (imm << 11) | (c.zr(rn) << 5) | nzcv
        }
        Adr { rd, offset } => {
            let imm = c.s(i64::from(offset), 21, "adr offset out of range (±1 MiB)");
            ((imm & 3) << 29) | (0b10000 << 24) | ((imm >> 2) << 5) | c.zr(rd)
        }
        Adrp { rd, pages } => {
            let imm = c.s(i64::from(pages), 21, "adrp page delta out of range (±4 GiB)");
            (1 << 31) | ((imm & 3) << 29) | (0b10000 << 24) | ((imm >> 2) << 5) | c.zr(rd)
        }

        // -------------------------------------------------------- memory
        LoadStore { op, rt, rn, mode } => {
            let (size, opc) = op.size_opc();
            let rt = c.zr(rt);
            if let AddrMode::PreIndex(_) | AddrMode::PostIndex(_) = mode {
                // Writeback with rt == rn is CONSTRAINED UNPREDICTABLE for loads.
                c.req(rt != rn.hw() || rn.is_sp(), "writeback base must differ from rt");
            }
            ldst_fields(size, 0, opc, size, rt, rn, mode, c)
        }
        LoadStoreFp {
            load,
            size,
            rt,
            rn,
            mode,
        } => {
            let (sz, opc) = fp_mem_fields(size, load);
            ldst_fields(sz, 1, opc, size.log2(), rt.hw(), rn, mode, c)
        }
        Prfm { prfop, rn, mode } => {
            c.req(prfop <= 31, "prfm prfop out of 5-bit range");
            c.req(
                !matches!(mode, AddrMode::PreIndex(_) | AddrMode::PostIndex(_)),
                "prfm does not support pre/post-indexed addressing",
            );
            ldst_fields(3, 0, 2, 3, u32::from(prfop), rn, mode, c)
        }
        LoadStorePair {
            op,
            rt,
            rt2,
            rn,
            mode,
            offset,
        } => {
            let (opc, l, scale) = match op {
                PairOp::StpW => (0b00, 0, 2),
                PairOp::LdpW => (0b00, 1, 2),
                PairOp::Ldpsw => (0b01, 1, 2),
                PairOp::StpX => (0b10, 0, 3),
                PairOp::LdpX => (0b10, 1, 3),
            };
            if l == 1 {
                c.req(rt != rt2, "ldp destination registers must differ");
            }
            let (rt, rt2) = (c.zr(rt), c.zr(rt2));
            pair_fields(opc, 0, l, scale, rt, rt2, rn, mode, offset, c)
        }
        LoadStorePairFp {
            load,
            size,
            rt,
            rt2,
            rn,
            mode,
            offset,
        } => {
            let opc = match size {
                FpMemSize::S => 0b00,
                FpMemSize::D => 0b01,
                FpMemSize::Q => 0b10,
                _ => {
                    c.fail("FP pair requires S/D/Q");
                    0
                }
            };
            if load {
                c.req(rt != rt2, "ldp destination registers must differ");
            }
            pair_fields(opc, 1, u32::from(load), size.log2(), rt.hw(), rt2.hw(), rn, mode, offset, c)
        }
        LoadLiteral { op, rt, offset } => {
            let opc = match op {
                LitOp::W => 0b00,
                LitOp::X => 0b01,
                LitOp::Sw => 0b10,
            };
            let imm = c.s_scaled(i64::from(offset), 2, 19, "literal offset out of range (±1 MiB, 4-aligned)");
            (opc << 30) | (0b011 << 27) | (imm << 5) | c.zr(rt)
        }
        LoadLiteralFp { size, rt, offset } => {
            let opc = match size {
                FpMemSize::S => 0b00,
                FpMemSize::D => 0b01,
                FpMemSize::Q => 0b10,
                _ => {
                    c.fail("FP literal load requires S/D/Q");
                    0
                }
            };
            let imm = c.s_scaled(i64::from(offset), 2, 19, "literal offset out of range (±1 MiB, 4-aligned)");
            (opc << 30) | (0b011 << 27) | (1 << 26) | (imm << 5) | rt.hw()
        }

        // ------------------------------------------------------- atomics
        LoadExclusive { acquire, size, rt, rn } => excl(size.enc(), 0, 1, 0, 31, u32::from(acquire), 31, c.sp(rn), c.zr(rt)),
        StoreExclusive {
            release,
            size,
            rs,
            rt,
            rn,
        } => excl(size.enc(), 0, 0, 0, c.zr(rs), u32::from(release), 31, c.sp(rn), c.zr(rt)),
        LoadExclusivePair {
            acquire,
            size,
            rt,
            rt2,
            rn,
        } => {
            c.req(rt != rt2, "ldxp destination registers must differ");
            excl(0b10 | size.sf(), 0, 1, 1, 31, u32::from(acquire), c.zr(rt2), c.sp(rn), c.zr(rt))
        }
        StoreExclusivePair {
            release,
            size,
            rs,
            rt,
            rt2,
            rn,
        } => excl(0b10 | size.sf(), 0, 0, 1, c.zr(rs), u32::from(release), c.zr(rt2), c.sp(rn), c.zr(rt)),
        LoadAcquire { size, rt, rn } => excl(size.enc(), 1, 1, 0, 31, 1, 31, c.sp(rn), c.zr(rt)),
        LoadAcquireRcpc { size, rt, rn } => {
            (size.enc() << 30) | 0x38BF_C000 | (c.sp(rn) << 5) | c.zr(rt)
        }
        StoreRelease { size, rt, rn } => excl(size.enc(), 1, 0, 0, 31, 1, 31, c.sp(rn), c.zr(rt)),
        Cas {
            size,
            acquire,
            release,
            rs,
            rt,
            rn,
        } => excl(size.enc(), 1, u32::from(acquire), 1, c.zr(rs), u32::from(release), 31, c.sp(rn), c.zr(rt)),
        Casp {
            size,
            acquire,
            release,
            rs,
            rt,
            rn,
        } => {
            let (rs, rt) = (c.zr(rs), c.zr(rt));
            c.req(rs % 2 == 0 && rt % 2 == 0 && rs != 31 && rt != 31, "casp registers must be even and not ZR");
            excl(size.sf(), 0, u32::from(acquire), 1, rs, u32::from(release), 31, c.sp(rn), rt)
        }
        AtomicRmw {
            op,
            size,
            acquire,
            release,
            rs,
            rt,
            rn,
        } => {
            let (o3, opc) = match op {
                AtomicOp::Add => (0, 0b000),
                AtomicOp::Clr => (0, 0b001),
                AtomicOp::Eor => (0, 0b010),
                AtomicOp::Set => (0, 0b011),
                AtomicOp::Smax => (0, 0b100),
                AtomicOp::Smin => (0, 0b101),
                AtomicOp::Umax => (0, 0b110),
                AtomicOp::Umin => (0, 0b111),
                AtomicOp::Swp => (1, 0b000),
            };
            (size.enc() << 30)
                | (0b111 << 27)
                | (u32::from(acquire) << 23)
                | (u32::from(release) << 22)
                | (1 << 21)
                | (c.zr(rs) << 16)
                | (o3 << 15)
                | (opc << 12)
                | (c.sp(rn) << 5)
                | c.zr(rt)
        }
        LoadStorePairOrdered { load, rt, rt2, rn } => {
            if load {
                c.req(rt != rt2, "ldiapp destination registers must differ");
            }
            0xD900_1800
                | (u32::from(load) << 22)
                | (c.zr(rt2) << 16)
                | (c.sp(rn) << 5)
                | c.zr(rt)
        }
        AtomicPair128 {
            op,
            acquire,
            release,
            rt,
            rt2,
            rn,
        } => {
            let opc = match op {
                AtomicPairOp::Ldclrp => 0b0001,
                AtomicPairOp::Ldsetp => 0b0011,
                AtomicPairOp::Swpp => 0b1000,
            };
            0x1920_0000
                | (u32::from(acquire) << 23)
                | (u32::from(release) << 22)
                | (c.zr(rt2) << 16)
                | (opc << 12)
                | (c.sp(rn) << 5)
                | c.zr(rt)
        }
        Clrex => 0xD503_3F5F,
        Barrier { kind, opt } => {
            let op2 = match kind {
                BarrierKind::Dsb => 0b100,
                BarrierKind::Dmb => 0b101,
            };
            0xD503_301F | (opt.crm() << 8) | (op2 << 5)
        }
        Isb => 0xD503_3FDF,
        Sb => 0xD503_30FF,

        // ------------------------------------------------------ branches
        B { offset } => 0x1400_0000 | c.s_scaled(i64::from(offset), 2, 26, "b offset out of range (±128 MiB, 4-aligned)"),
        Bl { offset } => 0x9400_0000 | c.s_scaled(i64::from(offset), 2, 26, "bl offset out of range (±128 MiB, 4-aligned)"),
        Br { rn } => 0xD61F_0000 | (c.zr(rn) << 5),
        Blr { rn } => 0xD63F_0000 | (c.zr(rn) << 5),
        Ret { rn } => 0xD65F_0000 | (c.zr(rn) << 5),
        BCond { cond, offset } => {
            0x5400_0000 | (c.s_scaled(i64::from(offset), 2, 19, "b.cond offset out of range (±1 MiB, 4-aligned)") << 5) | cond.enc()
        }
        Cbz {
            nonzero,
            size,
            rt,
            offset,
        } => {
            let imm = c.s_scaled(i64::from(offset), 2, 19, "cbz offset out of range (±1 MiB, 4-aligned)");
            (size.sf() << 31) | 0x3400_0000 | (u32::from(nonzero) << 24) | (imm << 5) | c.zr(rt)
        }
        Tbz {
            nonzero,
            rt,
            bit,
            offset,
        } => {
            let bit = c.u(u64::from(bit), 6, "tbz bit number exceeds 63");
            let imm = c.s_scaled(i64::from(offset), 2, 14, "tbz offset out of range (±32 KiB, 4-aligned)");
            ((bit >> 5) << 31) | 0x3600_0000 | (u32::from(nonzero) << 24) | ((bit & 31) << 19) | (imm << 5) | c.zr(rt)
        }

        // ----------------------------------------------------- FP scalar
        FpUnary { op, size, rd, rn } => {
            let simd_scalar = match op {
                FpUnaryOp::Fcvtns => Some((0, 0, 0b11010)),
                FpUnaryOp::Fcvtnu => Some((1, 0, 0b11010)),
                FpUnaryOp::Fcvtas => Some((0, 0, 0b11100)),
                FpUnaryOp::Fcvtau => Some((1, 0, 0b11100)),
                FpUnaryOp::Fcvtms => Some((0, 0, 0b11011)),
                FpUnaryOp::Fcvtmu => Some((1, 0, 0b11011)),
                FpUnaryOp::Fcvtps => Some((0, 1, 0b11010)),
                FpUnaryOp::Fcvtpu => Some((1, 1, 0b11010)),
                FpUnaryOp::Fcvtzs => Some((0, 1, 0b11011)),
                FpUnaryOp::Fcvtzu => Some((1, 1, 0b11011)),
                FpUnaryOp::Frecpe => Some((0, 1, 0b11101)),
                FpUnaryOp::Frsqrte => Some((1, 1, 0b11101)),
                _ => None,
            };
            if let Some((u, hi, opcode)) = simd_scalar {
                // The half-precision two-register encoding also sets bits 20:19.
                let base = match size {
                    FpSize::H => 0x5E78_0800,
                    FpSize::S => 0x5E20_0800,
                    FpSize::D => 0x5E60_0800,
                };
                base
                    | (u << 29)
                    | (hi << 23)
                    | (opcode << 12)
                    | (rn.hw() << 5)
                    | rd.hw()
            } else {
                let opcode = match op {
                    FpUnaryOp::Fmov => 0b000000,
                    FpUnaryOp::Fabs => 0b000001,
                    FpUnaryOp::Fneg => 0b000010,
                    FpUnaryOp::Fsqrt => 0b000011,
                    FpUnaryOp::Frintn => 0b001000,
                    FpUnaryOp::Frintp => 0b001001,
                    FpUnaryOp::Frintm => 0b001010,
                    FpUnaryOp::Frintz => 0b001011,
                    FpUnaryOp::Frinta => 0b001100,
                    FpUnaryOp::Frintx => 0b001110,
                    FpUnaryOp::Frinti => 0b001111,
                    _ => unreachable!(),
                };
                fp1(size.ftype(), opcode, rd, rn)
            }
        }
        FpCvt { from, to, rd, rn } => {
            c.req(from != to, "fcvt requires differing precisions");
            fp1(from.ftype(), 0b000100 | to.ftype(), rd, rn)
        }
        FpBinary { op, size, rd, rn, rm } => {
            if matches!(op, FpBinOp::Frecps | FpBinOp::Frsqrts) {
                let base = match size {
                    FpSize::H => 0x5E40_3C00,
                    FpSize::S => 0x5E20_FC00,
                    FpSize::D => 0x5E60_FC00,
                };
                base
                    | (u32::from(op == FpBinOp::Frsqrts) << 23)
                    | (rm.hw() << 16)
                    | (rn.hw() << 5)
                    | rd.hw()
            } else {
                let opcode = match op {
                    FpBinOp::Fmul => 0b0000,
                    FpBinOp::Fdiv => 0b0001,
                    FpBinOp::Fadd => 0b0010,
                    FpBinOp::Fsub => 0b0011,
                    FpBinOp::Fmax => 0b0100,
                    FpBinOp::Fmin => 0b0101,
                    FpBinOp::Fmaxnm => 0b0110,
                    FpBinOp::Fminnm => 0b0111,
                    FpBinOp::Fnmul => 0b1000,
                    _ => unreachable!(),
                };
                0x1E20_0800 | (size.ftype() << 22) | (rm.hw() << 16) | (opcode << 12) | (rn.hw() << 5) | rd.hw()
            }
        }
        FpTernary {
            op,
            size,
            rd,
            rn,
            rm,
            ra,
        } => {
            let (o1, o0) = match op {
                FpTernOp::Fmadd => (0, 0),
                FpTernOp::Fmsub => (0, 1),
                FpTernOp::Fnmadd => (1, 0),
                FpTernOp::Fnmsub => (1, 1),
            };
            0x1F00_0000 | (size.ftype() << 22) | (o1 << 21) | (rm.hw() << 16) | (o0 << 15) | (ra.hw() << 10) | (rn.hw() << 5) | rd.hw()
        }
        FpCmp {
            size,
            signaling,
            rn,
            rm,
        } => {
            let (rm, zero) = match rm {
                Some(r) => (r.hw(), 0),
                None => (0, 1),
            };
            0x1E20_2000 | (size.ftype() << 22) | (rm << 16) | (rn.hw() << 5) | (u32::from(signaling) << 4) | (zero << 3)
        }
        FpCsel {
            size,
            rd,
            rn,
            rm,
            cond,
        } => 0x1E20_0C00 | (size.ftype() << 22) | (rm.hw() << 16) | (cond.enc() << 12) | (rn.hw() << 5) | rd.hw(),
        FpMovImm { size, rd, imm8 } => 0x1E20_1000 | (size.ftype() << 22) | (u32::from(imm8) << 13) | rd.hw(),
        FmovToGpr {
            size,
            int_size,
            rd,
            rn,
        } => {
            fmov_gpr_check(c, size, int_size);
            fp_int(int_size.sf(), size.ftype(), 0b00, 0b110, rn.hw(), c.zr(rd))
        }
        FmovFromGpr {
            size,
            int_size,
            rd,
            rn,
        } => {
            fmov_gpr_check(c, size, int_size);
            fp_int(int_size.sf(), size.ftype(), 0b00, 0b111, c.zr(rn), rd.hw())
        }
        FmovToGprHigh { rd, rn } => fp_int(1, 0b10, 0b01, 0b110, rn.hw(), c.zr(rd)),
        FmovFromGprHigh { rd, rn } => fp_int(1, 0b10, 0b01, 0b111, c.zr(rn), rd.hw()),
        FpToInt {
            op,
            size,
            int_size,
            rd,
            rn,
        } => {
            let (rmode, opcode) = match op {
                FpToIntOp::Fcvtns => (0b00, 0b000),
                FpToIntOp::Fcvtnu => (0b00, 0b001),
                FpToIntOp::Fcvtas => (0b00, 0b100),
                FpToIntOp::Fcvtau => (0b00, 0b101),
                FpToIntOp::Fcvtps => (0b01, 0b000),
                FpToIntOp::Fcvtpu => (0b01, 0b001),
                FpToIntOp::Fcvtms => (0b10, 0b000),
                FpToIntOp::Fcvtmu => (0b10, 0b001),
                FpToIntOp::Fcvtzs => (0b11, 0b000),
                FpToIntOp::Fcvtzu => (0b11, 0b001),
            };
            fp_int(int_size.sf(), size.ftype(), rmode, opcode, rn.hw(), c.zr(rd))
        }
        IntToFp { signed, fbits, int_size, size, rd, rn } => {
            let opcode = if signed { 0b010 } else { 0b011 };
            let word = fp_int(int_size.sf(), size.ftype(), 0, opcode, c.zr(rn), rd.hw());
            if fbits == 0 {
                word
            } else {
                c.req(fbits <= if int_size == Size::W { 32 } else { 64 }, "invalid integer conversion scale");
                (word & !(1 << 21)) | (u32::from(64u8.saturating_sub(fbits)) << 10)
            }
        }

        // ---------------------------------------------------------- NEON
        VecBinary { op, arr, rd, rn, rm } => enc_vec_binary(c, op, arr, rd, rn, rm),
        VecIndexed {
            op,
            arr,
            rd,
            rn,
            rm,
            index,
        } => enc_vec_indexed(c, op, arr, rd, rn, rm, index),
        VecUnary { op, arr, rd, rn } => enc_vec_unary(c, op, arr, rd, rn),
        VecAcross { op, arr, rd, rn } => {
            let (u, opcode) = match op {
                VecAcrossOp::Addv => (0, 0b11011),
                VecAcrossOp::Smaxv => (0, 0b01010),
                VecAcrossOp::Sminv => (0, 0b11010),
                VecAcrossOp::Umaxv => (1, 0b01010),
                VecAcrossOp::Uminv => (1, 0b11010),
            };
            c.req(matches!(arr, VArr::B8 | VArr::B16 | VArr::H4 | VArr::H8 | VArr::S4), "across-lanes requires 8B/16B/4H/8H/4S");
            0x0E30_0800 | (arr.q() << 30) | (u << 29) | (arr.size() << 22) | (opcode << 12) | (rn.hw() << 5) | rd.hw()
        }
        VecShiftImm { op, arr, rd, rn, shift } => enc_vec_shift(c, op, arr, rd, rn, shift),
        VecDupElement { arr, rd, rn, index } => {
            need_vec_arr(c, arr);
            let imm5 = elem_imm5(c, arr.elem(), index);
            0x0E00_0400 | (arr.q() << 30) | (imm5 << 16) | (rn.hw() << 5) | rd.hw()
        }
        VecDupGpr { arr, rd, rn } => {
            need_vec_arr(c, arr);
            let imm5 = 1 << arr.elem().log2();
            0x0E00_0C00 | (arr.q() << 30) | (imm5 << 16) | (c.zr(rn) << 5) | rd.hw()
        }
        VecInsGpr { elem, rd, index, rn } => {
            let imm5 = elem_imm5(c, elem, index);
            0x4E00_1C00 | (imm5 << 16) | (c.zr(rn) << 5) | rd.hw()
        }
        VecInsElement {
            elem,
            rd,
            dst_index,
            rn,
            src_index,
        } => {
            let imm5 = elem_imm5(c, elem, dst_index);
            let l = elem.log2();
            let imm4 = c.u(u64::from(src_index), 4 - l, "source element index out of range") << l;
            0x6E00_0400 | (imm5 << 16) | (imm4 << 11) | (rn.hw() << 5) | rd.hw()
        }
        VecUmov { elem, rd, rn, index } => {
            let imm5 = elem_imm5(c, elem, index);
            let q = u32::from(elem == ElemSize::D);
            0x0E00_3C00 | (q << 30) | (imm5 << 16) | (rn.hw() << 5) | c.zr(rd)
        }
        VecSmov {
            elem,
            size,
            rd,
            rn,
            index,
        } => {
            c.req(elem != ElemSize::D, "smov cannot move 64-bit elements");
            c.req(elem != ElemSize::S || size == Size::X, "smov from S requires an X destination");
            let imm5 = elem_imm5(c, elem, index);
            0x0E00_2C00 | (size.sf() << 30) | (imm5 << 16) | (rn.hw() << 5) | c.zr(rd)
        }
        VecExt { q, rd, rn, rm, index } => {
            let imm4 = c.u(u64::from(index), if q { 4 } else { 3 }, "ext index out of range");
            0x2E00_0000 | (u32::from(q) << 30) | (rm.hw() << 16) | (imm4 << 11) | (rn.hw() << 5) | rd.hw()
        }
        VecTbl {
            q,
            tbx,
            rd,
            rn,
            regs,
            rm,
        } => {
            c.req((1..=4).contains(&regs), "tbl/tbx table must have 1..=4 registers");
            let len = u32::from(regs.wrapping_sub(1) & 3);
            0x0E00_0000 | (u32::from(q) << 30) | (rm.hw() << 16) | (len << 13) | (u32::from(tbx) << 12) | (rn.hw() << 5) | rd.hw()
        }
        VecMovi {
            arr,
            rd,
            imm8,
            shift,
            invert,
        } => enc_movi(c, arr, rd, imm8, shift, invert),
        VecOrrImm {
            arr,
            rd,
            imm8,
            shift,
        } => enc_vec_orr_bic_imm(c, arr, rd, imm8, shift, false),
        VecBicImm {
            arr,
            rd,
            imm8,
            shift,
        } => enc_vec_orr_bic_imm(c, arr, rd, imm8, shift, true),
        VecFmovImm { arr, rd, imm8 } => {
            let op = match arr {
                VArr::S2 | VArr::S4 => 0,
                VArr::D2 => 1,
                _ => {
                    c.fail("vector fmov immediate requires 2S/4S/2D");
                    0
                }
            };
            mod_imm(arr.q(), op, 0b1111, 0, imm8, rd)
        }
        VecLdSt1 {
            load,
            arr,
            rt,
            regs,
            rn,
            post,
        } => {
            let opcode = match regs {
                1 => 0b0111,
                2 => 0b1010,
                3 => 0b0110,
                4 => 0b0010,
                _ => {
                    c.fail("ld1/st1 register count must be 1..=4");
                    0
                }
            };
            let base = (arr.q() << 30) | (u32::from(load) << 22) | (opcode << 12) | (arr.size() << 10) | (c.sp(rn) << 5) | rt.hw();
            match post {
                None => 0x0C00_0000 | base,
                Some(PostInc::Imm) => 0x0C80_0000 | (31 << 16) | base,
                Some(PostInc::Reg(rm)) => 0x0C80_0000 | (c.gp(rm) << 16) | base,
            }
        }
        VecLd1r { arr, rt, rn, post } => {
            let base = (arr.q() << 30)
                | (0b1100 << 12)
                | (arr.size() << 10)
                | (c.sp(rn) << 5)
                | rt.hw();
            match post {
                None => 0x0D40_0000 | base,
                Some(PostInc::Imm) => 0x0DC0_0000 | (31 << 16) | base,
                Some(PostInc::Reg(rm)) => 0x0DC0_0000 | (c.gp(rm) << 16) | base,
            }
        }
        VecLdStStruct {
            load,
            arr,
            rt,
            n,
            rn,
            post,
        } => {
            let opcode = match n {
                2 => 0b1000,
                3 => 0b0100,
                4 => 0b0000,
                _ => {
                    c.fail("ld2..4/st2..4 structure count must be 2..=4");
                    0
                }
            };
            c.req(arr != VArr::D1, "ld2..4/st2..4 does not support 1D arrangement");
            let base = (arr.q() << 30)
                | (u32::from(load) << 22)
                | (opcode << 12)
                | (arr.size() << 10)
                | (c.sp(rn) << 5)
                | rt.hw();
            match post {
                None => 0x0C00_0000 | base,
                Some(PostInc::Imm) => 0x0C80_0000 | (31 << 16) | base,
                Some(PostInc::Reg(rm)) => 0x0C80_0000 | (c.gp(rm) << 16) | base,
            }
        }
        Crypto2 { op, rd, rn } => (op as u32) | (rn.hw() << 5) | rd.hw(),
        Crypto3 { op, rd, rn, rm } => (op as u32) | (rm.hw() << 16) | (rn.hw() << 5) | rd.hw(),

        // -------------------------------------------------------- system
        Nop => 0xD503_201F,
        Hint { imm } => 0xD503_201F | (c.u(u64::from(imm), 7, "hint immediate exceeds 127") << 5),
        Brk { imm } => 0xD420_0000 | (u32::from(imm) << 5),
        Udf { imm } => u32::from(imm),
        Svc { imm } => 0xD400_0001 | (u32::from(imm) << 5),
        Mrs { rt, reg } => 0xD520_0000 | sysreg_bits(reg) | c.zr(rt),
        Msr { reg, rt } => 0xD500_0000 | sysreg_bits(reg) | c.zr(rt),
        MsrImm { field, imm } => {
            let (op1, op2) = field.op1_op2();
            0xD500_401F
                | (op1 << 16)
                | (c.u(u64::from(imm), 4, "msr pstate immediate exceeds 15") << 8)
                | (op2 << 5)
        }
        RawWord(w) => w,
    }
}

/// Load/store exclusive & ordered class: `size 001000 o2 L o1 Rs o0 Rt2 Rn Rt`.
#[allow(clippy::too_many_arguments)]
fn excl(size: u32, o2: u32, l: u32, o1: u32, rs: u32, o0: u32, rt2: u32, rn: u32, rt: u32) -> u32 {
    (size << 30) | (0b001000 << 24) | (o2 << 23) | (l << 22) | (o1 << 21) | (rs << 16) | (o0 << 15) | (rt2 << 10) | (rn << 5) | rt
}

fn fp1(ftype: u32, opcode: u32, rd: VReg, rn: VReg) -> u32 {
    0x1E20_4000 | (ftype << 22) | (opcode << 15) | (rn.hw() << 5) | rd.hw()
}

fn fp_int(sf: u32, ftype: u32, rmode: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
    (sf << 31) | 0x1E20_0000 | (ftype << 22) | (rmode << 19) | (opcode << 16) | (rn << 5) | rd
}

fn fmov_gpr_check(c: &mut Chk, size: FpSize, int_size: Size) {
    let ok = matches!((size, int_size), (FpSize::S, Size::W) | (FpSize::D, Size::X) | (FpSize::H, _));
    c.req(ok, "fmov general<->FP size mismatch");
}

fn sysreg_bits(reg: SysReg) -> u32 {
    let (op0, op1, crn, crm, op2) = reg.fields();
    (op0 << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5)
}
