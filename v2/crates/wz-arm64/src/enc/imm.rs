//! Immediate materialization helpers.

use core::ops::Deref;

use super::bitmask::BitmaskImm;
use super::inst::{A64Inst, LogicImmOp, MovWideOp};
use super::regs::{Gpr, Size};

/// A short instruction sequence (at most 4 instructions).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct InstSeq {
    insts: [A64Inst; 4],
    len: u8,
}

impl InstSeq {
    const fn new() -> InstSeq {
        InstSeq {
            insts: [A64Inst::Nop; 4],
            len: 0,
        }
    }

    fn push(&mut self, inst: A64Inst) {
        self.insts[self.len as usize] = inst;
        self.len += 1;
    }
}

impl Deref for InstSeq {
    type Target = [A64Inst];

    fn deref(&self) -> &[A64Inst] {
        &self.insts[..self.len as usize]
    }
}

fn movw(op: MovWideOp, size: Size, rd: Gpr, imm16: u16, hw: u32) -> A64Inst {
    A64Inst::MovWide {
        op,
        size,
        rd,
        imm16,
        shift: (hw * 16) as u8,
    }
}

fn half(value: u64, i: u32) -> u16 {
    (value >> (16 * i)) as u16
}

/// Returns a minimal-length sequence (1–4 instructions) of
/// `movz`/`movn`/`movk`/`orr #bitmask` that sets `rd` to `value`.
///
/// For [`Size::W`] only the low 32 bits of `value` are materialized (the
/// upper 32 bits of the `x` register become zero, as for every `w` write).
/// `rd` must not be `SP` or `ZR`.
///
/// Candidates considered, shortest wins (ties prefer the earlier one):
/// 1. `movz` + `movk` for each non-zero halfword,
/// 2. `movn` + `movk` for each non-`0xffff` halfword,
/// 3. `orr rd, zr, #bitmask` (single instruction),
/// 4. `orr #bitmask` + one `movk` (when replacing one halfword yields a
///    bitmask immediate).
pub fn materialize_imm64(rd: Gpr, value: u64, size: Size) -> InstSeq {
    debug_assert!(!rd.is_sp() && !rd.is_zr(), "materialize_imm64: rd must be a general register");
    let halves: u32 = match size {
        Size::W => 2,
        Size::X => 4,
    };
    let value = match size {
        Size::W => value & 0xffff_ffff,
        Size::X => value,
    };
    let all = if halves == 2 { 0xffff_ffffu64 } else { u64::MAX };

    // movz / movn based.
    let zero_count = (0..halves).filter(|&i| half(value, i) != 0).count().max(1) as u32;
    let ones_count = (0..halves).filter(|&i| half(value, i) != 0xffff).count().max(1) as u32;
    let mut best_len = zero_count.min(ones_count);

    // Single orr.
    if best_len > 1
        && let Some(imm) = BitmaskImm::new(value, size)
    {
        let mut seq = InstSeq::new();
        seq.push(A64Inst::LogicalImm {
            op: LogicImmOp::Orr,
            size,
            rd,
            rn: Gpr::ZR,
            imm,
        });
        return seq;
    }

    // orr + movk.
    if best_len > 2 {
        for i in 0..halves {
            for j in 0..halves {
                if i == j {
                    continue;
                }
                let fill = u64::from(half(value, j));
                let cand = (value & !(0xffffu64 << (16 * i))) | (fill << (16 * i));
                let cand = cand & all;
                if let Some(imm) = BitmaskImm::new(cand, size) {
                    let mut seq = InstSeq::new();
                    seq.push(A64Inst::LogicalImm {
                        op: LogicImmOp::Orr,
                        size,
                        rd,
                        rn: Gpr::ZR,
                        imm,
                    });
                    seq.push(movw(MovWideOp::Movk, size, rd, half(value, i), i));
                    return seq;
                }
            }
        }
    }

    let mut seq = InstSeq::new();
    if zero_count <= ones_count {
        best_len = zero_count;
        let mut first = true;
        for i in 0..halves {
            let h = half(value, i);
            if h == 0 {
                continue;
            }
            if first {
                seq.push(movw(MovWideOp::Movz, size, rd, h, i));
                first = false;
            } else {
                seq.push(movw(MovWideOp::Movk, size, rd, h, i));
            }
        }
        if first {
            seq.push(movw(MovWideOp::Movz, size, rd, 0, 0));
        }
    } else {
        best_len = ones_count;
        let mut first = true;
        for i in 0..halves {
            let h = half(value, i);
            if h == 0xffff {
                continue;
            }
            if first {
                seq.push(movw(MovWideOp::Movn, size, rd, !h, i));
                first = false;
            } else {
                seq.push(movw(MovWideOp::Movk, size, rd, h, i));
            }
        }
        if first {
            seq.push(movw(MovWideOp::Movn, size, rd, 0, 0));
        }
    }
    debug_assert_eq!(seq.len(), best_len as usize);
    seq
}

/// Expands an 8-bit FP immediate (`VFPExpandImm`) to an `f64`.
pub fn fp_imm8_to_f64(imm8: u8) -> f64 {
    let sign = u64::from(imm8 >> 7);
    let b = u64::from((imm8 >> 6) & 1);
    let cd = u64::from((imm8 >> 4) & 3);
    let efgh = u64::from(imm8 & 0xf);
    let exp = ((b ^ 1) << 10) | (if b == 1 { 0xff << 2 } else { 0 }) | cd;
    f64::from_bits((sign << 63) | (exp << 52) | (efgh << 48))
}

/// Returns the 8-bit FP immediate encoding of `value` if `fmov d/s/h, #imm`
/// can represent it exactly (`±(16..=31)/16 × 2^(-3..=4)`).
pub fn fp_imm8_from_f64(value: f64) -> Option<u8> {
    let bits = value.to_bits();
    if bits & ((1u64 << 48) - 1) != 0 {
        return None;
    }
    let sign = (bits >> 63) as u8;
    let exp = (bits >> 52) & 0x7ff;
    let b = ((exp >> 9) & 1) as u8;
    // exp[10] must be NOT(b); exp[9:2] must replicate b.
    if ((exp >> 10) & 1) as u8 != b ^ 1 {
        return None;
    }
    let mid = (exp >> 2) & 0xff;
    if mid != if b == 1 { 0xff } else { 0 } {
        return None;
    }
    let cd = (exp & 3) as u8;
    let efgh = ((bits >> 48) & 0xf) as u8;
    Some((sign << 7) | (b << 6) | (cd << 4) | efgh)
}

/// Like [`fp_imm8_from_f64`] for an `f32` value.
pub fn fp_imm8_from_f32(value: f32) -> Option<u8> {
    fp_imm8_from_f64(f64::from(value))
}
