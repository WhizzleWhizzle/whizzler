//! Floating point comparisons, conversions, constants and by-element operations.
use super::super::{cond, parse_imm, uint};
use super::{Q, SCALAR, Shape, fp, lane, operand, reg, same, vreg};

fn ty(size: u32) -> Option<u32> {
    Some(
        match size {
            1 => 3,
            2 => 0,
            3 => 1,
            _ => return None,
        } << 22,
    )
}
pub(super) fn two_reg_size(size: u32) -> Option<u32> {
    Some(match size {
        1 => 0x580000,
        2 => 0,
        3 => 0x400000,
        _ => return None,
    })
}
fn scalar(s: &str, size: u32) -> Option<u32> {
    let (r, w) = fp(s)?;
    (size == w).then_some(r)
}
fn fp_const(s: &str) -> Option<u32> {
    let s = s.strip_prefix('#').unwrap_or(s);
    if s.starts_with("0x") {
        return uint(s, 255);
    }
    crate::enc::fp_imm8_from_f64(s.parse().ok()?).map(u32::from)
}
fn transfer(d: &str, s: &str) -> Option<u32> {
    let (v, (r, sf), dir) = if let Some(rd) = reg(d) {
        (s, rd, 0)
    } else {
        (d, reg(s)?, 1)
    };
    let (t, bits) = if let Some((t, 3, 1)) = lane(v) {
        if sf == 0 {
            return None;
        }
        (t, 0x880000)
    } else {
        let (t, sz) = fp(v)?;
        if sz != 1 && sz != 2 + sf {
            return None;
        }
        (t, ty(sz)?)
    };
    let regs = if dir == 0 { t << 5 | r } else { r << 5 | t };
    Some(0x1e260000 | sf << 31 | bits | dir << 16 | regs)
}
fn movi_mask(s: &str) -> Option<u32> {
    let value = u64::try_from(parse_imm(s, &[]).ok()?).ok()?;
    let mut mask = 0;
    for (i, b) in value.to_le_bytes().iter().enumerate() {
        match b {
            255 => mask |= 1 << i,
            0 => {}
            _ => return None,
        }
    }
    Some(mask)
}

fn movi(rd: u32, Shape { size, kind }: Shape, n: &str, tail: &[&str]) -> Option<u32> {
    if size == 3 {
        if !tail.is_empty() {
            return None;
        }
        let imm = movi_mask(n)?;
        let q = if kind == Q { Q } else { 0 };
        return Some(0x2f00e400 | q | (imm >> 5) << 16 | (imm & 31) << 5 | rd);
    }
    if kind == SCALAR {
        return None;
    }
    let imm = uint(n, 255)?;
    let cmode = match tail {
        [] => match size {
            0 => 0xe,
            1 => 0x8,
            2 => 0x0,
            _ => return None,
        },
        [sh] => {
            let mut parts = sh.split_whitespace();
            let op = parts.next()?;
            let amt = uint(parts.next()?, 24)?;
            if parts.next().is_some() {
                return None;
            }
            match (size, op, amt) {
                (0, "lsl", 0) => 0xe,
                (1, "lsl", 0) => 0x8,
                (1, "lsl", 8) => 0xa,
                (2, "lsl", 0) => 0x0,
                (2, "lsl", 8) => 0x2,
                (2, "lsl", 16) => 0x4,
                (2, "lsl", 24) => 0x6,
                (2, "msl", 8) => 0xc,
                (2, "msl", 16) => 0xd,
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(0x0f000400 | kind | cmode << 12 | (imm >> 5) << 16 | (imm & 31) << 5 | rd)
}

pub(super) fn encode(m: &str, a: &[&str]) -> Option<u32> {
    let [d, n, tail @ ..] = a else { return None };
    if m == "fmov"
        && tail.is_empty()
        && let Some(word) = transfer(d, n)
    {
        return Some(word);
    }
    let (rd, sh) = operand(d, None)?;
    if m == "movi" {
        return movi(rd, sh, n, tail);
    }
    let Shape { size, kind } = sh;
    if m == "fmov" && tail.is_empty() {
        let imm = fp_const(n)?;
        if kind == SCALAR {
            return Some(0x1e201000 | ty(size)? | imm << 13 | rd);
        }
        let base = match size {
            1 => 0x0f00fc00,
            2 => 0x0f00f400,
            3 => 0x2f00f400,
            _ => return None,
        };
        return Some(base | kind | (imm >> 5) << 16 | (imm & 31) << 5 | rd);
    }
    if kind != SCALAR {
        return None;
    }
    let word = ty(size)?;
    match (m, tail) {
        ("fcmp" | "fcmpe", []) => {
            let rhs = if matches!(*n, "#0.0" | "#0" | "0.0" | "0") {
                8
            } else {
                scalar(n, size)? << 16
            };
            Some(0x1e202000 | word | rhs | rd << 5 | u32::from(m == "fcmpe") << 4)
        }
        ("fccmp" | "fccmpe", [flags, cc]) => Some(
            0x1e200400
                | word
                | scalar(n, size)? << 16
                | cond(cc)? << 12
                | rd << 5
                | u32::from(m == "fccmpe") << 4
                | uint(flags, 15)?,
        ),
        ("fcsel", [r, cc]) => Some(
            0x1e200c00
                | word
                | scalar(r, size)? << 16
                | cond(cc)? << 12
                | scalar(n, size)? << 5
                | rd,
        ),
        _ => None,
    }
}
pub(super) fn indexed(m: &str, sh: Shape, rn: u32, r: &str) -> Option<u32> {
    let (rm, size, i) = lane(r)?;
    if size != sh.size {
        return None;
    }
    let idx = match size {
        1 if rm < 16 => (i & 3) << 20 | (i >> 2) << 11,
        2 => 0x800000 | (i & 1) << 21 | (i >> 1) << 11,
        3 => 0xc00000 | i << 11,
        _ => return None,
    };
    let op = match m {
        "fmla" => 0x0f001000,
        "fmls" => 0x0f005000,
        "fmul" => 0x0f009000,
        "fmulx" => 0x2f009000,
        _ => return None,
    };
    Some(op | idx | rm << 16 | rn << 5)
}
pub(super) fn unary(m: &str, sh: Shape, n: &str, suffix: Option<&str>) -> Option<u32> {
    if matches!(m, "scvtf" | "ucvtf") {
        let u = u32::from(m == "ucvtf");
        if sh.kind == SCALAR
            && let Some((rn, sf)) = reg(n)
        {
            // The scalar GPR conversion is in the FP encoding class, outside Advanced SIMD.
            return Some(0x1e220000 | sf << 31 | ty(sh.size)? | u << 16 | rn << 5);
        }
        return Some(0x0e21d800 | u << 29 | two_reg_size(sh.size)? | same(n, suffix, sh)? << 5);
    }
    if sh.kind == SCALAR {
        let (v, sz) = n.split_once(".2")?;
        let width = match (sh.size, sz) {
            (1, "h") => 0,
            (2, "s") => 1 << 29,
            (3, "d") => (1 << 29) | (1 << 22),
            _ => return None,
        };
        let op = match m {
            "fmaxnmp" => 0x0e30c800,
            "fminnmp" => 0x0eb0c800,
            "faddp" => 0x0e30d800,
            "fmaxp" => 0x0e30f800,
            "fminp" => 0x0eb0f800,
            _ => return None,
        };
        return Some(op | width | vreg(v)? << 5);
    }
    let op = match m {
        "fabs" => 0x0ea0f800,
        "fneg" => 0x2ea0f800,
        "frecpe" => 0x0ea1d800,
        "frsqrte" => 0x2ea1d800,
        "fsqrt" => 0x2ea1f800,
        "frinta" => 0x2e218800,
        "frintx" => 0x2e219800,
        "frinti" => 0x2ea19800,
        "frintm" => 0x0e219800,
        "frintn" => 0x0e218800,
        "frintp" => 0x0ea18800,
        "frintz" => 0x0ea19800,
        _ => return None,
    };
    Some(op | two_reg_size(sh.size)? | same(n, suffix, sh)? << 5)
}
