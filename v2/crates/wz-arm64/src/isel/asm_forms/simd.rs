//! NEON vector shapes, lane moves, comparisons and immediate shifts.
use super::{memory::fp, reg, uint};
mod float;

const Q: u32 = 1 << 30;
const SCALAR: u32 = 0x50000000;
#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    size: u32,
    kind: u32,
}
fn vreg(s: &str) -> Option<u32> {
    let n = s.strip_prefix('v')?.parse::<u32>().ok()?;
    (n < 32).then_some(n)
}
fn shape(s: &str) -> Option<Shape> {
    let (size, kind) = match s {
        "8b" => (0, 0),
        "16b" => (0, Q),
        "4h" => (1, 0),
        "8h" => (1, Q),
        "2s" => (2, 0),
        "4s" => (2, Q),
        "2d" => (3, Q),
        _ => return None,
    };
    Some(Shape { size, kind })
}
fn operand(s: &str, suffix: Option<&str>) -> Option<(u32, Shape)> {
    if let Some(suffix) = suffix {
        return Some((vreg(s)?, shape(suffix)?));
    }
    if let Some((r, arr)) = s.split_once('.') {
        return Some((vreg(r)?, shape(arr)?));
    }
    let (rd, size) = fp(s)?;
    (size < 4).then_some((rd, Shape { size, kind: SCALAR }))
}
fn same(s: &str, suffix: Option<&str>, want: Shape) -> Option<u32> {
    let (r, sh) = operand(s, suffix)?;
    (sh == want).then_some(r)
}
fn lane(s: &str) -> Option<(u32, u32, u32)> {
    let (v, i) = s.strip_suffix(']')?.split_once('[')?;
    let (r, t) = v.split_once('.')?;
    let size = match t {
        "b" => 0,
        "h" => 1,
        "s" => 2,
        "d" => 3,
        _ => return None,
    };
    let i = i.parse::<u32>().ok()?;
    (i < 16 >> size).then_some((vreg(r)?, size, i))
}
fn movement(m: &str, d: &str, n: &str) -> Option<u32> {
    if m == "dup" {
        let (rd, Shape { size, kind }) = operand(d, None)?;
        if let Some((rn, w, i)) = lane(n) {
            let base = if kind == SCALAR {
                0x5e000400
            } else {
                0x0e000400 | kind
            };
            return (w == size).then_some(base | ((2 * i + 1) << size) << 16 | rn << 5 | rd);
        }
        let (rn, sf) = reg(n)?;
        return (kind != SCALAR && sf == u32::from(size == 3))
            .then_some(0x0e000c00 | kind | 1 << (size + 16) | rn << 5 | rd);
    }
    if matches!(m, "ins" | "mov")
        && let Some((rd, size, i)) = lane(d)
    {
        let field = ((2 * i + 1) << size) << 16 | rd;
        if let Some((rn, w, j)) = lane(n) {
            return (w == size).then_some(0x6e000400 | field | (j << size) << 11 | rn << 5);
        }
        let (rn, sf) = reg(n)?;
        return (sf == u32::from(size == 3)).then_some(0x4e001c00 | field | rn << 5);
    }
    if m == "mov"
        && let Some((rd, size)) = fp(d)
        && size < 4
        && let Some((rn, w, i)) = lane(n)
    {
        return (w == size).then_some(0x5e000400 | ((2 * i + 1) << size) << 16 | rn << 5 | rd);
    }
    let (rd, sf) = reg(d)?;
    let (rn, size, i) = lane(n)?;
    let op = match m {
        "smov" if size < 2 + sf => 0x0e002c00,
        "umov" if sf == u32::from(size == 3) => 0x0e003c00,
        "mov" if size == 2 + sf => 0x0e003c00,
        _ => return None,
    };
    Some(op | sf << 30 | ((2 * i + 1) << size) << 16 | rn << 5 | rd)
}

fn compare(m: &str, sh: Shape, n: u32, r: &str, suffix: Option<&str>) -> Option<u32> {
    let Shape { size, kind } = sh;
    let float = m.starts_with('f');
    if (float && size == 0) || (!float && kind == SCALAR && size != 3) {
        return None;
    }
    let zero = matches!(r, "#0" | "0") || (float && matches!(r, "#0.0" | "0.0"));
    if zero {
        let op = match m {
            "cmgt" => 0x0e208800,
            "cmge" => 0x2e208800,
            "cmeq" => 0x0e209800,
            "cmle" => 0x2e209800,
            "cmlt" => 0x0e20a800,
            "fcmgt" => 0x0ea0c800,
            "fcmge" => 0x2ea0c800,
            "fcmeq" => 0x0ea0d800,
            "fcmle" => 0x2ea0d800,
            "fcmlt" => 0x0ea0e800,
            _ => return None,
        };
        let width = if float {
            float::two_reg_size(size)?
        } else {
            size << 22
        };
        return Some(op | width | n << 5);
    }
    let rm = same(r, suffix, sh)?;
    let (rn, rm) = if matches!(
        m,
        "cmls" | "cmlo" | "cmle" | "cmlt" | "fcmle" | "fcmlt" | "facle" | "faclt"
    ) {
        (rm, n)
    } else {
        (n, rm)
    };
    let op = match m {
        "cmge" | "cmle" => 0x0e203c00,
        "cmgt" | "cmlt" => 0x0e203400,
        "cmhs" | "cmls" => 0x2e203c00,
        "cmhi" | "cmlo" => 0x2e203400,
        "add" => 0x0e208400,
        "sub" => 0x2e208400,
        "cmtst" => 0x0e208c00,
        "cmeq" => 0x2e208c00,
        "mul" if size < 3 => 0x0e209c00,
        "fcmeq" => 0x0e000000,
        "fcmge" | "fcmle" => 0x2e000000,
        "fcmgt" | "fcmlt" => 0x2e800000,
        "facge" | "facle" => 0x2e000800,
        "facgt" | "faclt" => 0x2e800800,
        _ => return None,
    };
    let width = if float {
        match size {
            1 => 0x402400,
            2 => 0x20e400,
            3 => 0x60e400,
            _ => return None,
        }
    } else {
        size << 22
    };
    Some(op | width | rm << 16 | rn << 5)
}

fn shift(m: &str, sh: Shape, n: &str, r: &str, suffix: Option<&str>) -> Option<u32> {
    if sh.kind == SCALAR {
        return None;
    }
    let op = match m {
        "ssra" => 0x0f001400,
        "usra" => 0x2f001400,
        "srshr" => 0x0f002400,
        "urshr" => 0x2f002400,
        "srsra" => 0x0f003400,
        "ursra" => 0x2f003400,
        "sri" => 0x2f004400,
        "sqshl" => 0x0f007400,
        "uqshl" => 0x2f007400,
        "shrn" | "shrn2" => 0x0f008400,
        "sqshrun2" => 0x2f008400,
        "rshrn2" => 0x0f008c00,
        "sqrshrun2" => 0x2f008c00,
        "sqshrn2" => 0x0f009400,
        "uqshrn2" => 0x2f009400,
        "sqrshrn2" => 0x0f009c00,
        "uqrshrn2" => 0x2f009c00,
        _ => return None,
    };
    let src = if m == "shrn" {
        if sh.kind != 0 || sh.size == 3 {
            return None;
        }
        Shape {
            size: sh.size + 1,
            kind: Q,
        }
    } else if m.ends_with('2') {
        if sh.kind != Q || sh.size == 3 {
            return None;
        }
        Shape {
            size: sh.size + 1,
            kind: Q,
        }
    } else {
        sh
    };
    let rn = same(n, suffix, src)?;
    let bits = 8 << sh.size;
    let amount = uint(r, bits)?;
    let value = if m.ends_with("shl") {
        if amount >= bits {
            return None;
        }
        bits + amount
    } else {
        if amount == 0 {
            return None;
        }
        2 * bits - amount
    };
    Some(op | value << 16 | rn << 5)
}
fn extend(m: &str, sh: Shape, n: &str, r: Option<&str>, suffix: Option<&str>) -> Option<u32> {
    if sh.kind != Q {
        return None;
    }
    let size = sh.size.checked_sub(1)?;
    let kind = if m.ends_with('2') { Q } else { 0 };
    let rn = if suffix.is_some() {
        vreg(n)?
    } else {
        same(n, None, Shape { size, kind })?
    };
    let bits = 8 << size;
    if matches!(m, "shll" | "shll2") {
        let amt = uint(r?, bits)?;
        return (amt == bits).then_some(0x2e213800 | kind | size << 22 | rn << 5);
    }
    let amount = match r {
        Some(imm) => uint(imm, bits - 1)?,
        None => 0,
    };
    Some(0x0f00a400 | kind | u32::from(m.starts_with('u')) << 29 | (bits + amount) << 16 | rn << 5)
}

pub(super) fn encode(m: &str, a: &[&str]) -> Option<u32> {
    let (m, suffix) = match m.split_once('.') {
        Some((name, arr)) => (name, Some(arr)),
        None => (m, None),
    };
    if suffix.is_none() {
        match (m, a) {
            ("mov" | "dup" | "smov" | "umov" | "ins", [d, n]) => return movement(m, d, n),
            ("fcmp" | "fcmpe" | "fccmp" | "fccmpe" | "fcsel" | "fmov" | "movi", _) => {
                return float::encode(m, a);
            }
            _ => {}
        }
    }
    let [d, n, tail @ ..] = a else { return None };
    let (rd, sh) = operand(d, suffix)?;
    if matches!(m, "sxtl" | "uxtl" | "sxtl2" | "uxtl2") && tail.is_empty() {
        return Some(extend(m, sh, n, None, suffix)? | rd);
    }
    if matches!(m, "shll" | "shll2" | "sshll" | "sshll2" | "ushll" | "ushll2")
        && let [r] = tail
    {
        return Some(extend(m, sh, n, Some(r), suffix)? | rd);
    }
    let word = match (m, tail) {
        (
            "ssra" | "usra" | "srshr" | "urshr" | "srsra" | "ursra" | "sri" | "sqshl" | "uqshl"
            | "shrn" | "shrn2" | "sqshrun2" | "rshrn2" | "sqrshrun2" | "sqshrn2" | "uqshrn2"
            | "sqrshrn2" | "uqrshrn2",
            [r],
        ) => shift(m, sh, n, r, suffix)?,
        ("bit" | "bif" | "orn", [r]) if sh.kind != SCALAR && sh.size == 0 => {
            let op = match m {
                "bit" => 0x2ea01c00,
                "bif" => 0x2ee01c00,
                _ => 0x0ee01c00,
            };
            op | same(n, suffix, sh)? << 5 | same(r, suffix, sh)? << 16
        }
        ("fmla" | "fmls" | "fmul" | "fmulx", [r]) => {
            float::indexed(m, sh, same(n, suffix, sh)?, r)?
        }
        (_, [r]) => compare(m, sh, same(n, suffix, sh)?, r, suffix)?,
        (_, []) => float::unary(m, sh, n, suffix)?,
        _ => return None,
    };
    let kind = if matches!(m, "scvtf" | "ucvtf") && reg(n).is_some() {
        0
    } else {
        sh.kind
    };
    Some(word | kind | rd)
}

#[cfg(test)]
mod tests {
    use super::encode;

    #[test]
    fn scalar_pairwise_precision_fields() {
        // Test the register-concrete encoder directly, even where the main
        // parser also recognizes the same spelling.
        assert_eq!(encode("faddp", &["h0", "v1.2h"]), Some(0x5e30d820));
        assert_eq!(encode("faddp", &["s0", "v1.2s"]), Some(0x7e30d820));
        assert_eq!(encode("faddp", &["d0", "v1.2d"]), Some(0x7e70d820));
        assert_eq!(encode("fmaxnmp", &["s0", "v1.2s"]), Some(0x7e30c820));
        assert_eq!(encode("fminnmp", &["d0", "v1.2d"]), Some(0x7ef0c820));
        assert_eq!(encode("faddp", &["d0", "v1.2s"]), None);
    }

    #[test]
    fn scalar_lane_mov_dup_and_movi_match_apple_assembler() {
        assert_eq!(encode("mov", &["b0", "v1.b[0]"]), Some(0x5e010420));
        assert_eq!(encode("mov", &["b7", "v12.b[15]"]), Some(0x5e1f0587));
        assert_eq!(encode("mov", &["h0", "v1.h[3]"]), Some(0x5e0e0420));
        assert_eq!(encode("mov", &["s0", "v1.s[0]"]), Some(0x5e040420));
        assert_eq!(encode("mov", &["s3", "v4.s[2]"]), Some(0x5e140483));
        assert_eq!(encode("mov", &["d0", "v1.d[1]"]), Some(0x5e180420));
        assert_eq!(encode("dup", &["s0", "v1.s[0]"]), Some(0x5e040420));
        assert_eq!(encode("dup", &["v0.4s", "v1.s[2]"]), Some(0x4e140420));
        assert_eq!(encode("dup", &["v0.8h", "v1.h[5]"]), Some(0x4e160420));
        assert_eq!(encode("dup", &["v0.2d", "v1.d[1]"]), Some(0x4e180420));
        assert_eq!(encode("mov", &["s0", "v1.h[0]"]), None);
        assert_eq!(encode("mov", &["q0", "v1.d[0]"]), None);

        assert_eq!(encode("movi", &["v0.8b", "#0xff"]), Some(0x0f07e7e0));
        assert_eq!(encode("movi", &["v15.16b", "#15"]), Some(0x4f00e5ef));
        assert_eq!(encode("movi", &["v2.4h", "#0x12"]), Some(0x0f008642));
        assert_eq!(encode("movi", &["v2.8h", "#0"]), Some(0x4f008402));
        assert_eq!(encode("movi", &["v2.8h", "#0xab", "lsl #8"]), Some(0x4f05a562));
        assert_eq!(encode("movi", &["v3.2s", "#0x34", "lsl #16"]), Some(0x0f014683));
        assert_eq!(encode("movi", &["v3.4s", "#0"]), Some(0x4f000403));
        assert_eq!(encode("movi", &["v3.4s", "#0x12", "lsl #24"]), Some(0x4f006643));
        assert_eq!(encode("movi", &["d0", "#0x00ff00ff00ff00ff"]), Some(0x2f02e6a0));
        assert_eq!(encode("movi", &["v4.2d", "#0x00ff00ff00ff00ff"]), Some(0x6f02e6a4));
        assert_eq!(encode("movi", &["v2.8h", "#256"]), None);
        assert_eq!(encode("movi", &["v2.8h", "#1", "lsl #16"]), None);
        assert_eq!(encode("movi", &["s0", "#0"]), None);
    }

    #[test]
    fn widening_and_narrowing_shifts_match_apple_assembler() {
        assert_eq!(encode("shll", &["v0.8h", "v1.8b", "#8"]), Some(0x2e213820));
        assert_eq!(encode("shll2", &["v0.8h", "v1.16b", "#8"]), Some(0x6e213820));
        assert_eq!(encode("shll", &["v8.4s", "v5.4h", "#16"]), Some(0x2e6138a8));
        assert_eq!(encode("shll2", &["v9.4s", "v5.8h", "#16"]), Some(0x6e6138a9));
        assert_eq!(encode("shll", &["v2.2d", "v3.2s", "#32"]), Some(0x2ea13862));
        assert_eq!(encode("shll2", &["v2.2d", "v3.4s", "#32"]), Some(0x6ea13862));
        assert_eq!(encode("shll", &["v8.4s", "v5.4h", "#8"]), None);
        assert_eq!(encode("shll", &["v8.4s", "v5.8h", "#16"]), None);

        assert_eq!(encode("sshll", &["v0.8h", "v1.8b", "#3"]), Some(0x0f0ba420));
        assert_eq!(encode("sshll2", &["v0.8h", "v1.16b", "#7"]), Some(0x4f0fa420));
        assert_eq!(encode("ushll", &["v8.4s", "v5.4h", "#15"]), Some(0x2f1fa4a8));
        assert_eq!(encode("ushll2", &["v9.4s", "v5.8h", "#1"]), Some(0x6f11a4a9));
        assert_eq!(encode("ushll", &["v2.2d", "v3.2s", "#31"]), Some(0x2f3fa462));
        assert_eq!(encode("sshll2", &["v2.2d", "v3.4s", "#0"]), Some(0x4f20a462));
        assert_eq!(encode("ushll", &["v8.4s", "v5.4h", "#16"]), None);

        assert_eq!(encode("shrn", &["v0.8b", "v1.8h", "#4"]), Some(0x0f0c8420));
        assert_eq!(encode("shrn", &["v0.4h", "v1.4s", "#16"]), Some(0x0f108420));
        assert_eq!(encode("shrn", &["v0.2s", "v1.2d", "#32"]), Some(0x0f208420));
        assert_eq!(encode("shrn", &["v0.16b", "v1.8h", "#4"]), None);
    }
}
