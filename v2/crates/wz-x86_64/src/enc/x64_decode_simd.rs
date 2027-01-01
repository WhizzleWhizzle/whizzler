//! SSE/SSE2/SSSE3/SSE4.1/AVX/AVX2/FMA/BMI/EVEX instruction decoders for `x64_decode`.

use super::{DecodedX64, MemInfo, Tok, decode_modrm, gpr_bit, read_i8, xmm_bit};

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_sse_0f(
    bytes: &[u8],
    pos: usize,
    op2: u8,
    p66: bool,
    pf2: bool,
    pf3: bool,
    seg: Option<&'static str>,
    rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> DecodedX64 {
    let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
        return DecodedX64::unknown(1);
    };
    let ipos = pos + mr.extra_bytes;
    let sz = if rex_w { 64 } else { 32 };

    // Special GPR <-> XMM instructions
    match op2 {
        // pmovmskb / movmskps / movmskpd (gpr_dst, xmm_src)
        0x50 | 0xD7 => {
            let name = match (op2, p66) {
                (0xD7, _) => "pmovmskb",
                (0x50, true) => "movmskpd",
                _ => "movmskps",
            };
            let mut d = DecodedX64::new(ipos, name, vec![Tok::Gpr(mr.reg, 32), Tok::Xmm(mr.rm, 128)]);
            d.reads_xmm = xmm_bit(mr.rm);
            d.writes_gpr = gpr_bit(mr.reg);
            return d;
        }
        // movd/movq xmm, r/m32/64
        0x6E => {
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let mut d = DecodedX64::new(ipos, if rex_w { "movq" } else { "movd" }, vec![Tok::Xmm(mr.reg, 128), rm_tok]);
            d.writes_xmm = xmm_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
            }
            return d;
        }
        // movd/movq r/m32/64, xmm (66 0F 7E) or movq xmm, xmm/m64 (F3 0F 7E)
        0x7E if p66 => {
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let mut d = DecodedX64::new(ipos, if rex_w { "movq" } else { "movd" }, vec![rm_tok, Tok::Xmm(mr.reg, 128)]);
            d.reads_xmm = xmm_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.writes_gpr = gpr_bit(mr.rm);
            }
            return d;
        }
        // cvtsi2ss / cvtsi2sd
        0x2A if pf2 || pf3 => {
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let mut d = DecodedX64::new(
                ipos,
                if pf2 { "cvtsi2sd" } else { "cvtsi2ss" },
                vec![Tok::Xmm(mr.reg, 128), rm_tok],
            );
            d.writes_xmm = xmm_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
            }
            return d;
        }
        // cvttss2si / cvttsd2si / cvtss2si / cvtsd2si
        0x2C | 0x2D if pf2 || pf3 => {
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Xmm(mr.rm, 128),
            };
            let name = match (op2, pf2) {
                (0x2C, true) => "cvttsd2si",
                (0x2C, false) => "cvttss2si",
                (_, true) => "cvtsd2si",
                (_, false) => "cvtss2si",
            };
            let mut d = DecodedX64::new(ipos, name, vec![Tok::Gpr(mr.reg, sz), rm_tok]);
            d.writes_gpr = gpr_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_xmm = xmm_bit(mr.rm);
            }
            return d;
        }
        // pextrw gpr, xmm, imm8
        0xC5 => {
            let Some(imm) = read_i8(bytes, ipos) else {
                return DecodedX64::unknown(1);
            };
            let mut d = DecodedX64::new(
                ipos + 1,
                "pextrw",
                vec![Tok::Gpr(mr.reg, 32), Tok::Xmm(mr.rm, 128), Tok::Imm(i64::from(imm as u8))],
            );
            d.reads_xmm = xmm_bit(mr.rm);
            d.writes_gpr = gpr_bit(mr.reg);
            return d;
        }
        // pinsrw xmm, r/m32, imm8
        0xC4 => {
            let Some(imm) = read_i8(bytes, ipos) else {
                return DecodedX64::unknown(1);
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, 32),
            };
            let mut d = DecodedX64::new(
                ipos + 1,
                "pinsrw",
                vec![Tok::Xmm(mr.reg, 128), rm_tok, Tok::Imm(i64::from(imm as u8))],
            );
            d.reads_xmm = xmm_bit(mr.reg);
            d.writes_xmm = xmm_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
            }
            return d;
        }
        // Packed shift-by-imm8 groups (0x71..=0x73)
        0x71..=0x73 => {
            let Some(imm) = read_i8(bytes, ipos) else {
                return DecodedX64::unknown(1);
            };
            let name = match (op2, mr.reg & 7) {
                (0x71, 2) => "psrlw",
                (0x71, 4) => "psraw",
                (0x71, 6) => "psllw",
                (0x72, 2) => "psrld",
                (0x72, 4) => "psrad",
                (0x72, 6) => "pslld",
                (0x73, 2) => "psrlq",
                (0x73, 3) => "psrldq",
                (0x73, 6) => "psllq",
                (0x73, 7) => "pslldq",
                _ => "pshift",
            };
            let mut d = DecodedX64::new(
                ipos + 1,
                name,
                vec![Tok::Xmm(mr.rm, 128), Tok::Imm(i64::from(imm as u8))],
            );
            d.reads_xmm = xmm_bit(mr.rm);
            d.writes_xmm = xmm_bit(mr.rm);
            return d;
        }
        _ => {}
    }

    let (name, is_store, has_imm8, is_mov, is_cmp_flags, is_xor_zeroable) = match op2 {
        0x10 => (if pf2 { "movsd" } else if pf3 { "movss" } else if p66 { "movupd" } else { "movups" }, false, false, true, false, false),
        0x11 => (if pf2 { "movsd" } else if pf3 { "movss" } else if p66 { "movupd" } else { "movups" }, true, false, true, false, false),
        0x12 => ("movlps", false, false, false, false, false),
        0x14 => (if p66 { "unpcklpd" } else { "unpcklps" }, false, false, false, false, false),
        0x15 => (if p66 { "unpckhpd" } else { "unpckhps" }, false, false, false, false, false),
        0x28 => (if p66 { "movapd" } else { "movaps" }, false, false, true, false, false),
        0x29 => (if p66 { "movapd" } else { "movaps" }, true, false, true, false, false),
        0x2E | 0x2F => (if p66 { "ucomisd" } else { "ucomiss" }, false, false, false, true, false),
        0x51 => (if pf2 { "sqrtsd" } else if pf3 { "sqrtss" } else if p66 { "sqrtpd" } else { "sqrtps" }, false, false, true, false, false),
        0x54 => (if p66 { "andpd" } else { "andps" }, false, false, false, false, false),
        0x55 => (if p66 { "andnpd" } else { "andnps" }, false, false, false, false, false),
        0x56 => (if p66 { "orpd" } else { "orps" }, false, false, false, false, false),
        0x57 => (if p66 { "xorpd" } else { "xorps" }, false, false, false, false, true),
        0x58 => (if pf2 { "addsd" } else if pf3 { "addss" } else if p66 { "addpd" } else { "addps" }, false, false, false, false, false),
        0x59 => (if pf2 { "mulsd" } else if pf3 { "mulss" } else if p66 { "mulpd" } else { "mulps" }, false, false, false, false, false),
        0x5A => (if pf2 { "cvtsd2ss" } else if pf3 { "cvtss2sd" } else if p66 { "cvtpd2ps" } else { "cvtps2pd" }, false, false, true, false, false),
        0x5C => (if pf2 { "subsd" } else if pf3 { "subss" } else if p66 { "subpd" } else { "subps" }, false, false, false, false, false),
        0x5D => (if pf2 { "minsd" } else if pf3 { "minss" } else if p66 { "minpd" } else { "minps" }, false, false, false, false, false),
        0x5E => (if pf2 { "divsd" } else if pf3 { "divss" } else if p66 { "divpd" } else { "divps" }, false, false, false, false, false),
        0x5F => (if pf2 { "maxsd" } else if pf3 { "maxss" } else if p66 { "maxpd" } else { "maxps" }, false, false, false, false, false),
        0x60..=0x6F => {
            let n = match op2 {
                0x60 => "punpcklbw",
                0x61 => "punpcklwd",
                0x62 => "punpckldq",
                0x63 => "packsswb",
                0x64 => "pcmpgtb",
                0x65 => "pcmpgtw",
                0x66 => "pcmpgtd",
                0x67 => "packuswb",
                0x68 => "punpckhbw",
                0x69 => "punpckhwd",
                0x6A => "punpckhdq",
                0x6B => "packssdw",
                0x6C => "punpcklqdq",
                0x6D => "punpckhqdq",
                _ => if pf3 { "movdqu" } else { "movdqa" },
            };
            (n, false, false, op2 == 0x6F, false, false)
        }
        0x70 => (if pf2 { "pshuflw" } else if pf3 { "pshufhw" } else { "pshufd" }, false, true, true, false, false),
        0x74 => ("pcmpeqb", false, false, false, false, false),
        0x75 => ("pcmpeqw", false, false, false, false, false),
        0x76 => ("pcmpeqd", false, false, false, false, false),
        0x7E => ("movq", false, false, true, false, false),
        0x7F => (if pf3 { "movdqu" } else { "movdqa" }, true, false, true, false, false),
        0xC2 => (if pf2 { "cmpsd" } else if pf3 { "cmpss" } else if p66 { "cmppd" } else { "cmpps" }, false, true, false, false, false),
        0xC6 => (if p66 { "shufpd" } else { "shufps" }, false, true, false, false, false),
        0xD4 => ("paddq", false, false, false, false, false),
        0xD5 => ("pmullw", false, false, false, false, false),
        0xD6 => ("movq", true, false, true, false, false),
        0xD8..=0xDF => {
            let n = match op2 {
                0xD8 => "psubusb",
                0xD9 => "psubusw",
                0xDA => "pminub",
                0xDB => "pand",
                0xDC => "paddusb",
                0xDD => "paddusw",
                0xDE => "pmaxub",
                _ => "pandn",
            };
            (n, false, false, false, false, false)
        }
        0xE0..=0xFF => {
            let n = match op2 {
                0xE5 => "pmulhw",
                0xEB => "por",
                0xEF => "pxor",
                0xF4 => "pmuludq",
                0xF5 => "pmaddwd",
                0xF6 => "psadbw",
                0xF8 => "psubb",
                0xF9 => "psubw",
                0xFA => "psubd",
                0xFB => "psubq",
                0xFC => "paddb",
                0xFD => "paddw",
                0xFE => "paddd",
                _ => "sse_op",
            };
            (n, false, false, false, false, op2 == 0xEF)
        }
        _ => return DecodedX64::unknown(1),
    };

    let (imm_tok, ilen) = if has_imm8 {
        let Some(v) = read_i8(bytes, ipos) else {
            return DecodedX64::unknown(1);
        };
        (Some(Tok::Imm(i64::from(v as u8))), 1)
    } else {
        (None, 0)
    };
    let rm_tok = match mr.mem {
        Some(m) => m.to_tok(seg),
        None => Tok::Xmm(mr.rm, 128),
    };
    let mut tokens = if is_store {
        vec![rm_tok, Tok::Xmm(mr.reg, 128)]
    } else {
        vec![Tok::Xmm(mr.reg, 128), rm_tok]
    };
    if let Some(it) = imm_tok {
        tokens.push(it);
    }
    let mut d = DecodedX64::new(ipos + ilen, name, tokens);
    d.writes_flags = is_cmp_flags;
    if let Some(m) = mr.mem {
        d.is_mem = true;
        d.reads_gpr = m.reads_gpr();
        if is_store {
            d.reads_xmm = xmm_bit(mr.reg);
        } else {
            if !is_mov {
                d.reads_xmm = xmm_bit(mr.reg);
            }
            if !is_cmp_flags {
                d.writes_xmm = xmm_bit(mr.reg);
            }
        }
    } else if is_xor_zeroable && mr.reg == mr.rm {
        d.writes_xmm = xmm_bit(mr.reg);
    } else if is_store {
        d.reads_xmm = xmm_bit(mr.reg);
        d.writes_xmm = xmm_bit(mr.rm);
    } else {
        d.reads_xmm = xmm_bit(mr.rm) | if is_mov { 0 } else { xmm_bit(mr.reg) };
        if !is_cmp_flags {
            d.writes_xmm = xmm_bit(mr.reg);
        }
    }
    d
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_0f38_3a(
    bytes: &[u8],
    mut pos: usize,
    is_3a: bool,
    p66: bool,
    pf2: bool,
    pf3: bool,
    seg: Option<&'static str>,
    rex_w: bool,
    rex_r: u8,
    rex_x: u8,
    rex_b: u8,
) -> DecodedX64 {
    let Some(&op3) = bytes.get(pos) else {
        return DecodedX64::unknown(1);
    };
    pos += 1;
    let Some(mr) = decode_modrm(bytes, pos, rex_r, rex_x, rex_b, 0, 0) else {
        return DecodedX64::unknown(1);
    };
    let ipos = pos + mr.extra_bytes;
    let sz = if rex_w { 64 } else { 32 };

    if !is_3a {
        // 0F 38 F6: adcx / adox
        if op3 == 0xF6 && (p66 || pf3) {
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, sz),
            };
            let mut d = DecodedX64::new(
                ipos,
                if p66 { "adcx" } else { "adox" },
                vec![Tok::Gpr(mr.reg, sz), rm_tok],
            );
            d.reads_flags = true;
            d.writes_flags = true;
            d.reads_gpr = gpr_bit(mr.reg) | mr.mem.map_or_else(|| gpr_bit(mr.rm), MemInfo::reads_gpr);
            d.writes_gpr = gpr_bit(mr.reg);
            d.is_mem = mr.mem.is_some();
            return d;
        }
        let _ = pf2;
        let (name, is_ptest) = match op3 {
            0x00 => ("pshufb", false),
            0x17 => ("ptest", true),
            0x1C => ("pabsb", false),
            0x1D => ("pabsw", false),
            0x1E => ("pabsd", false),
            0x20 => ("pmovsxbw", false),
            0x21 => ("pmovsxbd", false),
            0x22 => ("pmovsxbq", false),
            0x23 => ("pmovsxwd", false),
            0x25 => ("pmovsxdq", false),
            0x28 => ("pmuldq", false),
            0x29 => ("pcmpeqq", false),
            0x30 => ("pmovzxbw", false),
            0x31 => ("pmovzxbd", false),
            0x32 => ("pmovzxbq", false),
            0x33 => ("pmovzxwd", false),
            0x35 => ("pmovzxdq", false),
            0x37 => ("pcmpgtq", false),
            0x38 => ("pminsb", false),
            0x39 => ("pminsd", false),
            0x3A => ("pminuw", false),
            0x3B => ("pminud", false),
            0x3C => ("pmaxsb", false),
            0x3D => ("pmaxsd", false),
            0x3E => ("pmaxuw", false),
            0x3F => ("pmaxud", false),
            0x40 => ("pmulld", false),
            _ => ("sse38", false),
        };
        let rm_tok = match mr.mem {
            Some(m) => m.to_tok(seg),
            None => Tok::Xmm(mr.rm, 128),
        };
        let mut d = DecodedX64::new(ipos, name, vec![Tok::Xmm(mr.reg, 128), rm_tok]);
        d.writes_flags = is_ptest;
        if let Some(m) = mr.mem {
            d.is_mem = true;
            d.reads_gpr = m.reads_gpr();
            d.reads_xmm = xmm_bit(mr.reg);
        } else {
            d.reads_xmm = xmm_bit(mr.reg) | xmm_bit(mr.rm);
        }
        if !is_ptest {
            d.writes_xmm = xmm_bit(mr.reg);
        }
        return d;
    }

    // 0F 3A always has 1-byte imm8
    let Some(imm) = read_i8(bytes, ipos) else {
        return DecodedX64::unknown(1);
    };
    let len = ipos + 1;
    let imm_tok = Tok::Imm(i64::from(imm as u8));
    match op3 {
        // pextrb/w/d/q r/m, xmm, imm8
        0x14..=0x17 => {
            let name = match op3 {
                0x14 => "pextrb",
                0x15 => "pextrw",
                0x16 => if rex_w { "pextrq" } else { "pextrd" },
                _ => "extractps",
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, if rex_w { 64 } else { 32 }),
            };
            let mut d = DecodedX64::new(len, name, vec![rm_tok, Tok::Xmm(mr.reg, 128), imm_tok]);
            d.reads_xmm = xmm_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.writes_gpr = gpr_bit(mr.rm);
            }
            d
        }
        // pinsrb/d/q xmm, r/m, imm8
        0x20 | 0x22 => {
            let name = if op3 == 0x20 { "pinsrb" } else if rex_w { "pinsrq" } else { "pinsrd" };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Gpr(mr.rm, if rex_w { 64 } else { 32 }),
            };
            let mut d = DecodedX64::new(len, name, vec![Tok::Xmm(mr.reg, 128), rm_tok, imm_tok]);
            d.reads_xmm = xmm_bit(mr.reg);
            d.writes_xmm = xmm_bit(mr.reg);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
            } else {
                d.reads_gpr = gpr_bit(mr.rm);
            }
            d
        }
        _ => {
            let name = match op3 {
                0x08 => "roundps",
                0x09 => "roundpd",
                0x0A => "roundss",
                0x0B => "roundsd",
                0x0C => "blendps",
                0x0D => "blendpd",
                0x0E => "pblendw",
                0x0F => "palignr",
                _ => "sse3a",
            };
            let rm_tok = match mr.mem {
                Some(m) => m.to_tok(seg),
                None => Tok::Xmm(mr.rm, 128),
            };
            let mut d = DecodedX64::new(len, name, vec![Tok::Xmm(mr.reg, 128), rm_tok, imm_tok]);
            if let Some(m) = mr.mem {
                d.is_mem = true;
                d.reads_gpr = m.reads_gpr();
                d.reads_xmm = xmm_bit(mr.reg);
            } else {
                d.reads_xmm = xmm_bit(mr.reg) | xmm_bit(mr.rm);
            }
            d.writes_xmm = xmm_bit(mr.reg);
            d
        }
    }
}

pub(super) fn decode_vex(bytes: &[u8], pos: usize, seg: Option<&'static str>) -> DecodedX64 {
    let lead = bytes[pos];
    let (rex_r, rex_x, rex_b, map, rex_w, vvvv, l_bit, pp, op_pos) = if lead == 0xC5 {
        let Some(&b1) = bytes.get(pos + 1) else {
            return DecodedX64::unknown(1);
        };
        let r = (!b1 >> 7) & 1;
        let vvvv = (!b1 >> 3) & 0x0F;
        let l = (b1 >> 2) & 1;
        let pp = b1 & 3;
        (r, 0u8, 0u8, 1u8, false, vvvv, l, pp, pos + 2)
    } else {
        let (Some(&b1), Some(&b2)) = (bytes.get(pos + 1), bytes.get(pos + 2)) else {
            return DecodedX64::unknown(1);
        };
        let r = (!b1 >> 7) & 1;
        let x = (!b1 >> 6) & 1;
        let b = (!b1 >> 5) & 1;
        let map = b1 & 0x1F;
        let w = (b2 >> 7) != 0;
        let vvvv = (!b2 >> 3) & 0x0F;
        let l = (b2 >> 2) & 1;
        let pp = b2 & 3;
        (r, x, b, map, w, vvvv, l, pp, pos + 3)
    };
    let Some(&op) = bytes.get(op_pos) else {
        return DecodedX64::unknown(1);
    };
    let mpos = op_pos + 1;
    let vw: u16 = if l_bit != 0 { 256 } else { 128 };
    let gsz: u8 = if rex_w { 64 } else { 32 };

    // vzeroupper / vzeroall (no ModRM)
    if map == 1 && op == 0x77 {
        let mut d = DecodedX64::new(mpos, if l_bit != 0 { "vzeroall" } else { "vzeroupper" }, Vec::new());
        d.is_breaker = true;
        return d;
    }

    let Some(mr) = decode_modrm(bytes, mpos, rex_r, rex_x, rex_b, 0, 0) else {
        return DecodedX64::unknown(1);
    };
    let ipos = mpos + mr.extra_bytes;

    // BMI1 / BMI2 GPR instructions (map 2: andn/shlx/shrx/sarx/bzhi/pext/pdep/blsr/blsi/blsmsk/mulx; map 3: rorx)
    if map == 2 && matches!(op, 0xF2 | 0xF3 | 0xF5 | 0xF6 | 0xF7) {
        let rm_tok = match mr.mem {
            Some(m) => m.to_tok(seg),
            None => Tok::Gpr(mr.rm, gsz),
        };
        if op == 0xF3 {
            let name = match mr.reg & 7 {
                1 => "blsr",
                2 => "blsmsk",
                3 => "blsi",
                _ => "bmi1",
            };
            let mut d = DecodedX64::new(ipos, name, vec![Tok::Gpr(vvvv, gsz), rm_tok]);
            d.writes_flags = true;
            d.writes_gpr = gpr_bit(vvvv);
            d.reads_gpr = mr.mem.map_or_else(|| gpr_bit(mr.rm), MemInfo::reads_gpr);
            d.is_mem = mr.mem.is_some();
            return d;
        }
        let name = match (op, pp) {
            (0xF2, 0) => "andn",
            (0xF5, 0) => "bzhi",
            (0xF5, 2) => "pdep",
            (0xF5, 3) => "pext",
            (0xF6, 2) => "mulx",
            (0xF7, 1) => "shlx",
            (0xF7, 2) => "sarx",
            (0xF7, 3) => "shrx",
            _ => "bmi",
        };
        let mut d = DecodedX64::new(ipos, name, vec![Tok::Gpr(mr.reg, gsz), Tok::Gpr(vvvv, gsz), rm_tok]);
        d.writes_flags = op == 0xF2 || (op == 0xF5 && pp == 0);
        d.writes_gpr = gpr_bit(mr.reg) | if op == 0xF6 { gpr_bit(vvvv) } else { 0 };
        d.reads_gpr = (if op == 0xF6 { gpr_bit(2) } else { gpr_bit(vvvv) })
            | mr.mem.map_or_else(|| gpr_bit(mr.rm), MemInfo::reads_gpr);
        d.is_mem = mr.mem.is_some();
        return d;
    }
    if map == 3 && op == 0xF0 && pp == 3 {
        let Some(imm) = read_i8(bytes, ipos) else {
            return DecodedX64::unknown(1);
        };
        let rm_tok = match mr.mem {
            Some(m) => m.to_tok(seg),
            None => Tok::Gpr(mr.rm, gsz),
        };
        let mut d = DecodedX64::new(
            ipos + 1,
            "rorx",
            vec![Tok::Gpr(mr.reg, gsz), rm_tok, Tok::Imm(i64::from(imm as u8))],
        );
        d.writes_gpr = gpr_bit(mr.reg);
        d.reads_gpr = mr.mem.map_or_else(|| gpr_bit(mr.rm), MemInfo::reads_gpr);
        d.is_mem = mr.mem.is_some();
        return d;
    }

    // Special VEX GPR<->XMM / imm-shift / vptest instructions
    if map == 1 && matches!(op, 0x50 | 0xD7) {
        let name = if op == 0xD7 { "vpmovmskb" } else if pp == 1 { "vmovmskpd" } else { "vmovmskps" };
        let mut d = DecodedX64::new(ipos, name, vec![Tok::Gpr(mr.reg, 32), Tok::Xmm(mr.rm, vw)]);
        d.reads_xmm = xmm_bit(mr.rm);
        d.writes_gpr = gpr_bit(mr.reg);
        return d;
    }
    if map == 1 && op == 0x6E {
        let rm_tok = match mr.mem {
            Some(m) => m.to_tok(seg),
            None => Tok::Gpr(mr.rm, gsz),
        };
        let mut d = DecodedX64::new(ipos, if rex_w { "vmovq" } else { "vmovd" }, vec![Tok::Xmm(mr.reg, 128), rm_tok]);
        d.writes_xmm = xmm_bit(mr.reg);
        d.reads_gpr = mr.mem.map_or_else(|| gpr_bit(mr.rm), MemInfo::reads_gpr);
        d.is_mem = mr.mem.is_some();
        return d;
    }
    if map == 1 && op == 0x7E && pp == 1 {
        let rm_tok = match mr.mem {
            Some(m) => m.to_tok(seg),
            None => Tok::Gpr(mr.rm, gsz),
        };
        let mut d = DecodedX64::new(ipos, if rex_w { "vmovq" } else { "vmovd" }, vec![rm_tok, Tok::Xmm(mr.reg, 128)]);
        d.reads_xmm = xmm_bit(mr.reg);
        if let Some(m) = mr.mem {
            d.is_mem = true;
            d.reads_gpr = m.reads_gpr();
        } else {
            d.writes_gpr = gpr_bit(mr.rm);
        }
        return d;
    }
    if map == 1 && matches!(op, 0x71..=0x73) {
        let Some(imm) = read_i8(bytes, ipos) else {
            return DecodedX64::unknown(1);
        };
        let name = match (op, mr.reg & 7) {
            (0x71, 2) => "vpsrlw",
            (0x71, 4) => "vpsraw",
            (0x71, 6) => "vpsllw",
            (0x72, 2) => "vpsrld",
            (0x72, 4) => "vpsrad",
            (0x72, 6) => "vpslld",
            (0x73, 2) => "vpsrlq",
            (0x73, 3) => "vpsrldq",
            (0x73, 6) => "vpsllq",
            (0x73, 7) => "vpslldq",
            _ => "vpshift",
        };
        let mut d = DecodedX64::new(
            ipos + 1,
            name,
            vec![Tok::Xmm(vvvv, vw), Tok::Xmm(mr.rm, vw), Tok::Imm(i64::from(imm as u8))],
        );
        d.reads_xmm = xmm_bit(mr.rm);
        d.writes_xmm = xmm_bit(vvvv);
        return d;
    }
    if map == 2 && op == 0x17 {
        let rm_tok = match mr.mem {
            Some(m) => m.to_tok(seg),
            None => Tok::Xmm(mr.rm, vw),
        };
        let mut d = DecodedX64::new(ipos, "vptest", vec![Tok::Xmm(mr.reg, vw), rm_tok]);
        d.writes_flags = true;
        d.reads_xmm = xmm_bit(mr.reg) | if mr.mem.is_some() { 0 } else { xmm_bit(mr.rm) };
        if let Some(m) = mr.mem {
            d.is_mem = true;
            d.reads_gpr = m.reads_gpr();
        }
        return d;
    }
    if map == 3 && matches!(op, 0x14..=0x17) {
        let Some(imm) = read_i8(bytes, ipos) else {
            return DecodedX64::unknown(1);
        };
        let name = match op {
            0x14 => "vpextrb",
            0x15 => "vpextrw",
            0x16 => if rex_w { "vpextrq" } else { "vpextrd" },
            _ => "vextractps",
        };
        let rm_tok = match mr.mem {
            Some(m) => m.to_tok(seg),
            None => Tok::Gpr(mr.rm, gsz),
        };
        let mut d = DecodedX64::new(ipos + 1, name, vec![rm_tok, Tok::Xmm(mr.reg, 128), Tok::Imm(i64::from(imm as u8))]);
        d.reads_xmm = xmm_bit(mr.reg);
        if let Some(m) = mr.mem {
            d.is_mem = true;
            d.reads_gpr = m.reads_gpr();
        } else {
            d.writes_gpr = gpr_bit(mr.rm);
        }
        return d;
    }

    // General VEX vector / scalar FP instructions
    let has_imm8 = map == 3 || (map == 1 && matches!(op, 0x70 | 0xC2 | 0xC6));
    let (imm_tok, ilen) = if has_imm8 {
        let Some(v) = read_i8(bytes, ipos) else {
            return DecodedX64::unknown(1);
        };
        (Some(Tok::Imm(i64::from(v as u8))), 1)
    } else {
        (None, 0)
    };
    let is_store = (map == 1 && matches!(op, 0x11 | 0x29 | 0x7F | 0xD6))
        || (map == 3 && matches!(op, 0x19 | 0x39));
    let is_2op_no_vvvv = (map == 1 && matches!(op, 0x10 | 0x11 | 0x28 | 0x29 | 0x2E | 0x2F | 0x51 | 0x6F | 0x70 | 0x7E | 0x7F | 0xD6) && (pp == 0 || pp == 1 || matches!(op, 0x6F | 0x70 | 0x7E | 0x7F)))
        || (map == 2 && matches!(op, 0x18 | 0x19 | 0x1A | 0x1C..=0x1E | 0x20..=0x25 | 0x30..=0x35 | 0x58 | 0x59 | 0x78 | 0x79))
        || (map == 3 && matches!(op, 0x00 | 0x01 | 0x08 | 0x09 | 0x19 | 0x39));
    let is_ucomi = map == 1 && matches!(op, 0x2E | 0x2F);
    let is_fma = map == 2 && matches!(op, 0x98..=0xBF);
    let is_xor_zero = map == 1 && matches!(op, 0x57 | 0xEF);
    let is_blendv = map == 3 && matches!(op, 0x4A..=0x4C);

    let name = vex_mnemonic(map, op, pp, rex_w);
    let rm_tok = match mr.mem {
        Some(m) => m.to_tok(seg),
        None => Tok::Xmm(mr.rm, vw),
    };
    let mut tokens = if is_store {
        vec![rm_tok, Tok::Xmm(mr.reg, vw)]
    } else if is_2op_no_vvvv {
        vec![Tok::Xmm(mr.reg, vw), rm_tok]
    } else {
        vec![Tok::Xmm(mr.reg, vw), Tok::Xmm(vvvv, vw), rm_tok]
    };
    if is_blendv {
        if let Some(Tok::Imm(iv)) = &imm_tok {
            tokens.push(Tok::Xmm(((*iv as u8) >> 4) & 0x0F, vw));
        }
    } else if let Some(ref it) = imm_tok {
        tokens.push(it.clone());
    }

    let mut d = DecodedX64::new(ipos + ilen, name, tokens);
    d.writes_flags = is_ucomi;
    if let Some(m) = mr.mem {
        d.is_mem = true;
        d.reads_gpr = m.reads_gpr();
        if is_store {
            d.reads_xmm = xmm_bit(mr.reg);
        } else {
            if !is_2op_no_vvvv {
                d.reads_xmm |= xmm_bit(vvvv);
            }
            if is_fma || is_ucomi {
                d.reads_xmm |= xmm_bit(mr.reg);
            }
            if !is_ucomi {
                d.writes_xmm = xmm_bit(mr.reg);
            }
        }
    } else if is_xor_zero && vvvv == mr.rm {
        d.writes_xmm = xmm_bit(mr.reg);
    } else if is_store {
        d.reads_xmm = xmm_bit(mr.reg);
        d.writes_xmm = xmm_bit(mr.rm);
    } else {
        d.reads_xmm = xmm_bit(mr.rm);
        if !is_2op_no_vvvv {
            d.reads_xmm |= xmm_bit(vvvv);
        }
        if is_fma || is_ucomi {
            d.reads_xmm |= xmm_bit(mr.reg);
        }
        if !is_ucomi {
            d.writes_xmm = xmm_bit(mr.reg);
        }
    }
    if is_blendv && let Some(Tok::Imm(iv)) = imm_tok {
        d.reads_xmm |= xmm_bit(((iv as u8) >> 4) & 0x0F);
    }
    d
}

fn vex_mnemonic(map: u8, op: u8, pp: u8, rex_w: bool) -> &'static str {
    match (map, op) {
        (1, 0x10) | (1, 0x11) => match pp {
            1 => "vmovupd",
            2 => "vmovss",
            3 => "vmovsd",
            _ => "vmovups",
        },
        (1, 0x28) | (1, 0x29) => if pp == 1 { "vmovapd" } else { "vmovaps" },
        (1, 0x2E) | (1, 0x2F) => if pp == 1 { "vucomisd" } else { "vucomiss" },
        (1, 0x54) => if pp == 1 { "vandpd" } else { "vandps" },
        (1, 0x55) => if pp == 1 { "vandnpd" } else { "vandnps" },
        (1, 0x56) => if pp == 1 { "vorpd" } else { "vorps" },
        (1, 0x57) => if pp == 1 { "vxorpd" } else { "vxorps" },
        (1, 0x58) => match pp { 1 => "vaddpd", 2 => "vaddss", 3 => "vaddsd", _ => "vaddps" },
        (1, 0x59) => match pp { 1 => "vmulpd", 2 => "vmulss", 3 => "vmulsd", _ => "vmulps" },
        (1, 0x5C) => match pp { 1 => "vsubpd", 2 => "vsubss", 3 => "vsubsd", _ => "vsubps" },
        (1, 0x5D) => match pp { 1 => "vminpd", 2 => "vminss", 3 => "vminsd", _ => "vminps" },
        (1, 0x5E) => match pp { 1 => "vdivpd", 2 => "vdivss", 3 => "vdivsd", _ => "vdivps" },
        (1, 0x5F) => match pp { 1 => "vmaxpd", 2 => "vmaxss", 3 => "vmaxsd", _ => "vmaxps" },
        (1, 0x6F) | (1, 0x7F) => if pp == 2 { "vmovdqu" } else { "vmovdqa" },
        (1, 0x70) => match pp { 2 => "vpshufhw", 3 => "vpshuflw", _ => "vpshufd" },
        (1, 0x74) => "vpcmpeqb",
        (1, 0x75) => "vpcmpeqw",
        (1, 0x76) => "vpcmpeqd",
        (1, 0x64) => "vpcmpgtb",
        (1, 0x65) => "vpcmpgtw",
        (1, 0x66) => "vpcmpgtd",
        (1, 0x7E) | (1, 0xD6) => "vmovq",
        (1, 0xC2) => match pp { 1 => "vcmppd", 2 => "vcmpss", 3 => "vcmpsd", _ => "vcmpps" },
        (1, 0xC6) => if pp == 1 { "vshufpd" } else { "vshufps" },
        (1, 0xDB) => "vpand",
        (1, 0xDF) => "vpandn",
        (1, 0xEB) => "vpor",
        (1, 0xEF) => "vpxor",
        (1, 0xF4) => "vpmuludq",
        (1, 0xF5) => "vpmaddwd",
        (1, 0xF6) => "vpsadbw",
        (1, 0xF8) => "vpsubb",
        (1, 0xF9) => "vpsubw",
        (1, 0xFA) => "vpsubd",
        (1, 0xFB) => "vpsubq",
        (1, 0xFC) => "vpaddb",
        (1, 0xFD) => "vpaddw",
        (1, 0xFE) => "vpaddd",
        (1, 0xD4) => "vpaddq",
        (1, 0xD5) => "vpmullw",
        (2, 0x00) => "vpshufb",
        (2, 0x28) => "vpmuldq",
        (2, 0x29) => "vpcmpeqq",
        (2, 0x30) => "vpmovzxbw",
        (2, 0x31) => "vpmovzxbd",
        (2, 0x33) => "vpmovzxwd",
        (2, 0x35) => "vpmovzxdq",
        (2, 0x36) => "vpermd",
        (2, 0x40) => "vpmulld",
        (2, 0x78) => "vpbroadcastb",
        (2, 0x79) => "vpbroadcastw",
        (2, 0x58) => "vpbroadcastd",
        (2, 0x59) => "vpbroadcastq",
        (2, 0x98..=0xBF) => if rex_w { "vfmadd_pd" } else { "vfmadd_ps" },
        (3, 0x00) => "vpermq",
        (3, 0x0F) => "vpalignr",
        (3, 0x18) => "vinsertf128",
        (3, 0x19) => "vextractf128",
        (3, 0x38) => "vinserti128",
        (3, 0x39) => "vextracti128",
        (3, 0x4A) => "vblendvps",
        (3, 0x4B) => "vblendvpd",
        (3, 0x4C) => "vpblendvb",
        _ => "vex_op",
    }
}

pub(super) fn decode_evex(bytes: &[u8], pos: usize, seg: Option<&'static str>) -> DecodedX64 {
    let (Some(&p1), Some(&_p2), Some(&p3), Some(&op)) = (
        bytes.get(pos + 1),
        bytes.get(pos + 2),
        bytes.get(pos + 3),
        bytes.get(pos + 4),
    ) else {
        return DecodedX64::unknown(1);
    };
    let rex_r = (!p1 >> 7) & 1;
    let rex_x = (!p1 >> 6) & 1;
    let rex_b = (!p1 >> 5) & 1;
    let evex_r2 = (!p1 >> 4) & 1;
    let map = p1 & 3;
    let vw: u16 = match (p3 >> 5) & 3 {
        0 => 128,
        1 => 256,
        _ => 512,
    };
    let mpos = pos + 5;
    let Some(mr) = decode_modrm(bytes, mpos, rex_r, rex_x, rex_b, evex_r2, 0) else {
        return DecodedX64::unknown(1);
    };
    let has_imm8 = map == 3 || (map == 1 && matches!(op, 0x70..=0x73 | 0xC2 | 0xC6));
    let ilen = usize::from(has_imm8);
    let len = mpos + mr.extra_bytes + ilen;
    if len > bytes.len() {
        return DecodedX64::unknown(1);
    }
    let rm_tok = match mr.mem {
        Some(m) => m.to_tok(seg),
        None => Tok::Xmm(mr.rm, vw),
    };
    let mut d = DecodedX64::new(len, "evex_op", vec![Tok::Xmm(mr.reg, vw), rm_tok]);
    d.is_mem = mr.mem.is_some();
    if let Some(m) = mr.mem {
        d.reads_gpr = m.reads_gpr();
    }
    d
}

