//! Assembler tests: label resolution, iterative branch relaxation, literal
//! pools and islands, jump tables, external relocations, determinism.

use wz_arm64::enc::*;

const X: Size = Size::X;

fn word(code: &[u8], off: u32) -> u32 {
    let o = off as usize;
    u32::from_le_bytes(code[o..o + 4].try_into().unwrap())
}

fn sext(v: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    (i64::from(v) << shift) >> shift
}

/// Decoded PC-relative target (absolute offset) of the instruction at `off`.
fn target(code: &[u8], off: u32) -> i64 {
    let w = word(code, off);
    let pc = i64::from(off);
    if w & 0x7C00_0000 == 0x1400_0000 {
        pc + sext(w & 0x03FF_FFFF, 26) * 4
    } else if w & 0xFF00_0010 == 0x5400_0000 || w & 0x7E00_0000 == 0x3400_0000 {
        // b.cond / cbz / cbnz: imm19
        pc + sext((w >> 5) & 0x7FFFF, 19) * 4
    } else if w & 0x7E00_0000 == 0x3600_0000 {
        pc + sext((w >> 5) & 0x3FFF, 14) * 4
    } else if w & 0x3B00_0000 == 0x1800_0000 {
        pc + sext((w >> 5) & 0x7FFFF, 19) * 4
    } else if w & 0x9F00_0000 == 0x1000_0000 {
        pc + sext((((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3), 21)
    } else {
        panic!("not a PC-relative instruction at {off:#x}: {w:08x}")
    }
}

fn is_b(w: u32) -> bool {
    w & 0xFC00_0000 == 0x1400_0000
}

fn nops(a: &mut Assembler, n: usize) {
    for _ in 0..n {
        a.emit(A64Inst::Nop);
    }
}

#[test]
fn labels_resolve_forward_and_backward() {
    let mut a = Assembler::new();
    let top = a.new_label();
    let fwd = a.new_label();
    a.bind(top);
    a.b_cond(Cond::Ne, fwd);
    a.cbz(X, x(0), fwd);
    a.tbnz(x(1), 63, fwd);
    a.b(top);
    a.bl(top);
    a.adr(x(2), fwd);
    a.bind(fwd);
    a.emit(A64Inst::ret());
    let out = a.finish().unwrap();
    let f = i64::from(out.label_offset(fwd).unwrap());
    assert_eq!(f, 24);
    assert_eq!(out.relaxed_branches, 0);
    for off in [0, 4, 8, 20] {
        assert_eq!(target(&out.code, off), f, "at {off}");
    }
    assert_eq!(target(&out.code, 12), 0);
    assert_eq!(target(&out.code, 16), 0);
    assert_eq!(word(&out.code, 0) & 0xF, Cond::Ne.enc());
    assert_eq!(out.code.len(), 28);
    assert_eq!(out.align, 4);
}

#[test]
fn tbz_relaxes_beyond_32k() {
    for (dist_nops, expect_relaxed) in [(8189usize, false), (8190, false), (8191, true), (9000, true)] {
        let mut a = Assembler::new();
        let l = a.new_label();
        a.tbz(x(3), 5, l);
        nops(&mut a, dist_nops);
        a.bind(l);
        a.emit(A64Inst::ret());
        let out = a.finish().unwrap();
        let lo = i64::from(out.label_offset(l).unwrap());
        assert_eq!(out.relaxed_branches, usize::from(expect_relaxed), "nops={dist_nops}");
        let w0 = word(&out.code, 0);
        if expect_relaxed {
            // tbnz x3, #5, .+8 ; b l
            assert_eq!(w0 & 0x7F00_0000, 0x3700_0000, "inverted to tbnz");
            assert_eq!((w0 >> 19) & 31, 5);
            assert_eq!(w0 & 31, 3);
            assert_eq!(target(&out.code, 0), 8);
            assert!(is_b(word(&out.code, 4)));
            assert_eq!(target(&out.code, 4), lo);
        } else {
            assert_eq!(w0 & 0x7F00_0000, 0x3600_0000);
            assert_eq!(target(&out.code, 0), lo);
        }
    }
}

#[test]
fn bcond_and_cbz_relax_beyond_1mib_forward_and_backward() {
    let n = (1 << 20) / 4 + 16;
    let mut a = Assembler::new();
    let back = a.new_label();
    let fwd = a.new_label();
    a.bind(back);
    a.b_cond(Cond::Lt, fwd); // relaxed
    a.cbnz(Size::W, x(7), fwd); // relaxed
    a.cbz(X, x(8), back); // near, not relaxed
    nops(&mut a, n);
    a.b_cond(Cond::Eq, back); // backward, relaxed
    a.cbz(X, x(9), back); // backward, relaxed
    a.bind(fwd);
    a.emit(A64Inst::ret());
    let out = a.finish().unwrap();
    assert_eq!(out.relaxed_branches, 4);
    let f = i64::from(out.label_offset(fwd).unwrap());
    let c = &out.code;
    // b.ge .+8 ; b fwd
    assert_eq!(word(c, 0) & 0xFF00_001F, 0x5400_0000 | Cond::Ge.enc());
    assert_eq!(target(c, 0), 8);
    assert_eq!(target(c, 4), f);
    // cbz w7, .+8 ; b fwd
    assert_eq!(word(c, 8) & 0xFF00_001F, 0x3400_0007);
    assert_eq!(target(c, 8), 16);
    assert_eq!(target(c, 12), f);
    // near cbz x8, back
    assert_eq!(word(c, 16) & 0xFF00_001F, 0xB400_0008);
    assert_eq!(target(c, 16), 0);
    let tail = 20 + 4 * n as u32;
    assert_eq!(word(c, tail) & 0xFF00_001F, 0x5400_0000 | Cond::Ne.enc());
    assert_eq!(target(c, tail), i64::from(tail) + 8);
    assert_eq!(target(c, tail + 4), 0);
    assert_eq!(word(c, tail + 8) & 0xFF00_001F, 0xB500_0009);
    assert_eq!(target(c, tail + 12), 0);
    assert_eq!(f, i64::from(tail + 16));
}

#[test]
fn relaxation_cascades_to_fixed_point() {
    // `tbz` sits exactly at the edge of its range; a `cbz` between it and
    // its target only goes out of range once... it is itself far, and its
    // relaxation pushes the `tbz` target past +32 KiB.
    let mut a = Assembler::new();
    let near = a.new_label();
    let far = a.new_label();
    a.tbz(x(0), 1, near); // offset 0, target nominally at 32764
    a.cbz(X, x(1), far); // offset 4
    nops(&mut a, 8189); // 4 + 4 + 8189*4 = 32764
    a.bind(near);
    nops(&mut a, (1 << 18) + 4);
    a.bind(far);
    a.emit(A64Inst::ret());
    let out = a.finish().unwrap();
    assert_eq!(out.relaxed_branches, 2);
    let n = i64::from(out.label_offset(near).unwrap());
    assert_eq!(n, 32764 + 8, "both relaxations grew the code");
    assert_eq!(target(&out.code, 4), n, "relaxed tbz's b reaches near");
    assert_eq!(target(&out.code, 12), i64::from(out.label_offset(far).unwrap()));
}

#[test]
fn b_out_of_range_is_an_error_not_a_panic() {
    let mut a = Assembler::new();
    let l = a.new_label();
    a.adr(x(0), l);
    nops(&mut a, (1 << 18) + 1);
    a.bind(l);
    match a.finish() {
        Err(AsmError::OutOfRange { what: "adr", .. }) => {}
        other => panic!("expected adr out-of-range error, got {other:?}"),
    }
    let mut a = Assembler::new();
    let l = a.new_label();
    a.b(l);
    assert_eq!(a.finish(), Err(AsmError::UnboundLabel(l)));
}

#[test]
fn literal_pool_placement_alignment_and_dedup() {
    let mut a = Assembler::new();
    a.load_literal(PoolDst::X(x(0)), 0x1122_3344_5566_7788);
    a.load_literal(PoolDst::D(v(1)), 0x4009_21fb_5444_2d18); // pi
    a.load_literal(PoolDst::Q(v(2)), 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100);
    a.load_literal(PoolDst::W(x(3)), 0xcafe_f00d);
    a.load_literal(PoolDst::S(v(4)), 0x3f80_0000);
    a.load_literal(PoolDst::X(x(5)), 0x1122_3344_5566_7788); // dedup with #0
    a.emit(A64Inst::ret());
    let out = a.finish().unwrap();
    assert_eq!(out.align, 16);
    assert_eq!(out.pool_islands, 1);
    let c = &out.code;
    let lit = |i: u32, len: usize| -> Vec<u8> {
        let t = target(c, 4 * i) as usize;
        c[t..t + len].to_vec()
    };
    assert_eq!(lit(0, 8), 0x1122_3344_5566_7788u64.to_le_bytes());
    assert_eq!(lit(1, 8), 0x4009_21fb_5444_2d18u64.to_le_bytes());
    assert_eq!(lit(2, 16), 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100u128.to_le_bytes());
    assert_eq!(lit(3, 4), 0xcafe_f00du32.to_le_bytes());
    assert_eq!(lit(4, 4), 0x3f80_0000u32.to_le_bytes());
    assert_eq!(target(c, 0), target(c, 20), "identical constants share an entry");
    assert_eq!(target(c, 8) % 16, 0, "q literal is 16-byte aligned");
    assert_eq!(target(c, 0) % 8, 0, "x literal is 8-byte aligned");
    // Pool after the `ret` (code is 7 words), entries 16+8+8+4+4 = 40 bytes.
    assert!(target(c, 8) >= 28);
    assert_eq!(c.len(), 32 + 40);
    // Load opcodes: ldr x / ldr d / ldr q / ldr w / ldr s.
    assert_eq!(word(c, 0) >> 24, 0x58);
    assert_eq!(word(c, 4) >> 24, 0x5C);
    assert_eq!(word(c, 8) >> 24, 0x9C);
    assert_eq!(word(c, 12) >> 24, 0x18);
    assert_eq!(word(c, 16) >> 24, 0x1C);
}

#[test]
fn pool_island_after_terminator_and_forced_island() {
    // Soft: island placed right after the first `ret` past the threshold.
    let mut a = Assembler::new();
    a.load_literal(PoolDst::X(x(0)), 0xabcd);
    nops(&mut a, (POOL_SOFT_DISTANCE / 4) as usize);
    let ret_at = a.nominal_offset();
    a.emit(A64Inst::ret());
    a.load_literal(PoolDst::X(x(1)), 0x1234); // goes into the final pool
    a.emit(A64Inst::ret());
    let out = a.finish().unwrap();
    assert_eq!(out.pool_islands, 2);
    assert_eq!(target(&out.code, 0), i64::from(ret_at + 4), "island directly after ret");
    assert_eq!(word(&out.code, ret_at), encode(&A64Inst::ret()));

    // Hard: no terminator, island is jumped over with `b`.
    let mut a = Assembler::new();
    a.load_literal(PoolDst::X(x(0)), 0x5555);
    nops(&mut a, (POOL_HARD_DISTANCE / 4) as usize);
    a.emit(A64Inst::ret());
    let out = a.finish().unwrap();
    let t = target(&out.code, 0) as u32;
    assert!(t < POOL_HARD_DISTANCE + 32);
    assert_eq!(&out.code[t as usize..t as usize + 8], &0x5555u64.to_le_bytes());
    // The word before the (8-aligned) pool start is a `b` over it.
    let b_at = (t - 4) & !3;
    let b_at = if is_b(word(&out.code, b_at)) { b_at } else { b_at - 4 };
    assert!(is_b(word(&out.code, b_at)), "island must be guarded by b");
    assert_eq!(target(&out.code, b_at), i64::from(t + 8));
}

#[test]
fn literals_stay_in_range_in_huge_functions_with_relaxed_branches() {
    // ~2 MiB function: a literal load every 32 KiB and conditional branches
    // to the end (the distant ones relaxed). Every load must reach its value.
    let mut a = Assembler::new();
    let end = a.new_label();
    let mut expect = Vec::new();
    for k in 0..64u64 {
        expect.push((a.nominal_offset(), 0x1000 + k));
        a.load_literal(PoolDst::X(x(0)), u128::from(0x1000 + k));
        for _ in 0..2048 {
            a.b_cond(Cond::Eq, end);
            a.emit(A64Inst::Nop);
            a.emit(A64Inst::Nop);
            a.emit(A64Inst::Nop);
        }
    }
    a.bind(end);
    a.emit(A64Inst::ret());
    let out = a.finish().expect("all literal loads in range");
    assert!(out.code.len() > 2 << 20);
    assert!(out.relaxed_branches > 10_000);
    assert!(out.pool_islands >= 2);
    // Find each ldr-literal and check its value (offsets shifted by relaxation).
    let mut found = 0;
    let mut off = 0u32;
    while (off as usize) < out.code.len() {
        let w = word(&out.code, off);
        if w & 0xFF00_0000 == 0x5800_0000 {
            let t = target(&out.code, off) as usize;
            let val = u64::from_le_bytes(out.code[t..t + 8].try_into().unwrap());
            assert_eq!(val, expect[found].1);
            found += 1;
        }
        off += 4;
        // Skip over pool data quickly: pools contain small values which do
        // not decode as `ldr x` literals (top byte 0x00).
    }
    assert_eq!(found, expect.len());
}

#[test]
fn jump_table_entries_are_relative_to_table() {
    let mut a = Assembler::new();
    let cases: Vec<Label> = (0..4).map(|_| a.new_label()).collect();
    a.jump_table(x(0), Gpr::IP0, Gpr::IP1, &cases);
    for (i, &l) in cases.iter().enumerate() {
        a.bind(l);
        a.emit(A64Inst::MovWide { op: MovWideOp::Movz, size: X, rd: x(0), imm16: i as u16 * 10, shift: 0 });
        a.emit(A64Inst::ret());
    }
    let out = a.finish().unwrap();
    let c = &out.code;
    let table = target(c, 0) as u32; // adr x16, table
    assert_eq!(table, 16);
    assert_eq!(word(c, 4), encode(&A64Inst::LoadStore {
        op: LdStOp::Ldrsw,
        rt: Gpr::IP1,
        rn: Gpr::IP0,
        mode: AddrMode::Reg { rm: x(0), extend: RegExtend::Lsl, shifted: true },
    }));
    assert_eq!(word(c, 12), encode(&A64Inst::Br { rn: Gpr::IP0 }));
    for (i, &l) in cases.iter().enumerate() {
        let e = word(c, table + 4 * i as u32) as i32;
        assert_eq!(i64::from(table) + i64::from(e), i64::from(out.label_offset(l).unwrap()));
    }
    assert!(out.relocs.is_empty(), "jump tables need no relocations");
}

#[test]
fn external_relocations_track_relaxed_offsets() {
    let mut a = Assembler::new();
    let far = a.new_label();
    a.tbz(x(0), 0, far); // relaxed -> +4 bytes before the relocs
    a.bl_sym(SymRef(7), 0);
    a.sym_addr(x(1), SymRef(8), 16, SymAccess::Direct);
    a.sym_addr(x(2), SymRef(9), 0, SymAccess::Got);
    a.ldst_pageoff(LdStOp::LdrW, x(3), x(1), SymRef(8), 0);
    a.ldst_fp_pageoff(true, FpMemSize::Q, v(0), x(1), SymRef(8), 0);
    a.tlv_addr(SymRef(10));
    nops(&mut a, 9000);
    a.bind(far);
    a.b_sym(SymRef(11), 0);
    a.align(8);
    a.emit_abs64(SymRef(12), 4);
    let out = a.finish().unwrap();
    assert_eq!(out.relaxed_branches, 1);
    let kinds: Vec<(u32, RelocKind, u32, i64)> = out.relocs.iter().map(|r| (r.offset, r.kind, r.symbol.0, r.addend)).collect();
    let tail = 8 + 4 * 11 + 9000 * 4;
    let abs_at = (tail + 4 + 7) & !7;
    assert_eq!(
        kinds,
        vec![
            (8, RelocKind::Call26, 7, 0),
            (12, RelocKind::Page21, 8, 16),
            (16, RelocKind::PageOff12, 8, 16),
            (20, RelocKind::GotLoadPage21, 9, 0),
            (24, RelocKind::GotLoadPageOff12, 9, 0),
            (28, RelocKind::PageOff12LdSt4, 8, 0),
            (32, RelocKind::PageOff12LdSt16, 8, 0),
            (36, RelocKind::TlvpLoadPage21, 10, 0),
            (40, RelocKind::TlvpLoadPageOff12, 10, 0),
            (tail, RelocKind::Branch26, 11, 0),
            (abs_at, RelocKind::Abs64, 12, 4),
        ]
    );
    // Relocated fields are zero; opcodes are right.
    assert_eq!(word(&out.code, 8), 0x9400_0000);
    assert_eq!(word(&out.code, tail), 0x1400_0000);
    assert_eq!(word(&out.code, 12), 0x9000_0001); // adrp x1, 0
    assert_eq!(word(&out.code, 16), 0x9100_0021); // add x1, x1, #0
    assert_eq!(word(&out.code, 48), encode(&A64Inst::Blr { rn: x(8) }));
    // wz_obj mapping.
    let obj = out.obj_relocs();
    assert_eq!(obj[0].kind, wz_obj::RelocKind::Arm64Call26);
    assert_eq!(obj[1].kind, wz_obj::RelocKind::Arm64Page21);
    assert_eq!(obj[5].kind, wz_obj::RelocKind::Arm64PageOff12LdSt4);
    assert_eq!(obj[7].kind, wz_obj::RelocKind::Arm64TlvpLoadPage21);
    assert_eq!(obj[9].kind, wz_obj::RelocKind::Arm64Branch26);
    assert_eq!(obj[10].kind, wz_obj::RelocKind::Abs64);
    assert_eq!(obj[10].symbol, wz_obj::ObjSymbolId(12));
}

#[test]
fn reloc_kind_mapping_is_one_to_one() {
    use RelocKind::*;
    let all = [
        Branch26, Call26, Page21, PageOff12, PageOff12LdSt1, PageOff12LdSt2, PageOff12LdSt4, PageOff12LdSt8,
        PageOff12LdSt16, GotLoadPage21, GotLoadPageOff12, TlvpLoadPage21, TlvpLoadPageOff12, Abs64,
    ];
    let mapped: std::collections::BTreeSet<_> = all.iter().map(|k| format!("{:?}", k.to_obj())).collect();
    assert_eq!(mapped.len(), all.len());
    for k in all {
        assert!(k.to_obj().is_supported_on(wz_target::ObjectFormat::MachO, wz_target::Arch::AArch64), "{k:?}");
    }
}

fn program() -> Assembler {
    let mut a = Assembler::new();
    let l: Vec<Label> = (0..8).map(|_| a.new_label()).collect();
    for i in 0..8 {
        a.load_literal(PoolDst::X(x(i as u8)), 0x1_0000_0000 * i as u128 + 7);
        a.b_cond(Cond::from_bits(i as u8), l[(i + 3) % 8]);
        a.tbz(x(i as u8), i as u8, l[(i * 5) % 8]);
        nops(&mut a, 3000 * i);
        a.bind(l[i]);
    }
    a.jump_table(x(0), Gpr::IP0, Gpr::IP1, &l);
    a.bl_sym(SymRef(1), 0);
    a.emit(A64Inst::ret());
    a
}

#[test]
fn output_is_deterministic() {
    let a = program().finish().unwrap();
    let b = program().finish().unwrap();
    assert_eq!(a, b);
    assert!(a.relaxed_branches > 0);
}
