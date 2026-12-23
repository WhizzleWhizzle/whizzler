//! `materialize_imm64` round-trip through a tiny interpreter model, plus
//! FP imm8 helpers.

use wz_arm64::enc::*;

/// Interprets movz/movn/movk/orr-imm on a single register.
fn run(seq: &[A64Inst], size: Size) -> u64 {
    let mut reg: u64 = 0xdead_beef_dead_beef; // garbage: first inst must define it
    for (i, inst) in seq.iter().enumerate() {
        match *inst {
            A64Inst::MovWide { op, size: s, imm16, shift, .. } => {
                assert_eq!(s, size);
                let v = u64::from(imm16) << shift;
                reg = match op {
                    MovWideOp::Movz => {
                        assert_eq!(i, 0, "movz must come first");
                        v
                    }
                    MovWideOp::Movn => {
                        assert_eq!(i, 0, "movn must come first");
                        !v
                    }
                    MovWideOp::Movk => (reg & !(0xffffu64 << shift)) | v,
                };
            }
            A64Inst::LogicalImm { op: LogicImmOp::Orr, size: s, rn, imm, .. } => {
                assert_eq!(s, size);
                assert!(rn.is_zr());
                assert_eq!(i, 0);
                reg = imm.value(size);
            }
            other => panic!("unexpected instruction {other:?}"),
        }
        if size == Size::W {
            reg &= 0xffff_ffff;
        }
        // Must also be encodable.
        try_encode(inst).expect("materialized instruction must encode");
    }
    reg
}

/// Reference minimal length using only movz/movn/movk counting.
fn movzn_len(v: u64, halves: u32) -> usize {
    let z = (0..halves).filter(|&i| (v >> (16 * i)) as u16 != 0).count().max(1);
    let o = (0..halves).filter(|&i| (v >> (16 * i)) as u16 != 0xffff).count().max(1);
    z.min(o)
}

fn check(v: u64, size: Size) {
    let rd = x(9);
    let seq = materialize_imm64(rd, v, size);
    let want = if size == Size::W { v & 0xffff_ffff } else { v };
    assert_eq!(run(&seq, size), want, "{v:#x} {size:?}: {:?}", &*seq);
    assert!(!seq.is_empty() && seq.len() <= 4);
    let halves = if size == Size::W { 2 } else { 4 };
    assert!(seq.len() <= movzn_len(want, halves), "{v:#x}: not minimal vs movz/movn");
    if BitmaskImm::new(want, size).is_some() {
        assert_eq!(seq.len(), 1, "{v:#x}: bitmask immediate should be one instruction");
    }
}

#[test]
fn edge_values() {
    let edges = [
        0u64,
        1,
        0xffff,
        0x1_0000,
        0xffff_ffff,
        0x1_0000_0000,
        u64::MAX,
        u64::MAX - 1,
        0x8000_0000_0000_0000,
        0x7fff_ffff_ffff_ffff,
        0xffff_0000_0000_0000,
        0x0000_ffff_0000_0000,
        0x1234_5678_9abc_def0,
        0xffff_ffff_ffff_0000,
        0xffff_1234_ffff_ffff,
        0x5555_5555_5555_5555,
        0x5555_5555_1234_5555,
        0x00ff_00ff_00ff_00ff,
        0x0f0f_0f0f_0f0f_0f0f,
        0xdead_0000_beef_0000,
        0x0000_0000_8000_0000,
        0xffff_ffff_8000_0000,
    ];
    for &v in &edges {
        check(v, Size::X);
        check(v, Size::W);
    }
    // Spot-check exact shapes.
    assert_eq!(materialize_imm64(x(0), 0, Size::X).len(), 1);
    assert_eq!(materialize_imm64(x(0), u64::MAX, Size::X).len(), 1);
    assert_eq!(materialize_imm64(x(0), 0x1234_5678_9abc_def0, Size::X).len(), 4);
    assert_eq!(materialize_imm64(x(0), 0xffff_1234_ffff_ffff, Size::X).len(), 1); // movn
    // orr #bitmask + movk
    assert_eq!(materialize_imm64(x(0), 0x5555_5555_1234_5555, Size::X).len(), 2);
}

#[test]
fn random_values() {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    for i in 0..100_000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        // Mix in sparse/dense halfword patterns.
        let v = match i % 4 {
            0 => s,
            1 => s & 0xffff_0000_ffff_0000,
            2 => s | 0xffff_ffff_0000_0000,
            _ => (s & 0xffff) << (16 * ((s >> 20) % 4)),
        };
        check(v, Size::X);
        check(v, Size::W);
    }
}

#[test]
fn fp_imm8_round_trip() {
    let mut count = 0;
    for imm in 0..=255u8 {
        let f = fp_imm8_to_f64(imm);
        assert_eq!(fp_imm8_from_f64(f), Some(imm), "imm8 {imm:#x} -> {f}");
        if f.abs() <= 31.0 && (f as f32) as f64 == f {
            assert_eq!(fp_imm8_from_f32(f as f32), Some(imm));
        }
        count += 1;
    }
    assert_eq!(count, 256);
    for bad in [0.0, -0.0, 0.1, 32.0, 0.0625 * 0.5, f64::NAN, f64::INFINITY, 1.0 + 1.0 / 32.0] {
        assert_eq!(fp_imm8_from_f64(bad), None, "{bad} should not be encodable");
    }
    assert_eq!(fp_imm8_from_f64(1.0), Some(0x70));
    assert_eq!(fp_imm8_from_f64(-2.0), Some(0x80));
    assert_eq!(fp_imm8_from_f64(0.125), Some(0x40));
    assert_eq!(fp_imm8_from_f64(31.0), Some(0x3f));
}
