//! Exhaustive logical-immediate (bitmask) encoder/decoder round-trip.

use std::collections::BTreeSet;

use wz_arm64::enc::*;

/// Brute-force reference: is `v` (as a `width`-bit value) a replicated
/// element with a single cyclic run of ones, not all-zero/all-ones?
fn reference_valid(v: u64, width: u32) -> bool {
    let all = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    let v = v & all;
    if v == 0 || v == all {
        return false;
    }
    let mut e = 2;
    while e <= width {
        let emask = if e == 64 { u64::MAX } else { (1u64 << e) - 1 };
        let elt = v & emask;
        let mut rep = 0u64;
        let mut i = 0;
        while i < width {
            rep |= elt << i;
            i += e;
        }
        if rep & all == v {
            // Single cyclic run: some rotation is a contiguous low run.
            for r in 0..e {
                let rot = if r == 0 { elt } else { ((elt >> r) | (elt << (e - r))) & emask };
                if rot & (rot + 1) == 0 {
                    return true;
                }
            }
            return false;
        }
        e *= 2;
    }
    false
}

fn check_size(size: Size, expected: usize) {
    let mut values = BTreeSet::new();
    let ns: &[u8] = if size == Size::X { &[0, 1] } else { &[0] };
    for &n in ns {
        for immr in 0..64u8 {
            for imms in 0..64u8 {
                if let Some(v) = decode_bitmask(n, immr, imms, size) {
                    // Every decodable value re-encodes and decodes back.
                    let (n2, r2, s2) = encode_bitmask(v, size).expect("decoded value must encode");
                    assert_eq!(decode_bitmask(n2, r2, s2, size), Some(v));
                    values.insert(v);
                }
            }
        }
    }
    assert_eq!(values.len(), expected, "distinct {size:?} bitmask immediates");
    for &v in &values {
        assert!(reference_valid(v, size.bits()), "{v:#x} decoded but reference says invalid");
        let imm = BitmaskImm::new(v, size).unwrap();
        assert_eq!(imm.value(size), v);
        // Canonical: immr < element size, so encode is a bijection on values.
        let (n, immr, imms) = encode_bitmask(v, size).unwrap();
        let esize = if n == 1 { 64 } else { 1u32 << (7 - ((!imms) & 0x3f).leading_zeros()) };
        assert!(u32::from(immr) < esize, "{v:#x}: non-canonical immr {immr} for esize {esize}");
    }
}

#[test]
fn all_64bit_bitmask_immediates_round_trip() {
    check_size(Size::X, 5334);
}

#[test]
fn all_32bit_bitmask_immediates_round_trip() {
    check_size(Size::W, 1302);
}

#[test]
fn encoder_agrees_with_reference_on_samples() {
    // Deterministic xorshift sampling plus structured values.
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut samples = vec![0, u64::MAX, 1, 2, 3, 0x8000_0000_0000_0000, 0xffff_ffff, 0x1_0000_0001, 0x5555_5555_5555_5554];
    for _ in 0..200_000 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        samples.push(s);
        // Runs and replicated runs.
        let len = (s % 63 + 1) as u32;
        let rot = ((s >> 8) % 64) as u32;
        samples.push(((1u64 << len) - 1).rotate_right(rot));
    }
    for v in samples {
        assert_eq!(encode_bitmask(v, Size::X).is_some(), reference_valid(v, 64), "x {v:#x}");
        let w = v & 0xffff_ffff;
        assert_eq!(encode_bitmask(w, Size::W).is_some(), reference_valid(w, 32), "w {w:#x}");
    }
    // Upper bits set are never valid for W.
    assert!(encode_bitmask(0x1_0000_00ff, Size::W).is_none());
}
