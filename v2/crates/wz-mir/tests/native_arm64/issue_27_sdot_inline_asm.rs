use std::arch::{aarch64::*, asm};

#[target_feature(enable = "dotprod")]
unsafe fn sdot_4s(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    acc
}

#[target_feature(enable = "dotprod")]
unsafe fn sdot_2s(mut acc: int32x2_t, a: int8x8_t, b: int8x8_t) -> int32x2_t {
    asm!(
        "sdot {acc:v}.2s, {a:v}.8b, {b:v}.8b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    acc
}

#[target_feature(enable = "dotprod")]
unsafe fn udot_4s(mut acc: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    asm!(
        "udot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    acc
}

#[target_feature(enable = "dotprod")]
unsafe fn udot_2s(mut acc: uint32x2_t, a: uint8x8_t, b: uint8x8_t) -> uint32x2_t {
    asm!(
        "udot {acc:v}.2s, {a:v}.8b, {b:v}.8b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    acc
}

fn main() {
    unsafe {
        let s4_pos = vaddvq_s32(sdot_4s(vdupq_n_s32(0), vdupq_n_s8(2), vdupq_n_s8(3)));
        assert_eq!(s4_pos, 96);

        let s4_neg = vaddvq_s32(sdot_4s(vdupq_n_s32(10), vdupq_n_s8(-4), vdupq_n_s8(5)));
        assert_eq!(s4_neg, 40 - 320);

        let s2 = vaddv_s32(sdot_2s(vdup_n_s32(7), vdup_n_s8(-3), vdup_n_s8(4)));
        assert_eq!(s2, 14 - 96);

        let u4 = vaddvq_u32(udot_4s(vdupq_n_u32(1), vdupq_n_u8(200), vdupq_n_u8(2)));
        assert_eq!(u4, 4 + 16 * 400);

        let u2 = vaddv_u32(udot_2s(vdup_n_u32(3), vdup_n_u8(250), vdup_n_u8(3)));
        assert_eq!(u2, 6 + 8 * 750);

        println!("issue27 sdot ok {} {} {} {} {}", s4_pos, s4_neg, s2, u4, u2);
    }
}
