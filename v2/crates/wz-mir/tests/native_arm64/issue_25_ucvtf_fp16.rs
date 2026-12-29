use std::arch::{aarch64::*, asm};

#[target_feature(enable = "fp16")]
unsafe fn u16_to_f16(mut v: uint16x8_t) -> uint16x8_t {
    unsafe {
        asm!("ucvtf {v:v}.8h, {v:v}.8h", v = inout(vreg) v, options(pure, nomem, nostack));
    }
    v
}

#[target_feature(enable = "fp16")]
unsafe fn u16_to_f16_4h(mut v: uint16x4_t) -> uint16x4_t {
    unsafe {
        asm!("ucvtf {v:v}.4h, {v:v}.4h", v = inout(vreg) v, options(pure, nomem, nostack));
    }
    v
}

fn main() {
    let mut out8 = [0u16; 8];
    unsafe { vst1q_u16(out8.as_mut_ptr(), u16_to_f16(vdupq_n_u16(1))) };
    assert_eq!(out8, [0x3c00; 8]); // 1.0 as f16

    let mut out4 = [0u16; 4];
    unsafe { vst1_u16(out4.as_mut_ptr(), u16_to_f16_4h(vdup_n_u16(2))) };
    assert_eq!(out4, [0x4000; 4]); // 2.0 as f16

    println!("issue25 ok");
}
