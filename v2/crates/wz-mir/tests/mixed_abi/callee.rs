#![crate_type = "rlib"]
#![feature(rust_preserve_none_cc, rust_tail_cc, rust_cold_cc, explicit_tail_calls)]
#![allow(incomplete_features, improper_ctypes_definitions, clippy::too_many_arguments)]

use std::hint::black_box;

pub fn mix(values: &[u64]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &v| (hash ^ v).wrapping_mul(0x0100_0000_01b3).rotate_left(23))
}

pub fn halves(v: u128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

pub type Five = [u64; 5];
pub type PnStep = extern "rust-preserve-none" fn(&Steps, u64, u64, u64, u64, u64, u64, u64) -> u64;
pub type TlStep = extern "tail" fn(&TailSteps, u64, u64, u64) -> u64;
pub struct Steps(pub [PnStep; 2]);
pub struct TailSteps(pub [TlStep; 2]);

#[inline(never)]
pub extern "rust-preserve-none" fn pn_ten(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64) -> u64 {
    mix(&[a0, a1, a2, a3, a4, a5, a6, a7, a8, a9])
}

#[inline(never)]
pub extern "rust-preserve-none" fn pn_narrow(a: u8, b: bool, c: i8, d: i16, e: u16, f: i32, g: char) -> u64 {
    mix(&[a.into(), b.into(), c as u64, d as u64, e.into(), f as u64, u32::from(g).into()])
}

#[inline(never)]
pub extern "rust-preserve-none" fn pn_wide(a: u64, b: u128, c: u8, d: i128, e: bool) -> u128 {
    let [b0, b1] = halves(b);
    let [d0, d1] = halves(d as u128);
    u128::from(mix(&[a, b0, b1, c.into(), d0, d1, e.into()])) << 64 | u128::from(a)
}

#[inline(never)]
pub extern "rust-preserve-none" fn pn_floats(f0: f64, f1: f64, f2: f64, f3: f64, f4: f64, f5: f64, f6: f64, f7: f64, f8: f64, f9: f64, f10: f64, i: u64, s: f32) -> f64 {
    let ordered = [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10];
    ordered.iter().fold(i as f64, |sum, f| sum * 3.0 + f) + f64::from(s)
}

#[inline(never)]
pub extern "rust-preserve-none" fn pn_five(a: u64, b: u64) -> Five {
    [a, b, a ^ b, a.wrapping_add(b), a.wrapping_mul(b)]
}

#[inline(never)]
pub extern "rust-preserve-none" fn pn_big_frame(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64) -> u64 {
    let mut frame = [a3; 6000];
    black_box(&mut frame);
    frame[5999] = frame[0] ^ a9;
    black_box(&mut frame);
    mix(&[a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, frame[5999]])
}

#[inline(never)]
pub extern "rust-preserve-none" fn pn_call_back(f: extern "rust-preserve-none" fn(u64, u64) -> u64, a: u64, b: u64) -> u64 {
    let live = black_box([a, b, a ^ b, a & b, a | b, !a, !b, a << 1, b << 1, a >> 1, b >> 1]);
    let [l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10] = live;
    let back = f(b, a);
    mix(&[back, l0, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10])
}

pub extern "rust-preserve-none" fn pn_step_here(steps: &Steps, n: u64, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    if n == 0 {
        return mix(&[a, b, c, d, e, f]);
    }
    let next = steps.0[(n % 3 == 0) as usize];
    become next(steps, n - 1, b, c, d, e, f, a.wrapping_add(n))
}

pub extern "rust-preserve-none" fn pn_direct_chain(n: u64, a: u64, b: u64) -> u64 {
    if n == 0 { a } else { become pn_direct_chain(n - 1, b, a.wrapping_add(n)) }
}

#[inline(never)]
pub extern "tail" fn tl_six(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64) -> u64 {
    mix(&[a0, a1, a2, a3, a4, a5])
}

#[inline(never)]
pub extern "tail" fn tl_narrow(a: u8, b: bool, c: i16, d: f32, e: f64) -> f64 {
    f64::from(a) + f64::from(u8::from(b)) * 256.0 + f64::from(c) + f64::from(d) * e
}

#[inline(never)]
pub extern "tail" fn tl_wide(a: u64, b: u128, c: u64) -> u64 {
    let [b0, b1] = halves(b);
    mix(&[a, b0, b1, c])
}

#[inline(never)]
pub extern "tail" fn tl_throw(a: u64, b: u64) -> u64 {
    if black_box(a) > b { std::panic::resume_unwind(Box::new(a - b)) }
    a
}

pub extern "tail" fn tl_step_here(steps: &TailSteps, n: u64, a: u64, b: u64) -> u64 {
    if n == 0 {
        return mix(&[a, b]);
    }
    let next = steps.0[(n % 3 == 0) as usize];
    become next(steps, n - 1, b, a.wrapping_add(n))
}

#[inline(never)]
pub extern "C" fn c_wide(a: u64, b: u128, c: u64, d: u128, e: u128, f: u64) -> u64 {
    let ([b0, b1], [d0, d1], [e0, e1]) = (halves(b), halves(d), halves(e));
    mix(&[a, b0, b1, c, d0, d1, e0, e1, f])
}

#[inline(never)]
pub fn rust_wide(a: u64, b: u128, c: u64, d: u128) -> u64 {
    let ([b0, b1], [d0, d1]) = (halves(b), halves(d));
    mix(&[a, b0, b1, c, d0, d1])
}

#[inline(never)]
pub extern "rust-cold" fn cold_scale(xs: &mut [f64; 8], by: &[f64; 8]) {
    for (x, b) in xs.iter_mut().zip(by) {
        *x = *x * b + 1.5;
    }
}

#[cfg(target_arch = "aarch64")]
pub mod past_the_registers {
    use super::*;

    #[inline(never)]
    pub extern "rust-preserve-none" fn pn_26(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64, a15: u64, a16: u64, a17: u64, a18: u64, a19: u64, a20: u64, a21: u64, a22: u64, a23: u64, a24: u64, a25: u64) -> u64 {
        mix(&[a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25])
    }

    #[inline(never)]
    pub extern "rust-preserve-none" fn pn_split(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64, a15: u64, a16: u64, a17: u64, a18: u64, a19: u64, a20: u64, a21: u64, a22: u64, w: u128, b: u8, t: bool, w2: u128) -> u64 {
        let ([w0, w1], [w2, w3]) = (halves(w), halves(w2));
        mix(&[a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, w0, w1, b.into(), t.into(), w2, w3])
    }

    #[inline(never)]
    pub extern "rust-preserve-none" fn pn_26_big_frame(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64, a15: u64, a16: u64, a17: u64, a18: u64, a19: u64, a20: u64, a21: u64, a22: u64, a23: u64, a24: u64, a25: u64) -> u64 {
        let mut frame = [a3; 6000];
        black_box(&mut frame);
        frame[5999] = frame[0] ^ a25;
        black_box(&mut frame);
        mix(&[a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, frame[5999]])
    }

    pub type Step24 = extern "rust-preserve-none" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;

    #[inline(never)]
    pub extern "rust-preserve-none" fn pn_jump_24(next: u64, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64, a15: u64, a16: u64, a17: u64, a18: u64, a19: u64, a20: u64, a21: u64, a22: u64) -> u64 {
        let next: Step24 = unsafe { std::mem::transmute(next as usize) };
        become next(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, 7)
    }

    #[inline(never)]
    pub extern "rust-preserve-none" fn pn_land_24(b0: u64, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64, a10: u64, a11: u64, a12: u64, a13: u64, a14: u64, a15: u64, a16: u64, a17: u64, a18: u64, a19: u64, a20: u64, a21: u64, a22: u64) -> u64 {
        mix(&[b0, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22])
    }
}

#[cfg(target_arch = "x86_64")]
pub mod past_the_registers {
    use super::*;

    #[inline(never)]
    pub extern "tail" fn tl_ten(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64) -> u64 {
        mix(&[a0, a1, a2, a3, a4, a5, a6, a7, a8, a9])
    }

    #[inline(never)]
    pub extern "tail" fn tl_stack_wide(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, w: u128, b: u8) -> u64 {
        let [w0, w1] = halves(w);
        mix(&[a0, a1, a2, a3, a4, w0, w1, b.into()])
    }
}
