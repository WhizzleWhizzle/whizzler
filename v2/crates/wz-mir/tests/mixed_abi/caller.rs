#![feature(rust_preserve_none_cc, rust_tail_cc, explicit_tail_calls)]
#![allow(incomplete_features, clippy::too_many_arguments)]

use mixed_abi_callee::past_the_registers::*;
use mixed_abi_callee::*;
use std::hint::black_box;

extern "rust-preserve-none" fn swap_back(a: u64, b: u64) -> u64 {
    mix(&[b, a])
}

extern "rust-preserve-none" fn pn_step_there(steps: &Steps, n: u64, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    if n == 0 {
        return mix(&[a, b, c, d, e, f]);
    }
    let next = steps.0[(n % 3 == 0) as usize];
    become next(steps, n - 1, b, c, d, e, f, a.wrapping_add(n))
}

extern "tail" fn tl_step_there(steps: &TailSteps, n: u64, a: u64, b: u64) -> u64 {
    if n == 0 {
        return mix(&[a, b]);
    }
    let next = steps.0[(n % 3 == 0) as usize];
    become next(steps, n - 1, b, a.wrapping_add(n))
}

#[cfg(target_arch = "x86_64")]
extern "tail" fn tl_step8_there(steps: &TailSteps8, n: u64, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
    if n == 0 {
        return mix(&[a, b, c, d, e, f]);
    }
    let next = steps.0[(n % 3 == 0) as usize];
    become next(steps, n - 1, b, c, d, e, f, a.wrapping_add(n))
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
extern "tail" fn tl_become_seven(a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> u64 {
    become tl_seven(a1, a2, a3, a4, a6, a5, a0)
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
extern "tail" fn tl_become_struct(v: Three, n: u64) -> u64 {
    become tl_struct(Three([v.0[2], v.0[0], n]), v.0[1])
}

fn values() -> [u64; 26] {
    black_box(std::array::from_fn(|i| 0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(i as u64 + 1)))
}

fn wide(lo: u64, hi: u64) -> u128 {
    u128::from(hi) << 64 | u128::from(lo)
}

#[inline(never)]
fn preserve_none() {
    let v = values();
    let kept: [f64; 12] = black_box(std::array::from_fn(|i| i as f64 + 0.25));
    assert_eq!(pn_ten(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]), mix(&v[..10]));
    assert_eq!(pn_big_frame(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]), mix(&[v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[3] ^ v[9]]));

    let (a, b, c, d, e, f) = (v[0] as u8, v[1] & 1 != 0, v[2] as i8, v[3] as i16, v[4] as u16, v[5] as i32);
    let narrow = [a.into(), b.into(), c as u64, d as u64, e.into(), f as u64, 'x' as u64];
    assert_eq!(pn_narrow(a, b, c, d, e, f, black_box('x')), mix(&narrow));

    let got = pn_wide(v[0], wide(v[1], v[2]), v[3] as u8, wide(v[4], v[5]) as i128, v[6] & 1 != 0);
    let expected = mix(&[v[0], v[1], v[2], u64::from(v[3] as u8), v[4], v[5], v[6] & 1]);
    assert_eq!(got, wide(v[0], expected));

    let fs: [f64; 11] = black_box(std::array::from_fn(|i| i as f64 * 1.5 - 3.0));
    let sum = fs.iter().fold(9.0, |sum, f| sum * 3.0 + f) + 0.5;
    assert_eq!(pn_floats(fs[0], fs[1], fs[2], fs[3], fs[4], fs[5], fs[6], fs[7], fs[8], fs[9], fs[10], black_box(9), black_box(0.5)), sum);

    let (a, b) = (v[7], v[8]);
    assert_eq!(pn_five(a, b), [a, b, a ^ b, a.wrapping_add(b), a.wrapping_mul(b)]);

    let live = [a, b, a ^ b, a & b, a | b, !a, !b, a << 1, b << 1, a >> 1, b >> 1];
    let mut all = vec![mix(&[a, b])];
    all.extend(live);
    assert_eq!(pn_call_back(swap_back, a, b), mix(&all));
    assert_eq!(kept.iter().sum::<f64>(), 69.0);
    assert_eq!(v, values());
}

#[inline(never)]
fn tail() {
    let v = values();
    let kept = black_box([v[20], v[21], v[22]]);
    for _ in 0..200_000 {
        assert_eq!(tl_six(v[0], v[1], v[2], v[3], v[4], v[5]), mix(&v[..6]));
    }
    let got = tl_narrow(black_box(200), black_box(true), black_box(-300), black_box(1.5), black_box(2.0));
    assert_eq!(got, 159.0);
    assert_eq!(tl_wide(v[0], wide(v[1], v[2]), v[3]), mix(&v[..4]));
    let thrown = std::panic::catch_unwind(|| tl_throw(black_box(9), black_box(2))).unwrap_err();
    assert_eq!(*thrown.downcast::<u64>().unwrap(), 7);
    assert_eq!(tl_throw(black_box(1), black_box(2)), 1);
    assert_eq!(kept, [v[20], v[21], v[22]]);
}

#[inline(never)]
fn chains() {
    let pairs = [[pn_step_here as PnStep, pn_step_there], [pn_step_there, pn_step_here]];
    let expected = {
        let mut s = [1u64, 2, 3, 4, 5, 6];
        for n in (1..=300_000u64).rev() {
            s.rotate_left(1);
            s[5] = s[5].wrapping_add(n);
        }
        mix(&s)
    };
    for pair in pairs {
        let steps = black_box(Steps(pair));
        assert_eq!(steps.0[0](&steps, 300_000, 1, 2, 3, 4, 5, 6), expected);
    }
    let expected = {
        let (mut a, mut b) = (1u64, 2u64);
        for n in (1..=300_000u64).rev() {
            (a, b) = (b, a.wrapping_add(n));
        }
        (mix(&[a, b]), a)
    };
    assert_eq!(pn_direct_chain(300_000, 1, 2), expected.1);
    for pair in [[tl_step_here as TlStep, tl_step_there], [tl_step_there, tl_step_here]] {
        let steps = black_box(TailSteps(pair));
        assert_eq!(steps.0[0](&steps, 300_000, 1, 2), expected.0);
    }
}

#[inline(never)]
fn ordinary() {
    let v = values();
    let got = c_wide(v[0], wide(v[1], v[2]), v[3], wide(v[4], v[5]), wide(v[6], v[7]), v[8]);
    assert_eq!(got, mix(&v[..9]));
    assert_eq!(rust_wide(v[0], wide(v[1], v[2]), v[3], wide(v[4], v[5])), mix(&v[..6]));

    let got = c_words(v[0], v[1], v[2], v[3], v[4], v[5], v[6], Words(v[7], v[8]), v[9], Twelve(v[10], v[11] as u32), v[12] as u8);
    let mut all = v[..11].to_vec();
    all.extend([u64::from(v[11] as u32), u64::from(v[12] as u8)]);
    assert_eq!(got, mix(&all));
    let fs: [f64; 15] = black_box(std::array::from_fn(|i| i as f64 * 1.5 - 3.0));
    let singles = Singles(fs[10] as f32, fs[11] as f32, fs[12] as f32);
    let got = c_doubles(fs[0], fs[1], fs[2], fs[3], fs[4], fs[5], fs[6], Doubles(fs[7], fs[8]), fs[9], singles, fs[13] as f32, fs[14] as u64);
    assert_eq!(got, mix(&fs.map(f64::to_bits)));

    let kept: [f64; 8] = black_box(std::array::from_fn(|i| i as f64 + 0.5));
    let [k0, k1, k2, k3, k4, k5, k6, k7] = kept.map(|k| k * 2.0);
    let mut xs = black_box([2.0; 8]);
    cold_scale(&mut xs, &kept);
    assert_eq!(xs, kept.map(|k| 2.0 * k + 1.5));
    assert_eq!([k0, k1, k2, k3, k4, k5, k6, k7], black_box(kept).map(|k| k * 2.0));
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn past_the_registers() {
    let v = values();
    assert_eq!(pn_26(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23], v[24], v[25]), mix(&v));
    let mut all = v.to_vec();
    all.push(v[3] ^ v[25]);
    assert_eq!(pn_26_big_frame(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23], v[24], v[25]), mix(&all));

    let mut all = v[..23].to_vec();
    all.extend([v[23], v[24], u64::from(v[25] as u8), v[25] >> 9 & 1, v[1], v[2]]);
    let flag = v[25] >> 9 & 1 != 0;
    let got = pn_split(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16], v[17], v[18], v[19], v[20], v[21], v[22], wide(v[23], v[24]), v[25] as u8, flag, wide(v[1], v[2]));
    assert_eq!(got, mix(&all));

    let mut all = v[..23].to_vec();
    all.push(7);
    assert_eq!(pn_jump_24(black_box(pn_land_24 as Step24) as usize as u64, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15], v[16], v[17], v[18], v[19], v[20], v[21], v[22]), mix(&all));
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn past_the_registers() {
    let v = values();
    for _ in 0..200_000 {
        assert_eq!(tl_ten(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]), mix(&v[..10]));
    }
    let all = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], u64::from(v[7] as u8)];
    let got = tl_stack_wide(v[0], v[1], v[2], v[3], v[4], wide(v[5], v[6]), v[7] as u8);
    assert_eq!(got, mix(&all));

    assert_eq!(tl_become_seven(v[0], v[1], v[2], v[3], v[4], v[5], v[6]), mix(&[v[1], v[2], v[3], v[4], v[6], v[5], v[0]]));
    let expected = {
        let mut s = [1u64, 2, 3, 4, 5, 6];
        for n in (1..=300_000u64).rev() {
            s.rotate_left(1);
            s[5] = s[5].wrapping_add(n);
        }
        mix(&s)
    };
    for pair in [[tl_step8_here as TlStep8, tl_step8_there], [tl_step8_there, tl_step8_here]] {
        let steps = black_box(TailSteps8(pair));
        assert_eq!(steps.0[0](&steps, 300_000, 1, 2, 3, 4, 5, 6), expected);
    }
    assert_eq!(tl_become_struct(Three([v[0], v[1], v[2]]), v[3]), mix(&[v[2], v[0], v[3], v[1]]));

    assert_eq!(pn_eleven(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10]), mix(&v[..11]));
    assert_eq!(pn_fourteen(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13]), mix(&v[..14]));
    assert_eq!(pn_twelve(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]), mix(&v[..12]));
    let land = black_box(pn_eleven as Step11);
    assert_eq!(land(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10]), mix(&v[..11]));
    let mut all = v[..10].to_vec();
    all.push(7);
    assert_eq!(pn_jump_11(land as usize as u64, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]), mix(&all));

    let (b, c) = (By32(std::array::from_fn(|i| v[i])), By64(std::array::from_fn(|i| v[i + 4])));
    for _ in 0..3 {
        assert_eq!(c_aligned(9, b, c), mix(&[9, v[0], v[3], v[4], v[11]]));
        assert_eq!(tl_aligned(9, c), mix(&[9, v[4], v[11]]));
    }
}

fn main() {
    preserve_none();
    tail();
    chains();
    ordinary();
    past_the_registers();
    println!("ok");
}
