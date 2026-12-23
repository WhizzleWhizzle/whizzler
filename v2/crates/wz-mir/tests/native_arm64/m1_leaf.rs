//! M1: leaf integer code called from C.
#![allow(clippy::all)]

const OFF: u64 = 0xcbf2_9ce4_8422_2325;

#[inline(never)]
fn mixf(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5)
}

macro_rules! int_suite {
    ($name:ident, $t:ty) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(a: u64, b: u64) -> u64 {
            let x = a as $t;
            let y = b as $t;
            let s = (b % 200) as u32;
            let mut h: u64 = OFF;
            macro_rules! m {
                ($e:expr) => {{
                    let v = ($e) as u128;
                    h = mixf(h, v as u64);
                    h = mixf(h, (v >> 64) as u64);
                }};
            }
            m!(x.wrapping_add(y));
            m!(x.wrapping_sub(y));
            m!(x.wrapping_mul(y));
            if y != 0 {
                m!(x.wrapping_div(y));
                m!(x.wrapping_rem(y));
            }
            let (r, o) = x.overflowing_add(y);
            m!(r);
            m!(o);
            let (r, o) = x.overflowing_sub(y);
            m!(r);
            m!(o);
            let (r, o) = x.overflowing_mul(y);
            m!(r);
            m!(o);
            m!(x.checked_add(y).map_or(7, |v| v as u128));
            m!(x.checked_sub(y).map_or(9, |v| v as u128));
            m!(x.checked_mul(y).map_or(11, |v| v as u128));
            m!(x.saturating_add(y));
            m!(x.saturating_sub(y));
            m!(x & y);
            m!(x | y);
            m!(x ^ y);
            m!(!x);
            m!(x.wrapping_neg());
            m!(x.wrapping_shl(s));
            m!(x.wrapping_shr(s));
            m!(x.rotate_left(s));
            m!(x.rotate_right(s));
            m!(x.leading_zeros());
            m!(x.trailing_zeros());
            m!(x.count_ones());
            m!(x.swap_bytes());
            m!(x.reverse_bits());
            m!(x < y);
            m!(x <= y);
            m!(x > y);
            m!(x >= y);
            m!(x == y);
            m!(x != y);
            m!(x.min(y));
            m!(x.max(y));
            m!(x as i8);
            m!(x as u8);
            m!(x as i16);
            m!(x as u16);
            m!(x as i32);
            m!(x as u32);
            m!(x as i64);
            m!(x as u64);
            m!(x as i128);
            m!(x as u128);
            m!(x as f64 as i64);
            m!(x as f32 as u32);
            h
        }
    };
}

int_suite!(m1_i8, i8);
int_suite!(m1_u8, u8);
int_suite!(m1_i16, i16);
int_suite!(m1_u16, u16);
int_suite!(m1_i32, i32);
int_suite!(m1_u32, u32);
int_suite!(m1_i64, i64);
int_suite!(m1_u64, u64);
int_suite!(m1_i128, i128);
int_suite!(m1_u128, u128);
int_suite!(m1_isize, isize);

#[unsafe(no_mangle)]
pub extern "C" fn m1_wide(a: u64, b: u64) -> u64 {
    let x = ((a as u128) << 64) | (b as u128) ^ 0x5555;
    let y = ((b as u128) << 61) ^ (a as u128);
    let mut h = OFF;
    for v in [x.wrapping_mul(y), x / (y | 1), x % (y | 1), (x as i128 / ((y as i128) | 1)) as u128,
              (x as i128 % ((y as i128) | 1)) as u128, x >> (a % 128), x << (b % 128), ((x as i128) >> (b % 128)) as u128] {
        h = mixf(h, v as u64);
        h = mixf(h, (v >> 64) as u64);
    }
    h
}

#[unsafe(no_mangle)]
pub extern "C" fn m1_i128_pass(a: i128, b: u128) -> i128 {
    a.wrapping_mul(3).wrapping_add(b as i128) ^ (b >> 7) as i128
}

#[unsafe(no_mangle)]
pub extern "C" fn m1_sum(n: u64) -> u64 {
    let mut s = 0u64;
    let mut i = 0;
    while i < n {
        s = s.wrapping_add(i * i);
        i += 1;
    }
    s
}

#[unsafe(no_mangle)]
pub extern "C" fn m1_gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[unsafe(no_mangle)]
pub extern "C" fn m1_collatz(mut n: u64) -> u32 {
    let mut steps = 0;
    while n > 1 {
        n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };
        steps += 1;
    }
    steps
}

#[unsafe(no_mangle)]
pub extern "C" fn m1_narrow(a: u8, b: i8, c: u16, d: i16, e: bool) -> i32 {
    let mut r = a as i32 * 3 - b as i32 + c as i32 / 7 - d as i32;
    if e {
        r = -r;
    }
    r
}

#[unsafe(no_mangle)]
pub extern "C" fn m1_ret_i8(a: i32) -> i8 {
    (a as i8).wrapping_mul(3)
}

#[unsafe(no_mangle)]
pub extern "C" fn m1_ret_bool(a: i32) -> bool {
    a % 3 == 1
}
