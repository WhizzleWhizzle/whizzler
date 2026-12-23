//! M2: calls, recursion, switches, stack arguments, function pointers.
use std::hint::black_box;

#[inline(never)]
fn factorial(n: u64) -> u64 { if n <= 1 { 1 } else { n * factorial(n - 1) } }

#[inline(never)]
fn fib(n: u32) -> u64 { if n < 2 { n as u64 } else { fib(n - 1) + fib(n - 2) } }

#[inline(never)]
fn dense(x: u32) -> u32 {
    match x {
        0 => 11, 1 => 22, 2 => 33, 3 => 47, 4 => 51, 5 => 68, 6 => 70, 7 => 85, 8 => 93, 9 => 104, 10 => 7, 12 => 1,
        _ => 999,
    }
}

#[inline(never)]
fn dense_str(x: u8) -> &'static str {
    match x { 0 => "zero", 1 => "one", 2 => "two", 3 => "three", 4 => "four", 5 => "five", _ => "many" }
}

#[inline(never)]
fn sparse(x: i64) -> i64 {
    match x { -5 => 1, 7 => 2, 100 => 3, 1000 => 4, 99_999 => 5, 1_099_511_627_776 => 6, i64::MIN => 7, _ => 0 }
}

#[inline(never)]
fn sparse128(x: u128) -> u32 {
    match x { 0 => 1, 3 => 2, 0x1_0000_0000_0000_0000 => 3, u128::MAX => 4, _ => 5 }
}

#[inline(never)]
fn many(a: u8, b: i16, c: u32, d: i64, e: f64, f: i8, g: u16, h: i32, i: u64, j: i128, k: f32, l: bool, m: u8, n: i64, o: f64) -> f64 {
    a as f64 + b as f64 * 2.0 + c as f64 * 3.0 + d as f64 * 4.0 + e * 5.0 + f as f64 * 6.0 + g as f64 * 7.0
        + h as f64 * 8.0 + i as f64 * 9.0 + j as f64 * 10.0 + k as f64 * 11.0 + (l as u8) as f64 * 12.0
        + m as f64 * 13.0 + n as f64 * 14.0 + o * 15.0
}

#[inline(never)]
extern "C" fn many_c(a: u8, b: i16, c: u32, d: i64, e: u8, f: i8, g: u16, h: i32, i: u8, j: i16, k: u32, l: i64) -> i64 {
    a as i64 + b as i64 * 2 + c as i64 * 3 + d * 4 + e as i64 * 5 + f as i64 * 6 + g as i64 * 7 + h as i64 * 8
        + i as i64 * 9 + j as i64 * 10 + k as i64 * 11 + l * 12
}

fn double(x: u64) -> u64 { x * 2 }
fn square(x: u64) -> u64 { x * x }
fn negate(x: u64) -> u64 { x.wrapping_neg() }

#[inline(never)]
fn apply_all(fs: &[fn(u64) -> u64], x: u64) -> u64 { fs.iter().fold(x, |acc, f| f(acc).wrapping_add(1)) }

#[inline(never)]
fn compose(f: &dyn Fn(i32) -> i32, g: impl Fn(i32) -> i32, x: i32) -> i32 { g(f(x)) }

fn main() {
    let n = std::env::args().count() as u64; // 1 at runtime
    println!("fact {} {}", factorial(black_box(10 * n)), factorial(black_box(20)));
    println!("fib {}", fib(black_box(25)));
    for x in 0..14 { print!("{} ", dense(black_box(x))); }
    println!();
    for x in 0..8 { print!("{} ", dense_str(black_box(x))); }
    println!();
    for x in [-5, 7, 100, 1000, 99_999, 1 << 40, i64::MIN, 3, -1] { print!("{} ", sparse(black_box(x))); }
    println!();
    for x in [0u128, 3, 1 << 64, u128::MAX, 77] { print!("{} ", sparse128(black_box(x))); }
    println!();
    println!("many {}", many(black_box(200), -300, 70000, -5_000_000_000, 1.25, -7, 65000, -123456, 1 << 40, -(1i128 << 90), 0.5, true, 9, i64::MIN / 3, -2.75));
    println!("many_c {}", many_c(black_box(200), -300, 70000, -5_000_000_000, 250, -7, 65000, -123456, 77, -32000, 4_000_000_000, 1 << 50));
    let fs: [fn(u64) -> u64; 3] = [double, square, negate];
    println!("fnptr {}", apply_all(&fs, black_box(3 * n)));
    let k = black_box(5);
    println!("closure {}", compose(&|x| x * k, |y| y - 3, black_box(7)));
}
