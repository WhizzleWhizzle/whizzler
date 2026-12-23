//! M3: aggregates, enums, statics, sret, dyn, variadic C, large frames, deep recursion.
use std::ffi::{c_char, c_int};
use std::hint::black_box;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Point { x: i32, y: i32 }

#[derive(Clone, Copy, Debug)]
struct Big { a: u64, b: u64, c: u64, d: u64 }

#[derive(Debug)]
enum Shape { Circle(f64), Rect { w: f64, h: f64 }, Tri(u8, u16, u32), Empty }

trait Area { fn area(&self) -> f64; fn name(&self) -> &'static str { "shape" } }
struct Sq(f64);
struct Ci(f64);
impl Area for Sq { fn area(&self) -> f64 { self.0 * self.0 } fn name(&self) -> &'static str { "square" } }
impl Area for Ci { fn area(&self) -> f64 { 3.0 * self.0 * self.0 } }

static NAMES: [&str; 3] = ["alpha", "beta", "gamma"];
static OPS: [fn(i32) -> i32; 3] = [|x| x + 1, |x| x * 10, |x| -x];
static mut COUNTER: u64 = 0;
static TABLE: [u16; 6] = [3, 1, 4, 1, 5, 9];

unsafe extern "C" {
    fn printf(fmt: *const c_char, ...) -> c_int;
    fn fflush(f: *mut u8) -> c_int;
}

#[inline(never)]
fn make_big(x: u64) -> Big { Big { a: x, b: x * 2, c: x * 3, d: !x } }

#[inline(never)]
fn sum_big(b: Big) -> u64 { b.a ^ b.b.rotate_left(3) ^ b.c.wrapping_mul(7) ^ b.d }

#[inline(never)]
fn move_point(p: &mut Point, dx: i32, dy: i32) { p.x += dx; p.y -= dy; }

#[inline(never)]
fn classify(s: &Shape) -> f64 {
    match s {
        Shape::Circle(r) => 3.0 * r * r,
        Shape::Rect { w, h } => w * h,
        Shape::Tri(a, b, c) => (*a as f64) + (*b as f64) + (*c as f64),
        Shape::Empty => -1.0,
    }
}

#[inline(never)]
fn divide(a: i32, b: i32) -> Result<i32, String> { if b == 0 { Err(format!("div {a} by zero")) } else { Ok(a / b) } }

#[inline(never)]
fn find(xs: &[i64], t: i64) -> Option<usize> { xs.iter().position(|&x| x == t) }

#[inline(never)]
fn slice_stats(xs: &[u16]) -> (u32, u16, u16) {
    let mut s = 0u32; let mut mn = u16::MAX; let mut mx = 0;
    for &x in xs { s += x as u32; mn = mn.min(x); mx = mx.max(x); }
    (s, mn, mx)
}

#[inline(never)]
fn bump() -> u64 { unsafe { COUNTER += 1; COUNTER } }

#[inline(never)]
fn big_frame(seed: u8) -> u64 {
    let mut buf = [0u8; 9000];
    for i in 0..buf.len() { buf[i] = (i as u8).wrapping_mul(seed); }
    black_box(&mut buf);
    buf.iter().map(|&b| b as u64).sum()
}

#[inline(never)]
fn depth(n: u32) -> u64 { if n == 0 { 0 } else { 1 + depth(n - 1) } }

#[inline(never)]
fn total_area(v: &[Box<dyn Area>]) -> f64 { v.iter().map(|s| s.area()).sum() }

fn main() {
    let n = std::env::args().count() as u64;
    let mut p = Point { x: 1, y: 2 };
    move_point(&mut p, black_box(10), 20);
    println!("point {:?} {}", p, p == Point { x: 11, y: -18 });
    let b = make_big(black_box(0x1234 * n));
    println!("big {:?} {}", b, sum_big(b));
    let shapes = [Shape::Circle(2.0), Shape::Rect { w: 3.0, h: 4.5 }, Shape::Tri(200, 60000, 4_000_000_000), Shape::Empty];
    for s in &shapes { print!("{} ", classify(s)); }
    println!("{:?}", shapes[2]);
    println!("div {:?} {:?}", divide(black_box(17), 5), divide(black_box(1), 0));
    let xs = [5i64, -3, 99, 12];
    println!("find {:?} {:?}", find(&xs, black_box(99)), find(&xs, 4));
    println!("stats {:?}", slice_stats(&TABLE));
    for (i, name) in NAMES.iter().enumerate() { print!("{}:{} ", name, OPS[i](black_box(7))); }
    println!();
    bump(); bump();
    println!("counter {}", bump());
    let v: Vec<Box<dyn Area>> = vec![Box::new(Sq(2.0)), Box::new(Ci(1.0)), Box::new(Sq(0.5))];
    println!("dyn {} {} {}", total_area(&v), v[0].name(), v[1].name());
    let mut acc = Vec::new();
    for i in 0..10u32 { acc.push(i * i); }
    let s: String = acc.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    println!("vec {} len {}", s, acc.len());
    println!("frame {}", big_frame(black_box(3)));
    println!("depth {}", depth(black_box(100_000)));
    unsafe {
        printf(c"printf %d %s %.3f %lld %c\n".as_ptr(), black_box(42) as c_int, c"str".as_ptr(), 2.5f64, -1234567890123i64, 'Z' as c_int);
        fflush(std::ptr::null_mut());
    }
}
