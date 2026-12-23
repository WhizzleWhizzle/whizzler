use std::hint::black_box;
#[inline(never)]
fn inner(x: u32, buf: &mut [u64; 600]) -> u32 { buf[black_box(3)] = x as u64; if x > 3 { panic!("boom {x}"); } x + buf[3] as u32 }
#[inline(never)]
fn middle(x: u32) -> u32 { let mut b = [0u64; 600]; let r = inner(x, &mut b); r + b[1] as u32 }
fn main() { println!("start"); let v = middle(black_box(9)); println!("unreachable {v}"); }
