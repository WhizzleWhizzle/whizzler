use std::hint::black_box;

fn accumulate(bytes: &[u8]) -> u64 {
    let mut state = 0x1253_5628_7633_4795u64;
    for &byte in bytes {
        state = (state ^ u64::from(byte)).wrapping_mul(101);
    }
    state
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn byte_tag(n: u8) -> u64 {
    accumulate(&u64::from(n).to_ne_bytes())
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn short_tag(n: u16) -> u64 {
    accumulate(&u64::from(n).to_ne_bytes())
}

fn main() {
    for n in 0..=u8::MAX {
        let short = u16::from_le_bytes([n, !n]);
        println!("{} {}", byte_tag(black_box(n)), short_tag(black_box(short)));
    }
}
