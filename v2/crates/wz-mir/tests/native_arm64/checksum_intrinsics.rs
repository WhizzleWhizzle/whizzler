use std::arch::aarch64::*;
use std::hint::black_box;

#[unsafe(no_mangle)]
#[target_feature(enable = "aes,crc")]
fn exercise(x: u64, y: u64) {
    let crc = (x >> 32) as u32;
    let product = vmull_p64(x, y);
    let checks = [
        __crc32b(crc, y as u8),
        __crc32h(crc, y as u16),
        __crc32w(crc, y as u32),
        __crc32d(crc, y),
        __crc32cb(crc, y as u8),
        __crc32ch(crc, y as u16),
        __crc32cw(crc, y as u32),
        __crc32cd(crc, y),
    ];
    println!("{product:032x} {checks:x?}");
}

fn main() {
    let inputs = [0, 1, 1 << 63, 0xfedc_ba98_7654_3210, u64::MAX];
    for x in inputs {
        for y in inputs {
            // SAFETY: The native Apple Silicon test host supports both features.
            unsafe { exercise(black_box(x), black_box(y)) };
        }
    }
}
