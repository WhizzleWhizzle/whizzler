#![no_std]
#![no_main]
use core::panic::PanicInfo;
#[panic_handler]
fn panic(_: &PanicInfo) -> ! { loop {} }
unsafe extern "C" { fn write(fd: i32, buf: *const u8, n: usize) -> isize; }
fn put(s: &[u8]) { unsafe { write(1, s.as_ptr(), s.len()); } }
fn fmt_u64(mut v: u64, out: &mut [u8; 20]) -> &[u8] {
    let mut i = out.len();
    loop { i -= 1; out[i] = b'0' + (v % 10) as u8; v /= 10; if v == 0 { break; } }
    &out[i..]
}
#[unsafe(no_mangle)]
pub extern "C" fn main(argc: i32, _argv: *const *const u8) -> i32 {
    put(b"no_std hello ");
    let mut buf = [0u8; 20];
    let mut f = 1u64; for i in 1..=(19 + argc as u64) { f = f.wrapping_mul(i); }
    put(fmt_u64(f, &mut buf));
    put(b"\n");
    0
}
