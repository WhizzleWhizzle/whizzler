#![feature(linkage)]
use std::ffi::{c_char, c_int};

type Length = unsafe extern "C" fn(*const c_char) -> usize;

mod weak {
    use super::Length;
    unsafe extern "C" {
        #[linkage = "extern_weak"]
        pub static strlen: Option<Length>;
        #[linkage = "extern_weak"]
        pub static environ: *const u8;
    }
}

unsafe extern "C" {
    fn strlen(text: *const c_char) -> usize;
    fn atoi(text: *const c_char) -> c_int;
}

#[inline(never)]
fn weak_length(text: &std::ffi::CStr) -> Option<usize> {
    unsafe { weak::strlen.map(|length| length(text.as_ptr())) }
}

fn main() {
    let text = c"12345";
    let direct = unsafe { strlen(text.as_ptr()) };
    let number = unsafe { atoi(text.as_ptr()) };
    let found = unsafe { !weak::environ.is_null() };
    println!("weak {:?} direct {direct} atoi {number} environ {found}", weak_length(text));
}
