//! Built with the same stock rustc for every candidate. Only the kernels vary.
#[path = "../hw_counters.rs"]
mod hw_counters;

use kernels::*;
use std::hint::black_box;
use std::time::Instant;

type Kernel = fn(&[u8], u64) -> u64;

#[cfg(sampling)]
unsafe extern "C" {
    fn start_profile() -> i32;
    fn finish_profile(base: usize) -> i32;
}

macro_rules! cases {
    ($($f:ident),*) => { &[$((stringify!($f), $f as Kernel)),*] };
}
const CASES: &[(&str, Kernel)] =
    cases!(wz_find, wz_count, wz_delimiters, wz_digits, wz_sum, wz_min_plus, wz_hash, wz_bit_distance, wz_rotate);

fn data(len: usize) -> Vec<u8> {
    let mut state = 0x1f37_9e59_u32;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect()
}

// Compare every individual result, including short and unaligned slices,
// lane boundaries, early hits, absent bytes and overflowing seeds.
fn check(name: &str, f: Kernel) {
    let random = data(4112);
    let repeated = vec![b'0'; random.len()];
    for n in (0..=129).chain([255, 256, 257, 4095, 4096, 4097]) {
        for offset in [0, 1, 7, 15] {
            let bytes = &random[offset..offset + n];
            for key in [0, 0xff, u64::MAX, u64::from(random[offset]), 0x8172_6345_aabb_ccdd] {
                println!("{name}\t{n}\t{offset}\t{key}\t{}", f(bytes, key));
            }
        }
        println!("{name}\t{n}\tfill\t{}", f(&repeated[..n], u64::from(b'0')));
    }
    // All 256 lane values, two full groups and a one-byte tail. In
    // particular, exercise 16 matches in one group and 16 misses.
    for byte in u8::MIN..=u8::MAX {
        let input = [byte; 33];
        for key in [byte, !byte] {
            println!("{name}\tfill\t{byte}\t{key}\t{}", f(&input, u64::from(key)));
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mode = &args[1];
    let len = args[2].parse::<usize>().unwrap();
    let repeats = args[3].parse::<usize>().unwrap();
    let mut input = data(len);
    for &(name, f) in CASES {
        if args.len() > 4 && !args[4..].iter().any(|v| v == name) {
            continue;
        }
        if mode == "check" {
            check(name, f);
            continue;
        }
        // A search for an absent byte must visit the entire slice.
        let key = if name == "wz_find" {
            input.iter_mut().for_each(|b| *b &= 0x7f);
            255
        } else {
            0x8172_6345_aabb_cc30
        };
        let expected = black_box(f(black_box(&input), black_box(key)));
        #[cfg(sampling)]
        if mode == "profile" {
            assert_eq!(args.len(), 5, "sample one kernel per process");
            // SAFETY: this process owns the timer and has exactly one thread.
            assert_eq!(unsafe { start_profile() }, 0);
        }
        if mode == "counters" {
            let guard = hw_counters::CounterGuard::start();
            let start = Instant::now();
            let mut total = 0u64;
            for _ in 0..repeats {
                let value = f(black_box(&input), black_box(key));
                total = total.wrapping_add(black_box(value));
            }
            let ns = start.elapsed().as_nanos();
            let snap = guard.stop();
            assert_eq!(total, expected.wrapping_mul(repeats as u64));
            println!(
                "{name}\t{ns}\t{expected}\t{}\t{}\t{}\t{}",
                hw_counters::format_opt_u64(snap.instructions),
                hw_counters::format_opt_u64(snap.cycles),
                hw_counters::format_opt_u64(snap.peak_rss_bytes),
                snap.source
            );
            if name == "wz_find" {
                input = data(len);
            }
            continue;
        }
        let start = Instant::now();
        let mut total = 0u64;
        for _ in 0..repeats {
            let value = f(black_box(&input), black_box(key));
            total = total.wrapping_add(black_box(value));
        }
        let ns = start.elapsed().as_nanos();
        assert_eq!(total, expected.wrapping_mul(repeats as u64));
        #[cfg(sampling)]
        if mode == "profile" {
            // SAFETY: use the same function pointer the timed loop called.
            assert!(unsafe { finish_profile(f as usize) } > 0, "no samples");
            return;
        }
        println!("{name}\t{ns}\t{expected}");
        if name == "wz_find" {
            input = data(len);
        }
    }
}
