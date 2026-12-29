use std::hint::black_box;

#[inline(never)]
#[unsafe(no_mangle)]
pub fn invalid(bytes: &[u8]) -> bool {
    let mut bad = false;
    for &c in bytes {
        bad |= !(c.wrapping_sub(32) < 95 || c == 9);
    }
    bad
}

#[inline(never)]
#[unsafe(no_mangle)]
pub fn valid(bytes: &[u8]) -> bool {
    let mut bad = false;
    for &c in bytes {
        bad |= !((c >= 32 && c < 127) || c == 9);
    }
    !bad
}

fn main() {
    let mut buf = [b'x'; 1026];
    let mut checks = 0;
    for n in (0..=80).chain([127, 128, 129, 511, 512, 513, 1025]) {
        let data = &mut buf[1..1 + n];
        assert!(valid(black_box(data)));
        assert!(!invalid(black_box(data)));
        if n == 0 {
            continue;
        }
        // Exercise all positions in the last overlapping vector, both
        // boundaries, and all possible byte values, including non-ASCII.
        for k in 0..n {
            data[k] = 0xff;
            assert!(!valid(black_box(data)) && invalid(black_box(data)));
            data[k] = b'x';
        }
        for c in 0..=u8::MAX {
            let k = (usize::from(c) * 37) % n;
            data[k] = c;
            let expected = matches!(c, b'\t' | b' '..=b'~');
            assert_eq!(valid(black_box(data)), expected);
            assert_eq!(invalid(black_box(data)), !expected);
            checks += 1;
            data[k] = b'x';
        }
    }
    println!("{checks}");
}
