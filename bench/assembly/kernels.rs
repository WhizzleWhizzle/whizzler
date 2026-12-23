//! Small public symbols, compiled separately from the timing driver.
#![no_std]

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_find(bytes: &[u8], key: u64) -> u64 {
    bytes.iter().position(|&b| b == key as u8).unwrap_or(bytes.len()) as u64
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_count(bytes: &[u8], key: u64) -> u64 {
    bytes.iter().filter(|&&b| b == key as u8).count() as u64
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_delimiters(bytes: &[u8], _: u64) -> u64 {
    bytes.iter().filter(|&&b| matches!(b, b',' | b':' | b'\n')).count() as u64
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_digits(bytes: &[u8], _: u64) -> u64 {
    bytes.iter().filter(|b| b.is_ascii_digit()).count() as u64
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_sum(bytes: &[u8], _: u64) -> u64 {
    bytes.iter().map(|&b| u64::from(b)).sum()
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_min_plus(bytes: &[u8], seed: u64) -> u64 {
    let mut distance = seed as u32;
    let mut total = 0u64;
    for &byte in bytes {
        distance = distance.wrapping_add(1).min(u32::from(byte));
        total = total.wrapping_add(u64::from(distance));
    }
    total
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_hash(bytes: &[u8], mut state: u64) -> u64 {
    for &byte in bytes {
        state = (state ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    state
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_bit_distance(bytes: &[u8], pattern: u64) -> u64 {
    let mut bits = 0u64;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        bits += u64::from((word ^ pattern).count_ones());
    }
    bits
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn wz_rotate(bytes: &[u8], mut state: u64) -> u64 {
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        state = state.rotate_left(13).wrapping_add(word);
    }
    state
}
