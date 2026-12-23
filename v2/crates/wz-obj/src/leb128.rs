//! Little-endian base-128 (LEB128) integer encoding helpers for DWARF,
//! `.eh_frame`, Itanium LSDA, and `.llvm_addrsig` sections.

/// Appends an unsigned 64-bit integer encoded as ULEB128 to `out`.
pub(crate) fn write_uleb128(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
}

/// Appends a signed 64-bit integer encoded as SLEB128 to `out`.
pub(crate) fn write_sleb128(out: &mut Vec<u8>, mut value: i64) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        let sign_bit_set = (byte & 0x40) != 0;
        let done = (value == 0 && !sign_bit_set) || (value == -1 && sign_bit_set);
        if !done {
            byte |= 0x80;
        }
        out.push(byte);
        if done {
            break;
        }
    }
}

/// Aligns `out` to `align` (must be a power of two) by pushing `fill` bytes.
pub(crate) fn pad_to_align(out: &mut Vec<u8>, align: usize, fill: u8) {
    debug_assert!(align.is_power_of_two());
    let rem = out.len() & (align - 1);
    if rem != 0 {
        out.resize(out.len() + (align - rem), fill);
    }
}
