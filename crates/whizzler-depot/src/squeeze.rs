//! Packed encoding (D3.4): LZ4 block plus a 16-byte header, with decode guards.
//! Also the inline payload codec (raw LZ4 block; length and hash live in the entry).

use crate::fault::IntegrityFault;
use crate::hexkey::{hash_of_bytes, HexKey};

/// `WZSQ`.
pub(crate) const SQUEEZE_MAGIC: &[u8; 4] = b"WZSQ";
pub(crate) const SQUEEZE_HEADER_BYTES: usize = 16;
const SQUEEZE_EDITION: u8 = 1;

/// Decoded objects are at most 1 GiB.
pub(crate) const OBJECT_DECODE_LIMIT_BYTES: u64 = 1 << 30;
/// Inline payloads are at most 256 KiB decoded.
pub(crate) const INLINE_DECODE_LIMIT_BYTES: u64 = 256 * 1024;
/// Decoded length may be at most this many times the compressed length.
pub(crate) const DECODE_RATIO_COUNT: u64 = 255;
/// Packing candidates: 4 KiB ..= 1 GiB, kept only if they save at least 4 KiB.
pub(crate) const PACK_MIN_BYTES: u64 = 4 * 1024;
pub(crate) const PACK_SAVING_MIN_BYTES: u64 = 4 * 1024;

/// Encodes a whole object: header + `lz4_flex::block::compress` output.
pub(crate) fn squeeze_bytes(raw: &[u8]) -> Vec<u8> {
    let packed = lz4_flex::block::compress(raw);
    let mut out = Vec::with_capacity(SQUEEZE_HEADER_BYTES + packed.len());
    out.extend_from_slice(SQUEEZE_MAGIC);
    out.push(SQUEEZE_EDITION);
    out.extend_from_slice(&[0, 0, 0]);
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&packed);
    out
}

/// Decodes a squeezed object with every guard of D3.4 and checks its name.
pub(crate) fn unsqueeze_bytes(encoded: &[u8], expected_len: Option<u64>, name: &HexKey) -> Result<Vec<u8>, IntegrityFault> {
    if encoded.len() < SQUEEZE_HEADER_BYTES || &encoded[..4] != SQUEEZE_MAGIC {
        return Err(IntegrityFault::Undecodable("bad header"));
    }
    if encoded[4] != SQUEEZE_EDITION || encoded[5..8] != [0, 0, 0] {
        return Err(IntegrityFault::Undecodable("unknown edition"));
    }
    let mut len_bytes = [0u8; 8];
    len_bytes.copy_from_slice(&encoded[8..16]);
    let decoded_len = u64::from_le_bytes(len_bytes);
    let raw = expand_block(&encoded[SQUEEZE_HEADER_BYTES..], decoded_len, OBJECT_DECODE_LIMIT_BYTES, expected_len)?;
    if hash_of_bytes(&raw) != *name {
        return Err(IntegrityFault::WrongHash);
    }
    Ok(raw)
}

/// Packs an inline payload (no header).
pub(crate) fn pack_inline(raw: &[u8]) -> Vec<u8> {
    lz4_flex::block::compress(raw)
}

/// Unpacks an inline payload with the 256 KiB limit and checks its hash.
pub(crate) fn unpack_inline(packed: &[u8], raw_len: u32, sha: &HexKey) -> Result<Vec<u8>, IntegrityFault> {
    let raw = expand_block(packed, raw_len as u64, INLINE_DECODE_LIMIT_BYTES, Some(raw_len as u64))?;
    if hash_of_bytes(&raw) != *sha {
        return Err(IntegrityFault::WrongHash);
    }
    Ok(raw)
}

fn expand_block(packed: &[u8], decoded_len: u64, limit: u64, expected: Option<u64>) -> Result<Vec<u8>, IntegrityFault> {
    if decoded_len > limit {
        return Err(IntegrityFault::Undecodable("decoded length over the limit"));
    }
    if let Some(expected) = expected
        && expected != decoded_len
    {
        return Err(IntegrityFault::WrongSize { expected, found: decoded_len });
    }
    if decoded_len > DECODE_RATIO_COUNT.saturating_mul(packed.len() as u64) {
        return Err(IntegrityFault::Undecodable("compression ratio over 255"));
    }
    let mut out = vec![0u8; decoded_len as usize];
    match lz4_flex::block::decompress_into(packed, &mut out) {
        Ok(n) if n as u64 == decoded_len => Ok(out),
        Ok(_) => Err(IntegrityFault::Undecodable("short block")),
        Err(_) => Err(IntegrityFault::Undecodable("corrupt block")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        (0..20_000u32).flat_map(|i| (i % 97).to_le_bytes()).collect()
    }

    #[test]
    fn squeeze_round_trip() {
        let raw = sample();
        let name = hash_of_bytes(&raw);
        let packed = squeeze_bytes(&raw);
        assert_eq!(&packed[..4], b"WZSQ");
        assert_eq!(packed[4], 1);
        assert!(packed.len() < raw.len());
        assert_eq!(unsqueeze_bytes(&packed, Some(raw.len() as u64), &name).unwrap(), raw);
        assert_eq!(unsqueeze_bytes(&packed, None, &name).unwrap(), raw);
        let empty = squeeze_bytes(b"");
        assert_eq!(unsqueeze_bytes(&empty, Some(0), &hash_of_bytes(b"")).unwrap(), b"");
        let inline = pack_inline(b"hello hello hello");
        assert_eq!(unpack_inline(&inline, 17, &hash_of_bytes(b"hello hello hello")).unwrap(), b"hello hello hello");
    }

    #[test]
    fn squeeze_guards_reject_bad_input() {
        let raw = sample();
        let name = hash_of_bytes(&raw);
        let packed = squeeze_bytes(&raw);
        // Size mismatch.
        assert!(matches!(
            unsqueeze_bytes(&packed, Some(raw.len() as u64 + 1), &name),
            Err(IntegrityFault::WrongSize { .. })
        ));
        // Hash mismatch.
        assert_eq!(unsqueeze_bytes(&packed, None, &hash_of_bytes(b"other")), Err(IntegrityFault::WrongHash));
        // Over the limit.
        let mut over = packed.clone();
        over[8..16].copy_from_slice(&(OBJECT_DECODE_LIMIT_BYTES + 1).to_le_bytes());
        assert!(matches!(unsqueeze_bytes(&over, None, &name), Err(IntegrityFault::Undecodable(_))));
        // Ratio over 255.
        let mut greedy = squeeze_bytes(b"tiny");
        let block_len = (greedy.len() - SQUEEZE_HEADER_BYTES) as u64;
        greedy[8..16].copy_from_slice(&(DECODE_RATIO_COUNT * block_len + 1).to_le_bytes());
        assert_eq!(
            unsqueeze_bytes(&greedy, None, &hash_of_bytes(b"tiny")),
            Err(IntegrityFault::Undecodable("compression ratio over 255"))
        );
        // Bad magic and truncation.
        let mut bad = packed.clone();
        bad[0] = b'X';
        assert!(unsqueeze_bytes(&bad, None, &name).is_err());
        assert!(unsqueeze_bytes(&packed[..packed.len() - 3], None, &name).is_err());
        // Inline limit.
        assert!(matches!(
            unpack_inline(&pack_inline(&[1u8; 10]), (INLINE_DECODE_LIMIT_BYTES + 1) as u32, &hash_of_bytes(&[1u8; 10])),
            Err(IntegrityFault::Undecodable(_))
        ));
    }
}
