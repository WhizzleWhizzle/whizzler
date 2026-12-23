//! [`HexKey`]: validated 64-lowercase-hex names, sharding and hashing helpers.

use std::fmt;
use std::io::Read;
use std::path::Path;

use wz_runtime::conductor::sha256::{self, Sha256};

use crate::fsguard::open_unfollowed;

/// Characters of the shard prefix (D3.1: 4096 shards).
pub(crate) const SHARD_CHARS_COUNT: usize = 3;
/// Read buffer for streaming hashes and copies.
pub(crate) const STREAM_CHUNK_BYTES: usize = 256 * 1024;

/// A 64-character lowercase hexadecimal name (SHA-256 digest). Always valid.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HexKey([u8; 64]); // ASCII lowercase hex, always valid

const LOWER_HEX: &[u8; 16] = b"0123456789abcdef";

impl HexKey {
    /// Exactly 64 characters of `[0-9a-f]`.
    pub fn parse(s: &str) -> Option<HexKey> {
        let bytes = s.as_bytes();
        if bytes.len() != 64 || !bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        let mut out = [0u8; 64];
        out.copy_from_slice(bytes);
        Some(HexKey(out))
    }

    pub fn from_digest(d: &[u8; 32]) -> HexKey {
        let mut out = [0u8; 64];
        for (i, byte) in d.iter().enumerate() {
            out[2 * i] = LOWER_HEX[(byte >> 4) as usize];
            out[2 * i + 1] = LOWER_HEX[(byte & 0x0f) as usize];
        }
        HexKey(out)
    }

    pub fn as_str(&self) -> &str {
        // Only ASCII hex digits are ever stored.
        std::str::from_utf8(&self.0).unwrap_or_default()
    }

    /// The first three characters: the shard directory name.
    pub fn shard(&self) -> &str {
        &self.as_str()[..SHARD_CHARS_COUNT]
    }

    pub fn digest(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, pair) in self.0.as_chunks::<2>().0.iter().enumerate() {
            out[i] = (nibble_of(pair[0]) << 4) | nibble_of(pair[1]);
        }
        out
    }
}

fn nibble_of(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        _ => c - b'a' + 10,
    }
}

impl fmt::Display for HexKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Debug for HexKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HexKey({})", self.as_str())
    }
}

/// SHA-256 of `bytes` as a [`HexKey`].
pub fn hash_of_bytes(bytes: &[u8]) -> HexKey {
    HexKey::parse(&sha256::hex_of(bytes)).unwrap_or_else(|| {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        HexKey::from_digest(&hasher.finish())
    })
}

/// Streams a file through SHA-256. The final component is never followed and a FIFO
/// never blocks; anything but a regular file is an `InvalidData` error.
pub fn digest_file(path: &Path) -> std::io::Result<(HexKey, u64)> {
    let mut file = open_unfollowed(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a regular file"));
    }
    digest_reader(&mut file)
}

/// Streams any reader through SHA-256.
pub(crate) fn digest_reader(reader: &mut dyn Read) -> std::io::Result<(HexKey, u64)> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((HexKey::from_digest(&hasher.finish()), total))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ABC_SHA: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    #[test]
    fn hexkey_parse_accepts_exactly_64_lowercase_hex() {
        let key = HexKey::parse(ABC_SHA).expect("valid");
        assert_eq!(key.as_str(), ABC_SHA);
        assert_eq!(key.to_string(), ABC_SHA);
        assert_eq!(HexKey::from_digest(&key.digest()), key);
    }

    #[test]
    fn hexkey_parse_rejects_bad_shapes() {
        assert!(HexKey::parse(&ABC_SHA.to_uppercase()).is_none());
        assert!(HexKey::parse(&ABC_SHA[..63]).is_none());
        assert!(HexKey::parse(&format!("{ABC_SHA}0")).is_none());
        assert!(HexKey::parse(&format!("../{}", &ABC_SHA[3..])).is_none());
        assert!(HexKey::parse("").is_none());
        assert!(HexKey::parse(&format!("{}g", &ABC_SHA[..63])).is_none());
    }

    #[test]
    fn hexkey_shard_is_three_chars() {
        let key = HexKey::parse(ABC_SHA).unwrap();
        assert_eq!(key.shard(), "ba7");
    }

    #[test]
    fn hexkey_hash_of_bytes_matches_known_digest() {
        assert_eq!(hash_of_bytes(b"abc").as_str(), ABC_SHA);
        let big = vec![7u8; 100_000];
        let mut hasher = Sha256::new();
        hasher.update(&big);
        assert_eq!(hash_of_bytes(&big), HexKey::from_digest(&hasher.finish()));
    }

    #[test]
    fn hexkey_digest_file_streams_and_refuses_directories() {
        let dir = crate::testkit::scratch_dir("hexkey");
        let file = dir.join("f");
        std::fs::write(&file, b"abc").unwrap();
        let (key, len) = digest_file(&file).unwrap();
        assert_eq!((key.as_str(), len), (ABC_SHA, 3));
        assert!(digest_file(&dir).is_err());
    }
}
