//! Audited cryptographic hashing wrappers (`blake3` and SHA-256 via Apple CommonCrypto on
//! macOS or `sha2::Sha256` elsewhere), domain-separated length-prefixed framing, lowercase hex
//! codecs, and constant-time digest matching.

use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// 256-bit (32-byte) cryptographic digest shared by BLAKE3 and SHA-256 outputs.
pub type Digest = [u8; 32];

#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Clone)]
struct CcSha256Ctx {
    count: [u32; 2],
    hash: [u32; 8],
    wbuf: [u32; 16],
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn CC_SHA256_Init(c: *mut CcSha256Ctx) -> std::ffi::c_int;
    fn CC_SHA256_Update(
        c: *mut CcSha256Ctx,
        data: *const std::ffi::c_void,
        len: u32,
    ) -> std::ffi::c_int;
    fn CC_SHA256_Final(md: *mut u8, c: *mut CcSha256Ctx) -> std::ffi::c_int;
}

/// Platform SHA-256 engine backed by Apple CommonCrypto (hardware SHA-256) on macOS and
/// `sha2::Sha256` on all other targets.
#[derive(Clone)]
pub(crate) struct Sha256Engine {
    #[cfg(target_os = "macos")]
    ctx: CcSha256Ctx,
    #[cfg(not(target_os = "macos"))]
    inner: sha2::Sha256,
}

impl Default for Sha256Engine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "macos")]
impl Sha256Engine {
    pub(crate) fn new() -> Self {
        let mut ctx = CcSha256Ctx {
            count: [0; 2],
            hash: [0; 8],
            wbuf: [0; 16],
        };
        // SAFETY: `ctx` is a valid, aligned `CC_SHA256_CTX` buffer.
        unsafe {
            CC_SHA256_Init(&mut ctx);
        }
        Self { ctx }
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        for chunk in bytes.chunks(u32::MAX as usize) {
            // SAFETY: `self.ctx` was initialized by `CC_SHA256_Init`, `chunk.as_ptr()` is valid
            // for `chunk.len()` bytes, and `chunk.len() <= u32::MAX as usize`.
            unsafe {
                CC_SHA256_Update(&mut self.ctx, chunk.as_ptr().cast(), chunk.len() as u32);
            }
        }
    }

    pub(crate) fn finalize(&self) -> Digest {
        self.clone().finalize_into()
    }

    pub(crate) fn finalize_into(mut self) -> Digest {
        let mut digest = [0u8; 32];
        // SAFETY: `self.ctx` is a valid `CC_SHA256_CTX` and `digest` has 32 writable bytes.
        unsafe {
            CC_SHA256_Final(digest.as_mut_ptr(), &mut self.ctx);
        }
        digest
    }
}

#[cfg(not(target_os = "macos"))]
impl Sha256Engine {
    pub(crate) fn new() -> Self {
        use sha2::Digest as _;
        Self {
            inner: sha2::Sha256::new(),
        }
    }

    pub(crate) fn update(&mut self, bytes: &[u8]) {
        use sha2::Digest as _;
        self.inner.update(bytes);
    }

    pub(crate) fn finalize(&self) -> Digest {
        self.clone().finalize_into()
    }

    pub(crate) fn finalize_into(self) -> Digest {
        use sha2::Digest as _;
        let out = self.inner.finalize();
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&out);
        digest
    }
}

const DOMAIN_HEADER_V1: &[u8] = b"WZ_HASH_DOMAIN_V1\0";
const FIELD_PRESENT_TAG: u8 = 0x01;
const FIELD_ABSENT_TAG: u8 = 0x00;
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Errors returned when decoding hexadecimal strings into bytes or digests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HexDecodeError {
    /// Input hex string has an odd number of characters.
    OddLength(usize),
    /// Input hex string does not match the expected 64-character length for a 32-byte digest.
    InvalidDigestLength { expected: usize, actual: usize },
    /// Encountered a non-hexadecimal byte at `index`.
    InvalidByte { index: usize, byte: u8 },
}

impl fmt::Display for HexDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OddLength(len) => write!(f, "hex input has odd length {len}"),
            Self::InvalidDigestLength { expected, actual } => {
                write!(
                    f,
                    "hex digest length mismatch: expected {expected} chars, got {actual}"
                )
            }
            Self::InvalidByte { index, byte } => {
                write!(f, "invalid hex byte 0x{byte:02x} at index {index}")
            }
        }
    }
}

impl std::error::Error for HexDecodeError {}

/// Incremental BLAKE3 hasher with injective domain-separated `field(...)` framing.
#[derive(Clone)]
pub struct Blake3Hasher {
    inner: blake3::Hasher,
}

impl fmt::Debug for Blake3Hasher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Blake3Hasher").finish_non_exhaustive()
    }
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3Hasher {
    /// Creates a new unkeyed BLAKE3 hasher.
    pub fn new() -> Self {
        Self {
            inner: blake3::Hasher::new(),
        }
    }

    /// Creates a domain-separated BLAKE3 hasher framed with an explicit length-prefixed domain tag.
    pub fn new_domain(domain: &str) -> Self {
        let mut hasher = Self::new();
        hasher.inner.update(DOMAIN_HEADER_V1);
        hasher
            .inner
            .update(&(domain.len() as u64).to_le_bytes());
        hasher.inner.update(domain.as_bytes());
        hasher
    }

    /// Creates a BLAKE3 key-derivation hasher using `blake3::Hasher::new_derive_key`.
    pub fn new_derive_key(context: &str) -> Self {
        Self {
            inner: blake3::Hasher::new_derive_key(context),
        }
    }

    /// Feeds raw bytes directly into the underlying BLAKE3 stream.
    pub fn update(&mut self, bytes: &[u8]) -> &mut Self {
        self.inner.update(bytes);
        self
    }

    /// Feeds a length-prefixed `(label, value)` pair so boundary collisions are impossible.
    pub fn field(&mut self, label: &str, value: &[u8]) -> &mut Self {
        self.inner.update(&[FIELD_PRESENT_TAG]);
        self.inner.update(&(label.len() as u64).to_le_bytes());
        self.inner.update(label.as_bytes());
        self.inner.update(&(value.len() as u64).to_le_bytes());
        self.inner.update(value);
        self
    }

    /// Feeds a length-prefixed UTF-8 string field.
    pub fn field_str(&mut self, label: &str, value: &str) -> &mut Self {
        self.field(label, value.as_bytes())
    }

    /// Feeds a little-endian `u32` field.
    pub fn field_u32(&mut self, label: &str, value: u32) -> &mut Self {
        self.field(label, &value.to_le_bytes())
    }

    /// Feeds a little-endian `u64` field.
    pub fn field_u64(&mut self, label: &str, value: u64) -> &mut Self {
        self.field(label, &value.to_le_bytes())
    }

    /// Feeds a boolean field (`0u8` or `1u8`).
    pub fn field_bool(&mut self, label: &str, value: bool) -> &mut Self {
        self.field(label, &[u8::from(value)])
    }

    /// Feeds a nested 32-byte digest field.
    pub fn field_digest(&mut self, label: &str, digest: &Digest) -> &mut Self {
        self.field(label, digest)
    }

    /// Feeds an optional byte slice field, distinguishing `None` from `Some(&[])`.
    pub fn field_opt(&mut self, label: &str, value: Option<&[u8]>) -> &mut Self {
        match value {
            Some(bytes) => self.field(label, bytes),
            None => {
                self.inner.update(&[FIELD_ABSENT_TAG]);
                self.inner.update(&(label.len() as u64).to_le_bytes());
                self.inner.update(label.as_bytes());
                self
            }
        }
    }

    /// Finalizes the BLAKE3 digest without consuming the hasher.
    pub fn finalize(&self) -> Digest {
        *self.inner.finalize().as_bytes()
    }

    /// Finalizes the BLAKE3 digest as a 64-character lowercase hexadecimal string.
    pub fn finalize_hex(&self) -> String {
        hex_of(&self.finalize())
    }
}

/// Incremental SHA-256 hasher backed by Apple CommonCrypto on macOS and `sha2::Sha256`
/// elsewhere, with domain-separated `field(...)` framing.
#[derive(Clone)]
pub struct Sha256Hasher {
    inner: Sha256Engine,
}

impl fmt::Debug for Sha256Hasher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sha256Hasher").finish_non_exhaustive()
    }
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    /// Creates a new SHA-256 hasher.
    pub fn new() -> Self {
        Self {
            inner: Sha256Engine::new(),
        }
    }

    /// Creates a domain-separated SHA-256 hasher framed with a length-prefixed domain tag.
    pub fn new_domain(domain: &str) -> Self {
        let mut hasher = Self::new();
        hasher.inner.update(DOMAIN_HEADER_V1);
        hasher
            .inner
            .update(&(domain.len() as u64).to_le_bytes());
        hasher.inner.update(domain.as_bytes());
        hasher
    }

    /// Feeds raw bytes directly into the SHA-256 stream.
    pub fn update(&mut self, bytes: &[u8]) -> &mut Self {
        self.inner.update(bytes);
        self
    }

    /// Feeds a length-prefixed `(label, value)` pair so boundary collisions are impossible.
    pub fn field(&mut self, label: &str, value: &[u8]) -> &mut Self {
        self.inner.update(&[FIELD_PRESENT_TAG]);
        self.inner.update(&(label.len() as u64).to_le_bytes());
        self.inner.update(label.as_bytes());
        self.inner.update(&(value.len() as u64).to_le_bytes());
        self.inner.update(value);
        self
    }

    /// Feeds a length-prefixed UTF-8 string field.
    pub fn field_str(&mut self, label: &str, value: &str) -> &mut Self {
        self.field(label, value.as_bytes())
    }

    /// Feeds a little-endian `u32` field.
    pub fn field_u32(&mut self, label: &str, value: u32) -> &mut Self {
        self.field(label, &value.to_le_bytes())
    }

    /// Feeds a little-endian `u64` field.
    pub fn field_u64(&mut self, label: &str, value: u64) -> &mut Self {
        self.field(label, &value.to_le_bytes())
    }

    /// Feeds a boolean field (`0u8` or `1u8`).
    pub fn field_bool(&mut self, label: &str, value: bool) -> &mut Self {
        self.field(label, &[u8::from(value)])
    }

    /// Feeds a nested 32-byte digest field.
    pub fn field_digest(&mut self, label: &str, digest: &Digest) -> &mut Self {
        self.field(label, digest)
    }

    /// Feeds an optional byte slice field, distinguishing `None` from `Some(&[])`.
    pub fn field_opt(&mut self, label: &str, value: Option<&[u8]>) -> &mut Self {
        match value {
            Some(bytes) => self.field(label, bytes),
            None => {
                self.inner.update(&[FIELD_ABSENT_TAG]);
                self.inner.update(&(label.len() as u64).to_le_bytes());
                self.inner.update(label.as_bytes());
                self
            }
        }
    }

    /// Finalizes the SHA-256 digest without consuming the hasher.
    pub fn finalize(&self) -> Digest {
        self.inner.finalize()
    }

    /// Finalizes the SHA-256 digest as a 64-character lowercase hexadecimal string.
    pub fn finalize_hex(&self) -> String {
        hex_of(&self.finalize())
    }
}

/// Computes the raw BLAKE3 digest of `data`.
pub fn blake3_bytes(data: &[u8]) -> Digest {
    *blake3::hash(data).as_bytes()
}

/// Computes the lowercase hex BLAKE3 digest of `data`.
pub fn blake3_hex(data: &[u8]) -> String {
    hex_of(&blake3_bytes(data))
}

/// Streams a `Read` source through BLAKE3 using a 64 KiB buffer.
pub fn blake3_reader<R: Read>(reader: &mut R) -> io::Result<Digest> {
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Streams a file from disk through BLAKE3.
pub fn blake3_file(path: &Path) -> io::Result<Digest> {
    let mut file = File::open(path)?;
    blake3_reader(&mut file)
}

/// Computes the raw SHA-256 digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> Digest {
    let mut engine = Sha256Engine::new();
    engine.update(data);
    engine.finalize_into()
}

/// Computes the lowercase hex SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    hex_of(&sha256_bytes(data))
}

/// Streams a `Read` source through SHA-256 using a 64 KiB buffer.
pub fn sha256_reader<R: Read>(reader: &mut R) -> io::Result<Digest> {
    let mut engine = Sha256Engine::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        engine.update(&buf[..n]);
    }
    Ok(engine.finalize_into())
}

/// Streams a file from disk through SHA-256.
pub fn sha256_file(path: &Path) -> io::Result<Digest> {
    let mut file = File::open(path)?;
    sha256_reader(&mut file)
}

/// Encodes an arbitrary byte slice as a lowercase hexadecimal string.
pub fn hex(bytes: &[u8]) -> String {
    let mut buf = Vec::with_capacity(bytes.len() * 2);
    for byte in bytes {
        buf.extend_from_slice(&[
            HEX_DIGITS[usize::from(byte >> 4)],
            HEX_DIGITS[usize::from(byte & 0x0f)],
        ]);
    }
    String::from_utf8(buf).expect("HEX_DIGITS contains only ASCII bytes")
}

/// Encodes a 32-byte digest as a 64-character lowercase hexadecimal string.
pub fn hex_of(digest: &Digest) -> String {
    hex(digest)
}

fn decode_nibble(byte: u8, index: usize) -> Result<u8, HexDecodeError> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(HexDecodeError::InvalidByte { index, byte }),
    }
}

/// Decodes a hexadecimal string (case-insensitive ASCII hex) into raw bytes.
pub fn decode_hex(input: &str) -> Result<Vec<u8>, HexDecodeError> {
    let raw = input.as_bytes();
    if !raw.len().is_multiple_of(2) {
        return Err(HexDecodeError::OddLength(raw.len()));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    let mut i = 0;
    while i < raw.len() {
        let hi = decode_nibble(raw[i], i)?;
        let lo = decode_nibble(raw[i + 1], i + 1)?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

/// Decodes a 64-character hexadecimal string into a 32-byte [`Digest`].
pub fn decode_digest_hex(input: &str) -> Result<Digest, HexDecodeError> {
    let raw = input.as_bytes();
    if raw.len() != 64 {
        return Err(HexDecodeError::InvalidDigestLength {
            expected: 64,
            actual: raw.len(),
        });
    }
    let mut out = [0u8; 32];
    for (slot, chunk) in out.iter_mut().enumerate() {
        let idx = slot * 2;
        let hi = decode_nibble(raw[idx], idx)?;
        let lo = decode_nibble(raw[idx + 1], idx + 1)?;
        *chunk = (hi << 4) | lo;
    }
    Ok(out)
}

/// Constant-time equality comparison for equal-length byte slices.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Constant-time equality comparison for two 32-byte digests.
pub fn matches(a: &Digest, b: &Digest) -> bool {
    constant_time_eq(a, b)
}

/// Constant-time comparison of a 32-byte digest against a hexadecimal string.
///
/// Returns `false` if `expected_hex` is malformed or has an invalid length.
pub fn matches_hex(digest: &Digest, expected_hex: &str) -> bool {
    match decode_digest_hex(expected_hex) {
        Ok(expected) => matches(digest, &expected),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_and_sha256_known_vectors() {
        // Known NIST SHA-256 empty & "abc" test vectors.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        // Known official BLAKE3 empty test vector.
        assert_eq!(
            blake3_hex(b""),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
    }

    #[test]
    fn domain_and_field_framing_prevent_boundary_collisions() {
        let mut h1 = Blake3Hasher::new_domain("test.cache.v1");
        h1.field("a", b"bc");
        let mut h2 = Blake3Hasher::new_domain("test.cache.v1");
        h2.field("ab", b"c");
        assert!(!matches(&h1.finalize(), &h2.finalize()));

        // Different domains produce different digests for identical fields.
        let mut d1 = Blake3Hasher::new_domain("domain.one");
        d1.field_str("k", "v");
        let mut d2 = Blake3Hasher::new_domain("domain.two");
        d2.field_str("k", "v");
        assert!(!matches(&d1.finalize(), &d2.finalize()));

        // `None` vs `Some(&[])` are strictly distinct.
        let mut o1 = Blake3Hasher::new_domain("opt");
        o1.field_opt("x", None);
        let mut o2 = Blake3Hasher::new_domain("opt");
        o2.field_opt("x", Some(&[]));
        assert!(!matches(&o1.finalize(), &o2.finalize()));

        // Same invariant holds for SHA-256 wrapper.
        let mut s1 = Sha256Hasher::new_domain("sha.dom");
        s1.field("a", b"bc").field_u64("n", 7);
        let mut s2 = Sha256Hasher::new_domain("sha.dom");
        s2.field("ab", b"c").field_u64("n", 7);
        assert!(!matches(&s1.finalize(), &s2.finalize()));
    }

    #[test]
    fn hex_roundtrip_and_constant_time_matching() {
        let digest = blake3_bytes(b"whizzler-v2");
        let encoded = hex_of(&digest);
        assert_eq!(encoded.len(), 64);
        assert!(encoded.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        assert_eq!(decode_digest_hex(&encoded).unwrap(), digest);
        assert_eq!(decode_digest_hex(&encoded.to_ascii_uppercase()).unwrap(), digest);
        assert!(matches(&digest, &digest));
        assert!(matches_hex(&digest, &encoded));

        let mut altered = digest;
        altered[31] ^= 0x01;
        assert!(!matches(&digest, &altered));
        assert!(!matches_hex(&altered, &encoded));
        assert!(!matches_hex(&digest, "not-valid-hex"));
        assert_eq!(
            decode_hex("abc"),
            Err(HexDecodeError::OddLength(3))
        );
        assert_eq!(
            decode_hex("zz"),
            Err(HexDecodeError::InvalidByte { index: 0, byte: b'z' })
        );
    }

    #[test]
    fn streaming_readers_match_in_memory_digests() {
        let payload: Vec<u8> = (0..200_000).map(|i| (i % 251) as u8).collect();
        let mut b3_cursor = io::Cursor::new(&payload);
        assert_eq!(blake3_reader(&mut b3_cursor).unwrap(), blake3_bytes(&payload));

        let mut sha_cursor = io::Cursor::new(&payload);
        assert_eq!(sha256_reader(&mut sha_cursor).unwrap(), sha256_bytes(&payload));
    }

    #[test]
    fn sha256_wrappers_match_sha2_bit_for_bit() {
        use sha2::Digest as _;

        let reference = |bytes: &[u8]| -> Digest {
            let out = sha2::Sha256::digest(bytes);
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&out);
            digest
        };

        for len in [0usize, 1, 63, 64, 65, 100 * 1024] {
            let data: Vec<u8> = (0..len).map(|i| ((i.wrapping_mul(31) ^ (i >> 3)) & 0xff) as u8).collect();
            let expected = reference(&data);

            assert_eq!(sha256_bytes(&data), expected, "sha256_bytes len={len}");
            assert_eq!(sha256_hex(&data), hex_of(&expected), "sha256_hex len={len}");

            let mut h_new = Sha256Hasher::new();
            h_new.update(&data);
            assert_eq!(h_new.finalize(), expected, "Sha256Hasher::new len={len}");

            let mut h_def = Sha256Hasher::default();
            h_def.update(&data);
            assert_eq!(h_def.finalize(), expected, "Sha256Hasher::default len={len}");

            let mut c_new = crate::conductor::sha256::Sha256::new();
            c_new.update(&data);
            assert_eq!(c_new.finish(), expected, "conductor::sha256::Sha256::new len={len}");

            let mut c_def = crate::conductor::sha256::Sha256::default();
            c_def.update(&data);
            assert_eq!(c_def.finish(), expected, "conductor::sha256::Sha256::default len={len}");
        }

        // Multi-chunk streaming across block boundaries and empty chunks.
        let payload: Vec<u8> = (0..(100 * 1024 + 17)).map(|i| (i % 253) as u8).collect();
        let expected_stream = reference(&payload);
        let chunk_sizes = [0usize, 1, 7, 63, 64, 65, 127, 128, 129, 4097, 16384];
        let mut h_multi = Sha256Hasher::new();
        let mut c_multi = crate::conductor::sha256::Sha256::new();
        let mut pos = 0usize;
        let mut step = 0usize;
        while pos < payload.len() {
            let take = chunk_sizes[step % chunk_sizes.len()].min(payload.len() - pos);
            let slice = &payload[pos..pos + take];
            h_multi.update(slice);
            c_multi.update(slice);
            pos += take;
            step += 1;
        }
        h_multi.update(&[]);
        c_multi.update(&[]);
        assert_eq!(h_multi.finalize(), expected_stream);
        assert_eq!(c_multi.finish(), expected_stream);

        // Cloned-then-updated independence for both `Sha256Hasher` and `conductor::sha256::Sha256`.
        let prefix = b"prefix-spanning-more-than-one-64-byte-sha256-compression-block-0123456789abcdef";
        let suffix_a = b"-branch-alpha-payload";
        let suffix_b = b"-branch-beta-payload-longer-tail-1234567890";
        let mut combined_a = prefix.to_vec();
        combined_a.extend_from_slice(suffix_a);
        let mut combined_b = prefix.to_vec();
        combined_b.extend_from_slice(suffix_b);

        let mut h_base = Sha256Hasher::new();
        h_base.update(prefix);
        let mut h_a = h_base.clone();
        let mut h_b = h_base.clone();
        h_a.update(&[]).update(suffix_a);
        h_b.update(suffix_b);
        assert_eq!(h_base.finalize(), reference(prefix));
        assert_eq!(h_a.finalize(), reference(&combined_a));
        assert_eq!(h_b.finalize(), reference(&combined_b));

        let mut c_base = crate::conductor::sha256::Sha256::new();
        c_base.update(prefix);
        let mut c_a = c_base.clone();
        let mut c_b = c_base.clone();
        c_a.update(&[]);
        c_a.update(suffix_a);
        c_b.update(suffix_b);
        assert_eq!(c_base.finish(), reference(prefix));
        assert_eq!(c_a.finish(), reference(&combined_a));
        assert_eq!(c_b.finish(), reference(&combined_b));
    }
}
