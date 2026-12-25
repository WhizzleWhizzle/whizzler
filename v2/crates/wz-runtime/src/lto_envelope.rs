//! Fresh versioned LTO bundle container (`WZLT` v1) with BLAKE3 integrity verification
//! and bounds-checked zero-panic decoding.

use std::fmt;

use crate::hash::{self, Digest};

/// 4-byte `WZLT` envelope magic.
pub const WZLT_MAGIC: [u8; 4] = *b"WZLT";
/// Supported `WZLT` format version (`1`).
pub const WZLT_VERSION_1: u16 = 1;
/// Canonical 8-byte prefix (`b"WZLT"` + LE version `1` + LE flags `0`).
pub const WZLT_PREFIX_V1: [u8; 8] = *b"WZLT\x01\x00\x00\x00";
/// Fixed `WZLT` v1 header size in bytes (`4 + 2 + 2 + 4 + 8 + 32 = 52`).
pub const WZLT_HEADER_SIZE: usize = 52;
/// Fixed per-record header size in bytes (`4 + 4 + 8 = 16`).
pub const WZLT_RECORD_HEADER_SIZE: usize = 16;

/// Typed payload kinds inside a `WZLT` v1 LTO bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RecordKind {
    /// Serialized `WZIR` v1 bitcode module payload.
    WzirBitcode = 1,
    /// Target triple, ABI, and compiler fingerprint metadata.
    TargetMeta = 2,
    /// Link-time defined/undefined/address-significant symbol summary.
    SymbolSummary = 3,
    /// Linker flags, libraries, and section directives.
    LinkerDirectives = 4,
    /// Embedded native object file (ELF64 / Mach-O 64 / PE-COFF 64).
    NativeObjectFallback = 5,
    /// JSON module-level symbol summary for `wz-mir` ThinLTO / cross-crate indexing.
    /// Kept distinct from [`Self::SymbolSummary`] (binary `WZSY` v1 format).
    ModuleSummary = 6,
    /// Compact binary reachability summary (`WZRS` v1) with string-table-indexed
    /// definitions, aliases, roots, and outgoing symbol edges for lazy `.rlib` pruning.
    /// Kept distinct from [`Self::SymbolSummary`] (binary `WZSY` v1 format).
    ReachSummary = 7,
}

impl RecordKind {
    /// Converts a raw wire `u32` kind tag into [`RecordKind`].
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::WzirBitcode),
            2 => Some(Self::TargetMeta),
            3 => Some(Self::SymbolSummary),
            4 => Some(Self::LinkerDirectives),
            5 => Some(Self::NativeObjectFallback),
            6 => Some(Self::ModuleSummary),
            7 => Some(Self::ReachSummary),
            _ => None,
        }
    }
}

/// Typed errors returned by `WZLT` v1 encoding and decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LtoEnvelopeError {
    TooShort {
        actual: usize,
        min: usize,
    },
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u16),
    PayloadLengthMismatch {
        declared: u64,
        actual: usize,
    },
    ChecksumMismatch {
        expected: Digest,
        actual: Digest,
    },
    TooManyRecords {
        declared: u32,
        max_possible: usize,
    },
    UnknownRecordKind {
        index: u32,
        raw_kind: u32,
    },
    TruncatedRecordHeader {
        index: u32,
        offset: usize,
        remaining: usize,
    },
    TruncatedRecordPayload {
        index: u32,
        declared_len: u64,
        remaining: usize,
    },
    TrailingBytes {
        consumed: usize,
        total: usize,
    },
    RecordCountOverflow(usize),
    PayloadSizeOverflow,
}

impl fmt::Display for LtoEnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { actual, min } => {
                write!(f, "WZLT envelope too short: {actual} bytes (minimum {min})")
            }
            Self::InvalidMagic(magic) => {
                write!(f, "invalid WZLT magic bytes: {magic:02x?}")
            }
            Self::UnsupportedVersion(ver) => {
                write!(f, "unsupported WZLT version {ver} (expected {WZLT_VERSION_1})")
            }
            Self::PayloadLengthMismatch { declared, actual } => {
                write!(
                    f,
                    "WZLT payload length mismatch: header declared {declared} bytes, buffer has {actual}"
                )
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "WZLT BLAKE3 integrity check failed: expected {}, got {}",
                    hash::hex_of(expected),
                    hash::hex_of(actual)
                )
            }
            Self::TooManyRecords {
                declared,
                max_possible,
            } => {
                write!(
                    f,
                    "WZLT record count {declared} exceeds maximum possible {max_possible} for payload size"
                )
            }
            Self::UnknownRecordKind { index, raw_kind } => {
                write!(f, "WZLT record {index} has unknown kind tag {raw_kind}")
            }
            Self::TruncatedRecordHeader {
                index,
                offset,
                remaining,
            } => {
                write!(
                    f,
                    "WZLT record {index} header truncated at payload offset {offset} ({remaining} bytes left)"
                )
            }
            Self::TruncatedRecordPayload {
                index,
                declared_len,
                remaining,
            } => {
                write!(
                    f,
                    "WZLT record {index} payload truncated: declared {declared_len} bytes, only {remaining} remain"
                )
            }
            Self::TrailingBytes { consumed, total } => {
                write!(
                    f,
                    "WZLT payload has trailing unparsed bytes: consumed {consumed} of {total}"
                )
            }
            Self::RecordCountOverflow(n) => {
                write!(f, "WZLT builder record count {n} exceeds u32::MAX")
            }
            Self::PayloadSizeOverflow => {
                write!(f, "WZLT builder payload byte length overflowed")
            }
        }
    }
}

impl std::error::Error for LtoEnvelopeError {}

/// Zero-copy borrowed reference to a single record inside a decoded `WZLT` v1 envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LtoRecordRef<'a> {
    pub kind: RecordKind,
    pub flags: u32,
    pub payload: &'a [u8],
}

/// Decoded zero-copy view of a verified `WZLT` v1 LTO envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LtoEnvelopeRef<'a> {
    version: u16,
    flags: u16,
    digest: Digest,
    records: Vec<LtoRecordRef<'a>>,
}

impl<'a> LtoEnvelopeRef<'a> {
    fn parse_header(bytes: &'a [u8]) -> Result<(u16, u32, Digest, &'a [u8]), LtoEnvelopeError> {
        if bytes.len() < WZLT_HEADER_SIZE {
            return Err(LtoEnvelopeError::TooShort {
                actual: bytes.len(),
                min: WZLT_HEADER_SIZE,
            });
        }

        let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if magic != WZLT_MAGIC {
            return Err(LtoEnvelopeError::InvalidMagic(magic));
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != WZLT_VERSION_1 {
            return Err(LtoEnvelopeError::UnsupportedVersion(version));
        }

        let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
        let record_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let declared_payload_len = u64::from_le_bytes([
            bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
        ]);

        let mut expected_digest = [0u8; 32];
        expected_digest.copy_from_slice(&bytes[20..52]);

        let payload = &bytes[WZLT_HEADER_SIZE..];
        if declared_payload_len != payload.len() as u64 {
            return Err(LtoEnvelopeError::PayloadLengthMismatch {
                declared: declared_payload_len,
                actual: payload.len(),
            });
        }

        // Guard against unbounded pre-allocation / record walks before scanning records.
        let max_possible = payload.len() / WZLT_RECORD_HEADER_SIZE;
        if (record_count as usize) > max_possible {
            return Err(LtoEnvelopeError::TooManyRecords {
                declared: record_count,
                max_possible,
            });
        }

        Ok((flags, record_count, expected_digest, payload))
    }

    fn parse_next_record(
        payload: &'a [u8],
        cursor: &mut usize,
        index: u32,
    ) -> Result<LtoRecordRef<'a>, LtoEnvelopeError> {
        let remaining = payload.len().saturating_sub(*cursor);
        if remaining < WZLT_RECORD_HEADER_SIZE {
            return Err(LtoEnvelopeError::TruncatedRecordHeader {
                index,
                offset: *cursor,
                remaining,
            });
        }

        let hdr = &payload[*cursor..*cursor + WZLT_RECORD_HEADER_SIZE];
        let raw_kind = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let rec_flags = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let rec_len_u64 = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]);
        *cursor += WZLT_RECORD_HEADER_SIZE;

        let kind = RecordKind::from_u32(raw_kind)
            .ok_or(LtoEnvelopeError::UnknownRecordKind { index, raw_kind })?;

        let data_remaining = payload.len().saturating_sub(*cursor);
        let rec_len = usize::try_from(rec_len_u64).map_err(|_| {
            LtoEnvelopeError::TruncatedRecordPayload {
                index,
                declared_len: rec_len_u64,
                remaining: data_remaining,
            }
        })?;
        let end = cursor
            .checked_add(rec_len)
            .filter(|&e| e <= payload.len())
            .ok_or(LtoEnvelopeError::TruncatedRecordPayload {
                index,
                declared_len: rec_len_u64,
                remaining: data_remaining,
            })?;

        let rec = LtoRecordRef {
            kind,
            flags: rec_flags,
            payload: &payload[*cursor..end],
        };
        *cursor = end;
        Ok(rec)
    }

    /// Fast header-only lookup for the first record matching `target_kind`.
    ///
    /// Validates the `WZLT` v1 magic, version, total payload length, and per-record
    /// bounds without hashing or allocating over unrelated large records such as
    /// `WzirBitcode`. Callers that later decode the full envelope via [`Self::decode`]
    /// still perform full BLAKE3 integrity verification over the entire payload.
    pub fn find_record_header_only(
        bytes: &'a [u8],
        target_kind: RecordKind,
    ) -> Result<Option<(u16, LtoRecordRef<'a>)>, LtoEnvelopeError> {
        let (flags, record_count, _digest, payload) = Self::parse_header(bytes)?;
        let mut cursor = 0usize;
        for idx in 0..record_count {
            let rec = Self::parse_next_record(payload, &mut cursor, idx)?;
            if rec.kind == target_kind {
                return Ok(Some((flags, rec)));
            }
        }
        if cursor != payload.len() {
            return Err(LtoEnvelopeError::TrailingBytes {
                consumed: cursor,
                total: payload.len(),
            });
        }
        Ok(None)
    }

    /// Reads the 32-byte BLAKE3 payload digest stored in the `WZLT` v1 header
    /// (`bytes[20..52]`) without re-hashing the payload.
    ///
    /// Returns `None` if `bytes` fails `WZLT` v1 header validation (length, magic,
    /// version, payload length, or record count bounds).
    pub fn header_digest(bytes: &'a [u8]) -> Option<Digest> {
        let (_, _, digest, _) = Self::parse_header(bytes).ok()?;
        Some(digest)
    }

    /// Decodes and verifies a `WZLT` v1 envelope with strict bounds and BLAKE3 integrity checks.
    pub fn decode(bytes: &'a [u8]) -> Result<Self, LtoEnvelopeError> {
        let (flags, record_count, expected_digest, payload) = Self::parse_header(bytes)?;

        let actual_digest = hash::blake3_bytes(payload);
        if !hash::matches(&expected_digest, &actual_digest) {
            return Err(LtoEnvelopeError::ChecksumMismatch {
                expected: expected_digest,
                actual: actual_digest,
            });
        }

        let mut records = Vec::with_capacity(record_count as usize);
        let mut cursor = 0usize;
        for idx in 0..record_count {
            records.push(Self::parse_next_record(payload, &mut cursor, idx)?);
        }

        if cursor != payload.len() {
            return Err(LtoEnvelopeError::TrailingBytes {
                consumed: cursor,
                total: payload.len(),
            });
        }

        Ok(Self {
            version: WZLT_VERSION_1,
            flags,
            digest: expected_digest,
            records,
        })
    }

    /// Returns the envelope format version (`1`).
    pub fn version(&self) -> u16 {
        self.version
    }

    /// Returns the envelope header flags.
    pub fn flags(&self) -> u16 {
        self.flags
    }

    /// Returns the verified BLAKE3 digest of the payload region (`bytes[52..]`).
    pub fn digest(&self) -> Digest {
        self.digest
    }

    /// Returns all records in wire order.
    pub fn records(&self) -> &[LtoRecordRef<'a>] {
        &self.records
    }

    /// Iterates over all records matching `kind`.
    pub fn records_of_kind(&self, kind: RecordKind) -> impl Iterator<Item = &LtoRecordRef<'a>> {
        self.records.iter().filter(move |r| r.kind == kind)
    }

    /// Returns the first record matching `kind`, if any.
    pub fn first_of_kind(&self, kind: RecordKind) -> Option<&LtoRecordRef<'a>> {
        self.records.iter().find(|r| r.kind == kind)
    }
}

#[derive(Debug, Clone)]
struct OwnedRecord {
    kind: RecordKind,
    flags: u32,
    payload: Vec<u8>,
}

/// Owned builder for encoding deterministic `WZLT` v1 LTO envelopes.
#[derive(Debug, Clone, Default)]
pub struct LtoEnvelopeBuilder {
    flags: u16,
    records: Vec<OwnedRecord>,
}

impl LtoEnvelopeBuilder {
    /// Creates an empty `WZLT` v1 envelope builder with flags = `0`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty `WZLT` v1 envelope builder with explicit header flags.
    pub fn with_flags(flags: u16) -> Self {
        Self {
            flags,
            records: Vec::new(),
        }
    }

    /// Appends a length-prefixed record to the envelope.
    pub fn add_record(
        &mut self,
        kind: RecordKind,
        flags: u32,
        payload: impl Into<Vec<u8>>,
    ) -> &mut Self {
        self.records.push(OwnedRecord {
            kind,
            flags,
            payload: payload.into(),
        });
        self
    }

    /// Encodes all added records into a verified `WZLT` v1 byte stream.
    pub fn encode(&self) -> Result<Vec<u8>, LtoEnvelopeError> {
        let record_count = u32::try_from(self.records.len())
            .map_err(|_| LtoEnvelopeError::RecordCountOverflow(self.records.len()))?;

        let mut payload_len = 0usize;
        for rec in &self.records {
            payload_len = payload_len
                .checked_add(WZLT_RECORD_HEADER_SIZE)
                .and_then(|n| n.checked_add(rec.payload.len()))
                .ok_or(LtoEnvelopeError::PayloadSizeOverflow)?;
        }

        let total_len = WZLT_HEADER_SIZE
            .checked_add(payload_len)
            .ok_or(LtoEnvelopeError::PayloadSizeOverflow)?;

        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&WZLT_MAGIC);
        out.extend_from_slice(&WZLT_VERSION_1.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&record_count.to_le_bytes());
        out.extend_from_slice(&(payload_len as u64).to_le_bytes());
        // Placeholder for 32-byte BLAKE3 checksum at offsets 20..52.
        out.extend_from_slice(&[0u8; 32]);

        for rec in &self.records {
            out.extend_from_slice(&(rec.kind as u32).to_le_bytes());
            out.extend_from_slice(&rec.flags.to_le_bytes());
            out.extend_from_slice(&(rec.payload.len() as u64).to_le_bytes());
            out.extend_from_slice(&rec.payload);
        }

        debug_assert_eq!(out.len(), total_len);
        let digest = hash::blake3_bytes(&out[WZLT_HEADER_SIZE..]);
        out[20..52].copy_from_slice(&digest);
        Ok(out)
    }
}

/// Quick prefix probe checking whether `bytes` begins with `WZLT` v1 header magic + version.
pub fn is_wzlt_v1(bytes: &[u8]) -> bool {
    bytes.len() >= 6
        && bytes[0..4] == WZLT_MAGIC
        && u16::from_le_bytes([bytes[4], bytes[5]]) == WZLT_VERSION_1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_encode_and_decode_wzlt_v1() {
        let mut builder = LtoEnvelopeBuilder::new();
        builder
            .add_record(RecordKind::TargetMeta, 0, b"aarch64-apple-darwin".to_vec())
            .add_record(RecordKind::WzirBitcode, 3, vec![1, 2, 3, 4, 5])
            .add_record(RecordKind::LinkerDirectives, 0, b"-lSystem".to_vec());

        let encoded = builder.encode().unwrap();
        assert_eq!(&encoded[0..8], &WZLT_PREFIX_V1);
        assert!(is_wzlt_v1(&encoded));

        let decoded = LtoEnvelopeRef::decode(&encoded).unwrap();
        assert_eq!(decoded.version(), 1);
        assert_eq!(decoded.flags(), 0);
        assert_eq!(decoded.records().len(), 3);
        assert_eq!(
            decoded.first_of_kind(RecordKind::TargetMeta).unwrap().payload,
            b"aarch64-apple-darwin"
        );
        assert_eq!(
            decoded.first_of_kind(RecordKind::WzirBitcode).unwrap().flags,
            3
        );
        assert_eq!(
            decoded.first_of_kind(RecordKind::WzirBitcode).unwrap().payload,
            &[1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn rejects_corrupted_truncated_and_malicious_envelopes_without_panicking() {
        // Too short.
        assert!(matches!(
            LtoEnvelopeRef::decode(&[0u8; 10]),
            Err(LtoEnvelopeError::TooShort { actual: 10, min: 52 })
        ));

        // Bad magic.
        let mut bad_magic = LtoEnvelopeBuilder::new().encode().unwrap();
        bad_magic[0] = b'X';
        assert!(matches!(
            LtoEnvelopeRef::decode(&bad_magic),
            Err(LtoEnvelopeError::InvalidMagic(_))
        ));

        // Bad version.
        let mut bad_ver = LtoEnvelopeBuilder::new().encode().unwrap();
        bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(
            LtoEnvelopeRef::decode(&bad_ver),
            Err(LtoEnvelopeError::UnsupportedVersion(2))
        );

        // Tampered payload byte -> BLAKE3 mismatch.
        let mut builder = LtoEnvelopeBuilder::new();
        builder.add_record(RecordKind::WzirBitcode, 0, b"hello world".to_vec());
        let mut tampered = builder.encode().unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 0xFF;
        assert!(matches!(
            LtoEnvelopeRef::decode(&tampered),
            Err(LtoEnvelopeError::ChecksumMismatch { .. })
        ));

        // Truncated envelope -> PayloadLengthMismatch.
        let valid = builder.encode().unwrap();
        assert!(matches!(
            LtoEnvelopeRef::decode(&valid[..valid.len() - 1]),
            Err(LtoEnvelopeError::PayloadLengthMismatch { .. })
        ));

        // Crafted record_count = u32::MAX with matching BLAKE3 digest -> fails cleanly with TooManyRecords (zero OOM!).
        let mut crafted = vec![0u8; WZLT_HEADER_SIZE];
        crafted[0..4].copy_from_slice(&WZLT_MAGIC);
        crafted[4..6].copy_from_slice(&WZLT_VERSION_1.to_le_bytes());
        crafted[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        let empty_digest = hash::blake3_bytes(&[]);
        crafted[20..52].copy_from_slice(&empty_digest);
        assert_eq!(
            LtoEnvelopeRef::decode(&crafted),
            Err(LtoEnvelopeError::TooManyRecords {
                declared: u32::MAX,
                max_possible: 0
            })
        );

        // Crafted unknown record kind with valid checksum.
        let mut bad_kind_payload = Vec::new();
        bad_kind_payload.extend_from_slice(&99u32.to_le_bytes());
        bad_kind_payload.extend_from_slice(&0u32.to_le_bytes());
        bad_kind_payload.extend_from_slice(&0u64.to_le_bytes());
        let mut bad_kind_env = Vec::new();
        bad_kind_env.extend_from_slice(&WZLT_MAGIC);
        bad_kind_env.extend_from_slice(&WZLT_VERSION_1.to_le_bytes());
        bad_kind_env.extend_from_slice(&0u16.to_le_bytes());
        bad_kind_env.extend_from_slice(&1u32.to_le_bytes());
        bad_kind_env.extend_from_slice(&(bad_kind_payload.len() as u64).to_le_bytes());
        bad_kind_env.extend_from_slice(&hash::blake3_bytes(&bad_kind_payload));
        bad_kind_env.extend_from_slice(&bad_kind_payload);
        assert_eq!(
            LtoEnvelopeRef::decode(&bad_kind_env),
            Err(LtoEnvelopeError::UnknownRecordKind {
                index: 0,
                raw_kind: 99
            })
        );

        // Crafted record declaring length beyond payload (with valid checksum).
        let mut oob_payload = Vec::new();
        oob_payload.extend_from_slice(&(RecordKind::WzirBitcode as u32).to_le_bytes());
        oob_payload.extend_from_slice(&0u32.to_le_bytes());
        oob_payload.extend_from_slice(&u64::MAX.to_le_bytes());
        let mut oob_env = Vec::new();
        oob_env.extend_from_slice(&WZLT_MAGIC);
        oob_env.extend_from_slice(&WZLT_VERSION_1.to_le_bytes());
        oob_env.extend_from_slice(&0u16.to_le_bytes());
        oob_env.extend_from_slice(&1u32.to_le_bytes());
        oob_env.extend_from_slice(&(oob_payload.len() as u64).to_le_bytes());
        oob_env.extend_from_slice(&hash::blake3_bytes(&oob_payload));
        oob_env.extend_from_slice(&oob_payload);
        assert_eq!(
            LtoEnvelopeRef::decode(&oob_env),
            Err(LtoEnvelopeError::TruncatedRecordPayload {
                index: 0,
                declared_len: u64::MAX,
                remaining: 0
            })
        );
    }

    #[test]
    fn find_record_header_only_skips_hashing_and_validates_bounds() {
        let mut builder = LtoEnvelopeBuilder::with_flags(0b10);
        builder
            .add_record(RecordKind::WzirBitcode, 0, vec![0xAA; 128])
            .add_record(RecordKind::ReachSummary, 1, b"WZRS_TEST".to_vec());
        let mut encoded = builder.encode().unwrap();

        // Flip a byte inside WzirBitcode: full decode fails BLAKE3, header-only lookup succeeds.
        encoded[WZLT_HEADER_SIZE + WZLT_RECORD_HEADER_SIZE] ^= 0xFF;
        assert!(matches!(
            LtoEnvelopeRef::decode(&encoded),
            Err(LtoEnvelopeError::ChecksumMismatch { .. })
        ));
        let (flags, rec) = LtoEnvelopeRef::find_record_header_only(&encoded, RecordKind::ReachSummary)
            .unwrap()
            .expect("ReachSummary should be found");
        assert_eq!(flags, 0b10);
        assert_eq!(rec.flags, 1);
        assert_eq!(rec.payload, b"WZRS_TEST");

        // Absent kind returns Ok(None).
        assert_eq!(
            LtoEnvelopeRef::find_record_header_only(&encoded, RecordKind::LinkerDirectives).unwrap(),
            None
        );

        // Truncated payload is rejected cleanly.
        assert!(matches!(
            LtoEnvelopeRef::find_record_header_only(
                &encoded[..encoded.len() - 1],
                RecordKind::ReachSummary,
            ),
            Err(LtoEnvelopeError::PayloadLengthMismatch { .. })
        ));
    }

    #[test]
    fn header_digest_matches_decoded_digest_without_rehashing() {
        let mut builder = LtoEnvelopeBuilder::new();
        builder.add_record(RecordKind::WzirBitcode, 0, vec![0x55; 64]);
        let mut encoded = builder.encode().unwrap();
        let expected = LtoEnvelopeRef::decode(&encoded).unwrap().digest();
        assert_eq!(LtoEnvelopeRef::header_digest(&encoded), Some(expected));

        // Mutating payload bytes does not change the header digest read (no re-hash).
        encoded[WZLT_HEADER_SIZE + WZLT_RECORD_HEADER_SIZE] ^= 0xFF;
        assert_eq!(LtoEnvelopeRef::header_digest(&encoded), Some(expected));

        // Invalid magic or truncated header returns None.
        assert_eq!(LtoEnvelopeRef::header_digest(b"WZIR\x02\x00\x00\x00"), None);
        assert_eq!(LtoEnvelopeRef::header_digest(&encoded[..encoded.len() - 1]), None);
    }
}
