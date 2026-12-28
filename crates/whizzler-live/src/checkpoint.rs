//! Versioned, BLAKE3-verified state checkpoints for cross-process True Restart handoffs.
//!
//! Wire format (`WZC1`):
//! - `[0..4]`   magic `b"WZC1"`
//! - `[4..8]`   `schema_version: u32` (little-endian)
//! - `[8..16]`  `generation: u64` (little-endian)
//! - `[16..20]` `payload_len: u32` (little-endian, max 64 MiB)
//! - `[20..52]` `blake3` digest over header prefix `[0..20]` concatenated with `payload`
//! - `[52..]`   `payload` bytes

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Environment variable set on a successor process when a checkpoint file is available.
pub const CHECKPOINT_PATH_ENV: &str = "WHIZZLER_CHECKPOINT_PATH";

/// Magic bytes identifying a Whizzler versioned checkpoint blob.
pub const CHECKPOINT_MAGIC: &[u8; 4] = b"WZC1";

const HEADER_PREFIX_LEN: usize = 20;
const HASH_LEN: usize = 32;
const HEADER_LEN: usize = HEADER_PREFIX_LEN + HASH_LEN;

/// Maximum serialized payload size accepted (64 MiB).
pub const MAX_CHECKPOINT_BYTES: usize = 64 * 1024 * 1024;

/// A versioned, integrity-checked cross-process state snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub schema_version: u32,
    pub generation: u64,
    pub payload: Vec<u8>,
}

impl Checkpoint {
    /// Creates a new checkpoint envelope.
    pub fn new(schema_version: u32, generation: u64, payload: Vec<u8>) -> Self {
        Self {
            schema_version,
            generation,
            payload,
        }
    }

    /// Encodes the checkpoint into the `WZC1` binary wire format with a BLAKE3 digest.
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        if self.payload.len() > MAX_CHECKPOINT_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "checkpoint payload {} bytes exceeds {} byte limit",
                    self.payload.len(),
                    MAX_CHECKPOINT_BYTES
                ),
            ));
        }
        let payload_len = u32::try_from(self.payload.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "checkpoint payload length overflow")
        })?;

        let mut prefix = [0u8; HEADER_PREFIX_LEN];
        prefix[0..4].copy_from_slice(CHECKPOINT_MAGIC);
        prefix[4..8].copy_from_slice(&self.schema_version.to_le_bytes());
        prefix[8..16].copy_from_slice(&self.generation.to_le_bytes());
        prefix[16..20].copy_from_slice(&payload_len.to_le_bytes());

        let mut hasher = blake3::Hasher::new();
        hasher.update(&prefix);
        hasher.update(&self.payload);
        let digest = hasher.finalize();

        let mut out = Vec::with_capacity(HEADER_LEN + self.payload.len());
        out.extend_from_slice(&prefix);
        out.extend_from_slice(digest.as_bytes());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Decodes and integrity-checks a `WZC1` binary checkpoint.
    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() < HEADER_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated checkpoint header",
            ));
        }
        if &bytes[0..4] != CHECKPOINT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid checkpoint magic (expected WZC1)",
            ));
        }
        let schema_version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let generation = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let payload_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        if payload_len > MAX_CHECKPOINT_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint payload exceeds maximum size",
            ));
        }
        let expected_total = HEADER_LEN
            .checked_add(payload_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "checkpoint size overflow"))?;
        if bytes.len() != expected_total {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "checkpoint length mismatch: expected {expected_total} bytes, got {}",
                    bytes.len()
                ),
            ));
        }
        let payload = &bytes[HEADER_LEN..];
        let mut hasher = blake3::Hasher::new();
        hasher.update(&bytes[..HEADER_PREFIX_LEN]);
        hasher.update(payload);
        let actual = hasher.finalize();
        if actual.as_bytes() != &bytes[HEADER_PREFIX_LEN..HEADER_LEN] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint BLAKE3 checksum mismatch",
            ));
        }
        Ok(Self {
            schema_version,
            generation,
            payload: payload.to_vec(),
        })
    }

    /// Atomically writes the checkpoint to `path` with owner-private permissions (`0600` on Unix).
    pub fn write_atomic(&self, path: &Path) -> io::Result<()> {
        let encoded = self.encode()?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("checkpoint");
        let tmp = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));

        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp)?
        };
        #[cfg(not(unix))]
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;

        if let Err(err) = file.write_all(&encoded).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        drop(file);
        if let Err(err) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        Ok(())
    }

    /// Reads and validates a checkpoint file from disk, refusing symlinks and oversized files.
    pub fn read_from_file(path: &Path) -> io::Result<Self> {
        let meta = fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "checkpoint path is not a regular file",
            ));
        }
        let max_file = (HEADER_LEN + MAX_CHECKPOINT_BYTES) as u64;
        if meta.len() > max_file {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint file exceeds maximum allowed size",
            ));
        }
        let mut raw = Vec::with_capacity(meta.len() as usize);
        File::open(path)?
            .take(max_file + 1)
            .read_to_end(&mut raw)?;
        Self::decode(&raw)
    }

    /// Loads and validates a checkpoint from `WHIZZLER_CHECKPOINT_PATH`, failing closed if
    /// the schema version does not match `expected_schema`.
    ///
    /// Returns `Ok(None)` when `WHIZZLER_CHECKPOINT_PATH` is unset or empty.
    pub fn load_from_env(expected_schema: u32) -> io::Result<Option<Self>> {
        let Some(path) = std::env::var_os(CHECKPOINT_PATH_ENV).filter(|v| !v.is_empty()) else {
            return Ok(None);
        };
        let ckpt = Self::read_from_file(&PathBuf::from(path))?;
        if ckpt.schema_version != expected_schema {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "checkpoint schema mismatch: expected v{expected_schema}, got v{}",
                    ckpt.schema_version
                ),
            ));
        }
        Ok(Some(ckpt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_roundtrip_and_tamper_rejection() {
        let original = Checkpoint::new(3, 42, b"draft: ship it".to_vec());
        let mut encoded = original.encode().unwrap();
        assert_eq!(Checkpoint::decode(&encoded).unwrap(), original);

        // Flip one payload byte -> checksum must reject.
        let last = encoded.len() - 1;
        encoded[last] ^= 0x01;
        let err = Checkpoint::decode(&encoded).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("checksum"));

        // Bad magic -> reject.
        let mut bad_magic = original.encode().unwrap();
        bad_magic[0] = b'X';
        assert!(Checkpoint::decode(&bad_magic).is_err());

        // Trailing bytes -> reject.
        let mut trailing = original.encode().unwrap();
        trailing.push(0);
        assert!(Checkpoint::decode(&trailing).is_err());
    }

    #[test]
    fn checkpoint_atomic_file_roundtrip_and_permissions() {
        let dir = std::env::temp_dir().join(format!(
            "wz-ckpt-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("state.wzc1");
        let ckpt = Checkpoint::new(7, 2, b"{\"count\":99}".to_vec());
        ckpt.write_atomic(&path).unwrap();
        let loaded = Checkpoint::read_from_file(&path).unwrap();
        assert_eq!(loaded, ckpt);

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let mode = fs::metadata(&path).unwrap().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
