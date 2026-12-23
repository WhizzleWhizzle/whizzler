//! Streaming SHA-1 backed by the audited `sha1` crate for Git object ids and the
//! index checksum. SHA-1 is used here only to match what Git computes, never for security.

use sha1::{Digest as _, Sha1};

/// Streaming SHA-1 state delegating to `sha1::Sha1`.
pub(crate) struct GitSha1 {
    inner: Sha1,
}

impl GitSha1 {
    pub(crate) fn new() -> GitSha1 {
        GitSha1 { inner: Sha1::new() }
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    pub(crate) fn finish(self) -> [u8; 20] {
        self.inner.finalize().into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SHA-1 of one buffer.
    fn sha1_of(data: &[u8]) -> [u8; 20] {
        let mut hasher = GitSha1::new();
        hasher.update(data);
        hasher.finish()
    }

    fn hex(bytes: &[u8]) -> String {
        wz_runtime::conductor::sha256::hex(bytes)
    }

    #[test]
    fn gitsha1_known_vectors() {
        assert_eq!(hex(&sha1_of(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(&sha1_of(b"abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
        // Git's id of an empty blob.
        assert_eq!(hex(&sha1_of(b"blob 0\0")), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
        let million = vec![b'a'; 1_000_000];
        let mut h = GitSha1::new();
        for chunk in million.chunks(997) {
            h.update(chunk);
        }
        assert_eq!(hex(&h.finish()), "34aa973cd4c4daa4f61eeb2bdbad27316534016f");
    }
}
