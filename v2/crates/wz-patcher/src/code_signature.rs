//! Incremental Mach-O `LC_CODE_SIGNATURE` (`CS_SuperBlob` / `CS_CodeDirectory`)
//! SHA-256 page-hash updater for Apple Silicon ad-hoc signatures.
//!
//! When `arm64_macho.rs` modifies a few pages of an already ad-hoc-signed Mach-O
//! executable in-place (without shifting `__LINKEDIT` or changing file size),
//! recomputing only the dirty 4 KiB page hashes directly inside the existing
//! `CodeDirectory` avoids spawning `/usr/bin/codesign` (which re-hashes every
//! page of a large binary).
//!
//! Strictly fail-closed: any non-ad-hoc signature, non-SHA-256 hash type,
//! scatter vector, or out-of-range dirty byte returns `Err` so the caller falls
//! back to `/usr/bin/codesign --force --sign -`.

use object::macho;
use wz_runtime::hash::Sha256Hasher;

const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xfade_0cc0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xfade_0c02;
const CSSLOT_CODEDIRECTORY: u32 = 0x0000_0000;
const CSSLOT_ALTERNATE_MIN: u32 = 0x0000_1000;
const CSSLOT_ALTERNATE_MAX: u32 = 0x0000_1005;
const CSSLOT_CMS_SIGNATURE: u32 = 0x0001_0000;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_HASHTYPE_SHA256: u8 = 2;

#[inline]
fn read_be_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("codesign: out-of-bounds u32 at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_be_bytes(b))
}

#[inline]
fn read_be_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("codesign: out-of-bounds u64 at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_be_bytes(b))
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("codesign: out-of-bounds le32 at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

/// Validated ad-hoc SHA-256 `CodeDirectory` descriptor inside a Mach-O binary.
#[derive(Debug, Clone)]
pub(crate) struct CodeDirInfo {
    /// File offset of the first code-page hash slot (`cd_off + hashOffset`).
    pub hashes_fileoff: usize,
    pub n_code_slots: usize,
    pub code_limit: usize,
    pub page_shift: u32,
}

/// Locate and validate all `CodeDirectory` blobs in a Mach-O 64-bit executable's
/// `LC_CODE_SIGNATURE` load command. Fails closed if the binary is not ad-hoc
/// signed with SHA-256 page hashes.
pub(crate) fn parse_code_directories(buf: &[u8]) -> Result<Vec<CodeDirInfo>, String> {
    if buf.len() < 32 || read_le_u32(buf, 0)? != macho::MH_MAGIC_64 {
        return Err("codesign: not a 64-bit little-endian Mach-O".into());
    }
    let ncmds = read_le_u32(buf, 16)? as usize;
    let sizeofcmds = read_le_u32(buf, 20)? as usize;
    if 32 + sizeofcmds > buf.len() {
        return Err("codesign: load commands exceed file length".into());
    }

    let mut sig_off = None;
    let mut sig_size = 0usize;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        if cmdsize < 8 || pos + cmdsize > 32 + sizeofcmds {
            return Err("codesign: invalid load command".into());
        }
        if cmd == macho::LC_CODE_SIGNATURE {
            if cmdsize < 16 {
                return Err("codesign: truncated LC_CODE_SIGNATURE".into());
            }
            sig_off = Some(read_le_u32(buf, pos + 8)? as usize);
            sig_size = read_le_u32(buf, pos + 12)? as usize;
            break;
        }
        pos += cmdsize;
    }

    let dataoff = sig_off.ok_or_else(|| "codesign: no LC_CODE_SIGNATURE".to_string())?;
    if sig_size < 12 || dataoff + sig_size > buf.len() {
        return Err("codesign: LC_CODE_SIGNATURE out of bounds".into());
    }

    if read_be_u32(buf, dataoff)? != CSMAGIC_EMBEDDED_SIGNATURE {
        return Err("codesign: not an embedded SuperBlob".into());
    }
    let sb_len = read_be_u32(buf, dataoff + 4)? as usize;
    let count = read_be_u32(buf, dataoff + 8)? as usize;
    if sb_len > sig_size || 12 + count * 8 > sb_len {
        return Err("codesign: truncated SuperBlob".into());
    }

    let mut dirs = Vec::new();
    for i in 0..count {
        let idx_off = dataoff + 12 + i * 8;
        let slot_type = read_be_u32(buf, idx_off)?;
        let blob_rel = read_be_u32(buf, idx_off + 4)? as usize;
        if blob_rel + 8 > sb_len {
            return Err("codesign: blob index out of bounds".into());
        }
        let blob_off = dataoff + blob_rel;
        if slot_type == CSSLOT_CMS_SIGNATURE {
            // An ad-hoc signature has either no CMS blob or an empty 8-byte wrapper.
            let cms_len = read_be_u32(buf, blob_off + 4)? as usize;
            if cms_len > 8 {
                return Err("codesign: binary has non-ad-hoc CMS signature".into());
            }
            continue;
        }
        if slot_type == CSSLOT_CODEDIRECTORY
            || (CSSLOT_ALTERNATE_MIN..=CSSLOT_ALTERNATE_MAX).contains(&slot_type)
        {
            dirs.push(parse_code_directory(buf, blob_off, dataoff + sb_len)?);
        }
    }

    if dirs.is_empty() {
        return Err("codesign: no CodeDirectory found".into());
    }
    Ok(dirs)
}

fn parse_code_directory(buf: &[u8], cd_off: usize, limit: usize) -> Result<CodeDirInfo, String> {
    if cd_off + 44 > limit {
        return Err("codesign: truncated CodeDirectory header".into());
    }
    if read_be_u32(buf, cd_off)? != CSMAGIC_CODEDIRECTORY {
        return Err("codesign: invalid CodeDirectory magic".into());
    }
    let cd_len = read_be_u32(buf, cd_off + 4)? as usize;
    if cd_off + cd_len > limit {
        return Err("codesign: CodeDirectory exceeds SuperBlob".into());
    }
    let version = read_be_u32(buf, cd_off + 8)?;
    let flags = read_be_u32(buf, cd_off + 12)?;
    if (flags & CS_ADHOC) == 0 {
        return Err(format!(
            "codesign: CodeDirectory is not ad-hoc (flags={flags:#x})"
        ));
    }
    let hash_offset = read_be_u32(buf, cd_off + 16)? as usize;
    let n_code_slots = read_be_u32(buf, cd_off + 28)? as usize;
    let code_limit_32 = read_be_u32(buf, cd_off + 32)? as usize;
    let hash_size = buf[cd_off + 36];
    let hash_type = buf[cd_off + 37];
    let page_shift = buf[cd_off + 39] as u32;

    if hash_type != CS_HASHTYPE_SHA256 || hash_size != 32 {
        return Err(format!(
            "codesign: unsupported hash type={hash_type} size={hash_size}"
        ));
    }
    if !(12..=16).contains(&page_shift) {
        return Err(format!("codesign: unsupported page_shift={page_shift}"));
    }
    if version >= 0x20100 && cd_len >= 48 {
        let scatter_offset = read_be_u32(buf, cd_off + 44)?;
        if scatter_offset != 0 {
            return Err("codesign: scatter vectors are not supported".into());
        }
    }
    let code_limit = if code_limit_32 != 0 {
        code_limit_32
    } else if version >= 0x20300 && cd_len >= 56 {
        read_be_u64(buf, cd_off + 48)? as usize
    } else {
        return Err("codesign: missing codeLimit".into());
    };
    if code_limit > cd_off {
        return Err("codesign: codeLimit overlaps CodeDirectory".into());
    }
    let hashes_fileoff = cd_off + hash_offset;
    let hashes_end = hashes_fileoff
        .checked_add(n_code_slots.saturating_mul(32))
        .ok_or_else(|| "codesign: hash table overflow".to_string())?;
    if hashes_end > cd_off + cd_len {
        return Err("codesign: hash slots exceed CodeDirectory".into());
    }
    let page_size = 1usize << page_shift;
    let expected_slots = code_limit.div_ceil(page_size);
    if n_code_slots < expected_slots {
        return Err("codesign: too few code slots for codeLimit".into());
    }
    Ok(CodeDirInfo {
        hashes_fileoff,
        n_code_slots,
        code_limit,
        page_shift,
    })
}

/// Recompute SHA-256 hashes ONLY for the pages intersecting `dirty_ranges`
/// (`(file_offset, byte_len)`) using `pread`/`pwrite` on `file` and write them
/// directly into each `CodeDirectory`.
pub(crate) fn update_dirty_pages_file(
    file: &std::fs::File,
    dirs: &[CodeDirInfo],
    dirty_ranges: &[(usize, usize)],
) -> Result<usize, String> {
    use std::os::unix::fs::FileExt;
    let mut updated_hashes = 0usize;
    let mut page_buf = Vec::new();
    for dir in dirs {
        let mut dirty_pages: Vec<usize> = Vec::new();
        for &(off, len) in dirty_ranges {
            if len == 0 {
                continue;
            }
            let end = off
                .checked_add(len)
                .ok_or_else(|| "codesign: dirty range overflow".to_string())?;
            if end > dir.code_limit {
                return Err(format!(
                    "codesign: dirty range {off:#x}..{end:#x} exceeds codeLimit {:#x}",
                    dir.code_limit
                ));
            }
            let first = off >> dir.page_shift;
            let last = (end - 1) >> dir.page_shift;
            for p in first..=last {
                if p >= dir.n_code_slots {
                    return Err(format!(
                        "codesign: page {p} >= nCodeSlots {}",
                        dir.n_code_slots
                    ));
                }
                dirty_pages.push(p);
            }
        }
        dirty_pages.sort_unstable();
        dirty_pages.dedup();
        let page_size = 1usize << dir.page_shift;
        for p in dirty_pages {
            let start = p << dir.page_shift;
            let end = (start + page_size).min(dir.code_limit);
            let len = end - start;
            page_buf.resize(len, 0);
            file.read_exact_at(&mut page_buf, start as u64)
                .map_err(|e| format!("codesign: pread page {p}: {e}"))?;
            let digest = sha256(&page_buf);
            let slot_off = (dir.hashes_fileoff + p * 32) as u64;
            file.write_all_at(&digest, slot_off)
                .map_err(|e| format!("codesign: pwrite slot {p}: {e}"))?;
            updated_hashes += 1;
        }
    }
    Ok(updated_hashes)
}

/// SHA-256 of one code page via `wz_runtime::hash::Sha256Hasher` (audited `sha2`).
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256Hasher::new();
    hasher.update(data);
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        let hex = |b: [u8; 32]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        assert_eq!(
            hex(sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
