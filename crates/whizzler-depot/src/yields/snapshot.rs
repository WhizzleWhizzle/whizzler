//! The `OUT_DIR` snapshot (§11.9.4, §11.9.6): capture into an entry's `outdir/`
//! and restore as an overlay.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use memchr::memmem;
use wz_runtime::conductor::sha256::Sha256;

use super::codec::SnapItem;
use super::watch::{Scene, TOKEN_MARK};
use super::Refusal;
use crate::cow::{clones_switched_off, duplicate_into, reflink_or_fail};
use crate::fsguard::{has_exec_bit, lexical_normalise, mint_owner_dirs, open_unfollowed, read_capped, erase_path, chmod_path};
use crate::hexkey::{digest_file, hash_of_bytes, HexKey, STREAM_CHUNK_BYTES};
use crate::ledger::rel_path_is_safe;

/// The whole snapshot may not exceed this.
pub(super) const SNAPSHOT_LIMIT_BYTES: u64 = 512 << 20;
/// Text files up to this size that mention `OUT_DIR` are stored with placeholders.
pub(super) const REWRITE_LIMIT_BYTES: u64 = 2 << 20;
const STORED_FILE_MODE: u32 = 0o600;
const STORED_EXEC_MODE: u32 = 0o700;
const STORED_DIR_MODE: u32 = 0o700;
const PERMISSION_BITS: u32 = 0o777;

#[cfg(unix)]
fn mode_of(meta: &std::fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    meta.permissions().mode() & PERMISSION_BITS
}

#[cfg(not(unix))]
fn mode_of(meta: &std::fs::Metadata) -> u32 {
    if meta.permissions().readonly() { 0o444 } else { 0o644 & PERMISSION_BITS }
}

#[cfg(unix)]
fn make_symlink(target: &str, at: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(target, at)
}

#[cfg(not(unix))]
fn make_symlink(_target: &str, _at: &Path) -> io::Result<()> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "symbolic links are not restored on this platform"))
}

/// Creates `path` exclusively (never through a symlink) with `mode` and returns the open file.
fn create_new_file(
    path: &Path,
    #[cfg_attr(not(unix), allow(unused_variables))] mode: u32,
) -> io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    opts.open(path)
}

/// Creates `path` exclusively (never through a symlink) with `bytes` and `mode`.
fn write_new(path: &Path, bytes: &[u8], mode: u32) -> io::Result<()> {
    let mut file = create_new_file(path, mode)?;
    file.write_all(bytes)?;
    drop(file);
    chmod_path(path, mode)
}

/// Single-pass streaming SHA-256 digest and needle scan over a regular file (never
/// following a final symlink). Keeps a `max_needle_len - 1` sliding overlap window so
/// needles split across chunk boundaries are detected identically to a full-file scan.
fn scan_and_digest_file(path: &Path, needles: &[&[u8]], max_bytes: u64) -> Result<(bool, HexKey, u64), Refusal> {
    let mut file = open_unfollowed(path).map_err(|_| Refusal::Unreadable)?;
    let meta = file.metadata().map_err(|_| Refusal::Unreadable)?;
    if !meta.is_file() {
        return Err(Refusal::Unreadable);
    }
    if meta.len() > max_bytes {
        return Err(Refusal::OverSnapshot);
    }
    scan_and_digest_reader(&mut file, None, needles, STREAM_CHUNK_BYTES, max_bytes)
}

/// Stages `src` into the private staging path `stored` without TOCTOU, returning
/// `(mentions, sha, size)` of the exact bytes placed in `stored`:
/// - On the reflink path (`!clones_switched_off()`), clones `src` -> `stored` first, then
///   scans and digests the private `&stored` file via `open_unfollowed` + `is_file()`.
/// - On the byte-copy fallback, streams `src` (`open_unfollowed` + `is_file()`) into
///   `stored` in a single pass while scanning needles and computing SHA-256 simultaneously.
fn stage_scan_and_digest(
    src: &Path,
    stored: &Path,
    stored_mode: u32,
    needles: &[&[u8]],
    max_bytes: u64,
) -> Result<(bool, HexKey, u64), Refusal> {
    if !clones_switched_off() {
        match reflink_or_fail(src, stored) {
            Ok(()) => {
                let res = scan_and_digest_file(stored, needles, max_bytes);
                if res.is_err() {
                    let _ = erase_path(stored);
                }
                return res;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(Refusal::Unreadable),
            Err(_) => {}
        }
    }
    let mut input = open_unfollowed(src).map_err(|_| Refusal::Unreadable)?;
    let meta = input.metadata().map_err(|_| Refusal::Unreadable)?;
    if !meta.is_file() {
        return Err(Refusal::Unreadable);
    }
    if meta.len() > max_bytes {
        return Err(Refusal::OverSnapshot);
    }
    let mut output = create_new_file(stored, stored_mode).map_err(|_| Refusal::Unreadable)?;
    let res = scan_and_digest_reader(&mut input, Some(&mut output), needles, STREAM_CHUNK_BYTES, max_bytes)
        .and_then(|tuple| {
            output.flush().map_err(|_| Refusal::Unreadable)?;
            Ok(tuple)
        });
    drop(output);
    if res.is_err() {
        let _ = erase_path(stored);
    }
    res
}

fn scan_and_digest_reader(
    reader: &mut dyn Read,
    mut sink: Option<&mut dyn Write>,
    needles: &[&[u8]],
    chunk_size: usize,
    max_bytes: u64,
) -> Result<(bool, HexKey, u64), Refusal> {
    let finders: Vec<memmem::Finder<'_>> = needles
        .iter()
        .filter(|n| !n.is_empty())
        .map(memmem::Finder::new)
        .collect();
    let longest = needles.iter().map(|n| n.len()).max().unwrap_or(0);
    let overlap = longest.saturating_sub(1);

    let mut hasher = Sha256::new();
    let mut chunk = vec![0u8; chunk_size.max(1)];
    let mut tail: Vec<u8> = Vec::with_capacity(overlap);
    let mut bridge: Vec<u8> = Vec::with_capacity(overlap.saturating_mul(2));
    let mut total = 0u64;
    let mut mentioned = false;

    loop {
        let n = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(Refusal::Unreadable),
        };
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(Refusal::OverSnapshot);
        }
        let slice = &chunk[..n];
        if let Some(out) = sink.as_deref_mut() {
            out.write_all(slice).map_err(|_| Refusal::Unreadable)?;
        }
        hasher.update(slice);

        if !mentioned && !finders.is_empty() {
            if !tail.is_empty() {
                let prefix = n.min(overlap);
                bridge.clear();
                bridge.extend_from_slice(&tail);
                bridge.extend_from_slice(&slice[..prefix]);
                if finders.iter().any(|finder| finder.find(&bridge).is_some()) {
                    mentioned = true;
                }
            }
            if !mentioned && finders.iter().any(|finder| finder.find(slice).is_some()) {
                mentioned = true;
            }
            if !mentioned && overlap > 0 {
                if n >= overlap {
                    tail.clear();
                    tail.extend_from_slice(&slice[n - overlap..n]);
                } else {
                    let combined = tail.len() + n;
                    if combined > overlap {
                        tail.drain(..combined - overlap);
                    }
                    tail.extend_from_slice(slice);
                }
            }
        }
    }

    Ok((mentioned, HexKey::from_digest(&hasher.finish()), total))
}

/// Copies `scene.out_dir` into `dest` (created, 0700) and returns the items in
/// path order, refusing what cannot be relocated (§11.9.5).
pub(super) fn capture(scene: &Scene, dest: &Path) -> Result<Vec<SnapItem>, Refusal> {
    mint_owner_dirs(dest).map_err(|_| Refusal::Unreadable)?;
    let needles = scene.out_needles();
    let mut items: Vec<SnapItem> = Vec::new();
    let mut total = 0u64;
    let mut stack: Vec<(PathBuf, String)> = vec![(scene.out_dir.clone(), String::new())];
    while let Some((dir, rel_dir)) = stack.pop() {
        let mut names: Vec<String> = Vec::new();
        for entry in std::fs::read_dir(&dir).map_err(|_| Refusal::Unreadable)? {
            let name = entry.map_err(|_| Refusal::Unreadable)?.file_name();
            names.push(name.into_string().map_err(|_| Refusal::Unrepresentable)?);
        }
        names.sort();
        let mut subdirs: Vec<(PathBuf, String)> = Vec::new();
        for name in names {
            let rel = if rel_dir.is_empty() { name.clone() } else { format!("{rel_dir}/{name}") };
            if !rel_path_is_safe(&rel) {
                return Err(Refusal::Unrepresentable);
            }
            let src = dir.join(&name);
            let stored = dest.join(&rel);
            let meta = std::fs::symlink_metadata(&src).map_err(|_| Refusal::Unreadable)?;
            let kind = meta.file_type();
            if kind.is_symlink() {
                let target = std::fs::read_link(&src).map_err(|_| Refusal::Unreadable)?;
                let target_text = target.to_str().ok_or(Refusal::Unrepresentable)?.to_string();
                let resolved = if target.is_absolute() { lexical_normalise(&target) } else { lexical_normalise(&dir.join(&target)) };
                let inward = !target.is_absolute() && scene.inside_out_dir(&resolved);
                if (target.is_absolute() && scene.inside_out_dir(&resolved)) || (!inward && scene.inside_target(&resolved)) {
                    return Err(Refusal::LinkOutward);
                }
                make_symlink(&target_text, &stored).map_err(|_| Refusal::Unreadable)?;
                items.push(SnapItem::Link { rel, target: target_text });
            } else if kind.is_dir() {
                mint_owner_dirs(&stored).map_err(|_| Refusal::Unreadable)?;
                chmod_path(&stored, STORED_DIR_MODE).map_err(|_| Refusal::Unreadable)?;
                items.push(SnapItem::Dir { rel: rel.clone(), mode: mode_of(&meta) });
                subdirs.push((src, rel));
            } else if kind.is_file() {
                if total.saturating_add(meta.len()) > SNAPSHOT_LIMIT_BYTES {
                    return Err(Refusal::OverSnapshot);
                }
                let remaining = SNAPSHOT_LIMIT_BYTES - total;
                let stored_mode = if has_exec_bit(&meta) { STORED_EXEC_MODE } else { STORED_FILE_MODE };
                let (mentions, src_sha, src_size) =
                    stage_scan_and_digest(&src, &stored, stored_mode, &needles, remaining)?;
                total = total.saturating_add(src_size);
                let (size, sha) = if mentions {
                    if src_size > REWRITE_LIMIT_BYTES {
                        let _ = erase_path(&stored);
                        return Err(Refusal::BinaryOutDir);
                    }
                    let bytes = read_capped(&mut open_unfollowed(&stored).map_err(|_| Refusal::Unreadable)?, REWRITE_LIMIT_BYTES)
                        .map_err(|_| Refusal::Unreadable)?;
                    let text = std::str::from_utf8(&bytes).map_err(|_| Refusal::BinaryOutDir)?;
                    if bytes.contains(&0) {
                        return Err(Refusal::BinaryOutDir);
                    }
                    if text.contains(TOKEN_MARK) {
                        return Err(Refusal::Unrepresentable);
                    }
                    let tokens = scene.to_tokens_bytes(&bytes);
                    std::fs::remove_file(&stored).map_err(|_| Refusal::Unreadable)?;
                    write_new(&stored, &tokens, stored_mode).map_err(|_| Refusal::Unreadable)?;
                    (tokens.len() as u64, hash_of_bytes(&tokens))
                } else {
                    chmod_path(&stored, stored_mode).map_err(|_| Refusal::Unreadable)?;
                    (src_size, src_sha)
                };
                items.push(SnapItem::File { rel, mode: mode_of(&meta), size, sha, tokens: mentions });
            } else {
                return Err(Refusal::Unrepresentable);
            }
        }
        stack.extend(subdirs.into_iter().rev());
    }
    // Component order puts every directory before its contents.
    items.sort_by(|a, b| a.rel().split('/').cmp(b.rel().split('/')));
    Ok(items)
}

/// Removes whatever sits at `path` (never following a symlink); absent is fine.
fn clear(path: &Path) -> io::Result<()> {
    if let Err(stat_error) = std::fs::symlink_metadata(path) {
        let absent = stat_error.kind() == io::ErrorKind::NotFound;
        return if absent { Ok(()) } else { Err(stat_error) };
    }
    erase_path(path)
}

fn damaged(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("stored snapshot item {what} does not match its card"))
}

/// Overlays the stored snapshot onto `scene.out_dir`: directories are made real,
/// symlinks recreated, token files rewritten and other files cloned or copied.
pub(super) fn restore(scene: &Scene, stored: &Path, items: &[SnapItem], verify: bool) -> io::Result<()> {
    std::fs::create_dir_all(&scene.out_dir)?;
    for item in items {
        let dest = scene.out_dir.join(item.rel());
        match item {
            SnapItem::Dir { mode, .. } => {
                match std::fs::symlink_metadata(&dest) {
                    Ok(meta) if meta.is_dir() => {}
                    Ok(_) => {
                        erase_path(&dest)?;
                        std::fs::create_dir(&dest)?;
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => std::fs::create_dir(&dest)?,
                    Err(e) => return Err(e),
                }
                chmod_path(&dest, mode | 0o700)?;
            }
            SnapItem::Link { target, .. } => {
                clear(&dest)?;
                make_symlink(target, &dest)?;
            }
            SnapItem::File { rel, mode, size, sha, tokens } => {
                let source = stored.join(rel);
                let meta = std::fs::symlink_metadata(&source)?;
                if !meta.is_file() || meta.len() != *size {
                    return Err(damaged(rel));
                }
                clear(&dest)?;
                if *tokens {
                    let bytes = read_capped(&mut open_unfollowed(&source)?, *size)?;
                    if hash_of_bytes(&bytes) != *sha {
                        return Err(damaged(rel));
                    }
                    write_new(&dest, &scene.expand_tokens_bytes(&bytes), *mode)?;
                } else {
                    if verify && digest_file(&source)?.0 != *sha {
                        return Err(damaged(rel));
                    }
                    duplicate_into(&source, &dest)?;
                    chmod_path(&dest, *mode)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    fn scene_in(tag: &str) -> (PathBuf, Scene) {
        let base = scratch_dir(tag);
        let manifest = base.join("demo");
        let out = manifest.join("target/debug/build/demo-1/out");
        std::fs::create_dir_all(&out).unwrap();
        let scene = Scene::new(out.as_os_str(), manifest.as_os_str(), &[], &base).unwrap();
        (base, scene)
    }

    #[cfg(unix)]
    #[test]
    fn yields_snapshot_captures_and_restores_elsewhere() {
        let (base, one) = scene_in("yields-snap");
        let out = one.out_dir.clone();
        std::fs::create_dir_all(out.join("inc/sub")).unwrap();
        std::fs::write(out.join("inc/sub/a.h"), b"plain header").unwrap();
        std::fs::write(out.join("paths.rs"), format!("include!(\"{}/inc/x.rs\");\n", out.display())).unwrap();
        std::fs::write(out.join("tool"), b"#!/bin/sh\n").unwrap();
        chmod_path(&out.join("tool"), 0o755).unwrap();
        std::os::unix::fs::symlink("inc/sub/a.h", out.join("alias.h")).unwrap();
        let dest = base.join("entry/outdir");
        let items = capture(&one, &dest).unwrap();
        let rels: Vec<&str> = items.iter().map(SnapItem::rel).collect();
        assert_eq!(rels, vec!["alias.h", "inc", "inc/sub", "inc/sub/a.h", "paths.rs", "tool"]);
        assert!(matches!(&items[4], SnapItem::File { tokens: true, .. }));
        assert!(std::fs::read_to_string(dest.join("paths.rs")).unwrap().contains("@@wz.out-dir@@/inc/x.rs"));
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(dest.join("tool")).unwrap().permissions().mode() & 0o777, 0o700);
            assert_eq!(std::fs::metadata(dest.join("inc/sub/a.h")).unwrap().permissions().mode() & 0o777, 0o600);
            assert_eq!(std::fs::metadata(dest.join("inc")).unwrap().permissions().mode() & 0o777, 0o700);
        }

        let (_, two) = scene_in("yields-snap-two");
        std::fs::write(two.out_dir.join("keep.txt"), b"left alone").unwrap();
        std::fs::write(two.out_dir.join("tool"), b"stale").unwrap();
        restore(&two, &dest, &items, true).unwrap();
        let rewritten = std::fs::read_to_string(two.out_dir.join("paths.rs")).unwrap();
        assert_eq!(rewritten, format!("include!(\"{}/inc/x.rs\");\n", two.out_dir.display()));
        assert_eq!(std::fs::read(two.out_dir.join("tool")).unwrap(), b"#!/bin/sh\n");
        assert_eq!(std::fs::read_link(two.out_dir.join("alias.h")).unwrap(), Path::new("inc/sub/a.h"));
        assert_eq!(std::fs::read(two.out_dir.join("keep.txt")).unwrap(), b"left alone");
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(two.out_dir.join("tool")).unwrap().permissions().mode() & 0o777, 0o755);
        }
        std::fs::write(dest.join("inc/sub/a.h"), b"tampered!!!!").unwrap();
        assert!(restore(&two, &dest, &items, true).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn yields_snapshot_refusals() {
        let (base, scene) = scene_in("yields-snap-refuse");
        let out = scene.out_dir.clone();
        let mut binary = b"\x7fELF\0\0".to_vec();
        binary.extend(out.to_str().unwrap().as_bytes());
        std::fs::write(out.join("lib.so"), &binary).unwrap();
        assert_eq!(capture(&scene, &base.join("e1")), Err(Refusal::BinaryOutDir));
        std::fs::remove_file(out.join("lib.so")).unwrap();

        std::os::unix::fs::symlink(out.join("x"), out.join("abs")).unwrap();
        assert_eq!(capture(&scene, &base.join("e2")), Err(Refusal::LinkOutward));
        std::fs::remove_file(out.join("abs")).unwrap();

        std::os::unix::fs::symlink("../../../deps/libz.a", out.join("rel")).unwrap();
        assert_eq!(capture(&scene, &base.join("e3")), Err(Refusal::LinkOutward));
        std::fs::remove_file(out.join("rel")).unwrap();

        let big = std::fs::File::create(out.join("big.bin")).unwrap();
        big.set_len(SNAPSHOT_LIMIT_BYTES + 1).unwrap();
        drop(big);
        assert_eq!(capture(&scene, &base.join("e4")), Err(Refusal::OverSnapshot));
        std::fs::remove_file(out.join("big.bin")).unwrap();

        std::fs::write(out.join("ok.txt"), b"fine").unwrap();
        assert!(capture(&scene, &base.join("e5")).is_ok());
    }

    #[test]
    fn yields_snapshot_single_pass_scan_and_digest_handles_chunk_boundaries() {
        let needle = b"/tmp/target/debug/build/demo-1234/out";
        let short_needle = b"X";
        let needles: &[&[u8]] = &[needle, short_needle];

        // Test every possible split offset across small chunks (including chunks smaller
        // than the needle itself) and verify both detection, streaming sink copy, and exact SHA-256 parity.
        for chunk_size in [1usize, 3, 7, 16, needle.len() - 1, needle.len(), needle.len() + 1, 64] {
            for prefix_len in 0..=(chunk_size * 2) {
                let mut data = vec![b'a'; prefix_len];
                data.extend_from_slice(needle);
                data.extend_from_slice(b"trailing-bytes");
                let expected_sha = hash_of_bytes(&data);

                let mut copied = Vec::new();
                let (hit, sha, len) = scan_and_digest_reader(
                    &mut &data[..],
                    Some(&mut copied),
                    &[needle],
                    chunk_size,
                    SNAPSHOT_LIMIT_BYTES,
                )
                .unwrap();
                assert!(hit, "missed needle at prefix_len={prefix_len}, chunk_size={chunk_size}");
                assert_eq!(sha, expected_sha);
                assert_eq!(len, data.len() as u64);
                assert_eq!(copied, data, "streaming copy must match input byte-for-byte");

                let clean = vec![b'b'; prefix_len + needle.len() + 14];
                let (hit_clean, sha_clean, len_clean) = scan_and_digest_reader(
                    &mut &clean[..],
                    None,
                    needles,
                    chunk_size,
                    SNAPSHOT_LIMIT_BYTES,
                )
                .unwrap();
                assert!(!hit_clean, "false positive at prefix_len={prefix_len}, chunk_size={chunk_size}");
                assert_eq!(sha_clean, hash_of_bytes(&clean));
                assert_eq!(len_clean, clean.len() as u64);
            }
        }

        // Empty needles list still computes exact SHA-256 and length.
        let payload = b"hello world 0123456789";
        let (hit, sha, len) = scan_and_digest_reader(&mut &payload[..], None, &[], 5, SNAPSHOT_LIMIT_BYTES).unwrap();
        assert!(!hit);
        assert_eq!(sha, hash_of_bytes(payload));
        assert_eq!(len, payload.len() as u64);

        // Exceeding max_bytes stops with OverSnapshot.
        assert_eq!(
            scan_and_digest_reader(&mut &payload[..], None, &[], 5, 10),
            Err(Refusal::OverSnapshot)
        );

        // Single-byte needle across chunk boundaries.
        let with_x = b"aaaaaaXbbbbbb";
        let (hit_x, sha_x, len_x) =
            scan_and_digest_reader(&mut &with_x[..], None, &[short_needle], 3, SNAPSHOT_LIMIT_BYTES).unwrap();
        assert!(hit_x);
        assert_eq!(sha_x, hash_of_bytes(with_x));
        assert_eq!(len_x, with_x.len() as u64);

        // Verify file wrapper matches `digest_file` and detects a needle straddling STREAM_CHUNK_BYTES.
        let base = scratch_dir("yields-snap-single-pass");
        let big = base.join("straddle.txt");
        let mut big_bytes = vec![b'z'; STREAM_CHUNK_BYTES - 5];
        big_bytes.extend_from_slice(needle);
        big_bytes.extend_from_slice(b"\nend\n");
        std::fs::write(&big, &big_bytes).unwrap();
        let (hit_big, sha_big, len_big) = scan_and_digest_file(&big, &[needle], SNAPSHOT_LIMIT_BYTES).unwrap();
        let (ref_sha, ref_len) = digest_file(&big).unwrap();
        assert!(hit_big, "needle straddling STREAM_CHUNK_BYTES must be detected");
        assert_eq!((sha_big, len_big), (ref_sha, ref_len));

        // Verify TOCTOU-free staging on BOTH reflink (default) and streaming byte-copy fallback (`WHIZZLER_STORE_NO_CLONE=1`).
        for no_clone in [None, Some("1")] {
            let _guard = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, no_clone);
            let tag = if no_clone.is_some() { "yields-snap-nocopy" } else { "yields-snap-reflink" };
            let (sbase, one) = scene_in(tag);
            let out = one.out_dir.clone();
            std::fs::write(out.join("plain.bin"), b"binary\0payload").unwrap();
            std::fs::write(out.join("rewritten.rs"), format!("const P: &str = \"{}\";\n", out.display())).unwrap();
            let dest = sbase.join("entry/outdir");
            let items = capture(&one, &dest).unwrap();
            let (_, two) = scene_in(&format!("{tag}-two"));
            restore(&two, &dest, &items, true).unwrap();
            assert_eq!(std::fs::read(two.out_dir.join("plain.bin")).unwrap(), b"binary\0payload");
            assert_eq!(
                std::fs::read_to_string(two.out_dir.join("rewritten.rs")).unwrap(),
                format!("const P: &str = \"{}\";\n", two.out_dir.display())
            );
            // Symlink passed directly to `stage_scan_and_digest` must be rejected (no symlink cloned into staging).
            let link_src = sbase.join("evil-link");
            let link_dst = sbase.join("staged-link");
            std::os::unix::fs::symlink(out.join("plain.bin"), &link_src).unwrap();
            assert_eq!(
                stage_scan_and_digest(&link_src, &link_dst, STORED_FILE_MODE, &[], SNAPSHOT_LIMIT_BYTES),
                Err(Refusal::Unreadable)
            );
            assert!(std::fs::symlink_metadata(&link_dst).is_err(), "failed stage must leave no file behind");
        }
    }
}
