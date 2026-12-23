//! The `OUT_DIR` snapshot (§11.9.4, §11.9.6): capture into an entry's `outdir/`
//! and restore as an overlay.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use memchr::memmem;

use super::codec::SnapItem;
use super::watch::{Scene, TOKEN_MARK};
use super::Refusal;
use crate::cow::duplicate_into;
use crate::fsguard::{has_exec_bit, lexical_normalise, mint_owner_dirs, open_unfollowed, read_capped, erase_path, chmod_path};
use crate::hexkey::{digest_file, hash_of_bytes, STREAM_CHUNK_BYTES};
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

/// Creates `path` exclusively (never through a symlink) with `bytes` and `mode`.
fn write_new(path: &Path, bytes: &[u8], mode: u32) -> io::Result<()> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)?;
    drop(file);
    chmod_path(path, mode)
}

/// True when the file mentions any needle, streamed in chunks.
fn file_mentions(path: &Path, needles: &[&[u8]]) -> io::Result<bool> {
    let longest = needles.iter().map(|n| n.len()).max().unwrap_or(0);
    if longest == 0 {
        return Ok(false);
    }
    let mut file = open_unfollowed(path)?;
    let mut window: Vec<u8> = Vec::with_capacity(STREAM_CHUNK_BYTES + longest);
    let mut chunk = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            return Ok(false);
        }
        window.extend_from_slice(&chunk[..read]);
        if needles.iter().any(|needle| memmem::find(&window, needle).is_some()) {
            return Ok(true);
        }
        let keep = window.len().min(longest - 1);
        window.drain(..window.len() - keep);
    }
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
                total = total.saturating_add(meta.len());
                if total > SNAPSHOT_LIMIT_BYTES {
                    return Err(Refusal::OverSnapshot);
                }
                let stored_mode = if has_exec_bit(&meta) { STORED_EXEC_MODE } else { STORED_FILE_MODE };
                let mentions = file_mentions(&src, &needles).map_err(|_| Refusal::Unreadable)?;
                let (size, sha) = if mentions {
                    if meta.len() > REWRITE_LIMIT_BYTES {
                        return Err(Refusal::BinaryOutDir);
                    }
                    let bytes = read_capped(&mut open_unfollowed(&src).map_err(|_| Refusal::Unreadable)?, REWRITE_LIMIT_BYTES)
                        .map_err(|_| Refusal::Unreadable)?;
                    let text = std::str::from_utf8(&bytes).map_err(|_| Refusal::BinaryOutDir)?;
                    if bytes.contains(&0) {
                        return Err(Refusal::BinaryOutDir);
                    }
                    if text.contains(TOKEN_MARK) {
                        return Err(Refusal::Unrepresentable);
                    }
                    let tokens = scene.to_tokens_bytes(&bytes);
                    write_new(&stored, &tokens, stored_mode).map_err(|_| Refusal::Unreadable)?;
                    (tokens.len() as u64, hash_of_bytes(&tokens))
                } else {
                    duplicate_into(&src, &stored).map_err(|_| Refusal::Unreadable)?;
                    chmod_path(&stored, stored_mode).map_err(|_| Refusal::Unreadable)?;
                    let (sha, size) = digest_file(&stored).map_err(|_| Refusal::Unreadable)?;
                    (size, sha)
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
}
