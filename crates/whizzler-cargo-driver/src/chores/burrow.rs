//! Safe filesystem steps under `$WHIZZLER_HOME` (§3.5, §12.23): new directories are
//! owner-only (0700), lock files are 0600, and nothing below the home is ever
//! reached through a symlink.

use std::io;
use std::path::{Component, Path, PathBuf};

fn symlink_refusal(path: &Path) -> io::Error {
    io::Error::other(format!("{} is a symbolic link", path.display()))
}

/// Every existing component of `path` below `home` (the home itself excluded) is a
/// real directory or file, never a symlink. `path` must be inside `home`.
pub fn unfollowed_below(home: &Path, path: &Path) -> io::Result<()> {
    let rest = path.strip_prefix(home).map_err(|_| io::Error::other(format!("{} is outside {}", path.display(), home.display())))?;
    let mut cursor = home.to_path_buf();
    for part in rest.components() {
        let Component::Normal(name) = part else {
            return Err(io::Error::other(format!("{} is not a plain path", path.display())));
        };
        cursor.push(name);
        let Some(meta) = lstat_if_present(&cursor)? else {
            // Nothing exists from here on, so nothing further can be a symlink.
            return Ok(());
        };
        if meta.file_type().is_symlink() {
            return Err(symlink_refusal(&cursor));
        }
    }
    Ok(())
}

/// `symlink_metadata` with "does not exist" folded into `None`.
fn lstat_if_present(path: &Path) -> io::Result<Option<std::fs::Metadata>> {
    std::fs::symlink_metadata(path).map(Some).or_else(|e| if e.kind() == io::ErrorKind::NotFound { Ok(None) } else { Err(e) })
}

/// Pre-flight for a file about to be written at `dest` inside `home`: no symlink on
/// the way, an existing `dest` is a regular file, and every existing directory from
/// `dest`'s parent up to the home is owned by this user and not writable by others.
pub fn vet_destination(home: &Path, dest: &Path) -> io::Result<()> {
    unfollowed_below(home, dest)?;
    if let Ok(meta) = std::fs::symlink_metadata(dest)
        && !meta.is_file()
    {
        return Err(io::Error::other(format!("{} is not a regular file", dest.display())));
    }
    let mut dir = dest.parent();
    while let Some(here) = dir {
        if let Ok(meta) = std::fs::metadata(here) {
            guarded_dir(here, &meta)?;
        }
        if here == home {
            break;
        }
        dir = here.parent();
    }
    Ok(())
}

#[cfg(unix)]
fn guarded_dir(dir: &Path, meta: &std::fs::Metadata) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let complaint = if !meta.is_dir() {
        Some("is not a directory")
    } else if meta.uid() != crate::poolmap::berths::crew_owner_uid() {
        Some("is not owned by you")
    } else if meta.mode() & 0o022 != 0 {
        Some("is writable by other users")
    } else {
        None
    };
    complaint.map_or(Ok(()), |why| Err(io::Error::other(format!("{} {why}", dir.display()))))
}

#[cfg(not(unix))]
fn guarded_dir(dir: &Path, meta: &std::fs::Metadata) -> io::Result<()> {
    if meta.is_dir() { Ok(()) } else { Err(io::Error::other(format!("{} is not a directory", dir.display()))) }
}

/// Creates `dir` and every missing directory between `home` and it as 0700 (existing
/// directories keep their mode), refusing any symlink on the way.
pub fn mint_private_dirs_below(home: &Path, dir: &Path) -> io::Result<()> {
    unfollowed_below(home, dir)?;
    let rest = dir.strip_prefix(home).map_err(io::Error::other)?;
    let mut cursor = home.to_path_buf();
    for part in rest.components() {
        cursor.push(part);
        match std::fs::symlink_metadata(&cursor) {
            Ok(meta) if meta.is_dir() => continue,
            Ok(meta) if meta.file_type().is_symlink() => return Err(symlink_refusal(&cursor)),
            Ok(_) => return Err(io::Error::other(format!("{} is not a directory", cursor.display()))),
            Err(_) => mint_one_private_dir(&cursor)?,
        }
    }
    Ok(())
}

/// A directory builder that creates owner-only (0700) directories on unix.
pub(crate) fn owner_dir_builder() -> std::fs::DirBuilder {
    #[cfg(unix)]
    {
        let mut builder = std::fs::DirBuilder::new();
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder
    }
    #[cfg(not(unix))]
    std::fs::DirBuilder::new()
}

/// Creates one owner-only directory; a real directory already there is fine, anything
/// else there (a file, a symlink) is an error.
pub fn mint_one_private_dir(dir: &Path) -> io::Result<()> {
    let builder = owner_dir_builder();
    match builder.create(dir) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists && std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir()) => Ok(()),
        other => other,
    }
}

/// A fresh owner-only directory at `dir`, removing a stale one first (never through a
/// symlink: `remove_dir_all` removes a symlink itself, not its target).
pub fn fresh_private_dir(home: &Path, dir: &Path) -> io::Result<PathBuf> {
    unfollowed_below(home, dir.parent().unwrap_or(home))?;
    if std::fs::symlink_metadata(dir).is_ok() {
        std::fs::remove_dir_all(dir).or_else(|_| std::fs::remove_file(dir))?;
    }
    let builder = owner_dir_builder();
    builder.create(dir)?;
    Ok(dir.to_path_buf())
}

/// Opens (creating if needed) an owner-only (0600) lock file without following a symlink.
/// std opens every file close-on-exec, so a lock never leaks into a child.
pub fn kit_lock_handle(path: &Path) -> io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    opts.open(path)
}

/// Creates a new 0600 file exclusively (fails if anything, a symlink included, is there).
pub fn sealed_scratch_file(path: &Path) -> io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    opts.create_new(true).write(true).open(path)
}

/// Test support: an empty scratch directory, fresh for this process and `tag`.
#[cfg(test)]
pub(crate) fn scratch_den(tag: &str) -> PathBuf {
    scratch_den_in(&std::env::temp_dir(), tag)
}

/// Test support: like [`scratch_den`], but directly under `base` (`/tmp` keeps socket
/// paths short).
#[cfg(test)]
pub(crate) fn scratch_den_in(base: &Path, tag: &str) -> PathBuf {
    let mut den = base.to_path_buf();
    den.push(format!("wz-{tag}-{}", std::process::id()));
    if den.exists() {
        std::fs::remove_dir_all(&den).unwrap();
    }
    std::fs::DirBuilder::new().recursive(true).create(&den).unwrap();
    den
}

/// Test support: writes each `(relative path, bytes)` under `root`, making parents.
#[cfg(test)]
pub(crate) fn plant_files(root: &Path, files: &[(&str, &[u8])]) {
    for &(rel, bytes) in files {
        let at = root.join(rel);
        at.parent().map(std::fs::create_dir_all).transpose().unwrap();
        std::fs::write(at, bytes).unwrap();
    }
}

/// Test support: sets the permission bits of `path` to `mode`.
#[cfg(all(test, unix))]
pub(crate) fn chmod(path: &Path, mode: u32) {
    let mut perms = std::fs::metadata(path).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perms, mode);
    std::fs::set_permissions(path, perms).unwrap();
}

/// Test support: the permission bits of `path`.
#[cfg(all(test, unix))]
pub(crate) fn perm_bits(path: &Path) -> u32 {
    std::os::unix::fs::MetadataExt::mode(&std::fs::metadata(path).unwrap()) & 0o777
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// An empty scratch tree for this test process, with `home` already made.
    fn scratch_tree(tag: &str) -> (PathBuf, PathBuf) {
        let root = scratch_den(tag);
        let home = root.join("home");
        std::fs::create_dir(&home).unwrap();
        (root, home)
    }

    #[test]
    fn burrow_dirs_are_private_and_symlinks_refused() {
        let (dir, home) = scratch_tree("burrow");
        mint_private_dirs_below(&home, &home.join("backend/nightly-x")).unwrap();
        assert_eq!(["backend", "backend/nightly-x"].map(|sub| perm_bits(&home.join(sub))), [0o700; 2]);
        std::fs::create_dir_all(dir.join("elsewhere")).unwrap();
        std::os::unix::fs::symlink(dir.join("elsewhere"), home.join("bin")).unwrap();
        assert!(mint_private_dirs_below(&home, &home.join("bin")).is_err());
        assert!(unfollowed_below(&home, &home.join("bin/whizzler")).is_err());
        assert!(unfollowed_below(&home, &home.join("backend/missing/x")).is_ok());
        let lock = home.join(".kit.lock");
        drop(kit_lock_handle(&lock).unwrap());
        assert_eq!(perm_bits(&lock), 0o600);
        std::os::unix::fs::symlink(dir.join("elsewhere/target"), home.join("linked.lock")).unwrap();
        assert!(kit_lock_handle(&home.join("linked.lock")).is_err());
        assert!(!dir.join("elsewhere/target").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
