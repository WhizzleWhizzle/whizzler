//! The plugin trust walk (§3.4): every path component and every symlink on the way
//! to the file must be owned by the user or root and not writable by others. A
//! sticky directory may be world- or group-writable; a group-writable item whose
//! group is gid 0 is accepted too. rustc `dlopen`s the plugin with the user's rights.

use std::path::Path;

/// The verdict of the trust walk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trust {
    Trusted,
    Untrusted(String),
}

/// Walks `path` (following symlinks, checking each link and each target component).
pub fn trust_verdict(path: &Path) -> Trust {
    #[cfg(unix)]
    {
        // SAFETY: geteuid has no preconditions and cannot fail.
        let euid = unsafe { libc::geteuid() };
        unix::walk(path, euid)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Trust::Trusted
    }
}

#[cfg(unix)]
mod unix {
    use std::collections::{HashSet, VecDeque};
    use std::ffi::OsString;
    use std::os::unix::fs::MetadataExt;
    use std::path::{Component, Path, PathBuf};

    use super::Trust;

    const SYMLINK_HOPS_LIMIT_COUNT: usize = 40;
    const STICKY: u32 = 0o1000;
    const GROUP_WRITE: u32 = 0o020;
    const OTHER_WRITE: u32 = 0o002;

    pub(super) fn walk(path: &Path, euid: u32) -> Trust {
        let absolute = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/")).join(path)
        };
        let mut pending: VecDeque<OsString> = VecDeque::new();
        let mut current = PathBuf::from("/");
        let mut checked: HashSet<PathBuf> = HashSet::new();
        if let Err(why) = inspect(&current, euid) {
            return Trust::Untrusted(why);
        }
        checked.insert(current.clone());
        queue_components(&absolute, &mut pending, &mut current);
        let mut hops = 0;
        while let Some(part) = pending.pop_front() {
            if part == ".." {
                current.pop();
                continue;
            }
            let next = current.join(&part);
            if checked.contains(&next) {
                current = next;
                continue;
            }
            let meta = match std::fs::symlink_metadata(&next) {
                Ok(meta) => meta,
                Err(e) => return Trust::Untrusted(format!("{} cannot be inspected ({e})", next.display())),
            };
            if let Err(why) = judge(&next, &meta, euid) {
                return Trust::Untrusted(why);
            }
            if meta.file_type().is_symlink() {
                hops += 1;
                if hops > SYMLINK_HOPS_LIMIT_COUNT {
                    return Trust::Untrusted(format!("{} has too many symbolic links", path.display()));
                }
                let target = match std::fs::read_link(&next) {
                    Ok(target) => target,
                    Err(e) => return Trust::Untrusted(format!("{} cannot be read ({e})", next.display())),
                };
                let rest: Vec<OsString> = pending.drain(..).collect();
                queue_components(&target, &mut pending, &mut current);
                pending.extend(rest);
            } else {
                if meta.is_dir() {
                    checked.insert(next.clone());
                }
                current = next;
            }
        }
        Trust::Trusted
    }

    /// Appends the components of `path` to `pending`; an absolute path restarts at `/`.
    fn queue_components(path: &Path, pending: &mut VecDeque<OsString>, current: &mut PathBuf) {
        for component in path.components() {
            match component {
                Component::RootDir | Component::Prefix(_) => {
                    pending.clear();
                    *current = PathBuf::from("/");
                }
                Component::CurDir => {}
                Component::ParentDir => pending.push_back(OsString::from("..")),
                Component::Normal(part) => pending.push_back(part.to_os_string()),
            }
        }
    }

    fn inspect(path: &Path, euid: u32) -> Result<(), String> {
        let meta = std::fs::symlink_metadata(path).map_err(|e| format!("{} cannot be inspected ({e})", path.display()))?;
        judge(path, &meta, euid)
    }

    pub(super) fn judge(path: &Path, meta: &std::fs::Metadata, euid: u32) -> Result<(), String> {
        let uid = meta.uid();
        if ![euid, 0].contains(&uid) {
            return Err(format!("{} is owned by uid {uid}", path.display()));
        }
        let mode = meta.mode();
        // A link's own mode bits mean nothing (its target is judged on its own), and a
        // sticky directory may be shared.
        let exempt = meta.file_type().is_symlink() || (meta.is_dir() && mode & STICKY != 0);
        let writers = match (exempt, mode & OTHER_WRITE != 0, mode & GROUP_WRITE != 0) {
            (true, ..) => None,
            (false, true, _) => Some("everyone"),
            (false, false, true) if meta.gid() != 0 => Some("its group"),
            _ => None,
        };
        writers.map_or(Ok(()), |who| Err(format!("{} is writable by {who} (mode {:04o})", path.display(), mode & 0o7777)))
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::chores::burrow::{chmod, plant_files, scratch_den};

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = scratch_den(tag);
        chmod(&dir, 0o700);
        dir.canonicalize().unwrap()
    }

    #[test]
    fn trust_judge_owner_and_write_bits() {
        use std::os::unix::fs::MetadataExt;
        let dir = scratch_den("trust-judge");
        plant_files(&dir, &[("f", b"x")]);
        let file = dir.join("f");
        let verdict = |mode: u32, euid: u32| {
            chmod(&file, mode);
            unix::judge(&file, &std::fs::symlink_metadata(&file).unwrap(), euid)
        };
        let meta = std::fs::metadata(&file).unwrap();
        let me = meta.uid();
        assert_eq!(verdict(0o644, me), Ok(()));
        assert_eq!(verdict(0o646, me), Err(format!("{} is writable by everyone (mode 0646)", file.display())));
        let group = if meta.gid() == 0 { Ok(()) } else { Err(format!("{} is writable by its group (mode 0664)", file.display())) };
        assert_eq!(verdict(0o664, me), group);
        if me != 0 {
            assert_eq!(verdict(0o600, me + 1), Err(format!("{} is owned by uid {me}", file.display())));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trust_walk_accepts_private_files_and_refuses_writable_ones() {
        let dir = scratch("trust-walk");
        let plugin = dir.join("plugin.so");
        plant_files(&dir, &[("plugin.so", b"p")]);
        chmod(&plugin, 0o644);
        if trust_verdict(&dir) != Trust::Trusted {
            // The temp directory itself is not trusted on this machine; nothing to compare.
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        assert_eq!(trust_verdict(&plugin), Trust::Trusted);
        chmod(&plugin, 0o666);
        let Trust::Untrusted(why) = trust_verdict(&plugin) else { panic!("world-writable plugin trusted") };
        assert!(why.contains("writable by everyone"), "{why}");
        chmod(&plugin, 0o644);
        let sub = dir.join("open");
        std::fs::create_dir(&sub).unwrap();
        chmod(&sub, 0o777);
        let inner = sub.join("plugin.so");
        std::fs::write(&inner, b"p").unwrap();
        assert!(matches!(trust_verdict(&inner), Trust::Untrusted(_)), "world-writable directory");
        chmod(&sub, 0o1777);
        assert_eq!(trust_verdict(&inner), Trust::Trusted, "sticky directories are an exception");
        let link = dir.join("link.so");
        std::os::unix::fs::symlink(&plugin, &link).unwrap();
        assert_eq!(trust_verdict(&link), Trust::Trusted);
        chmod(&sub, 0o777);
        let via = dir.join("via.so");
        std::os::unix::fs::symlink(&inner, &via).unwrap();
        assert!(matches!(trust_verdict(&via), Trust::Untrusted(_)), "the link target's directories count");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trust_walk_reports_missing_files() {
        let Trust::Untrusted(why) = trust_verdict(std::path::Path::new("/nonexistent-wz/plugin.so")) else { panic!() };
        assert!(why.contains("cannot be inspected"), "{why}");
    }

    #[test]
    fn trust_walk_handles_repeated_symlink_prefixes_and_loops() {
        let dir = scratch("trust-symlinks");
        if trust_verdict(&dir) != Trust::Trusted {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let real = dir.join("real/nested");
        std::fs::create_dir_all(&real).unwrap();
        let plugin = real.join("plugin.so");
        std::fs::write(&plugin, b"p").unwrap();
        chmod(&plugin, 0o644);
        let alias = dir.join("alias");
        std::os::unix::fs::symlink(&real, &alias).unwrap();
        let link2 = dir.join("link2.so");
        std::os::unix::fs::symlink(alias.join("plugin.so"), &link2).unwrap();
        assert_eq!(trust_verdict(&link2), Trust::Trusted);

        // Symlink loop still fails closed with "too many symbolic links".
        let a = dir.join("loop-a");
        let b = dir.join("loop-b");
        std::os::unix::fs::symlink(&b, &a).unwrap();
        std::os::unix::fs::symlink(&a, &b).unwrap();
        let Trust::Untrusted(why) = trust_verdict(&a) else { panic!("loop must be untrusted") };
        assert!(why.contains("too many symbolic links"), "{why}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
