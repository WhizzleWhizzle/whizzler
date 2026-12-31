//! Git facts read directly (HEAD, refs, `gitdir:` files, the common directory) and
//! the `git` subprocess helpers (stdin and stderr closed).

use std::{
    time::{Duration, Instant, SystemTime},
    process::{Command, Stdio},
    path::{Path, PathBuf},
    collections::HashSet,
};

const GIT_PROGRAM: &str = "git";
const DOT_GIT: &str = ".git";
/// Variables that redirect Git away from the discovered repository.
pub(crate) const GIT_REDIRECT_VARS: [&str; 5] =
    ["GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY"];
/// Git object ids are SHA-1 (20 bytes) unless the repository uses SHA-256.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectFormat {
    Sha1,
    Sha256,
}

impl ObjectFormat {
    pub(crate) fn id_bytes(self) -> usize {
        match self {
            ObjectFormat::Sha1 => 20,
            ObjectFormat::Sha256 => 32,
        }
    }

    pub(crate) fn hash(self, data: &[&[u8]]) -> Vec<u8> {
        match self {
            ObjectFormat::Sha1 => {
                let mut h = super::gitsha1::GitSha1::new();
                for part in data {
                    h.update(part);
                }
                h.finish().to_vec()
            }
            ObjectFormat::Sha256 => {
                let mut h = wz_runtime::conductor::sha256::Sha256::new();
                for part in data {
                    h.update(part);
                }
                h.finish().to_vec()
            }
        }
    }
}

/// Where a checkout's Git data lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GitPlace {
    /// The work-tree root (the directory holding `.git`).
    pub checkout_top: PathBuf,
    /// The per-worktree Git directory (HEAD, index).
    pub git_dir: PathBuf,
    /// The common directory (refs, packed-refs, config).
    pub common_dir: PathBuf,
}

/// Finds the nearest `.git` (directory or `gitdir:` file) at or above `start`.
pub(crate) fn discover(start: &Path) -> Option<GitPlace> {
    let mut cursor = Some(start);
    while let Some(dir) = cursor {
        let dot = dir.join(DOT_GIT);
        if let Ok(meta) = std::fs::symlink_metadata(&dot) {
            let git_dir = if meta.is_dir() {
                dot
            } else if meta.is_file() {
                let text = std::fs::read_to_string(&dot).ok()?;
                let target = text.lines().next()?.strip_prefix("gitdir:")?.trim();
                let target = Path::new(target);
                if target.is_absolute() { target.to_path_buf() } else { dir.join(target) }
            } else {
                return None;
            };
            let common_dir = match std::fs::read_to_string(git_dir.join("commondir")) {
                Ok(text) => {
                    let rel = Path::new(text.trim());
                    if rel.is_absolute() { rel.to_path_buf() } else { git_dir.join(rel) }
                }
                Err(_) => git_dir.clone(),
            };
            return Some(GitPlace { checkout_top: dir.to_path_buf(), git_dir, common_dir });
        }
        cursor = dir.parent();
    }
    None
}

fn is_object_id(text: &str) -> bool {
    (text.len() == 40 || text.len() == 64) && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The commit `HEAD` names: detached ids directly; symbolic refs through loose refs,
/// then packed refs (both in the common directory, worktree refs in the git dir first).
pub(crate) fn read_head(place: &GitPlace) -> Option<String> {
    let head = std::fs::read_to_string(place.git_dir.join("HEAD")).ok()?;
    let head = head.trim();
    if is_object_id(head) {
        return Some(head.to_string());
    }
    let mut name = head.strip_prefix("ref:")?.trim().to_string();
    for _ in 0..8 {
        if name.split('/').any(|p| p.is_empty() || p == ".." || p == ".") {
            return None;
        }
        let loose = [place.git_dir.join(&name), place.common_dir.join(&name)]
            .into_iter()
            .find_map(|p| std::fs::read_to_string(p).ok());
        match loose.as_deref().map(str::trim) {
            Some(value) if is_object_id(value) => return Some(value.to_string()),
            Some(value) => name = value.strip_prefix("ref:")?.trim().to_string(),
            None => return packed_ref(&place.common_dir, &name),
        }
    }
    None
}

fn packed_ref(common_dir: &Path, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(common_dir.join("packed-refs")).ok()?;
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with('^'))
        .find_map(|l| l.split_once(' ').filter(|(_, n)| *n == name).map(|(id, _)| id.to_string()))
        .filter(|id| is_object_id(id))
}

/// `extensions.objectFormat` of the repository (SHA-1 unless it says sha256).
pub(crate) fn object_format(place: &GitPlace) -> ObjectFormat {
    let Ok(config) = std::fs::read_to_string(place.common_dir.join("config")) else { return ObjectFormat::Sha1 };
    let squeezed: String = config.to_ascii_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
    if squeezed.contains("objectformat=sha256") { ObjectFormat::Sha256 } else { ObjectFormat::Sha1 }
}

#[cfg(target_os = "macos")]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(target_os = "macos")]
fn first_git_in_path(path_env: &std::ffi::OsStr) -> Option<PathBuf> {
    for dir in std::env::split_paths(path_env) {
        // Conservative fail-closed: relative/empty PATH entries depend on subprocess CWD.
        if dir.as_os_str().is_empty() || !dir.is_absolute() {
            return None;
        }
        let candidate = dir.join(GIT_PROGRAM);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn discover_real_macos_git() -> Option<PathBuf> {
    if let Ok(target) = std::fs::read_link("/var/db/xcode_select_link") {
        let dev_dir = if target.is_absolute() {
            target
        } else {
            Path::new("/var/db").join(target)
        };
        let candidate = dev_dir.join("usr/bin/git");
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    for candidate in [
        "/Applications/Xcode.app/Contents/Developer/usr/bin/git",
        "/Library/Developer/CommandLineTools/usr/bin/git",
    ] {
        let path = PathBuf::from(candidate);
        if is_executable_file(&path) {
            return Some(path);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn resolve_macos_git(
    path_env: Option<&std::ffi::OsStr>,
    developer_dir: Option<&std::ffi::OsStr>,
    real_git: impl FnOnce() -> Option<PathBuf>,
) -> Option<PathBuf> {
    if GIT_PROGRAM != "git" {
        return None;
    }
    let first = first_git_in_path(path_env?)?;
    if first != Path::new("/usr/bin/git") {
        return None;
    }
    if let Some(dev_dir) = developer_dir.filter(|v| !v.is_empty()) {
        let dev_path = Path::new(dev_dir);
        if !dev_path.is_absolute() {
            return None;
        }
        let candidate = dev_path.join("usr/bin/git");
        return is_executable_file(&candidate).then_some(candidate);
    }
    real_git()
}

/// Builds a `Command` for `git`. On macOS, bypasses the `/usr/bin/git` `xcrun` shim
/// when `/usr/bin/git` is first on `PATH` and `DEVELOPER_DIR` is not redirecting it
/// elsewhere, without overriding custom/Homebrew `git` earlier in `PATH`.
fn git_command() -> Command {
    #[cfg(target_os = "macos")]
    {
        static REAL_MACOS_GIT: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
        let path_env = std::env::var_os("PATH");
        let dev_dir = std::env::var_os("DEVELOPER_DIR");
        if let Some(real) = resolve_macos_git(
            path_env.as_deref(),
            dev_dir.as_deref(),
            || REAL_MACOS_GIT.get_or_init(discover_real_macos_git).clone(),
        ) {
            return Command::new(real);
        }
    }
    Command::new(GIT_PROGRAM)
}

/// Runs `git <args>` in `dir` with stdin and stderr closed; stdout on success.
pub(crate) fn git_output(dir: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let output = git_command()
        .args(args)
        .current_dir(dir)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

/// Refreshes `.git/index` stat-cache entries quietly before Cargo starts so stale
/// entries from copied or cloned checkouts do not cause `git describe --dirty` to
/// rewrite `.git/index` mid-build. Clears `GIT_OPTIONAL_LOCKS` only for this helper
/// (Cargo keeps `GIT_OPTIONAL_LOCKS=0`), uses null stdio, and fails open on error or
/// timeout.
pub(crate) fn refresh_index(checkout_top: &Path, timeout: Duration) -> bool {
    let Ok(mut child) = git_command()
        .args(["update-index", "-q", "--refresh"])
        .current_dir(checkout_top)
        .env_remove("GIT_OPTIONAL_LOCKS")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    let deadline = Instant::now() + timeout;
    let mut pause = Duration::from_millis(1);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(pause.min(deadline - now));
                pause = (pause * 2).min(Duration::from_millis(25));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return false;
            }
        }
    }
}

/// Modification time of `<git_dir>/index`, if readable.
pub(crate) fn index_mtime(git_dir: &Path) -> Option<SystemTime> {
    std::fs::metadata(git_dir.join("index")).and_then(|m| m.modified()).ok()
}

/// The tree id of a commit.
pub(crate) fn tree_of(checkout_top: &Path, commit: &str) -> Option<String> {
    let spec = format!("{commit}^{{tree}}");
    let out = git_output(checkout_top, &["rev-parse", "--verify", "--quiet", &spec])?;
    let text = String::from_utf8(out).ok()?;
    let id = text.trim();
    is_object_id(id).then(|| id.to_string())
}

/// Retain the index mode so a directory replacing a tracked file can never
/// be mistaken for an uninitialized submodule. Reject unmerged stages.
pub(super) fn tracked_entries(top: &Path) -> Option<Vec<(String, bool)>> {
    let out = git_output(top, &["ls-files", "--stage", "-z", "--full-name"])?;
    out.split(|&b| b == 0)
        .filter(|row| !row.is_empty())
        .map(|row| {
            let (meta, path) = std::str::from_utf8(row).ok()?.split_once('\t')?;
            let (mode, rest) = meta.split_once(' ')?;
            rest.strip_suffix(" 0")?;
            Some((path.to_owned(), mode == "160000"))
        })
        .collect()
}

pub(super) fn empty_gitlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|m| m.is_dir())
        && std::fs::read_dir(path).is_ok_and(|mut entries| entries.next().is_none())
}

/// Every tracked path (relative to the work-tree root, `/`-separated).
pub(crate) fn tracked_paths(checkout_top: &Path) -> Option<HashSet<String>> {
    let out = git_output(checkout_top, &["ls-files", "-z", "--full-name"])?;
    Some(
        out.split(|b| *b == 0)
            .filter(|p| !p.is_empty())
            .filter_map(|p| std::str::from_utf8(p).ok().map(str::to_string))
            .collect(),
    )
}

/// A Git linked worktree metadata entry under `<common_dir>/worktrees/<name>` whose
/// checkout directory or `.git` pointer no longer exists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OrphanGitWorktree {
    /// `<common_dir>/worktrees/<name>` metadata directory.
    pub admin_dir: PathBuf,
    /// The missing worktree checkout path referenced by `gitdir`.
    pub checkout_path: PathBuf,
}

/// Inspects `<common_dir>/worktrees/*` for the repository containing `start` (if any)
/// and returns every linked worktree entry whose `gitdir` target no longer exists.
/// Locked worktrees (carrying a `locked` marker file) are never flagged as orphans.
pub(crate) fn detect_orphan_worktrees(start: &Path) -> Vec<OrphanGitWorktree> {
    let Some(place) = discover(start) else {
        return Vec::new();
    };
    detect_orphan_worktrees_in(&place.common_dir)
}

pub(crate) fn detect_orphan_worktrees_in(common_dir: &Path) -> Vec<OrphanGitWorktree> {
    let worktrees_dir = common_dir.join("worktrees");
    let Ok(entries) = std::fs::read_dir(&worktrees_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let admin_dir = entry.path();
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        // Respect `git worktree lock`.
        if admin_dir.join("locked").exists() {
            continue;
        }
        let Ok(gitdir_text) = std::fs::read_to_string(admin_dir.join("gitdir")) else {
            continue;
        };
        let raw_target = gitdir_text.trim();
        if raw_target.is_empty() {
            continue;
        }
        let dot_git = Path::new(raw_target);
        let dot_git = if dot_git.is_absolute() {
            dot_git.to_path_buf()
        } else {
            admin_dir.join(dot_git)
        };
        let checkout_path = dot_git
            .file_name()
            .is_some_and(|n| n == DOT_GIT)
            .then(|| dot_git.parent().map(Path::to_path_buf))
            .flatten()
            .unwrap_or_else(|| dot_git.clone());
        if !dot_git.exists() || !checkout_path.is_dir() {
            out.push(OrphanGitWorktree { admin_dir, checkout_path });
        }
    }
    out.sort_by(|a, b| a.admin_dir.cmp(&b.admin_dir));
    out
}

/// True when `dir` is missing on disk or points to a broken `.git` `gitdir:` target.
pub(crate) fn checkout_path_is_orphan(dir: &Path) -> bool {
    if !dir.is_dir() {
        return true;
    }
    let dot = dir.join(DOT_GIT);
    if let Ok(meta) = std::fs::symlink_metadata(&dot)
        && meta.is_file()
        && let Ok(text) = std::fs::read_to_string(&dot)
        && let Some(target) = text.lines().next().and_then(|l| l.strip_prefix("gitdir:")).map(str::trim)
    {
        let target = Path::new(target);
        let resolved = if target.is_absolute() { target.to_path_buf() } else { dir.join(target) };
        return !resolved.is_dir();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    #[test]
    fn gitdir_reads_head_through_worktree_files_and_packed_refs() {
        let top = scratch_dir("gitdir");
        let common = top.join("main.git");
        std::fs::create_dir_all(common.join("refs/heads")).unwrap();
        let wt_git = common.join("worktrees/wt");
        std::fs::create_dir_all(&wt_git).unwrap();
        std::fs::write(wt_git.join("commondir"), "../..\n").unwrap();
        let checkout = top.join("checkout/sub");
        std::fs::create_dir_all(&checkout).unwrap();
        std::fs::write(top.join("checkout/.git"), format!("gitdir: {}\n", wt_git.display())).unwrap();
        let place = discover(&checkout).unwrap();
        assert_eq!(place.checkout_top, top.join("checkout"));
        assert_eq!(place.git_dir, wt_git);
        let id = "1".repeat(40);
        std::fs::write(wt_git.join("HEAD"), "ref: refs/heads/feature\n").unwrap();
        std::fs::write(common.join("packed-refs"), format!("# pack-refs\n{id} refs/heads/feature\n^{}\n", "2".repeat(40))).unwrap();
        assert_eq!(read_head(&place), Some(id.clone()));
        let loose = "3".repeat(40);
        std::fs::write(common.join("refs/heads/feature"), format!("{loose}\n")).unwrap();
        assert_eq!(read_head(&place), Some(loose));
        std::fs::write(wt_git.join("HEAD"), format!("{}\n", "4".repeat(64))).unwrap();
        assert_eq!(read_head(&place), Some("4".repeat(64)));
        std::fs::write(wt_git.join("HEAD"), "ref: refs/../../escape\n").unwrap();
        assert_eq!(read_head(&place), None);
        #[cfg(unix)]
        {
            assert_eq!(object_format(&place), ObjectFormat::Sha1);
            std::fs::write(common.join("config"), "[extensions]\n\tobjectFormat = sha256\n").unwrap();
            assert_eq!(object_format(&place), ObjectFormat::Sha256);
        }
    }

    #[test]
    fn refresh_index_updates_stale_stat_entries_even_with_optional_locks_zero() {
        let s = crate::cast::fixture::scene("gitdir-refresh");
        let place = discover(&s.repo).unwrap();
        let main_rs = s.repo.join("src/main.rs");
        let original = std::fs::metadata(&main_rs).unwrap().modified().unwrap();
        std::fs::File::options()
            .write(true)
            .open(&main_rs)
            .unwrap()
            .set_modified(original + Duration::from_secs(2))
            .unwrap();
        let index_before = std::fs::read(place.git_dir.join("index")).unwrap();
        let _guard = crate::testkit::EnvGuard::set("GIT_OPTIONAL_LOCKS", Some("0"));
        assert!(refresh_index(&s.repo, Duration::from_secs(10)));
        let index_after = std::fs::read(place.git_dir.join("index")).unwrap();
        assert_ne!(index_after, index_before, "refresh_index must clear GIT_OPTIONAL_LOCKS");
        assert!(index_mtime(&place.git_dir).is_some());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn resolve_macos_git_respects_path_precedence_and_developer_dir() {
        let dir = scratch_dir("gitdir-macos-shim");
        let fake_bin = dir.join("bin");
        std::fs::create_dir_all(&fake_bin).unwrap();
        let fake_git = fake_bin.join("git");
        std::fs::write(&fake_git, b"#!/bin/sh\nexit 0\n").unwrap();
        crate::fsguard::chmod_path(&fake_git, 0o755).unwrap();

        let dev_dir = dir.join("Dev");
        let dev_git = dev_dir.join("usr/bin/git");
        std::fs::create_dir_all(dev_git.parent().unwrap()).unwrap();
        std::fs::write(&dev_git, b"#!/bin/sh\nexit 0\n").unwrap();
        crate::fsguard::chmod_path(&dev_git, 0o755).unwrap();

        // Custom git earlier in PATH is never overridden.
        let custom_path = std::env::join_paths([fake_bin.as_path(), Path::new("/usr/bin")]).unwrap();
        assert_eq!(
            resolve_macos_git(Some(custom_path.as_os_str()), None, || Some(dev_git.clone())),
            None
        );

        // `/usr/bin/git` first in PATH honors DEVELOPER_DIR override and otherwise uses resolved real git.
        let shim_path = std::ffi::OsStr::new("/usr/bin");
        assert_eq!(
            resolve_macos_git(Some(shim_path), Some(dev_dir.as_os_str()), || None),
            Some(dev_git.clone())
        );
        let missing_dev = dir.join("MissingDev");
        assert_eq!(
            resolve_macos_git(Some(shim_path), Some(missing_dev.as_os_str()), || Some(dev_git.clone())),
            None
        );
        assert_eq!(
            resolve_macos_git(Some(shim_path), None, || Some(dev_git.clone())),
            Some(dev_git)
        );
    }
}
