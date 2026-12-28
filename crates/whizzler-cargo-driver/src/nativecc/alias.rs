//! The C/C++ alias directory (D5) and the search for the real tool behind an alias.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use wz_runtime::conductor::sha256::hex_of;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
#[cfg(any(unix, windows))]
use crate::routing::{CC_ALIAS_LEAVES, IDENTITY_PROBE_ALIAS};

/// Alias directories are named `cc-alias-<16 hex>`.
pub const ALIAS_DIR_PREFIX: &str = "cc-alias-";

/// Prefers a tiny sibling `whizzler-cc` fast-path binary beside `self_exe` when present,
/// falling back to `self_exe` (`whizzler`) when unbundled (e.g., dev/test binaries).
#[cfg(any(unix, windows))]
pub fn resolve_cc_wrapper_exe(self_exe: &Path) -> PathBuf {
    if let Some(dir) = self_exe.parent() {
        let candidate = dir.join(crate::toolfacts::run::exe_leaf("whizzler-cc"));
        #[cfg(unix)]
        let runnable = {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::metadata(&candidate)
                .is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        };
        #[cfg(not(unix))]
        let runnable = std::fs::metadata(&candidate).is_ok_and(|m| m.is_file());
        if runnable {
            return candidate;
        }
    }
    self_exe.to_path_buf()
}

/// Stable file stamp for `shim_den_path` that is invariant under hard-link
/// creation (`CreateHardLinkW` on Windows NTFS / `link(2)` on Unix), which bumps
/// `ctime` every time `ready_alias_dir` hard-links an alias into `cc-alias-<hash>`.
fn alias_target_stamp(path: &Path) -> String {
    crate::pool::berth::artifact_stamp(path)
}

/// `$WHIZZLER_HOME/cache/cc-alias-<first 16 hex of sha(self_exe + wrapper identity)>/`.
pub fn shim_den_path(home: &Path, self_exe: &Path) -> PathBuf {
    #[cfg(any(unix, windows))]
    let wrapper_part = {
        let wrapper = resolve_cc_wrapper_exe(self_exe);
        if wrapper != self_exe {
            format!("\n{}\n{}", wrapper.display(), alias_target_stamp(&wrapper))
        } else {
            String::new()
        }
    };
    #[cfg(not(any(unix, windows)))]
    let wrapper_part = String::new();
    let identity = format!(
        "{}\n{}{}",
        self_exe.display(),
        alias_target_stamp(self_exe),
        wrapper_part
    );
    home.join("cache").join(format!("{ALIAS_DIR_PREFIX}{}", &hex_of(identity.as_bytes())[..16]))
}

#[cfg(windows)]
fn normalize_win_dir_key(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    let unified = stripped.replace('/', "\\");
    let trimmed = unified.trim_end_matches('\\');
    if trimmed.is_empty() {
        unified.to_ascii_lowercase()
    } else {
        trimmed.to_ascii_lowercase()
    }
}

fn is_shim_den_with(dir: &Path, native_wrappers: Option<&OsStr>) -> bool {
    if dir.file_name().and_then(OsStr::to_str).is_some_and(|n| {
        if cfg!(windows) {
            n.len() >= ALIAS_DIR_PREFIX.len()
                && n[..ALIAS_DIR_PREFIX.len()].eq_ignore_ascii_case(ALIAS_DIR_PREFIX)
        } else {
            n.starts_with(ALIAS_DIR_PREFIX)
        }
    }) {
        return true;
    }
    native_wrappers.filter(|v| !v.is_empty()).is_some_and(|marked| {
        let marked_path = Path::new(marked);
        if marked_path == dir {
            return true;
        }
        #[cfg(windows)]
        {
            if whizzler_depot::same_file_identity(marked_path, dir)
                || normalize_win_dir_key(marked_path) == normalize_win_dir_key(dir)
            {
                return true;
            }
        }
        false
    })
}

/// True for a directory whizzler made for its aliases (never searched for a real tool).
pub fn is_shim_den(dir: &Path, env: &ConductorEnv) -> bool {
    is_shim_den_with(dir, env.get(names::NATIVE_WRAPPERS))
}

/// The first `name` on `PATH` that is neither in an alias directory nor whizzler itself.
/// Accepts raw env slices so bypassed compiler probes avoid building `ConductorEnv`.
pub fn seek_real_tool_in(
    name: &str,
    path_var: Option<&OsStr>,
    pathext: Option<&OsStr>,
    native_wrappers: Option<&OsStr>,
    self_exe: &Path,
) -> Option<PathBuf> {
    let path_var = path_var?;
    #[cfg(unix)]
    let mut self_id: Option<Option<(u64, u64)>> = None;
    #[cfg(not(unix))]
    let mut me: Option<PathBuf> = None;
    #[cfg(unix)]
    let _ = pathext;
    for dir in std::env::split_paths(path_var) {
        if dir.as_os_str().is_empty() || is_shim_den_with(&dir, native_wrappers) {
            continue;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
            let candidate = dir.join(name);
            let m = match std::fs::metadata(&candidate) {
                Ok(m) if m.is_file() && (m.permissions().mode() & 0o111 != 0) => m,
                _ => continue,
            };
            let me_id = *self_id.get_or_insert_with(|| std::fs::metadata(self_exe).ok().map(|sm| (sm.dev(), sm.ino())));
            if me_id.is_some_and(|id| id == (m.dev(), m.ino())) {
                continue;
            }
            return Some(candidate);
        }
        #[cfg(not(unix))]
        {
            let one = std::env::join_paths([&dir]).ok()?;
            let pathext_eff = pathext.filter(|p| !p.is_empty());
            let Some(found) = crate::toolfacts::run::find_on_path(name, Some(&one), pathext_eff) else {
                continue;
            };
            if whizzler_depot::same_file_identity(&found, self_exe) {
                continue;
            }
            let me_canon = me.get_or_insert_with(|| std::fs::canonicalize(self_exe).unwrap_or_else(|_| self_exe.to_path_buf()));
            if std::fs::canonicalize(&found).is_ok_and(|c| c == *me_canon) {
                continue;
            }
            return Some(found);
        }
    }
    None
}

/// The first `name` on `PATH` that is neither in an alias directory nor whizzler itself.
pub fn seek_real_tool(name: &str, env: &ConductorEnv, self_exe: &Path) -> Option<PathBuf> {
    seek_real_tool_in(name, env.get(names::PATH), env.get(names::PATHEXT), env.get(names::NATIVE_WRAPPERS), self_exe)
}

/// `PATH` without whizzler's alias directories, using raw env slices.
pub fn path_past_shim_dens_in(path_var: Option<&OsStr>, native_wrappers: Option<&OsStr>) -> Option<std::ffi::OsString> {
    let path_var = path_var?;
    std::env::join_paths(
        std::env::split_paths(path_var).filter(|dir| dir.as_os_str().is_empty() || !is_shim_den_with(dir, native_wrappers)),
    )
    .ok()
}

/// `PATH` without whizzler's alias directories, for the real tool behind an alias.
/// Another tool's compiler shim (kache, for one) that looks on `PATH` for the next
/// `cc` would otherwise find the alias again, and the two would run each other forever.
pub fn path_past_shim_dens(env: &ConductorEnv) -> Option<std::ffi::OsString> {
    path_past_shim_dens_in(env.get(names::PATH), env.get(names::NATIVE_WRAPPERS))
}

/// Creates (or refreshes) the alias directory: symlinks compiler aliases to the thin
/// sibling `whizzler-cc` launcher when present (else `self_exe`), and `whizzler-cc-id`
/// directly to `self_exe`.
#[cfg(unix)]
pub fn ready_alias_dir(home: &Path, self_exe: &Path) -> std::io::Result<PathBuf> {
    let dir = shim_den_path(home, self_exe);
    whizzler_depot::mint_owner_dirs(&dir)?;
    let wrapper = resolve_cc_wrapper_exe(self_exe);
    for (leaf, target) in CC_ALIAS_LEAVES
        .iter()
        .map(|l| (*l, wrapper.as_path()))
        .chain(std::iter::once((IDENTITY_PROBE_ALIAS, self_exe)))
    {
        let link = dir.join(leaf);
        if std::fs::read_link(&link).is_ok_and(|t| t == target) {
            continue;
        }
        let twin = whizzler_depot::scratch_twin(&link);
        std::os::unix::fs::symlink(target, &twin)?;
        if let Err(e) = std::fs::rename(&twin, &link) {
            let _ = std::fs::remove_file(&twin);
            return Err(e);
        }
    }
    Ok(dir)
}

#[cfg(windows)]
fn replace_win_alias(src: &Path, dest: &Path) -> std::io::Result<()> {
    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    const ERROR_ALREADY_EXISTS: i32 = 183;

    match std::fs::rename(src, dest) {
        Ok(()) => Ok(()),
        Err(err)
            if (err.kind() == std::io::ErrorKind::PermissionDenied
                || matches!(
                    err.raw_os_error(),
                    Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION | ERROR_ALREADY_EXISTS)
                ))
                && std::fs::symlink_metadata(dest).is_ok() =>
        {
            let aside = whizzler_depot::scratch_twin(dest);
            if std::fs::rename(dest, &aside).is_err() {
                return Err(err);
            }
            match std::fs::rename(src, dest) {
                Ok(()) => {
                    let _ = std::fs::remove_file(&aside);
                    Ok(())
                }
                Err(place_err) => {
                    let _ = std::fs::rename(&aside, dest);
                    Err(place_err)
                }
            }
        }
        Err(err) => Err(err),
    }
}

#[cfg(windows)]
fn materialize_win_alias(target: &Path, alias_path: &Path) -> std::io::Result<()> {
    if whizzler_depot::same_file_identity(alias_path, target) {
        return Ok(());
    }
    if let (Ok(am), Ok(tm)) = (std::fs::symlink_metadata(alias_path), std::fs::metadata(target))
        && am.is_file()
        && !am.file_type().is_symlink()
        && am.len() == tm.len()
        && am.modified().ok() == tm.modified().ok()
    {
        return Ok(());
    }
    let twin = whizzler_depot::scratch_twin(alias_path);
    let staged = if std::fs::hard_link(target, &twin).is_ok() {
        Ok(())
    } else {
        let _ = std::fs::remove_file(&twin);
        whizzler_depot::duplicate_into(target, &twin)
            .map(|_| ())
            .or_else(|_| std::fs::copy(target, &twin).map(|_| ()))
    };
    if let Err(err) = staged {
        let _ = std::fs::remove_file(&twin);
        return Err(err);
    }
    if !whizzler_depot::same_file_identity(&twin, target)
        && let Ok(tm) = std::fs::metadata(target)
        && let Ok(mtime) = tm.modified()
    {
        let _ = std::fs::OpenOptions::new()
            .write(true)
            .open(&twin)
            .and_then(|f| f.set_modified(mtime));
    }
    if let Err(err) = replace_win_alias(&twin, alias_path) {
        let _ = std::fs::remove_file(&twin);
        if whizzler_depot::same_file_identity(alias_path, target)
            || std::fs::metadata(alias_path).is_ok_and(|m| m.is_file())
        {
            return Ok(());
        }
        return Err(err);
    }
    Ok(())
}

/// Creates (or refreshes) the Windows shadow compiler directory without requiring
/// symlink/Developer Mode privileges: materializes `.exe` aliases via same-volume
/// hard-links with fallback to CoW clone / byte copy.
#[cfg(windows)]
pub fn ready_alias_dir(home: &Path, self_exe: &Path) -> std::io::Result<PathBuf> {
    let dir = shim_den_path(home, self_exe);
    whizzler_depot::mint_owner_dirs(&dir)?;
    let wrapper = resolve_cc_wrapper_exe(self_exe);
    for (leaf, target) in CC_ALIAS_LEAVES
        .iter()
        .map(|l| (*l, wrapper.as_path()))
        .chain(std::iter::once((IDENTITY_PROBE_ALIAS, self_exe)))
    {
        let alias_path = dir.join(crate::toolfacts::run::exe_leaf(leaf));
        materialize_win_alias(target, &alias_path)?;
    }
    Ok(dir)
}

#[cfg(not(any(unix, windows)))]
pub fn ready_alias_dir(_home: &Path, _self_exe: &Path) -> std::io::Result<PathBuf> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "C/C++ aliases are unsupported on this platform"))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::os::unix::fs::PermissionsExt as _;

    /// Writes an executable `#!/bin/sh` stub at `path`, making its directory first.
    fn plant_stub(path: &Path) {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).expect("stub dir");
        }
        std::fs::write(path, "#!/bin/sh\n").expect("stub");
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).expect("stub mode");
    }

    #[test]
    fn alias_search_skips_alias_dirs_and_self() {
        let mut root = std::env::temp_dir();
        root.push(format!("wzcc-alias-{}", std::process::id()));
        if root.exists() {
            std::fs::remove_dir_all(&root).expect("clear alias scratch");
        }
        let me = root.join("bin").join("whizzler");
        plant_stub(&me);
        let aliases = ready_alias_dir(&root.join("home"), &me).unwrap();
        assert!(aliases.file_name().unwrap().to_string_lossy().starts_with(ALIAS_DIR_PREFIX));
        assert_eq!(std::fs::read_link(aliases.join("cc")).unwrap(), me);
        assert_eq!(std::fs::read_link(aliases.join(IDENTITY_PROBE_ALIAS)).unwrap(), me);
        let self_link = root.join("selfdir");
        std::fs::create_dir_all(&self_link).unwrap();
        std::os::unix::fs::symlink(&me, self_link.join("cc")).unwrap();
        let real = root.join("real");
        plant_stub(&real.join("cc"));
        let path = std::env::join_paths([&aliases, &self_link, &real]).unwrap();
        let env = ConductorEnv::seeded_with([(OsString::from("PATH"), path)]);
        assert_eq!(seek_real_tool("cc", &env, &me), Some(real.join("cc")));
        let only_aliases = ConductorEnv::seeded_with([(OsString::from("PATH"), aliases.clone().into_os_string())]);
        assert_eq!(seek_real_tool("cc", &only_aliases, &me), None);
        let past = path_past_shim_dens(&env).unwrap();
        assert_eq!(std::env::split_paths(&past).collect::<Vec<_>>(), vec![self_link.clone(), real.clone()], "alias dirs leave PATH");
        std::fs::remove_dir_all(&root).ok();
    }
}
