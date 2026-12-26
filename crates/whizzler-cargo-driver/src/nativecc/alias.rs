//! The C/C++ alias directory (D5) and the search for the real tool behind an alias.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use wz_runtime::conductor::sha256::hex_of;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
#[cfg(unix)]
use crate::routing::{CC_ALIAS_LEAVES, IDENTITY_PROBE_ALIAS};

/// Alias directories are named `cc-alias-<16 hex>`.
pub const ALIAS_DIR_PREFIX: &str = "cc-alias-";

/// Prefers a tiny sibling `whizzler-cc` fast-path binary beside `self_exe` when present,
/// falling back to `self_exe` (`whizzler`) when unbundled (e.g., dev/test binaries).
#[cfg(unix)]
pub fn resolve_cc_wrapper_exe(self_exe: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    if let Some(dir) = self_exe.parent() {
        let candidate = dir.join("whizzler-cc");
        if std::fs::metadata(&candidate)
            .is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
        {
            return candidate;
        }
    }
    self_exe.to_path_buf()
}

/// `$WHIZZLER_HOME/cache/cc-alias-<first 16 hex of sha(self_exe + wrapper identity)>/`.
pub fn shim_den_path(home: &Path, self_exe: &Path) -> PathBuf {
    #[cfg(unix)]
    let wrapper_part = {
        let wrapper = resolve_cc_wrapper_exe(self_exe);
        if wrapper != self_exe {
            format!("\n{}\n{}", wrapper.display(), crate::pool::berth::inode_stamp(&wrapper))
        } else {
            String::new()
        }
    };
    #[cfg(not(unix))]
    let wrapper_part = String::new();
    let identity = format!(
        "{}\n{}{}",
        self_exe.display(),
        crate::pool::berth::inode_stamp(self_exe),
        wrapper_part
    );
    home.join("cache").join(format!("{ALIAS_DIR_PREFIX}{}", &hex_of(identity.as_bytes())[..16]))
}

fn is_shim_den_with(dir: &Path, native_wrappers: Option<&OsStr>) -> bool {
    if dir.file_name().and_then(OsStr::to_str).is_some_and(|n| n.starts_with(ALIAS_DIR_PREFIX)) {
        return true;
    }
    native_wrappers.filter(|v| !v.is_empty()).is_some_and(|marked| Path::new(marked) == dir)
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
            let Some(found) = crate::toolfacts::run::find_on_path(name, Some(&one), pathext) else {
                continue;
            };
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

#[cfg(not(unix))]
pub fn ready_alias_dir(_home: &Path, _self_exe: &Path) -> std::io::Result<PathBuf> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "C/C++ aliases are Unix only"))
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
