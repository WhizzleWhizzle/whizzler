//! The two-line build-script shim (§2.7, §11.9.1, D3.7): text, recognition and the
//! rename-aside rule with rollback.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use wz_runtime::conductor::env_registry::default_on_flag_is_on;

use super::ShimOutcome;
use crate::edition::{inspect_root, RootState};
use crate::fsguard::{open_unfollowed, chmod_path};

/// The internal mode word the shim passes (hard contract, §3.0).
pub(super) const SHIM_MODE_ARG: &str = "--whizzler-build-script";
/// `WHIZZLER_BUILD_SCRIPT_CACHE`: default-on switch of the build-script cache.
pub(super) const ENV_BUILD_SCRIPT_CACHE: &str = "WHIZZLER_BUILD_SCRIPT_CACHE";
/// The running executable must carry exactly this file name (§3.1).
const SELF_EXE_NAME: &str = "whizzler";
const SHIM_PREFIX: &[u8] = b"#!/bin/sh\nexec '";
const SHIM_MARK: &[u8] = b"' --whizzler-build-script '";
const SHIM_LIMIT_BYTES: u64 = 64 * 1024;
/// The real executable is renamed aside to `<leaf>.wz-inner`.
const INNER_SUFFIX: &str = ".wz-inner";
const SHIM_MODE: u32 = 0o755;

/// The cache switch, read with the default-on rule.
pub(super) fn cache_switched_on() -> bool {
    default_on_flag_is_on(std::env::var_os(ENV_BUILD_SCRIPT_CACHE).as_deref())
}

/// Single-quotes `text` for POSIX `sh`, embedding `'` as `'\''`.
pub(super) fn quote_sh(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

/// Exactly the §2.7 two lines.
pub(super) fn shim_text(whizzler: &str, real: &str, root: &str) -> String {
    format!(
        "#!/bin/sh\nexec {} {SHIM_MODE_ARG} {} {} \"$@\"\n",
        quote_sh(whizzler),
        quote_sh(real),
        quote_sh(root)
    )
}

/// A shim: a regular file of at most 64 KiB starting with `#!/bin/sh\nexec '` whose
/// second line contains `' --whizzler-build-script '`.
pub(super) fn wears_shim(path: &Path) -> bool {
    let Ok(file) = open_unfollowed(path) else { return false };
    match file.metadata() {
        Ok(meta) if meta.is_file() && meta.len() <= SHIM_LIMIT_BYTES => {}
        _ => return false,
    }
    let mut bytes = Vec::new();
    if file.take(SHIM_LIMIT_BYTES + 1).read_to_end(&mut bytes).is_err() || bytes.len() as u64 > SHIM_LIMIT_BYTES {
        return false;
    }
    if !bytes.starts_with(SHIM_PREFIX) {
        return false;
    }
    let second = bytes.split(|b| *b == b'\n').nth(1).unwrap_or_default();
    second.windows(SHIM_MARK.len()).any(|w| w == SHIM_MARK)
}

/// `<dir>/<leaf>.wz-inner`.
pub(super) fn inner_path(exe: &Path) -> Option<PathBuf> {
    let leaf = exe.file_name()?.to_str()?;
    Some(exe.with_file_name(format!("{leaf}{INNER_SUFFIX}")))
}

/// §11.9.1 with the running executable given explicitly (tests inject it).
pub(super) fn wrap_as(self_exe: &Path, exe: &Path, depot_root: &Path) -> ShimOutcome {
    if !cfg!(unix) {
        return ShimOutcome::Skipped("not supported on this platform");
    }
    if !cache_switched_on() {
        return ShimOutcome::Skipped("the build-script cache is off");
    }
    if self_exe.file_name().and_then(|n| n.to_str()) != Some(SELF_EXE_NAME) {
        return ShimOutcome::Skipped("the running executable is not named whizzler");
    }
    if inspect_root(depot_root) != RootState::Ready {
        return ShimOutcome::Skipped("the depot is not ready");
    }
    match std::fs::symlink_metadata(exe) {
        Ok(meta) if meta.is_file() => {}
        _ => return ShimOutcome::Skipped("not a regular file"),
    }
    if wears_shim(exe) {
        return ShimOutcome::Skipped("already wrapped");
    }
    let Some(inner) = inner_path(exe) else { return ShimOutcome::Skipped("the path is not UTF-8") };
    let dir = match exe.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(parent) => parent.to_path_buf(),
        None => PathBuf::from("."),
    };
    let Ok(real_dir) = std::fs::canonicalize(&dir) else {
        return ShimOutcome::Skipped("cannot resolve the build script directory");
    };
    let Some(inner_leaf) = inner.file_name() else { return ShimOutcome::Skipped("the path is not UTF-8") };
    let real = real_dir.join(inner_leaf);
    let root = if depot_root.is_absolute() {
        depot_root.to_path_buf()
    } else {
        match std::fs::canonicalize(depot_root) {
            Ok(root) => root,
            Err(_) => return ShimOutcome::Skipped("cannot resolve the depot root"),
        }
    };
    let (Some(me), Some(real), Some(root)) = (self_exe.to_str(), real.to_str(), root.to_str()) else {
        return ShimOutcome::Skipped("the path is not UTF-8");
    };
    install(exe, &inner, &shim_text(me, real, root), &write_shim_file)
}

/// Renames `exe` aside to `inner`, writes the shim at `exe`, and renames the real
/// executable back if writing fails.
pub(super) fn install(
    exe: &Path,
    inner: &Path,
    text: &str,
    write: &dyn Fn(&Path, &str) -> io::Result<()>,
) -> ShimOutcome {
    if std::fs::rename(exe, inner).is_err() {
        return ShimOutcome::Skipped("cannot rename the build script aside");
    }
    match write(exe, text) {
        Ok(()) => ShimOutcome::Wrapped,
        Err(_) => {
            // Anything at `exe` now is our partial shim.
            let _ = std::fs::remove_file(exe);
            let _ = std::fs::rename(inner, exe);
            ShimOutcome::Skipped("cannot write the shim")
        }
    }
}

/// Creates the shim exclusively (never through a symlink) and makes it 0755.
fn write_shim_file(path: &Path, text: &str) -> io::Result<()> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(SHIM_MODE).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = opts.open(path)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    chmod_path(path, SHIM_MODE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;
    #[cfg(unix)]
    use crate::testkit::{scratch_depot, EnvGuard};

    #[test]
    fn yields_shim_text_quotes_single_quotes() {
        let text = shim_text("/opt/it's/whizzler", "/t/build-script-build.wz-inner", "/d/depot");
        assert_eq!(
            text,
            "#!/bin/sh\nexec '/opt/it'\\''s/whizzler' --whizzler-build-script '/t/build-script-build.wz-inner' '/d/depot' \"$@\"\n"
        );
    }

    #[cfg(unix)]
    #[test]
    fn yields_shim_quoting_survives_sh() {
        let dir = scratch_dir("yields-quote").join("it's here");
        std::fs::create_dir_all(&dir).unwrap();
        let fake = dir.join("whizzler");
        std::fs::write(&fake, "#!/bin/sh\nfor a in \"$@\"; do printf '%s\\n' \"$a\"; done\n").unwrap();
        chmod_path(&fake, 0o755).unwrap();
        let shim = dir.join("shim");
        std::fs::write(&shim, shim_text(fake.to_str().unwrap(), "/r'eal", "/ro ot")).unwrap();
        let out = std::process::Command::new("/bin/sh").arg(&shim).arg("x y").output().unwrap();
        assert_eq!(String::from_utf8(out.stdout).unwrap(), "--whizzler-build-script\n/r'eal\n/ro ot\nx y\n");
    }

    #[test]
    fn yields_shim_header_recognition() {
        let dir = scratch_dir("yields-header");
        let shim = dir.join("shim");
        std::fs::write(&shim, shim_text("/w/whizzler", "/r", "/d")).unwrap();
        assert!(wears_shim(&shim));
        let plain = dir.join("plain");
        std::fs::write(&plain, b"\x7fELF binary").unwrap();
        assert!(!wears_shim(&plain));
        let near = dir.join("near");
        std::fs::write(&near, "#!/bin/sh\nexec '/w/whizzler' --other '/r'\n").unwrap();
        assert!(!wears_shim(&near));
        let big = dir.join("big");
        let mut text = shim_text("/w/whizzler", "/r", "/d").into_bytes();
        text.extend(vec![b'#'; SHIM_LIMIT_BYTES as usize]);
        std::fs::write(&big, text).unwrap();
        assert!(!wears_shim(&big));
        assert!(!wears_shim(&dir.join("missing")));
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&shim, dir.join("link")).unwrap();
            assert!(!wears_shim(&dir.join("link")));
        }
    }

    #[cfg(unix)]
    #[test]
    fn yields_wrap_renames_aside_and_rolls_back() {
        let _env = EnvGuard::set(ENV_BUILD_SCRIPT_CACHE, None);
        let (root, _depot) = scratch_depot("yields-wrap");
        let build = scratch_dir("yields-wrap-target");
        let exe = build.join("build-script-build");
        std::fs::write(&exe, b"real binary").unwrap();
        let me = Path::new("/usr/local/bin/whizzler");
        assert!(matches!(wrap_as(Path::new("/bin/cargo"), &exe, &root), ShimOutcome::Skipped(_)));
        assert_eq!(wrap_as(me, &exe, &root), ShimOutcome::Wrapped);
        let inner = build.join("build-script-build.wz-inner");
        assert_eq!(std::fs::read(&inner).unwrap(), b"real binary");
        assert!(wears_shim(&exe));
        let text = std::fs::read_to_string(&exe).unwrap();
        assert!(text.contains(&format!("'{}'", inner.display())), "{text}");
        assert!(text.contains(&format!("'{}'", root.display())), "{text}");
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&exe).unwrap().permissions().mode() & 0o777, 0o755);
        }
        assert_eq!(wrap_as(me, &exe, &root), ShimOutcome::Skipped("already wrapped"));

        // Rollback when writing the shim fails.
        let other = build.join("build-script-other");
        std::fs::write(&other, b"other binary").unwrap();
        let other_inner = inner_path(&other).unwrap();
        let failing = |path: &Path, _: &str| -> io::Result<()> {
            std::fs::write(path, b"partial")?;
            Err(io::Error::other("disk full"))
        };
        assert_eq!(install(&other, &other_inner, "x", &failing), ShimOutcome::Skipped("cannot write the shim"));
        assert_eq!(std::fs::read(&other).unwrap(), b"other binary");
        assert!(!other_inner.exists());
    }

    #[cfg(unix)]
    #[test]
    fn yields_wrap_skips_unready_root_and_cache_off() {
        let mut env = EnvGuard::set(ENV_BUILD_SCRIPT_CACHE, None);
        let build = scratch_dir("yields-wrap-skip");
        let exe = build.join("build-script-build");
        std::fs::write(&exe, b"real").unwrap();
        let foreign = scratch_dir("yields-wrap-foreign");
        std::fs::write(foreign.join("old-store-file"), b"x").unwrap();
        let me = Path::new("/bin/whizzler");
        assert_eq!(wrap_as(me, &exe, &foreign), ShimOutcome::Skipped("the depot is not ready"));
        let (root, _depot) = scratch_depot("yields-wrap-skip-depot");
        env.put(ENV_BUILD_SCRIPT_CACHE, Some("0"));
        assert_eq!(wrap_as(me, &exe, &root), ShimOutcome::Skipped("the build-script cache is off"));
        assert_eq!(std::fs::read(&exe).unwrap(), b"real");
        assert!(!build.join("build-script-build.wz-inner").exists());
    }
}
