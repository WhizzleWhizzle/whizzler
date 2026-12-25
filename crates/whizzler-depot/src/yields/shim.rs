//! The two-line build-script shim (§2.7, §11.9.1, D3.7): text, recognition and the
//! rename-aside rule with rollback.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use wz_runtime::conductor::env_registry::default_on_flag_is_on;

use super::ShimOutcome;
use crate::edition::{inspect_root, RootState};
use crate::fsguard::{chmod_path, next_seq, open_unfollowed};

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
/// On macOS, symlink build-script shims store `<real>\n<root>\n` in `<leaf>.wz-shim`
/// so execution reuses `whizzler`'s already-evaluated code signature instead of triggering
/// a fresh ~260 ms serialized `syspolicyd` evaluation for every `#!/bin/sh` script.
const SIDECAR_SUFFIX: &str = ".wz-shim";
const SYMLINK_SHIM_HEADER: &str = "whizzler-build-script-shim 1";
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

/// `<dir>/<leaf>.wz-shim`.
pub(super) fn sidecar_path(exe: &Path) -> Option<PathBuf> {
    let leaf = exe.file_name()?.to_str()?;
    Some(exe.with_file_name(format!("{leaf}{SIDECAR_SUFFIX}")))
}

fn read_sidecar_file(sidecar: &Path) -> Option<(PathBuf, PathBuf)> {
    let file = open_unfollowed(sidecar).ok()?;
    match file.metadata() {
        Ok(meta) if meta.is_file() && meta.len() <= SHIM_LIMIT_BYTES => {}
        _ => return None,
    }
    let mut bytes = Vec::new();
    if file.take(SHIM_LIMIT_BYTES + 1).read_to_end(&mut bytes).is_err() || bytes.len() as u64 > SHIM_LIMIT_BYTES {
        return None;
    }
    let text = std::str::from_utf8(&bytes).ok()?;
    let mut lines = text.lines();
    if lines.next()? != SYMLINK_SHIM_HEADER {
        return None;
    }
    let real = lines.next()?;
    let root = lines.next()?;
    if real.is_empty() || root.is_empty() || lines.next().is_some() || real.contains('\0') || root.contains('\0') {
        return None;
    }
    Some((PathBuf::from(real), PathBuf::from(root)))
}

/// Resolves the sibling `<underscored>-*.wz-shim` when an older Cargo hardlinks or copies
/// a symlinked `build_script_build-<hash>` to `build-script-build` without its sidecar.
fn find_uplifted_sidecar(path: &Path) -> Option<PathBuf> {
    let leaf = path.file_name()?.to_str()?;
    if !leaf.starts_with("build-script-") {
        return None;
    }
    let meta = std::fs::symlink_metadata(path).ok()?;
    let is_symlink = meta.file_type().is_symlink();
    if !is_symlink && !meta.is_file() {
        return None;
    }
    let parent = path.parent()?;
    let prefix = format!("{}-", leaf.replace('-', "_"));
    let path_target = if is_symlink { std::fs::read_link(path).ok() } else { None };
    #[cfg(unix)]
    let target_id = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    let mut unique: Option<PathBuf> = None;
    let mut multiple_sidecars = false;
    let mut sibling_bins = 0usize;
    for entry in std::fs::read_dir(parent).ok()? {
        let Ok(entry) = entry else { continue };
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        if !name_str.starts_with(&prefix) {
            continue;
        }
        if let Some(stem) = name_str.strip_suffix(SIDECAR_SUFFIX) {
            let sidecar = entry.path();
            let sibling_exe = parent.join(stem);
            if let Ok(sib_meta) = std::fs::symlink_metadata(&sibling_exe) {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;
                    if (sib_meta.dev(), sib_meta.ino()) == target_id {
                        return Some(sidecar);
                    }
                }
                if is_symlink
                    && sib_meta.file_type().is_symlink()
                    && path_target.is_some()
                    && std::fs::read_link(&sibling_exe).ok() == path_target
                {
                    return Some(sidecar);
                }
            }
            if unique.is_some() {
                multiple_sidecars = true;
            } else {
                unique = Some(sidecar);
            }
        } else if !name_str.ends_with(INNER_SUFFIX) && !name_str.contains('.') {
            sibling_bins += 1;
        }
    }
    if is_symlink || multiple_sidecars || sibling_bins > 1 {
        None
    } else {
        unique
    }
}

/// Unquotes one POSIX single-quoted word produced by [`quote_sh`], returning
/// `(unescaped_word, remaining_slice)`.
fn unquote_sh(input: &str) -> Option<(String, &str)> {
    let mut rest = input.strip_prefix('\'')?;
    let mut out = String::new();
    loop {
        let quote_pos = rest.find('\'')?;
        out.push_str(&rest[..quote_pos]);
        rest = &rest[quote_pos + 1..];
        if let Some(after_escape) = rest.strip_prefix("\\''") {
            out.push('\'');
            rest = after_escape;
        } else {
            return Some((out, rest));
        }
    }
}

/// Parses a regular `#!/bin/sh` build-script shim produced by [`shim_text`] into
/// `(real_inner_exe, depot_root)`. Fail-closed: rejects unexpected headers, trailing
/// text, empty paths, or embedded NUL bytes.
fn parse_text_shim(bytes: &[u8]) -> Option<(PathBuf, PathBuf)> {
    if !bytes.starts_with(SHIM_PREFIX) {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    let mut lines = text.lines();
    if lines.next()? != "#!/bin/sh" {
        return None;
    }
    let exec_line = lines.next()?;
    if lines.next().is_some() {
        return None;
    }
    let rest = exec_line.strip_prefix("exec ")?;
    let (_me, rest) = unquote_sh(rest)?;
    let rest = rest.strip_prefix(' ')?.strip_prefix(SHIM_MODE_ARG)?.strip_prefix(' ')?;
    let (real, rest) = unquote_sh(rest)?;
    let rest = rest.strip_prefix(' ')?;
    let (root, rest) = unquote_sh(rest)?;
    if rest != " \"$@\"" || real.is_empty() || root.is_empty() || real.contains('\0') || root.contains('\0') {
        return None;
    }
    Some((PathBuf::from(real), PathBuf::from(root)))
}

/// Reads `(real, depot_root)` from a materialized regular `#!/bin/sh` shim at `path`.
/// Never follows a symlink and enforces [`SHIM_LIMIT_BYTES`].
fn read_text_shim(path: &Path) -> Option<(PathBuf, PathBuf)> {
    let file = open_unfollowed(path).ok()?;
    match file.metadata() {
        Ok(meta) if meta.is_file() && meta.len() <= SHIM_LIMIT_BYTES => {}
        _ => return None,
    }
    let mut bytes = Vec::new();
    if file.take(SHIM_LIMIT_BYTES + 1).read_to_end(&mut bytes).is_err() || bytes.len() as u64 > SHIM_LIMIT_BYTES {
        return None;
    }
    parse_text_shim(&bytes)
}

/// Reads `(real, depot_root)` for a build-script shim invoked via `argv[0]`.
///
/// Checks the symlink sidecar first (`<path>.wz-shim` or Cargo-uplifted sibling), then
/// falls back to parsing the materialized regular `#!/bin/sh` shim at `path`. Because
/// [`materialize_symlink_shim`] atomically renames the regular shim onto `path` strictly
/// before removing `<path>.wz-shim`, a concurrent `run-build-script` process that was
/// `execve`'d through the symlink just before materialization always resolves `(real, root)`.
pub(super) fn read_shim(path: &Path) -> Option<(PathBuf, PathBuf)> {
    if let Some(pair) = read_symlink_shim(path) {
        return Some(pair);
    }
    read_text_shim(path)
}

/// Reads `(real, depot_root)` from `<path>.wz-shim` when valid (falling back to the
/// sibling sidecar for Cargo-uplifted `build-script-*` symlinks). Fail-closed: never
/// follows a symlink, enforces the size cap, and checks the exact header.
pub(super) fn read_symlink_shim(path: &Path) -> Option<(PathBuf, PathBuf)> {
    if let Some(sidecar) = sidecar_path(path)
        && let Some(parsed) = read_sidecar_file(&sidecar)
    {
        return Some(parsed);
    }
    let uplifted = find_uplifted_sidecar(path)?;
    read_sidecar_file(&uplifted)
}

/// A shim: either a symlink paired with a valid `<path>.wz-shim` sidecar, or a regular
/// file of at most 64 KiB starting with `#!/bin/sh\nexec '` whose second line contains
/// `' --whizzler-build-script '`.
pub(super) fn wears_shim(path: &Path) -> bool {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return read_symlink_shim(path).is_some();
    }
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
    if wears_shim(exe) {
        return ShimOutcome::Skipped("already wrapped");
    }
    match std::fs::symlink_metadata(exe) {
        Ok(meta) if meta.is_file() => {}
        _ => return ShimOutcome::Skipped("not a regular file"),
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
    #[cfg(target_os = "macos")]
    if !real.contains('\n') && !root.contains('\n') && let Some(sidecar) = sidecar_path(exe) {
        let meta_text = format!("{SYMLINK_SHIM_HEADER}\n{real}\n{root}\n");
        return install_symlink(exe, &inner, &sidecar, &meta_text, self_exe);
    }
    install(exe, &inner, &shim_text(me, real, root), &write_shim_file)
}

#[cfg(target_os = "macos")]
fn install_symlink(exe: &Path, inner: &Path, sidecar: &Path, meta_text: &str, self_exe: &Path) -> ShimOutcome {
    if std::fs::rename(exe, inner).is_err() {
        return ShimOutcome::Skipped("cannot rename the build script aside");
    }
    let ok = (|| -> io::Result<()> {
        let _ = std::fs::remove_file(sidecar);
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let mut file = opts.open(sidecar)?;
        file.write_all(meta_text.as_bytes())?;
        drop(file);
        std::os::unix::fs::symlink(self_exe, exe)?;
        Ok(())
    })();
    match ok {
        Ok(()) => ShimOutcome::Wrapped,
        Err(_) => {
            let _ = std::fs::remove_file(exe);
            let _ = std::fs::remove_file(sidecar);
            let _ = std::fs::rename(inner, exe);
            ShimOutcome::Skipped("cannot write the shim")
        }
    }
}

/// Replaces a macOS symlink build-script shim with the standard regular `#!/bin/sh` shim
/// carrying `real`'s original compile mtime, then removes the `.wz-shim` sidecar.
///
/// Called right after the symlinked shim runs so Cargo's subsequent `stat(build_script_build)`
/// freshness checks (during whole-tree cast listing and incremental rebuilds) see a regular
/// file with the build script's own compile timestamp instead of `whizzler`'s older mtime.
pub(super) fn materialize_symlink_shim(path: &Path, real: &Path, root: &Path) {
    let Ok(meta) = std::fs::symlink_metadata(path) else { return };
    if !meta.file_type().is_symlink() {
        return;
    }
    let self_exe = std::fs::read_link(path).ok().or_else(|| std::env::current_exe().ok());
    let (Some(me), Some(real_str), Some(root_str)) =
        (self_exe.as_deref().and_then(Path::to_str), real.to_str(), root.to_str())
    else {
        return;
    };
    let Some(leaf) = path.file_name().and_then(|n| n.to_str()) else { return };
    let temp = path.with_file_name(format!(".{leaf}.wz-mat.{}.{}", std::process::id(), next_seq()));
    let inner_mtime = std::fs::symlink_metadata(real).ok().and_then(|m| m.modified().ok());
    let text = shim_text(me, real_str, root_str);
    let replaced = (|| -> io::Result<()> {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(SHIM_MODE).custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let mut file = opts.open(&temp)?;
        file.write_all(text.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(std::fs::Permissions::from_mode(SHIM_MODE))?;
        }
        if let Some(mtime) = inner_mtime {
            let _ = file.set_modified(mtime);
        }
        drop(file);
        std::fs::rename(&temp, path)
    })();
    if replaced.is_ok() {
        if let Some(sidecar) = sidecar_path(path) {
            let _ = std::fs::remove_file(sidecar);
        }
    } else {
        let _ = std::fs::remove_file(&temp);
    }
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
/// Ephemeral under `target/`: omits `sync_all` (`F_FULLFSYNC` on macOS).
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
        #[cfg(target_os = "macos")]
        {
            assert_eq!(std::fs::read_link(&exe).unwrap(), me);
            let (got_real, got_root) = read_symlink_shim(&exe).expect("valid symlink shim sidecar");
            assert_eq!(got_real, std::fs::canonicalize(&build).unwrap().join("build-script-build.wz-inner"));
            assert_eq!(got_root, root);
            let inner_mtime = std::fs::symlink_metadata(&inner).unwrap().modified().unwrap();
            materialize_symlink_shim(&exe, &got_real, &got_root);
            let mat_meta = std::fs::symlink_metadata(&exe).unwrap();
            assert!(mat_meta.is_file() && !mat_meta.file_type().is_symlink());
            assert_eq!(mat_meta.modified().unwrap(), inner_mtime);
            assert!(wears_shim(&exe));
            assert!(!sidecar_path(&exe).unwrap().exists());
            // A concurrent build-script process execve'd through the symlink before
            // materialization still resolves `(real, root)` after `.wz-shim` is removed.
            assert_eq!(read_shim(&exe), Some((got_real, got_root)));
        }
        #[cfg(not(target_os = "macos"))]
        {
            let text = std::fs::read_to_string(&exe).unwrap();
            assert!(text.contains(&format!("'{}'", inner.display())), "{text}");
            assert!(text.contains(&format!("'{}'", root.display())), "{text}");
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

    #[cfg(unix)]
    #[test]
    fn yields_uplifted_build_script_resolves_sibling_sidecar_fail_closed() {
        let build = scratch_dir("yields-uplifted-sidecar");
        let hashed = build.join("build_script_build-abcd1234");
        let sidecar = sidecar_path(&hashed).unwrap();
        let real = build.join("build_script_build-abcd1234.wz-inner");
        let depot_root = build.join("depot");
        std::fs::write(&real, b"inner").unwrap();
        std::fs::write(
            &sidecar,
            format!("{SYMLINK_SHIM_HEADER}\n{}\n{}\n", real.display(), depot_root.display()),
        )
        .unwrap();
        std::os::unix::fs::symlink("/bin/whizzler", &hashed).unwrap();

        // Cargo < 1.85 may copy/hardlink the symlink target as a regular file at `build-script-build`.
        let uplifted = build.join("build-script-build");
        std::fs::write(&uplifted, b"whizzler-copy").unwrap();
        assert_eq!(read_symlink_shim(&uplifted), Some((real.clone(), depot_root.clone())));

        // A second un-sidecared sibling binary makes unique fallback fail closed.
        let newer = build.join("build_script_build-ef990011");
        std::fs::write(&newer, b"newer-bin").unwrap();
        assert_eq!(read_symlink_shim(&uplifted), None);
        let _ = std::fs::remove_file(&newer);

        // An unrelated symlink pointing elsewhere must not bind to the sibling sidecar.
        let _ = std::fs::remove_file(&uplifted);
        std::os::unix::fs::symlink("/bin/other", &uplifted).unwrap();
        assert_eq!(read_symlink_shim(&uplifted), None);

        // A symlink pointing to the same target resolves cleanly.
        let _ = std::fs::remove_file(&uplifted);
        std::os::unix::fs::symlink("/bin/whizzler", &uplifted).unwrap();
        assert_eq!(read_symlink_shim(&uplifted), Some((real, depot_root)));
    }

    #[cfg(unix)]
    #[test]
    fn yields_read_shim_parses_materialized_text_shim_with_quotes() {
        let dir = scratch_dir("yields-read-materialized");
        let exe = dir.join("build_script_build");
        let real = PathBuf::from("/tmp/it's here/build_script_build.wz-inner");
        let root = PathBuf::from("/tmp/my 'depot' root/ed1");
        let text = shim_text("/opt/it's/whizzler", real.to_str().unwrap(), root.to_str().unwrap());
        std::fs::write(&exe, &text).unwrap();
        assert_eq!(read_symlink_shim(&exe), None);
        assert_eq!(read_shim(&exe), Some((real, root)));

        // Non-shim or malformed files fail closed.
        let plain = dir.join("plain");
        std::fs::write(&plain, b"\xcf\xfa\xed\xfe binary").unwrap();
        assert_eq!(read_shim(&plain), None);
        let extra_line = dir.join("extra");
        std::fs::write(&extra_line, format!("{text}echo sneaky\n")).unwrap();
        assert_eq!(read_shim(&extra_line), None);
        let link = dir.join("link");
        std::os::unix::fs::symlink(&exe, &link).unwrap();
        assert_eq!(read_shim(&link), None);
    }
}
