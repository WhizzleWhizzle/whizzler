//! Disk- and memory-cached C-driver `-fuse-ld=<linker>` support probe.
//!
//! Avoids spawning `<cc> -fuse-ld=<linker> -Wl,--version` (~3–29 ms on Linux) on every
//! `whizzler` invocation by memoizing the boolean answer under `<home>/cache/toolfacts/*.ld`
//! keyed by the canonical paths and `(dev, ino, len, mtime_ns, ctime_ns)` inode stamps of
//! both the C compiler driver and the target linker binary.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use wz_runtime::conductor::sha256::Sha256;

use crate::envplan::names;
use crate::frontdesk::plan::resolve_fast_linker_with_probe;
use crate::seams::LinkerChoice;
use crate::toolfacts::run::{find_on_path, run_bounded};

const FUSE_LD_KEY_TAG: &str = "whizzler-fuse-ld/k1";

type MemKey = (OsString, Option<OsString>, String);

fn mem_cache() -> &'static Mutex<HashMap<MemKey, bool>> {
    static CACHE: OnceLock<Mutex<HashMap<MemKey, bool>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stamp_of(path: &Path) -> Option<(whizzler_depot::InodeStamp, std::fs::Metadata)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    #[cfg(windows)]
    let stamp = whizzler_depot::InodeStamp::at(path).ok()?;
    #[cfg(not(windows))]
    let stamp = whizzler_depot::InodeStamp::of(&meta);
    Some((stamp, meta))
}

fn resolve_linker_binary(linker_name: &str, path_var: Option<&OsStr>, pathext: Option<&OsStr>) -> Option<PathBuf> {
    match linker_name {
        "lld" => find_on_path("ld.lld", path_var, pathext)
            .or_else(|| find_on_path("lld", path_var, pathext)),
        other => find_on_path(other, path_var, pathext),
    }
}

fn fuse_ld_slot(
    home: &Path,
    linker_name: &str,
    cc_path: &Path,
    cc_stamp: &whizzler_depot::InodeStamp,
    ld_path: Option<&Path>,
    ld_stamp: Option<&whizzler_depot::InodeStamp>,
) -> PathBuf {
    let mut sha = Sha256::new();
    sha.field(FUSE_LD_KEY_TAG.as_bytes());
    sha.field(linker_name.as_bytes());
    sha.field(cc_path.as_os_str().as_encoded_bytes());
    for n in [
        cc_stamp.dev.to_string(),
        cc_stamp.ino.to_string(),
        cc_stamp.len.to_string(),
        cc_stamp.mtime_ns.to_string(),
        cc_stamp.ctime_ns.to_string(),
    ] {
        sha.field(n.as_bytes());
    }
    if let (Some(p), Some(s)) = (ld_path, ld_stamp) {
        sha.field(p.as_os_str().as_encoded_bytes());
        for n in [
            s.dev.to_string(),
            s.ino.to_string(),
            s.len.to_string(),
            s.mtime_ns.to_string(),
            s.ctime_ns.to_string(),
        ] {
            sha.field(n.as_bytes());
        }
    } else {
        sha.field(b"-");
    }
    home.join("cache").join("toolfacts").join(format!("{}.ld", sha.hex()))
}

/// Probes whether `$CC` (defaulting to `cc`) accepts `-fuse-ld=<linker_name>`, using
/// both the in-process memo and `<home>/cache/toolfacts/*.ld`.
pub(crate) fn cc_supports_fuse_ld_cached(
    home: &Path,
    linker_name: &str,
    cc_env: Option<&OsStr>,
    path_var: Option<&OsStr>,
    pathext: Option<&OsStr>,
) -> bool {
    let cc = cc_env
        .filter(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
        .unwrap_or(OsStr::new("cc"));
    let key: MemKey = (cc.to_os_string(), path_var.map(OsStr::to_os_string), linker_name.to_string());
    if let Ok(guard) = mem_cache().lock()
        && let Some(&cached) = guard.get(&key)
    {
        return cached;
    }

    let cc_path = Path::new(cc);
    let program = if cc_path.components().count() <= 1 {
        if let Some(p) = path_var {
            let Some(found) = cc.to_str().and_then(|name| find_on_path(name, Some(p), pathext)) else {
                if let Ok(mut guard) = mem_cache().lock() {
                    guard.insert(key, false);
                }
                return false;
            };
            found
        } else {
            cc_path.to_path_buf()
        }
    } else {
        cc_path.to_path_buf()
    };

    let canon_cc = std::fs::canonicalize(&program).unwrap_or_else(|_| program.clone());
    let cc_info = stamp_of(&canon_cc);
    let ld_path = resolve_linker_binary(linker_name, path_var, pathext)
        .map(|p| std::fs::canonicalize(&p).unwrap_or(p));
    let ld_info = ld_path.as_deref().and_then(stamp_of);

    let disk_slot = cc_info.as_ref().map(|(cc_stamp, _)| {
        fuse_ld_slot(
            home,
            linker_name,
            &canon_cc,
            cc_stamp,
            ld_path.as_deref(),
            ld_info.as_ref().map(|(s, _)| s),
        )
    });
    if let Some(slot) = &disk_slot
        && let Ok(text) = std::fs::read_to_string(slot)
    {
        let trimmed = text.trim();
        if trimmed == "1" || trimmed == "0" {
            let supported = trimmed == "1";
            if let Ok(mut guard) = mem_cache().lock() {
                guard.insert(key, supported);
            }
            return supported;
        }
    }

    let mut cmd = std::process::Command::new(&program);
    cmd.arg(format!("-fuse-ld={linker_name}")).arg("-Wl,--version");
    if let Some(p) = path_var {
        cmd.env(names::PATH, p);
    }
    let supported = run_bounded(&mut cmd, Duration::from_secs(3)).is_ok_and(|out| out.status.success());

    if let (Some(slot), Some((before_cc, _))) = (disk_slot, cc_info) {
        let now = SystemTime::now();
        let cc_settled = stamp_of(&canon_cc)
            .is_some_and(|(after, meta)| after == before_cc && whizzler_depot::has_quiesced(&meta, now));
        let ld_settled = match (&ld_path, &ld_info) {
            (Some(p), Some((before_ld, _))) => stamp_of(p)
                .is_some_and(|(after, meta)| after == *before_ld && whizzler_depot::has_quiesced(&meta, now)),
            _ => true,
        };
        if cc_settled && ld_settled {
            let _ = whizzler_depot::swap_in_owner_note(&slot, if supported { b"1" } else { b"0" });
        }
    }
    if let Ok(mut guard) = mem_cache().lock() {
        guard.insert(key, supported);
    }
    supported
}

/// Resolves the fastest available linker with disk-memoized `cc -fuse-ld=<linker>` probes.
pub(crate) fn resolve_fast_linker_cached(
    home: &Path,
    choice: LinkerChoice,
    host: &str,
    targets: &[String],
    cc_env: Option<&OsStr>,
    path_var: Option<&OsStr>,
    pathext: Option<&OsStr>,
) -> Option<&'static str> {
    let fallback_cc;
    let effective_cc = match cc_env {
        Some(v) => Some(v),
        None => {
            fallback_cc = std::env::var_os("CC");
            fallback_cc.as_deref()
        }
    };
    resolve_fast_linker_with_probe(choice, host, targets, path_var, pathext, |linker| {
        cc_supports_fuse_ld_cached(home, linker, effective_cc, path_var, pathext)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn fuse_ld_probe_caches_answer_on_disk_for_settled_binaries() {
        use std::os::unix::fs::PermissionsExt;

        let dir = crate::chores::burrow::scratch_den("fuse-ld-cache");
        let bin = dir.join("bin");
        let home = dir.join("home");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&home).unwrap();
        let cc = bin.join("fake-cc");
        let count_file = dir.join("calls");
        std::fs::write(
            &cc,
            format!("#!/bin/sh\necho x >> '{}'\nexit 0\n", count_file.display()),
        )
        .unwrap();
        std::fs::set_permissions(&cc, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mold = bin.join("mold");
        std::fs::write(&mold, b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&mold, std::fs::Permissions::from_mode(0o755)).unwrap();

        let cc_os = cc.as_os_str();
        let path_os = bin.as_os_str();
        assert!(cc_supports_fuse_ld_cached(&home, "mold", Some(cc_os), Some(path_os), None));
        assert!(cc_supports_fuse_ld_cached(&home, "mold", Some(cc_os), Some(path_os), None));
        let calls = std::fs::read_to_string(&count_file).unwrap();
        assert_eq!(calls.lines().count(), 1, "in-process cache must prevent duplicate probes");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
