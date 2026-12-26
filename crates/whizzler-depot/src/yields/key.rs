//! The yield key (§11.9.3, D3.7): the real executable plus the build-script
//! environment, never `OUT_DIR` or `CARGO_MANIFEST_DIR`.

use std::ffi::{OsStr, OsString};
use std::path::Path;

use wz_runtime::conductor::sha256::Sha256;

use crate::cast::inputs::{fingerprint_tree, TreeCap};
use crate::hexkey::{digest_file, HexKey};

const YIELD_KEY_LABEL: &str = "whizzler-yield/k2";
const ENV_PREFIX_FEATURE: &str = "CARGO_FEATURE_";
const ENV_PREFIX_CFG: &str = "CARGO_CFG_";
const ENV_PREFIX_PKG: &str = "CARGO_PKG_";
const ENV_PREFIX_DEP: &str = "DEP_";
const KEY_PREFIXES: [&str; 4] = [ENV_PREFIX_FEATURE, ENV_PREFIX_CFG, ENV_PREFIX_PKG, ENV_PREFIX_DEP];
const ENV_TARGET: &str = "TARGET";
const ENV_HOST: &str = "HOST";
const ENV_OPT_LEVEL: &str = "OPT_LEVEL";
const ENV_DEBUG: &str = "DEBUG";
const ENV_PROFILE: &str = "PROFILE";
const ENV_RUSTC: &str = "RUSTC";
const ENV_RUSTC_LINKER: &str = "RUSTC_LINKER";
const ENV_CC: &str = "CC";
const ENV_CXX: &str = "CXX";
const ENV_AR: &str = "AR";
const ENV_CFLAGS: &str = "CFLAGS";
const ENV_CXXFLAGS: &str = "CXXFLAGS";
const ENV_LDFLAGS: &str = "LDFLAGS";
const ENV_SDKROOT: &str = "SDKROOT";
const ENV_MACOSX_DEPLOYMENT_TARGET: &str = "MACOSX_DEPLOYMENT_TARGET";
const ENV_IPHONEOS_DEPLOYMENT_TARGET: &str = "IPHONEOS_DEPLOYMENT_TARGET";
const ENV_PKG_CONFIG_PATH: &str = "PKG_CONFIG_PATH";
const ENV_PKG_CONFIG_SYSROOT_DIR: &str = "PKG_CONFIG_SYSROOT_DIR";
const ENV_OPENSSL_DIR: &str = "OPENSSL_DIR";
const ENV_OPENSSL_STATIC: &str = "OPENSSL_STATIC";
const ENV_LIBSQLITE3_SYS_USE_PKG_CONFIG: &str = "LIBSQLITE3_SYS_USE_PKG_CONFIG";
const ENV_CMAKE_GENERATOR: &str = "CMAKE_GENERATOR";
const ENV_CMAKE_TOOLCHAIN_FILE: &str = "CMAKE_TOOLCHAIN_FILE";
const ENV_CMAKE_BUILD_TYPE: &str = "CMAKE_BUILD_TYPE";
const ENV_CMAKE_C_COMPILER: &str = "CMAKE_C_COMPILER";
const ENV_CMAKE_CXX_COMPILER: &str = "CMAKE_CXX_COMPILER";
const ENV_CMAKE_ASM_COMPILER: &str = "CMAKE_ASM_COMPILER";
const ENV_WHIZZLER_MACOS_LINKER: &str = "__WHIZZLER_MACOS_LINKER";
const ENV_WHIZZLER_CC_TOOLID: &str = "WHIZZLER_CC_TOOLID";
const KEY_EXACT: [&str; 29] = [
    ENV_TARGET,
    ENV_HOST,
    ENV_OPT_LEVEL,
    ENV_DEBUG,
    ENV_PROFILE,
    ENV_RUSTC,
    ENV_RUSTC_LINKER,
    ENV_CC,
    ENV_CXX,
    ENV_AR,
    ENV_CFLAGS,
    ENV_CXXFLAGS,
    ENV_LDFLAGS,
    ENV_SDKROOT,
    ENV_MACOSX_DEPLOYMENT_TARGET,
    ENV_IPHONEOS_DEPLOYMENT_TARGET,
    ENV_PKG_CONFIG_PATH,
    ENV_PKG_CONFIG_SYSROOT_DIR,
    ENV_OPENSSL_DIR,
    ENV_OPENSSL_STATIC,
    ENV_LIBSQLITE3_SYS_USE_PKG_CONFIG,
    ENV_CMAKE_GENERATOR,
    ENV_CMAKE_TOOLCHAIN_FILE,
    ENV_CMAKE_BUILD_TYPE,
    ENV_CMAKE_C_COMPILER,
    ENV_CMAKE_CXX_COMPILER,
    ENV_CMAKE_ASM_COMPILER,
    ENV_WHIZZLER_MACOS_LINKER,
    ENV_WHIZZLER_CC_TOOLID,
];
const COMPILER_PATH_VARS: [&str; 6] = [
    ENV_CC,
    ENV_CXX,
    ENV_CMAKE_C_COMPILER,
    ENV_CMAKE_CXX_COMPILER,
    ENV_CMAKE_ASM_COMPILER,
    ENV_WHIZZLER_MACOS_LINKER,
];
/// A `DEP_*` path is hashed by content within these limits, else by its text.
const DEP_TREE_CAP: TreeCap = TreeCap { entries: 200, bytes: 32 << 20, files_only: true };

/// True for the names of the §11.9.3 environment set.
pub(super) fn in_key_set(name: &str) -> bool {
    KEY_EXACT.contains(&name) || KEY_PREFIXES.iter().any(|prefix| name.starts_with(prefix))
}

fn os_bytes(value: &OsStr) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        value.as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        value.to_string_lossy().into_owned().into_bytes()
    }
}

/// The content of an existing absolute `DEP_*` path (dirprint or file hash) within
/// the cap; `None` falls back to the plain value.
fn dep_content(value: &OsStr) -> Option<HexKey> {
    let path = Path::new(value);
    if !path.is_absolute() {
        return None;
    }
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.is_dir() {
        return fingerprint_tree(path, &|_, _| false, DEP_TREE_CAP).ok();
    }
    if meta.is_file() && meta.len() <= DEP_TREE_CAP.bytes {
        return digest_file(path).ok().map(|(sha, _)| sha);
    }
    None
}

/// Lightweight `stat` stamp for an existing absolute compiler path (no subprocesses).
#[cfg(unix)]
fn compiler_file_stamp(value: &OsStr) -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let path = Path::new(value);
    if !path.is_absolute() {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    meta.is_file().then(|| {
        format!(
            "{}:{}:{}:{}.{}:{}.{}",
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.mtime(),
            meta.mtime_nsec(),
            meta.ctime(),
            meta.ctime_nsec(),
        )
    })
}

#[cfg(not(unix))]
fn compiler_file_stamp(value: &OsStr) -> Option<String> {
    let path = Path::new(value);
    if !path.is_absolute() {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()))
        .unwrap_or((0, 0));
    Some(format!("{}:{}.{}", meta.len(), modified.0, modified.1))
}

/// SHA-256 field chain: tag, the real executable's hash, then the key set sorted by
/// name as `field(name)`, `field(value)`.
pub(super) fn yield_key(real_sha: &HexKey, vars: impl IntoIterator<Item = (OsString, OsString)>) -> HexKey {
    let mut chosen: Vec<(String, OsString)> = vars
        .into_iter()
        .filter_map(|(name, value)| name.into_string().ok().filter(|n| in_key_set(n)).map(|n| (n, value)))
        .collect();
    chosen.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = Sha256::new();
    hasher.field(YIELD_KEY_LABEL);
    hasher.field(real_sha.as_str());
    for (name, value) in &chosen {
        hasher.field(name);
        match name.starts_with(ENV_PREFIX_DEP).then(|| dep_content(value)).flatten() {
            Some(content) => hasher.field(content.as_str()),
            None => hasher.field(os_bytes(value)),
        }
        if COMPILER_PATH_VARS.contains(&name.as_str())
            && let Some(stamp) = compiler_file_stamp(value)
        {
            hasher.field("tool-stamp");
            hasher.field(stamp);
        }
    }
    HexKey::from_digest(&hasher.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hexkey::hash_of_bytes;
    use crate::testkit::scratch_dir;

    fn vars(pairs: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
        pairs.iter().map(|(n, v)| (OsString::from(n), OsString::from(v))).collect()
    }

    #[test]
    fn yields_key_ignores_out_dir_and_manifest_dir() {
        let real = hash_of_bytes(b"script");
        let base = [("TARGET", "x86_64-unknown-linux-gnu"), ("CARGO_PKG_NAME", "demo"), ("PATH", "/bin")];
        let one = yield_key(&real, vars(&base));
        let mut more = base.to_vec();
        more.extend([("OUT_DIR", "/a/target/debug/build/demo-1/out"), ("CARGO_MANIFEST_DIR", "/a/demo"), ("HOME", "/h")]);
        assert_eq!(yield_key(&real, vars(&more)), one);
        let mut reordered = base.to_vec();
        reordered.reverse();
        assert_eq!(yield_key(&real, vars(&reordered)), one);
        let changed = [("TARGET", "aarch64-apple-darwin"), ("CARGO_PKG_NAME", "demo")];
        assert_ne!(yield_key(&real, vars(&changed)), one);
        assert_ne!(yield_key(&hash_of_bytes(b"other"), vars(&base)), one);
        let feature = [("TARGET", "x86_64-unknown-linux-gnu"), ("CARGO_PKG_NAME", "demo"), ("CARGO_FEATURE_STD", "1")];
        assert_ne!(yield_key(&real, vars(&feature)), one);
    }

    #[test]
    fn yields_key_hashes_dep_paths_by_content() {
        let real = hash_of_bytes(b"script");
        let one = scratch_dir("yields-key-dep-a");
        let two = scratch_dir("yields-key-dep-b");
        std::fs::write(one.join("lib.h"), b"int x;").unwrap();
        std::fs::write(two.join("lib.h"), b"int x;").unwrap();
        let key_of = |dir: &Path| yield_key(&real, vars(&[("DEP_Z_INCLUDE", dir.to_str().unwrap())]));
        assert_eq!(key_of(&one), key_of(&two));
        std::fs::write(two.join("lib.h"), b"int y;").unwrap();
        assert_ne!(key_of(&one), key_of(&two));
        let plain = |v: &str| yield_key(&real, vars(&[("DEP_Z_ROOT", v)]));
        assert_ne!(plain("/no/such/dir/a"), plain("/no/such/dir/b"));
    }

    #[test]
    fn yields_key_tracks_cmake_and_host_compiler_identity() {
        let real = hash_of_bytes(b"script");
        let base = [("TARGET", "aarch64-apple-darwin"), ("PROFILE", "release")];
        let k_base = yield_key(&real, vars(&base));

        for (var, a, b) in [
            ("CMAKE_BUILD_TYPE", "Debug", "Release"),
            ("CMAKE_C_COMPILER", "/usr/bin/clang", "/usr/bin/gcc"),
            ("CMAKE_CXX_COMPILER", "/usr/bin/clang++", "/usr/bin/g++"),
            ("CMAKE_ASM_COMPILER", "/usr/bin/clang", "/usr/bin/as"),
            ("__WHIZZLER_MACOS_LINKER", "/xcode-16/clang", "/xcode-17/clang"),
            ("WHIZZLER_CC_TOOLID", "clang-17", "clang-18"),
            ("MACOSX_DEPLOYMENT_TARGET", "13.0", "14.0"),
            ("SDKROOT", "/sdks/MacOSX14.sdk", "/sdks/MacOSX15.sdk"),
        ] {
            let mut va = base.to_vec();
            va.push((var, a));
            let mut vb = base.to_vec();
            vb.push((var, b));
            let ka = yield_key(&real, vars(&va));
            let kb = yield_key(&real, vars(&vb));
            assert_ne!(ka, k_base, "{var}={a} must affect yield key");
            assert_ne!(ka, kb, "changing {var} from {a} to {b} must change yield key");
        }

        // In-place update to an existing compiler binary changes the key without spawning subprocesses.
        let dir = scratch_dir("yields-key-tool-stamp");
        let fake_cc = dir.join("cc");
        std::fs::write(&fake_cc, b"#!/bin/sh\necho v1\n").unwrap();
        let cc_str = fake_cc.to_str().unwrap();
        let before = yield_key(&real, vars(&[("__WHIZZLER_MACOS_LINKER", cc_str)]));
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&fake_cc, b"#!/bin/sh\necho v2-longer\n").unwrap();
        let after = yield_key(&real, vars(&[("__WHIZZLER_MACOS_LINKER", cc_str)]));
        assert_ne!(before, after, "updating the host compiler binary must invalidate yield key");
    }
}
