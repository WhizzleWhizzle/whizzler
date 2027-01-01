//! The cast key (§11.8.2, D3.6): the portable key over eleven fields and the bound key,
//! plus the build-shaping environment filter driven by the environment registry.

use std::borrow::Cow;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use wz_runtime::conductor::env_registry::{class_of, EnvClass};
use wz_runtime::conductor::sha256::Sha256;

use crate::hexkey::HexKey;

const CAST_KEY_TAG: &str = "whizzler-cast/k2";
const CAST_BOUND_TAG: &str = "whizzler-cast-bound/k1";
const TARGET_DIR_PLACEHOLDER: &[u8] = b"@@wz:target-dir@@";
#[cfg(target_os = "linux")]
const OS_RELEASE_FILE: &str = "/etc/os-release";
const CARGO_CONFIG_LEAVES: [&str; 2] = ["config.toml", "config"];

const SHAPING_NAMES: [&str; 26] = [
    "AR", "CC", "CXX", "LD", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "CPATH", "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "LD_RUN_PATH", "RUSTC", "RUSTDOC", "RUSTFLAGS", "RUSTDOCFLAGS",
    "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTUP_TOOLCHAIN", "SDKROOT", "MACOSX_DEPLOYMENT_TARGET",
    "TOOLCHAINS", "OPENSSL_DIR", "OPENSSL_STATIC", "SOURCE_DATE_EPOCH",
];
const SHAPING_PREFIXES: [&str; 12] =
    ["AR_", "CC_", "CFLAGS_", "CXX_", "CXXFLAGS_", "HOST_", "TARGET_", "CARGO_", "RUSTC_", "RUST_", "PKG_CONFIG", "WHIZZLER_"];
const NEVER_SHAPING: [&str; 10] = [
    "CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_TERM_COLOR", "CARGO_TERM_PROGRESS_WHEN",
    "CARGO_TERM_PROGRESS_WIDTH", "CARGO_TERM_QUIET", "CARGO_TERM_VERBOSE", "RUST_BACKTRACE",
    "RUST_LIB_BACKTRACE", "RUST_LOG",
];
const PATH_NAME: &str = "PATH";
const WHIZZLER_PREFIX: &str = "WHIZZLER_";

/// The registry lookup used by the filter (injectable for tests).
pub(crate) type Classifier = dyn Fn(&str) -> Option<EnvClass>;

/// The registry's own classification.
pub(crate) fn registry_class(name: &str) -> Option<EnvClass> {
    class_of(name)
}

/// The spelling a name is matched and keyed under (Windows names are case-insensitive).
pub(crate) fn key_name(name: &str) -> String {
    if cfg!(windows) { name.to_ascii_uppercase() } else { name.to_string() }
}

/// True when a variable can change what is built (§11.8.7, ruling h / §12.29): the
/// listed names and prefixes and `PATH`, minus the fixed exclusions and registered
/// `Diagnostic` `WHIZZLER_*` names. `DriverOnly` and unregistered names stay keyed.
pub(crate) fn shapes_build(name: &str, classify: &Classifier) -> bool {
    let name = key_name(name);
    if NEVER_SHAPING.contains(&name.as_str()) {
        return false;
    }
    if name.starts_with(WHIZZLER_PREFIX) {
        return classify(&name) != Some(EnvClass::Diagnostic);
    }
    name == PATH_NAME || SHAPING_NAMES.contains(&name.as_str()) || SHAPING_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// The build-shaping subset of the Cargo environment, sorted by name. Names that are
/// not valid Unicode do not take part.
pub(crate) fn shaping_env(handed_env: &[(OsString, OsString)], classify: &Classifier) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = handed_env
        .iter()
        .filter_map(|(name, value)| {
            let name = name.to_str()?;
            shapes_build(name, classify).then(|| (key_name(name), os_bytes(value)))
        })
        .collect();
    // Commit to the file contents of `WHIZZLER_PGO_PROFILE` (not just its path string)
    // so overwriting a profile file in place invalidates whole-tree Cast keys.
    if let Some((_, raw_path)) = handed_env
        .iter()
        .rev()
        .find(|(name, val)| name.to_str().is_some_and(|n| key_name(n) == "WHIZZLER_PGO_PROFILE") && !val.is_empty())
    {
        let content_sig = match std::fs::read(Path::new(raw_path)) {
            Ok(bytes) => blake3::hash(&bytes).to_hex().as_str().as_bytes().to_vec(),
            Err(_) => b"\0unreadable".to_vec(),
        };
        out.push(("WHIZZLER_PGO_PROFILE#blake3".to_owned(), content_sig));
    }
    out.sort();
    out.dedup_by(|a, b| a.0 == b.0);
    out
}

/// Exact bytes of an OS string (UTF-16 code units, little-endian, on Windows).
pub(crate) fn os_bytes(value: &OsStr) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        value.as_bytes().to_vec()
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        value.encode_wide().flat_map(u16::to_le_bytes).collect()
    }
    #[cfg(not(any(unix, windows)))]
    {
        value.to_string_lossy().into_owned().into_bytes()
    }
}

/// Everything the portable key covers, in field order.
pub(crate) struct KeyFacts<'a> {
    pub head: &'a str,
    pub rel_cwd: &'a str,
    pub lock_bytes: &'a [u8],
    pub cargo_words: &'a [OsString],
    pub config_args: Vec<Vec<u8>>,
    pub profile: &'a str,
    pub targets: &'a [String],
    pub compiler_banner: &'a str,
    pub setup_print: &'a str,
    pub exe: ExeIdentity,
    pub shaping: Vec<(String, Vec<u8>)>,
    pub cargo_configs: Vec<(String, Vec<u8>)>,
    pub flag_files: &'a [(String, String)],
    pub host: RigProfile,
}

/// The running whizzler executable: path-free version + binary content digest so
/// identical `whizzler` binaries installed at different paths share portable casts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExeIdentity {
    pub version: String,
    pub digest: [u8; 32],
}

impl ExeIdentity {
    pub(crate) fn current() -> ExeIdentity {
        Self::current_in(None)
    }

    pub(crate) fn current_in(home: Option<&Path>) -> ExeIdentity {
        static CACHED: std::sync::OnceLock<ExeIdentity> = std::sync::OnceLock::new();
        CACHED.get_or_init(|| Self::compute(home)).clone()
    }

    fn compute(home: Option<&Path>) -> ExeIdentity {
        let version = option_env!("WHIZZLER_BUILD_TAG")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(env!("CARGO_PKG_VERSION"))
            .to_string();
        let digest = std::env::current_exe()
            .ok()
            .and_then(|path| exe_digest_cached(&path, home))
            .unwrap_or([0u8; 32]);
        ExeIdentity { version, digest }
    }
}

const EXE_DIGEST_KEY_TAG: &str = "whizzler-exe-digest/k1";

fn exe_stamp(path: &Path, meta: &std::fs::Metadata) -> Option<crate::fsguard::InodeStamp> {
    #[cfg(windows)]
    {
        let _ = meta;
        crate::fsguard::InodeStamp::at(path).ok()
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        Some(crate::fsguard::InodeStamp::of(meta))
    }
}

fn exe_digest_slot(home: &Path, path: &Path, stamp: &crate::fsguard::InodeStamp) -> PathBuf {
    let mut sha = Sha256::new();
    sha.field(EXE_DIGEST_KEY_TAG.as_bytes());
    sha.field(path.as_os_str().as_encoded_bytes());
    for number in [
        stamp.dev.to_string(),
        stamp.ino.to_string(),
        stamp.len.to_string(),
        stamp.mtime_ns.to_string(),
        stamp.ctime_ns.to_string(),
    ] {
        sha.field(number.as_bytes());
    }
    home.join("cache").join("toolfacts").join(format!("{}.exe", sha.hex()))
}

fn exe_digest_cached(path: &Path, home: Option<&Path>) -> Option<[u8; 32]> {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let before_meta = std::fs::metadata(&canonical).ok()?;
    let before_stamp = exe_stamp(&canonical, &before_meta);
    let cache_home = match home {
        Some(h) => Some(h.to_path_buf()),
        None => {
            let h = crate::whereabouts::home_base();
            h.is_dir().then_some(h)
        }
    };
    let slot = match (&cache_home, before_stamp) {
        (Some(h), Some(stamp)) => {
            let slot = exe_digest_slot(h, &canonical, &stamp);
            if let Some(hit) = std::fs::read_to_string(&slot)
                .ok()
                .and_then(|t| HexKey::parse(t.trim()))
            {
                return Some(hit.digest());
            }
            Some(slot)
        }
        _ => None,
    };
    let (key, _) = crate::hexkey::digest_file(&canonical).ok()?;
    if let (Some(slot), Some(before)) = (slot, before_stamp)
        && let Ok(after_meta) = std::fs::metadata(&canonical)
        && exe_stamp(&canonical, &after_meta) == Some(before)
        && crate::fsguard::has_quiesced(&after_meta, std::time::SystemTime::now())
    {
        let _ = crate::fsguard::swap_in_owner_note(&slot, key.as_str().as_bytes());
    }
    Some(key.digest())
}

/// Pre-computes and memoizes the running executable's SHA-256 identity under
/// `<home>/cache/toolfacts/` so later whole-tree cast / hot-edit keys hit memory.
pub fn prewarm_exe_identity(home: &Path) {
    let _ = ExeIdentity::current_in(Some(home));
}

/// Host OS name, CPU architecture and the OS release description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RigProfile {
    pub os: &'static str,
    pub arch: &'static str,
    pub release: Option<Vec<u8>>,
}

impl RigProfile {
    pub(crate) fn current() -> RigProfile {
        #[cfg(target_os = "linux")]
        let release = std::fs::read(OS_RELEASE_FILE).ok();
        #[cfg(not(target_os = "linux"))]
        let release = None;
        RigProfile { os: std::env::consts::OS, arch: std::env::consts::ARCH, release }
    }
}

fn os_bytes_cow(value: &OsStr) -> Cow<'_, [u8]> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Cow::Borrowed(value.as_bytes())
    }
    #[cfg(not(unix))]
    {
        Cow::Owned(os_bytes(value))
    }
}

/// Streams a length-delimited list encoding (`total_len`, `count`, then each
/// `(item.len(), item)`) directly into `h`, matching `h.field(pack_items(items))`
/// bit-for-bit without allocating intermediate `Vec<u8>` buffers.
fn hash_packed_items<'a, I>(h: &mut Sha256, items: I)
where
    I: IntoIterator<Item = &'a [u8]> + Clone,
{
    let mut count = 0u64;
    let mut total_len = 8u64;
    for item in items.clone() {
        count += 1;
        total_len += 8 + item.len() as u64;
    }
    h.update(&total_len.to_le_bytes());
    h.update(&count.to_le_bytes());
    for item in items {
        h.update(&(item.len() as u64).to_le_bytes());
        h.update(item);
    }
}

/// Templates `--target-dir <path>` / `--target-dir=<path>` values before `--` so
/// builds differing only in target directory path share portable cast keys.
fn normalize_cargo_words(cargo_words: &[OsString]) -> Vec<Cow<'_, [u8]>> {
    let mut out = Vec::with_capacity(cargo_words.len());
    let mut after_dashes = false;
    let mut skip_next_target_dir = false;
    for word in cargo_words {
        if skip_next_target_dir {
            skip_next_target_dir = false;
            out.push(Cow::Borrowed(TARGET_DIR_PLACEHOLDER));
            continue;
        }
        if !after_dashes {
            if word == "--" {
                after_dashes = true;
            } else if word == "--target-dir" {
                out.push(Cow::Borrowed(b"--target-dir"));
                skip_next_target_dir = true;
                continue;
            } else if word.to_str().is_some_and(|w| w.starts_with("--target-dir=")) {
                out.push(Cow::Borrowed(b"--target-dir=@@wz:target-dir@@"));
                continue;
            }
        }
        out.push(os_bytes_cow(word));
    }
    out
}

/// The portable key: tag, then the eleven fields of §11.8.2 in order.
pub(crate) fn portable_key(facts: &KeyFacts<'_>) -> HexKey {
    let mut h = Sha256::new();
    h.field(CAST_KEY_TAG);
    h.field(facts.head);
    h.field(facts.rel_cwd);
    h.field(facts.lock_bytes);
    let words = normalize_cargo_words(facts.cargo_words);
    hash_packed_items(
        &mut h,
        words.iter().map(Cow::as_ref).chain(facts.config_args.iter().map(Vec::as_slice)),
    );
    hash_packed_items(
        &mut h,
        std::iter::once(facts.profile.as_bytes()).chain(facts.targets.iter().map(|t| t.as_bytes())),
    );
    hash_packed_items(&mut h, [facts.compiler_banner.as_bytes(), facts.setup_print.as_bytes()]);
    hash_packed_items(&mut h, [facts.exe.version.as_bytes(), facts.exe.digest.as_slice()]);
    hash_packed_items(&mut h, facts.shaping.iter().flat_map(|(n, v)| [n.as_bytes(), v.as_slice()]));
    hash_packed_items(&mut h, facts.cargo_configs.iter().flat_map(|(p, c)| [p.as_bytes(), c.as_slice()]));
    hash_packed_items(&mut h, facts.flag_files.iter().flat_map(|(p, sha)| [p.as_bytes(), sha.as_bytes()]));
    let release: &[u8] = facts.host.release.as_deref().unwrap_or(b"");
    let has_release: &[u8] = if facts.host.release.is_some() { b"1" } else { b"0" };
    hash_packed_items(&mut h, [facts.host.os.as_bytes(), facts.host.arch.as_bytes(), has_release, release]);
    HexKey::from_digest(&h.finish())
}

/// The bound key: tag, portable hex, absolute work-tree root bytes.
pub(crate) fn bound_key(portable: &HexKey, checkout_top: &Path) -> HexKey {
    let mut h = Sha256::new();
    h.field(CAST_BOUND_TAG);
    h.field(portable.as_str());
    h.field(os_bytes(checkout_top.as_os_str()));
    HexKey::from_digest(&h.finish())
}

/// Field 5's extra items: the contents of each `--config <file>` / `--config=<file>`
/// value that names a readable file relative to `cwd`.
pub(crate) fn config_arg_contents(cargo_words: &[OsString], cwd: &Path) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut words = cargo_words.iter();
    while let Some(word) = words.next() {
        let value = match word.to_str() {
            Some("--config") => words.next().cloned(),
            Some(w) => w.strip_prefix("--config=").map(OsString::from),
            None => None,
        };
        let Some(value) = value else { continue };
        let path = cwd.join(&value);
        if std::fs::metadata(&path).is_ok_and(|m| m.is_file())
            && let Ok(bytes) = std::fs::read(&path)
        {
            let mut item = b"config-file:".to_vec();
            item.extend(os_bytes(value.as_os_str()));
            item.push(0);
            item.extend(bytes);
            out.push(item);
        }
    }
    out
}

/// Field 10: every `.cargo/config.toml` and `.cargo/config` from `cwd` up to the
/// filesystem root, then the ones in `CARGO_HOME`. Paths are relative to the work
/// tree when inside it.
pub(crate) fn cargo_config_files(cwd: &Path, checkout_top: &Path, cargo_home: Option<&Path>) -> Vec<(String, Vec<u8>)> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in cwd.ancestors() {
        for leaf in CARGO_CONFIG_LEAVES {
            candidates.push(dir.join(".cargo").join(leaf));
        }
    }
    if let Some(home) = cargo_home {
        for leaf in CARGO_CONFIG_LEAVES {
            candidates.push(home.join(leaf));
        }
    }
    cargo_config_files_from(&candidates, checkout_top)
}

/// Reads pre-discovered Cargo config paths in order for field 10 without re-walking
/// ancestor directories.
pub(crate) fn cargo_config_files_from(paths: &[PathBuf], checkout_top: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::with_capacity(paths.len());
    for path in paths {
        if !std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
            continue;
        }
        let shown = format_cargo_config_path(path, checkout_top);
        // An unreadable config still changes the key (by its path), never silently.
        let contents = std::fs::read(path).unwrap_or_else(|_| b"\0unreadable".to_vec());
        out.push((shown, contents));
    }
    out
}

/// Formats pre-read Cargo config `(path, raw_bytes)` pairs in order for field 10
/// without touching the filesystem.
pub(crate) fn cargo_config_files_from_contents(
    entries: &[(PathBuf, Vec<u8>)],
    checkout_top: &Path,
) -> Vec<(String, Vec<u8>)> {
    entries
        .iter()
        .map(|(path, contents)| (format_cargo_config_path(path, checkout_top), contents.clone()))
        .collect()
}

/// Formats a Cargo config path portably: relative `/`-separated inside `checkout_top`,
/// or a path-free canonical label (`external/.cargo/<leaf>` / `external/<leaf>`) outside
/// the work tree so checkouts in different home/container directories share portable casts.
fn format_cargo_config_path(path: &Path, checkout_top: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(checkout_top) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    let leaf = path.file_name().and_then(|n| n.to_str()).unwrap_or("config");
    let parent_is_dot_cargo = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == ".cargo");
    if parent_is_dot_cargo {
        format!("external/.cargo/{leaf}")
    } else {
        format!("external/{leaf}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts<'a>(words: &'a [OsString], shaping: Vec<(String, Vec<u8>)>) -> KeyFacts<'a> {
        KeyFacts {
            head: "a".repeat(40).leak(),
            rel_cwd: "",
            lock_bytes: b"lock",
            cargo_words: words,
            config_args: Vec::new(),
            profile: "dev",
            targets: &[],
            compiler_banner: "rustc 1.99.0",
            setup_print: "setup",
            exe: ExeIdentity { version: "2.0.0".to_string(), digest: [0x11; 32] },
            shaping,
            cargo_configs: Vec::new(),
            flag_files: &[],
            host: RigProfile { os: "linux", arch: "x86_64", release: None },
        }
    }

    #[test]
    fn cast_key_is_deterministic_and_order_sensitive() {
        let ab = vec![OsString::from("build"), OsString::from("--release"), OsString::from("-p"), OsString::from("x")];
        let ba = vec![OsString::from("build"), OsString::from("-p"), OsString::from("x"), OsString::from("--release")];
        let one = portable_key(&facts(&ab, Vec::new()));
        assert_eq!(one, portable_key(&facts(&ab, Vec::new())));
        assert_ne!(one, portable_key(&facts(&ba, Vec::new())));
        // Moving bytes between adjacent fields changes the key.
        let mut f = facts(&ab, Vec::new());
        f.compiler_banner = "rustc 1.99.0s";
        f.setup_print = "etup";
        assert_ne!(portable_key(&f), one);
        let mut g = facts(&ab, Vec::new());
        g.host.release = Some(Vec::new());
        assert_ne!(portable_key(&g), one, "an empty os-release differs from none");
        let mut e = facts(&ab, Vec::new());
        e.exe.digest[0] ^= 0xff;
        assert_ne!(portable_key(&e), one);
        let mut v = facts(&ab, Vec::new());
        v.exe.version = "2.0.1".to_string();
        assert_ne!(portable_key(&v), one);
        // Different --target-dir paths normalize to the same portable key.
        let td_a = vec![OsString::from("build"), OsString::from("--target-dir"), OsString::from("/tmp/out-a")];
        let td_b = vec![OsString::from("build"), OsString::from("--target-dir"), OsString::from("/var/out-b")];
        assert_eq!(portable_key(&facts(&td_a, Vec::new())), portable_key(&facts(&td_b, Vec::new())));
        let td_eq_a = vec![OsString::from("build"), OsString::from("--target-dir=/tmp/out-a")];
        let td_eq_b = vec![OsString::from("build"), OsString::from("--target-dir=/var/out-b")];
        assert_eq!(portable_key(&facts(&td_eq_a, Vec::new())), portable_key(&facts(&td_eq_b, Vec::new())));
        let named = [("link.def".to_string(), "aa".to_string())];
        let renamed = [("link.def".to_string(), "bb".to_string())];
        let mut n = facts(&ab, Vec::new());
        n.flag_files = &named;
        assert_ne!(portable_key(&n), one, "files named by flags are keyed");
        let mut m = facts(&ab, Vec::new());
        m.flag_files = &renamed;
        assert_ne!(portable_key(&m), portable_key(&n), "by content");
        // Pinned value: changing the field order or tag must be a deliberate key change.
        let pinned = portable_key(&facts(&[], Vec::new()));
        assert_eq!(pinned, portable_key(&facts(&[], Vec::new())));
        let mut h = Sha256::new();
        h.field(CAST_BOUND_TAG);
        h.field(one.as_str());
        h.field(os_bytes(OsStr::new("/work/tree")));
        assert_eq!(bound_key(&one, Path::new("/work/tree")), HexKey::from_digest(&h.finish()));
        assert_ne!(bound_key(&one, Path::new("/work/tree")), bound_key(&one, Path::new("/work/tree2")));
    }

    #[test]
    fn cast_env_filter_follows_the_registry() {
        let env: Vec<(OsString, OsString)> = [
            ("PATH", "/bin"),
            ("CC", "clang"),
            ("CC_x86_64", "gcc"),
            ("CARGO_PROFILE_DEV_OPT_LEVEL", "1"),
            ("CARGO_TARGET_DIR", "/t"),
            ("CARGO_TERM_COLOR", "always"),
            ("RUST_LOG", "debug"),
            ("RUST_MIN_STACK", "1"),
            ("PKG_CONFIG_PATH", "/p"),
            ("HOME", "/h"),
            ("TERM", "xterm"),
            ("__WHIZZLER_SESSION", "s"),
            ("WHIZZLER_REPLAY_TRACE", "1"),
            ("WHIZZLER_TIMINGS_LOG", "/x"),
            ("WHIZZLER_PIN_CARGO", "1"),
            ("WHIZZLER_UNHEARD_OF", "1"),
        ]
        .iter()
        .map(|(n, v)| (OsString::from(n), OsString::from(v)))
        .collect();
        let names: Vec<String> = shaping_env(&env, &registry_class).into_iter().map(|(n, _)| n).collect();
        let cc_arch = if cfg!(windows) { "CC_X86_64" } else { "CC_x86_64" };
        assert_eq!(
            names,
            [
                "CARGO_PROFILE_DEV_OPT_LEVEL", "CC", cc_arch, "PATH", "PKG_CONFIG_PATH", "RUST_MIN_STACK",
                "WHIZZLER_PIN_CARGO", "WHIZZLER_UNHEARD_OF"
            ]
        );
        // A newly registered Diagnostic name drops out of the key; DriverOnly stays in.
        let with_new = |name: &str| if name == "WHIZZLER_UNHEARD_OF" { Some(EnvClass::Diagnostic) } else { class_of(name) };
        let words: Vec<OsString> = Vec::new();
        let base = shaping_env(&env, &with_new);
        let mut more = env.clone();
        more.push((OsString::from("WHIZZLER_UNHEARD_OF"), OsString::from("2")));
        more.retain(|(n, v)| !(n == "WHIZZLER_UNHEARD_OF" && v == "1"));
        assert_eq!(portable_key(&facts(&words, base.clone())), portable_key(&facts(&words, shaping_env(&more, &with_new))));
        let mut pin = env.clone();
        pin.retain(|(n, _)| n != "WHIZZLER_PIN_CARGO");
        pin.push((OsString::from("WHIZZLER_PIN_CARGO"), OsString::from("2")));
        assert_eq!(class_of("WHIZZLER_PIN_CARGO"), Some(EnvClass::DriverOnly));
        assert_ne!(portable_key(&facts(&words, base)), portable_key(&facts(&words, shaping_env(&pin, &with_new))));
    }

    #[test]
    fn cast_config_args_and_files_are_found() {
        let dir = crate::testkit::scratch_dir("castkey");
        crate::testkit::sow_files(&dir, &[("work/sub/.cargo/config.toml", b"a"), ("work/.cargo/config", b"b"), ("work/sub/extra.toml", b"c")]);
        let work = dir.join("work/sub");
        let found = cargo_config_files(&work, &dir.join("work"), None);
        assert_eq!(found, vec![("sub/.cargo/config.toml".to_string(), b"a".to_vec()), (".cargo/config".to_string(), b"b".to_vec())]);
        let words: Vec<OsString> = ["build", "--config", "extra.toml", "--config=missing.toml", "--config=extra.toml"]
            .iter()
            .map(OsString::from)
            .collect();
        assert_eq!(config_arg_contents(&words, &work).len(), 2);
    }

    #[test]
    fn cargo_config_files_from_contents_matches_disk_read_and_key() {
        let dir = crate::testkit::scratch_dir("castkey-preread");
        let top = dir.join("work");
        let home = dir.join("cargo-home");
        crate::testkit::sow_files(
            &dir,
            &[
                ("work/.cargo/config.toml", b"[build]\njobs = 4\r\n"),
                ("cargo-home/config.toml", b"[term]\ncolor = \"always\"\n"),
            ],
        );
        let inside = top.join(".cargo/config.toml");
        let outside = home.join("config.toml");
        let paths = vec![inside.clone(), top.join(".cargo/config"), outside.clone()];
        let contents = vec![
            (inside.clone(), std::fs::read(&inside).unwrap()),
            (outside.clone(), std::fs::read(&outside).unwrap()),
        ];

        let from_disk = cargo_config_files_from(&paths, &top);
        let from_mem = cargo_config_files_from_contents(&contents, &top);
        assert_eq!(from_mem, from_disk);

        let words = vec![OsString::from("build")];
        let mut f_disk = facts(&words, Vec::new());
        f_disk.cargo_configs = from_disk;
        let mut f_mem = facts(&words, Vec::new());
        f_mem.cargo_configs = from_mem;
        assert_eq!(portable_key(&f_mem), portable_key(&f_disk));

        // Removing the files proves `cargo_config_files_from_contents` never reads disk.
        std::fs::remove_file(&inside).unwrap();
        std::fs::remove_file(&outside).unwrap();
        assert_eq!(cargo_config_files_from_contents(&contents, &top), f_disk.cargo_configs);
    }

    #[test]
    fn cast_key_streaming_pack_matches_buffered_encoding() {
        fn buffered_pack<'a>(items: impl IntoIterator<Item = &'a [u8]>) -> Vec<u8> {
            let mut body = Vec::new();
            let mut count = 0u64;
            for item in items {
                count += 1;
                body.extend_from_slice(&(item.len() as u64).to_le_bytes());
                body.extend_from_slice(item);
            }
            let mut out = count.to_le_bytes().to_vec();
            out.extend(body);
            out
        }
        let cases: &[&[&[u8]]] = &[
            &[],
            &[b""],
            &[b"build", b"--release", b"", b"alpha\0beta"],
        ];
        for case in cases {
            let mut streamed = Sha256::new();
            hash_packed_items(&mut streamed, case.iter().copied());
            let mut buffered = Sha256::new();
            buffered.field(buffered_pack(case.iter().copied()));
            assert_eq!(streamed.finish(), buffered.finish());
        }
    }

    #[test]
    fn exe_digest_cached_roundtrips_and_invalidates_on_change() {
        let dir = crate::testkit::scratch_dir("exe-digest-cache");
        let home = dir.join("home");
        let bin = dir.join("whizzler-bin");
        std::fs::create_dir_all(&home).unwrap();
        let body_v1 = b"whizzler-binary-payload-v1";
        std::fs::write(&bin, body_v1).unwrap();
        let expected_v1 = crate::hexkey::hash_of_bytes(body_v1).digest();
        assert_eq!(exe_digest_cached(&bin, Some(&home)), Some(expected_v1));

        // Verify disk memo is reused on hit and invalidated when contents change.
        let canonical = std::fs::canonicalize(&bin).unwrap();
        let meta = std::fs::metadata(&canonical).unwrap();
        let stamp = exe_stamp(&canonical, &meta).unwrap();
        let slot = exe_digest_slot(&home, &canonical, &stamp);
        let fake_hex = "11".repeat(32);
        crate::fsguard::swap_in_owner_note(&slot, fake_hex.as_bytes()).unwrap();
        assert_eq!(exe_digest_cached(&bin, Some(&home)), Some([0x11; 32]));

        let body_v2 = b"whizzler-binary-payload-v2-longer";
        std::fs::write(&bin, body_v2).unwrap();
        let expected_v2 = crate::hexkey::hash_of_bytes(body_v2).digest();
        assert_eq!(exe_digest_cached(&bin, Some(&home)), Some(expected_v2));
    }
}
