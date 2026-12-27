//! The depot route (§2.4 step 6, §3.9.1): the level-1 key, lookup with level-2 checks,
//! restore, and storing a fresh compile. Every failure here means "compile normally".

use std::collections::HashMap;
use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use wz_runtime::conductor::env_registry::{class_of, EnvClass};
use whizzler_depot::{digest_file, Depot, Duplication, FoundUnit, HexKey, InodeStamp, UnitOutput, UnitRecord, WriteOutcome};

use crate::envplan::names;
use crate::keys::flagfiles::{files_in_value, option_value, takes_value};
use crate::keys::{unit_ident, variant_key, write_keylog, Keyer, UNIT_TAG};
use crate::rustcwrap::depinfo::{escape_env_value, read_depinfo, TEMPLATE_MARK};
use crate::rustcwrap::wzid::artifact_identity;
use crate::rustcwrap::UnitJob;
use crate::seams::RunDirLayout;
use crate::toolfacts::cargo_layout::canonical_clean;

/// Minimum file size (bytes) eligible for cross-invocation session memoization.
/// Smaller files are cheap enough to hash directly without extra memo file I/O.
const SESSION_DIGEST_MEMO_MIN_BYTES: u64 = 64 * 1024;

type DigestStamp = InodeStamp;

fn stamp_regular(path: &Path, meta: &Metadata) -> std::io::Result<DigestStamp> {
    #[cfg(windows)]
    {
        let _ = meta;
        InodeStamp::at(path)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        Ok(InodeStamp::of(meta))
    }
}

fn process_digest_memo() -> &'static Mutex<HashMap<DigestStamp, HexKey>> {
    static MEMO: OnceLock<Mutex<HashMap<DigestStamp, HexKey>>> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(HashMap::new()))
}

fn session_digest_memo_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let layout = RunDirLayout::read_from_env()?;
        let dir = layout.memos.join("sha256");
        whizzler_depot::mint_owner_dirs(&dir).ok()?;
        Some(dir)
    })
    .as_deref()
}

fn read_session_memo(memo_dir: &Path, stamp: DigestStamp) -> Option<HexKey> {
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (memo_dir, stamp);
        None
    }
    #[cfg(any(unix, windows))]
    {
        let path = memo_dir.join(format!("{:x}-{:x}.sha", stamp.dev, stamp.ino));
        let text = std::fs::read_to_string(path).ok()?;
        let mut parts = text.split_ascii_whitespace();
        let len: u64 = parts.next()?.parse().ok()?;
        let mod_ns: i128 = parts.next()?.parse().ok()?;
        let chg_ns: i128 = parts.next()?.parse().ok()?;
        let hex = parts.next()?;
        if parts.next().is_some() || len != stamp.len || mod_ns != stamp.mtime_ns || chg_ns != stamp.ctime_ns {
            return None;
        }
        HexKey::parse(hex)
    }
}

fn write_session_memo(memo_dir: &Path, stamp: DigestStamp, sha: &HexKey) {
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (memo_dir, stamp, sha);
    }
    #[cfg(any(unix, windows))]
    {
        let path = memo_dir.join(format!("{:x}-{:x}.sha", stamp.dev, stamp.ino));
        let body = format!("{} {} {} {}\n", stamp.len, stamp.mtime_ns, stamp.ctime_ns, sha.as_str());
        let _ = whizzler_depot::swap_in_owner_note(&path, body.as_bytes());
    }
}

/// Computes `path`'s SHA-256 digest with a two-level `(dev, ino, len, mtime_ns, ctime_ns)`
/// memo: process-local in-memory cache + per-build session memo in `RunDir::memos/sha256/`
/// for files `>= 64 KiB` (avoiding repeated re-reads of shared `.a` archives and `OUT_DIR`
/// inputs across crate units during cold builds).
pub fn digest_file_memoized(path: &Path) -> std::io::Result<(HexKey, u64)> {
    digest_file_memoized_in(path, session_digest_memo_dir(), SESSION_DIGEST_MEMO_MIN_BYTES)
}

/// Computes `path`'s SHA-256 digest using only the process-local in-memory memo,
/// skipping on-disk `<dev>-<ino>.sha` reads and temp+rename writes (for freshly
/// produced crate outputs that are never shared build inputs).
pub fn digest_file_process_memoized(path: &Path) -> std::io::Result<(HexKey, u64)> {
    digest_file_memoized_in(path, None, u64::MAX)
}

#[cfg(unix)]
fn digest_regular_unfollowed(path: &Path) -> std::io::Result<(HexKey, u64, DigestStamp, DigestStamp)> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    use wz_runtime::conductor::sha256::Sha256;

    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)?;
    let open_meta = file.metadata()?;
    if !open_meta.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a regular file"));
    }
    let open_stamp = DigestStamp::of(&open_meta);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        let n = match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    let after_meta = file.metadata()?;
    if !after_meta.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a regular file"));
    }
    Ok((HexKey::from_digest(&hasher.finish()), total, open_stamp, DigestStamp::of(&after_meta)))
}

fn digest_file_memoized_in(path: &Path, memo_dir: Option<&Path>, min_disk_bytes: u64) -> std::io::Result<(HexKey, u64)> {
    let meta = std::fs::symlink_metadata(path)?;
    // Only memoize regular files; symlinks and special files fall straight through to
    // `whizzler_depot::digest_file` so its `O_NOFOLLOW` policy is never bypassed.
    if !meta.file_type().is_file() {
        return digest_file(path);
    }
    let Ok(stamp) = stamp_regular(path, &meta) else {
        return digest_file(path);
    };
    if stamp.ino == 0 {
        return digest_file(path);
    }
    if let Some(hit) = process_digest_memo().lock().unwrap_or_else(|p| p.into_inner()).get(&stamp).copied() {
        return Ok((hit, stamp.len));
    }
    if stamp.len >= min_disk_bytes
        && let Some(dir) = memo_dir
        && let Some(hit) = read_session_memo(dir, stamp)
    {
        process_digest_memo().lock().unwrap_or_else(|p| p.into_inner()).insert(stamp, hit);
        return Ok((hit, stamp.len));
    }
    #[cfg(unix)]
    let (sha, len, stable) = {
        let (sha, len, open_stamp, after_stamp) = digest_regular_unfollowed(path)?;
        (sha, len, len == stamp.len && open_stamp == stamp && after_stamp == stamp)
    };
    #[cfg(windows)]
    let (sha, len, stable) = {
        let (sha, len) = digest_file(path)?;
        let stable = len == stamp.len && InodeStamp::at(path).is_ok_and(|after| after == stamp);
        (sha, len, stable)
    };
    #[cfg(not(any(unix, windows)))]
    let (sha, len, stable) = {
        let (sha, len) = digest_file(path)?;
        (sha, len, len == stamp.len)
    };
    if stable {
        process_digest_memo().lock().unwrap_or_else(|p| p.into_inner()).insert(stamp, sha);
        if stamp.len >= min_disk_bytes
            && let Some(dir) = memo_dir
        {
            write_session_memo(dir, stamp, &sha);
        }
    }
    Ok((sha, len))
}

/// Candidates checked per lookup before giving up.
const SCAN_LIMIT_COUNT: usize = 32;
/// Entries a tree hash may visit before the unit counts as uncacheable.
const TREE_ENTRY_LIMIT_COUNT: usize = 20_000;
/// Outputs written slightly before the recorded start still belong to the compile.
const OUTPUT_CLOCK_SLACK: Duration = Duration::from_secs(2);

/// Exact names of tracked variables (§3.9.1), kept in byte order for `binary_search`.
const TRACKED_NAMES: [&str; 16] = [
    "CARGO_BIN_NAME",
    "CARGO_CRATE_NAME",
    "CARGO_MANIFEST_DIR",
    "CARGO_MANIFEST_LINKS",
    "CARGO_MANIFEST_PATH",
    "CARGO_PRIMARY_PACKAGE",
    "DEVELOPER_DIR",
    "LD_RUN_PATH",
    "LIB",
    "LIBRARY_PATH",
    "OUT_DIR",
    "RUSTC_BOOTSTRAP",
    "SDKROOT",
    "SOURCE_DATE_EPOCH",
    "TOOLCHAINS",
    "ZERO_AR_DATE",
];
/// Prefixes of tracked variables.
const HANDED_ENV_STEMS: [&str; 4] = ["CARGO_BIN_EXE_", "CARGO_CFG_", "CARGO_FEATURE_", "CARGO_PKG_"];

fn tracked_name(name: &str) -> bool {
    let deployment_target = name.ends_with(names::DEPLOYMENT_TARGET_SUFFIX) && !name.starts_with("__");
    deployment_target
        || TRACKED_NAMES.binary_search(&name).is_ok()
        || HANDED_ENV_STEMS.iter().any(|stem| name.starts_with(stem))
}

/// A unit's level-1 key.
#[derive(Clone, Debug)]
pub struct UnitKey {
    pub primary: HexKey,
    /// Every dependency was identified by a unit ID.
    pub complete: bool,
}

fn text_of(path: &Path) -> Result<&str, String> {
    path.to_str().ok_or_else(|| format!("{} is not UTF-8", path.display()))
}

/// SHA over a directory tree (names, kinds, symlink targets and file contents).
pub fn tree_digest(dir: &Path) -> Result<String, String> {
    let mut keyer = Keyer::new("whizzler-tree/k1", false);
    let mut stack = vec![PathBuf::new()];
    let mut visited = 0usize;
    while let Some(rel) = stack.pop() {
        let here = dir.join(&rel);
        let mut entries: Vec<_> = match std::fs::read_dir(&here) {
            Ok(rd) => rd.filter_map(Result::ok).map(|e| e.file_name()).collect(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && rel.as_os_str().is_empty() => {
                keyer.field("missing", b"");
                return Ok(keyer.finish().0.as_str().to_string());
            }
            Err(e) => return Err(format!("cannot list {}: {e}", here.display())),
        };
        entries.sort();
        for name in entries {
            visited += 1;
            if visited > TREE_ENTRY_LIMIT_COUNT {
                return Err(format!("{} holds too many files", dir.display()));
            }
            let rel_child = rel.join(&name);
            let path = dir.join(&rel_child);
            let meta = std::fs::symlink_metadata(&path).map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
            keyer.field("name", rel_child.as_os_str().as_encoded_bytes());
            if meta.file_type().is_symlink() {
                let target = std::fs::read_link(&path).unwrap_or_default();
                keyer.field("link", target.as_os_str().as_encoded_bytes());
            } else if meta.is_dir() {
                keyer.field("dir", b"");
                stack.push(rel_child);
            } else {
                let (sha, _) = digest_file_memoized(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
                keyer.field("file", sha.as_str());
            }
        }
    }
    Ok(keyer.finish().0.as_str().to_string())
}

fn is_native_lib_filename(name: &str, referenced_libs: &[&str]) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".a")
        || lower.ends_with(".lib")
        || lower.ends_with(".so")
        || lower.contains(".so.")
        || lower.ends_with(".dylib")
        || lower.ends_with(".dll")
        || lower.ends_with(".tbd")
    {
        return true;
    }
    referenced_libs.iter().any(|lib| {
        let lib_lower = lib.to_ascii_lowercase();
        lower == lib_lower
            || lower == format!("lib{lib_lower}")
            || lower.starts_with(&format!("lib{lib_lower}."))
            || lower.starts_with(&format!("{lib_lower}."))
    })
}

/// A native search path outside the target dir: hashes all linkable native library files
/// (`.a`, `.lib`, `.so`, `.dylib`, `.dll`, `.tbd`, `!<arch>\n` archives, or files matching
/// referenced `-l` libs) while ignoring unrelated files in mixed `-L` dirs. Fails closed
/// on `-L framework=` directories or `.framework` bundle subdirectories so framework
/// headers/binaries are never silently skipped.
fn archive_dir_digest(dir: &Path, is_framework: bool, native_libs: &[(String, String)]) -> Result<String, String> {
    if is_framework {
        return Err(format!("framework search directory {} cannot be hashed", dir.display()));
    }
    let mut keyer = Keyer::new("whizzler-archives/k2", false);
    let mut entries: Vec<_> = match std::fs::read_dir(dir) {
        Ok(rd) => rd.filter_map(Result::ok).collect(),
        Err(_) => {
            keyer.field("missing", b"");
            return Ok(keyer.finish().0.as_str().to_string());
        }
    };
    let referenced: Vec<&str> = native_libs
        .iter()
        .map(|(_, name)| name.split(':').next().unwrap_or(name.as_str()))
        .filter(|s| !s.is_empty())
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
        if !meta.is_file() {
            if meta.is_dir() && entry.file_name().to_string_lossy().ends_with(".framework") {
                return Err(format!("framework bundle {} in native search path cannot be hashed", path.display()));
            }
            // Skip other subdirectories and non-regular entries in mixed `-L` directories.
            if meta.file_type().is_symlink() {
                // Follow symlinks only if they point to a linkable native library file (e.g. `libfoo.so -> libfoo.so.1`).
                let Some(name_str) = entry.file_name().to_str().map(str::to_string) else { continue };
                if is_native_lib_filename(&name_str, &referenced)
                    && std::fs::metadata(&path).is_ok_and(|m| m.is_file())
                    && let Ok(real) = std::fs::canonicalize(&path)
                {
                    let (sha, _) = digest_file_memoized(&real).map_err(|e| e.to_string())?;
                    keyer.field("name", name_str.as_bytes());
                    keyer.field("sha", sha.as_str());
                }
            }
            continue;
        }
        let name_str = entry.file_name().to_string_lossy().into_owned();
        let mut is_linkable = is_native_lib_filename(&name_str, &referenced);
        if !is_linkable {
            let mut magic = [0u8; 8];
            is_linkable = std::fs::File::open(&path)
                .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
                .is_ok()
                && &magic == b"!<arch>\n";
        }
        if !is_linkable {
            continue;
        }
        let (sha, _) = digest_file_memoized(&path).map_err(|e| e.to_string())?;
        keyer.field("name", entry.file_name().as_encoded_bytes());
        keyer.field("sha", sha.as_str());
    }
    Ok(keyer.finish().0.as_str().to_string())
}


fn clippy_config(job: &UnitJob<'_>) -> Option<PathBuf> {
    let mut dir = job.base_env.present_value(names::CLIPPY_CONF_DIR).or_else(|| job.base_env.present_value(names::CARGO_MANIFEST_DIR)).map(PathBuf::from)?;
    let top = job.handoff.tree_top.as_deref().map(canonical_clean);
    loop {
        for leaf in ["clippy.toml", ".clippy.toml"] {
            if dir.join(leaf).is_file() {
                return Some(dir.join(leaf));
            }
        }
        if top.as_deref().is_some_and(|t| dir == t || canonical_clean(&dir) == t) || !dir.pop() {
            return None;
        }
    }
}

/// Builds the level-1 key, or says why the unit is uncacheable.
pub fn key_unit(job: &UnitJob<'_>) -> Result<UnitKey, String> {
    let line = job.line;
    let t = &job.relocation.templates;
    if line.out_file.is_some() {
        return Err("an explicit -o output".into());
    }
    if line.out_dir.is_none() || line.crate_name.is_none() {
        return Err("no --out-dir or --crate-name".into());
    }
    if line.depinfo_path().is_none() {
        return Err("no dep-info is emitted".into());
    }
    if job.dress.redirected {
        return Err("the linker is redirected".into());
    }
    let mut keyer = Keyer::new(UNIT_TAG, job.handoff.keylog.is_some());
    keyer.field("rustc", &job.rustc_id);
    keyer.field("engine", &job.engine);
    if line.links_artifact() {
        let explicit = line.user_linker() || job.dress.keyed_flags.iter().any(|f| f.starts_with("-Clinker="));
        keyer.field("explicit-linker", if explicit { "1" } else { "0" });
    }
    keyer.field("cwd", t.apply(text_of(&job.cwd)?));

    let words = &line.words;
    let mut prev_was_option = false;
    let mut i = 0;
    while i < words.len() {
        let word = &words[i];
        i += 1;
        if word.starts_with("-Zthreads") {
            prev_was_option = false;
            continue;
        }
        if word == "-Z" && words.get(i).is_some_and(|n| n.starts_with("threads")) {
            i += 1;
            prev_was_option = false;
            continue;
        }
        keyer.field("arg", t.apply(word));
        if let Some(value) = option_value(word, prev_was_option) {
            for named in files_in_value(value, &job.cwd)? {
                keyer.field("arg-file", t.apply(&named.spelling));
                keyer.field("arg-file-sha", &named.sha);
            }
        }
        prev_was_option = takes_value(word);
    }
    for flag in &job.dress.keyed_flags {
        keyer.field("injected", t.apply(flag));
    }
    for tag in &job.dress.tags {
        keyer.field("tag", tag);
    }

    let mut complete = true;
    let linking = line.links_artifact();
    for (name, path) in &line.externs {
        keyer.field("extern", name);
        let Some(path) = path else { continue };
        let abs = job.cwd.join(path);
        let leaf = abs.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
        keyer.field("extern-leaf", &leaf);
        let id = artifact_identity(&abs).ok_or_else(|| format!("cannot read dependency {}", abs.display()))?;
        let is_rmeta = abs.extension().is_some_and(|e| e.eq_ignore_ascii_case("rmeta"));
        if !linking && is_rmeta {
            // Non-linking crate reading `.rmeta` only: Cargo pipelining may start this unit
            // before upstream writes `<name>.rmeta.wzid`, so key the level-1 lookup on the
            // exact `.rmeta` content SHA (cached in `.wzid` once written). Downstream link
            // identity is resolved separately in `resolve_link_unit` using every extern's
            // complete `unit` ID so transitive linking crates never observe stale upstream rlibs.
            keyer.field("extern-sha", id.sha.as_str());
        } else if id.complete
            && let Some(unit) = id.unit
        {
            // Bind BOTH the transitive `unit` ID and the exact artifact `sha` (which commits
            // to the crate's 16-byte rustc SVH). Two concurrent builds sharing a depot can
            // compile the same upstream proc-macro `.dylib` or `.rlib` with the same `unit`
            // ID but different SVHs (e.g. `whizzlerd-v2` pool vs direct `rustc -Zcodegen-backend`,
            // or different plugin paths); keying on `unit` alone causes a poisoned hit whose
            // `.rmeta` expects the other SVH, triggering `E0463` in downstream crates.
            keyer.field("extern-unit", unit.as_str());
            keyer.field("extern-sha", id.sha.as_str());
        } else {
            keyer.field("extern-sha", id.sha.as_str());
            complete = false;
        }
    }
    if linking && !complete {
        return Err("a dependency has no unit ID".into());
    }

    let yard = job.handoff.yard.as_deref();
    for (kind, dir) in &line.search {
        keyer.field("search-kind", kind);
        keyer.field("search", t.apply(text_of(dir)?));
        if kind == "dependency" || kind == "crate" {
            continue;
        }
        let abs = job.cwd.join(dir);
        if yard.is_some_and(|y| abs.starts_with(y)) {
            keyer.field("search-tree", tree_digest(&abs)?);
        } else {
            keyer.field("search-archives", archive_dir_digest(&abs, kind == "framework", &line.native_libs)?);
        }
    }

    let mut tracked: Vec<(String, String)> = Vec::new();
    for (name, value) in job.base_env.pairs() {
        let Some(name) = name.to_str() else { continue };
        if name.starts_with("WHIZZLER_") {
            if matches!(
                name,
                "WHIZZLER_ASYNC_SHELVE"
                    | "WHIZZLER_RUSTC_THREADS"
                    | "WHIZZLER_POOL_WORKERS"
                    | names::PGO
                    | names::PGO_PROFILE
                    | names::PGO_OUT
            ) {
                continue;
            }
            match class_of(name) {
                None => return Err(format!("the unregistered variable {name} is set")),
                Some(EnvClass::AffectsCodegen) => {}
                Some(_) => continue,
            }
        } else if !tracked_name(name) {
            continue;
        }
        let value = value.to_str().map(|v| t.apply(v)).unwrap_or_else(|| format!("\0raw:{:?}", value));
        tracked.push((name.to_string(), value));
    }
    tracked.sort();
    for (name, value) in tracked {
        keyer.field("env", &name);
        keyer.field("value", &value);
    }

    let pgo_place = crate::rustcwrap::backend_choice::UnitPlace {
        target: &job.target,
        host_side: crate::rustcwrap::backend_choice::host_side(job.handoff, job.line),
    };
    match crate::rustcwrap::backend_choice::resolve_unit_pgo(job.handoff, job.line, &pgo_place, job.base_env, &job.cwd)? {
        crate::rustcwrap::backend_choice::UnitPgoPlan::Off => {}
        crate::rustcwrap::backend_choice::UnitPgoPlan::Record => keyer.field("pgo-mode", "record"),
        crate::rustcwrap::backend_choice::UnitPgoPlan::Use { profile_sha, .. } => {
            keyer.field("pgo-profile-sha", &profile_sha);
        }
    }

    if let Some(out_dir) = job.base_env.present_value(names::OUT_DIR).map(PathBuf::from) {
        keyer.field("out-dir-tree", tree_digest(&out_dir)?);
        if let Some(parent) = out_dir.parent()
            && let Ok(directives) = std::fs::read_to_string(parent.join("output"))
        {
            keyer.field("build-output", t.apply(&directives));
        }
    }

    if job.programs.len() > 1 {
        let driver = &job.programs[0];
        let meta = std::fs::metadata(driver).map_err(|e| format!("cannot stat {}: {e}", driver.display()))?;
        keyer.field("clippy-driver", driver.as_os_str().as_encoded_bytes());
        keyer.field("clippy-stamp", format!("{:?}", crate::rustcwrap::wzid::FileStamp::of(&meta)));
        for name in [names::CLIPPY_ARGS, names::CLIPPY_INTERNAL_ARGS, names::CLIPPY_CONF_DIR] {
            let value = job.base_env.get(name).map(|v| v.to_string_lossy().into_owned());
            if value.as_deref().is_some_and(|v| v.contains("clippy::cargo")) {
                return Err("clippy::cargo lints look beyond this crate".into());
            }
            keyer.field(name, value.unwrap_or_else(|| "\0unset".into()));
        }
        if line.lints.iter().any(|l| l.contains("clippy::cargo")) {
            return Err("clippy::cargo lints look beyond this crate".into());
        }
        if let Some(config) = clippy_config(job) {
            let (sha, _) = digest_file_memoized(&config).map_err(|e| e.to_string())?;
            keyer.field("clippy-config", sha.as_str());
        }
    }

    let (primary, log) = keyer.finish();
    if let Some(dir) = &job.handoff.keylog {
        write_keylog(dir, &job.krate, &primary, &log);
    }
    Ok(UnitKey { primary, complete })
}

/// The level-2 facts of a finished compile.
#[derive(Clone, Debug, Default)]
pub struct VariantFacts {
    pub inputs: Vec<(String, String)>,
    pub env: Vec<(String, Option<String>)>,
    /// Every input settled before the compile started.
    pub settled: bool,
}

impl VariantFacts {
    pub fn key(&self) -> HexKey {
        variant_key(&self.inputs, &self.env)
    }
}

/// Reads the inputs and env-deps of a compile from its (unmodified) dep-info.
pub fn gather_variant(job: &UnitJob<'_>, depinfo: &str, started: Option<SystemTime>) -> Result<VariantFacts, String> {
    let t = &job.relocation.templates;
    let info = read_depinfo(depinfo);
    let mut facts = VariantFacts { settled: true, env: info.env_deps, ..VariantFacts::default() };
    for input in info.inputs {
        if input.contains(TEMPLATE_MARK) {
            return Err(format!("the input {input} cannot be templated"));
        }
        let path = job.cwd.join(&input);
        let meta = std::fs::metadata(&path).map_err(|_| format!("the input {input} is missing"))?;
        if !meta.is_file() {
            return Err(format!("the input {input} is not a file"));
        }
        if let Some(start) = started
            && !whizzler_depot::has_quiesced(&meta, start)
        {
            facts.settled = false;
        }
        let (sha, _) = digest_file_memoized(&path).map_err(|e| format!("cannot read {input}: {e}"))?;
        facts.inputs.push((t.apply(&input), sha.as_str().to_string()));
    }
    Ok(facts)
}

/// True when a stored entry's inputs and environment match this machine now.
fn variant_matches(job: &UnitJob<'_>, record: &UnitRecord) -> bool {
    let t = &job.relocation.templates;
    for (path, sha) in &record.inputs {
        let real = job.cwd.join(t.expand(path));
        match digest_file_memoized(&real) {
            Ok((now, _)) if now.as_str() == sha => {}
            _ => return false,
        }
    }
    record.env.iter().all(|(name, recorded)| {
        let now = job.base_env.get(name).map(|v| escape_env_value(&v.to_string_lossy()));
        &now == recorded
    })
}

/// The first stored entry whose recorded inputs match.
pub fn seek_hit(depot: &Depot, key: &UnitKey, job: &UnitJob<'_>) -> Option<FoundUnit> {
    depot.scan_units(&key.primary).take(SCAN_LIMIT_COUNT).find(|found| variant_matches(job, &found.record))
}

/// What a restore produced.
pub struct Restored {
    pub bytes: u64,
    pub method: &'static str,
    pub outputs: Vec<(PathBuf, HexKey)>,
    pub stderr: Vec<u8>,
    pub stdout: Vec<u8>,
    pub depinfo: Option<(PathBuf, String)>,
}

/// Breaks a hard-linked restored output whose mtime is older than `min_mtime` by
/// cloning to a scratch sibling (zero-copy APFS `clonefile` on macOS), touching the
/// new inode's mtime to at least `min_mtime` without altering its mode bits (such as
/// `0o555` proc-macro dylibs), and atomically renaming it over `path`.
fn refresh_hardlinked_output(path: &Path, min_mtime: SystemTime) -> Result<Duplication, String> {
    let twin = whizzler_depot::scratch_twin(path);
    let dup = whizzler_depot::duplicate_into(path, &twin).map_err(|e| {
        let _ = std::fs::remove_file(&twin);
        e.to_string()
    })?;
    let target_mtime = SystemTime::now().max(min_mtime);
    if let Err(e) = touch_mtime_preserving_mode(&twin, target_mtime)
        .and_then(|()| crate::chores::deploy::swap_into_place(&twin, path))
    {
        let _ = std::fs::remove_file(&twin);
        return Err(e.to_string());
    }
    Ok(dup)
}

fn touch_mtime_preserving_mode(path: &Path, when: SystemTime) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::fs::File::open(path)?.set_modified(when)
    }
    #[cfg(not(unix))]
    {
        let meta = std::fs::metadata(path)?;
        let mut perms = meta.permissions();
        let was_readonly = perms.readonly();
        if was_readonly {
            #[allow(clippy::permissions_set_readonly_false)]
            perms.set_readonly(false);
            std::fs::set_permissions(path, perms.clone())?;
        }
        let res = std::fs::File::options().write(true).open(path).and_then(|f| f.set_modified(when));
        if was_readonly {
            perms.set_readonly(true);
            let _ = std::fs::set_permissions(path, perms);
        }
        res
    }
}

/// Stages every output, then publishes them all, then returns the replay payloads.
pub fn restore_hit(depot: &Depot, found: &FoundUnit, job: &UnitJob<'_>) -> Result<Restored, String> {
    let out_dir = job.line.out_dir.as_deref().ok_or("no --out-dir")?;
    let t = &job.relocation.templates;
    let record = &found.record;
    let mut staged = Vec::with_capacity(record.outputs.len());
    for out in &record.outputs {
        let dest = out_dir.join(&out.rel_path);
        staged.push((depot.ready_placement(out, &dest).map_err(|e| e.to_string())?, out.key, out.size));
    }
    let read_text = |payload| -> Result<String, String> {
        let bytes = depot.read_payload(payload).map_err(|e| e.to_string())?;
        String::from_utf8(bytes).map_err(|_| "a stored payload is not UTF-8".to_string())
    };
    let stderr = t.expand(&read_text(&record.stderr)?).into_bytes();
    let stdout = depot.read_payload(&record.stdout).map_err(|e| e.to_string())?;
    let depinfo = match &record.depinfo {
        Some((name, payload)) => Some((out_dir.join(name), t.expand(&read_text(payload)?))),
        None => None,
    };
    let mut restored = Restored { bytes: 0, method: "copy", outputs: Vec::new(), stderr, stdout, depinfo };
    let mut newest_extern_mtime: Option<Option<SystemTime>> = None;
    for (pending, key, size) in staged {
        let placed = pending.publish(false).map_err(|e| e.to_string())?;
        let mut method = placed.method;
        if method == Duplication::HardLinked {
            let cutoff = *newest_extern_mtime.get_or_insert_with(|| {
                job.line
                    .externs
                    .iter()
                    .filter_map(|(_, path)| path.as_deref())
                    .filter_map(|path| std::fs::metadata(job.cwd.join(path)).ok()?.modified().ok())
                    .max()
            });
            let threshold = cutoff.unwrap_or_else(|| {
                SystemTime::now().checked_sub(Duration::from_secs(1)).unwrap_or(SystemTime::UNIX_EPOCH)
            });
            let is_older = std::fs::metadata(&placed.path)
                .and_then(|m| m.modified())
                .map_or(true, |m| m < threshold);
            if is_older {
                method = refresh_hardlinked_output(&placed.path, threshold)?;
            }
        }
        restored.method = match method {
            Duplication::Cloned => "clone",
            Duplication::HardLinked if restored.method != "clone" => "link",
            _ => restored.method,
        };
        restored.bytes += size;
        restored.outputs.push((placed.path, key));
    }
    depot.mark_unit_used(&found.spot);
    Ok(restored)
}

/// Conservative fast path for non-linking Cargo `lib`/`rlib` units with a unique
/// `-C extra-filename` suffix and standard `--emit` values (`dep-info`, `metadata`, `link`):
/// probes the exact expected `lib<stem>.rlib` / `lib<stem>.rmeta` paths via `symlink_metadata`
/// instead of scanning potentially thousands of files in `target/<profile>/deps/`.
/// Returns `None` on any unusual flag or missing/stale file so `reap_outputs` falls back
/// to a full `read_dir` scan.
fn try_reap_known_rlib_outputs(
    line: &crate::rustcwrap::invocation::RustcLine,
    out_dir: &Path,
    stem: &str,
    since: SystemTime,
) -> Option<Vec<PathBuf>> {
    if !line.only_rlib()
        || line.test_harness
        || line.extra_filename().is_empty()
        || line.emits.is_empty()
        || !line.emits.iter().all(|e| matches!(e.as_str(), "dep-info" | "metadata" | "link"))
        || line.has_knob("save-temps")
        || line.has_knob("split-debuginfo")
        || line.has_unstable("self-profile")
        || line.has_unstable("dump-mir")
        || line.has_unstable("save-analysis")
        || line.has_unstable("emit-stack-sizes")
    {
        return None;
    }
    let mut expected = Vec::with_capacity(2);
    if line.emits.iter().any(|e| e == "link") {
        expected.push(out_dir.join(format!("lib{stem}.rlib")));
    }
    if line.emits.iter().any(|e| e == "metadata") {
        expected.push(out_dir.join(format!("lib{stem}.rmeta")));
    }
    if expected.is_empty() {
        return None;
    }
    for path in &expected {
        let meta = std::fs::symlink_metadata(path).ok()?;
        if !meta.is_file() || meta.modified().is_ok_and(|m| m < since) {
            return None;
        }
    }
    expected.sort();
    Some(expected)
}

/// The files of this compile in its output directory (`[lib]<crate><extra>[.…]`, new enough).
pub fn reap_outputs(job: &UnitJob<'_>, started: SystemTime) -> Result<Vec<PathBuf>, String> {
    let out_dir = job.line.out_dir.as_deref().ok_or("no --out-dir")?;
    let stem = job.line.artifact_stem().ok_or("no crate name")?;
    let since = started.checked_sub(OUTPUT_CLOCK_SLACK).unwrap_or(started);
    if let Some(found) = try_reap_known_rlib_outputs(job.line, out_dir, &stem, since) {
        return Ok(found);
    }
    let lib_stem = format!("lib{stem}");
    let mut found = Vec::new();
    for entry in std::fs::read_dir(out_dir).map_err(|e| format!("cannot list {}: {e}", out_dir.display()))? {
        let Ok(entry) = entry else { continue };
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let ours = [stem.as_str(), lib_stem.as_str()]
            .iter()
            .any(|s| name.strip_prefix(s).is_some_and(|rest| rest.is_empty() || rest.starts_with('.')));
        if !ours || name.ends_with(".d") || name.ends_with(".wzid") || name.contains(".whizzler-native") || name.starts_with(".wz~") {
            continue;
        }
        let meta = std::fs::symlink_metadata(entry.path()).map_err(|e| e.to_string())?;
        if meta.modified().is_ok_and(|m| m < since) {
            continue;
        }
        if meta.is_dir() {
            if name.ends_with(".dSYM") {
                collect_dsym_bundle_files(&entry.path(), &mut found)?;
                continue;
            }
            return Err(format!("the compile produced the directory {name}"));
        }
        if !meta.is_file() {
            return Err(format!("the compile produced the non-file {name}"));
        }
        found.push(entry.path());
    }
    found.sort();
    Ok(found)
}

/// Walks a macOS `.dSYM` bundle directory (e.g. `libfoo.dylib.dSYM`) and collects every
/// regular file inside it so the bundle is shelved and restored alongside its artifact.
/// Fails closed on symlinks or excessive file counts.
fn collect_dsym_bundle_files(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    const DSYM_MAX_FILES: usize = 256;
    let mut stack = vec![root.to_path_buf()];
    let mut visited = 0usize;
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).map_err(|e| format!("cannot list {}: {e}", dir.display()))?;
        for entry in entries.flatten() {
            visited += 1;
            if visited > DSYM_MAX_FILES {
                return Err(format!("dSYM bundle {} holds too many files", root.display()));
            }
            let path = entry.path();
            let meta = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
            if meta.file_type().is_symlink() {
                return Err(format!("dSYM bundle {} contains a symlink", root.display()));
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                out.push(path);
            } else {
                return Err(format!("dSYM bundle {} contains a non-file entry", root.display()));
            }
        }
    }
    Ok(())
}

fn executable(meta: &std::fs::Metadata) -> bool {
    const ANY_EXEC_BIT: u32 = 0o111;
    #[cfg(unix)]
    let mode = std::os::unix::fs::PermissionsExt::mode(&meta.permissions());
    #[cfg(not(unix))]
    let mode = {
        let _ = meta;
        0
    };
    mode & ANY_EXEC_BIT != 0
}

/// A fresh compile's result, ready for the depot.
pub struct Harvest<'a> {
    pub key: &'a UnitKey,
    pub variant: &'a VariantFacts,
    pub depinfo_path: &'a Path,
    pub depinfo_text: &'a str,
    pub stderr: &'a [u8],
    pub stdout: &'a [u8],
    pub outputs: &'a [PathBuf],
    pub compile_ms: u64,
}

/// Minimum combined output size (bytes) before `shelve_unit` fans output ingestion across
/// OS threads. Below this threshold, sequential ingestion avoids thread-spawn overhead.
const SHELVE_PARALLEL_MIN_BYTES: u64 = 512 * 1024;

fn should_parallel_shelve(output_count: usize, total_bytes: u64) -> bool {
    output_count >= 2 && total_bytes >= SHELVE_PARALLEL_MIN_BYTES
}

/// Output identities and total byte size of a newly stored unit.
pub struct ShelvedUnit {
    pub identities: Vec<(PathBuf, HexKey)>,
    pub bytes: u64,
}

/// One output file ready for depot ingestion (either from `out_dir` synchronously or from
/// a CoW-cloned dock staging directory in the background shelf worker).
#[derive(Clone, Debug)]
pub struct StagedOutput {
    pub source_path: PathBuf,
    pub rel_path: String,
    pub executable: bool,
}

/// Validated, self-contained inputs for storing one compiled unit into a [`Depot`].
#[derive(Clone, Debug)]
pub struct StagedUnit {
    pub primary: HexKey,
    pub variant: HexKey,
    pub label: String,
    pub compile_ms: u64,
    pub inputs: Vec<(String, String)>,
    pub env: Vec<(String, Option<String>)>,
    pub depinfo_name: String,
    pub depinfo_text: String,
    pub stderr_text: String,
    pub leak_needles: Vec<String>,
    pub outputs: Vec<StagedOutput>,
}

fn prepare_staged_unit(job: &UnitJob<'_>, harvest: &Harvest<'_>) -> Result<StagedUnit, String> {
    let t = &job.relocation.templates;
    let out_dir = job.line.out_dir.as_deref().ok_or("no --out-dir")?;
    if !harvest.variant.settled {
        return Err("an input changed during the compile".into());
    }
    if !harvest.stdout.is_empty() {
        return Err("the compiler wrote to stdout".into());
    }
    let stderr = std::str::from_utf8(harvest.stderr).map_err(|_| "stderr is not UTF-8".to_string())?;
    let stderr_text = t.apply(stderr);
    let depinfo_text = t.apply(harvest.depinfo_text);
    if job.relocation.relocated && (t.mentions_any(stderr_text.as_bytes()) || t.mentions_any(depinfo_text.as_bytes())) {
        return Err("diagnostics name a path that cannot be relocated".into());
    }
    let depinfo_name = harvest
        .depinfo_path
        .strip_prefix(out_dir)
        .ok()
        .and_then(Path::to_str)
        .ok_or("the dep-info file is outside the output directory")?
        .to_string();
    let leak_needles: Vec<String> = if job.relocation.relocated {
        job.relocation
            .leak_marks
            .iter()
            .filter(|m| !m.is_empty())
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    let mut outputs = Vec::with_capacity(harvest.outputs.len());
    for path in harvest.outputs {
        let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
        let rel_path = path
            .strip_prefix(out_dir)
            .ok()
            .and_then(Path::to_str)
            .ok_or("an output is outside the output directory")?;
        outputs.push(StagedOutput {
            source_path: path.clone(),
            rel_path: rel_path.replace('\\', "/"),
            executable: executable(&meta),
        });
    }
    Ok(StagedUnit {
        primary: harvest.key.primary,
        variant: harvest.variant.key(),
        label: job.krate.clone(),
        compile_ms: harvest.compile_ms,
        inputs: harvest.variant.inputs.clone(),
        env: harvest.variant.env.clone(),
        depinfo_name,
        depinfo_text,
        stderr_text,
        leak_needles,
        outputs,
    })
}

/// Core unit shelving shared identically by synchronous [`shelve_unit`] and the persistent
/// background [`crate::frontdesk::shelf_worker`] so both paths produce bit-identical depot records.
pub fn shelve_staged_unit(depot: &Depot, unit: &StagedUnit) -> Result<Option<ShelvedUnit>, String> {
    let leak_needles: Vec<&[u8]> = unit
        .leak_needles
        .iter()
        .map(String::as_bytes)
        .filter(|m| !m.is_empty())
        .collect();
    let output_metas: Vec<(&StagedOutput, Metadata)> = unit
        .outputs
        .iter()
        .map(|out| std::fs::metadata(&out.source_path).map(|meta| (out, meta)).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let total_bytes: u64 = output_metas.iter().fold(0u64, |acc, (_, meta)| acc.saturating_add(meta.len()));
    let ingest_one = |(out, _meta): (&StagedOutput, &Metadata)| -> Result<(UnitOutput, (PathBuf, HexKey), u64), String> {
        // MSVC `.pdb` symbol sidecars and macOS `.dSYM` DWARF debug bundles embed
        // debug path metadata by design; `.exe`/`.dll`/`.dylib`/`.rlib` outputs remain
        // strictly scanned for workspace leaks in the same single streaming pass.
        let is_pdb = out.source_path.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdb"));
        let is_dsym = out.rel_path.contains(".dSYM/");
        let receipt = if !leak_needles.is_empty() && !is_pdb && !is_dsym {
            match depot
                .put_file_digest_if_clean(&out.source_path, &leak_needles)
                .map_err(|e| e.to_string())?
            {
                Some(r) => r,
                None => return Err(format!("{} embeds the workspace path", out.source_path.display())),
            }
        } else {
            depot.put_file_digest(&out.source_path).map_err(|e| e.to_string())?
        };
        let rec_out = UnitOutput {
            rel_path: out.rel_path.clone(),
            key: receipt.key,
            size: receipt.size,
            executable: out.executable,
        };
        Ok((rec_out, (out.source_path.clone(), receipt.key), receipt.size))
    };
    let ingested: Vec<(UnitOutput, (PathBuf, HexKey), u64)> = if should_parallel_shelve(output_metas.len(), total_bytes) {
        std::thread::scope(|s| {
            let handles: Vec<_> = output_metas
                .iter()
                .map(|(out, meta)| s.spawn(move || ingest_one((out, meta))))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| "shelve worker panicked".to_string())?)
                .collect::<Result<Vec<_>, _>>()
        })?
    } else {
        output_metas
            .iter()
            .map(|(out, meta)| ingest_one((out, meta)))
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut outputs = Vec::with_capacity(ingested.len());
    let mut identities = Vec::with_capacity(ingested.len());
    let mut bytes = 0u64;
    for (out, ident, size) in ingested {
        outputs.push(out);
        identities.push(ident);
        bytes += size;
    }
    let record = UnitRecord {
        label: unit.label.clone(),
        created_secs: whizzler_depot::unix_now(),
        compile_ms: unit.compile_ms,
        inputs: unit.inputs.clone(),
        env: unit.env.clone(),
        outputs,
        depinfo: Some((
            unit.depinfo_name.clone(),
            depot.payload_from(unit.depinfo_text.as_bytes()).map_err(|e| e.to_string())?,
        )),
        stderr: depot.payload_from(unit.stderr_text.as_bytes()).map_err(|e| e.to_string())?,
        stdout: whizzler_depot::Payload::Empty,
    };
    match depot
        .write_unit_unsynced(&unit.primary, &unit.variant, &record)
        .map_err(|e| e.to_string())?
    {
        WriteOutcome::Written => Ok(Some(ShelvedUnit { identities, bytes })),
        WriteOutcome::SkippedBusy => Ok(None),
    }
}

/// Returns `true` when this unit may be staged via APFS `clonefile` / copy into
/// `$depot/ed1/dock/` and shelved asynchronously by the persistent frontdesk worker.
///
/// Build scripts (`build_script_*`), `.dylib` / frozen-exec outputs (which hard-link and
/// `chmod 0o555`), unsettled inputs, stdout-writing compiles, unsupported platforms, and
/// `WHIZZLER_ASYNC_SHELVE=0` remain strictly synchronous.
pub fn can_async_shelve(job: &UnitJob<'_>, harvest: &Harvest<'_>) -> bool {
    if !crate::frontdesk::shelf_worker::async_shelve_enabled(job.base_env) {
        return false;
    }
    if job
        .base_env
        .present_value(crate::frontdesk::shelf_worker::SHELF_SOCK_ENV)
        .is_none()
    {
        return false;
    }
    if !harvest.variant.settled || !harvest.stdout.is_empty() {
        return false;
    }
    if crate::rustcwrap::postunit::requires_sync_shelve(job, harvest.outputs) {
        return false;
    }
    true
}

/// Synchronously stages compiled outputs into `$depot/ed1/dock/stage-<pid>-<seq>/` using
/// zero-copy APFS `clonefile` (or `FICLONE` / byte-copy fallback) and enqueues shelving
/// with the persistent frontdesk worker.
///
/// Any path in `deferred_wzids` has its `<orig_path>.wzid` sidecar written by the shelf
/// worker right after single-pass `shelve_staged_unit` finishes (avoiding double-hashing
/// large `.rlib` archives synchronously on the caller thread).
///
/// - `Ok(true)`: enqueued and ownership of `stage_dir` transferred to the shelf worker.
/// - `Ok(false)`: staging or socket enqueue failed (`stage_dir` already removed); caller
///   should fall back cleanly to synchronous [`shelve_unit`].
/// - `Err(why)`: unit failed static cacheability validation (no need to retry sync).
pub fn try_async_shelve(
    depot: &Depot,
    job: &UnitJob<'_>,
    harvest: &Harvest<'_>,
    unit_id: Option<&HexKey>,
    complete: bool,
    deferred_wzids: &[PathBuf],
) -> Result<bool, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

    let Some(sock_path) = job
        .base_env
        .present_value(crate::frontdesk::shelf_worker::SHELF_SOCK_ENV)
        .map(PathBuf::from)
    else {
        return Ok(false);
    };
    let prepared = prepare_staged_unit(job, harvest)?;

    struct StageDirGuard {
        path: PathBuf,
        armed: bool,
    }
    impl Drop for StageDirGuard {
        fn drop(&mut self) {
            if self.armed {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }
    }

    let dock_root = depot.base().join("dock");
    if whizzler_depot::mint_owner_dirs(&dock_root).is_err() {
        return Ok(false);
    }
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_dir = dock_root.join(format!("stage-{}-{seq}", std::process::id()));
    if whizzler_depot::mint_owner_dirs(&stage_dir).is_err() {
        return Ok(false);
    }
    let mut guard = StageDirGuard { path: stage_dir.clone(), armed: true };

    let mut staged_outputs = Vec::with_capacity(prepared.outputs.len());
    let mut wzid_targets = Vec::with_capacity(deferred_wzids.len());
    for out in &prepared.outputs {
        let dest = stage_dir.join(&out.rel_path);
        if let Some(parent) = dest.parent()
            && parent != stage_dir
            && whizzler_depot::mint_owner_dirs(parent).is_err()
        {
            return Ok(false);
        }
        if whizzler_depot::duplicate_into(&out.source_path, &dest).is_err() {
            return Ok(false);
        }
        if deferred_wzids.iter().any(|p| p == &out.source_path) {
            wzid_targets.push((out.rel_path.clone(), out.source_path.clone()));
        }
        staged_outputs.push((out.rel_path.clone(), out.executable));
    }

    let payload = crate::frontdesk::shelf_worker::ShelvePayload {
        depot_root: depot.root().to_path_buf(),
        stage_dir,
        primary: prepared.primary,
        variant: prepared.variant,
        label: prepared.label,
        compile_ms: prepared.compile_ms,
        inputs: prepared.inputs,
        env: prepared.env,
        depinfo_name: prepared.depinfo_name,
        depinfo_text: prepared.depinfo_text,
        stderr_text: prepared.stderr_text,
        leak_needles: prepared.leak_needles,
        outputs: staged_outputs,
        wzid_targets,
        unit_id: unit_id.copied(),
        complete,
    };
    if crate::frontdesk::shelf_worker::enqueue_shelve(&sock_path, &payload) {
        guard.armed = false;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Stores a fresh compile. `Ok(None)` when another writer held the entry; `Err` says
/// why nothing may be stored. Returns the output identities and total byte size when stored.
pub fn shelve_unit(depot: &Depot, job: &UnitJob<'_>, harvest: &Harvest<'_>) -> Result<Option<ShelvedUnit>, String> {
    let prepared = prepare_staged_unit(job, harvest)?;
    shelve_staged_unit(depot, &prepared)
}

/// The unit ID recorded next to this unit's outputs.
pub fn unit_identity(key: &UnitKey, variant: &VariantFacts) -> HexKey {
    unit_ident(&key.primary, &variant.key())
}

/// Resolves the transitive `(unit_id, complete)` identity written into `<output>.wzid`
/// for downstream linking crates.
///
/// Non-linking units key their own `.rmeta` externs by content SHA (for Cargo pipelining),
/// so their `key.primary` intentionally ignores upstream codegen/link-only changes that do
/// not alter `.rmeta` bytes. Folding every `.rmeta` extern's complete upstream `unit` ID
/// here guarantees that any downstream linking crate (`C -> B -> A`) invalidates whenever
/// `A`'s link-time unit changes, and fails closed `(None, false)` if any upstream `.wzid`
/// is missing or incomplete.
pub fn resolve_link_unit(job: &UnitJob<'_>, key: &UnitKey, variant_key: &HexKey) -> (Option<HexKey>, bool) {
    if !key.complete {
        return (None, false);
    }
    let base = unit_ident(&key.primary, variant_key);
    if job.line.links_artifact() {
        return (Some(base), true);
    }
    let mut rmeta_units: Vec<(&str, String, HexKey)> = Vec::new();
    for (name, path) in &job.line.externs {
        let Some(path) = path else { continue };
        let abs = job.cwd.join(path);
        if !abs.extension().is_some_and(|e| e.eq_ignore_ascii_case("rmeta")) {
            continue;
        }
        let Some(id) = artifact_identity(&abs) else {
            return (None, false);
        };
        if !id.complete {
            return (None, false);
        }
        let Some(unit) = id.unit else {
            return (None, false);
        };
        let leaf = abs.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
        rmeta_units.push((name.as_str(), leaf, unit));
    }
    if rmeta_units.is_empty() {
        return (Some(base), true);
    }
    let mut keyer = Keyer::new("whizzler-link-unit-v1", false);
    keyer.field("base-unit", base.as_str());
    for (name, leaf, unit) in rmeta_units {
        keyer.field("extern", name);
        keyer.field("extern-leaf", &leaf);
        keyer.field("extern-unit", unit.as_str());
    }
    let (link_unit, _) = keyer.finish();
    (Some(link_unit), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracked_variables_follow_the_allow_list() {
        assert!(TRACKED_NAMES.windows(2).all(|w| w[0] < w[1]), "binary_search needs byte order");
        for name in ["CARGO_PKG_VERSION", "CARGO_CFG_UNIX", "CARGO_FEATURE_STD", "CARGO_BIN_EXE_x", "OUT_DIR", "MACOSX_DEPLOYMENT_TARGET", "SOURCE_DATE_EPOCH"] {
            assert!(tracked_name(name), "{name}");
        }
        for name in ["PATH", "HOME", "CARGO_MAKEFLAGS", "RUSTC_WRAPPER", "__WHIZZLER_SESSION", "CARGO_TARGET_DIR"] {
            assert!(!tracked_name(name), "{name}");
        }
    }

    #[test]
    fn tree_and_archive_digests() {
        let base = std::env::temp_dir().join(format!("wz-tree-{}", std::process::id()));
        let plant = |rel: &str, bytes: &[u8]| {
            let file = base.join(rel);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, bytes).unwrap();
        };
        let (tree, archives) = (base.join("t"), base.join("ar"));
        plant("t/a", b"1");
        plant("t/sub/b", b"2");
        let before = tree_digest(&tree).unwrap();
        assert_eq!(tree_digest(&tree).unwrap(), before, "stable for unchanged trees");
        plant("t/sub/b", b"3");
        assert_ne!(tree_digest(&tree).unwrap(), before);
        assert!(tree_digest(&base.join("missing")).is_ok());

        plant("ar/libz.a", b"!<arch>\nrest");
        let h1 = archive_dir_digest(&archives, false, &[]).expect("static archive hashes");
        // Unrelated metadata/readme files in a mixed `-L` directory are ignored.
        plant("ar/README.md", b"docs");
        plant("ar/foo.pc", b"pkg-config");
        assert_eq!(archive_dir_digest(&archives, false, &[]).unwrap(), h1, "unrelated files must not perturb mixed -L digest");
        // Dynamic libraries in a mixed `-L` directory are hashed instead of rejected.
        plant("ar/libz.dylib", b"\xcf\xfa\xed\xfe");
        let h2 = archive_dir_digest(&archives, false, &[]).expect("mixed -L dir with dylib hashes cleanly");
        assert_ne!(h2, h1, "linkable dylib changes digest");
        // Explicitly referenced `-l custom` file is also hashed.
        plant("ar/custom.dat", b"rawlib");
        let h3 = archive_dir_digest(&archives, false, &[("static".to_string(), "custom".to_string())]).unwrap();
        assert_ne!(h3, h2);
        // `-L framework=` and `.framework` bundles fail closed instead of silently skipping.
        assert!(archive_dir_digest(&archives, true, &[]).is_err(), "-L framework= must fail closed");
        std::fs::create_dir_all(archives.join("Foo.framework")).unwrap();
        assert!(archive_dir_digest(&archives, false, &[]).is_err(), ".framework bundle subdir must fail closed");
        std::fs::remove_dir_all(&base).ok();
    }

    #[test]
    fn option_values_are_found_glued_and_separate() {
        assert_eq!(option_value("-Clink-arg=foo.def", false), Some("link-arg=foo.def"));
        assert_eq!(option_value("link-arg=x", true), Some("link-arg=x"));
        assert_eq!(option_value("--edition=2021", false), None);
    }

    /// A real unit on disk: source, an extern rlib, a `-C` file operand, a native
    /// archive dir and an `OUT_DIR` with its build-script `output`.
    struct UnitBench {
        dir: PathBuf,
        words: Vec<String>,
        env: Vec<(String, String)>,
        rustc_id: String,
        engine: String,
        dress: crate::rustcwrap::inject::UnitDress,
    }

    impl UnitBench {
        fn new(tag: &str) -> UnitBench {
            let dir = std::env::temp_dir().join(format!("wz-l1-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            for (rel, bytes) in [
                ("src/lib.rs", &b"pub fn x() {}\n"[..]),
                ("deps/libdep-1.rlib", b"dep v1"),
                ("link.def", b"EXPORTS x\n"),
                ("native/libn.a", b"!<arch>\nv1"),
                ("build/x-1/out/gen.rs", b"pub const G: u8 = 1;\n"),
                ("build/x-1/output", b"cargo:rustc-cfg=gen\n"),
            ] {
                let path = dir.join(rel);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, bytes).unwrap();
            }
            let words = "--crate-name x --edition=2021 src/lib.rs --crate-type lib --emit=dep-info,metadata,link \
                         -C link-arg=link.def --out-dir out --extern dep=deps/libdep-1.rlib -L native=native -L dependency=deps";
            let out_dir = dir.join("build/x-1/out").to_string_lossy().into_owned();
            UnitBench {
                dir,
                words: words.split(' ').map(str::to_string).collect(),
                env: vec![
                    ("CARGO_PKG_VERSION".into(), "1.0.0".into()),
                    ("OUT_DIR".into(), out_dir),
                    ("PATH".into(), "/bin".into()),
                ],
                rustc_id: "rustc-1".into(),
                engine: crate::keys::LLVM_ENGINE.into(),
                dress: Default::default(),
            }
        }

        fn job_parts(&self) -> (Handoff, RustcLine, ConductorEnv) {
            let handoff = read_handoff(&ConductorEnv::seeded_with([("__WHIZZLER_GEN_ENGINE".into(), "llvm".into())])).unwrap();
            let line = read_rustc_line(self.words.clone()).unwrap();
            let env = ConductorEnv::seeded_with(self.env.iter().map(|(k, v)| (k.into(), v.into())));
            (handoff, line, env)
        }

        fn with_job<T>(&self, f: impl FnOnce(&UnitJob<'_>) -> T) -> T {
            let (handoff, line, env) = self.job_parts();
            let programs = [PathBuf::from("/nonexistent-wz/rustc")];
            let job = UnitJob {
                handoff: &handoff,
                line: &line,
                programs: &programs,
                cwd: self.dir.clone(),
                base_env: &env,
                dress: self.dress.clone(),
                relocation: Default::default(),
                krate: "x".into(),
                engine: self.engine.clone(),
                rustc_id: self.rustc_id.clone(),
                target: "aarch64-apple-darwin".into(),
                plugin_unit: false,
            };
            f(&job)
        }

        fn key(&self) -> Result<String, String> {
            self.with_job(|job| key_unit(job).map(|k| k.primary.as_str().to_string()))
        }

        fn set_env(&mut self, name: &str, value: &str) {
            self.env.retain(|(k, _)| k != name);
            self.env.push((name.into(), value.into()));
        }

        fn write(&self, rel: &str, bytes: &[u8]) {
            std::fs::write(self.dir.join(rel), bytes).unwrap();
        }
    }

    type Change = Box<dyn Fn(&mut UnitBench)>;

    impl Drop for UnitBench {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    use crate::envplan::child::ConductorEnv;
    use crate::rustcwrap::invocation::{read_rustc_line, RustcLine};
    use crate::rustcwrap::route::{read_handoff, Handoff};

    #[test]
    fn level_one_key_is_stable_and_follows_each_row_of_the_table() {
        // Every case rebuilds the same fixture at the same path, so only the change differs.
        let key_after = |change: &dyn Fn(&mut UnitBench)| {
            let mut bench = UnitBench::new("rows");
            change(&mut bench);
            bench.key().unwrap()
        };
        let base = key_after(&|_| {});
        assert_eq!(key_after(&|_| {}), base, "stable");

        // Each row of §3.9.1 that must move the key.
        let moves: Vec<(&str, Change)> = vec![
            ("rustc identity", Box::new(|b| b.rustc_id = "rustc-2".into())),
            ("backend ID", Box::new(|b| b.engine = "whizzler:aa".into())),
            ("hashed argument", Box::new(|b| b.words.extend(["-C".into(), "opt-level=3".into()]))),
            ("argument order", Box::new(|b| b.words.swap(1, 3))),
            ("file operand content", Box::new(|b| b.write("link.def", b"EXPORTS y\n"))),
            ("injected flag", Box::new(|b| b.dress.keyed_flags.push("-Cforce-frame-pointers=yes".into()))),
            ("policy tag", Box::new(|b| b.dress.tags.push("relocated"))),
            ("extern content", Box::new(|b| b.write("deps/libdep-1.rlib", b"dep v2"))),
            ("native archive", Box::new(|b| b.write("native/libn.a", b"!<arch>\nv2"))),
            ("tracked env", Box::new(|b| b.set_env("CARGO_PKG_VERSION", "1.0.1"))),
            ("codegen knob", Box::new(|b| b.set_env("WHIZZLER_LTO", "1"))),
            ("OUT_DIR tree", Box::new(|b| b.write("build/x-1/out/gen.rs", b"pub const G: u8 = 2;\n"))),
            ("build-script directives", Box::new(|b| b.write("build/x-1/output", b"cargo:rustc-cfg=other\n"))),
        ];
        for (row, change) in &moves {
            assert_ne!(key_after(change.as_ref()), base, "{row} must change the key");
        }

        // Inputs that must not move it.
        let holds: Vec<(&str, Change)> = vec![
            ("-Zthreads", Box::new(|b| b.words.push("-Zthreads=8".into()))),
            ("PATH", Box::new(|b| b.set_env("PATH", "/usr/bin"))),
            ("untracked env", Box::new(|b| b.set_env("HOME", "/elsewhere"))),
            ("driver-only knob", Box::new(|b| b.set_env("WHIZZLER_POOL_OFF", "1"))),
            ("diagnostic knob", Box::new(|b| b.set_env("WHIZZLER_EXPLAIN", "1"))),
            ("unrelated file in mixed -L dir", Box::new(|b| b.write("native/notes.txt", b"hello"))),
        ];
        for (row, change) in &holds {
            assert_eq!(key_after(change.as_ref()), base, "{row} must not change the key");
        }
        // The working directory is keyed (paths are embedded) when not relocated.
        let elsewhere = UnitBench::new("rows-elsewhere");
        assert_ne!(elsewhere.key().unwrap(), base, "cwd must change the key");
    }

    #[test]
    fn uncacheable_units_have_no_key() {
        let cases: Vec<(&str, Change)> = vec![
            ("no dep-info", Box::new(|b| b.words.iter_mut().for_each(|w| {
                if w.starts_with("--emit") {
                    *w = "--emit=metadata,link".into();
                }
            }))),
            ("explicit -o", Box::new(|b| b.words.extend(["-o".into(), "out/x.rlib".into()]))),
            ("unregistered knob", Box::new(|b| b.set_env("WHIZZLER_NO_SUCH_KNOB", "1"))),
        ];
        for (why, change) in &cases {
            let mut bench = UnitBench::new("uncacheable");
            change(&mut bench);
            assert!(bench.key().is_err(), "{why} must make the unit uncacheable");
        }
    }

    #[test]
    fn level_two_key_follows_input_content_and_env_deps() {
        let bench = UnitBench::new("l2");
        let depinfo = |value: &str| format!("out/x.d: src/lib.rs\n\nsrc/lib.rs:\n\n# env-dep:GATE_FLAVOUR={value}\n");
        let key_of = |text: &str| bench.with_job(|job| gather_variant(job, text, None).unwrap().key());
        let base = key_of(&depinfo("a"));
        assert_eq!(key_of(&depinfo("a")), base);
        assert_ne!(key_of(&depinfo("b")), base, "env-dep value");
        assert_ne!(key_of("out/x.d: src/lib.rs\n\nsrc/lib.rs:\n"), base, "env-dep unset");
        bench.write("src/lib.rs", b"pub fn y() {}\n");
        assert_ne!(key_of(&depinfo("a")), base, "source content");
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn digest_file_memoized_persists_in_session_dir_and_invalidates_on_change() {
        let base = crate::chores::burrow::scratch_den("digest-memo");
        let memo_dir = base.join("memos/sha256");
        std::fs::create_dir_all(&memo_dir).unwrap();
        let small = base.join("small.rs");
        std::fs::write(&small, vec![b's'; 16 * 1024]).unwrap();
        let (small_sha, small_len) =
            digest_file_memoized_in(&small, Some(&memo_dir), SESSION_DIGEST_MEMO_MIN_BYTES).unwrap();
        assert_eq!(small_len, 16 * 1024);
        assert_eq!(small_sha, digest_file(&small).unwrap().0);
        let small_stamp = InodeStamp::at(&small).unwrap();
        assert_eq!(
            read_session_memo(&memo_dir, small_stamp),
            None,
            "files below SESSION_DIGEST_MEMO_MIN_BYTES must skip on-disk session memo files"
        );

        let big = base.join("libhuge.a");
        std::fs::write(&big, vec![b'H'; SESSION_DIGEST_MEMO_MIN_BYTES as usize]).unwrap();
        let (big_sha, big_len) =
            digest_file_memoized_in(&big, Some(&memo_dir), SESSION_DIGEST_MEMO_MIN_BYTES).unwrap();
        assert_eq!(big_len, SESSION_DIGEST_MEMO_MIN_BYTES);
        assert_eq!(big_sha, digest_file(&big).unwrap().0);
        let big_stamp = InodeStamp::at(&big).unwrap();
        assert_eq!(
            read_session_memo(&memo_dir, big_stamp),
            Some(big_sha),
            "files at or above SESSION_DIGEST_MEMO_MIN_BYTES must persist session memo files"
        );

        let file = base.join("libbig.a");
        let v1 = vec![b'A'; 1024];
        std::fs::write(&file, &v1).unwrap();

        let (sha1, len1) = digest_file_memoized_in(&file, Some(&memo_dir), 0).unwrap();
        assert_eq!(len1, 1024);
        assert_eq!(sha1, digest_file(&file).unwrap().0);

        // Clear process-local map to verify the on-disk session memo is hit.
        let stamp = InodeStamp::at(&file).unwrap();
        process_digest_memo().lock().unwrap().remove(&stamp);
        assert_eq!(read_session_memo(&memo_dir, stamp), Some(sha1));
        let (sha1_again, _) = digest_file_memoized_in(&file, Some(&memo_dir), 0).unwrap();
        assert_eq!(sha1_again, sha1);

        // Modifying the file changes its stamp and invalidates both caches.
        std::thread::sleep(Duration::from_millis(15));
        let v2 = vec![b'B'; 2048];
        std::fs::write(&file, &v2).unwrap();
        let (sha2, len2) = digest_file_memoized_in(&file, Some(&memo_dir), 0).unwrap();
        assert_eq!(len2, 2048);
        assert_ne!(sha2, sha1);
        assert_eq!(sha2, digest_file(&file).unwrap().0);

        // A symlink to an already-memoized file must NEVER bypass `digest_file`'s O_NOFOLLOW rejection.
        #[cfg(unix)]
        {
            let link = base.join("link-to-libbig.a");
            std::os::unix::fs::symlink(&file, &link).unwrap();
            assert!(
                digest_file_memoized_in(&link, Some(&memo_dir), 0).is_err(),
                "symlinks must fall through to digest_file and be rejected even when target is memoized"
            );
        }

        // Process-only memo skips on-disk `.sha` writes even for large freshly produced outputs.
        let fresh_out = base.join("fresh-lib.rlib");
        std::fs::write(&fresh_out, vec![b'F'; SESSION_DIGEST_MEMO_MIN_BYTES as usize]).unwrap();
        let fresh_stamp = InodeStamp::at(&fresh_out).unwrap();
        let (fresh_sha, fresh_len) = digest_file_process_memoized(&fresh_out).unwrap();
        assert_eq!(fresh_len, SESSION_DIGEST_MEMO_MIN_BYTES);
        assert_eq!(fresh_sha, digest_file(&fresh_out).unwrap().0);
        assert_eq!(read_session_memo(&memo_dir, fresh_stamp), None);
        assert!(!memo_dir.join(format!("{:x}-{:x}.sha", fresh_stamp.dev, fresh_stamp.ino)).exists());
        assert_eq!(
            process_digest_memo().lock().unwrap().get(&fresh_stamp).copied(),
            Some(fresh_sha)
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn rmeta_extern_key_is_invariant_to_pipelined_wzid_availability() {
        let mut bench = UnitBench::new("rmeta-pipeline-key");
        bench.write("deps/libdep-1.rmeta", b"stable metadata payload");
        let rmeta = bench.dir.join("deps/libdep-1.rmeta");
        for w in &mut bench.words {
            if *w == "dep=deps/libdep-1.rlib" {
                *w = format!("dep={}", rmeta.display());
            }
        }

        // Pipelined cold build: upstream `.rmeta` exists, `.rmeta.wzid` not yet written.
        let key_before = bench.with_job(key_unit).unwrap();
        assert!(key_before.complete, "`.rmeta` content SHA must keep unit complete");

        // Warm depot hit: `.rmeta.wzid` now carries both SHA and unit ID.
        let (sha, _) = digest_file(&rmeta).unwrap();
        let unit = whizzler_depot::hash_of_bytes(b"upstream-unit-id");
        crate::rustcwrap::wzid::write_wzid(&rmeta, &sha, Some(&unit), true);
        let key_after = bench.with_job(key_unit).unwrap();
        assert_eq!(key_before.primary, key_after.primary, "writing `.rmeta.wzid` must not shift depot key");
        assert!(key_after.complete);

        // Changing `.rmeta` bytes must invalidate the key even if `.wzid` is refreshed.
        std::thread::sleep(Duration::from_millis(15));
        bench.write("deps/libdep-1.rmeta", b"changed metadata payload");
        let (sha2, _) = digest_file(&rmeta).unwrap();
        crate::rustcwrap::wzid::write_wzid(&rmeta, &sha2, Some(&unit), true);
        let key_changed = bench.with_job(key_unit).unwrap();
        assert_ne!(key_after.primary, key_changed.primary, "modified `.rmeta` bytes must change depot key");
    }

    #[test]
    fn transitive_link_unit_invalidates_when_upstream_unit_changes_with_same_rmeta() {
        // B (non-linking rlib) depends on A via `.rmeta`.
        let mut bench_b = UnitBench::new("transitive-b");
        bench_b.write("deps/liba-1.rmeta", b"identical metadata bytes");
        let a_rmeta = bench_b.dir.join("deps/liba-1.rmeta");
        for w in &mut bench_b.words {
            if *w == "dep=deps/libdep-1.rlib" {
                *w = format!("a={}", a_rmeta.display());
            }
        }
        let variant = whizzler_depot::hash_of_bytes(b"variant-b");

        // Without A.rmeta.wzid, B is still cacheable for itself, but link identity fails closed.
        let key_b0 = bench_b.with_job(key_unit).unwrap();
        let (unit_b0, complete_b0) = bench_b.with_job(|job| resolve_link_unit(job, &key_b0, &variant));
        assert_eq!((unit_b0, complete_b0), (None, false));

        // With an incomplete A.rmeta.wzid, B's link identity still fails closed.
        let (a_sha, _) = digest_file(&a_rmeta).unwrap();
        let unit_a1 = whizzler_depot::hash_of_bytes(b"unit-a-whizzler");
        crate::rustcwrap::wzid::write_wzid(&a_rmeta, &a_sha, Some(&unit_a1), false);
        assert_eq!(bench_b.with_job(|job| resolve_link_unit(job, &key_b0, &variant)), (None, false));

        // With complete unit_a1, B resolves a complete link unit_b1.
        crate::rustcwrap::wzid::write_wzid(&a_rmeta, &a_sha, Some(&unit_a1), true);
        let key_b1 = bench_b.with_job(key_unit).unwrap();
        assert_eq!(key_b0.primary, key_b1.primary);
        let (unit_b1, complete_b1) = bench_b.with_job(|job| resolve_link_unit(job, &key_b1, &variant));
        let unit_b1 = unit_b1.expect("complete upstream unit must yield link unit");
        assert!(complete_b1);

        // Upstream A changes link-time unit (e.g. LLVM fallback / changed native .a) while
        // A.rmeta bytes stay identical: B still hits depot, but B's link unit changes.
        let unit_a2 = whizzler_depot::hash_of_bytes(b"unit-a-llvm-fallback");
        crate::rustcwrap::wzid::write_wzid(&a_rmeta, &a_sha, Some(&unit_a2), true);
        let key_b2 = bench_b.with_job(key_unit).unwrap();
        assert_eq!(key_b1.primary, key_b2.primary, "B itself still hits depot when A.rmeta is unchanged");
        let (unit_b2, complete_b2) = bench_b.with_job(|job| resolve_link_unit(job, &key_b2, &variant));
        let unit_b2 = unit_b2.expect("updated upstream unit must yield updated link unit");
        assert!(complete_b2);
        assert_ne!(unit_b1, unit_b2, "B's transitive link unit must change when A's unit changes");

        // Downstream linking crate C depends on B via `.rlib`: its key changes on unit_b1 -> unit_b2
        // and fails closed when B has an incomplete wzid.
        let mut bench_c = UnitBench::new("transitive-c");
        bench_c.write("deps/libb-1.rlib", b"rlib bytes");
        let b_rlib = bench_c.dir.join("deps/libb-1.rlib");
        for w in &mut bench_c.words {
            if *w == "lib" {
                *w = "bin".into();
            } else if *w == "dep=deps/libdep-1.rlib" {
                *w = format!("b={}", b_rlib.display());
            }
        }
        let (b_sha, _) = digest_file(&b_rlib).unwrap();
        crate::rustcwrap::wzid::write_wzid(&b_rlib, &b_sha, Some(&unit_b1), true);
        let key_c1 = bench_c.with_job(key_unit).unwrap();
        crate::rustcwrap::wzid::write_wzid(&b_rlib, &b_sha, Some(&unit_b2), true);
        let key_c2 = bench_c.with_job(key_unit).unwrap();
        assert_ne!(key_c1.primary, key_c2.primary, "linking crate C must invalidate when transitive A changed");

        crate::rustcwrap::wzid::write_wzid(&b_rlib, &b_sha, Some(&unit_b2), false);
        assert!(bench_c.with_job(key_unit).is_err(), "linking crate C must reject incomplete dependency wzid");
    }

    #[test]
    fn extern_unit_key_binds_artifact_sha_to_prevent_svh_mismatch() {
        // 1. Non-linking library depending on a proc-macro `.dylib` (e.g. `zerofrom` -> `zerofrom_derive`):
        //    same logical `unit` ID but different `.dylib` bytes/SVH (e.g. pool vs direct compile)
        //    must produce distinct depot keys while preserving `complete == true`.
        let mut bench_lib = UnitBench::new("dylib-svh-bind");
        bench_lib.write("deps/libpm-1.dylib", b"proc-macro payload svh-pool");
        let pm_dylib = bench_lib.dir.join("deps/libpm-1.dylib");
        for w in &mut bench_lib.words {
            if *w == "dep=deps/libdep-1.rlib" {
                *w = format!("pm={}", pm_dylib.display());
            }
        }
        let shared_unit = whizzler_depot::hash_of_bytes(b"same-proc-macro-unit");
        let (sha_pool, _) = digest_file(&pm_dylib).unwrap();
        crate::rustcwrap::wzid::write_wzid(&pm_dylib, &sha_pool, Some(&shared_unit), true);
        let key_pool = bench_lib.with_job(key_unit).unwrap();
        assert!(key_pool.complete);

        // Same bytes + same unit must produce the exact same key (depot hit preserved).
        assert_eq!(bench_lib.with_job(key_unit).unwrap().primary, key_pool.primary);

        // Different bytes/SVH with the SAME `unit` ID must NOT collide in the shared depot.
        std::thread::sleep(Duration::from_millis(15));
        bench_lib.write("deps/libpm-1.dylib", b"proc-macro payload svh-direct");
        let (sha_direct, _) = digest_file(&pm_dylib).unwrap();
        crate::rustcwrap::wzid::write_wzid(&pm_dylib, &sha_direct, Some(&shared_unit), true);
        let key_direct = bench_lib.with_job(key_unit).unwrap();
        assert!(key_direct.complete);
        assert_ne!(
            key_pool.primary, key_direct.primary,
            "proc-macro `.dylib` SVH/SHA change must invalidate dependent depot key even when unit ID matches"
        );

        // 2. Linking crate depending on an `.rlib`: same `unit` ID with different `.rlib` bytes/SVH
        //    must also produce distinct depot keys.
        let mut bench_bin = UnitBench::new("rlib-svh-bind");
        for w in &mut bench_bin.words {
            if *w == "lib" {
                *w = "bin".into();
            }
        }
        let dep_rlib = bench_bin.dir.join("deps/libdep-1.rlib");
        let (rsha1, _) = digest_file(&dep_rlib).unwrap();
        crate::rustcwrap::wzid::write_wzid(&dep_rlib, &rsha1, Some(&shared_unit), true);
        let bkey1 = bench_bin.with_job(key_unit).unwrap();
        assert!(bkey1.complete);

        std::thread::sleep(Duration::from_millis(15));
        bench_bin.write("deps/libdep-1.rlib", b"rlib bytes with different svh");
        let (rsha2, _) = digest_file(&dep_rlib).unwrap();
        crate::rustcwrap::wzid::write_wzid(&dep_rlib, &rsha2, Some(&shared_unit), true);
        let bkey2 = bench_bin.with_job(key_unit).unwrap();
        assert!(bkey2.complete);
        assert_ne!(
            bkey1.primary, bkey2.primary,
            "linking crate `.rlib` SVH/SHA change must invalidate depot key even when unit ID matches"
        );
    }

    #[test]
    fn reap_outputs_fast_path_for_rlib_and_fallback_for_linked_dirs() {
        let mut bench = UnitBench::new("reap-fast");
        let out_dir = bench.dir.join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let started = SystemTime::now();
        bench.write("out/libx-1a.rlib", b"rlib");
        bench.write("out/libx-1a.rmeta", b"rmeta");
        bench.write("out/x-1a.d", b"depinfo");
        bench.write("out/libother-9z.rlib", b"unrelated");

        // Replace out-dir with absolute path and add -C extra-filename=-1a.
        for w in &mut bench.words {
            if *w == "out" {
                *w = out_dir.display().to_string();
            }
        }
        bench.words.extend(["-C".into(), "extra-filename=-1a".into()]);
        let reaped = bench.with_job(|job| reap_outputs(job, started)).unwrap();
        assert_eq!(reaped, vec![out_dir.join("libx-1a.rlib"), out_dir.join("libx-1a.rmeta")]);

        // Missing expected rmeta falls back to read_dir and still returns the rlib.
        std::fs::remove_file(out_dir.join("libx-1a.rmeta")).unwrap();
        let reaped_fallback = bench.with_job(|job| reap_outputs(job, started)).unwrap();
        assert_eq!(reaped_fallback, vec![out_dir.join("libx-1a.rlib")]);

        // Linking bin/proc-macro target reaps `.dSYM` bundle files cleanly and still rejects unknown dirs.
        for w in &mut bench.words {
            if *w == "lib" {
                *w = "bin".into();
            }
        }
        bench.write("out/x-1a", b"bin");
        std::fs::create_dir_all(out_dir.join("x-1a.dSYM/Contents/Resources/DWARF")).unwrap();
        bench.write("out/x-1a.dSYM/Contents/Info.plist", b"<plist/>");
        bench.write("out/x-1a.dSYM/Contents/Resources/DWARF/x-1a", b"dwarf");
        let reaped_dsym = bench.with_job(|job| reap_outputs(job, started)).unwrap();
        assert!(reaped_dsym.contains(&out_dir.join("x-1a")));
        assert!(reaped_dsym.contains(&out_dir.join("x-1a.dSYM/Contents/Info.plist")));
        assert!(reaped_dsym.contains(&out_dir.join("x-1a.dSYM/Contents/Resources/DWARF/x-1a")));
        std::fs::create_dir_all(out_dir.join("x-1a.unknown-dir")).unwrap();
        assert!(bench.with_job(|job| reap_outputs(job, started)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn restore_hit_breaks_stale_hardlink_when_older_than_extern() {
        use std::os::unix::fs::PermissionsExt;

        let base = crate::chores::burrow::scratch_den("restore-stale-hardlink");
        let depot_root = base.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::at(depot_root);
        let wt0 = base.join("wt0");
        let wt1 = base.join("wt1");
        std::fs::create_dir_all(wt0.join("deps")).unwrap();
        std::fs::create_dir_all(wt1.join("deps")).unwrap();

        // Store an executable proc-macro dylib in the depot (macOS hard-links `.dylib`s as 0o555).
        let src_dylib = wt0.join("deps/libserde_derive-1.dylib");
        std::fs::write(&src_dylib, b"fake mach-o proc-macro dylib").unwrap();
        std::fs::set_permissions(&src_dylib, std::fs::Permissions::from_mode(0o755)).unwrap();
        let receipt = depot.put_file_digest(&src_dylib).unwrap();

        // Age the stored bare blob and wt0's inode so it is older than wt1's fresh `libsyn`.
        let old_time = SystemTime::now() - Duration::from_secs(120);
        let bare = depot.bare_path(&receipt.key);
        assert!(bare.is_file(), "expected bare depot blob at {}", bare.display());
        touch_mtime_preserving_mode(&bare, old_time).unwrap();
        let bare_mtime_before = std::fs::metadata(&bare).unwrap().modified().unwrap();

        let primary = whizzler_depot::hash_of_bytes(b"serde-derive-key");
        let variant = whizzler_depot::hash_of_bytes(b"serde-derive-var");
        let record = UnitRecord {
            label: "serde_derive".into(),
            created_secs: whizzler_depot::unix_now(),
            compile_ms: 10,
            inputs: Vec::new(),
            env: Vec::new(),
            outputs: vec![UnitOutput {
                rel_path: "libserde_derive-1.dylib".into(),
                key: receipt.key,
                size: receipt.size,
                executable: true,
            }],
            depinfo: None,
            stderr: whizzler_depot::Payload::Empty,
            stdout: whizzler_depot::Payload::Empty,
        };
        depot.write_unit_unsynced(&primary, &variant, &record).unwrap();
        let found = depot.scan_units(&primary).next().expect("stored unit");

        // Create a fresh extern dependency (`libsyn`) in wt1 with mtime = NOW.
        let syn_rlib = wt1.join("deps/libsyn-1.rlib");
        std::fs::write(&syn_rlib, b"fresh syn rlib").unwrap();
        let extern_mtime = std::fs::metadata(&syn_rlib).unwrap().modified().unwrap();

        let out_dir = wt1.join("deps");
        let handoff = read_handoff(&ConductorEnv::seeded_with([("__WHIZZLER_GEN_ENGINE".into(), "llvm".into())])).unwrap();
        let words = vec![
            "--crate-name".into(),
            "serde_derive".into(),
            "src/lib.rs".into(),
            "--crate-type".into(),
            "proc-macro".into(),
            "--out-dir".into(),
            out_dir.to_string_lossy().into_owned(),
            "--extern".into(),
            format!("syn={}", syn_rlib.display()),
        ];
        let line = read_rustc_line(words).unwrap();
        let env = ConductorEnv::default();
        let programs = [PathBuf::from("/nonexistent-wz/rustc")];
        let job = UnitJob {
            handoff: &handoff,
            line: &line,
            programs: &programs,
            cwd: wt1.clone(),
            base_env: &env,
            dress: Default::default(),
            relocation: Default::default(),
            krate: "serde_derive".into(),
            engine: crate::keys::LLVM_ENGINE.into(),
            rustc_id: "r1".into(),
            target: "aarch64-apple-darwin".into(),
            plugin_unit: false,
        };

        let restored = restore_hit(&depot, &found, &job).unwrap();
        assert_eq!(restored.outputs.len(), 1);
        let placed_path = &restored.outputs[0].0;
        let placed_meta = std::fs::metadata(placed_path).unwrap();
        let placed_mtime = placed_meta.modified().unwrap();
        assert!(
            placed_mtime >= extern_mtime,
            "restored dylib mtime ({placed_mtime:?}) must be >= extern mtime ({extern_mtime:?})"
        );
        assert!(
            !whizzler_depot::same_file_identity(placed_path, &bare),
            "stale hard-linked output must get an independent inode"
        );
        assert_ne!(placed_meta.permissions().mode() & 0o111, 0, "executable bit must be preserved");
        assert_eq!(
            std::fs::metadata(&bare).unwrap().modified().unwrap(),
            bare_mtime_before,
            "depot blob mtime must remain untouched"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn shelve_unit_gates_thread_scope_on_output_bytes_threshold() {
        assert!(!should_parallel_shelve(0, 0));
        assert!(!should_parallel_shelve(1, SHELVE_PARALLEL_MIN_BYTES * 4));
        assert!(!should_parallel_shelve(2, 0));
        assert!(!should_parallel_shelve(2, SHELVE_PARALLEL_MIN_BYTES - 1));
        assert!(should_parallel_shelve(2, SHELVE_PARALLEL_MIN_BYTES));
        assert!(should_parallel_shelve(3, SHELVE_PARALLEL_MIN_BYTES + 1));

        // End-to-end shelve_unit works identically on both sides of the 512 KiB threshold.
        for (tag, payload_len) in [("small-seq", 2 * 1024usize), ("large-par", 300 * 1024usize)] {
            let base = crate::chores::burrow::scratch_den(&format!("shelve-thresh-{tag}"));
            let depot_root = base.join("depot");
            whizzler_depot::claim_root_dir(&depot_root).unwrap();
            let depot = Depot::at(depot_root);
            let out_dir = base.join("out");
            std::fs::create_dir_all(&out_dir).unwrap();
            let rlib = out_dir.join("libdemo-1.rlib");
            let rmeta = out_dir.join("libdemo-1.rmeta");
            let depinfo = out_dir.join("demo-1.d");
            std::fs::write(&rlib, vec![b'R'; payload_len]).unwrap();
            std::fs::write(&rmeta, vec![b'M'; payload_len]).unwrap();
            let depinfo_text = format!("{}: src/lib.rs\n", depinfo.display());
            std::fs::write(&depinfo, &depinfo_text).unwrap();

            let handoff = read_handoff(&ConductorEnv::seeded_with([("__WHIZZLER_GEN_ENGINE".into(), "llvm".into())])).unwrap();
            let words = vec![
                "--crate-name".into(),
                "demo".into(),
                "src/lib.rs".into(),
                "--crate-type".into(),
                "lib".into(),
                "--emit=dep-info,metadata,link".into(),
                "--out-dir".into(),
                out_dir.to_string_lossy().into_owned(),
            ];
            let line = read_rustc_line(words).unwrap();
            let env = ConductorEnv::default();
            let programs = [PathBuf::from("/nonexistent-wz/rustc")];
            let job = UnitJob {
                handoff: &handoff,
                line: &line,
                programs: &programs,
                cwd: base.clone(),
                base_env: &env,
                dress: Default::default(),
                relocation: Default::default(),
                krate: "demo".into(),
                engine: crate::keys::LLVM_ENGINE.into(),
                rustc_id: "r1".into(),
                target: "aarch64-apple-darwin".into(),
                plugin_unit: false,
            };
            let key = UnitKey { primary: whizzler_depot::hash_of_bytes(tag.as_bytes()), complete: true };
            let variant = VariantFacts { inputs: Vec::new(), env: Vec::new(), settled: true };
            let outputs = vec![rlib.clone(), rmeta.clone()];
            let harvest = Harvest {
                key: &key,
                variant: &variant,
                depinfo_path: &depinfo,
                depinfo_text: &depinfo_text,
                stderr: b"",
                stdout: b"",
                outputs: &outputs,
                compile_ms: 5,
            };
            let shelved = shelve_unit(&depot, &job, &harvest).unwrap().expect("unit stored");
            assert_eq!(shelved.bytes, (payload_len * 2) as u64);
            assert_eq!(shelved.identities.len(), 2);
            assert_eq!(shelved.identities[0], (rlib.clone(), digest_file(&rlib).unwrap().0));
            assert_eq!(shelved.identities[1], (rmeta.clone(), digest_file(&rmeta).unwrap().0));
            let _ = std::fs::remove_dir_all(&base);
        }
    }
}
