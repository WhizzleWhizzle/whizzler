//! The depot route (§2.4 step 6, §3.9.1): the level-1 key, lookup with level-2 checks,
//! restore, and storing a fresh compile. Every failure here means "compile normally".

use std::collections::HashMap;
use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use wz_runtime::conductor::env_registry::{class_of, EnvClass};
use whizzler_depot::{digest_file, Depot, Duplication, FoundUnit, HexKey, InodeStamp, UnitRecord};

use crate::envplan::names;
use crate::keys::flagfiles::{files_in_value, option_value, takes_value};
use crate::keys::{unit_ident, variant_key, write_keylog, Keyer, UNIT_TAG};
use crate::rustcwrap::depinfo::{escape_env_value, read_depinfo, TEMPLATE_MARK};
use crate::rustcwrap::wzid::{artifact_identity, read_wzid, PendingLinkUnit, WzidStamp};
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

/// Seeds the process-local `(InodeStamp -> HexKey)` digest memo with settled file digests
/// already computed by an earlier foreground step (such as `seal_captured_noop`) so
/// subsequent post-build indexers (`hotedit`, `mtime_guard`) avoid re-hashing the same files.
pub(crate) fn seed_process_digest_memo(entries: &[(InodeStamp, HexKey)]) {
    if entries.is_empty() {
        return;
    }
    let mut memo = process_digest_memo().lock().unwrap_or_else(|p| p.into_inner());
    for &(stamp, sha) in entries {
        if stamp.ino == 0 {
            continue;
        }
        #[cfg(windows)]
        if !digest_stamp_settled(stamp) {
            continue;
        }
        memo.insert(stamp, sha);
    }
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
    // NTFS can give two writes in one clock tick identical write and change
    // times. Do not read or publish a digest until that tick has elapsed.
    #[cfg(windows)]
    if !digest_stamp_settled(stamp) {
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

#[cfg(windows)]
fn digest_stamp_settled(stamp: DigestStamp) -> bool {
    let Ok(now) = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH) else { return false };
    let latest = stamp.mtime_ns.max(stamp.ctime_ns);
    latest > 0 && now.as_nanos() as i128 - latest > 20_000_000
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

pub(super) fn is_rlib_or_rmeta(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("rmeta") || e.eq_ignore_ascii_case("rlib"))
}

/// Resolves an `--extern` artifact's identity. For an `.rlib` whose valid `.wzid` came
/// from async shelving without `iface`, inherits `iface` from the sibling `.rmeta.wzid`
/// only when both `.wzid` stamps match disk and share the exact same complete `unit` ID.
/// When Cargo pipelining recorded a deferred `pending` link-unit recipe because an
/// upstream `.rmeta` finished later, resolves it recursively once all upstream IDs complete.
pub(super) fn extern_record(abs: &Path, probe_rmeta_iface: bool) -> Option<WzidStamp> {
    extern_record_depth(abs, probe_rmeta_iface, 0)
}

fn extern_record_depth(abs: &Path, probe_rmeta_iface: bool, depth: usize) -> Option<WzidStamp> {
    let mut id = read_wzid(abs)?;
    if !id.complete
        && depth < 32
        && let Some(pending) = id.pending.clone()
    {
        let mut dep_units = Vec::with_capacity(pending.deps.len());
        let mut all_complete = true;
        for (name, leaf, dep_path) in &pending.deps {
            let Some(dep_id) = extern_record_depth(dep_path, pending.probe_rmeta_iface, depth + 1) else {
                all_complete = false;
                break;
            };
            if !dep_id.complete {
                all_complete = false;
                break;
            }
            let Some(dep_unit) = dep_id.unit else {
                all_complete = false;
                break;
            };
            dep_units.push((
                name.as_str(),
                leaf.as_str(),
                dep_unit,
                dep_id.iface.is_some().then_some(dep_id.sha),
            ));
        }
        if all_complete {
            id.unit = Some(finish_link_unit(&pending.base, &dep_units));
            id.complete = true;
            id.pending = None;
        }
    }
    if probe_rmeta_iface
        && id.iface.is_none()
        && id.complete
        && let Some(unit) = id.unit
        && abs.extension().is_some_and(|e| e.eq_ignore_ascii_case("rlib"))
    {
        let sibling_rmeta = abs.with_extension("rmeta");
        if let Some(rmeta_id) = extern_record_depth(&sibling_rmeta, true, depth + 1)
            && rmeta_id.complete
            && rmeta_id.unit == Some(unit)
            && rmeta_id.iface.is_some()
        {
            id.iface = rmeta_id.iface;
        }
    }
    Some(id)
}

fn dev_cutoff_unit_shape(job: &UnitJob<'_>) -> bool {
    let line = job.line;
    if line.links_artifact()
        || !line.only_rlib()
        || line.test_harness
        || line.makes_macro_lib()
        || line.is_setup_script()
        || crate::rustcwrap::backend_choice::host_side(job.handoff, line)
    {
        return false;
    }
    if line.opt_level().is_some_and(|o| o != "0")
        || job.base_env.text("WHIZZLER_OPT_LEVEL").is_some_and(|v| !matches!(v.trim(), "" | "0"))
        || line.wants_whole_lto()
        || job.handoff.lto_auto
        || crate::frontdesk::plan::user_lto_is_active(job.base_env.text(names::LTO))
    {
        return false;
    }
    // Debug `-O0` units are hard-excluded from `WHIZZLER_PGO` (`resolve_unit_pgo` stays `Off`),
    // so only explicit rustc `-C profile-*` flags disable early-cutoff keying.
    !(line.has_knob("prefer-dynamic")
        || job.dress.flags.iter().any(|f| f == "-Cprefer-dynamic")
        || line.has_knob("profile-generate")
        || line.has_knob("profile-use")
        || line.has_knob("profile-sample-use")
        || line.has_unstable("metadata-crate-hash")
        || line.has_unstable("always-encode-mir")
        || line.has_unstable("hint-mostly-unused"))
}

/// True when a non-linking dev `-O0` library unit is eligible for `extern-iface` keying.
pub fn dev_cutoff_keying_eligible(job: &UnitJob<'_>) -> bool {
    job.handoff.dev_early_cutoff
        && job.base_env.text(names::DEV_EARLY_CUTOFF).is_none_or(wz_runtime::keyword_flag_default_on)
        && dev_cutoff_unit_shape(job)
}

/// True when a warm `-O0` non-linking dev library crate carrying `-C incremental=...` should
/// promote from `UnitRoute::Direct` to `UnitRoute::Depot`. One validated interface
/// suffices. Avoid hashing unrelated archives just to decide whether to look up.
pub fn can_promote_incremental_to_depot(job: &UnitJob<'_>) -> bool {
    if !job.line.incremental()
        || !dev_cutoff_keying_eligible(job)
        || job.line.has_response_file
        || job.line.words.iter().any(|w| w.starts_with('@'))
    {
        return false;
    }
    job.line.externs.iter().any(|(_, path)| {
        path.as_deref().is_some_and(|p| {
            is_rlib_or_rmeta(p) && extern_record(&job.cwd.join(p), true).is_some_and(|id| id.iface.is_some())
        })
    })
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
    let dev_cutoff = dev_cutoff_keying_eligible(job);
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
        if dev_cutoff {
            if word.starts_with("-Cincremental=") || word.starts_with("--codegen=incremental=") {
                prev_was_option = false;
                continue;
            }
            if matches!(word.as_str(), "-C" | "--codegen")
                && words.get(i).is_some_and(|n| n.starts_with("incremental="))
            {
                i += 1;
                prev_was_option = false;
                continue;
            }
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
        let leaf = abs.file_name().unwrap_or_default().to_string_lossy();
        keyer.field("extern-leaf", leaf.as_bytes());
        let id = extern_record(&abs, dev_cutoff)
            .or_else(|| artifact_identity(&abs))
            .ok_or_else(|| format!("cannot read dependency {}", abs.display()))?;
        let is_rmeta = abs.extension().is_some_and(|e| e.eq_ignore_ascii_case("rmeta"));
        if dev_cutoff && is_rlib_or_rmeta(&abs) && let Some(iface) = id.iface {
            keyer.field("extern-iface", iface.as_str());
        } else if dev_cutoff || (!linking && is_rmeta) {
            // A provisional ID, an absent ID and a complete ID must agree on the
            // fallback key. Resolve transitive units separately at publication.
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
                    | names::FAST_DEPS_SKIP
            ) {
                continue;
            }
            if name == names::DEV_EARLY_CUTOFF
                && (!dev_cutoff_unit_shape(job)
                    || value.to_str().is_some_and(wz_runtime::keyword_flag_default_on))
            {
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
        keyer.field("clippy-stamp", format!("{:?}", crate::rustcwrap::wzid::FileStamp::of_path(driver, &meta)));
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

fn is_relocated_env_dep(name: &str) -> bool {
    matches!(name, "OUT_DIR" | "CARGO_MANIFEST_DIR" | "CARGO_MANIFEST_PATH")
}

/// Digests a crate source input: `.rs` files belong to a single crate so they use
/// only the in-process RAM memo (avoiding wasted `<dev>-<ino>.sha` temp+rename
/// disk files on `RunDir/memos/sha256`), while non-`.rs` inputs keep the cross-process memo.
pub(crate) fn digest_source_input(path: &Path) -> std::io::Result<(HexKey, u64)> {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("rs")) {
        digest_file_process_memoized(path)
    } else {
        digest_file_memoized(path)
    }
}

/// Pre-templated dep-info inputs `(real_path, templated_path)` and env-deps.
pub(crate) type TemplatedDepInfo = (Vec<(PathBuf, String)>, Vec<(String, Option<String>)>);

/// Parses dep-info and templates input paths and env-deps without touching the filesystem.
/// Returns `((real_path, templated_path) list, templated env_deps)`.
pub(crate) fn template_depinfo_inputs_and_env(
    job: &UnitJob<'_>,
    depinfo: &str,
) -> Result<TemplatedDepInfo, String> {
    let t = &job.relocation.templates;
    let info = read_depinfo(depinfo);
    let env = info
        .env_deps
        .into_iter()
        .map(|(name, recorded)| {
            if job.relocation.relocated
                && is_relocated_env_dep(&name)
                && let Some(rec) = &recorded
                && let Some(raw) = job.base_env.get(&name).and_then(|v| v.to_str())
                && escape_env_value(raw) == *rec
            {
                (name, Some(escape_env_value(&t.apply(raw))))
            } else {
                (name, recorded)
            }
        })
        .collect();
    let mut inputs = Vec::with_capacity(info.inputs.len());
    for input in info.inputs {
        if input.contains(TEMPLATE_MARK) {
            return Err(format!("the input {input} cannot be templated"));
        }
        let real = job.cwd.join(&input);
        inputs.push((real, t.apply(&input)));
    }
    Ok((inputs, env))
}

/// Reads the inputs and env-deps of a compile from its (unmodified) dep-info.
pub fn gather_variant(job: &UnitJob<'_>, depinfo: &str, started: Option<SystemTime>) -> Result<VariantFacts, String> {
    let (raw_inputs, env) = template_depinfo_inputs_and_env(job, depinfo)?;
    let mut facts = VariantFacts { settled: true, env, ..VariantFacts::default() };
    for (path, templated) in raw_inputs {
        let meta = std::fs::metadata(&path).map_err(|_| format!("the input {} is missing", path.display()))?;
        if !meta.is_file() {
            return Err(format!("the input {} is not a file", path.display()));
        }
        if let Some(start) = started
            && !whizzler_depot::has_quiesced(&meta, start)
        {
            facts.settled = false;
        }
        let (sha, _) = digest_source_input(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        facts.inputs.push((templated, sha.as_str().to_string()));
    }
    Ok(facts)
}

/// True when a stored entry's inputs and environment match this machine now.
fn variant_matches(job: &UnitJob<'_>, record: &UnitRecord) -> bool {
    let t = &job.relocation.templates;
    for (path, sha) in &record.inputs {
        let real = job.cwd.join(t.expand(path));
        match digest_source_input(&real) {
            Ok((now, _)) if now.as_str() == sha => {}
            _ => return false,
        }
    }
    record.env.iter().all(|(name, recorded)| {
        let now = job.base_env.get(name).map(|v| {
            let text = v.to_string_lossy();
            if job.relocation.relocated && is_relocated_env_dep(name) {
                escape_env_value(&t.apply(&text))
            } else {
                escape_env_value(&text)
            }
        });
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
        Some((name, payload)) => Some((out_dir.join(name), t.expand_depinfo(&read_text(payload)?))),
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
        if !ours
            || name.ends_with(".d")
            || name.ends_with(".wzid")
            || crate::rustcwrap::wzid::is_iface_sidecar(Path::new(name))
            || name.contains(".whizzler-native")
            || name.ends_with(".whizzler-testgraph")
            || name.starts_with(".wz~")
        {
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

pub use crate::rustcwrap::staged_shelve::{
    can_async_shelve, can_async_shelve_deferred, shelve_owned_staged_unit, shelve_staged_unit, shelve_unit,
    try_async_shelve, try_async_shelve_deferred, DeferredVariant, Harvest, ShelvedUnit, StagedOutput, StagedUnit,
};

/// The unit ID recorded next to this unit's outputs.
pub fn unit_identity(key: &UnitKey, variant: &VariantFacts) -> HexKey {
    unit_ident(&key.primary, &variant.key())
}

fn finish_link_unit(base: &HexKey, dep_units: &[(&str, &str, HexKey, Option<HexKey>)]) -> HexKey {
    let mut keyer = Keyer::new("whizzler-link-unit-v1", false);
    keyer.field("base-unit", base.as_str());
    for &(name, leaf, unit, sha) in dep_units {
        keyer.field("extern", name);
        keyer.field("extern-leaf", leaf);
        keyer.field("extern-unit", unit.as_str());
        if let Some(sha) = sha {
            keyer.field("extern-sha", sha.as_str());
        }
    }
    keyer.finish().0
}

/// Collects the extern dependency triples `(name, leaf, abs_path)` needed to compute
/// transitive link units without performing any filesystem I/O.
pub(crate) fn collect_link_unit_deps(job: &UnitJob<'_>) -> Vec<(String, String, PathBuf)> {
    if job.line.links_artifact() {
        return Vec::new();
    }
    let dev_cutoff = dev_cutoff_keying_eligible(job);
    let mut deps = Vec::new();
    for (name, path) in &job.line.externs {
        let Some(path) = path else { continue };
        let abs = job.cwd.join(path);
        let is_rmeta = abs.extension().is_some_and(|e| e.eq_ignore_ascii_case("rmeta"));
        if !is_rmeta && !dev_cutoff {
            continue;
        }
        let leaf = abs.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
        deps.push((name.clone(), leaf, abs));
    }
    deps
}

/// Shared transitive link-unit resolver used identically by foreground `rustcwrap` and
/// background `ShelfWorker` deferred-variant finalization.
pub(crate) fn resolve_link_unit_from_deps(
    primary: &HexKey,
    variant_key: &HexKey,
    key_complete: bool,
    links_artifact: bool,
    dev_cutoff: bool,
    all_deps: &[(String, String, PathBuf)],
) -> (Option<HexKey>, bool, Option<PendingLinkUnit>) {
    if !key_complete {
        return (None, false, None);
    }
    let base = unit_ident(primary, variant_key);
    if links_artifact {
        return (Some(base), true, None);
    }
    let mut dep_units: Vec<(&str, &str, HexKey, Option<HexKey>)> = Vec::new();
    let mut any_incomplete = false;
    for (name, leaf, abs) in all_deps {
        if any_incomplete {
            break;
        }
        let Some(id) = extern_record(abs, dev_cutoff) else {
            any_incomplete = true;
            break;
        };
        if !id.complete {
            any_incomplete = true;
            break;
        }
        let Some(unit) = id.unit else {
            any_incomplete = true;
            break;
        };
        dep_units.push((name.as_str(), leaf.as_str(), unit, id.iface.is_some().then_some(id.sha)));
    }
    if any_incomplete {
        let pending = (!all_deps.is_empty()).then(|| PendingLinkUnit {
            base,
            probe_rmeta_iface: dev_cutoff,
            deps: all_deps.to_vec(),
        });
        return (None, false, pending);
    }
    if dep_units.is_empty() {
        return (Some(base), true, None);
    }
    (Some(finish_link_unit(&base, &dep_units)), true, None)
}

/// Resolves the transitive `(unit_id, complete)` identity written into `<output>.wzid`
/// for downstream linking crates.
///
/// Content-only and interface-only keys omit upstream link identities. Fold
/// every such dependency back in here, failing closed on provisional IDs.
pub fn resolve_link_unit(job: &UnitJob<'_>, key: &UnitKey, variant_key: &HexKey) -> (Option<HexKey>, bool) {
    let (unit, complete, _) = resolve_link_unit_or_pending(job, key, variant_key);
    (unit, complete)
}

/// Like [`resolve_link_unit`], additionally returning a [`PendingLinkUnit`] recipe when
/// a pipelined upstream `.rmeta` dependency is still provisional (`complete == false`)
/// so downstream linking units can resolve the identical `whizzler-link-unit-v1` ID once
/// Cargo waits for every upstream `.rlib` to finish.
pub fn resolve_link_unit_or_pending(
    job: &UnitJob<'_>,
    key: &UnitKey,
    variant_key: &HexKey,
) -> (Option<HexKey>, bool, Option<PendingLinkUnit>) {
    if !key.complete {
        return (None, false, None);
    }
    let deps = collect_link_unit_deps(job);
    resolve_link_unit_from_deps(
        &key.primary,
        variant_key,
        key.complete,
        job.line.links_artifact(),
        dev_cutoff_keying_eligible(job),
        &deps,
    )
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

    #[test]
    fn relocated_out_dir_env_dep_matches_across_worktrees() {
        let bench_a = UnitBench::new("l2-reloc-a");
        let bench_b = UnitBench::new("l2-reloc-longer-worktree-b");
        let run_reloc = |bench: &UnitBench, f: &mut dyn FnMut(&UnitJob<'_>) -> bool| -> bool {
            let handoff = read_handoff(&ConductorEnv::seeded_with([
                ("__WHIZZLER_GEN_ENGINE".into(), "llvm".into()),
                ("__WHIZZLER_TREE_REMAP".into(), "1".into()),
            ]))
            .unwrap();
            let line = read_rustc_line(bench.words.clone()).unwrap();
            let env = ConductorEnv::seeded_with(bench.env.iter().map(|(k, v)| (k.into(), v.into())));
            let out_dir = bench.dir.join("build/x-1/out");
            let roots = crate::rustcwrap::remap::UnitRoots {
                tree_top: Some(bench.dir.clone()),
                yard: Some(bench.dir.clone()),
                out_dir: Some(out_dir),
                cargo_home: None,
                sysroot: None,
            };
            let relocation = crate::rustcwrap::remap::plan_relocation(&handoff, &line, &env, &roots);
            assert!(relocation.relocated);
            let programs = [PathBuf::from("/nonexistent-wz/rustc")];
            let job = UnitJob {
                handoff: &handoff,
                line: &line,
                programs: &programs,
                cwd: bench.dir.clone(),
                base_env: &env,
                dress: bench.dress.clone(),
                relocation,
                krate: "x".into(),
                engine: bench.engine.clone(),
                rustc_id: bench.rustc_id.clone(),
                target: "aarch64-apple-darwin".into(),
                plugin_unit: false,
            };
            f(&job)
        };
        let out_a = bench_a.dir.join("build/x-1/out");
        let dep_a = format!(
            "out/x.d: src/lib.rs\n\nsrc/lib.rs:\n\n# env-dep:OUT_DIR={}\n",
            escape_env_value(out_a.to_str().unwrap())
        );
        let mut recorded: Option<VariantFacts> = None;
        run_reloc(&bench_a, &mut |job| {
            recorded = Some(gather_variant(job, &dep_a, None).unwrap());
            true
        });
        let variant_a = recorded.unwrap();
        let record = UnitRecord {
            label: "x".into(),
            created_secs: 0,
            compile_ms: 1,
            inputs: variant_a.inputs,
            env: variant_a.env,
            outputs: Vec::new(),
            depinfo: None,
            stderr: whizzler_depot::Payload::Empty,
            stdout: whizzler_depot::Payload::Empty,
        };
        assert!(
            run_reloc(&bench_b, &mut |job| variant_matches(job, &record)),
            "relocated OUT_DIR env-dep must match in another worktree: {:?}",
            record.env
        );
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn digest_file_memoized_persists_in_session_dir_and_invalidates_on_change() {
        // Only settled stamps can be cached. Keep the immediate, same-size
        // overwrite in tree_and_archive_digests as the independent race test.
        #[cfg(windows)]
        let settle = |path: &Path| {
            let stamp = InodeStamp::at(path).unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while !digest_stamp_settled(stamp) {
                assert!(std::time::Instant::now() < deadline, "stamp never settled: {stamp:?}");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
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
        #[cfg(windows)]
        settle(&big);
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
        #[cfg(windows)]
        settle(&file);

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
        #[cfg(windows)]
        settle(&fresh_out);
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
    fn pending_link_unit_resolves_lazily_to_identical_id_after_pipelined_rmeta_completes() {
        let mut bench_b = UnitBench::new("pending-link-b");
        bench_b.write("deps/liba-1.rmeta", b"pipelined metadata bytes");
        bench_b.write("deps/libb-1.rlib", b"rlib-b bytes");
        let a_rmeta = bench_b.dir.join("deps/liba-1.rmeta");
        let b_rlib = bench_b.dir.join("deps/libb-1.rlib");
        for w in &mut bench_b.words {
            if *w == "dep=deps/libdep-1.rlib" {
                *w = format!("a={}", a_rmeta.display());
            }
        }
        let variant = whizzler_depot::hash_of_bytes(b"variant-b");
        let (a_sha, _) = digest_file(&a_rmeta).unwrap();
        let (b_sha, _) = digest_file(&b_rlib).unwrap();

        // A emitted provisional `.rmeta.wzid` (`complete=false`) while still compiling its `.rlib`.
        crate::rustcwrap::wzid::write_wzid(&a_rmeta, &a_sha, None, false);
        let key_b = bench_b.with_job(key_unit).unwrap();
        let (u0, c0, pending) = bench_b.with_job(|job| resolve_link_unit_or_pending(job, &key_b, &variant));
        assert_eq!((u0, c0), (None, false));
        let pending = pending.expect("provisional pipelined rmeta must produce a pending recipe");
        crate::rustcwrap::wzid::write_wzid_with_pending(&b_rlib, &b_sha, None, false, None, Some(&pending));

        // While A is still incomplete, `extern_record(b_rlib)` stays incomplete (fail-closed).
        let unresolved = extern_record(&b_rlib, false).expect("b wzid readable");
        assert!(!unresolved.complete);
        assert_eq!(unresolved.unit, None);

        // Once A finishes compiling and writes complete `a_rmeta.wzid`, `extern_record(b_rlib)`
        // resolves lazily to the exact same `whizzler-link-unit-v1` ID as synchronous resolution.
        let unit_a = whizzler_depot::hash_of_bytes(b"unit-a-finished");
        crate::rustcwrap::wzid::write_wzid(&a_rmeta, &a_sha, Some(&unit_a), true);
        let (sync_unit, sync_complete) = bench_b.with_job(|job| resolve_link_unit(job, &key_b, &variant));
        assert!(sync_complete);
        let resolved = extern_record(&b_rlib, false).expect("b wzid lazily resolved");
        assert!(resolved.complete);
        assert_eq!(resolved.unit, sync_unit);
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
            outputs: vec![whizzler_depot::UnitOutput {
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

}
