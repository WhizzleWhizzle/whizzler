//! The recorded invocation of one crate (D5 "recipe"):
//! `<P>/.whizzler-delta/recipes/<artifact file name>.recipe.json`.
//!
//! Written only after a full compile that also wrote the plugin's delta baseline, so the
//! source stamps describe exactly the baseline. Never holds `WHIZZLER_DELTA`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use wz_runtime::conductor::driver_contract::delta_dir_for;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::pool::wire::CrewOrder;
use crate::rustcwrap::depinfo::split_make_words;

pub const RECIPES_DIR: &str = "recipes";
const RECIPE_SUFFIX: &str = ".recipe.json";
const RECIPE_FORMAT: u64 = 1;

/// Variables never recorded: per-build diagnostics, per-process session state, the
/// scheduler seat and the delta mode (re-supplied from the current build on use).
const UNRECORDED: [&str; 16] = [
    names::DELTA,
    names::TIME,
    names::TIMINGS_LOG,
    names::GENERIC_CACHE_STATS,
    names::SESSION,
    names::CLOCK_RUN_ID,
    names::ROLE_WRAPPER,
    names::ROLE_RUSTDOC,
    names::CARGO_MAKEFLAGS,
    names::MAKEFLAGS,
    names::RUSTC_WRAPPER,
    names::RUSTC_WORKSPACE_WRAPPER,
    names::TREE_FRESH,
    names::TREE_COLD,
    names::SPLICE_COLD,
    crate::hotedit::SPLICE_HARNESS_ENV,
];

/// A file's metadata identity (size, mtime, device, inode, ctime) and optional SHA-256
/// content digest for lazy verification when inode metadata changes without size/mtime change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceStamp {
    pub len: u64,
    pub mod_ns: u128,
    pub dev: u64,
    pub ino: u64,
    pub ctime_ns: u128,
    pub content_hash: Option<[u8; 32]>,
}

#[cfg(windows)]
fn ntfs_stamp_followed(path: &Path) -> std::io::Result<whizzler_depot::InodeStamp> {
    let stamp = whizzler_depot::InodeStamp::at(path)?;
    if stamp.len == 0 && std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        let real = std::fs::canonicalize(path)?;
        return whizzler_depot::InodeStamp::at(&real);
    }
    Ok(stamp)
}

fn stat_meta(meta: &std::fs::Metadata) -> Option<(u64, u128, u64, u64, u128)> {
    let len = meta.len();
    let mod_ns = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    #[cfg(unix)]
    let (dev, ino, ctime_ns) = {
        use std::os::unix::fs::MetadataExt;
        let secs = u128::try_from(meta.ctime()).unwrap_or(0);
        let nsecs = u128::try_from(meta.ctime_nsec()).unwrap_or(0);
        (meta.dev(), meta.ino(), secs.saturating_mul(1_000_000_000).saturating_add(nsecs))
    };
    #[cfg(not(unix))]
    let (dev, ino, ctime_ns) = (0u64, 0u64, 0u128);
    Some((len, mod_ns, dev, ino, ctime_ns))
}

type RawFileStat = (u64, u128, u64, u64, u128);

fn stat_path(path: &Path) -> std::io::Result<Option<RawFileStat>> {
    #[cfg(windows)]
    {
        match ntfs_stamp_followed(path) {
            Ok(s) => {
                let mod_ns = u128::try_from(s.mtime_ns).ok();
                let ctime_ns = u128::try_from(s.ctime_ns).unwrap_or(0);
                Ok(mod_ns.map(|m| (s.len, m, s.dev, s.ino, ctime_ns)))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(e),
            Err(_) => Ok(stat_meta(&std::fs::metadata(path)?)),
        }
    }
    #[cfg(not(windows))]
    {
        Ok(stat_meta(&std::fs::metadata(path)?))
    }
}

/// Extracts `(len, mod_ns, dev, ino, ctime_ns)` reusing `meta`/`modified` on Unix and
/// querying NTFS `(dev, ino, ChangeTime)` via `InodeStamp::at` on Windows.
pub(super) fn stat_path_with_meta(
    path: &Path,
    meta: &std::fs::Metadata,
    modified: std::time::SystemTime,
) -> Option<(u64, u128, u64, u64, u128)> {
    #[cfg(windows)]
    {
        if let Ok(s) = ntfs_stamp_followed(path) {
            let mod_ns = u128::try_from(s.mtime_ns).ok()?;
            let ctime_ns = u128::try_from(s.ctime_ns).unwrap_or(0);
            return Some((s.len, mod_ns, s.dev, s.ino, ctime_ns));
        }
        let len = meta.len();
        let mod_ns = modified.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
        Some((len, mod_ns, 0u64, 0u64, 0u128))
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        let len = meta.len();
        let mod_ns = modified.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
        #[cfg(unix)]
        let (dev, ino, ctime_ns) = {
            use std::os::unix::fs::MetadataExt;
            let secs = u128::try_from(meta.ctime()).unwrap_or(0);
            let nsecs = u128::try_from(meta.ctime_nsec()).unwrap_or(0);
            (meta.dev(), meta.ino(), secs.saturating_mul(1_000_000_000).saturating_add(nsecs))
        };
        #[cfg(not(unix))]
        let (dev, ino, ctime_ns) = (0u64, 0u64, 0u128);
        Some((len, mod_ns, dev, ino, ctime_ns))
    }
}

/// True when `meta` shows the file was modified OR its inode metadata (`ctime` on Unix,
/// NTFS `ChangeTime` on Windows) changed at or after `started`. Checking `ctime` alongside
/// `mtime` prevents a mid-build same-size, same-mtime edit from being misrecorded as clean.
pub(super) fn meta_changed_at_or_after(
    path: &Path,
    meta: &std::fs::Metadata,
    started: std::time::SystemTime,
) -> bool {
    if !meta.modified().is_ok_and(|m| m < started) {
        return true;
    }
    #[cfg(unix)]
    {
        let _ = path;
        use std::os::unix::fs::MetadataExt;
        if let (Ok(secs), Ok(nsecs)) = (u64::try_from(meta.ctime()), u32::try_from(meta.ctime_nsec())) {
            let ctime = std::time::UNIX_EPOCH + std::time::Duration::new(secs, nsecs);
            return ctime >= started;
        }
        false
    }
    #[cfg(windows)]
    {
        if let Ok(s) = ntfs_stamp_followed(path)
            && let Ok(ctime_ns) = u128::try_from(s.ctime_ns)
        {
            let secs = (ctime_ns / 1_000_000_000) as u64;
            let nsecs = (ctime_ns % 1_000_000_000) as u32;
            let ctime = std::time::UNIX_EPOCH + std::time::Duration::new(secs, nsecs);
            return ctime >= started;
        }
        false
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        false
    }
}

fn hash_file(path: &Path) -> Option<[u8; 32]> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = wz_runtime::conductor::sha256::Sha256::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Some(hasher.finish())
}

pub(crate) fn hex_encode_32(bytes: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn hex_decode_32(s: &str) -> Option<[u8; 32]> {
    let bytes = s.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = nibble(bytes[i * 2])?;
        let lo = nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

/// Result of checking a file against a recorded [`SourceStamp`] in a single `stat(2)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StampCheck {
    Match,
    Changed,
    Missing,
}

impl SourceStamp {
    pub fn of(path: &Path) -> Option<SourceStamp> {
        let (len, mod_ns, dev, ino, ctime_ns) = stat_path(path).ok()??;
        let content_hash = hash_file(path);
        Some(SourceStamp { len, mod_ns, dev, ino, ctime_ns, content_hash })
    }

    /// Zero-read fast path: a single `stat(2)` call checks `(dev, ino, len, mod_ns, ctime_ns)`.
    /// Only when `(len, mod_ns)` match and `(dev, ino, ctime_ns)` differ does this lazily
    /// hash `path` and compare against `content_hash`.
    pub fn matches(&self, path: &Path) -> bool {
        self.check_allowing_revert(path, || false) == StampCheck::Match
    }

    /// Like [`SourceStamp::matches`], returning [`StampCheck::Missing`] when `path`
    /// cannot be `stat`ed so callers never need a second `std::fs::metadata` syscall.
    pub fn check_allowing_revert(&self, path: &Path, has_live_delta: impl FnOnce() -> bool) -> StampCheck {
        let Ok(fields) = stat_path(path) else {
            return StampCheck::Missing;
        };
        let Some((len, mod_ns, dev, ino, ctime_ns)) = fields else {
            return StampCheck::Changed;
        };
        if len != self.len || mod_ns != self.mod_ns {
            return StampCheck::Changed;
        }
        let has_inode_meta = self.dev != 0 || self.ino != 0 || self.ctime_ns != 0;
        if has_inode_meta && dev == self.dev && ino == self.ino && ctime_ns == self.ctime_ns {
            return StampCheck::Match;
        }
        if let Some(expected_hash) = self.content_hash {
            if hash_file(path) != Some(expected_hash) {
                return StampCheck::Changed;
            }
            return if has_inode_meta && has_live_delta() { StampCheck::Changed } else { StampCheck::Match };
        }
        if !has_inode_meta { StampCheck::Match } else { StampCheck::Changed }
    }

    /// Like [`SourceStamp::matches`], but when `(len, mod_ns)` match, `(dev, ino, ctime_ns)`
    /// differ, and `content_hash` matches the recorded baseline, consults `has_live_delta`
    /// so a same-size, same-mtime revert back to baseline bytes while a delta is patched on
    /// disk is still detected as a change (restoring the pristine binary).
    pub fn matches_allowing_revert(&self, path: &Path, has_live_delta: impl FnOnce() -> bool) -> bool {
        self.check_allowing_revert(path, has_live_delta) == StampCheck::Match
    }

    /// Returns `true` ONLY when this stamp carries a SHA-256 `content_hash` and the file
    /// currently on disk has identical length and byte-for-byte identical SHA-256 content
    /// (regardless of mtime/ctime/inode — used to detect exact reverts back to baseline).
    pub fn content_matches_file(&self, path: &Path) -> bool {
        let Some(expected) = self.content_hash else {
            return false;
        };
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        if meta.len() != self.len {
            return false;
        }
        hash_file(path) == Some(expected)
    }

    /// Returns `true` ONLY when `stat` shows `(len, mod_ns)` equal to `self`,
    /// `(dev, ino, ctime_ns)` changed, AND either `hash_file(path) != self.content_hash`
    /// or `has_live_delta` is true (a same-size, same-mtime revert back to baseline bytes
    /// while a delta is patched on disk).
    pub fn is_spoofed_same_size_mtime(&self, path: &Path) -> bool {
        self.is_spoofed_same_size_mtime_allowing_revert(path, || false)
    }

    /// Like [`SourceStamp::is_spoofed_same_size_mtime`], also returning `true` on a
    /// same-size, same-mtime revert when `has_live_delta` returns `true`.
    pub fn is_spoofed_same_size_mtime_allowing_revert(&self, path: &Path, has_live_delta: impl FnOnce() -> bool) -> bool {
        let Ok(Some((len, mod_ns, dev, ino, ctime_ns))) = stat_path(path) else {
            return false;
        };
        if len != self.len || mod_ns != self.mod_ns {
            return false;
        }
        let has_inode_meta = self.dev != 0 || self.ino != 0 || self.ctime_ns != 0;
        if !has_inode_meta || (dev == self.dev && ino == self.ino && ctime_ns == self.ctime_ns) {
            return false;
        }
        if let Some(expected_hash) = self.content_hash {
            if hash_file(path) != Some(expected_hash) {
                return true;
            }
            return has_live_delta();
        }
        false
    }

    /// Returns `true` when `recorded` matches the current file at `path` (including both
    /// being absent).
    pub fn matches_opt(recorded: Option<&SourceStamp>, path: &Path, has_live_delta: impl FnOnce() -> bool) -> bool {
        match recorded {
            Some(stamp) => stamp.matches_allowing_revert(path, has_live_delta),
            None => std::fs::metadata(path).is_err(),
        }
    }

    pub(crate) fn render(self) -> Value {
        json!({
            "len": self.len,
            "mod_ns": self.mod_ns.to_string(),
            "dev": self.dev,
            "ino": self.ino,
            "ctime_ns": self.ctime_ns.to_string(),
            "content_hash": self.content_hash.map(hex_encode_32),
        })
    }

    pub(crate) fn parse(v: &Value) -> Option<SourceStamp> {
        let dev = v.get("dev").and_then(Value::as_u64).unwrap_or(0);
        let ino = v.get("ino").and_then(Value::as_u64).unwrap_or(0);
        let ctime_ns = v.get("ctime_ns").and_then(Value::as_str).and_then(|s| s.parse().ok()).unwrap_or(0);
        let content_hash = match v.get("content_hash") {
            Some(Value::String(hex)) => Some(hex_decode_32(hex)?),
            Some(Value::Null) | None => None,
            _ => return None,
        };
        Some(SourceStamp {
            len: v.get("len")?.as_u64()?,
            mod_ns: v.get("mod_ns")?.as_str()?.parse().ok()?,
            dev,
            ino,
            ctime_ns,
            content_hash,
        })
    }
}

/// One recorded crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recipe {
    /// The rlib, or the executable for a binary crate.
    pub rlib: PathBuf,
    pub depinfo: Option<PathBuf>,
    pub cwd: PathBuf,
    pub rustc: PathBuf,
    pub argv: Vec<String>,
    pub envs: Vec<(String, String)>,
    pub pkg_home: Option<PathBuf>,
    pub tree_top: Option<PathBuf>,
    pub setup_print: String,
    /// Every input in the baseline's dep-info, with its stamp at baseline time.
    pub base_stamps: BTreeMap<PathBuf, SourceStamp>,
    /// Binary-owned extras: crate name, whether the artifact is an executable, the
    /// stamps of the artifact and the plugin's ABI baseline when recorded, and the
    /// `# env-dep:` values the baseline saw.
    pub krate: String,
    pub exe: bool,
    pub rlib_stamp: String,
    pub abi_stamp: String,
    pub env_deps: Vec<(String, Option<String>)>,
    /// Structural digests of `macro_rules!` / `macro` definitions in baseline `.rs`
    /// sources that define macros (empty for crates without macro definitions).
    pub macro_hashes: BTreeMap<PathBuf, u64>,
    /// The dependent rmeta must never be restored against a different
    /// upstream crate version, even when none of its own sources changed.
    pub extern_stamps: BTreeMap<PathBuf, String>,
    /// Optional full-file SHA-256 digests (from `.wzid`) for `extern_stamps` so
    /// byte-identical depot-restored externs across worktrees verify without matching inodes.
    pub extern_digests: BTreeMap<PathBuf, String>,
    /// (original rmeta identity, private copy identity) for a verified restore.
    pub metadata_copy: Option<(String, String)>,
}

/// `<delta dir>/recipes/<leaf>.recipe.json`.
pub fn recipe_path(artifact: &Path) -> PathBuf {
    let leaf = artifact.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
    delta_dir_for(artifact).join(RECIPES_DIR).join(format!("{leaf}{RECIPE_SUFFIX}"))
}

/// Drops the recorded variables that must never be replayed.
pub fn recordable_env(env: &ConductorEnv) -> Vec<(String, String)> {
    env.pairs()
        .into_iter()
        .filter(|(k, _)| !UNRECORDED.iter().any(|n| crate::envplan::child::names_match(k, std::ffi::OsStr::new(n))))
        .filter(|(k, _)| !k.to_str().is_some_and(|k| k.starts_with("__WHIZZLER_SLOT_") || k.starts_with(names::DELTA)))
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect()
}

/// `doc[key]` as a list of `[name, second, …]` rows (a string name; `second` left raw).
fn json_pairs<'v>(doc: &'v Value, key: &str) -> Option<Vec<(String, &'v Value)>> {
    let rows = doc.get(key)?.as_array()?;
    rows.iter()
        .map(|row| match row.as_array()?.as_slice() {
            [name, second, ..] => Some((name.as_str()?.to_owned(), second)),
            _ => None,
        })
        .collect()
}

pub(super) fn baseline_externs(
    unit: &super::TrackedUnit,
    facts: &crate::seams::UnitFacts<'_>,
    started: std::time::SystemTime,
) -> Option<BTreeMap<PathBuf, String>> {
    if unit.exe && !super::live_dispatch_active(facts.env) {
        return Some(BTreeMap::new());
    }
    let stamps = extern_stamps(&unit.line, facts.cwd)?;
    if unit.exe {
        // As for source inputs, refuse an executable baseline if an extern
        // was rewritten while rustc could have been reading the old file.
        for path in stamps.keys() {
            if meta_changed_at_or_after(path, &std::fs::metadata(path).ok()?, started) {
                return None;
            }
        }
    }
    Some(stamps)
}

/// Cargo supplies explicit dependency paths even in a native build. The
/// compiler's Makefile dep-info covers the source inputs but omits these.
/// Every kind counts: a proc macro is a dylib, and its crate hash is recorded in
/// the dependent's rmeta like that of any other dependency.
pub(crate) fn extern_stamps(line: &crate::rustcwrap::invocation::RustcLine, cwd: &Path) -> Option<BTreeMap<PathBuf, String>> {
    let mut stamps = BTreeMap::new();
    for (_, path) in &line.externs {
        if let Some(path) = path {
            let path = cwd.join(path);
            let stamp = crate::splice::image::rlib_identity(&path);
            if stamp == "missing" {
                return None;
            }
            stamps.insert(path, stamp);
        }
    }
    Some(stamps)
}

/// Captures full-file `.wzid` SHA-256 digests for recorded externs (best-effort; missing
/// entries fall back to strict `rlib_identity` stamp matching).
pub(super) fn baseline_extern_digests(stamps: &BTreeMap<PathBuf, String>) -> BTreeMap<PathBuf, String> {
    let mut digests = BTreeMap::new();
    for path in stamps.keys() {
        if let Some(id) = crate::rustcwrap::wzid::read_wzid(path) {
            digests.insert(path.clone(), id.sha.as_str().to_string());
        }
    }
    digests
}

/// Verifies `line`'s explicit `--extern` set matches `recipe.extern_stamps`: accepts either
/// an exact `rlib_identity` stamp match or a full-file `.wzid` SHA-256 match against
/// `recipe.extern_digests` (never interface-only).
pub(crate) fn extern_stamps_match(line: &crate::rustcwrap::invocation::RustcLine, recipe: &Recipe) -> bool {
    let Some(current) = extern_stamps(line, &recipe.cwd) else { return false };
    if current.len() != recipe.extern_stamps.len() {
        return false;
    }
    current.iter().all(|(path, stamp)| {
        let Some(expected) = recipe.extern_stamps.get(path) else { return false };
        stamp == expected
            || recipe.extern_digests.get(path).is_some_and(|want_sha| {
                crate::rustcwrap::wzid::read_wzid(path).is_some_and(|id| id.sha.as_str() == want_sha)
            })
    })
}

impl Recipe {
    pub fn render(&self) -> String {
        let stamps: serde_json::Map<String, Value> =
            self.base_stamps.iter().map(|(p, s)| (p.to_string_lossy().into_owned(), s.render())).collect();
        // Pairs serialise as two-element arrays; an unset env-dep value as `null`.
        let mut doc = json!({
            "recipe": RECIPE_FORMAT,
            "rlib": self.rlib.to_string_lossy(),
            "depinfo": self.depinfo.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "cwd": self.cwd.to_string_lossy(),
            "rustc": self.rustc.to_string_lossy(),
            "argv": self.argv,
            "envs": self.envs,
            "pkg_home": self.pkg_home.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "tree_top": self.tree_top.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "setup_print": self.setup_print,
            "base_stamps": stamps,
            "crate": self.krate,
            "exe": self.exe,
            "rlib_stamp": self.rlib_stamp,
            "abi_stamp": self.abi_stamp,
            "env_deps": self.env_deps,
            "extern_stamps": self.extern_stamps,
            "metadata_copy": self.metadata_copy,
        });
        if !self.extern_digests.is_empty() {
            doc["extern_digests"] = json!(self.extern_digests);
        }
        if !self.macro_hashes.is_empty() {
            let hashes: serde_json::Map<String, Value> = self
                .macro_hashes
                .iter()
                .map(|(p, h)| (p.to_string_lossy().into_owned(), json!(format!("{h:016x}"))))
                .collect();
            doc["macro_hashes"] = Value::Object(hashes);
        }
        doc.to_string()
    }

    pub fn parse(text: &str) -> Option<Recipe> {
        let doc: Value = serde_json::from_str(text).ok()?;
        if doc.get("recipe")?.as_u64()? != RECIPE_FORMAT {
            return None;
        }
        let word = |key: &str| doc.get(key).and_then(Value::as_str);
        let argv: Vec<String> = serde_json::from_value(doc.get("argv")?.clone()).ok()?;
        let mut envs = Vec::new();
        for (name, value) in json_pairs(&doc, "envs")? {
            envs.push((name, value.as_str()?.to_owned()));
        }
        let env_deps = json_pairs(&doc, "env_deps")?.into_iter().map(|(name, value)| (name, value.as_str().map(str::to_owned))).collect();
        let mut base_stamps = BTreeMap::new();
        for (file, stamp) in doc.get("base_stamps")?.as_object()? {
            base_stamps.insert(PathBuf::from(file), SourceStamp::parse(stamp)?);
        }
        let mut macro_hashes = BTreeMap::new();
        if let Some(obj) = doc.get("macro_hashes").and_then(Value::as_object) {
            for (file, val) in obj {
                let hex = val.as_str()?;
                let hash = u64::from_str_radix(hex, 16).ok()?;
                macro_hashes.insert(PathBuf::from(file), hash);
            }
        }
        Some(Recipe {
            exe: doc.get("exe")?.as_bool()?,
            krate: word("crate")?.to_owned(),
            setup_print: word("setup_print")?.to_owned(),
            rlib_stamp: word("rlib_stamp")?.to_owned(),
            abi_stamp: word("abi_stamp")?.to_owned(),
            rlib: word("rlib")?.into(),
            cwd: word("cwd")?.into(),
            rustc: word("rustc")?.into(),
            depinfo: word("depinfo").map(PathBuf::from),
            pkg_home: word("pkg_home").map(PathBuf::from),
            tree_top: word("tree_top").map(PathBuf::from),
            argv,
            envs,
            base_stamps,
            env_deps,
            macro_hashes,
            metadata_copy: serde_json::from_value(doc["metadata_copy"].clone()).ok()?,
            extern_stamps: match doc.get("extern_stamps") {
                Some(v) => serde_json::from_value(v.clone()).ok()?,
                None => BTreeMap::new(),
            },
            extern_digests: match doc.get("extern_digests") {
                Some(v) => serde_json::from_value(v.clone()).ok()?,
                None => BTreeMap::new(),
            },
        })
    }

    pub fn read(path: &Path) -> Option<Recipe> {
        Recipe::parse(&std::fs::read_to_string(path).ok()?)
    }

    // Compare the two open files in bounded chunks instead of independently
    // hashing both large images. PatchBase separately checks the recorded
    // file stamps and binds the staged bytes before replay.
    pub(crate) fn same_live_image(a: &Path, b: &Path) -> std::io::Result<bool> {
        use std::io::Read;
        let mut a = std::fs::File::open(a)?;
        let mut b = std::fs::File::open(b)?;
        let mut left = a.metadata()?.len();
        if left != b.metadata()?.len() {
            return Ok(false);
        }
        let mut buf = vec![0; 2 * 128 * 1024];
        let (x, y) = buf.split_at_mut(128 * 1024);
        while left != 0 {
            let n = left.min(x.len() as u64) as usize;
            a.read_exact(&mut x[..n])?;
            b.read_exact(&mut y[..n])?;
            if x[..n] != y[..n] {
                return Ok(false);
            }
            left -= n as u64;
        }
        Ok(a.read(&mut x[..1])? == 0 && b.read(&mut y[..1])? == 0)
    }

    /// Cargo publishes a hard link or copy of rustc's hashed executable. The
    /// recipe and ABI sidecar are both named after the original artifact.
    pub(crate) fn for_live_exe(exe: &Path) -> Option<Self> {
        let stamp = whizzler_depot::artifact_stamp_if_file(exe)?;
        if let Some(recipe) = Self::read(&recipe_path(exe))
            && recipe.exe && recipe.rlib_stamp == stamp
        {
            return Some(recipe);
        }

        let recipes = Self::read_all(&delta_dir_for(exe));
        let mut linked = recipes.iter().filter(|r| r.exe && r.rlib_stamp == stamp);
        if let Some(recipe) = linked.next() {
            return linked.next().is_none().then(|| recipe.clone());
        }

        let mut copies = recipes.into_iter().filter(|r| {
            r.exe
                && whizzler_depot::artifact_stamp_if_file(&r.rlib).as_ref() == Some(&r.rlib_stamp)
                && Self::same_live_image(exe, &r.rlib).unwrap_or(false)
        });
        let recipe = copies.next()?;
        copies.next().is_none().then_some(recipe)
    }

    pub fn write(&self) -> std::io::Result<()> {
        whizzler_depot::swap_in_owner_note(&recipe_path(&self.rlib), self.render().as_bytes())
    }

    /// Every recipe of one profile directory's `.whizzler-delta`.
    pub fn read_all(delta_dir: &Path) -> Vec<Recipe> {
        let Ok(entries) = std::fs::read_dir(delta_dir.join(RECIPES_DIR)) else { return Vec::new() };
        let mut out: Vec<Recipe> = entries
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(|n| n.ends_with(RECIPE_SUFFIX)))
            .filter_map(|e| Recipe::read(&e.path()))
            .collect();
        out.sort_by(|a, b| a.rlib.cmp(&b.rlib));
        out
    }

    /// Cheaply checks whether at least one executable recipe exists under `delta_dir`
    /// without parsing every library recipe in `recipes/`.
    pub fn has_any_exe(delta_dir: &Path) -> bool {
        let Ok(entries) = std::fs::read_dir(delta_dir.join(RECIPES_DIR)) else { return false };
        for entry in entries.flatten() {
            if !entry.file_name().to_str().is_some_and(|n| n.ends_with(RECIPE_SUFFIX)) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(entry.path()) else { continue };
            if text.contains("\"exe\":true") {
                if Recipe::parse(&text).is_some_and(|r| r.exe) {
                    return true;
                }
            } else if text.contains("\"exe\"") && Recipe::parse(&text).is_some_and(|r| r.exe) {
                return true;
            }
        }
        false
    }

    /// The plugin named by the recorded `-Zcodegen-backend=`.
    pub fn plugin(&self) -> Option<PathBuf> {
        let mut words = self.argv.iter();
        while let Some(w) = words.next() {
            if let Some(p) = w.strip_prefix("-Zcodegen-backend=") {
                return Some(PathBuf::from(p));
            }
            if w == "-Z"
                && let Some(p) = words.next().and_then(|n| n.strip_prefix("codegen-backend="))
            {
                return Some(PathBuf::from(p));
            }
        }
        None
    }

    pub fn engine_id(&self) -> Option<String> {
        self.envs.iter().find(|(k, _)| k == names::GEN_ENGINE).map(|(_, v)| v.clone())
    }

    pub fn replay_env(&self) -> ConductorEnv {
        ConductorEnv::seeded_with(self.envs.iter().map(|(k, v)| (k.into(), v.into())))
    }

    /// A request that only runs analysis: nothing is written into the target dir and
    /// Cargo's incremental session is left alone.
    pub fn prewarm_order(&self) -> Option<CrewOrder> {
        let mut args = Vec::with_capacity(self.argv.len());
        let mut words = self.argv.iter();
        while let Some(w) = words.next() {
            if w == "--emit" {
                words.next();
                args.push("--emit=metadata".to_string());
            } else if w.starts_with("--emit=") {
                args.push("--emit=metadata".to_string());
            } else {
                args.push(w.clone());
            }
        }
        let mut env = self.replay_env();
        env.remove(names::DELTA);
        env.remove(names::DELTA_BASELINE);
        Some(CrewOrder {
            cwd: self.cwd.clone(),
            args,
            env: crate::pool::crew_env(&env),
            strip_incremental: Some(true),
            prewarm: true,
            ..CrewOrder::default()
        })
    }
}

/// The inputs and `# env-dep:` lines of a dep-info file (first rule only).
pub fn read_depinfo(text: &str) -> (Vec<PathBuf>, Vec<(String, Option<String>)>) {
    let env_deps = text
        .lines()
        .filter_map(|line| line.strip_prefix("# env-dep:"))
        .map(|dep| match dep.split_once('=') {
            Some((name, value)) => (name.to_owned(), Some(unescape_env(value))),
            None => (dep.to_owned(), None),
        })
        .collect();
    let first_rule = text.lines().filter(|line| !line.trim().is_empty() && !line.starts_with('#')).find_map(split_rule);
    let inputs = first_rule.map_or_else(Vec::new, |(_target, deps)| split_make_words(deps).into_iter().map(PathBuf::from).collect());
    (inputs, env_deps)
}

/// `target: deps`, where the separator is the first `: ` not escaped (Windows drive
/// letters `C:\` never end a target).
fn split_rule(line: &str) -> Option<(&str, &str)> {
    let mut escaped = false;
    let (colon, _) = line.char_indices().find(|&(at, c)| {
        if std::mem::take(&mut escaped) {
            return false;
        }
        escaped = c == '\\';
        c == ':' && matches!(line.as_bytes().get(at + 1), None | Some(b' '))
    })?;
    Some((&line[..colon], &line[colon + 1..]))
}

/// rustc escapes `\n` and `\\` in env-dep values; any other escaped character stands for itself.
fn unescape_env(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    let mut escaping = false;
    for c in v.chars() {
        match (escaping, c) {
            (false, '\\') => {
                escaping = true;
                continue;
            }
            (true, 'n') => out.push('\n'),
            (_, plain) => out.push(plain),
        }
        escaping = false;
    }
    if escaping {
        out.push('\\');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executable_baseline_records_explicit_externs_only_for_live_dispatch() {
        use crate::hotedit::{TrackedUnit, record_baseline};
        use crate::rustcwrap::invocation::read_rustc_line;
        use crate::seams::UnitFacts;
        use std::fs;

        let dir = crate::chores::burrow::scratch_den("live-externs");
        let artifact = dir.join("app");
        let abi = crate::splice::image::sidecar(&artifact, "whizzler-abi");
        fs::create_dir_all(abi.parent().unwrap()).unwrap();
        fs::write(&artifact, b"app").unwrap();
        fs::write(&abi, b"abi").unwrap();
        let dep = dir.join("libdep.rlib");
        let args = ["--extern", "dep=libdep.rlib", "--extern", "core", "main.rs"].map(String::from);
        let unit = TrackedUnit { line: read_rustc_line(args.to_vec()).unwrap(), artifact, exe: true };
        let record = |flag, started| {
            let env = ConductorEnv::from_text_pairs(&[("WHIZZLER_LIVE_DISPATCH", flag)]);
            let facts = UnitFacts {
                rlib: None,
                depinfo: Some(Path::new("app.d")),
                depinfo_text: Some("app: main.rs\n"),
                cwd: &dir,
                rustc: Path::new("rustc"),
                args: &args,
                env: &env,
                pkg_home: None,
                tree_top: None,
                setup_print: "",
                crate_name: "app",
                yields_exe: true,
                outputs: &[],
            };
            record_baseline(&facts, &unit, started)?;
            Recipe::read(&recipe_path(&unit.artifact))
        };
        fs::write(dir.join("main.rs"), b"fn main() {}").unwrap();
        let now = std::time::SystemTime::now;
        assert!(record("0", now()).unwrap().extern_stamps.is_empty());
        assert!(record("1", now()).is_none());
        fs::write(&dep, b"dep").unwrap();
        let started = fs::metadata(dir.join("main.rs")).unwrap().modified().unwrap();
        let dep_file = fs::File::options().write(true).open(&dep).unwrap();
        dep_file.set_modified(started + std::time::Duration::from_secs(1)).unwrap();
        assert!(record("1", started).is_none());
        dep_file.set_modified(started).unwrap();
        drop(dep_file);
        #[cfg(unix)]
        {
            // A rename can replace an input without advancing its mtime.
            let other = dir.join("other.rlib");
            fs::write(&other, b"new").unwrap();
            fs::File::options().write(true).open(&other).unwrap().set_modified(started).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(15));
            let compiling = now();
            std::thread::sleep(std::time::Duration::from_millis(15));
            fs::rename(other, &dep).unwrap();
            assert!(fs::metadata(&dep).unwrap().modified().unwrap() < compiling);
            assert!(record("1", compiling).is_none());
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
        let expected = crate::splice::image::rlib_identity(&dep);
        assert_eq!(record("1", now()).unwrap().extern_stamps, BTreeMap::from([(dep, expected)]));
        fs::remove_dir_all(dir).unwrap();
    }

    fn sample() -> Recipe {
        let mut stamps = BTreeMap::new();
        stamps.insert(
            PathBuf::from("/w/lib/src/lib.rs"),
            SourceStamp {
                len: 10,
                mod_ns: 1_700_000_000_123_456_789,
                dev: 7,
                ino: 42,
                ctime_ns: 1_700_000_000_999_000_000,
                content_hash: Some([0xab; 32]),
            },
        );
        Recipe {
            rlib: PathBuf::from("/w/target/debug/deps/libgatelib-1.rlib"),
            depinfo: Some(PathBuf::from("/w/target/debug/deps/gatelib-1.d")),
            cwd: PathBuf::from("/w/lib"),
            rustc: PathBuf::from("/tc/bin/rustc"),
            argv: vec!["--crate-name".into(), "gatelib".into(), "--remap-path-prefix=/w=/whizzler-workspace".into()],
            envs: vec![("CARGO_PKG_NAME".into(), "gatelib".into()), (names::GEN_ENGINE.into(), "whizzler:ab".into())],
            pkg_home: Some(PathBuf::from("/w/lib")),
            tree_top: Some(PathBuf::from("/w")),
            setup_print: "cfg1".into(),
            base_stamps: stamps,
            krate: "gatelib".into(),
            exe: false,
            rlib_stamp: "1 2 3".into(),
            abi_stamp: "4 5".into(),
            env_deps: vec![("FOO".into(), Some("a b".into())), ("BAR".into(), None)],
            macro_hashes: BTreeMap::new(),
            metadata_copy: None,
            extern_stamps: BTreeMap::new(), extern_digests: BTreeMap::new(),
        }
    }

    #[test]
    fn recipe_round_trips_and_is_named_after_the_artifact() {
        let r = sample();
        assert_eq!(Recipe::parse(&r.render()).unwrap(), r);
        assert_eq!(recipe_path(&r.rlib), Path::new("/w/target/debug/.whizzler-delta/recipes/libgatelib-1.rlib.recipe.json"));
        assert_eq!(r.engine_id().as_deref(), Some("whizzler:ab"));
        assert!(r.render().contains("--remap-path-prefix="), "the remap flags of the cold build are kept");
    }

    #[test]
    fn live_recipe_follows_cargo_hard_links_and_unambiguous_copies() {
        use std::fs;
        let dir = crate::chores::burrow::scratch_den("live-recipe");
        let deps = dir.join("deps");
        fs::create_dir_all(&deps).unwrap();
        let exe = dir.join("live-phase2");
        let record = |name: &str| {
            let mut r = sample();
            r.exe = true;
            r.rlib = deps.join(name);
            fs::write(&r.rlib, b"image").unwrap();
            r.rlib_stamp = whizzler_depot::artifact_stamp(&r.rlib);
            r.write().unwrap();
            r
        };
        let r = record("live_phase2-abcd");
        fs::hard_link(&r.rlib, &exe).unwrap();
        assert_eq!(Recipe::for_live_exe(&exe).as_ref(), Some(&r));
        fs::remove_file(&exe).unwrap();
        fs::copy(&r.rlib, &exe).unwrap();
        assert_eq!(Recipe::for_live_exe(&exe).as_ref(), Some(&r));
        record("live_phase2-ef01");
        assert!(Recipe::for_live_exe(&exe).is_none());
        fs::remove_file(&exe).unwrap();
        fs::hard_link(&r.rlib, &exe).unwrap();
        assert_eq!(Recipe::for_live_exe(&exe), Some(r));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn recipe_never_records_the_delta_mode_or_diagnostics() {
        let listed = "WHIZZLER_DELTA=refresh WHIZZLER_DELTA_TRACE=1 WHIZZLER_TIME=1 __WHIZZLER_SESSION=/s \
                      __WHIZZLER_SLOT_DIR=/x CARGO_MAKEFLAGS=-j CARGO_PKG_NAME=a __WHIZZLER_GEN_ENGINE=whizzler:1";
        let env = ConductorEnv::seeded_with(listed.split_whitespace().filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.into(), v.into())));
        let kept = recordable_env(&env);
        let expected = [("CARGO_PKG_NAME", "a"), ("__WHIZZLER_GEN_ENGINE", "whizzler:1")];
        assert!(kept.iter().map(|(k, v)| (k.as_str(), v.as_str())).eq(expected), "{kept:?}");
        let mut r = sample();
        r.envs = kept;
        assert!(!r.render().contains("WHIZZLER_DELTA"));
    }

    #[test]
    fn recipe_reads_dep_info_inputs_and_env_deps() {
        let text = "/t/deps/libg-1.rmeta: /w/src/lib.rs /w/src/a\\ b.rs C:\\x\\y.rs\n\n/w/src/lib.rs:\n\n# env-dep:FOO=x\\ny\n# env-dep:BAR\n";
        let (inputs, deps) = read_depinfo(text);
        assert_eq!(inputs, vec![PathBuf::from("/w/src/lib.rs"), PathBuf::from("/w/src/a b.rs"), PathBuf::from("C:\\x\\y.rs")]);
        assert_eq!(deps, vec![("FOO".to_string(), Some("x\ny".to_string())), ("BAR".to_string(), None)]);
    }

    #[test]
    fn rule_split_skips_escapes_and_env_values_unescape() {
        let rules = [
            ("a: b", Some(("a", " b"))),
            ("a:b: c", Some(("a:b", " c"))),
            ("a\\: b: c", Some(("a\\: b", " c"))),
            ("a\\\\: b", Some(("a\\\\", " b"))),
            ("\\é: z", Some(("\\é", " z"))),
            ("é:", Some(("é", ""))),
            ("a\\:", None),
            ("x\\", None),
            ("", None),
        ];
        for (line, want) in rules {
            assert_eq!(split_rule(line), want, "{line:?}");
        }
        let values = [("a\\nb", "a\nb"), ("a\\\\nb", "a\\nb"), ("a\\rb", "arb"), ("a\\\\", "a\\"), ("\\\\\\", "\\\\"), ("x\\é", "xé")];
        for (raw, want) in values {
            assert_eq!(unescape_env(raw), want, "{raw:?}");
        }
    }

    #[test]
    fn recipe_prewarm_writes_nothing() {
        let mut r = sample();
        r.argv = vec!["--emit=dep-info,metadata,link".into(), "-Zcodegen-backend=/p/plugin.dylib".into()];
        r.envs.push((names::DELTA.into(), "1".into()));
        r.envs.push((names::DELTA_BASELINE.into(), "/w/target/debug/deps/libgatelib-1.rlib".into()));
        let order = r.prewarm_order().unwrap();
        assert_eq!(order.args[0], "--emit=metadata");
        assert!(order.prewarm && order.strip_incremental == Some(true));
        assert!(order.changed_files.is_empty());
        assert!(!order.prune_untouched);
        assert!(order.delta_rlib.is_none());
        assert!(!order.env.iter().any(|(k, _)| k == names::DELTA || k == names::DELTA_BASELINE));
        assert_eq!(r.plugin(), Some(PathBuf::from("/p/plugin.dylib")));
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn source_stamp_populates_inode_meta_and_catches_same_size_mtime_overwrite() {
        let dir = crate::chores::burrow::scratch_den("recipe-inode-stamp");
        let file = dir.join("lib.rs");
        std::fs::write(&file, b"pub fn v() -> u32 { 1 }\n").unwrap();
        let orig_mtime = std::fs::metadata(&file).unwrap().modified().unwrap();

        let stamp = SourceStamp::of(&file).expect("source stamp");
        assert_ne!(stamp.dev, 0, "dev must be populated: {stamp:?}");
        assert_ne!(stamp.ino, 0, "ino must be populated: {stamp:?}");
        assert_ne!(stamp.ctime_ns, 0, "ctime_ns must be populated: {stamp:?}");
        assert_eq!(stamp.check_allowing_revert(&file, || true), StampCheck::Match);
        assert!(!stamp.is_spoofed_same_size_mtime(&file));

        // Sleep past one OS timestamp tick (NTFS ~15.6 ms) so ctime / ChangeTime advances,
        // overwrite in place with equal byte length, and spoof mtime back to orig_mtime.
        std::thread::sleep(std::time::Duration::from_millis(35));
        std::fs::write(&file, b"pub fn v() -> u32 { 2 }\n").unwrap();
        std::fs::File::options().write(true).open(&file).unwrap().set_modified(orig_mtime).unwrap();

        let after = SourceStamp::of(&file).expect("updated source stamp");
        assert_eq!(after.len, stamp.len);
        assert_eq!(after.mod_ns, stamp.mod_ns);
        assert!(after.ctime_ns > stamp.ctime_ns, "ctime must advance on in-place overwrite: before={stamp:?} after={after:?}");
        assert!(stamp.is_spoofed_same_size_mtime(&file), "must detect same-size/same-mtime spoof via ctime");
        assert_eq!(stamp.check_allowing_revert(&file, || false), StampCheck::Changed);

        // Same-size, same-mtime revert back to baseline bytes while a live delta is present.
        std::thread::sleep(std::time::Duration::from_millis(35));
        std::fs::write(&file, b"pub fn v() -> u32 { 1 }\n").unwrap();
        std::fs::File::options().write(true).open(&file).unwrap().set_modified(orig_mtime).unwrap();
        assert_eq!(stamp.check_allowing_revert(&file, || false), StampCheck::Match);
        assert_eq!(stamp.check_allowing_revert(&file, || true), StampCheck::Changed);
        assert!(stamp.is_spoofed_same_size_mtime_allowing_revert(&file, || true));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
