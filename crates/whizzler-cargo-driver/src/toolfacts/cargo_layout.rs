//! Ruling f: the one helper for "where are this project's target dir and workspace
//! root". Resolves directly from `Cargo.toml` and Cargo config layers when unambiguous,
//! falling back to `cargo metadata --no-deps --format-version 1` with a timeout.

use std::ffi::OsString;
use std::fs::Metadata;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

use toml_edit::{DocumentMut, Item};
use wz_runtime::conductor::env_registry::flag_is_on;
use wz_runtime::conductor::sha256::Sha256;

use super::run::run_bounded;
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::envplan::user_child_env;
use crate::frontdesk::aliases::cargo_home_of;
use crate::frontdesk::plan::option_values;

/// How long `cargo metadata` may take.
pub const LAYOUT_PROBE_SPAN: Duration = Duration::from_secs(30);

const CONFIG_LEAVES: [&str; 2] = ["config.toml", "config"];
const LAYOUT_CACHE_AREA: &str = "cache";
const LAYOUT_TOOLFACTS_AREA: &str = "toolfacts";
const LAYOUT_CACHE_SUFFIX: &str = "layout";
const LAYOUT_CACHE_TAG: &str = "whizzler-cargo-layout/k1";
const LAYOUT_CACHE_VERSION: u64 = 1;

/// Stat identity of a manifest or config file used to validate cached ambiguous layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LayoutFileMark {
    dev: u64,
    ino: u64,
    len: u64,
    mod_ns: i128,
    chg_ns: i128,
}

impl LayoutFileMark {
    fn of(meta: &Metadata) -> LayoutFileMark {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let ns = |secs: i64, nanos: i64| i128::from(secs) * 1_000_000_000 + i128::from(nanos);
            LayoutFileMark {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mod_ns: ns(meta.mtime(), meta.mtime_nsec()),
                chg_ns: ns(meta.ctime(), meta.ctime_nsec()),
            }
        }
        #[cfg(not(unix))]
        {
            let since = |t: std::io::Result<SystemTime>| {
                t.ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as i128)
            };
            let mod_ns = since(meta.modified());
            LayoutFileMark { dev: 0, ino: 0, len: meta.len(), mod_ns, chg_ns: mod_ns }
        }
    }

    fn of_path(path: &Path, meta: &Metadata) -> LayoutFileMark {
        #[cfg(windows)]
        {
            let ntfs = whizzler_depot::InodeStamp::at(path).and_then(|s| {
                if s.len == 0 && std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
                    let real = std::fs::canonicalize(path)?;
                    whizzler_depot::InodeStamp::at(&real)
                } else {
                    Ok(s)
                }
            });
            if let Ok(s) = ntfs {
                return LayoutFileMark { dev: s.dev, ino: s.ino, len: s.len, mod_ns: s.mtime_ns, chg_ns: s.ctime_ns };
            }
            Self::of(meta)
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            Self::of(meta)
        }
    }

    fn feed(&self, sha: &mut Sha256) {
        for number in [
            self.dev.to_string(),
            self.ino.to_string(),
            self.len.to_string(),
            self.mod_ns.to_string(),
            self.chg_ns.to_string(),
        ] {
            sha.field(number.as_bytes());
        }
    }
}

struct LayoutCacheInput {
    slot: PathBuf,
    manifest_path: PathBuf,
    manifest_mark: LayoutFileMark,
    all_quiesced: bool,
}

fn locate_manifest_for_cache(dir: &Path, cwd: &Path, words: &[OsString]) -> Option<PathBuf> {
    if let Some(mp) = option_values(words, "--manifest-path", None).pop() {
        let joined = if Path::new(&mp).is_absolute() { PathBuf::from(&mp) } else { cwd.join(&mp) };
        let canon = strip_verbatim_prefix(std::fs::canonicalize(joined).ok()?);
        return canon.is_file().then_some(canon);
    }
    let start_dir = strip_verbatim_prefix(std::fs::canonicalize(dir).ok()?);
    if !start_dir.is_dir() {
        return None;
    }
    start_dir
        .ancestors()
        .map(|a| a.join("Cargo.toml"))
        .find(|p| p.is_file())
        .and_then(|p| std::fs::canonicalize(p).ok())
        .map(strip_verbatim_prefix)
}

fn collect_layout_cache_input(
    home: &Path,
    dir: &Path,
    cwd: &Path,
    words: &[OsString],
    env: &ConductorEnv,
    toolchain: Option<&str>,
) -> Option<LayoutCacheInput> {
    let manifest_path = locate_manifest_for_cache(dir, cwd, words)?;
    let manifest_meta = std::fs::metadata(&manifest_path).ok()?;
    let manifest_mark = LayoutFileMark::of_path(&manifest_path, &manifest_meta);
    let now = SystemTime::now();
    let mut all_quiesced = whizzler_depot::has_quiesced(&manifest_meta, now);

    let mut sha = Sha256::new();
    sha.field(LAYOUT_CACHE_TAG);
    sha.field(manifest_path.as_os_str().as_encoded_bytes());
    manifest_mark.feed(&mut sha);
    let canon_dir = strip_verbatim_prefix(std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()));
    sha.field(canon_dir.as_os_str().as_encoded_bytes());
    sha.field(toolchain.unwrap_or(""));
    sha.field(env.present_value(names::CARGO_TARGET_DIR).map_or(&[][..], std::ffi::OsStr::as_encoded_bytes));
    sha.field(env.present_value(names::CARGO_BUILD_TARGET_DIR).map_or(&[][..], std::ffi::OsStr::as_encoded_bytes));

    // Fold enclosing workspace manifests and Cargo config layers by stat identity.
    // Refuse caching when an ancestor `[workspace]` exists with an explicit non-glob
    // `members` list that omits this crate (implicit path-dependency membership depends
    // on sibling member manifests that aren't hashed here).
    if let Some(manifest_dir) = manifest_path.parent() {
        for anc in manifest_dir.ancestors().skip(1) {
            let anc_manifest = anc.join("Cargo.toml");
            if let Ok(meta) = std::fs::metadata(&anc_manifest)
                && meta.is_file()
            {
                if let Some(anc_doc) = load_toml_doc(&anc_manifest)
                    && let Some(ws_item) = anc_doc.get("workspace")
                    && let Some(members) = ws_item.get("members").and_then(Item::as_array)
                    && members.iter().all(|m| {
                        m.as_str().is_some_and(|s| !s.contains(['*', '?', '[']))
                    })
                    && let Ok(rel_path) = manifest_dir.strip_prefix(anc)
                    && matches!(check_workspace_membership(ws_item, rel_path), Membership::Ambiguous)
                {
                    return None;
                }
                sha.field("anc-manifest");
                sha.field(anc_manifest.as_os_str().as_encoded_bytes());
                LayoutFileMark::of_path(&anc_manifest, &meta).feed(&mut sha);
                all_quiesced &= whizzler_depot::has_quiesced(&meta, now);
            }
        }
    }
    for anc in canon_dir.ancestors() {
        for leaf in CONFIG_LEAVES {
            let cfg = anc.join(".cargo").join(leaf);
            if let Ok(meta) = std::fs::metadata(&cfg)
                && meta.is_file()
            {
                sha.field("cfg");
                sha.field(cfg.as_os_str().as_encoded_bytes());
                LayoutFileMark::of_path(&cfg, &meta).feed(&mut sha);
                all_quiesced &= whizzler_depot::has_quiesced(&meta, now);
            }
        }
    }
    if let Some(cargo_home) = cargo_home_of(env) {
        for leaf in CONFIG_LEAVES {
            let cfg = cargo_home.join(leaf);
            if let Ok(meta) = std::fs::metadata(&cfg)
                && meta.is_file()
            {
                sha.field("home-cfg");
                sha.field(cfg.as_os_str().as_encoded_bytes());
                LayoutFileMark::of_path(&cfg, &meta).feed(&mut sha);
                all_quiesced &= whizzler_depot::has_quiesced(&meta, now);
            }
        }
    }
    let slot = home
        .join(LAYOUT_CACHE_AREA)
        .join(LAYOUT_TOOLFACTS_AREA)
        .join(format!("{}.{LAYOUT_CACHE_SUFFIX}", sha.hex()));
    Some(LayoutCacheInput { slot, manifest_path, manifest_mark, all_quiesced })
}

fn read_cached_layout(input: &LayoutCacheInput) -> Option<CargoLayout> {
    if !input.all_quiesced {
        return None;
    }
    let bytes = std::fs::read(&input.slot).ok()?;
    let doc: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    if doc.get("version")?.as_u64()? != LAYOUT_CACHE_VERSION {
        return None;
    }
    if doc.get("manifest_path")?.as_str()? != input.manifest_path.to_str()? {
        return None;
    }
    let dev = doc.get("dev")?.as_u64()?;
    let ino = doc.get("ino")?.as_u64()?;
    let len = doc.get("len")?.as_u64()?;
    let mod_ns = doc.get("mod_ns")?.as_str()?.parse::<i128>().ok()?;
    let chg_ns = doc.get("chg_ns")?.as_str()?.parse::<i128>().ok()?;
    let saved = LayoutFileMark { dev, ino, len, mod_ns, chg_ns };
    if saved != input.manifest_mark {
        return None;
    }
    let yard = PathBuf::from(doc.get("yard")?.as_str()?);
    let tree_top = PathBuf::from(doc.get("tree_top")?.as_str()?);
    if !tree_top.is_dir() {
        return None;
    }
    let tree_top = std::fs::canonicalize(&tree_top)
        .map(strip_verbatim_prefix)
        .unwrap_or(tree_top);
    Some(CargoLayout { yard, tree_top })
}

fn write_cached_layout(input: &LayoutCacheInput, layout: &CargoLayout) {
    if !input.all_quiesced {
        return;
    }
    // Re-check manifest stat so a mid-probe edit never poisons the cache slot.
    let Ok(after_meta) = std::fs::metadata(&input.manifest_path) else {
        return;
    };
    if LayoutFileMark::of_path(&input.manifest_path, &after_meta) != input.manifest_mark {
        return;
    }
    let (Some(manifest), Some(yard), Some(tree_top)) = (
        input.manifest_path.to_str(),
        layout.yard.to_str(),
        layout.tree_top.to_str(),
    ) else {
        return;
    };
    let doc = serde_json::json!({
        "version": LAYOUT_CACHE_VERSION,
        "manifest_path": manifest,
        "dev": input.manifest_mark.dev,
        "ino": input.manifest_mark.ino,
        "len": input.manifest_mark.len,
        "mod_ns": input.manifest_mark.mod_ns.to_string(),
        "chg_ns": input.manifest_mark.chg_ns.to_string(),
        "yard": yard,
        "tree_top": tree_top,
    });
    if let Ok(bytes) = serde_json::to_vec(&doc) {
        let _ = whizzler_depot::swap_in_owner_note(&input.slot, &bytes);
    }
}

fn cargo_layout_ambiguous_with_probe<F>(
    home: &Path,
    dir: &Path,
    cwd: &Path,
    words: &[OsString],
    env: &ConductorEnv,
    toolchain: Option<&str>,
    probe: F,
) -> Option<CargoLayout>
where
    F: FnOnce() -> Option<CargoLayout>,
{
    let reprobe = flag_is_on(env.get(names::REPROBE));
    let cache_input = collect_layout_cache_input(home, dir, cwd, words, env, toolchain);
    if !reprobe
        && let Some(input) = &cache_input
        && let Some(cached) = read_cached_layout(input)
    {
        return Some(cached);
    }
    let layout = probe()?;
    if let Some(input) = &cache_input {
        write_cached_layout(input, &layout);
    }
    Some(layout)
}

/// A project's target dir (`yard`) and workspace root (`tree_top`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CargoLayout {
    pub yard: PathBuf,
    pub tree_top: PathBuf,
}

/// None outside a Cargo project or on any failure.
pub fn cargo_layout(dir: &Path, toolchain: Option<&str>, timeout: Duration) -> Option<CargoLayout> {
    let env = user_child_env();
    cargo_layout_for_build(dir, dir, &[], &env, toolchain, timeout)
}

/// Resolves the Cargo layout for a build command, respecting `--manifest-path`,
/// `--target-dir`, `--config`, `CARGO_TARGET_DIR`, `CARGO_BUILD_TARGET_DIR`, and
/// `.cargo/config[.toml]` layers directly before falling back to `cargo metadata`.
pub fn cargo_layout_for_build(
    dir: &Path,
    cwd: &Path,
    words: &[OsString],
    env: &ConductorEnv,
    toolchain: Option<&str>,
    timeout: Duration,
) -> Option<CargoLayout> {
    let cargo_home = cargo_home_of(env);
    cargo_layout_for_build_full(
        dir,
        cwd,
        words,
        env,
        cargo_home.as_deref(),
        ProbeCargo { toolchain, cargo_bin: None },
        timeout,
    )
    .0
}

/// Result of inspecting, reading, and parsing one Cargo config file once.
/// Preserves exact fail-closed semantics across `cargo_layout`, `ConfigLayers`,
/// and `ProjectFacts::config_moves_yard`.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub(crate) enum CachedConfig {
    /// File does not exist (`NotFound`).
    Missing,
    /// Path is a directory (or symlink to a directory): skipped by `cargo_layout`
    /// and `ConfigLayers`, treated as fail-closed (`Unknown`) by `config_moves_yard`.
    Dir,
    /// Stat, symlink, or read failure: fail-closed in `cargo_layout` and
    /// `config_moves_yard`, skipped by `ConfigLayers`.
    Unreadable,
    /// Readable file that failed `toml_edit::DocumentMut` parsing: fail-closed in
    /// `cargo_layout` and `config_moves_yard`, skipped by `ConfigLayers`.
    InvalidToml,
    /// Successfully parsed TOML document along with the exact raw bytes read from disk.
    Parsed {
        doc: DocumentMut,
        #[cfg_attr(windows, allow(dead_code))]
        raw: Vec<u8>,
    },
}

fn load_cached_config(cfg: &Path) -> CachedConfig {
    let meta = match std::fs::symlink_metadata(cfg) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return CachedConfig::Missing,
        Err(_) => return CachedConfig::Unreadable,
        Ok(m) => m,
    };
    if meta.is_dir() {
        return CachedConfig::Dir;
    }
    if meta.file_type().is_symlink() {
        match std::fs::metadata(cfg) {
            Ok(target) if target.is_file() => {}
            Ok(target) if target.is_dir() => return CachedConfig::Dir,
            _ => return CachedConfig::Unreadable,
        }
    } else if !meta.is_file() {
        return CachedConfig::Unreadable;
    }
    let Ok(raw) = std::fs::read(cfg) else {
        return CachedConfig::Unreadable;
    };
    let Ok(text) = std::str::from_utf8(&raw) else {
        return CachedConfig::Unreadable;
    };
    match text.parse::<DocumentMut>() {
        Ok(doc) => CachedConfig::Parsed { doc, raw },
        Err(_) => CachedConfig::InvalidToml,
    }
}

/// Existing Cargo config files discovered once from `canon_cwd` ancestors and
/// `CARGO_HOME`, in Cargo's precedence order (nearest ancestor first, `config.toml`
/// before `config`, then `CARGO_HOME`), with lazily cached parsed TOML documents
/// so each config file is read and parsed at most once across `cargo_layout`,
/// `ConfigLayers`, and `ProjectFacts::config_moves_yard`.
#[derive(Clone, Debug)]
pub(crate) struct DiscoveredConfigs {
    pub canon_cwd: PathBuf,
    /// `(config_path, owning_ancestor_dir)` for `.cargo/config{,.toml}` entries.
    /// Non-`NotFound` stat errors are retained so `config_moves_yard` stays fail-closed.
    pub ancestor_files: Vec<(PathBuf, PathBuf)>,
    /// `$CARGO_HOME/config{,.toml}` entries (same fail-closed rule).
    pub home_files: Vec<PathBuf>,
    /// Combined paths in Cargo's exact precedence order for `ConfigLayers` / `CastRequest`.
    /// Indices `0..ancestor_files.len()` match `ancestor_files`, and
    /// `ancestor_files.len()..all_files.len()` match `home_files`.
    pub all_files: Vec<PathBuf>,
    /// Lazily populated parsed config cache, parallel to `all_files`.
    cached: Vec<std::cell::OnceCell<CachedConfig>>,
}

impl DiscoveredConfigs {
    pub(crate) fn gather(canon_cwd: &Path, cargo_home: Option<&Path>) -> Self {
        let mut ancestor_files = Vec::new();
        let mut home_files = Vec::new();
        let mut all_files = Vec::new();
        for anc in canon_cwd.ancestors() {
            let dot_cargo = anc.join(".cargo");
            match std::fs::symlink_metadata(&dot_cargo) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                _ => {}
            }
            for leaf in CONFIG_LEAVES {
                let cfg = dot_cargo.join(leaf);
                match std::fs::symlink_metadata(&cfg) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    _ => {
                        ancestor_files.push((cfg.clone(), anc.to_path_buf()));
                        all_files.push(cfg);
                    }
                }
            }
        }
        if let Some(home) = cargo_home {
            for leaf in CONFIG_LEAVES {
                let cfg = home.join(leaf);
                match std::fs::symlink_metadata(&cfg) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    _ => {
                        home_files.push(cfg.clone());
                        all_files.push(cfg);
                    }
                }
            }
        }
        let cached = vec![std::cell::OnceCell::new(); all_files.len()];
        Self {
            canon_cwd: canon_cwd.to_path_buf(),
            ancestor_files,
            home_files,
            all_files,
            cached,
        }
    }

    /// Reads and parses `all_files[idx]` at most once, invoking `f` with the cached entry.
    pub(crate) fn with_cached_config<R>(&self, idx: usize, f: impl FnOnce(&CachedConfig) -> R) -> R {
        let entry = self.cached[idx].get_or_init(|| load_cached_config(&self.all_files[idx]));
        f(entry)
    }

    /// Clones every successfully parsed TOML document in Cargo's precedence order.
    pub(crate) fn parsed_docs(&self) -> Vec<DocumentMut> {
        let mut docs = Vec::with_capacity(self.all_files.len());
        for idx in 0..self.all_files.len() {
            if let Some(doc) = self.with_cached_config(idx, |entry| match entry {
                CachedConfig::Parsed { doc, .. } => Some(doc.clone()),
                _ => None,
            }) {
                docs.push(doc);
            }
        }
        docs
    }

    /// Returns already-read `(path, raw_bytes)` pairs in Cargo's exact precedence order
    /// when every discovered slot is already loaded and unambiguously known (`Missing` /
    /// `Dir` skipped; `Parsed` included verbatim). Returns `None` if any slot is still
    /// unloaded, `Unreadable`, or `InvalidToml` so callers fall back to reading disk.
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn raw_config_contents(&self) -> Option<Vec<(PathBuf, Vec<u8>)>> {
        let mut out = Vec::with_capacity(self.all_files.len());
        for (path, cell) in self.all_files.iter().zip(self.cached.iter()) {
            match cell.get()? {
                CachedConfig::Missing | CachedConfig::Dir => {}
                CachedConfig::Parsed { raw, .. } => out.push((path.clone(), raw.clone())),
                CachedConfig::Unreadable | CachedConfig::InvalidToml => return None,
            }
        }
        Some(out)
    }
}

/// Toolchain and optional pre-resolved `cargo` executable for ambiguous layout probes.
#[derive(Clone, Copy, Default)]
pub(crate) struct ProbeCargo<'a> {
    pub toolchain: Option<&'a str>,
    pub cargo_bin: Option<&'a Path>,
}

/// Like [`cargo_layout_for_build`], also returning the parsed `<tree_top>/Cargo.toml`
/// and any [`DiscoveredConfigs`] gathered while resolving `target-dir`, so downstream
/// `ConfigLayers`, `ProjectFacts`, and `CastRequest` skip duplicate ancestor walks.
pub(crate) fn cargo_layout_for_build_full(
    dir: &Path,
    cwd: &Path,
    words: &[OsString],
    env: &ConductorEnv,
    cargo_home: Option<&Path>,
    probe: ProbeCargo<'_>,
    timeout: Duration,
) -> (Option<CargoLayout>, Option<DocumentMut>, Option<DiscoveredConfigs>) {
    let (fast, manifest, discovered) = fast_cargo_layout_with_manifest(dir, cwd, words, env, cargo_home);
    match fast {
        FastLayout::Resolved(layout) => (Some(layout), manifest, discovered),
        FastLayout::NotAProject => (None, None, discovered),
        FastLayout::Ambiguous => {
            let home = env
                .present_value(names::HOME)
                .map(PathBuf::from)
                .unwrap_or_else(whizzler_depot::home_base);
            let layout = cargo_layout_ambiguous_with_probe(&home, dir, cwd, words, env, probe.toolchain, || {
                let meta = cargo_metadata_with_cargo(dir, probe.toolchain, probe.cargo_bin, timeout)?;
                layout_from_metadata(&meta)
            });
            (layout, None, discovered)
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum FastLayout {
    Resolved(CargoLayout),
    NotAProject,
    Ambiguous,
}

/// Windows `MAX_PATH` stripping ceiling in UTF-16 code units: paths whose stripped
/// length reaches or exceeds this threshold keep their `\\?\` verbatim prefix so
/// deep `target/...` trees and leaf suffixes (`.wzid`, `.tmp`) never trip legacy
/// 260-char limits on hosts without `LongPathsEnabled`.
#[cfg(windows)]
const WINDOWS_STRIP_VERBATIM_MAX_UTF16: usize = 240;

#[cfg(windows)]
fn strip_verbatim_raw(path: &Path) -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::path::Prefix;

    let mut comps = path.components();
    let Some(Component::Prefix(prefix)) = comps.next() else {
        return None;
    };
    let mut raw = match prefix.kind() {
        Prefix::VerbatimDisk(drive) => OsString::from(format!("{}:", drive as char)),
        Prefix::VerbatimUNC(server, share) => {
            let mut unc = OsString::from(r"\\");
            unc.push(server);
            unc.push(r"\");
            unc.push(share);
            unc
        }
        _ => return None,
    };
    if matches!(comps.clone().next(), Some(Component::RootDir)) {
        comps.next();
        raw.push(r"\");
    }
    let mut out = PathBuf::from(raw);
    for comp in comps {
        out.push(comp.as_os_str());
    }
    Some(out)
}

/// Strips a Windows verbatim prefix (`\\?\X:\...` -> `X:\...`,
/// `\\?\UNC\server\share\...` -> `\\server\share\...`) when the stripped path is
/// safely shorter than Windows `MAX_PATH` (`< 240` UTF-16 code units). Preserves
/// `\\?\` for longer paths so deep `target/debug/build/...` paths never hit
/// `ERROR_PATH_NOT_FOUND` on Windows hosts without `LongPathsEnabled`. No-op on
/// other platforms and non-verbatim paths.
pub(crate) fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        if let Some(stripped) = strip_verbatim_raw(&path)
            && stripped.as_os_str().encode_wide().count() < WINDOWS_STRIP_VERBATIM_MAX_UTF16
        {
            return stripped;
        }
        path
    }
    #[cfg(not(windows))]
    {
        path
    }
}

/// Canonicalizes `path` (or its longest existing ancestor when `path` does not exist yet)
/// and strips any Windows verbatim (`\\?\`) prefix. Resolves 8.3 short paths on Windows.
pub(crate) fn canonical_clean(path: &Path) -> PathBuf {
    if let Ok(real) = std::fs::canonicalize(path) {
        return strip_verbatim_prefix(real);
    }
    for anc in path.ancestors().skip(1) {
        if anc.as_os_str().is_empty() {
            break;
        }
        if let Ok(real) = std::fs::canonicalize(anc) {
            let base = strip_verbatim_prefix(real);
            return match path.strip_prefix(anc) {
                Ok(rest) if !rest.as_os_str().is_empty() => base.join(rest),
                _ => base,
            };
        }
    }
    strip_verbatim_prefix(path.to_path_buf())
}

/// Prefix check tolerant of Windows `\\?\` verbatim prefixes (including long paths
/// that preserve `\\?\`) and 8.3 short vs long paths.
pub(crate) fn path_starts_with(path: &Path, base: &Path) -> bool {
    if path.starts_with(base) {
        return true;
    }
    let p = canonical_clean(path);
    let b = canonical_clean(base);
    if p.starts_with(&b) {
        return true;
    }
    #[cfg(windows)]
    {
        let p_norm = strip_verbatim_raw(&p).unwrap_or(p);
        let b_norm = strip_verbatim_raw(&b).unwrap_or(b);
        p_norm.starts_with(&b_norm)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(test)]
fn fast_cargo_layout(dir: &Path, cwd: &Path, words: &[OsString], env: &ConductorEnv) -> FastLayout {
    let cargo_home = cargo_home_of(env);
    fast_cargo_layout_with_manifest(dir, cwd, words, env, cargo_home.as_deref()).0
}

fn fast_cargo_layout_with_manifest(
    dir: &Path,
    cwd: &Path,
    words: &[OsString],
    env: &ConductorEnv,
    cargo_home: Option<&Path>,
) -> (FastLayout, Option<DocumentMut>, Option<DiscoveredConfigs>) {
    // Custom manifest filenames (anything other than Cargo.toml) defer to `cargo metadata`.
    if let Some(mp) = option_values(words, "--manifest-path", None).pop()
        && Path::new(&mp).file_name().and_then(|n| n.to_str()) != Some("Cargo.toml")
    {
        return (FastLayout::Ambiguous, None, None);
    }

    let Ok(start_dir) = std::fs::canonicalize(dir).map(strip_verbatim_prefix) else {
        return (FastLayout::NotAProject, None, None);
    };
    if !start_dir.is_dir() {
        return (FastLayout::NotAProject, None, None);
    }

    let Some(manifest_dir) = start_dir.ancestors().find(|a| a.join("Cargo.toml").is_file()).map(Path::to_path_buf) else {
        return (FastLayout::NotAProject, None, None);
    };

    let (tree_top, root_doc) = match locate_tree_top(&manifest_dir) {
        Some((root, doc)) => (strip_verbatim_prefix(root), doc),
        None => return (FastLayout::Ambiguous, None, None),
    };

    let canon_cwd = if cwd == dir {
        start_dir
    } else {
        std::fs::canonicalize(cwd)
            .map(strip_verbatim_prefix)
            .unwrap_or_else(|_| strip_verbatim_prefix(cwd.to_path_buf()))
    };
    let (yard_opt, discovered) = resolve_target_dir(&tree_top, &canon_cwd, words, env, cargo_home);
    let yard = match yard_opt {
        Some(yard) => strip_verbatim_prefix(yard),
        None => return (FastLayout::Ambiguous, None, discovered),
    };

    (FastLayout::Resolved(CargoLayout { yard, tree_top }), Some(root_doc), discovered)
}

fn load_toml_doc(file: &Path) -> Option<DocumentMut> {
    let raw = std::fs::read_to_string(file).ok()?;
    raw.parse::<DocumentMut>().ok()
}

/// Resolves the workspace root for `leaf_dir` along with its parsed `Cargo.toml`,
/// returning `None` when ambiguous.
fn locate_tree_top(leaf_dir: &Path) -> Option<(PathBuf, DocumentMut)> {
    let leaf_doc = load_toml_doc(&leaf_dir.join("Cargo.toml"))?;
    if leaf_doc.contains_key("workspace") {
        return Some((leaf_dir.to_path_buf(), leaf_doc));
    }
    let pkg_table = leaf_doc.get("package")?.as_table_like()?;
    if let Some(ws_item) = pkg_table.get("workspace") {
        let explicit_ws = ws_item.as_str()?;
        let resolved = strip_verbatim_prefix(std::fs::canonicalize(leaf_dir.join(explicit_ws)).ok()?);
        let parent_doc = load_toml_doc(&resolved.join("Cargo.toml"))?;
        return parent_doc.contains_key("workspace").then_some((resolved, parent_doc));
    }

    // Search parent directories for an enclosing `[workspace]` manifest.
    for ancestor in leaf_dir.ancestors().skip(1) {
        let toml_path = ancestor.join("Cargo.toml");
        if !toml_path.is_file() {
            continue;
        }
        let anc_doc = load_toml_doc(&toml_path)?;
        let Some(ws_item) = anc_doc.get("workspace") else {
            continue;
        };
        let rel_path = leaf_dir.strip_prefix(ancestor).ok()?;
        return match check_workspace_membership(ws_item, rel_path) {
            Membership::Excluded => Some((leaf_dir.to_path_buf(), leaf_doc)),
            Membership::Member => Some((ancestor.to_path_buf(), anc_doc)),
            Membership::Ambiguous => None,
        };
    }

    Some((leaf_dir.to_path_buf(), leaf_doc))
}

enum Membership {
    Member,
    Excluded,
    Ambiguous,
}

fn check_workspace_membership(ws: &Item, rel: &Path) -> Membership {
    // Check `exclude` first.
    if let Some(excludes) = ws.get("exclude").and_then(Item::as_array) {
        for item in excludes.iter() {
            let Some(pat) = item.as_str() else {
                return Membership::Ambiguous;
            };
            match match_pattern(pat, rel, true) {
                PatternMatch::Matched => return Membership::Excluded,
                PatternMatch::NotMatched => {}
                PatternMatch::Ambiguous => return Membership::Ambiguous,
            }
        }
    }

    // Check `members`.
    let Some(members) = ws.get("members").and_then(Item::as_array) else {
        return Membership::Ambiguous;
    };
    let mut saw_ambiguous = false;
    for item in members.iter() {
        let Some(pat) = item.as_str() else {
            return Membership::Ambiguous;
        };
        match match_pattern(pat, rel, false) {
            PatternMatch::Matched => return Membership::Member,
            PatternMatch::NotMatched => {}
            PatternMatch::Ambiguous => saw_ambiguous = true,
        }
    }
    if saw_ambiguous {
        Membership::Ambiguous
    } else {
        // Not listed in `members` (could be an implicit path-dep member or a Cargo error):
        // defer to `cargo metadata` for exact semantics.
        Membership::Ambiguous
    }
}

enum PatternMatch {
    Matched,
    NotMatched,
    Ambiguous,
}

fn normalize_rel(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(c) => out.push(c),
            Component::ParentDir => {
                out.pop();
            }
            Component::RootDir | Component::Prefix(_) => out.push(comp.as_os_str()),
        }
    }
    out
}

/// Matches a workspace member/exclude pattern against `rel` (relative to workspace root).
/// Handles exact paths and single-level `<prefix>/*` (or `*`) globs; complex globs
/// return `PatternMatch::Ambiguous` to trigger the `cargo metadata` fallback.
fn match_pattern(raw_pat: &str, rel: &Path, match_prefix_dir: bool) -> PatternMatch {
    let pat = raw_pat.trim().trim_start_matches("./").trim_end_matches('/');
    if !pat.contains(['*', '?', '[']) {
        let pat_path = normalize_rel(Path::new(pat));
        let rel_norm = normalize_rel(rel);
        if rel_norm == pat_path || (match_prefix_dir && rel_norm.starts_with(&pat_path)) {
            return PatternMatch::Matched;
        }
        return PatternMatch::NotMatched;
    }
    if pat == "*" {
        let rel_norm = normalize_rel(rel);
        let count = rel_norm.components().count();
        if count == 1 || (match_prefix_dir && count >= 1) {
            return PatternMatch::Matched;
        }
        return PatternMatch::NotMatched;
    }
    if let Some(prefix) = pat.strip_suffix("/*")
        && !prefix.contains(['*', '?', '['])
    {
        let prefix_path = normalize_rel(Path::new(prefix));
        let rel_norm = normalize_rel(rel);
        if let Ok(rest) = rel_norm.strip_prefix(&prefix_path) {
            let count = rest.components().count();
            if count == 1 || (match_prefix_dir && count >= 1) {
                return PatternMatch::Matched;
            }
        }
        return PatternMatch::NotMatched;
    }
    PatternMatch::Ambiguous
}

enum TargetDirEntry<'a> {
    Absent,
    Value(&'a str),
    Invalid,
}

fn target_dir_in(doc: &DocumentMut) -> TargetDirEntry<'_> {
    match doc.get("build").and_then(|b| b.get("target-dir")) {
        None => TargetDirEntry::Absent,
        Some(item) => match item.as_str() {
            Some(s) => TargetDirEntry::Value(s),
            None => TargetDirEntry::Invalid,
        },
    }
}

enum ConfigLookup {
    Continue,
    Found(PathBuf),
    Ambiguous,
}

fn resolve_target_dir(
    tree_top: &Path,
    canon_cwd: &Path,
    words: &[OsString],
    env: &ConductorEnv,
    cargo_home: Option<&Path>,
) -> (Option<PathBuf>, Option<DiscoveredConfigs>) {
    // 1. CLI `--target-dir`
    if let Some(td) = option_values(words, "--target-dir", None).pop() {
        return (Some(resolve_path_against(canon_cwd, Path::new(&td))), None);
    }
    // 2. `CARGO_TARGET_DIR`
    if let Some(td) = env.present_value(names::CARGO_TARGET_DIR) {
        return (Some(resolve_path_against(canon_cwd, Path::new(td))), None);
    }
    // 3. `--config` CLI flags (higher priority than `CARGO_BUILD_TARGET_DIR`; later overrides earlier)
    let config_args = option_values(words, "--config", None);
    for value in config_args.into_iter().rev() {
        let file = resolve_path_against(canon_cwd, Path::new(&value));
        let (doc, base_dir) = if file.is_file() {
            let Some(doc) = load_toml_doc(&file) else { return (None, None) };
            // Cargo `ConfigRelativePath` for a config file resolves relative to its
            // grandparent directory (the parent of `.cargo/config.toml`).
            let grandparent = file.parent().and_then(Path::parent);
            (doc, grandparent)
        } else {
            let Ok(doc) = value.parse::<DocumentMut>() else { return (None, None) };
            (doc, Some(canon_cwd))
        };
        match target_dir_in(&doc) {
            TargetDirEntry::Value(td) => {
                let td_path = Path::new(td);
                if td_path.is_absolute() {
                    return (Some(normalize_abs_or_rel(td_path)), None);
                }
                let Some(base) = base_dir else { return (None, None) };
                return (Some(resolve_path_against(base, td_path)), None);
            }
            TargetDirEntry::Invalid => return (None, None),
            TargetDirEntry::Absent => {}
        }
    }
    // 4. `CARGO_BUILD_TARGET_DIR`
    if let Some(td) = env.present_value(names::CARGO_BUILD_TARGET_DIR) {
        return (Some(resolve_path_against(canon_cwd, Path::new(td))), None);
    }
    let configs = DiscoveredConfigs::gather(canon_cwd, cargo_home);
    // 5. `.cargo/config.toml` / `.cargo/config` walking up from `cwd`
    for (idx, (_cfg, anc)) in configs.ancestor_files.iter().enumerate() {
        let lookup = configs.with_cached_config(idx, |entry| match entry {
            CachedConfig::Missing | CachedConfig::Dir => ConfigLookup::Continue,
            CachedConfig::Unreadable | CachedConfig::InvalidToml => ConfigLookup::Ambiguous,
            CachedConfig::Parsed { doc, .. } => match target_dir_in(doc) {
                TargetDirEntry::Value(td) => ConfigLookup::Found(resolve_path_against(anc, Path::new(td))),
                TargetDirEntry::Invalid => ConfigLookup::Ambiguous,
                TargetDirEntry::Absent => ConfigLookup::Continue,
            },
        });
        match lookup {
            ConfigLookup::Continue => {}
            ConfigLookup::Found(path) => return (Some(path), Some(configs)),
            ConfigLookup::Ambiguous => return (None, Some(configs)),
        }
    }
    // 6. `$CARGO_HOME/config.toml` / `$CARGO_HOME/config`
    if let Some(home) = cargo_home {
        let home_offset = configs.ancestor_files.len();
        for (i, _cfg) in configs.home_files.iter().enumerate() {
            let lookup = configs.with_cached_config(home_offset + i, |entry| match entry {
                CachedConfig::Missing | CachedConfig::Dir => ConfigLookup::Continue,
                CachedConfig::Unreadable | CachedConfig::InvalidToml => ConfigLookup::Ambiguous,
                CachedConfig::Parsed { doc, .. } => match target_dir_in(doc) {
                    TargetDirEntry::Value(td) => {
                        let td_path = Path::new(td);
                        if td_path.is_absolute() {
                            ConfigLookup::Found(normalize_abs_or_rel(td_path))
                        } else {
                            match home.parent() {
                                Some(base) => ConfigLookup::Found(resolve_path_against(base, td_path)),
                                None => ConfigLookup::Ambiguous,
                            }
                        }
                    }
                    TargetDirEntry::Invalid => ConfigLookup::Ambiguous,
                    TargetDirEntry::Absent => ConfigLookup::Continue,
                },
            });
            match lookup {
                ConfigLookup::Continue => {}
                ConfigLookup::Found(path) => return (Some(path), Some(configs)),
                ConfigLookup::Ambiguous => return (None, Some(configs)),
            }
        }
    }
    // 7. Default `<workspace_root>/target`
    (Some(tree_top.join("target")), Some(configs))
}

fn resolve_path_against(base: &Path, path: &Path) -> PathBuf {
    let joined = if path.is_absolute() { path.to_path_buf() } else { base.join(path) };
    normalize_abs_or_rel(&joined)
}

fn normalize_abs_or_rel(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => out.push(comp.as_os_str()),
            },
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// The parsed `cargo metadata --no-deps --format-version 1` of `dir`.
/// Cargo is `WHIZZLER_PIN_CARGO`, else `<sysroot>/bin/cargo` for the active toolchain,
/// else `cargo` on `PATH`, with `+toolchain` as `RUSTUP_TOOLCHAIN`.
pub fn cargo_metadata(dir: &Path, toolchain: Option<&str>, timeout: Duration) -> Option<serde_json::Value> {
    cargo_metadata_with_cargo(dir, toolchain, None, timeout)
}

fn cargo_metadata_with_cargo(
    dir: &Path,
    toolchain: Option<&str>,
    cargo_bin: Option<&Path>,
    timeout: Duration,
) -> Option<serde_json::Value> {
    let mut env = user_child_env();
    let cargo = cargo_bin
        .map(Path::to_path_buf)
        .or_else(|| super::rustup::resolve_cargo_executable(dir, toolchain, &env, timeout))
        .unwrap_or_else(|| PathBuf::from("cargo"));
    if let Some(name) = toolchain {
        env.set(names::RUSTUP_TOOLCHAIN, name);
    }
    let mut cmd = Command::new(cargo);
    cmd.args(["metadata", "--no-deps", "--format-version", "1"]).current_dir(dir);
    env.apply(&mut cmd);
    let out = run_bounded(&mut cmd, timeout).ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice(&out.stdout).ok()
}

/// `target_directory` and `workspace_root` of a metadata document (canonicalizing
/// `workspace_root` when it exists on disk so downstream prefix checks stay consistent).
pub fn layout_from_metadata(meta: &serde_json::Value) -> Option<CargoLayout> {
    let yard = meta.get("target_directory")?.as_str()?;
    let tree_top = meta.get("workspace_root")?.as_str()?;
    let tree_top = std::fs::canonicalize(tree_top)
        .map(strip_verbatim_prefix)
        .unwrap_or_else(|_| PathBuf::from(tree_top));
    Some(CargoLayout { yard: PathBuf::from(yard), tree_top })
}

/// The manifest directories of the workspace members (for `live`'s watcher).
pub fn member_homes(meta: &serde_json::Value) -> Vec<PathBuf> {
    meta.get("packages")
        .and_then(|p| p.as_array())
        .map(|packages| {
            packages
                .iter()
                .filter_map(|p| p.get("manifest_path")?.as_str())
                .filter_map(|m| Path::new(m).parent().map(Path::to_path_buf))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cargo_layout_reads_target_dir_and_workspace_root() {
        let meta = serde_json::json!({
            "target_directory": "/w/target",
            "workspace_root": "/w",
            "packages": [{"manifest_path": "/w/app/Cargo.toml"}, {"manifest_path": "/w/lib/Cargo.toml"}]
        });
        let layout = layout_from_metadata(&meta).unwrap();
        assert_eq!(layout.yard, PathBuf::from("/w/target"));
        assert_eq!(layout.tree_top, PathBuf::from("/w"));
        assert_eq!(member_homes(&meta), vec![PathBuf::from("/w/app"), PathBuf::from("/w/lib")]);
        assert_eq!(layout_from_metadata(&serde_json::json!({})), None);
    }

    #[test]
    fn cargo_layout_is_none_outside_a_project() {
        let dir = std::env::temp_dir().join(format!("wz-layout-none-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(cargo_layout(&dir, None, LAYOUT_PROBE_SPAN), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_cargo_layout_resolves_standalone_workspace_member_excluded_and_target_dirs() {
        let base = crate::chores::burrow::scratch_den("fast-layout");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("ws/Cargo.toml", b"[workspace]\nmembers = [\"crates/*\", \"app\"]\nexclude = [\"crates/excluded\"]\n"),
                ("ws/crates/foo/Cargo.toml", b"[package]\nname = \"foo\"\nversion = \"0.1.0\"\n"),
                ("ws/crates/excluded/Cargo.toml", b"[package]\nname = \"excluded\"\nversion = \"0.1.0\"\n"),
                ("ws/app/Cargo.toml", b"[package]\nname = \"app\"\nversion = \"0.1.0\"\n"),
                ("solo/Cargo.toml", b"[package]\nname = \"solo\"\nversion = \"0.1.0\"\n"),
                ("solo/.cargo/config.toml", b"[build]\ntarget-dir = \"custom-target\"\n"),
                ("ambig/Cargo.toml", b"[workspace]\nmembers = [\"a/**/b\"]\n"),
                ("ambig/a/x/b/Cargo.toml", b"[package]\nname = \"b\"\nversion = \"0.1.0\"\n"),
            ],
        );
        let canon_base = strip_verbatim_prefix(std::fs::canonicalize(&base).unwrap());
        let empty_env = ConductorEnv::seeded_with([]);

        // Workspace member via glob (`crates/*`)
        assert_eq!(
            fast_cargo_layout(&base.join("ws/crates/foo"), &base.join("ws/crates/foo"), &[], &empty_env),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("ws/target"),
                tree_top: canon_base.join("ws"),
            })
        );

        // Excluded sub-crate resolves to itself
        assert_eq!(
            fast_cargo_layout(&base.join("ws/crates/excluded"), &base.join("ws/crates/excluded"), &[], &empty_env),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("ws/crates/excluded/target"),
                tree_top: canon_base.join("ws/crates/excluded"),
            })
        );

        // `.cargo/config.toml` `[build] target-dir`
        assert_eq!(
            fast_cargo_layout(&base.join("solo"), &base.join("solo"), &[], &empty_env),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("solo/custom-target"),
                tree_top: canon_base.join("solo"),
            })
        );

        // `CARGO_TARGET_DIR` overrides `.cargo/config.toml`
        let env_td = ConductorEnv::seeded_with([(OsString::from(names::CARGO_TARGET_DIR), OsString::from("env-target"))]);
        assert_eq!(
            fast_cargo_layout(&base.join("solo"), &base.join("solo"), &[], &env_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("solo/env-target"),
                tree_top: canon_base.join("solo"),
            })
        );

        // `--target-dir` overrides `CARGO_TARGET_DIR`
        let cli_words = vec![OsString::from("--target-dir"), OsString::from("cli-target")];
        assert_eq!(
            fast_cargo_layout(&base.join("solo"), &base.join("solo"), &cli_words, &env_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("solo/cli-target"),
                tree_top: canon_base.join("solo"),
            })
        );

        // Complex `**` glob returns Ambiguous (triggers `cargo metadata` fallback)
        assert_eq!(
            fast_cargo_layout(&base.join("ambig/a/x/b"), &base.join("ambig/a/x/b"), &[], &empty_env),
            FastLayout::Ambiguous
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn fast_cargo_layout_config_precedence_relative_bases_and_hardening() {
        let base = crate::chores::burrow::scratch_den("fast-layout-prec");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("proj/Cargo.toml", b"[package]\nname = \"proj\"\nversion = \"0.1.0\"\n"),
                ("proj/sub/cfg.toml", b"[build]\ntarget-dir = \"from-file\"\n"),
                ("home/cargo/config.toml", b"[build]\ntarget-dir = \"from-home\"\n"),
                ("bad_ws/Cargo.toml", b"[package]\nname = \"bad\"\nversion = \"0.1.0\"\nworkspace = 123\n"),
                ("bad_td/Cargo.toml", b"[package]\nname = \"badtd\"\nversion = \"0.1.0\"\n"),
                ("bad_td/.cargo/config.toml", b"[build]\ntarget-dir = 42\n"),
            ],
        );
        let canon_base = strip_verbatim_prefix(std::fs::canonicalize(&base).unwrap());
        let proj = base.join("proj");

        // `--config` beats `CARGO_BUILD_TARGET_DIR` (inline resolves against cwd).
        let env_build_td = ConductorEnv::seeded_with([
            (OsString::from(names::CARGO_BUILD_TARGET_DIR), OsString::from("from-build-env")),
            (OsString::from(names::CARGO_HOME), canon_base.join("home/cargo").into_os_string()),
        ]);
        let inline_cfg = vec![OsString::from("--config"), OsString::from("build.target-dir=\"from-inline\"")];
        assert_eq!(
            fast_cargo_layout(&proj, &proj, &inline_cfg, &env_build_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("proj/from-inline"),
                tree_top: canon_base.join("proj"),
            })
        );

        // `--config <file>` resolves relative `build.target-dir` against file's grandparent (`proj`).
        let file_cfg = vec![OsString::from("--config"), OsString::from("sub/cfg.toml")];
        assert_eq!(
            fast_cargo_layout(&proj, &proj, &file_cfg, &env_build_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("proj/from-file"),
                tree_top: canon_base.join("proj"),
            })
        );

        // Without `--config`, `CARGO_BUILD_TARGET_DIR` beats `$CARGO_HOME/config.toml`.
        assert_eq!(
            fast_cargo_layout(&proj, &proj, &[], &env_build_td),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("proj/from-build-env"),
                tree_top: canon_base.join("proj"),
            })
        );

        // `$CARGO_HOME/config.toml` resolves relative `build.target-dir` against `CARGO_HOME.parent()`.
        let env_home_only = ConductorEnv::seeded_with([(OsString::from(names::CARGO_HOME), canon_base.join("home/cargo").into_os_string())]);
        assert_eq!(
            fast_cargo_layout(&proj, &proj, &[], &env_home_only),
            FastLayout::Resolved(CargoLayout {
                yard: canon_base.join("home/from-home"),
                tree_top: canon_base.join("proj"),
            })
        );

        // Non-string `package.workspace` and non-string `build.target-dir` return Ambiguous.
        let empty_env = ConductorEnv::seeded_with([]);
        assert_eq!(fast_cargo_layout(&base.join("bad_ws"), &base.join("bad_ws"), &[], &empty_env), FastLayout::Ambiguous);
        assert_eq!(fast_cargo_layout(&base.join("bad_td"), &base.join("bad_td"), &[], &empty_env), FastLayout::Ambiguous);

        // `normalize_abs_or_rel` never pops `RootDir` on `/..`.
        assert_eq!(normalize_abs_or_rel(Path::new("/../../tmp/x")), PathBuf::from("/tmp/x"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(windows)]
    #[test]
    fn windows_strip_verbatim_and_metadata_consistency() {
        let cases = [
            (r"\\?\D:\Repos\whizzler", r"D:\Repos\whizzler"),
            (r"\\?\D:\", r"D:\"),
            (r"\\?\UNC\server\share\dir\file.rs", r"\\server\share\dir\file.rs"),
            (r"\\?\UNC\server\share\", r"\\server\share\"),
            (r"D:\plain\path", r"D:\plain\path"),
        ];
        for (input, wanted) in cases {
            assert_eq!(strip_verbatim_prefix(PathBuf::from(input)), PathBuf::from(wanted), "input={input}");
        }

        let base = crate::chores::burrow::scratch_den("fast-layout-win-meta");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("ws/Cargo.toml", b"[workspace]\nmembers = [\"app\"]\n"),
                ("ws/app/Cargo.toml", b"[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
                ("ws/app/src/main.rs", b"fn main() {}\n"),
            ],
        );
        let app_dir = base.join("ws/app");
        let empty_env = ConductorEnv::seeded_with([]);
        let FastLayout::Resolved(fast) = fast_cargo_layout(&app_dir, &app_dir, &[], &empty_env) else {
            panic!("expected fast_cargo_layout to resolve");
        };
        assert!(!fast.tree_top.to_string_lossy().starts_with(r"\\?\"), "tree_top kept verbatim prefix: {:?}", fast.tree_top);
        assert!(!fast.yard.to_string_lossy().starts_with(r"\\?\"), "yard kept verbatim prefix: {:?}", fast.yard);

        if let Some(meta) = cargo_metadata(&app_dir, None, LAYOUT_PROBE_SPAN).and_then(|m| layout_from_metadata(&m)) {
            assert_eq!(canonical_clean(&fast.tree_top), canonical_clean(&meta.tree_top));
            assert_eq!(canonical_clean(&fast.yard), canonical_clean(&meta.yard));
        }

        // Non-existent child under an existing directory still resolves 8.3/verbatim ancestors.
        let missing = base.join("ws/target/debug/deps");
        assert!(path_starts_with(&missing, &fast.yard));
        assert!(path_starts_with(&app_dir, &fast.tree_top));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(windows)]
    #[test]
    fn windows_strip_verbatim_preserves_long_paths() {
        // Exact boundary: 239 UTF-16 code units strips cleanly; 240 preserves `\\?\`.
        let drive_prefix_len = r"D:\".len();
        let under_leaf = "a".repeat(WINDOWS_STRIP_VERBATIM_MAX_UTF16 - 1 - drive_prefix_len);
        let under_verbatim = format!(r"\\?\D:\{under_leaf}");
        let under_plain = format!(r"D:\{under_leaf}");
        assert_eq!(under_plain.encode_utf16().count(), WINDOWS_STRIP_VERBATIM_MAX_UTF16 - 1);
        assert_eq!(strip_verbatim_prefix(PathBuf::from(&under_verbatim)), PathBuf::from(&under_plain));

        let at_leaf = "a".repeat(WINDOWS_STRIP_VERBATIM_MAX_UTF16 - drive_prefix_len);
        let at_verbatim = format!(r"\\?\D:\{at_leaf}");
        assert_eq!(format!(r"D:\{at_leaf}").encode_utf16().count(), WINDOWS_STRIP_VERBATIM_MAX_UTF16);
        assert_eq!(strip_verbatim_prefix(PathBuf::from(&at_verbatim)), PathBuf::from(&at_verbatim));

        // Deep `target/debug/build/...` drive path and UNC path (>= 240 UTF-16 units) keep `\\?\`.
        let deep_drive = format!(r"\\?\D:\ws\target\debug\build\{}\out\generated.rs", "segment_".repeat(32));
        assert_eq!(strip_verbatim_prefix(PathBuf::from(&deep_drive)), PathBuf::from(&deep_drive));

        let deep_unc = format!(r"\\?\UNC\server\share\target\debug\build\{}\out\lib.rlib", "segment_".repeat(32));
        assert_eq!(strip_verbatim_prefix(PathBuf::from(&deep_unc)), PathBuf::from(&deep_unc));

        // Prefix checks still match a long preserved-`\\?\` path against a short stripped base.
        assert!(path_starts_with(Path::new(&deep_drive), Path::new(r"D:\ws\target")));
    }

    #[test]
    fn ambiguous_cargo_layout_is_cached_and_invalidated_on_manifest_change() {
        use std::cell::Cell;

        let base = crate::chores::burrow::scratch_den("layout-cache");
        let home = base.join("home");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("ws/Cargo.toml", b"[workspace]\nmembers = [\"a/**/b\"]\n"),
                ("ws/a/x/b/Cargo.toml", b"[package]\nname = \"b\"\nversion = \"0.1.0\"\n"),
            ],
        );
        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(30));
        }
        let ws = strip_verbatim_prefix(std::fs::canonicalize(base.join("ws")).unwrap());
        let member = ws.join("a/x/b");
        let expected = CargoLayout { yard: ws.join("target"), tree_top: ws.clone() };
        let env = ConductorEnv::seeded_with([(OsString::from(names::HOME), home.clone().into_os_string())]);
        let calls = Cell::new(0usize);
        let probe = || {
            calls.set(calls.get() + 1);
            Some(expected.clone())
        };

        assert_eq!(
            fast_cargo_layout(&member, &member, &[], &env),
            FastLayout::Ambiguous,
            "fixture must exercise the Ambiguous fallback path"
        );
        // First call probes and writes a `.layout` cache file under `$WHIZZLER_HOME/cache/toolfacts/`.
        let first = cargo_layout_ambiguous_with_probe(&home, &member, &member, &[], &env, None, probe);
        assert_eq!(first.as_ref(), Some(&expected));
        assert_eq!(calls.get(), 1);
        let toolfacts_dir = home.join(LAYOUT_CACHE_AREA).join(LAYOUT_TOOLFACTS_AREA);
        assert!(
            std::fs::read_dir(&toolfacts_dir)
                .unwrap()
                .flatten()
                .any(|e| e.path().extension().is_some_and(|x| x == LAYOUT_CACHE_SUFFIX)),
            "expected a .layout file in {}",
            toolfacts_dir.display()
        );

        // Second call with unchanged manifests hits the cache without probing.
        let second = cargo_layout_ambiguous_with_probe(&home, &member, &member, &[], &env, None, probe);
        assert_eq!(second.as_ref(), Some(&expected));
        assert_eq!(calls.get(), 1);

        // Same-length modification to the member Cargo.toml invalidates the cache.
        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(30));
        }
        std::fs::write(member.join("Cargo.toml"), b"[package]\nname = \"b\"\nversion = \"0.2.0\"\n").unwrap();
        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(30));
        }
        let third = cargo_layout_ambiguous_with_probe(&home, &member, &member, &[], &env, None, probe);
        assert_eq!(third.as_ref(), Some(&expected));
        assert_eq!(calls.get(), 2);

        // Modifying the enclosing workspace Cargo.toml invalidates the cache too.
        std::fs::write(ws.join("Cargo.toml"), b"[workspace]\nmembers = [\"a/**/b\"]\nexclude = []\n").unwrap();
        if !cfg!(target_os = "macos") {
            std::thread::sleep(Duration::from_millis(30));
        }
        let fourth = cargo_layout_ambiguous_with_probe(&home, &member, &member, &[], &env, None, probe);
        assert_eq!(fourth.as_ref(), Some(&expected));
        assert_eq!(calls.get(), 3);

        // WHIZZLER_REPROBE=1 bypasses the cached layout.
        let mut reprobe_env = env.clone();
        reprobe_env.set(names::REPROBE, "1");
        let fifth = cargo_layout_ambiguous_with_probe(&home, &member, &member, &[], &reprobe_env, None, probe);
        assert_eq!(fifth.as_ref(), Some(&expected));
        assert_eq!(calls.get(), 4);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn layout_from_metadata_canonicalizes_symlinked_workspace_root_and_unreadable_dot_cargo_is_ambiguous() {
        use std::os::unix::fs::PermissionsExt;

        let base = crate::chores::burrow::scratch_den("layout-canon-eacces");
        let real = base.join("real/ws");
        std::fs::create_dir_all(&real).unwrap();
        std::fs::write(real.join("Cargo.toml"), b"[package]\nname = \"ws\"\nversion = \"0.1.0\"\n").unwrap();
        let link = base.join("link");
        std::os::unix::fs::symlink(base.join("real"), &link).unwrap();

        let linked_ws = link.join("ws");
        let meta = serde_json::json!({
            "target_directory": linked_ws.join("target").to_str().unwrap(),
            "workspace_root": linked_ws.to_str().unwrap(),
        });
        let layout = layout_from_metadata(&meta).unwrap();
        assert_eq!(layout.tree_top, std::fs::canonicalize(&real).unwrap());

        // Unreadable `.cargo/` dir must fail closed into `FastLayout::Ambiguous`.
        let dot_cargo = real.join(".cargo");
        std::fs::create_dir_all(&dot_cargo).unwrap();
        std::fs::write(dot_cargo.join("config.toml"), b"[build]\ntarget-dir = \"hidden\"\n").unwrap();
        std::fs::set_permissions(&dot_cargo, std::fs::Permissions::from_mode(0o000)).unwrap();
        let locked_out = std::fs::symlink_metadata(dot_cargo.join("config.toml")).is_err();
        if locked_out {
            let empty_env = ConductorEnv::seeded_with([]);
            assert_eq!(
                fast_cargo_layout(&real, &real, &[], &empty_env),
                FastLayout::Ambiguous,
                "unreadable .cargo must fail closed into Ambiguous"
            );
        }
        std::fs::set_permissions(&dot_cargo, std::fs::Permissions::from_mode(0o700)).unwrap();
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn layout_file_mark_populates_inode_stamp_and_detects_same_size_mtime_overwrite() {
        let base = crate::chores::burrow::scratch_den("layout-mark-ntfs");
        let manifest = base.join("Cargo.toml");
        std::fs::write(&manifest, b"[package]\nname = \"a\"\nversion = \"0.1.0\"\n").unwrap();
        let orig_mtime = std::fs::metadata(&manifest).unwrap().modified().unwrap();

        let before = LayoutFileMark::of_path(&manifest, &std::fs::metadata(&manifest).unwrap());
        assert_ne!(before.dev, 0, "dev must be populated: {before:?}");
        assert_ne!(before.ino, 0, "ino must be populated: {before:?}");
        assert!(before.chg_ns > 0, "chg_ns must be populated: {before:?}");

        std::thread::sleep(Duration::from_millis(35));
        std::fs::write(&manifest, b"[package]\nname = \"b\"\nversion = \"0.1.0\"\n").unwrap();
        std::fs::File::options().write(true).open(&manifest).unwrap().set_modified(orig_mtime).unwrap();

        let after = LayoutFileMark::of_path(&manifest, &std::fs::metadata(&manifest).unwrap());
        assert_eq!(after.len, before.len);
        assert_eq!(after.mod_ns, before.mod_ns);
        assert!(after.chg_ns > before.chg_ns, "chg_ns must advance on same-size/same-mtime overwrite");
        assert_ne!(after, before);

        let _ = std::fs::remove_dir_all(&base);
    }
}
