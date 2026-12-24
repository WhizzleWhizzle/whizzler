//! Outside inputs named by build scripts (whole-tree restore must match a cold Cargo
//! build): files named by `rustc-link-arg*` directives, `rerun-if-changed` paths, and
//! the libraries `rustc-link-lib` resolves to in `rustc-link-search` directories that
//! lie outside the work tree, the target directory and the frozen toolchain and
//! registry trees. Anything that cannot be pinned to concrete files makes the tree
//! not castable.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::SystemTime;

use serde_json::Value;

use super::codec::{SeenInput, SeenPrint};
use super::inputs::{matches_volatile_git, print_of_with_seed, volatile_git_paths, StatSeed};
use crate::fsguard::{lexical_normalise, open_unfollowed, read_capped};

const SCRIPT_EXECUTED_REASON: &str = "build-script-executed";
/// Where Cargo keeps a build script's stdout, next to its `out` directory: `output`
/// (classic layout) or `run/stdout` (the newer build-directory layout).
const SCRIPT_OUTPUT_SPOTS: [&str; 2] = ["output", "run/stdout"];
const SCRIPT_OUTPUT_LIMIT_BYTES: u64 = 16 << 20;
const DIRECTIVE_PREFIXES: [&str; 2] = ["cargo::", "cargo:"];
const LINK_ARG_KEYS: [&str; 6] = [
    "rustc-link-arg",
    "rustc-link-arg-bins",
    "rustc-link-arg-tests",
    "rustc-link-arg-examples",
    "rustc-link-arg-benches",
    "rustc-cdylib-link-arg",
];
const SEARCH_KINDS: [&str; 5] = ["native", "dependency", "crate", "framework", "all"];
const FRAMEWORK_KIND: &str = "framework";

/// Where outside inputs are not looked for.
pub(crate) struct FeedScope<'a> {
    pub checkout_top: &'a Path,
    pub yard: &'a Path,
    /// Precomputed covered roots (checkout_top, yard, skip_roots) both as given and canonical.
    covered: Vec<PathBuf>,
}

impl<'a> FeedScope<'a> {
    pub(crate) fn new(checkout_top: &'a Path, yard: &'a Path, skip_roots: &'a [PathBuf]) -> Self {
        let mut covered = Vec::with_capacity((2 + skip_roots.len()) * 2);
        for root in [checkout_top, yard].into_iter().chain(skip_roots.iter().map(PathBuf::as_path)) {
            let owned = root.to_path_buf();
            if !covered.contains(&owned) {
                covered.push(owned);
            }
        }
        let extra: Vec<PathBuf> = covered.iter().filter_map(|c| std::fs::canonicalize(c).ok()).collect();
        for root in extra {
            if !covered.contains(&root) {
                covered.push(root);
            }
        }
        Self { checkout_top, yard, covered }
    }

    /// `true` when `path` lies outside every covered root (as given and canonical).
    fn outside(&self, path: &Path) -> bool {
        if self.covered.iter().any(|root| path.starts_with(root)) {
            return false;
        }
        match std::fs::canonicalize(path) {
            Ok(canonical) => !self.covered.iter().any(|root| canonical.starts_with(root)),
            Err(_) => true,
        }
    }
}

/// One library requested via `rustc-link-lib` (or `-l`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct LinkedLib {
    kind: String,
    name: String,
    verbatim: bool,
}

/// What one build script's output asks of the link and of Cargo's change tracking.
#[derive(Default)]
struct ScriptAsks {
    /// Absolute or relative paths taken from link arguments.
    link_paths: Vec<String>,
    /// `rerun-if-changed` paths (relative ones are below the package).
    watched: Vec<String>,
    /// `(kind, dir)` search directories.
    search: Vec<(String, String)>,
    /// Requested libraries.
    libs: Vec<LinkedLib>,
    /// `rerun-if-env-changed` names.
    env_names: Vec<String>,
}

fn split_kind<'a>(value: &'a str, kinds: &[&str]) -> (&'a str, &'a str) {
    match value.split_once('=') {
        Some((kind, rest)) if kinds.contains(&kind) => (kind, rest),
        _ => ("", value),
    }
}

fn lib_of(value: &str) -> LinkedLib {
    let (kind, verbatim, rest) = match value.split_once('=') {
        Some((kind_part, rest)) => {
            let (kind, mods) = kind_part.split_once(':').map_or((kind_part, ""), |(k, m)| (k, m));
            let verbatim = mods.split(',').any(|m| m == "+verbatim");
            (kind, verbatim, rest)
        }
        None => ("", false, value),
    };
    let name = rest.split(':').next().unwrap_or(rest);
    LinkedLib { kind: kind.to_string(), name: name.to_string(), verbatim }
}

/// Splits one link argument into the paths, search directories and libraries it names.
fn read_link_arg(arg: &str, asks: &mut ScriptAsks) {
    let pieces: Vec<&str> = match arg.strip_prefix("-Wl,") {
        Some(rest) => rest.split(',').collect(),
        None => vec![arg],
    };
    let mut i = 0;
    while i < pieces.len() {
        let piece = pieces[i];
        i += 1;
        if piece == "-L" || piece == "-l" {
            if let Some(next) = pieces.get(i) {
                if piece == "-L" {
                    asks.search.push((String::new(), next.to_string()));
                } else {
                    asks.libs.push(LinkedLib { kind: String::new(), name: next.to_string(), verbatim: false });
                }
                i += 1;
            }
            continue;
        }
        if let Some(dir) = piece.strip_prefix("-L") {
            asks.search.push((String::new(), dir.to_string()));
            continue;
        }
        if let Some(name) = piece.strip_prefix("-l") {
            asks.libs.push(LinkedLib { kind: String::new(), name: name.to_string(), verbatim: false });
            continue;
        }
        let bare = piece.strip_prefix('@').unwrap_or(piece);
        let value = bare.rsplit_once('=').map_or(bare, |(_, v)| v);
        for candidate in [value, bare] {
            if candidate.contains('/') || candidate.contains('\\') {
                asks.link_paths.push(candidate.to_string());
                break;
            }
        }
    }
}

/// Reads the directives of one build-script output file.
fn read_script_output(text: &str) -> ScriptAsks {
    let mut asks = ScriptAsks::default();
    for line in text.lines() {
        let Some(directive) = DIRECTIVE_PREFIXES.iter().find_map(|p| line.strip_prefix(p)) else { continue };
        let Some((key, value)) = directive.split_once('=') else { continue };
        let value = value.trim();
        match key {
            "rerun-if-changed" => asks.watched.push(value.to_string()),
            "rerun-if-env-changed" => asks.env_names.push(value.to_string()),
            "rustc-link-search" => {
                let (kind, dir) = split_kind(value, &SEARCH_KINDS);
                asks.search.push((kind.to_string(), dir.to_string()));
            }
            "rustc-link-lib" => asks.libs.push(lib_of(value)),
            "rustc-link-arg-bin" => {
                if let Some((_, arg)) = value.split_once('=') {
                    read_link_arg(arg, &mut asks);
                }
            }
            "rustc-flags" => {
                let words: Vec<&str> = value.split_whitespace().collect();
                let mut i = 0;
                while i < words.len() {
                    let (flag, glued) = words[i].split_at(words[i].len().min(2));
                    i += 1;
                    let target = if glued.is_empty() {
                        i += 1;
                        words.get(i - 1).copied().unwrap_or("")
                    } else {
                        glued
                    };
                    match flag {
                        "-L" => {
                            let (kind, dir) = split_kind(target, &SEARCH_KINDS);
                            asks.search.push((kind.to_string(), dir.to_string()));
                        }
                        "-l" => asks.libs.push(lib_of(target)),
                        _ => {}
                    }
                }
            }
            key if LINK_ARG_KEYS.contains(&key) => read_link_arg(value, &mut asks),
            _ => {}
        }
    }
    asks
}

/// Library file names a linker may pick for `lib`.
fn library_files(lib: &LinkedLib) -> Vec<PathBuf> {
    if lib.verbatim {
        return vec![PathBuf::from(&lib.name)];
    }
    if lib.kind == FRAMEWORK_KIND {
        let fw = PathBuf::from(format!("{}.framework", lib.name));
        return vec![fw.join(&lib.name), fw.join(format!("{}.tbd", lib.name))];
    }
    ["a", "dylib", "so", "tbd", "dll.a", "lib"]
        .iter()
        .map(|ext| PathBuf::from(format!("lib{}.{ext}", lib.name)))
        .chain([PathBuf::from(format!("{}.lib", lib.name))])
        .collect()
}

/// Whether a `rustc-link-search=<search_kind>=...` directory can supply `lib_kind`.
/// Bare and `all` search directories cover both native libraries and frameworks.
fn search_allows_lib(search_kind: &str, lib_kind: &str) -> bool {
    match search_kind {
        FRAMEWORK_KIND => lib_kind == FRAMEWORK_KIND,
        "native" => lib_kind != FRAMEWORK_KIND,
        "" | "all" => true,
        _ => false,
    }
}

/// Returns `true` for standard OS, compiler, and SDK library directories where an
/// unresolved `rustc-link-search` entry (for example macOS dyld-cache `/usr/lib`,
/// SDK stubs, or MSVC / Windows Kits lib dirs) should not veto whole-tree replay.
fn is_system_search_dir(dir: &Path) -> bool {
    let raw = dir.to_string_lossy();
    let trimmed = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    is_system_search_path_str(trimmed)
}

fn is_system_search_path_str(raw: &str) -> bool {
    let slash = raw.replace('\\', "/");
    let norm = slash.trim_end_matches('/');
    if matches!(norm, "/lib" | "/lib32" | "/lib64" | "/usr/lib" | "/usr/lib32" | "/usr/lib64" | "/System/Library/Frameworks") {
        return true;
    }
    if let Some(rest) = norm.strip_prefix("/usr/lib/")
        && !rest.contains('/')
        && (rest.contains("-linux-") || rest.ends_with("-gnu") || rest.ends_with("-musl"))
    {
        return true;
    }
    if (norm.starts_with("/Library/Developer/") || norm.starts_with("/Applications/Xcode"))
        && (norm.ends_with(".sdk/usr/lib") || norm.ends_with(".sdk/System/Library/Frameworks"))
    {
        return true;
    }
    let lower = norm.to_ascii_lowercase();
    let after_drive = lower.as_bytes().get(1).is_some_and(|&b| b == b':').then(|| &lower[2..]);
    if let Some(rel) = after_drive {
        if matches!(rel, "/windows/system32" | "/windows/syswow64") {
            return true;
        }
        let has_lib_segment = |marker: &str| {
            rel.find(marker).is_some_and(|pos| {
                let tail = &rel[pos + marker.len()..];
                tail.split('/').any(|seg| seg == "lib")
            })
        };
        if has_lib_segment("/windows kits/") || has_lib_segment("/vc/tools/msvc/") {
            return true;
        }
    }
    false
}

fn path_text(path: &Path) -> Result<String, String> {
    path.to_str().map(str::to_string).ok_or_else(|| format!("{} is not valid UTF-8", path.display()))
}

/// Every outside input of the build scripts Cargo reported in `listing`, sorted by path.
/// `Err` (the tree is not castable) when an output file, a named path or a search
/// directory cannot be read, or a search directory resolves none of the libraries.
/// The package directories (by package id) and the build-script output files (with
/// their package id) Cargo reported in `listing`.
type ListedScripts = (HashMap<String, PathBuf>, BTreeSet<(String, PathBuf, PathBuf)>);

fn scripts_in_listing(listing: &[u8]) -> Result<ListedScripts, String> {
    let manifest_finder = memchr::memmem::Finder::new(b"manifest_path");
    let script_finder = memchr::memmem::Finder::new(SCRIPT_EXECUTED_REASON.as_bytes());
    let mut packages: HashMap<String, PathBuf> = HashMap::new();
    let mut scripts: BTreeSet<(String, PathBuf, PathBuf)> = BTreeSet::new();
    for line in listing.split(|b| *b == b'\n') {
        let trimmed = line.trim_ascii();
        if trimmed.is_empty()
            || (manifest_finder.find(trimmed).is_none() && script_finder.find(trimmed).is_none())
        {
            continue;
        }
        let Ok(message) = serde_json::from_slice::<Value>(trimmed) else { continue };
        let id = message.get("package_id").and_then(Value::as_str).unwrap_or_default().to_string();
        if let Some(manifest) = message.get("manifest_path").and_then(Value::as_str)
            && let Some(dir) = Path::new(manifest).parent()
        {
            packages.insert(id.clone(), dir.to_path_buf());
        }
        if message.get("reason").and_then(Value::as_str) == Some(SCRIPT_EXECUTED_REASON) {
            let out_dir = message.get("out_dir").and_then(Value::as_str).ok_or("a build script reported no out_dir")?;
            let out_dir_path = PathBuf::from(out_dir);
            let unit = out_dir_path.parent().ok_or("a build script's out_dir has no parent")?;
            let output = SCRIPT_OUTPUT_SPOTS
                .iter()
                .map(|spot| unit.join(spot))
                .find(|p| std::fs::symlink_metadata(p).is_ok_and(|m| m.is_file()))
                .unwrap_or_else(|| unit.join(SCRIPT_OUTPUT_SPOTS[0]));
            scripts.insert((id, output, out_dir_path));
        }
    }
    Ok((packages, scripts))
}

type ParsedScripts = (HashMap<String, PathBuf>, Vec<(String, PathBuf, PathBuf, ScriptAsks)>);

fn parse_listed_scripts(listing: &[u8]) -> Result<ParsedScripts, String> {
    let (packages, scripts) = scripts_in_listing(listing)?;
    let mut parsed = Vec::with_capacity(scripts.len());
    for (id, output, out_dir) in scripts {
        let asks = read_script_file(&output)?;
        parsed.push((id, output, out_dir, asks));
    }
    Ok((packages, parsed))
}

fn read_script_file(output: &Path) -> Result<ScriptAsks, String> {
    let bytes = open_unfollowed(output)
        .and_then(|mut f| read_capped(&mut f, SCRIPT_OUTPUT_LIMIT_BYTES))
        .map_err(|e| format!("{}: {e}", output.display()))?;
    Ok(read_script_output(&String::from_utf8_lossy(&bytes)))
}

/// What one executed build script makes Cargo watch (§3.10 fast edit uses the same
/// reading as whole-tree restore).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptWatch {
    /// The package directory of the script.
    pub package_dir: PathBuf,
    /// The script's `OUT_DIR`.
    pub out_dir: PathBuf,
    /// `rerun-if-changed` paths, resolved; `None` when the script named no
    /// `rerun-if-*` directive at all (Cargo then reruns it on any package change).
    pub watched: Option<Vec<PathBuf>>,
    /// `rerun-if-env-changed` names.
    pub env_names: Vec<String>,
}

pub type ScriptWatchesWithFeeds = (Vec<ScriptWatch>, Result<Vec<PathBuf>, String>);

impl ScriptWatch {
    /// Parses the executed build scripts in `listing` once and returns both their
    /// watch sets and their outside feed paths (without hashing those feeds).
    pub fn collect_with_feeds(
        listing: &[u8],
        tree_top: &Path,
        yard: &Path,
        skip_roots: &[PathBuf],
    ) -> Result<ScriptWatchesWithFeeds, String> {
        let (packages, parsed) = parse_listed_scripts(listing)?;
        let watches = watches_from_parsed(&packages, &parsed)?;
        let scope = FeedScope::new(tree_top, yard, skip_roots);
        let feeds = feed_paths_from_parsed(&packages, &parsed, &scope)
            .map(|paths| paths.into_iter().collect());
        Ok((watches, feeds))
    }
}

fn watches_from_parsed(
    packages: &HashMap<String, PathBuf>,
    parsed: &[(String, PathBuf, PathBuf, ScriptAsks)],
) -> Result<Vec<ScriptWatch>, String> {
    let mut out = Vec::with_capacity(parsed.len());
    for (id, output, out_dir, asks) in parsed {
        let package_dir = packages
            .get(id)
            .cloned()
            .ok_or_else(|| format!("the package of {} is unknown", output.display()))?;
        let watched = if asks.watched.is_empty() && asks.env_names.is_empty() {
            None
        } else {
            Some(
                asks.watched
                    .iter()
                    .map(|given| {
                        let path = Path::new(given);
                        lexical_normalise(&if path.is_absolute() {
                            path.to_path_buf()
                        } else {
                            package_dir.join(path)
                        })
                    })
                    .collect(),
            )
        };
        out.push(ScriptWatch {
            package_dir,
            out_dir: out_dir.clone(),
            watched,
            env_names: asks.env_names.clone(),
        });
    }
    Ok(out)
}

/// Every executed build script of `listing` with what Cargo watches for it.
pub fn script_watches(listing: &[u8]) -> Result<Vec<ScriptWatch>, String> {
    let (packages, parsed) = parse_listed_scripts(listing)?;
    watches_from_parsed(&packages, &parsed)
}

fn feed_paths_from_parsed(
    packages: &HashMap<String, PathBuf>,
    parsed: &[(String, PathBuf, PathBuf, ScriptAsks)],
    scope: &FeedScope<'_>,
) -> Result<BTreeSet<PathBuf>, String> {
    let mut all_libs: BTreeSet<LinkedLib> = BTreeSet::new();
    for (_, _, _, asks) in parsed {
        all_libs.extend(asks.libs.iter().cloned());
    }
    let volatile_git = volatile_git_paths(scope.checkout_top);
    let mut paths: BTreeSet<PathBuf> = BTreeSet::new();
    for (id, output, _, asks) in parsed {
        let package = packages.get(id);
        let resolve = |given: &str| -> Result<PathBuf, String> {
            let path = Path::new(given);
            if path.is_absolute() {
                return Ok(lexical_normalise(path));
            }
            let base = package.ok_or_else(|| format!("the package of {} is unknown", output.display()))?;
            Ok(lexical_normalise(&base.join(path)))
        };
        for given in &asks.link_paths {
            let path = resolve(given)?;
            if !scope.outside(&path) {
                continue;
            }
            // A relative word that names nothing is not a path (`@loader_path/..`).
            if !Path::new(given).is_absolute() && std::fs::symlink_metadata(&path).is_err() {
                continue;
            }
            // Directories (run paths, search paths) are not link inputs themselves.
            match std::fs::metadata(&path) {
                Ok(m) if m.is_dir() => continue,
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Err(format!("{} does not exist", path.display()));
                }
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
            let _ = path_text(&path)?;
            paths.insert(path);
        }
        for given in &asks.watched {
            let path = resolve(given)?;
            if !scope.outside(&path) {
                continue;
            }
            let canonical = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if matches_volatile_git(&path, &volatile_git) || matches_volatile_git(&canonical, &volatile_git) {
                continue;
            }
            match std::fs::metadata(&path) {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Err(format!("{} does not exist", path.display()));
                }
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
            let _ = path_text(&path)?;
            paths.insert(path);
        }
        for (kind, given) in &asks.search {
            let dir = resolve(given)?;
            if !scope.outside(&dir) {
                continue;
            }
            std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let mut resolved_any = false;
            for lib in &all_libs {
                if !search_allows_lib(kind, &lib.kind) {
                    continue;
                }
                for leaf in library_files(lib) {
                    let file = dir.join(leaf);
                    if std::fs::metadata(&file).is_ok_and(|m| m.is_file()) {
                        let _ = path_text(&file)?;
                        paths.insert(file);
                        resolved_any = true;
                    }
                }
            }
            if !resolved_any && !is_system_search_dir(&dir) {
                return Err(format!("no linked library resolves in {}", dir.display()));
            }
        }
    }
    Ok(paths)
}

/// Discovers and validates outside feed paths named by build scripts without hashing them.
pub(crate) fn collect_script_feed_paths(listing: &[u8], scope: &FeedScope<'_>) -> Result<BTreeSet<PathBuf>, String> {
    let (packages, parsed) = parse_listed_scripts(listing)?;
    feed_paths_from_parsed(&packages, &parsed, scope)
}

/// Fingerprints each distinct feed path (in parallel when there are multiple paths),
/// also returning [`StatSeed`] entries for quiesced non-symlink regular files.
pub(crate) fn fingerprint_script_feeds_with_seeds(
    paths: &BTreeSet<PathBuf>,
    yard: &Path,
    now: SystemTime,
) -> Result<(Vec<SeenInput>, Vec<StatSeed>), String> {
    let fingerprint_one = |path: &Path| -> Result<(String, SeenPrint, Option<StatSeed>), String> {
        let key = path_text(path)?;
        let (print, seed) = print_of_with_seed(path, yard, now)?;
        match print {
            SeenPrint::Gone => Err(format!("{} does not exist", path.display())),
            print => Ok((key, print, seed)),
        }
    };
    let mut found: BTreeMap<String, SeenPrint> = BTreeMap::new();
    let mut seeds: Vec<StatSeed> = Vec::new();
    if paths.len() <= 1 {
        for path in paths {
            let (key, print, seed) = fingerprint_one(path)?;
            if let Some(seed) = seed {
                seeds.push(seed);
            }
            found.insert(key, print);
        }
    } else {
        let items: Vec<&PathBuf> = paths.iter().collect();
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .min(items.len());
        let next = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let mut results: Vec<_> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(s.spawn(|| {
                    let mut local = Vec::new();
                    while !aborted.load(Ordering::Relaxed) {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= items.len() {
                            break;
                        }
                        let res = fingerprint_one(items[i]);
                        if res.is_err() {
                            aborted.store(true, Ordering::Relaxed);
                        }
                        local.push((i, res));
                    }
                    local
                }));
            }
            let mut all = Vec::with_capacity(items.len());
            for handle in handles {
                let local = handle
                    .join()
                    .map_err(|_| "script feed fingerprint worker panicked".to_string())?;
                all.extend(local);
            }
            Ok::<_, String>(all)
        })?;
        results.sort_by_key(|(idx, _)| *idx);
        for (_, res) in results {
            let (key, print, seed) = res?;
            if let Some(seed) = seed {
                seeds.push(seed);
            }
            found.insert(key, print);
        }
    }
    Ok((found.into_iter().map(|(path, print)| SeenInput { path, print }).collect(), seeds))
}

pub(crate) fn script_feeds_with_seeds(
    listing: &[u8],
    scope: &FeedScope<'_>,
    now: SystemTime,
) -> Result<(Vec<SeenInput>, Vec<StatSeed>), String> {
    let paths = collect_script_feed_paths(listing, scope)?;
    fingerprint_script_feeds_with_seeds(&paths, scope.yard, now)
}

#[cfg(test)]
pub(crate) fn script_feeds(listing: &[u8], scope: &FeedScope<'_>) -> Result<Vec<SeenInput>, String> {
    script_feeds_with_seeds(listing, scope, SystemTime::now()).map(|(inputs, _)| inputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hexkey::hash_of_bytes;

    use crate::testkit::scratch_dir as scratch;

    fn listing(pkg_dir: &Path, out_dir: &Path) -> Vec<u8> {
        let artifact = serde_json::json!({
            "reason": "compiler-artifact", "package_id": "app 0.1.0", "manifest_path": pkg_dir.join("Cargo.toml"),
        });
        let script = serde_json::json!({ "reason": "build-script-executed", "package_id": "app 0.1.0", "out_dir": out_dir });
        format!("{artifact}\n{script}\n").into_bytes()
    }

    #[test]
    fn build_script_outside_inputs_are_pinned_or_refused() {
        let root = scratch("pin");
        let tree = root.join("tree");
        let yard = tree.join("target");
        let out_dir = yard.join("debug/build/app-1/out");
        std::fs::create_dir_all(&out_dir).unwrap();
        crate::testkit::sow_files(
            &root,
            &[("ext/bs.bin", b"v1"), ("ext/lib/libfoo.a", b"foo"), ("ext/watched/a.h", b"a"), ("tree/inside.bin", b"in")],
        );
        let ext = root.join("ext");
        let output = out_dir.parent().unwrap().join("output");
        let lines = [
            format!("cargo:rustc-link-arg-bins=-Wl,-sectcreate,__TEXT,__bs,{}", ext.join("bs.bin").display()),
            format!("cargo::rustc-link-arg=-Wl,-rpath,{}", ext.display()),
            "cargo:rustc-link-arg=-Wl,-rpath,@loader_path/../lib".to_string(),
            format!("cargo:rustc-link-arg={}", tree.join("inside.bin").display()),
            format!("cargo:rustc-link-search=native={}", ext.join("lib").display()),
            format!("cargo:rustc-link-search=native={}", out_dir.display()),
            "cargo:rustc-link-lib=static=foo".to_string(),
            "cargo:rerun-if-changed=build.rs".to_string(),
            format!("cargo:rerun-if-changed={}", ext.join("watched").display()),
        ];
        std::fs::write(&output, lines.join("\n")).unwrap();
        std::fs::write(tree.join("build.rs"), b"fn main() {}").unwrap();
        let scope = FeedScope::new(&tree, &yard, &[]);
        let feeds = script_feeds(&listing(&tree, &out_dir), &scope).unwrap();
        let paths: Vec<&str> = feeds.iter().map(|f| f.path.as_str()).collect();
        let want = [ext.join("bs.bin"), ext.join("lib/libfoo.a"), ext.join("watched")];
        assert_eq!(paths, want.iter().map(|p| p.to_str().unwrap()).collect::<Vec<_>>());
        assert_eq!(feeds[0].print, SeenPrint::File(hash_of_bytes(b"v1")));
        assert!(matches!(feeds[2].print, SeenPrint::Dir(_)));

        // A changed link input changes its print.
        std::fs::write(ext.join("bs.bin"), b"v2").unwrap();
        let again = script_feeds(&listing(&tree, &out_dir), &scope).unwrap();
        assert_eq!(again[0].print, SeenPrint::File(hash_of_bytes(b"v2")));

        // Unpinnable: a missing named file, a search directory resolving no library,
        // an unreadable output file.
        for extra in [
            format!("cargo:rustc-link-arg={}", ext.join("missing.o").display()),
            format!("cargo:rustc-link-search={}", ext.join("watched").display()),
            format!("cargo:rustc-link-search={}", ext.join("nowhere").display()),
            format!("cargo:rerun-if-changed={}", ext.join("gone.h").display()),
        ] {
            std::fs::write(&output, format!("{}\n{extra}\n", lines.join("\n"))).unwrap();
            assert!(script_feeds(&listing(&tree, &out_dir), &scope).is_err(), "{extra}");
        }
        std::fs::remove_file(&output).unwrap();
        assert!(script_feeds(&listing(&tree, &out_dir), &scope).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_newer_build_dir_layout_keeps_script_output_in_run_stdout() {
        let root = scratch("layout");
        let tree = root.join("tree");
        let yard = tree.join("target");
        let out_dir = yard.join("release/build/app/0123/out");
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::create_dir_all(out_dir.parent().unwrap().join("run")).unwrap();
        std::fs::write(root.join("bs.bin"), b"x").unwrap();
        let line = format!("cargo::rustc-link-arg=-Wl,-sectcreate,__DATA,__x,{}\n", root.join("bs.bin").display());
        std::fs::write(out_dir.parent().unwrap().join("run/stdout"), line).unwrap();
        let scope = FeedScope::new(&tree, &yard, &[]);
        let feeds = script_feeds(&listing(&tree, &out_dir), &scope).unwrap();
        assert_eq!(feeds.len(), 1);
        assert_eq!(feeds[0].path, root.join("bs.bin").to_str().unwrap());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn script_watches_resolve_rerun_paths_and_mark_unwatched_scripts() {
        let root = scratch("watch");
        let tree = root.join("tree");
        let out_dir = tree.join("target/debug/build/app/0123/out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let output = out_dir.parent().unwrap().join("output");
        std::fs::write(&output, "cargo:rerun-if-changed=native/x.c\ncargo::rerun-if-env-changed=GEAR\n").unwrap();
        let watches = script_watches(&listing(&tree, &out_dir)).unwrap();
        assert_eq!(watches.len(), 1);
        assert_eq!(watches[0].package_dir, tree);
        assert_eq!(watches[0].watched, Some(vec![tree.join("native/x.c")]));
        assert_eq!(watches[0].env_names, vec!["GEAR".to_string()]);
        std::fs::write(&output, "cargo:rustc-cfg=gear\n").unwrap();
        assert_eq!(script_watches(&listing(&tree, &out_dir)).unwrap()[0].watched, None, "no rerun directive: the whole package");
        std::fs::write(&output, "cargo:rerun-if-env-changed=GEAR\n").unwrap();
        assert_eq!(script_watches(&listing(&tree, &out_dir)).unwrap()[0].watched, Some(vec![]), "an env directive alone narrows it too");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn link_arguments_name_paths_libraries_and_search_dirs() {
        let asks = read_script_output(
            "cargo:rustc-link-arg-bin=app=-Wl,-force_load,/x/a.a\ncargo:rustc-flags=-L /y -lbar -l static=baz\ncargo:rustc-link-arg=@/x/resp.txt\ncargo:rustc-link-arg=-Wl,--version-script=/x/v.map\ncargo:rustc-link-lib=dylib:+verbatim=qux:renamed\n",
        );
        assert_eq!(asks.link_paths, ["/x/a.a", "/x/resp.txt", "/x/v.map"]);
        assert_eq!(asks.search, [(String::new(), "/y".to_string())]);
        let want = [
            LinkedLib { kind: String::new(), name: "bar".into(), verbatim: false },
            LinkedLib { kind: "static".into(), name: "baz".into(), verbatim: false },
            LinkedLib { kind: "dylib".into(), name: "qux".into(), verbatim: true },
        ];
        assert_eq!(asks.libs, want);
    }

    #[test]
    fn cross_script_search_dirs_and_verbatim_or_framework_libs_resolve() {
        let base = scratch("cross-script");
        let work = base.join("tree");
        let target = work.join("target");
        let pkg_outputs = [("a", "a-1"), ("b", "b-1")];
        let mut out_dirs = Vec::new();
        for (_, build_dir) in pkg_outputs {
            let dir = target.join("debug/build").join(build_dir).join("out");
            std::fs::create_dir_all(&dir).unwrap();
            out_dirs.push(dir);
        }
        crate::testkit::sow_files(
            &base,
            &[
                ("ext/lib/libonig.lib", b"onig"),
                ("ext/lib/custom_exact.binlib", b"exact"),
                ("ext/fw/Demo.framework/Demo.tbd", b"tbd"),
            ],
        );
        let script_a = format!(
            "cargo:rustc-link-search=native={}\ncargo:rustc-link-search=all={}\n",
            base.join("ext/lib").display(),
            base.join("ext/fw").display(),
        );
        let script_b = "cargo:rustc-link-lib=static=onig\ncargo:rustc-link-lib=static:+verbatim=custom_exact.binlib\ncargo:rustc-link-lib=framework=Demo\n";
        std::fs::write(out_dirs[0].parent().unwrap().join("output"), script_a).unwrap();
        std::fs::write(out_dirs[1].parent().unwrap().join("output"), script_b).unwrap();
        let mut listing_lines = Vec::new();
        for (idx, (pkg, _)) in pkg_outputs.iter().enumerate() {
            let id = format!("{pkg} 0.1.0");
            listing_lines.push(serde_json::json!({
                "reason": "compiler-artifact",
                "package_id": id,
                "manifest_path": work.join(pkg).join("Cargo.toml"),
            }));
            listing_lines.push(serde_json::json!({
                "reason": "build-script-executed",
                "package_id": id,
                "out_dir": out_dirs[idx],
            }));
        }
        let listing = listing_lines.iter().map(ToString::to_string).collect::<Vec<_>>().join("\n").into_bytes();
        let scope = FeedScope::new(&work, &target, &[]);
        let feeds = script_feeds(&listing, &scope).unwrap();
        let paths: Vec<&str> = feeds.iter().map(|f| f.path.as_str()).collect();
        let want = [
            base.join("ext/fw/Demo.framework/Demo.tbd"),
            base.join("ext/lib/custom_exact.binlib"),
            base.join("ext/lib/libonig.lib"),
        ];
        assert_eq!(paths, want.iter().map(|p| p.to_str().unwrap()).collect::<Vec<_>>());
        for (search_kind, lib_kind, allowed) in [
            ("", "framework", true),
            ("all", "framework", true),
            ("native", "framework", false),
            ("framework", "static", false),
            ("dependency", "static", false),
        ] {
            assert_eq!(search_allows_lib(search_kind, lib_kind), allowed, "{search_kind} vs {lib_kind}");
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn system_search_dir_classification_is_narrow() {
        for yes in [
            "/usr/lib",
            "/usr/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/System/Library/Frameworks",
            "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib",
            "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks",
            r"C:\Windows\System32",
            r"C:\Program Files (x86)\Windows Kits\10\Lib\10.0.22621.0\um\x64",
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.44.35207\lib\x64",
            r"D:\VisualStudio\2022\Community\VC\Tools\MSVC\14.44.35207\lib\x64",
        ] {
            assert!(is_system_search_path_str(yes), "expected system dir: {yes}");
        }
        for no in [
            "/tmp/custom-libs",
            "/opt/homebrew/lib",
            "/tmp/fake.sdk/usr/lib",
            "/usr/lib/python3/site-packages",
            r"D:\work\ext\watched",
            r"C:\Users\dev\libs",
        ] {
            assert!(!is_system_search_path_str(no), "expected non-system dir: {no}");
        }
    }

    #[test]
    fn linked_worktree_watched_volatile_git_files_are_skipped() {
        let tmp = scratch("linked-wt-watched");
        let wt_git = tmp.join("main.git/worktrees/wt");
        let keep = tmp.join("ext/keep.h");
        let watched: Vec<PathBuf> = ["index", "logs/HEAD", "HEAD"].into_iter().map(|r| wt_git.join(r)).chain([keep.clone()]).collect();
        let stdout_body: String = watched.iter().map(|p| format!("cargo:rerun-if-changed={}\n", p.display())).collect();
        let pointer = format!("gitdir: {}\n", wt_git.display());
        let repo = tmp.join("worktree");
        let target = repo.join("target");
        let script_out = target.join("debug/build/app-1/out");
        crate::testkit::sow_files(
            &tmp,
            &[
                ("worktree/.git", pointer.as_bytes()),
                ("main.git/worktrees/wt/index", b"volatile-index"),
                ("main.git/worktrees/wt/HEAD", b"ref: refs/heads/main\n"),
                ("ext/keep.h", b"header"),
                ("worktree/target/debug/build/app-1/output", stdout_body.as_bytes()),
            ],
        );
        std::fs::create_dir_all(&script_out).unwrap();
        let got: BTreeSet<String> = script_feeds(&listing(&repo, &script_out), &FeedScope::new(&repo, &target, &[]))
            .expect("linked worktree volatile files skipped")
            .into_iter()
            .map(|entry| entry.path)
            .collect();
        let expected: BTreeSet<String> = [wt_git.join("HEAD"), keep].into_iter().map(|p| p.to_str().unwrap().to_string()).collect();
        assert_eq!(got, expected);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
