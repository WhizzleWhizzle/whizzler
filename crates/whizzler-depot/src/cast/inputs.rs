//! Directory fingerprints (D3.6, shared by casts and yields), and the cast's unseen
//! inputs and environment inputs (§11.8.6).

use std::io;
use std::time::SystemTime;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::ffi::{OsStr, OsString};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use wz_runtime::conductor::sha256::Sha256;

use super::codec::{artifact_rel_is_safe, SeenInput, SeenPrint, BUILD_DIR, DEPS_DIR, OUT_DIR};
use crate::fsguard::{has_exec_bit, has_quiesced, lexical_normalise, open_regular_unfollowed, open_unfollowed, read_capped, InodeStamp};
use crate::hexkey::{digest_reader, HexKey};

const DIRPRINT_TAG: &str = "whizzler-dirprint/k1";
/// Directory inputs are fingerprinted up to 20,000 entries or 1 GiB (§11.8.6).
const SEEN_TREE_CAP: TreeCap = TreeCap { entries: 20_000, bytes: 1 << 30, files_only: false };
const DEP_INFO_EXT: &str = "d";
const PDB_EXT: &str = "pdb";
const DSYM_EXT: &str = "dSYM";
const INCREMENTAL_DIR: &str = "incremental";
const FINGERPRINT_DIR: &str = ".fingerprint";
const DELTA_DIR: &str = ".whizzler-delta";
const SPLICE_DIR: &str = ".wz-splice";
const BUILD_OUTPUT_LEAF: &str = "output";
const RUN_DIR: &str = "run";
const RUN_STDOUT_LEAF: &str = "stdout";
const ENV_DEP_BYTES: &[u8] = b"# env-dep:";
const RERUN_ENV_NEEDLE: &[u8] = b"rerun-if-env-changed=";
const UNWATCHED_ENV_PREFIXES: [&str; 2] = ["CARGO_", "__WHIZZLER_"];
const DEP_INFO_LIMIT_BYTES: u64 = 64 << 20;
const PARALLEL_SCAN_MIN: usize = 16;
const DOT_GIT: &str = ".git";

/// A non-zero fractional timestamp can still come from a coarse clock. Only
/// allow a same-second shortcut on macOS, and never during read verification.
pub(super) fn index_stat_matches(
    stat: &super::index_plat::EntryStat,
    entry: &super::index::StagedRow<'_>,
    index_ns: i128,
    verify: bool,
) -> bool {
    const SECOND: i128 = 1_000_000_000;
    let stamp = stat.stamp;
    let earlier_second = stamp.mtime_ns.div_euclid(SECOND) < index_ns.div_euclid(SECOND);
    #[cfg(target_os = "macos")]
    let earlier_tick = !verify && stat.is_file && index_ns % SECOND != 0
        && [stamp.mtime_ns, stamp.ctime_ns].into_iter().all(|t| t % SECOND != 0 && t < index_ns);
    #[cfg(not(target_os = "macos"))]
    let earlier_tick = {
        let _ = verify;
        false
    };
    (earlier_second || earlier_tick)
        && stamp.len == u64::from(entry.size)
        && super::index_plat::entry_stat_matches_stat(stat, entry, i64::MAX)
}

/// Called once on a warm raw-blob mismatch, only for bytes without CR.
/// Autocrlf and EOL rules cannot change those bytes. Ask Git about all
/// attribute sources (including nested, global and info/attributes) without
/// running clean filters. Any other attribute or query failure needs status.
pub(super) fn unfiltered_blob(top: &Path, name: &str) -> bool {
    let Some(attrs) = super::gitdir::git_output(top, &["check-attr", "-z", "--all", "--", name]) else {
        return false;
    };
    // NUL-delimited triples of path, attribute name and value.
    attrs.split(|&b| b == 0).skip(1).step_by(3).all(|a| matches!(a, b"text" | b"eol" | b"crlf"))
}

/// Why unseen inputs could not be gathered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SeenStop {
    /// Recording is refused (§11.8.6).
    Refused(String),
    /// An input changed at or after the build finished (§11.8.8 step 7).
    Changed(String),
}

/// What an unseen-input gathering needs to know.
pub(crate) struct SeenScope<'a> {
    pub checkout_top: &'a Path,
    pub tree_top: &'a Path,
    pub yard: &'a Path,
    /// `CARGO_HOME`'s registry and git checkouts, rustup toolchains.
    pub skip_roots: &'a [PathBuf],
    pub tracked: &'a HashSet<String>,
    pub done: Option<SystemTime>,
}

/// `CARGO_HOME/registry`, `CARGO_HOME/git` and `RUSTUP_HOME/toolchains`, as given and
/// canonicalised. `lookup` reads the Cargo environment.
pub(crate) fn frozen_prefixes(lookup: &dyn Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let home = crate::whereabouts::user_home_with(lookup);
    let cargo_home = lookup("CARGO_HOME").map(PathBuf::from).or_else(|| home.as_ref().map(|h| h.join(".cargo")));
    let rustup_home = lookup("RUSTUP_HOME").map(PathBuf::from).or_else(|| home.as_ref().map(|h| h.join(".rustup")));
    let mut roots = Vec::new();
    if let Some(cargo_home) = cargo_home {
        roots.push(cargo_home.join("registry"));
        roots.push(cargo_home.join("git"));
    }
    if let Some(rustup_home) = rustup_home {
        roots.push(rustup_home.join("toolchains"));
    }
    let canonical: Vec<PathBuf> = roots.iter().filter_map(|r| std::fs::canonicalize(r).ok()).collect();
    roots.extend(canonical);
    roots
}

/// The right-hand side paths of every rule in a Makefile-style dep-info file
/// (`\ ` is an escaped space, `$$` a dollar sign).
pub(crate) fn dep_info_paths(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .filter_map(rule_rhs)
        .for_each(|rhs| split_rhs_words(rhs, &mut found));
    found
}

/// Appends the paths of one right-hand side: words end at a tab or at a space that no
/// backslash escapes; each word then has its `\ `, `\#` and `$$` escapes undone.
fn split_rhs_words(rhs: &str, found: &mut Vec<String>) {
    let bytes = rhs.as_bytes();
    let mut keep = |raw: &str| {
        if !raw.is_empty() {
            found.push(raw.replace("\\ ", " ").replace("\\#", "#").replace("$$", "$"));
        }
    };
    let mut word_start = 0;
    for (at, &byte) in bytes.iter().enumerate() {
        let blank = byte == b'\t' || (byte == b' ' && at.checked_sub(1).is_none_or(|before| bytes[before] != b'\\'));
        if blank {
            keep(&rhs[word_start..at]);
            word_start = at + 1;
        }
    }
    keep(&rhs[word_start..]);
}

/// Text after the rule's separator: the first unescaped `:` followed by a space or
/// the line end (a Windows drive letter's `:` is followed by a slash).
fn rule_rhs(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut escaped = false;
    for (i, b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' => escaped = true,
            b':' if bytes.get(i + 1).is_none_or(|n| *n == b' ' || *n == b'\t') => return Some(&line[i + 1..]),
            _ => {}
        }
    }
    None
}

fn digest_regular(path: &Path) -> io::Result<HexKey> {
    // A regular file seen during the walk can become a FIFO before the open.
    let (mut file, _) = open_regular_unfollowed(path)?;
    digest_reader(&mut file).map(|(key, _)| key)
}

/// The target directory can live outside the checkout. Never infer which
/// repository owns a watched directory from the location of build outputs.
fn directory_skip<'a>(
    path: &'a Path,
    yard: &'a Path,
    checkout_top: Option<&'a Path>,
) -> impl Fn(&str, &OsStr) -> bool + 'a {
    let yard_rel = yard.strip_prefix(path).ok()
        .or_else(|| yard.strip_prefix(path.canonicalize().ok()?).ok());
    move |rel, _| {
        yard_rel == Some(Path::new(rel)) || rel == DOT_GIT && checkout_top.is_some_and(|top| {
            // Compare the roots without following a nested repository's .git symlink.
            path == top || matches!((path.canonicalize(), top.canonicalize()), (Ok(a), Ok(b)) if a == b)
        })
    }
}

/// Fingerprint a real file or directory without following a root symlink.
pub(crate) fn print_of(path: &Path, yard: &Path, checkout_top: &Path) -> Result<SeenPrint, String> {
    print_of_scoped(path, yard, Some(checkout_top))
}

fn print_of_scoped(path: &Path, yard: &Path, checkout_top: Option<&Path>) -> Result<SeenPrint, String> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(SeenPrint::Gone),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if meta.is_dir() {
        let skip = directory_skip(path, yard, checkout_top);
        return match fingerprint_tree(path, &skip, SEEN_TREE_CAP) {
            Ok(key) => Ok(SeenPrint::Dir(key)),
            Err(PrintFault::OverCap) => Err(format!("{} is too large to fingerprint", path.display())),
            Err(PrintFault::Unreadable(why)) => Err(why),
        };
    }
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    digest_regular(path).map(SeenPrint::File).map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) struct DirStatCacheCtx<'a> {
    pub lookup: &'a (dyn Fn(&Path, InodeStamp) -> Option<[u8; 32]> + Sync),
    pub now: SystemTime,
}

pub(crate) type DirStatSeed = (PathBuf, [u8; 32], InodeStamp);

fn fold_mtime_ns(acc: &mut Option<i128>, meta: &std::fs::Metadata) {
    if acc.is_none() {
        return;
    }
    match meta.modified().ok().and_then(super::system_time_to_ns) {
        Some(ns) => *acc = acc.map(|cur| cur.max(ns)),
        None => *acc = None,
    }
}

/// Computes the exact same [`SeenPrint`] as [`print_of`] while also tracking the
/// maximum mtime (ns since Unix epoch) across `path` itself and every visited entry.
/// Rejects a symlink root. A nested symlink or unavailable mtime clears the maximum.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn print_of_with_max_mtime(
    path: &Path,
    yard: &Path,
    checkout_top: &Path,
) -> io::Result<(SeenPrint, Option<i128>)> {
    print_of_with_max_mtime_cached(path, yard, checkout_top, None).map(|(p, m, _)| (p, m))
}

pub(crate) fn print_of_with_max_mtime_cached(
    path: &Path,
    yard: &Path,
    checkout_top: &Path,
    stat_ctx: Option<&DirStatCacheCtx<'_>>,
) -> io::Result<(SeenPrint, Option<i128>, Vec<DirStatSeed>)> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((SeenPrint::Gone, Some(i128::MIN), Vec::new())),
        Err(e) => return Err(e),
    };
    let initial_mtime = meta.modified().ok().and_then(super::system_time_to_ns);
    if meta.is_dir() {
        let skip = directory_skip(path, yard, Some(checkout_top));
        return match fingerprint_tree_inner(path, &skip, SEEN_TREE_CAP, true, initial_mtime, stat_ctx) {
            Ok((key, max_mtime, seeds)) => Ok((SeenPrint::Dir(key), max_mtime, seeds)),
            Err(PrintFault::OverCap) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} is too large to fingerprint", path.display()),
            )),
            Err(PrintFault::Unreadable(why)) => Err(io::Error::other(why)),
        };
    }
    if !meta.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a regular file"));
    }
    Ok((SeenPrint::File(digest_regular(path)?), initial_mtime, Vec::new()))
}

/// The absolute path of a recorded input (relative ones are below the work tree).
pub(crate) fn seen_path(checkout_top: &Path, recorded: &str) -> PathBuf {
    // `join` keeps an absolute `recorded` as it is.
    checkout_top.join(recorded)
}

fn inside_any(path: &Path, roots: &[&Path]) -> bool {
    roots.iter().any(|root| path.starts_with(root))
}

/// `.git/index` carries volatile stat-cache metadata rewritten by read-only Git probes
/// (e.g. `git describe --dirty`), and `.git/logs/HEAD` carries reflog history. Working-tree
/// cleanliness and commit identity are enforced separately by `tree_is_clean` / `check_index`
/// and the `HEAD` commit id in the cast key.
fn is_volatile_git_file(rel: &str) -> bool {
    if cfg!(windows) {
        rel.eq_ignore_ascii_case(".git/index") || rel.eq_ignore_ascii_case(".git/logs/HEAD")
    } else {
        rel == ".git/index" || rel == ".git/logs/HEAD"
    }
}

/// Strips Windows verbatim prefixes (`\\?\UNC\server\share` -> `\\server\share`,
/// `\\?\C:\...` -> `C:\...`) and lower-cases ASCII characters so equivalent paths
/// compare equal even when `fs::canonicalize` fails (e.g. an absent `.git/logs/HEAD`).
#[cfg(any(windows, test))]
fn normalise_windows_path_key(text: &str) -> String {
    let bare = if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = text.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        text.to_string()
    };
    bare.replace('/', "\\").to_ascii_lowercase()
}

fn comparable_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(text) = path.to_str() {
        return PathBuf::from(normalise_windows_path_key(text));
    }
    path.to_path_buf()
}

/// Resolves the checkout's own volatile Git metadata paths (`index`, `logs/HEAD`),
/// covering linked worktrees whose `git_dir` sits outside `checkout_top`, with
/// Windows verbatim-prefix normalisation for paths where `canonicalize` fails.
pub(crate) fn volatile_git_paths(checkout_top: &Path) -> HashSet<PathBuf> {
    let mut out = HashSet::new();
    let mut insert = |p: PathBuf| {
        let key = comparable_path(&p);
        out.insert(key);
        out.insert(p);
    };
    if let Some(place) = super::gitdir::discover(checkout_top) {
        for rel in ["index", "logs/HEAD"] {
            let path = lexical_normalise(&place.git_dir.join(rel));
            if let Ok(canon) = std::fs::canonicalize(&path) {
                insert(canon);
            }
            insert(path);
        }
    }
    out
}

/// Returns `true` when `path` matches any entry in `volatile_git`, normalising
/// Windows verbatim prefixes on both sides.
pub(crate) fn matches_volatile_git(path: &Path, volatile_git: &HashSet<PathBuf>) -> bool {
    volatile_git.contains(path) || volatile_git.contains(&comparable_path(path))
}

/// A depot-local stat-cache seed: `((absolute_path, sha256_hex), InodeStamp)`.
pub(crate) type StatSeed = ((String, String), InodeStamp);

/// FeedScope has already excluded the checkout from external script feeds.
/// No external directory gets the checkout's Git metadata exemption.
pub(crate) fn print_of_with_seed(
    path: &Path,
    yard: &Path,
    now: SystemTime,
) -> Result<(SeenPrint, Option<StatSeed>), String> {
    print_of_with_seed_scoped(path, yard, None, now)
}

/// Fingerprints `path` like [`print_of`], and when `path` is a quiesced non-symlink
/// regular file whose `InodeStamp` is unchanged across the read, returns a [`StatSeed`]
/// keyed by `path` so the first whole-tree replay can skip re-hashing it.
pub(super) fn print_of_with_seed_scoped(
    path: &Path,
    yard: &Path,
    checkout_top: Option<&Path>,
    now: SystemTime,
) -> Result<(SeenPrint, Option<StatSeed>), String> {
    let stamp_before = super::regular_inode_stamp(path, now);
    let print = print_of_scoped(path, yard, checkout_top)?;
    let seed = if let (SeenPrint::File(key), Some((before, true))) = (&print, stamp_before)
        && super::regular_inode_stamp(path, now) == Some((before, true))
    {
        Some(((path.to_string_lossy().into_owned(), key.as_str().to_string()), before))
    } else {
        None
    };
    Ok((print, seed))
}

/// The unseen inputs of a build (§11.8.6): dep-info right-hand sides of the recorded
/// artifacts, minus the target directory, immutable toolchain and registry trees,
/// volatile Git metadata (`.git/index`, `.git/logs/HEAD`), and tracked files, each with
/// its fingerprint. Sorted by path.
#[cfg(test)]
pub(crate) fn gather_seen(shelf: &Path, artifact_rels: &[String], scope: &SeenScope<'_>) -> Result<Vec<SeenInput>, SeenStop> {
    gather_seen_with_seeds(shelf, artifact_rels, scope, SystemTime::now()).map(|(seen, _)| seen)
}

/// Like [`gather_seen`], also returning [`StatSeed`] entries for quiesced non-symlink
/// regular files hashed during recording.
pub(crate) fn gather_seen_with_seeds(
    shelf: &Path,
    artifact_rels: &[String],
    scope: &SeenScope<'_>,
    now: SystemTime,
) -> Result<(Vec<SeenInput>, Vec<StatSeed>), SeenStop> {
    let mut read_any = false;
    let mut deps = BTreeSet::<String>::new();
    'artifact: for rel in artifact_rels {
        if !artifact_rel_is_safe(rel) {
            return Err(SeenStop::Refused(format!("{rel} is not a safe artifact path")));
        }
        let (dir, leaf) = match rel.rsplit_once('/') {
            Some((parent, leaf)) => {
                let mut cur = shelf.to_path_buf();
                for part in parent.split('/') {
                    cur.push(part);
                    if !std::fs::symlink_metadata(&cur).is_ok_and(|m| m.is_dir()) {
                        return Err(SeenStop::Refused(format!("{} is not a real directory", cur.display())));
                    }
                }
                (cur, leaf)
            }
            None => (shelf.to_path_buf(), rel.as_str()),
        };
        if Path::new(leaf).extension().is_some_and(|e| e.eq_ignore_ascii_case(PDB_EXT)) {
            continue;
        }
        let stem = Path::new(leaf).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let bare_stem = stem.strip_prefix("lib").map(str::to_string);
        let first = leaf.split('.').next().unwrap_or(leaf).to_string();
        let bare_first = first.strip_prefix("lib").map(str::to_string);
        let mut candidates = Vec::with_capacity(4);
        for candidate in [Some(stem), bare_stem, Some(first), bare_first].into_iter().flatten() {
            if !candidate.is_empty() && !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
        for candidate in candidates {
            let path = dir.join(format!("{candidate}.{DEP_INFO_EXT}"));
            let meta = match std::fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(_) => continue,
            };
            if !meta.is_file() {
                return Err(SeenStop::Refused(format!("{} is not a regular file", path.display())));
            }
            let text = open_unfollowed(&path)
                .and_then(|mut f| read_capped(&mut f, DEP_INFO_LIMIT_BYTES))
                .map_err(|e| SeenStop::Refused(format!("{}: {e}", path.display())))?;
            deps.extend(dep_info_paths(&String::from_utf8_lossy(&text)));
            read_any = true;
            continue 'artifact;
        }
        // An old deps/ entry must not supply the only dep-info for a new
        // metadata output. Otherwise its include_str! inputs go unwatched.
        if leaf.ends_with(".rmeta") {
            return Err(SeenStop::Refused(format!("no dep-info for {rel}")));
        }
    }
    if !read_any {
        return Err(SeenStop::Refused("no dep-info file could be read".to_string()));
    }
    let yard_canonical = std::fs::canonicalize(scope.yard).unwrap_or_else(|_| scope.yard.to_path_buf());
    let skip_roots: Vec<&Path> = scope.skip_roots.iter().map(PathBuf::as_path).collect();
    let volatile_git = volatile_git_paths(scope.checkout_top);
    let deps: Vec<_> = deps.into_iter().collect();
    let gather = |batch: &[String]| gather_seen_batch(batch, scope, now, &yard_canonical, &skip_roots, &volatile_git);
    // Resolving paths in a large dep-info file is costly even if all
    // paths eventually turn out to be tracked. Preserve sorted dependency order
    // across chunks so aliases still resolve identically to the serial pass.
    let (seen, seeds) = if deps.len() < 4 * PARALLEL_SCAN_MIN {
        gather(&deps)?
    } else {
        let workers = std::thread::available_parallelism().map(usize::from).unwrap_or(4).min(4);
        std::thread::scope(|threads| {
            let jobs: Vec<_> = deps.chunks(deps.len().div_ceil(workers))
                .map(|batch| threads.spawn(move || gather(batch)))
                .collect();
            let mut combined = BTreeMap::new();
            let mut seeds = Vec::new();
            for job in jobs {
                let (batch, local) = job.join().map_err(|_| SeenStop::Refused("dep-info worker panicked".into()))??;
                combined.extend(batch);
                seeds.extend(local);
            }
            Ok::<_, SeenStop>((combined, seeds))
        })?
    };
    Ok((seen.into_iter().map(|(path, print)| SeenInput { path, print }).collect(), seeds))
}

fn gather_seen_batch(
    deps: &[String],
    scope: &SeenScope<'_>,
    now: SystemTime,
    yard_canonical: &Path,
    skip_roots: &[&Path],
    volatile_git: &HashSet<PathBuf>,
) -> Result<(BTreeMap<String, SeenPrint>, Vec<StatSeed>), SeenStop> {
    let mut seen: BTreeMap<String, SeenPrint> = BTreeMap::new();
    let mut seeds: Vec<StatSeed> = Vec::new();
    for dep in deps {
        let given = Path::new(dep);
        let abs = if given.is_absolute() {
            lexical_normalise(given)
        } else {
            let abs = lexical_normalise(&scope.tree_top.join(given));
            if std::fs::symlink_metadata(&abs).is_err() {
                return Err(SeenStop::Refused(format!("{dep} does not exist")));
            }
            abs
        };
        if inside_any(&abs, &[scope.yard, yard_canonical]) || inside_any(&abs, skip_roots) {
            continue;
        }
        if matches_volatile_git(&abs, volatile_git) {
            continue;
        }
        let canonical = std::fs::canonicalize(&abs).unwrap_or_else(|_| abs.clone());
        if inside_any(&canonical, &[scope.yard, yard_canonical]) || inside_any(&canonical, skip_roots) {
            continue;
        }
        if matches_volatile_git(&canonical, volatile_git) {
            continue;
        }
        let rel = canonical
            .strip_prefix(scope.checkout_top)
            .or_else(|_| abs.strip_prefix(scope.checkout_top))
            .ok()
            .map(|r| r.to_string_lossy().replace('\\', "/"));
        let recorded = match rel {
            Some(rel) if scope.tracked.contains(&rel) || is_volatile_git_file(&rel) => continue,
            Some(rel) if rel.is_empty() => continue,
            Some(rel) => rel,
            None => match abs.to_str() {
                Some(text) => text.to_string(),
                None => return Err(SeenStop::Refused(format!("{} is not valid UTF-8", abs.display()))),
            },
        };
        if let Some(done) = scope.done
            && let Ok(meta) = std::fs::metadata(&abs)
            && meta.modified().is_ok_and(|m| m >= done)
        {
            return Err(SeenStop::Changed(recorded));
        }
        let cache_path = seen_path(scope.checkout_top, &recorded);
        let (print, seed) = if cache_path == abs {
            print_of_with_seed_scoped(&abs, scope.yard, Some(scope.checkout_top), now)
                .map_err(SeenStop::Refused)?
        } else {
            let same_regular = std::fs::symlink_metadata(&abs).ok().is_some_and(|m| m.is_file())
                && std::fs::symlink_metadata(&cache_path).ok().is_some_and(|m| m.is_file())
                && matches!((InodeStamp::at(&abs), InodeStamp::at(&cache_path)), (Ok(a), Ok(b)) if a == b);
            if same_regular {
                print_of_with_seed_scoped(&cache_path, scope.yard, Some(scope.checkout_top), now)
                    .map_err(SeenStop::Refused)?
            } else {
                (print_of(&abs, scope.yard, scope.checkout_top).map_err(SeenStop::Refused)?, None)
            }
        };
        if let Some(seed) = seed {
            seeds.push(seed);
        }
        seen.insert(recorded, print);
    }
    Ok((seen, seeds))
}

fn scan_env_file(
    path: &Path,
    is_dep_info: bool,
    env_dep_finder: &memchr::memmem::Finder<'_>,
    rerun_finder: &memchr::memmem::Finder<'_>,
    out: &mut BTreeSet<String>,
) -> Result<(), String> {
    let bytes = open_unfollowed(path)
        .and_then(|mut f| read_capped(&mut f, DEP_INFO_LIMIT_BYTES))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if is_dep_info {
        for pos in env_dep_finder.find_iter(&bytes) {
            if pos > 0 && bytes[pos - 1] != b'\n' {
                continue;
            }
            let after = &bytes[pos + ENV_DEP_BYTES.len()..];
            let eol = memchr::memchr(b'\n', after).unwrap_or(after.len());
            let line = after[..eol].strip_suffix(b"\r").unwrap_or(&after[..eol]);
            let raw_name = match memchr::memchr(b'=', line) {
                Some(eq) => &line[..eq],
                None => line,
            };
            let decoded = String::from_utf8_lossy(raw_name);
            let name = decoded.trim();
            if !name.is_empty() && !UNWATCHED_ENV_PREFIXES.iter().any(|p| name.starts_with(p)) {
                out.insert(name.to_string());
            }
        }
    } else {
        for pos in rerun_finder.find_iter(&bytes) {
            let has_prefix = (pos >= 6
                && &bytes[pos - 6..pos] == b"cargo:"
                && (pos == 6 || bytes[pos - 7] == b'\n'))
                || (pos >= 7
                    && &bytes[pos - 7..pos] == b"cargo::"
                    && (pos == 7 || bytes[pos - 8] == b'\n'));
            if !has_prefix {
                continue;
            }
            let after = &bytes[pos + RERUN_ENV_NEEDLE.len()..];
            let eol = memchr::memchr(b'\n', after).unwrap_or(after.len());
            let raw_name = after[..eol].strip_suffix(b"\r").unwrap_or(&after[..eol]);
            let decoded = String::from_utf8_lossy(raw_name);
            let name = decoded.trim();
            if !name.is_empty() && !UNWATCHED_ENV_PREFIXES.iter().any(|p| name.starts_with(p)) {
                out.insert(name.to_string());
            }
        }
    }
    Ok(())
}

/// Every environment variable a build read (§11.8.6): `# env-dep:` lines of dep-info
/// files and `rerun-if-env-changed` lines of build-script outputs, below the profile
/// directory except `incremental/`, `.fingerprint/`, `.whizzler-delta/`, `.wz-splice/`,
/// `*.dSYM` bundles, and nested subdirectories under `build/.../out/`. `CARGO_*` and
/// `__WHIZZLER_*` names are left out.
pub(crate) fn gather_env_names(shelf: &Path) -> Result<BTreeSet<String>, String> {
    scan_env_names(shelf, None)
}

/// Collect check metadata during the existing walk of real profile directories.
/// Both layouts can coexist when a workspace changes Cargo versions.
pub(super) fn gather_check_outputs_and_env(shelf: &Path) -> Result<(Vec<String>, BTreeSet<String>), String> {
    let mut outputs = Vec::new();
    let names = scan_env_names(shelf, Some(&mut outputs))?;
    outputs.sort_unstable();
    Ok((outputs, names))
}

fn scan_env_names(shelf: &Path, mut check_outputs: Option<&mut Vec<String>>) -> Result<BTreeSet<String>, String> {
    let mut candidates: Vec<(PathBuf, bool)> = Vec::new();
    // `(dir, top, build_depth, in_build_out)`
    let mut stack = vec![(shelf.to_path_buf(), true, 0u8, false)];
    while let Some((dir, top, build_depth, in_build_out)) = stack.pop() {
        let listing = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in listing {
            let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
            let kind = entry.file_type().map_err(|e| format!("{}: {e}", entry.path().display()))?;
            let name = entry.file_name();
            if kind.is_dir() {
                if top
                    && (name == INCREMENTAL_DIR
                        || name == FINGERPRINT_DIR
                        || name == DELTA_DIR
                        || name == SPLICE_DIR)
                {
                    continue;
                }
                if Path::new(&name).extension().is_some_and(|e| e == DSYM_EXT) {
                    continue;
                }
                if in_build_out {
                    continue;
                }
                let next_build_depth = if top && name == BUILD_DIR {
                    1
                } else if build_depth > 0 {
                    build_depth.saturating_add(1)
                } else {
                    0
                };
                let next_in_build_out = build_depth >= 2 && name == OUT_DIR;
                stack.push((entry.path(), false, next_build_depth, next_in_build_out));
                continue;
            }
            if !kind.is_file() {
                continue;
            }
            let path = entry.path();
            if let Some(outputs) = check_outputs.as_deref_mut()
                && path.extension().is_some_and(|ext| ext == "rmeta")
            {
                let rel = path.strip_prefix(shelf).map_err(|e| e.to_string())?;
                if rel.starts_with(DEPS_DIR) || rel.starts_with(BUILD_DIR) {
                    let rel = rel.to_str().ok_or_else(|| format!("non-UTF-8 output: {}", path.display()))?.to_owned();
                    #[cfg(windows)]
                    let rel = rel.replace('\\', "/");
                    if artifact_rel_is_safe(&rel) {
                        outputs.push(rel);
                    }
                }
            }
            let is_dep_info = path.extension().is_some_and(|e| e == DEP_INFO_EXT);
            // `output` (classic layout) or `run/stdout` (newer build-directory layout).
            let is_output = name == BUILD_OUTPUT_LEAF || (name == RUN_STDOUT_LEAF && dir.file_name().is_some_and(|d| d == RUN_DIR));
            if !is_dep_info && !is_output {
                continue;
            }
            candidates.push((path, is_dep_info));
        }
    }
    let env_dep_finder = memchr::memmem::Finder::new(ENV_DEP_BYTES);
    let rerun_finder = memchr::memmem::Finder::new(RERUN_ENV_NEEDLE);
    let mut names = BTreeSet::new();
    if candidates.len() < PARALLEL_SCAN_MIN {
        for (path, is_dep_info) in &candidates {
            scan_env_file(path, *is_dep_info, &env_dep_finder, &rerun_finder, &mut names)?;
        }
        return Ok(names);
    }
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(candidates.len());
    let next = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    let outcomes: Vec<Result<BTreeSet<String>, (usize, String)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(|| {
                let mut local = BTreeSet::new();
                while !aborted.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= candidates.len() {
                        break;
                    }
                    let (path, is_dep_info) = &candidates[i];
                    if let Err(err) = scan_env_file(path, *is_dep_info, &env_dep_finder, &rerun_finder, &mut local) {
                        aborted.store(true, Ordering::Relaxed);
                        return Err((i, err));
                    }
                }
                Ok(local)
            }));
        }
        let mut all = Vec::with_capacity(handles.len());
        for handle in handles {
            let outcome = handle
                .join()
                .map_err(|_| "env scan worker panicked".to_string())?;
            all.push(outcome);
        }
        Ok::<_, String>(all)
    })?;
    let mut first_err: Option<(usize, String)> = None;
    for outcome in outcomes {
        match outcome {
            Ok(local) => names.extend(local),
            Err(err) => {
                if first_err.as_ref().is_none_or(|(idx, _)| err.0 < *idx) {
                    first_err = Some(err);
                }
            }
        }
    }
    if let Some((_, err)) = first_err {
        return Err(err);
    }
    Ok(names)
}

/// The current value (or unset) of each name in the Cargo environment. A value that
/// is not valid UTF-8 refuses recording.
pub(crate) fn env_inputs(names: &BTreeSet<String>, lookup: &dyn Fn(&str) -> Option<OsString>) -> Result<Vec<(String, Option<String>)>, String> {
    names
        .iter()
        .map(|name| match lookup(name) {
            None => Ok((name.clone(), None)),
            Some(value) => value
                .into_string()
                .map(|v| (name.clone(), Some(v)))
                .map_err(|_| format!("the value of {name} is not valid UTF-8")),
        })
        .collect()
}

/// Limits of one directory fingerprint.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TreeCap {
    /// Maximum number of counted entries.
    pub entries: u64,
    /// Maximum total bytes of hashed files.
    pub bytes: u64,
    /// Count only files (and symlinks) against `entries`, not directories.
    pub files_only: bool,
}

/// Why a fingerprint could not be computed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PrintFault {
    OverCap,
    Unreadable(String),
}

/// SHA-256 field chain over every entry below `root`, sorted by relative path bytes:
/// `field(rel)`, `field(kind)` (`f`, `x`, `l`, `d`), `field(sha hex | link target | "")`.
/// Symlinks are never followed. `skip(rel, name)` prunes entries (and their subtrees).
pub(crate) fn fingerprint_tree(
    root: &Path,
    skip: &dyn Fn(&str, &OsStr) -> bool,
    cap: TreeCap,
) -> Result<HexKey, PrintFault> {
    fingerprint_tree_inner(root, skip, cap, false, None, None).map(|(key, _, _)| key)
}

type FingerprintTreeOut = (HexKey, Option<i128>, Vec<DirStatSeed>);

fn fingerprint_tree_inner(
    root: &Path,
    skip: &dyn Fn(&str, &OsStr) -> bool,
    cap: TreeCap,
    track_mtime: bool,
    initial_mtime: Option<i128>,
    stat_ctx: Option<&DirStatCacheCtx<'_>>,
) -> Result<FingerprintTreeOut, PrintFault> {
    let mut entries: Vec<(Vec<u8>, &'static str, String)> = Vec::new();
    type PendingTreeFile = (Vec<u8>, &'static str, PathBuf, Option<(InodeStamp, bool)>);
    let mut files: Vec<PendingTreeFile> = Vec::new();
    let mut seeds: Vec<DirStatSeed> = Vec::new();
    let mut counted = 0u64;
    let mut bytes = 0u64;
    let mut max_mtime = if track_mtime { initial_mtime } else { None };
    let mut stack: Vec<(std::path::PathBuf, String)> = vec![(root.to_path_buf(), String::new())];
    while let Some((dir, rel_dir)) = stack.pop() {
        let listing = std::fs::read_dir(&dir).map_err(|e| PrintFault::Unreadable(format!("{}: {e}", dir.display())))?;
        for entry in listing {
            let entry = entry.map_err(|e| PrintFault::Unreadable(format!("{}: {e}", dir.display())))?;
            let name = entry.file_name();
            let name_text = name.to_string_lossy();
            let is_utf8 = matches!(name_text, std::borrow::Cow::Borrowed(_));
            let rel = if rel_dir.is_empty() { name_text.to_string() } else { format!("{rel_dir}/{name_text}") };
            if skip(&rel, &name) {
                continue;
            }
            let path = entry.path();
            let meta = std::fs::symlink_metadata(&path).map_err(|e| PrintFault::Unreadable(format!("{}: {e}", path.display())))?;
            let file_type = meta.file_type();
            if file_type.is_symlink() {
                if track_mtime {
                    max_mtime = None;
                }
                let target = std::fs::read_link(&path).map_err(|e| PrintFault::Unreadable(format!("{}: {e}", path.display())))?;
                counted += 1;
                if counted > cap.entries {
                    return Err(PrintFault::OverCap);
                }
                let key = if is_utf8 { rel.into_bytes() } else { rel_bytes(&rel_dir, &name) };
                entries.push((key, "l", target.to_string_lossy().into_owned()));
            } else if file_type.is_dir() {
                if track_mtime {
                    fold_mtime_ns(&mut max_mtime, &meta);
                }
                if !cap.files_only {
                    counted += 1;
                    if counted > cap.entries {
                        return Err(PrintFault::OverCap);
                    }
                }
                let key = if is_utf8 { rel.as_bytes().to_vec() } else { rel_bytes(&rel_dir, &name) };
                stack.push((path, rel));
                entries.push((key, "d", String::new()));
            } else if file_type.is_file() {
                if track_mtime {
                    fold_mtime_ns(&mut max_mtime, &meta);
                }
                counted += 1;
                if counted > cap.entries {
                    return Err(PrintFault::OverCap);
                }
                bytes = bytes.saturating_add(meta.len());
                if bytes > cap.bytes {
                    return Err(PrintFault::OverCap);
                }
                let kind = if has_exec_bit(&meta) { "x" } else { "f" };
                let key = if is_utf8 { rel.into_bytes() } else { rel_bytes(&rel_dir, &name) };
                let stamp_info = stat_ctx.and_then(|ctx| {
                    let stamp = crate::fsguard::regular_stamp_from_meta(&path, &meta)?;
                    Some((stamp, has_quiesced(&meta, ctx.now)))
                });
                files.push((key, kind, path, stamp_info));
            } else {
                return Err(PrintFault::Unreadable(format!("{} is not a regular file", path.display())));
            }
        }
    }
    let hash_one = |rel: &[u8], kind: &'static str, path: &Path, stamp_info: Option<(InodeStamp, bool)>| {
        if let (Some(ctx), Some((stamp, true))) = (stat_ctx, stamp_info) {
            if let Some(digest) = (ctx.lookup)(path, stamp) {
                return Ok(((rel.to_vec(), kind, HexKey::from_digest(&digest).to_string()), None));
            }
            let (mut file, open_meta) = open_regular_unfollowed(path)
                .map_err(|e| PrintFault::Unreadable(format!("{}: {e}", path.display())))?;
            let open_stamp = crate::fsguard::regular_stamp_of_file(&file, &open_meta);
            let (sha, read_len) = digest_reader(&mut file)
                .map_err(|e| PrintFault::Unreadable(format!("{}: {e}", path.display())))?;
            let seed = (read_len == stamp.len
                && open_stamp == Some(stamp)
                && has_quiesced(&open_meta, ctx.now)
                && file.metadata().ok().is_some_and(|after| {
                    after.is_file()
                        && crate::fsguard::regular_stamp_of_file(&file, &after) == Some(stamp)
                        && has_quiesced(&after, ctx.now)
                }))
            .then(|| (path.to_path_buf(), sha.digest(), stamp));
            return Ok(((rel.to_vec(), kind, sha.to_string()), seed));
        }
        let sha = digest_regular(path).map_err(|e| PrintFault::Unreadable(format!("{}: {e}", path.display())))?;
        Ok::<_, PrintFault>(((rel.to_vec(), kind, sha.to_string()), None))
    };
    if files.len() < PARALLEL_SCAN_MIN {
        for (rel, kind, path, stamp_info) in files {
            let (entry, seed) = hash_one(&rel, kind, &path, stamp_info)?;
            entries.push(entry);
            if let Some(seed) = seed {
                seeds.push(seed);
            }
        }
    } else {
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .min(files.len());
        let next = AtomicUsize::new(0);
        let aborted = AtomicBool::new(false);
        let mut results: Vec<_> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(s.spawn(|| {
                    let mut local = Vec::new();
                    while !aborted.load(Ordering::Relaxed) {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= files.len() {
                            break;
                        }
                        let (rel, kind, path, stamp_info) = &files[i];
                        let res = hash_one(rel, kind, path, *stamp_info);
                        if res.is_err() {
                            aborted.store(true, Ordering::Relaxed);
                        }
                        local.push((i, res));
                    }
                    local
                }));
            }
            let mut all = Vec::with_capacity(files.len());
            for handle in handles {
                let local = handle
                    .join()
                    .map_err(|_| PrintFault::Unreadable("fingerprint_tree worker panicked".to_string()))?;
                all.extend(local);
            }
            Ok::<_, PrintFault>(all)
        })?;
        results.sort_by_key(|(idx, _)| *idx);
        for (_, res) in results {
            let (entry, seed) = res?;
            entries.push(entry);
            if let Some(seed) = seed {
                seeds.push(seed);
            }
        }
    }
    entries.sort();
    let mut hasher = Sha256::new();
    hasher.field(DIRPRINT_TAG);
    for (rel, kind, value) in &entries {
        hasher.field(rel);
        hasher.field(kind);
        hasher.field(value);
    }
    Ok((HexKey::from_digest(&hasher.finish()), max_mtime, seeds))
}

/// The relative path as raw bytes (exact on Unix, lossy elsewhere).
fn rel_bytes(rel_dir: &str, name: &OsStr) -> Vec<u8> {
    #[cfg(unix)]
    let name_bytes = {
        use std::os::unix::ffi::OsStrExt;
        name.as_bytes().to_vec()
    };
    #[cfg(not(unix))]
    let name_bytes = name.to_string_lossy().into_owned().into_bytes();
    if rel_dir.is_empty() {
        name_bytes
    } else {
        let mut out = rel_dir.as_bytes().to_vec();
        out.push(b'/');
        out.extend(name_bytes);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    const WIDE: TreeCap = TreeCap { entries: 1000, bytes: 1 << 30, files_only: false };

    fn no_skip(_: &str, _: &OsStr) -> bool {
        false
    }

    #[test]
    fn dep_info_rhs_words_unescape_and_split() {
        let text = "# comment: a b\n\n/o/app: src/a\\ b.rs\tsrc/c$$d.rs  \\#x \\\\ y \\q\n\
                    C:\\w\\out.d: C:\\w\\src\\lib.rs \\\t$z $$$ é\\ f\n/o/x.rmeta:\nno separator here\n";
        assert_eq!(
            dep_info_paths(text),
            ["src/a b.rs", "src/c$d.rs", "#x", "\\ y", "\\q", "C:\\w\\src\\lib.rs", "\\", "$z", "$$", "é f"]
        );
    }

    #[test]
    fn build_script_env_names_are_read_in_both_layouts() {
        let shelf = scratch_dir("envnames");
        crate::testkit::sow_files(
            &shelf,
            &[
                ("build/old-1/output", b"cargo:rerun-if-env-changed=OLD_VAR\n"),
                ("build/new/0123/run/stdout", b"cargo::rerun-if-env-changed=NEW_VAR\n"),
                ("build/new/0123/stdout", b"cargo::rerun-if-env-changed=NOT_A_SCRIPT\n"),
                ("build/new/0123/out/app-0123.d", b"app: main.rs\n# env-dep:OUT_DEP=1\n"),
            ],
        );
        assert_eq!(
            gather_env_names(&shelf).unwrap().into_iter().collect::<Vec<_>>(),
            ["NEW_VAR", "OLD_VAR", "OUT_DEP"]
        );
        let _ = std::fs::remove_dir_all(&shelf);
    }

    #[test]
    fn gather_env_names_prunes_metadata_dirs_and_nested_out_subdirs() {
        let shelf = scratch_dir("envnames-pruned");
        let keep = shelf.join("build/out/9999/run/stdout");
        std::fs::create_dir_all(keep.parent().unwrap()).unwrap();
        std::fs::write(&keep, b"cargo:rerun-if-env-changed=PKG_NAMED_OUT\n").unwrap();
        for rel in [
            "build/new/0123/out/nested/sub.d",
            ".fingerprint/pkg/dep.d",
            ".whizzler-delta/x.d",
            ".wz-splice/x.d",
            "deps/app.dSYM/Contents/x.d",
        ] {
            let p = shelf.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"# env-dep:IGNORED_VAR=1\n").unwrap();
        }
        assert_eq!(
            gather_env_names(&shelf).unwrap().into_iter().collect::<Vec<_>>(),
            ["PKG_NAMED_OUT"]
        );
        let _ = std::fs::remove_dir_all(&shelf);
    }

    #[test]
    fn gather_env_names_and_dirprint_parallel_paths_match_deterministically() {
        let shelf = scratch_dir("envnames-parallel");
        let mut expected = Vec::new();
        for i in 0..24 {
            let var = format!("PAR_VAR_{i:02}");
            let body = format!("out: src.rs\r\n# env-dep:{var}=val\r\n# env-dep:CARGO_SKIP=1\r\n");
            let file = shelf.join(format!("deps/unit_{i:02}.d"));
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(&file, body).unwrap();
            expected.push(var);
        }
        let names: Vec<String> = gather_env_names(&shelf).unwrap().into_iter().collect();
        assert_eq!(names, expected);

        let first = fingerprint_tree(&shelf, &no_skip, WIDE).unwrap();
        let second = fingerprint_tree(&shelf, &no_skip, WIDE).unwrap();
        assert_eq!(first, second);
        let _ = std::fs::remove_dir_all(&shelf);
    }

    #[test]
    fn dirprint_is_stable_and_sensitive() {
        let dir = scratch_dir("dirprint");
        std::fs::create_dir_all(dir.join("a/b")).unwrap();
        std::fs::write(dir.join("a/b/f.txt"), b"one").unwrap();
        std::fs::write(dir.join("top"), b"two").unwrap();
        let first = fingerprint_tree(&dir, &no_skip, WIDE).unwrap();
        assert_eq!(fingerprint_tree(&dir, &no_skip, WIDE).unwrap(), first);
        std::fs::write(dir.join("a/b/f.txt"), b"ONE").unwrap();
        let changed = fingerprint_tree(&dir, &no_skip, WIDE).unwrap();
        assert_ne!(changed, first);
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::write(dir.join("target/junk"), b"x").unwrap();
        let skip_target = |_: &str, name: &OsStr| name == "target";
        assert_eq!(fingerprint_tree(&dir, &skip_target, WIDE).unwrap(), changed);
        assert_ne!(fingerprint_tree(&dir, &no_skip, WIDE).unwrap(), changed);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("top", dir.join("link")).unwrap();
            assert_ne!(fingerprint_tree(&dir, &skip_target, WIDE).unwrap(), changed);
        }
    }

    #[test]
    fn dirprint_caps_entries_and_bytes() {
        let dir = scratch_dir("dirprint-cap");
        for i in 0..5 {
            std::fs::write(dir.join(format!("f{i}")), vec![0u8; 100]).unwrap();
        }
        let few = TreeCap { entries: 4, bytes: 1 << 20, files_only: true };
        assert_eq!(fingerprint_tree(&dir, &no_skip, few), Err(PrintFault::OverCap));
        let small = TreeCap { entries: 100, bytes: 450, files_only: true };
        assert_eq!(fingerprint_tree(&dir, &no_skip, small), Err(PrintFault::OverCap));
        assert!(fingerprint_tree(&dir, &no_skip, TreeCap { entries: 5, bytes: 500, files_only: true }).is_ok());
    }

    #[test]
    fn batched_seen_inputs_keep_sorted_seeds_and_check_untracked_files() {
        let repo = scratch_dir("seen-batches");
        let yard = repo.join("target");
        let names: Vec<_> = (0..96).map(|i| format!("input-{i:02}")).collect();
        let tracked: HashSet<_> = names.iter().step_by(2).cloned().collect();
        for name in &names {
            std::fs::write(repo.join(name), name.as_bytes()).unwrap();
        }
        let deps = names.iter().rev().cloned().collect::<Vec<_>>().join(" ");
        crate::testkit::sow_files(&yard, &[("app.d", format!("app: {deps}\n").as_bytes())]);
        let scope = SeenScope {
            checkout_top: &repo, tree_top: &repo, yard: &yard, skip_roots: &[], tracked: &tracked, done: None,
        };
        let now = SystemTime::now() + std::time::Duration::from_secs(10);
        let (seen, seeds) = gather_seen_with_seeds(&yard, &["app".into()], &scope, now).unwrap();
        assert_eq!(seen.len(), 48);
        assert_eq!(seeds.len(), seen.len());
        for ((input, ((path, _), _)), name) in seen.iter().zip(&seeds).zip(names.iter().skip(1).step_by(2)) {
            assert_eq!(&input.path, name);
            assert_eq!(Path::new(path), repo.join(name));
        }
        let scope = SeenScope { done: Some(SystemTime::UNIX_EPOCH), ..scope };
        assert_eq!(gather_seen(&yard, &["app".into()], &scope), Err(SeenStop::Changed("input-01".into())));
        let _ = std::fs::remove_dir_all(repo);
    }

    #[test]
    fn gather_seen_skips_volatile_git_index_and_reflog_but_keeps_head_and_refs() {
        let repo = scratch_dir("seen-git-volatile");
        let yard = repo.join("target");
        let shelf = yard.join("debug");
        crate::testkit::sow_files(
            &repo,
            &[
                (".git/HEAD", b"ref: refs/heads/main\n"),
                (".git/index", b"stat-cache-v1"),
                (".git/logs/HEAD", b"0000 1111 commit: init\n"),
                (".git/refs/tags/v1", b"1111111111111111111111111111111111111111\n"),
                ("src/main.rs", b"fn main() {}\n"),
                ("untracked.in", b"hello"),
            ],
        );
        let dep_info = format!(
            "{}: {} {} {} {} {} {}\n",
            shelf.join("app").display(),
            repo.join(".git/index").display(),
            repo.join(".git/logs/HEAD").display(),
            repo.join(".git/HEAD").display(),
            repo.join(".git/refs/tags/v1").display(),
            repo.join("src/main.rs").display(),
            repo.join("untracked.in").display(),
        );
        crate::testkit::sow_files(&shelf, &[("app", b"bin"), ("app.d", dep_info.as_bytes())]);
        let tracked: HashSet<String> = ["src/main.rs".to_string()].into_iter().collect();
        // Set `done` in the past so any non-skipped entry with a current mtime would trigger `Changed`.
        let done = SystemTime::UNIX_EPOCH;
        let scope = SeenScope {
            checkout_top: &repo,
            tree_top: &repo,
            yard: &yard,
            skip_roots: &[],
            tracked: &tracked,
            done: Some(done),
        };
        assert!(matches!(gather_seen(&shelf, &["app".to_string()], &scope), Err(SeenStop::Changed(_))));

        // With `done: None`, `.git/index` and `.git/logs/HEAD` are excluded while HEAD, tags, and untracked stay.
        let scope = SeenScope { done: None, ..scope };
        let seen = gather_seen(&shelf, &["app".to_string()], &scope).expect("seen");
        let paths: Vec<&str> = seen.iter().map(|s| s.path.as_str()).collect();
        assert_eq!(paths, [".git/HEAD", ".git/refs/tags/v1", "untracked.in"]);

        // Even when `done` is in the past and only volatile Git files appear, recording does not abort.
        let only_volatile = format!(
            "{}: {} {} {}\n",
            shelf.join("app").display(),
            repo.join(".git/index").display(),
            repo.join(".git/logs/HEAD").display(),
            repo.join("src/main.rs").display(),
        );
        std::fs::write(shelf.join("app.d"), only_volatile).unwrap();
        let scope = SeenScope { done: Some(done), ..scope };
        let seen = gather_seen(&shelf, &["app".to_string()], &scope).expect("volatile git files ignored");
        assert!(seen.is_empty());
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn gather_seen_reads_dep_info_in_deps_and_build_out_dirs() {
        let repo = scratch_dir("seen-test-dirs");
        let yard = repo.join("target");
        let shelf = yard.join("debug");
        crate::testkit::sow_files(
            &repo,
            &[
                ("src/lib.rs", b"pub fn f() {}\n"),
                ("untracked_deps.txt", b"d1"),
                ("untracked_out.txt", b"o1"),
            ],
        );
        let deps_dep = format!(
            "{}: {} {}\n",
            shelf.join("deps/libapp-1a.rlib").display(),
            repo.join("src/lib.rs").display(),
            repo.join("untracked_deps.txt").display(),
        );
        let out_dep = format!(
            "{}: {} {}\n",
            shelf.join("build/app/2b/out/app-2b").display(),
            repo.join("src/lib.rs").display(),
            repo.join("untracked_out.txt").display(),
        );
        crate::testkit::sow_files(
            &shelf,
            &[
                ("deps/libapp-1a.rlib", b"rlib"),
                ("deps/app-1a.d", deps_dep.as_bytes()),
                ("build/app/2b/out/app-2b", b"harness"),
                ("build/app/2b/out/app-2b.d", out_dep.as_bytes()),
            ],
        );
        let tracked: HashSet<String> = ["src/lib.rs".to_string()].into_iter().collect();
        let scope = SeenScope {
            checkout_top: &repo,
            tree_top: &repo,
            yard: &yard,
            skip_roots: &[],
            tracked: &tracked,
            done: None,
        };
        let seen = gather_seen(
            &shelf,
            &["deps/libapp-1a.rlib".to_string(), "build/app/2b/out/app-2b".to_string()],
            &scope,
        )
        .expect("seen from deps/ and build/*/*/out/");
        let paths: Vec<&str> = seen.iter().map(|s| s.path.as_str()).collect();
        assert_eq!(paths, ["untracked_deps.txt", "untracked_out.txt"]);
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn windows_verbatim_prefix_normalisation_matches_missing_reflog() {
        assert_eq!(
            normalise_windows_path_key(r"\\?\D:\Repo\.git\logs\HEAD"),
            normalise_windows_path_key(r"d:/repo/.git/logs/head")
        );
        assert_eq!(
            normalise_windows_path_key(r"\\?\UNC\server\share\repo\.git\index"),
            normalise_windows_path_key(r"\\SERVER\SHARE\repo\.git\index")
        );
    }

    #[cfg(windows)]
    #[test]
    fn gather_seen_skips_missing_reflog_across_windows_verbatim_prefix() {
        let repo = scratch_dir("seen-git-verbatim");
        let yard = repo.join("target");
        let shelf = yard.join("debug");
        crate::testkit::sow_files(
            &repo,
            &[
                (".git/HEAD", b"ref: refs/heads/main\n"),
                (".git/index", b"stat-cache"),
                ("src/main.rs", b"fn main() {}\n"),
            ],
        );
        let canon_repo = std::fs::canonicalize(&repo).unwrap();
        let bare_repo = PathBuf::from(
            canon_repo
                .to_str()
                .unwrap()
                .strip_prefix(r"\\?\")
                .unwrap_or(canon_repo.to_str().unwrap()),
        );
        let absent_reflog_bare = bare_repo.join(r".git\logs\HEAD");
        assert!(!absent_reflog_bare.exists());
        let dep_info = format!(
            "{}: {} {} {}\n",
            shelf.join("app").display(),
            bare_repo.join(r"src\main.rs").display(),
            bare_repo.join(r".git\index").display(),
            absent_reflog_bare.display(),
        );
        crate::testkit::sow_files(&shelf, &[("app", b"bin"), ("app.d", dep_info.as_bytes())]);
        let tracked: HashSet<String> = ["src/main.rs".to_string()].into_iter().collect();
        let scope = SeenScope {
            checkout_top: &canon_repo,
            tree_top: &canon_repo,
            yard: &yard,
            skip_roots: &[],
            tracked: &tracked,
            done: None,
        };
        let seen = gather_seen(&shelf, &["app".to_string()], &scope).expect("absent reflog skipped");
        assert!(seen.is_empty(), "expected absent reflog to be skipped, got {seen:?}");
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[cfg(unix)]
    #[test]
    fn watched_fifo_is_refused_without_a_writer() {
        let dir = scratch_dir("watch-fifo");
        let assets = dir.join("assets");
        let yard = dir.join("target");
        let file = assets.join("input");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::write(&file, b"original").unwrap();
        assert!(print_of(&file, &yard, &dir).is_ok());
        std::fs::remove_file(&file).unwrap();
        let path = std::ffi::CString::new(file.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: path is a live, NUL-terminated pathname in the test directory.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);

        let (tx, rx) = std::sync::mpsc::channel();
        let checkout = dir.clone();
        let worker = std::thread::spawn(move || {
            let refused = [&file, &assets].into_iter().all(|root| {
                print_of(root, &yard, &checkout).is_err()
                    && print_of_with_max_mtime(root, &yard, &checkout).is_err()
            });
            tx.send(refused).unwrap();
        });
        assert!(rx.recv_timeout(std::time::Duration::from_secs(2)).expect("FIFO read blocked"));
        worker.join().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn directory_watches_include_external_and_nested_git_metadata() {
        let dir = scratch_dir("watch-external-git");
        let repo = dir.join("repo");
        let yard = repo.join("target");
        let shared = dir.join("shared");
        for root in [&repo, &shared] {
            std::fs::create_dir_all(root.join(".git")).unwrap();
            std::fs::write(root.join(".git/HEAD"), b"one").unwrap();
        }
        let fingerprint = |path: &Path| {
            let print = print_of(path, &yard, &repo).unwrap();
            assert_eq!(print_of_with_max_mtime(path, &yard, &repo).unwrap().0, print);
            print
        };
        let before = fingerprint(&shared);
        std::fs::write(shared.join(".git/HEAD"), b"two").unwrap();
        assert_ne!(fingerprint(&shared), before);

        let nested = repo.join("nested/.git");
        std::fs::create_dir_all(&nested).unwrap();
        let before = fingerprint(&repo);
        std::fs::write(repo.join(".git/HEAD"), b"two").unwrap();
        std::fs::create_dir_all(&yard).unwrap();
        assert_eq!(fingerprint(&repo), before);
        std::fs::write(nested.join("HEAD"), b"three").unwrap();
        assert_ne!(fingerprint(&repo), before);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn external_target_directory_does_not_hide_the_watched_repository() {
        let dir = scratch_dir("watch-shared-target");
        let repo = dir.join("repo");
        let shared = dir.join("shared");
        let yard = shared.join("target");
        crate::testkit::sow_files(&dir, &[
            ("repo/.git/HEAD", b"one"),
            ("shared/.git/HEAD", b"one"),
            ("shared/target/foo", b"one"),
        ]);
        let fingerprint = |path: &Path| {
            let print = print_of(path, &yard, &repo).unwrap();
            assert_eq!(print_of_with_max_mtime(path, &yard, &repo).unwrap().0, print);
            print
        };
        let external = || {
            let print = fingerprint(&shared);
            assert_eq!(print_of_with_seed(&shared, &yard, SystemTime::now()).unwrap().0, print);
            print
        };
        let before = external();
        let checkout = fingerprint(&repo);
        std::fs::write(yard.join("foo"), b"two").unwrap();
        assert_eq!(external(), before);
        std::fs::write(repo.join(".git/HEAD"), b"two").unwrap();
        assert_eq!(fingerprint(&repo), checkout);
        assert_eq!(external(), before);
        std::fs::write(shared.join(".git/HEAD"), b"two").unwrap();
        assert_ne!(external(), before);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn print_of_with_max_mtime_matches_print_and_fails_closed_on_symlinks() {
        let dir = scratch_dir("print-max-mtime");
        let yard = dir.join("target");
        let assets = dir.join("assets");
        std::fs::create_dir_all(assets.join("sub")).unwrap();
        let file = assets.join("sub/theme.txt");
        std::fs::write(&file, b"solarized").unwrap();
        let past = SystemTime::now() - std::time::Duration::from_secs(60);
        let mid = past + std::time::Duration::from_secs(10);
        crate::fsguard::set_mtime_unfollowed(&file, mid).unwrap();
        crate::fsguard::set_mtime_unfollowed(&assets.join("sub"), past).unwrap();
        crate::fsguard::set_mtime_unfollowed(&assets, past).unwrap();
        let expected_ns = super::super::system_time_to_ns(std::fs::metadata(&file).unwrap().modified().unwrap()).unwrap();

        let (actual, max_mtime) = print_of_with_max_mtime(&assets, &yard, &dir).expect("dir print with mtime");
        assert_eq!(actual, print_of(&assets, &yard, &dir).expect("dir print"));
        assert_eq!(max_mtime, Some(expected_ns));

        let missing = dir.join("does-not-exist");
        assert_eq!(print_of_with_max_mtime(&missing, &yard, &dir).unwrap(), (SeenPrint::Gone, Some(i128::MIN)));

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("sub/theme.txt", assets.join("sym")).unwrap();
            let (sym_print, sym_max) = print_of_with_max_mtime(&assets, &yard, &dir).expect("dir with symlink");
            assert_eq!(sym_print, print_of(&assets, &yard, &dir).expect("dir print with symlink"));
            assert_eq!(sym_max, None, "symlink inside watched dir must fail closed");
            std::fs::remove_file(assets.join("sym")).unwrap();

            let root_sym = dir.join("assets-link");
            std::os::unix::fs::symlink(&assets, &root_sym).unwrap();
            assert!(print_of(&root_sym, &yard, &dir).is_err());
            assert!(print_of_with_max_mtime(&root_sym, &yard, &dir).is_err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
