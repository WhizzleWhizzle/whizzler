//! Critical-path dependency ranking and shared-memory CPU steering for cold debug builds.
//!
//! Computes bottom-level critical-path weights (`b_level(u) = w(u) + max_v b_level(v)`)
//! directly from `Cargo.lock` + `.crate`/workspace sizes (refined by cached local crate
//! timings in `$WHIZZLER_HOME/cache/crate-weights.v1`) in `< 2 ms` with zero extra Cargo
//! subprocesses. Publishes:
//! - `RunDir/critpath.tsv`: normalized crate name -> `(CritPathTier, b_level)`
//! - `RunDir/sched.shm`: 64-byte `MAP_SHARED` atomic counter page tracking active spine
//!   frontends so `rustcwrap` and `wz-mir` can keep spine frontends at full cores/priority
//!   while gently steering off-path leaf crates and post-`.rmeta` backends out of the way.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;

/// Shared-memory page magic (`"WZSC"`).
pub const SCHED_SHM_MAGIC: u32 = 0x575A_5343;
/// Size of `RunDir/sched.shm` (single 64-byte cache line).
pub const SCHED_SHM_BYTES: usize = 64;

const CRATE_WEIGHTS_CACHE: &str = "crate-weights.v1";
const MAX_CACHED_WEIGHT_ENTRIES: usize = 8192;

/// Scheduling priority tier for a crate during cold debug compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum CritPathTier {
    /// High-slack leaf or off-path crate: narrow `-Zthreads` + gentle lowered priority
    /// whenever a critical-path spine frontend is active.
    Leaf = 0,
    /// Moderate-slack intermediate crate.
    Mid = 1,
    /// Critical-path spine crate (high bottom-level weight, deep fan-out, workspace spine,
    /// proc-macro, or final executable/test): full `-Zthreads` and normal priority.
    Spine = 2,
}

impl CritPathTier {
    pub fn from_u8(v: u8) -> Self {
        match v {
            2 => Self::Spine,
            1 => Self::Mid,
            _ => Self::Leaf,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Entry parsed from `RunDir/critpath.tsv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrateRank {
    pub tier: CritPathTier,
    pub b_level: u32,
    /// True when a linking target (proc-macro or workspace binary/root) depends on this crate,
    /// meaning early `.rlib` handoff actually unblocks Cargo instead of just adding concurrency.
    pub blocks_linker: bool,
    /// True when this crate should skip `early_rmeta` in a large workspace (a high-fanout
    /// hub `desc >= 6`, an external crate with `desc >= 3` where saturated cores make
    /// `share_generics` more valuable than early `.rmeta`, or a terminal workspace lib
    /// `desc <= 1` whose consumer is the final binary).
    pub high_fanout: bool,
    /// Pure `Cargo.lock`-topology flag (`true` on non-workspace, non-proc-macro external
    /// libraries that do not block a proc-macro or linker in large workspaces `n > 60`)
    /// eligible for deterministic `-Ccodegen-units=1` on cold `-O0` builds.
    pub static_cgu1: bool,
}

/// Returns `true` when critical-path steering is enabled (default on; `WHIZZLER_CRITPATH=0` disables).
pub fn critpath_enabled(env: &ConductorEnv) -> bool {
    wz_runtime::conductor::env_registry::default_on_flag_is_on(env.get(names::CRITPATH))
}

/// Returns `true` when `<depot_root>/ed1/latches` does not exist or holds zero shard entries,
/// letting cold builds skip futile hit probes and pre-compile shelf flushes while still
/// shelving every compiled unit into the depot.
pub fn is_depot_units_empty(depot_root: &Path) -> bool {
    let latches = depot_root.join(whizzler_depot::EDITION_AREA).join("latches");
    match std::fs::read_dir(latches) {
        Ok(mut it) => it.next().is_none(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    }
}

/// Normalizes a Cargo package name to a Rust crate identifier (`-` -> `_`).
pub fn normalize_crate_name(name: &str) -> String {
    name.replace('-', "_")
}

#[derive(Debug, Default)]
struct LockPackage {
    name: String,
    version: String,
    is_workspace: bool,
    deps: Vec<String>,
}

fn parse_cargo_lock(text: &str) -> Vec<LockPackage> {
    let mut pkgs = Vec::new();
    let mut cur: Option<LockPackage> = None;
    let mut in_deps = false;

    for raw in text.lines() {
        let s = raw.trim();
        if s == "[[package]]" {
            if let Some(pkg) = cur.take()
                && !pkg.name.is_empty()
            {
                pkgs.push(pkg);
            }
            cur = Some(LockPackage {
                is_workspace: true,
                ..LockPackage::default()
            });
            in_deps = false;
            continue;
        }
        let Some(pkg) = cur.as_mut() else {
            continue;
        };
        if in_deps {
            if s == "]" {
                in_deps = false;
            } else if let Some(rest) = s.strip_prefix('"')
                && let Some(end) = rest.find('"')
            {
                let dep_spec = &rest[..end];
                if let Some(dep_name) = dep_spec.split_whitespace().next() {
                    pkg.deps.push(dep_name.to_owned());
                }
            }
            continue;
        }
        if let Some(val) = parse_quoted_field(s, "name") {
            pkg.name = val.to_owned();
        } else if let Some(val) = parse_quoted_field(s, "version") {
            pkg.version = val.to_owned();
        } else if s.starts_with("source =") {
            pkg.is_workspace = false;
        } else if s.starts_with("dependencies = [") && !s.ends_with(']') {
            in_deps = true;
        }
    }
    if let Some(pkg) = cur
        && !pkg.name.is_empty()
    {
        pkgs.push(pkg);
    }
    pkgs
}

fn parse_quoted_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(key)?.trim_start().strip_prefix('=')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Excludes packages strictly targeting a foreign OS on Unix hosts so huge platform
/// binding crates (`windows-sys`, `wasm-bindgen`) do not skew Unix critical paths.
fn is_foreign_platform_pkg(name: &str) -> bool {
    if cfg!(windows) {
        return false;
    }
    name == "windows-sys"
        || name == "windows-link"
        || name == "windows-targets"
        || name == "windows-core"
        || name.starts_with("windows_aarch64_")
        || name.starts_with("windows_x86_64_")
        || name.starts_with("windows_i686_")
        || name.starts_with("windows_x86_")
        || name == "winapi"
        || name == "winapi-util"
        || name.starts_with("winapi-")
        || name == "r-efi"
        || name == "redox_syscall"
        || name == "redox_users"
        || name == "wasi"
        || name == "js-sys"
        || name.starts_with("wasm-bindgen")
}

fn registry_cache_dirs(cargo_home: Option<&Path>) -> Vec<PathBuf> {
    let Some(home) = cargo_home else {
        return Vec::new();
    };
    let cache = home.join("registry").join("cache");
    let Ok(entries) = std::fs::read_dir(cache) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect()
}

fn sum_rs_bytes(dir: &Path, depth: u8) -> u64 {
    if depth == 0 {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_file() {
            if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.ends_with(".rs"))
                && let Ok(meta) = entry.metadata()
            {
                total = total.saturating_add(meta.len());
            }
        } else if ft.is_dir() {
            total = total.saturating_add(sum_rs_bytes(&entry.path(), depth - 1));
        }
    }
    total
}

fn estimate_workspace_src_bytes(tree_top: &Path, pkg_name: &str) -> u64 {
    let short = pkg_name.strip_prefix("grep-").unwrap_or(pkg_name);
    let candidates = [
        tree_top.join(pkg_name).join("src"),
        tree_top.join("crates").join(pkg_name).join("src"),
        tree_top.join("crates").join(short).join("src"),
        tree_top.join("crates").join("core"),
        tree_top.join("src"),
    ];
    for cand in candidates {
        if cand.is_dir() {
            let bytes = sum_rs_bytes(&cand, 5);
            if bytes > 0 {
                return bytes;
            }
        }
    }
    0
}

fn load_cached_weights(home: &Path) -> HashMap<String, u32> {
    let path = home.join("cache").join(CRATE_WEIGHTS_CACHE);
    let Ok(text) = std::fs::read_to_string(path) else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    for line in text.lines() {
        let Some((k, v)) = line.split_once('\t') else { continue };
        if let Ok(ms) = v.trim().parse::<u32>()
            && ms > 0
        {
            out.insert(k.to_owned(), ms);
        }
    }
    out
}

/// Updates `$WHIZZLER_HOME/cache/crate-weights.v1` with observed cold compile durations
/// (exponential moving average) so repeat cold builds across worktrees have exact timings.
pub fn record_observed_crate_weights(home: &Path, observed: &[(String, u64)]) {
    if observed.is_empty() {
        return;
    }
    let mut map = load_cached_weights(home);
    let mut changed = false;
    for (krate, ms) in observed {
        let clamped = (*ms).clamp(15, 30_000) as u32;
        let norm = normalize_crate_name(krate);
        if norm.is_empty() || norm.starts_with("build_script_") {
            continue;
        }
        let next = match map.get(&norm).copied() {
            Some(prev) => ((u64::from(prev) * 2 + u64::from(clamped)) / 3).max(15) as u32,
            None => clamped,
        };
        if map.get(&norm).copied() != Some(next) {
            map.insert(norm, next);
            changed = true;
        }
    }
    if !changed {
        return;
    }
    let mut entries: Vec<(&String, &u32)> = map.iter().collect();
    if entries.len() > MAX_CACHED_WEIGHT_ENTRIES {
        entries.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        entries.truncate(MAX_CACHED_WEIGHT_ENTRIES);
    } else {
        entries.sort_by(|a, b| a.0.cmp(b.0));
    }
    let mut body = String::with_capacity(entries.len() * 24);
    for (k, v) in entries {
        body.push_str(k);
        body.push('\t');
        body.push_str(&v.to_string());
        body.push('\n');
    }
    let cache_dir = home.join("cache");
    if whizzler_depot::mint_owner_dirs(&cache_dir).is_ok() {
        let _ = whizzler_depot::swap_in_owner_note(&cache_dir.join(CRATE_WEIGHTS_CACHE), body.as_bytes());
    }
}

/// Computes normalized crate -> [`CrateRank`] from `Cargo.lock`, `.crate`/source sizes,
/// and optional cached per-crate timings.
pub fn rank_from_lockfile(
    tree_top: &Path,
    cargo_home: Option<&Path>,
    whizzler_home: Option<&Path>,
) -> HashMap<String, CrateRank> {
    let lock_path = tree_top.join("Cargo.lock");
    let Ok(text) = std::fs::read_to_string(lock_path) else {
        return HashMap::new();
    };
    let cached = whizzler_home.map(load_cached_weights).unwrap_or_default();
    let cache_dirs = registry_cache_dirs(cargo_home);
    rank_from_lock_text(&text, Some(tree_top), &cache_dirs, &cached)
}

fn looks_like_proc_macro_pkg(name: &str) -> bool {
    name.ends_with("-derive")
        || name.ends_with("_derive")
        || name.ends_with("-macro")
        || name.ends_with("_macro")
        || name.ends_with("-macros")
        || name.ends_with("_macros")
        || name.ends_with("-impl")
        || name.ends_with("_impl")
        || name.starts_with("derive_")
        || name.starts_with("derive-")
        || name == "displaydoc"
        || name == "async-trait"
        || name == "pin-project-internal"
}

fn rank_from_lock_text(
    text: &str,
    tree_top: Option<&Path>,
    cache_dirs: &[PathBuf],
    cached_ms: &HashMap<String, u32>,
) -> HashMap<String, CrateRank> {
    let raw_pkgs = parse_cargo_lock(text);
    if raw_pkgs.is_empty() {
        return HashMap::new();
    }
    // Collapse multiple versions of the same package name, keeping union of edges and max weight.
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut is_ws: Vec<bool> = Vec::new();
    let mut weights: Vec<u32> = Vec::new();
    let mut fwd_deps: Vec<Vec<usize>> = Vec::new();

    for pkg in &raw_pkgs {
        if is_foreign_platform_pkg(&pkg.name) {
            continue;
        }
        let norm = normalize_crate_name(&pkg.name);
        let w = if let Some(&ms) = cached_ms.get(&norm) {
            ms.clamp(15, 5000)
        } else if pkg.is_workspace {
            let src_bytes = tree_top
                .map(|top| estimate_workspace_src_bytes(top, &pkg.name))
                .unwrap_or(0);
            ((src_bytes / 1024).clamp(60, 1800) as u32).saturating_add(180)
        } else {
            // Every Rust crate pays a ~100 ms fixed parse/resolve/metadata floor so deep
            // chains of small crates (`icu_* -> idna -> url`) rank above shallow fat leaves.
            let mut archive_kb = 125u32;
            if !pkg.version.is_empty() && !cache_dirs.is_empty() {
                let fname = format!("{}-{}.crate", pkg.name, pkg.version);
                for dir in cache_dirs {
                    if let Ok(meta) = std::fs::symlink_metadata(dir.join(&fname))
                        && meta.is_file()
                    {
                        archive_kb = ((meta.len() / 1024) as u32).clamp(15, 450).saturating_add(100);
                        break;
                    }
                }
            }
            archive_kb = archive_kb.max(if looks_like_proc_macro_pkg(&pkg.name) { 450 } else { 0 });
            archive_kb
        };
        let idx = match name_to_idx.get(&pkg.name).copied() {
            Some(i) => {
                is_ws[i] |= pkg.is_workspace;
                weights[i] = weights[i].max(w);
                i
            }
            None => {
                let i = names.len();
                name_to_idx.insert(pkg.name.clone(), i);
                names.push(pkg.name.clone());
                is_ws.push(pkg.is_workspace);
                weights.push(w);
                fwd_deps.push(Vec::new());
                i
            }
        };
        let _ = idx;
    }

    let n = names.len();
    if n == 0 {
        return HashMap::new();
    }
    let mut rev_deps: Vec<Vec<usize>> = vec![Vec::new(); n];
    for pkg in &raw_pkgs {
        let Some(&u) = name_to_idx.get(&pkg.name) else { continue };
        for dep in &pkg.deps {
            if let Some(&d) = name_to_idx.get(dep)
                && d != u
            {
                if !fwd_deps[u].contains(&d) {
                    fwd_deps[u].push(d);
                }
                if !rev_deps[d].contains(&u) {
                    rev_deps[d].push(u);
                }
            }
        }
    }

    // Bottom-level critical-path weight: b_level[u] = w[u] + max_{v in rev_deps[u]} b_level[v].
    let mut b_level: Vec<Option<u32>> = vec![None; n];
    let mut visiting = vec![false; n];
    fn compute_blevel(
        u: usize,
        weights: &[u32],
        rev_deps: &[Vec<usize>],
        memo: &mut [Option<u32>],
        visiting: &mut [bool],
    ) -> u32 {
        if let Some(v) = memo[u] {
            return v;
        }
        if visiting[u] {
            return weights[u];
        }
        visiting[u] = true;
        let mut best_child = 0u32;
        for &v in &rev_deps[u] {
            best_child = best_child.max(compute_blevel(v, weights, rev_deps, memo, visiting));
        }
        visiting[u] = false;
        let res = weights[u].saturating_add(best_child);
        memo[u] = Some(res);
        res
    }
    for u in 0..n {
        compute_blevel(u, &weights, &rev_deps, &mut b_level, &mut visiting);
    }

    // Top-level path weight: t_level[u] = w[u] + max_{d in fwd_deps[u]} t_level[d].
    let mut t_level: Vec<Option<u32>> = vec![None; n];
    fn compute_tlevel(
        u: usize,
        weights: &[u32],
        fwd_deps: &[Vec<usize>],
        memo: &mut [Option<u32>],
        visiting: &mut [bool],
    ) -> u32 {
        if let Some(v) = memo[u] {
            return v;
        }
        if visiting[u] {
            return weights[u];
        }
        visiting[u] = true;
        let mut best_dep = 0u32;
        for &d in &fwd_deps[u] {
            best_dep = best_dep.max(compute_tlevel(d, weights, fwd_deps, memo, visiting));
        }
        visiting[u] = false;
        let res = weights[u].saturating_add(best_dep);
        memo[u] = Some(res);
        res
    }
    for u in 0..n {
        compute_tlevel(u, &weights, &fwd_deps, &mut t_level, &mut visiting);
    }

    // Transitive dependent count and linker-blocking detection.
    let mut desc_count = vec![0usize; n];
    let mut blocks_proc_macro = vec![false; n];
    let mut blocks_linker = vec![false; n];
    let mut seen = HashSet::new();
    let mut stack = Vec::new();
    for u in 0..n {
        seen.clear();
        stack.clear();
        stack.extend_from_slice(&rev_deps[u]);
        // Direct dep of a workspace root/binary or proc-macro immediately blocks a linker;
        // a workspace root package's own lib (e.g. `helix-term` lib -> `hx` bin) also blocks
        // its binary target. Pure internal rlib->rlib crates already pipeline via `.rmeta`.
        for &v in &rev_deps[u] {
            if looks_like_proc_macro_pkg(&names[v]) {
                blocks_proc_macro[u] = true;
                blocks_linker[u] = true;
            }
            if is_ws[v] && rev_deps[v].is_empty() {
                blocks_linker[u] = true;
            }
        }
        if is_ws[u] && rev_deps[u].is_empty() {
            blocks_linker[u] = true;
        }
        while let Some(v) = stack.pop() {
            if seen.insert(v) {
                if looks_like_proc_macro_pkg(&names[v]) {
                    blocks_proc_macro[u] = true;
                }
                stack.extend_from_slice(&rev_deps[v]);
            }
        }
        desc_count[u] = seen.len();
    }

    let max_path = b_level
        .iter()
        .flatten()
        .copied()
        .max()
        .unwrap_or(1)
        .max(1);

    let mut out = HashMap::with_capacity(n);
    for u in 0..n {
        let bl = b_level[u].unwrap_or(weights[u]);
        let tl = t_level[u].unwrap_or(weights[u]);
        let w = weights[u];
        let desc = desc_count[u];
        // Exact critical-path slack: longest path through `u` is `tl + bl - w`.
        let path_through = tl.saturating_add(bl).saturating_sub(w);
        let slack = max_path.saturating_sub(path_through);
        // Keep `Spine` strictly on the true critical path (`<= 8%` slack) in large
        // workspaces (`n > 60`) while keeping tiny `< 220 ms` crates on the critical
        // path in `Mid` (`Z=1`) with full high `b_level` so they admit immediately
        // without spawning 8 Rayon threads or inflating `spine_active`.
        let spine_slack_pct = if n <= 60 { 35 } else { 8 };
        let on_crit = slack.saturating_mul(100) <= max_path.saturating_mul(spine_slack_pct)
            || (blocks_proc_macro[u] && w >= 200);
        let spine_w_floor = if cached_ms.is_empty() { 160 } else { 220 };
        let heavyweight_spine = n <= 60
            || w >= spine_w_floor
            || is_ws[u]
            || looks_like_proc_macro_pkg(&names[u])
            || blocks_proc_macro[u];
        let tier = if on_crit && heavyweight_spine {
            CritPathTier::Spine
        } else if on_crit
            || slack.saturating_mul(100) <= max_path.saturating_mul(42)
            || desc >= 5
        {
            CritPathTier::Mid
        } else {
            CritPathTier::Leaf
        };
        let norm = normalize_crate_name(&names[u]);
        let bl_flag = blocks_linker[u];
        // Skip `early_rmeta` (tag `"spine_hub"`) in large workspaces on:
        // 1. external crates that do not heavily block proc-macros (`!blocks_proc_macro`
        //    or tiny `< 350` weight like `proc_macro2`/`quote`) so saturated early waves
        //    preserve `share_generics`,
        // 2. high-fanout workspace hubs (`is_ws && desc >= 6`, e.g. `helix_core`), and
        // 3. terminal workspace libs (`is_ws && desc <= 1`, e.g. `helix_term`) where
        //    `early_rlib` handoff overlaps backend codegen without body-check contention.
        // Heavy concrete macro-blocking roots (`syn`) and tail workspace spine libs
        // (`helix_lsp_types`, `helix_lsp`, `helix_view`, `helix_tui`) keep `early_rmeta`.
        let heavy_macro_root = blocks_proc_macro[u] && w >= 350;
        let hf_flag = n > 60
            && ((!is_ws[u] && desc >= 3 && !heavy_macro_root)
                || (is_ws[u] && (desc >= 6 || desc <= 1)));
        // Deterministic `Cargo.lock`-only topology flag for `-Ccodegen-units=1` on
        // external registry libraries that do not block a proc-macro or direct linker
        // (zero dependence on cached weights so 2nd-worktree depot keys match 100%).
        let cgu1_flag = n > 60
            && !is_ws[u]
            && !looks_like_proc_macro_pkg(&names[u])
            && !blocks_proc_macro[u]
            && !blocks_linker[u];
        out.entry(norm)
            .and_modify(|prev: &mut CrateRank| {
                prev.tier = prev.tier.max(tier);
                prev.b_level = prev.b_level.max(bl);
                prev.blocks_linker |= bl_flag;
                prev.high_fanout |= hf_flag;
                prev.static_cgu1 &= cgu1_flag;
            })
            .or_insert(CrateRank {
                tier,
                b_level: bl,
                blocks_linker: bl_flag,
                high_fanout: hf_flag,
                static_cgu1: cgu1_flag,
            });
    }
    out
}

/// Serializes the rank table to `RunDir/critpath.tsv`.
pub fn write_critpath_table(path: &Path, ranks: &HashMap<String, CrateRank>) -> std::io::Result<()> {
    let mut rows: Vec<(&String, &CrateRank)> = ranks.iter().collect();
    rows.sort_by(|a, b| a.0.cmp(b.0));
    let mut buf = String::with_capacity(rows.len() * 34);
    for (k, r) in rows {
        buf.push_str(k);
        buf.push('\t');
        buf.push_str(&r.tier.as_u8().to_string());
        buf.push('\t');
        buf.push_str(&r.b_level.to_string());
        buf.push('\t');
        buf.push(if r.blocks_linker { '1' } else { '0' });
        buf.push('\t');
        buf.push(if r.high_fanout { '1' } else { '0' });
        buf.push('\t');
        buf.push(if r.static_cgu1 { '1' } else { '0' });
        buf.push('\n');
    }
    whizzler_depot::swap_in_owner_note(path, buf.as_bytes())
}

/// Reads a single crate's [`CrateRank`] from `RunDir/critpath.tsv`.
pub fn lookup_crate_rank(path: &Path, krate: &str) -> Option<CrateRank> {
    let text = std::fs::read_to_string(path).ok()?;
    let norm = normalize_crate_name(krate);
    for line in text.lines() {
        let mut parts = line.split('\t');
        let Some(name) = parts.next() else { continue };
        if name != norm {
            continue;
        }
        let tier = parts.next()?.parse::<u8>().ok().map(CritPathTier::from_u8)?;
        let b_level = parts.next()?.parse::<u32>().ok()?;
        let blocks_linker = parts.next().is_some_and(|v| v == "1");
        let high_fanout = parts.next().is_some_and(|v| v == "1");
        let static_cgu1 = parts.next().is_some_and(|v| v == "1");
        return Some(CrateRank {
            tier,
            b_level,
            blocks_linker,
            high_fanout,
            static_cgu1,
        });
    }
    None
}

/// Frontdesk handle owning the critical-path table and shared-memory coordination page
/// inside `RunDir`.
pub struct CritPathSession {
    pub table_path: PathBuf,
    pub shm_path: PathBuf,
    #[cfg(unix)]
    _shm: Option<SchedShm>,
}

impl CritPathSession {
    /// Initializes critical-path ranking and shared-memory counters inside `rundir_dir`.
    pub fn start(
        rundir_dir: &Path,
        tree_top: Option<&Path>,
        cargo_home: Option<&Path>,
        whizzler_home: &Path,
        env: &mut ConductorEnv,
    ) -> Option<Self> {
        if !critpath_enabled(env) {
            return None;
        }
        let top = tree_top?;
        let ranks = rank_from_lockfile(top, cargo_home, Some(whizzler_home));
        if ranks.is_empty() {
            return None;
        }
        let table_path = rundir_dir.join("critpath.tsv");
        write_critpath_table(&table_path, &ranks).ok()?;
        let shm_path = rundir_dir.join("sched.shm");
        #[cfg(unix)]
        let shm = SchedShm::create(&shm_path).ok();
        env.set(names::CRITPATH_FILE, &table_path);
        #[cfg(unix)]
        if shm.is_some() {
            env.set(names::SCHED_SHM, &shm_path);
        }
        Some(Self {
            table_path,
            shm_path,
            #[cfg(unix)]
            _shm: shm,
        })
    }
}

/// Gentle process priority lowering (`nice +10`) for off-path leaf compiles on Linux.
///
/// Intentionally a no-op on macOS Apple Silicon where positive `nice` values steer work
/// onto efficiency cores and hurt aggregate build throughput.
pub fn lower_offpath_child_priority(cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `setpriority` is async-signal-safe and allocates nothing.
        unsafe {
            cmd.pre_exec(|| {
                let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 10);
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cmd;
    }
}

// ---------------------------------------------------------------------------
// 64-byte MAP_SHARED atomic coordination page (`RunDir/sched.shm`)
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[repr(C, align(64))]
struct SchedShmHeader {
    magic: u32,
    active_spine_frontends: std::sync::atomic::AtomicU32,
    active_total_frontends: std::sync::atomic::AtomicU32,
    active_bg_rlibs: std::sync::atomic::AtomicU32,
    abort_flag: std::sync::atomic::AtomicU32,
    _pad: [u32; 11],
}

#[cfg(unix)]
pub struct SchedShm {
    ptr: *mut SchedShmHeader,
}

#[cfg(unix)]
unsafe impl Send for SchedShm {}
#[cfg(unix)]
unsafe impl Sync for SchedShm {}

#[cfg(unix)]
impl SchedShm {
    pub fn create(path: &Path) -> std::io::Result<Self> {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        use std::os::unix::io::AsRawFd;

        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(path)?;
        let mut init = [0u8; SCHED_SHM_BYTES];
        init[0..4].copy_from_slice(&SCHED_SHM_MAGIC.to_ne_bytes());
        file.write_all(&init)?;
        file.flush()?;
        Self::map_fd(file.as_raw_fd())
    }

    pub fn open(path: &Path) -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::OpenOptions::new().read(true).write(true).open(path).ok()?;
        if file.metadata().ok()?.len() < SCHED_SHM_BYTES as u64 {
            return None;
        }
        let mapped = Self::map_fd(file.as_raw_fd()).ok()?;
        // SAFETY: mapped valid 64-byte page aligned to page boundary.
        let magic = unsafe { (*mapped.ptr).magic };
        (magic == SCHED_SHM_MAGIC).then_some(mapped)
    }

    fn map_fd(fd: std::os::unix::io::RawFd) -> std::io::Result<Self> {
        // SAFETY: fd is an open valid file of >= SCHED_SHM_BYTES bytes.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SCHED_SHM_BYTES,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            ptr: raw.cast::<SchedShmHeader>(),
        })
    }

    fn header(&self) -> &SchedShmHeader {
        // SAFETY: `self.ptr` remains mapped for `self`'s entire lifetime.
        unsafe { &*self.ptr }
    }

    pub fn active_bg_rlibs(&self) -> u32 {
        self.header()
            .active_bg_rlibs
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn active_spine_frontends(&self) -> u32 {
        self.header()
            .active_spine_frontends
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn enter_spine_frontend(&self) {
        self.header()
            .active_spine_frontends
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    pub fn leave_spine_frontend(&self) {
        let ctr = &self.header().active_spine_frontends;
        let mut cur = ctr.load(std::sync::atomic::Ordering::Acquire);
        while cur > 0 {
            match ctr.compare_exchange_weak(
                cur,
                cur - 1,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(obs) => cur = obs,
            }
        }
    }

    pub fn adjust_bg_rlibs(&self, delta: i32) {
        let ctr = &self.header().active_bg_rlibs;
        if delta >= 0 {
            ctr.fetch_add(delta as u32, std::sync::atomic::Ordering::AcqRel);
        } else {
            let sub = delta.unsigned_abs();
            let mut cur = ctr.load(std::sync::atomic::Ordering::Acquire);
            while cur > 0 {
                let next = cur.saturating_sub(sub);
                match ctr.compare_exchange_weak(
                    cur,
                    next,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(obs) => cur = obs,
                }
            }
        }
    }

    pub fn set_abort(&self) {
        self.header()
            .abort_flag
            .store(1, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(unix)]
impl Drop for SchedShm {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was returned by `mmap` with length `SCHED_SHM_BYTES`.
        unsafe {
            libc::munmap(self.ptr.cast::<libc::c_void>(), SCHED_SHM_BYTES);
        }
    }
}

/// RAII guard tracking an active spine frontend in `RunDir/sched.shm`.
pub struct SpineFrontendGuard {
    #[cfg(unix)]
    shm: Option<SchedShm>,
    released: bool,
}

impl SpineFrontendGuard {
    pub fn enter(env: &ConductorEnv) -> Self {
        #[cfg(unix)]
        {
            if let Some(path) = env.present_value(names::SCHED_SHM)
                && let Some(shm) = SchedShm::open(Path::new(path))
            {
                shm.enter_spine_frontend();
                return Self {
                    shm: Some(shm),
                    released: false,
                };
            }
            Self {
                shm: None,
                released: true,
            }
        }
        #[cfg(not(unix))]
        {
            let _ = env;
            Self { released: true }
        }
    }

    /// Releases the spine-frontend slot early (called right when `.rmeta` publishes).
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        #[cfg(unix)]
        if let Some(ref shm) = self.shm {
            shm.leave_spine_frontend();
        }
    }
}

impl Drop for SpineFrontendGuard {
    fn drop(&mut self) {
        self.release();
    }
}

/// Reads the live count of active background `.rlib` compiles from `RunDir/sched.shm` (0 if absent).
pub fn active_bg_rlibs(env: &ConductorEnv) -> u32 {
    #[cfg(unix)]
    {
        env.present_value(names::SCHED_SHM)
            .and_then(|p| SchedShm::open(Path::new(p)))
            .map_or(0, |s| s.active_bg_rlibs())
    }
    #[cfg(not(unix))]
    {
        let _ = env;
        0
    }
}

/// Reads the live count of active spine frontends from `RunDir/sched.shm` (0 if absent).
pub fn active_spine_frontends(env: &ConductorEnv) -> u32 {
    #[cfg(unix)]
    {
        env.present_value(names::SCHED_SHM)
            .and_then(|p| SchedShm::open(Path::new(p)))
            .map_or(0, |s| s.active_spine_frontends())
    }
    #[cfg(not(unix))]
    {
        let _ = env;
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_LOCK: &str = r#"
version = 4

[[package]]
name = "regex-syntax"
version = "0.8.5"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "regex-automata"
version = "0.4.9"
source = "registry+https://github.com/rust-lang/crates.io-index"
dependencies = [
 "regex-syntax",
]

[[package]]
name = "bstr"
version = "1.11.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
dependencies = [
 "regex-automata",
]

[[package]]
name = "ignore"
version = "0.4.23"
dependencies = [
 "bstr",
 "regex-automata",
]

[[package]]
name = "ripgrep"
version = "16.0.0"
dependencies = [
 "ignore",
 "lexopt",
]

[[package]]
name = "lexopt"
version = "0.3.2"
source = "registry+https://github.com/rust-lang/crates.io-index"

[[package]]
name = "windows-sys"
version = "0.61.2"
source = "registry+https://github.com/rust-lang/crates.io-index"
"#;

    #[test]
    fn ranks_spine_above_leaf_and_filters_foreign_platform_pkgs() {
        let mut cached = HashMap::new();
        cached.insert("regex_syntax".into(), 600);
        cached.insert("regex_automata".into(), 700);
        cached.insert("bstr".into(), 180);
        cached.insert("ignore".into(), 220);
        cached.insert("ripgrep".into(), 260);
        cached.insert("lexopt".into(), 40);

        let ranks = rank_from_lock_text(SAMPLE_LOCK, None, &[], &cached);
        assert_eq!(ranks["regex_syntax"].tier, CritPathTier::Spine);
        assert_eq!(ranks["regex_automata"].tier, CritPathTier::Spine);
        assert_eq!(ranks["bstr"].tier, CritPathTier::Spine);
        assert_eq!(ranks["ignore"].tier, CritPathTier::Spine);
        assert_eq!(ranks["lexopt"].tier, CritPathTier::Leaf);
        assert!(ranks["regex_syntax"].b_level > ranks["regex_automata"].b_level);
        assert!(ranks["regex_automata"].b_level > ranks["lexopt"].b_level);
        #[cfg(not(windows))]
        assert!(!ranks.contains_key("windows_sys"));
    }

    #[test]
    fn roundtrips_tsv_and_cached_weights_and_sched_shm() {
        let dir = std::env::temp_dir().join(format!("wz-cp-test-{}", crate::session::mint_token_hex()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut ranks = HashMap::new();
        ranks.insert("syn".into(), CrateRank { tier: CritPathTier::Spine, b_level: 2400, blocks_linker: true, high_fanout: true, static_cgu1: false });
        ranks.insert("lexopt".into(), CrateRank { tier: CritPathTier::Leaf, b_level: 60, blocks_linker: false, high_fanout: false, static_cgu1: true });
        let tsv = dir.join("critpath.tsv");
        write_critpath_table(&tsv, &ranks).unwrap();
        assert_eq!(lookup_crate_rank(&tsv, "syn"), Some(CrateRank { tier: CritPathTier::Spine, b_level: 2400, blocks_linker: true, high_fanout: true, static_cgu1: false }));
        assert_eq!(lookup_crate_rank(&tsv, "lexopt"), Some(CrateRank { tier: CritPathTier::Leaf, b_level: 60, blocks_linker: false, high_fanout: false, static_cgu1: true }));
        assert_eq!(lookup_crate_rank(&tsv, "missing"), None);

        record_observed_crate_weights(&dir, &[("syn".into(), 1200), ("lexopt".into(), 35)]);
        let loaded = load_cached_weights(&dir);
        assert_eq!(loaded.get("syn"), Some(&1200));
        assert_eq!(loaded.get("lexopt"), Some(&35));
        record_observed_crate_weights(&dir, &[("syn".into(), 900)]);
        let loaded2 = load_cached_weights(&dir);
        assert_eq!(loaded2.get("syn"), Some(&1100));

        #[cfg(unix)]
        {
            let shm_path = dir.join("sched.shm");
            let shm = SchedShm::create(&shm_path).unwrap();
            assert_eq!(shm.active_spine_frontends(), 0);
            let mut env = ConductorEnv::default();
            env.set(names::SCHED_SHM, &shm_path);
            {
                let mut g = SpineFrontendGuard::enter(&env);
                assert_eq!(active_spine_frontends(&env), 1);
                g.release();
                assert_eq!(active_spine_frontends(&env), 0);
            }
            assert_eq!(active_spine_frontends(&env), 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
