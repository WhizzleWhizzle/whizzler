//! Stat-stamped per-file AST scan cache for `whizzler budget`.
//!
//! Stored under `<whizzler_home>/cache/budget-ast-v1/<hash>.tsv` so warm runs skip
//! re-reading and re-parsing unchanged `.rs` files without touching the user's workspace.
//! Invalidates immediately on any `(dev, ino, len, mod_ns, chg_ns)` change, follows
//! symlinks on all platforms, requires quiesced file timestamps before caching, and fails
//! closed (discards the entire cache) on any truncated, malformed, or count-mismatched file.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::Finding;

const CACHE_HEADER: &str = "wz-budget-ast 2";
const CACHE_END: &str = "END";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StatStamp {
    pub dev: u64,
    pub ino: u64,
    pub len: u64,
    pub mod_ns: i128,
    pub chg_ns: i128,
}

impl StatStamp {
    /// Returns `(stamp, is_quiesced)` for `path`, following symlinks on every platform.
    pub(crate) fn at(path: &Path, now: SystemTime) -> Option<(Self, bool)> {
        let meta = fs::metadata(path).ok()?;
        let quiesced = whizzler_depot::has_quiesced(&meta, now);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let stamp = Self {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mod_ns: i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
                chg_ns: i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
            };
            Some((stamp, quiesced))
        }
        #[cfg(windows)]
        {
            let resolved = fs::canonicalize(path).ok()?;
            let s = whizzler_depot::InodeStamp::at(&resolved).ok()?;
            let ns_quiesced = |ns: i128| -> bool {
                if ns < 0 {
                    return false;
                }
                let Ok(secs) = u64::try_from(ns / 1_000_000_000) else {
                    return false;
                };
                let subsec = (ns % 1_000_000_000) as u32;
                let guard = if subsec == 0 {
                    std::time::Duration::from_millis(2_000)
                } else {
                    std::time::Duration::from_millis(25)
                };
                std::time::UNIX_EPOCH
                    .checked_add(std::time::Duration::new(secs, subsec))
                    .and_then(|t| t.checked_add(guard))
                    .is_some_and(|settled| settled < now)
            };
            let stamp = Self {
                dev: s.dev,
                ino: s.ino,
                len: s.len,
                mod_ns: s.mtime_ns,
                chg_ns: s.ctime_ns,
            };
            Some((stamp, quiesced && ns_quiesced(s.mtime_ns) && ns_quiesced(s.ctime_ns)))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let mod_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos() as i128);
            let stamp = Self { dev: 0, ino: 0, len: meta.len(), mod_ns, chg_ns: mod_ns };
            Some((stamp, quiesced))
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CachedFileScan {
    pub stamp: StatStamp,
    pub loc: usize,
    pub pub_items: usize,
    pub findings: Vec<Finding>,
}

#[derive(Default)]
pub(crate) struct AstCache {
    pub entries: HashMap<String, CachedFileScan>,
}

pub(crate) fn cache_path(home: &Path, ws_root: &Path) -> PathBuf {
    let key = whizzler_depot::hash_of_bytes(ws_root.to_string_lossy().as_bytes());
    home.join("cache")
        .join("budget-ast-v1")
        .join(format!("{key}.tsv"))
}

/// Loads the cache strictly; any truncation, unknown line/kind, extra/missing column,
/// finding-count mismatch, or missing `END` sentinel discards the whole cache (fail closed).
pub(crate) fn load(home: &Path, ws_root: &Path) -> AstCache {
    let path = cache_path(home, ws_root);
    let Ok(raw) = fs::read_to_string(&path) else {
        return AstCache::default();
    };
    parse_strict(&raw).unwrap_or_default()
}

fn parse_strict(raw: &str) -> Option<AstCache> {
    let mut lines = raw.lines();
    if lines.next()? != CACHE_HEADER {
        return None;
    }
    let mut entries: HashMap<String, CachedFileScan> = HashMap::new();
    let mut cur_key: Option<String> = None;
    let mut expected_findings: usize = 0;
    let mut saw_end = false;

    for line in lines {
        if saw_end {
            // Trailing garbage after END sentinel.
            return None;
        }
        if line == CACHE_END {
            if let Some(ref k) = cur_key
                && entries.get(k)?.findings.len() != expected_findings
            {
                return None;
            }
            saw_end = true;
            continue;
        }
        if let Some(rest) = line.strip_prefix("F\t") {
            if let Some(ref prev_k) = cur_key
                && entries.get(prev_k)?.findings.len() != expected_findings
            {
                return None;
            }
            let mut cols = rest.split('\t');
            let key = unescape(cols.next()?);
            let dev = cols.next()?.parse::<u64>().ok()?;
            let ino = cols.next()?.parse::<u64>().ok()?;
            let len = cols.next()?.parse::<u64>().ok()?;
            let mod_ns = cols.next()?.parse::<i128>().ok()?;
            let chg_ns = cols.next()?.parse::<i128>().ok()?;
            let loc = cols.next()?.parse::<usize>().ok()?;
            let pub_items = cols.next()?.parse::<usize>().ok()?;
            let finding_count = cols.next()?.parse::<usize>().ok()?;
            if cols.next().is_some() {
                return None;
            }
            if entries.contains_key(&key) {
                return None;
            }
            entries.insert(
                key.clone(),
                CachedFileScan {
                    stamp: StatStamp { dev, ino, len, mod_ns, chg_ns },
                    loc,
                    pub_items,
                    findings: Vec::with_capacity(finding_count.min(64)),
                },
            );
            cur_key = Some(key);
            expected_findings = finding_count;
        } else {
            let rest = line.strip_prefix("D\t")?;
            let k = cur_key.as_ref()?;
            let entry = entries.get_mut(k)?;
            let mut cols = rest.split('\t');
            let kind = parse_kind(cols.next()?)?;
            let krate = unescape(cols.next()?);
            let rel_path = unescape(cols.next()?);
            let item = unescape(cols.next()?);
            let detail = unescape(cols.next()?);
            if cols.next().is_some() {
                return None;
            }
            entry.findings.push(Finding { kind, krate, rel_path, item, detail });
            if entry.findings.len() > expected_findings {
                return None;
            }
        }
    }
    saw_end.then_some(AstCache { entries })
}

pub(crate) fn save(home: &Path, ws_root: &Path, cache: &AstCache) {
    let path = cache_path(home, ws_root);
    let mut out = String::with_capacity(cache.entries.len().saturating_mul(96) + 32);
    out.push_str(CACHE_HEADER);
    out.push('\n');
    let mut keys: Vec<&String> = cache.entries.keys().collect();
    keys.sort();
    for key in keys {
        let e = &cache.entries[key];
        out.push_str("F\t");
        push_escaped(&mut out, key);
        out.push_str(&format!(
            "\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            e.stamp.dev,
            e.stamp.ino,
            e.stamp.len,
            e.stamp.mod_ns,
            e.stamp.chg_ns,
            e.loc,
            e.pub_items,
            e.findings.len()
        ));
        for f in &e.findings {
            out.push_str("D\t");
            out.push_str(f.kind);
            out.push('\t');
            push_escaped(&mut out, &f.krate);
            out.push('\t');
            push_escaped(&mut out, &f.rel_path);
            out.push('\t');
            push_escaped(&mut out, &f.item);
            out.push('\t');
            push_escaped(&mut out, &f.detail);
            out.push('\n');
        }
    }
    out.push_str(CACHE_END);
    out.push('\n');
    let _ = whizzler_depot::swap_in_owner_note(&path, out.as_bytes());
}

fn parse_kind(s: &str) -> Option<&'static str> {
    match s {
        "rmeta_leak" => Some("rmeta_leak"),
        "alloc_in_loop" => Some("alloc_in_loop"),
        "unfinished" => Some("unfinished"),
        _ => None,
    }
}

fn push_escaped(dst: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '\\' => dst.push_str("\\\\"),
            '\t' => dst.push_str("\\t"),
            '\n' => dst.push_str("\\n"),
            '\r' => dst.push_str("\\r"),
            _ => dst.push(ch),
        }
    }
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}
