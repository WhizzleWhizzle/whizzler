//! Parses `<test_binary>.whizzler-testgraph` (JSON v1) and selects affected tests fail-closed.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::rustcwrap::depinfo::WORKSPACE_ALIAS;
use crate::splice::image::sidecar;
use crate::toolfacts::cargo_layout::canonical_clean;

pub const TESTGRAPH_SUFFIX: &str = "whizzler-testgraph";
pub const TESTGRAPH_VERSION: u64 = 1;
pub const MAX_SCOPED_PERCENT: usize = 80;
const MAX_FILTER_ARG_BYTES: usize = 24 * 1024;

pub fn testgraph_path(test_binary: &Path) -> PathBuf {
    let mut out = test_binary.as_os_str().to_os_string();
    out.push(".");
    out.push(TESTGRAPH_SUFFIX);
    PathBuf::from(out)
}

pub fn sidecar_testgraph_path(test_binary: &Path) -> PathBuf {
    sidecar(test_binary, TESTGRAPH_SUFFIX)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    Missing,
    Corrupt(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing => f.write_str("missing .whizzler-testgraph"),
            Self::Corrupt(m) => write!(f, "corrupt .whizzler-testgraph: {m}"),
        }
    }
}

impl std::error::Error for GraphError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestGraph {
    pub version: u64,
    pub crate_name: String,
    pub all_tests: Vec<String>,
    pub always_run: Vec<String>,
    pub file_to_tests: BTreeMap<String, Vec<String>>,
    pub def_to_tests: BTreeMap<String, Vec<String>>,
    pub global_fallback_reason: Option<String>,
}

fn str_list(v: Option<&Value>, f: &str) -> Result<Vec<String>, GraphError> {
    let a = v
        .and_then(Value::as_array)
        .ok_or_else(|| GraphError::Corrupt(format!("missing `{f}`")))?;
    a.iter()
        .map(|i| {
            i.as_str()
                .map(str::to_string)
                .ok_or_else(|| GraphError::Corrupt(format!("bad `{f}`")))
        })
        .collect()
}

fn str_map(v: Option<&Value>, f: &str) -> Result<BTreeMap<String, Vec<String>>, GraphError> {
    let o = v
        .and_then(Value::as_object)
        .ok_or_else(|| GraphError::Corrupt(format!("missing `{f}`")))?;
    o.iter()
        .map(|(k, val)| Ok((k.clone(), str_list(Some(val), f)?)))
        .collect()
}

impl TestGraph {
    pub fn parse(text: &str) -> Result<Self, GraphError> {
        let doc: Value = serde_json::from_str(text).map_err(|e| GraphError::Corrupt(e.to_string()))?;
        let o = doc
            .as_object()
            .ok_or_else(|| GraphError::Corrupt("root not object".into()))?;
        let version = o
            .get("version")
            .and_then(Value::as_u64)
            .ok_or_else(|| GraphError::Corrupt("missing version".into()))?;
        if version != TESTGRAPH_VERSION {
            return Err(GraphError::Corrupt(format!("version {version}")));
        }
        let crate_name = o
            .get("crate_name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| GraphError::Corrupt("missing crate_name".into()))?
            .to_string();
        let global_fallback_reason = match o.get("global_fallback_reason") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            _ => return Err(GraphError::Corrupt("bad global_fallback_reason".into())),
        };
        Ok(Self {
            version,
            crate_name,
            global_fallback_reason,
            all_tests: str_list(o.get("all_tests"), "all_tests")?,
            always_run: str_list(o.get("always_run"), "always_run")?,
            file_to_tests: str_map(o.get("file_to_tests"), "file_to_tests")?,
            def_to_tests: str_map(o.get("def_to_tests"), "def_to_tests")?,
        })
    }

    pub fn load_for_binary(test_binary: &Path) -> Result<Self, GraphError> {
        match std::fs::read_to_string(testgraph_path(test_binary)) {
            Ok(t) => Self::parse(&t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(GraphError::Missing),
            Err(e) => Err(GraphError::Corrupt(e.to_string())),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FallbackReason {
    MissingGraph,
    CorruptGraph(String),
    GlobalFallback(String),
    NoTestsRecorded,
    NewOrDeletedFile,
    StalePriorFailure(String),
    ThresholdExceeded { affected: usize, total: usize },
    ExplicitAllTests,
    EnvDisabled,
    UserFilter,
    ListMode,
    SiblingBinChanged,
    UnknownPriorFailure,
    CommandLineTooLong,
}

#[derive(Clone, Debug, Default)]
pub struct SelectionInput {
    pub changed_files: Vec<PathBuf>,
    pub changed_symbols: Vec<String>,
    pub known_files: Option<BTreeSet<PathBuf>>,
    pub new_files: Vec<PathBuf>,
    pub deleted_files: Vec<PathBuf>,
    pub prior_failures: BTreeSet<String>,
    pub tree_top: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TestSelection {
    Scoped { tests: Vec<String>, total: usize },
    RunAll { reason: FallbackReason, total: Option<usize> },
}

fn run_all(reason: FallbackReason, total: Option<usize>) -> TestSelection {
    TestSelection::RunAll { reason, total }
}

pub fn normalize_source_path(path: &Path, tree_top: Option<&Path>) -> PathBuf {
    let resolved = if let Some(s) = path.to_str()
        && let Some(r) = s.strip_prefix(WORKSPACE_ALIAS)
        && let Some(rel) = r.strip_prefix('/').or_else(|| r.strip_prefix('\\'))
        && let Some(top) = tree_top
    {
        top.join(rel)
    } else if path.is_relative()
        && let Some(top) = tree_top
    {
        top.join(path)
    } else {
        path.to_path_buf()
    };
    canonical_clean(&resolved)
}

fn decode_seg(seg: &str) -> String {
    seg.strip_prefix('_')
        .filter(|r| r.starts_with('$'))
        .unwrap_or(seg)
        .replace("$LT$", "<")
        .replace("$GT$", ">")
        .replace("$u20$", " ")
        .replace("$C$", ",")
        .replace("$RF$", "&")
        .replace("$BP$", "*")
        .replace("$LP$", "(")
        .replace("$RP$", ")")
        .replace("$u7b$", "{")
        .replace("$u7d$", "}")
        .replace("$u3b$", ";")
        .replace("$u27$", "'")
        .replace("..", "::")
}

pub fn demangle_legacy_path(sym: &str) -> Option<String> {
    let bytes = sym
        .strip_prefix("__ZN")
        .or_else(|| sym.strip_prefix("_ZN"))?
        .strip_suffix('E')?
        .as_bytes();
    let (mut i, mut parts) = (0usize, Vec::new());
    while i < bytes.len() {
        let s = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == s {
            return None;
        }
        let len: usize = std::str::from_utf8(&bytes[s..i]).ok()?.parse().ok()?;
        let end = i.checked_add(len)?;
        parts.push(decode_seg(std::str::from_utf8(bytes.get(i..end)?).ok()?));
        i = end;
    }
    if parts
        .last()
        .is_some_and(|s| s.len() == 17 && s.starts_with('h') && s.as_bytes()[1..].iter().all(u8::is_ascii_hexdigit))
    {
        parts.pop();
    }
    (!parts.is_empty()).then(|| parts.join("::"))
}

fn parse_v0_base62(b: &[u8], i: &mut usize) -> Option<u128> {
    if *b.get(*i)? == b'_' {
        *i += 1;
        return Some(0);
    }
    let start = *i;
    let mut val = 0u128;
    while let Some(&c) = b.get(*i) {
        if c == b'_' {
            if *i == start {
                return None;
            }
            *i += 1;
            return val.checked_add(1);
        }
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u128,
            b'a'..=b'z' => (c - b'a' + 10) as u128,
            b'A'..=b'Z' => (c - b'A' + 36) as u128,
            _ => return None,
        };
        val = val.checked_mul(62)?.checked_add(d)?;
        *i += 1;
    }
    None
}

fn parse_v0_ident<'a>(b: &'a [u8], i: &mut usize) -> Option<(u128, &'a str)> {
    let disamb = if b.get(*i) == Some(&b's') {
        *i += 1;
        parse_v0_base62(b, i)?.checked_add(1)?
    } else {
        0
    };
    if b.get(*i) == Some(&b'u') {
        return None;
    }
    let len: usize = if *b.get(*i)? == b'0' {
        *i += 1;
        0
    } else if matches!(b.get(*i), Some(b'1'..=b'9')) {
        let mut n = 0usize;
        while let Some(&c) = b.get(*i) {
            if !c.is_ascii_digit() {
                break;
            }
            n = n.checked_mul(10)?.checked_add((c - b'0') as usize)?;
            *i += 1;
        }
        n
    } else {
        return None;
    };
    if len > 0 && b.get(*i) == Some(&b'_') {
        *i += 1;
    }
    let end = i.checked_add(len)?;
    let s = std::str::from_utf8(b.get(*i..end)?).ok()?;
    *i = end;
    Some((disamb, s))
}

fn parse_v0_path(b: &[u8], i: &mut usize, depth: usize, parts: &mut Vec<String>) -> Option<()> {
    if depth > 64 {
        return None;
    }
    match *b.get(*i)? {
        b'C' => {
            *i += 1;
            let (_, ident) = parse_v0_ident(b, i)?;
            if ident.is_empty() {
                return None;
            }
            parts.push(ident.to_string());
            Some(())
        }
        b'N' => {
            *i += 1;
            let ns = *b.get(*i)?;
            *i += 1;
            if !matches!(ns, b't' | b'v' | b'C') {
                return None;
            }
            parse_v0_path(b, i, depth + 1, parts)?;
            let (disamb, ident) = parse_v0_ident(b, i)?;
            if ns == b'C' {
                if !ident.is_empty() {
                    return None;
                }
                parts.push(format!("{{closure#{disamb}}}"));
            } else {
                if ident.is_empty() || disamb != 0 {
                    return None;
                }
                parts.push(ident.to_string());
            }
            Some(())
        }
        _ => None,
    }
}

/// Decodes RFC 2603 Rust v0 mangled paths (`_R...` / `__R...`) into `DefPath` strings
/// (`crate::mod::fn`, closures `{closure#N}`, and top-level generic instantiations).
/// Returns `None` fail-closed for complex forms (`M`/`X`/`Y` impls, punycode, etc.).
pub fn demangle_v0_path(sym: &str) -> Option<String> {
    let b = sym.strip_prefix("__R").or_else(|| sym.strip_prefix("_R"))?.as_bytes();
    if b.first().is_none_or(u8::is_ascii_digit) {
        return None;
    }
    let mut i = 0usize;
    let is_generic = b[0] == b'I';
    if is_generic {
        i = 1;
    }
    let mut parts = Vec::new();
    parse_v0_path(b, &mut i, 0, &mut parts)?;
    if parts.is_empty() {
        return None;
    }
    let tail = &b[i..];
    if is_generic {
        if !tail.contains(&b'E') {
            return None;
        }
    } else if !tail.is_empty() {
        let mut j = i;
        match b[j] {
            b'C' => {
                j += 1;
                let (_, id) = parse_v0_ident(b, &mut j)?;
                if id.is_empty() || j != b.len() {
                    return None;
                }
            }
            b'B' => {
                j += 1;
                parse_v0_base62(b, &mut j)?;
                if j != b.len() {
                    return None;
                }
            }
            _ => return None,
        }
    }
    Some(parts.join("::"))
}

fn lookup_def_tests<'a>(g: &'a TestGraph, sym: &str) -> Option<&'a [String]> {
    let pfx = format!("{}::", g.crate_name);
    let get = |k: &str| {
        g.def_to_tests
            .get(k)
            .or_else(|| g.def_to_tests.get(&format!("{pfx}{k}")))
            .or_else(|| k.strip_prefix(&pfx).and_then(|b| g.def_to_tests.get(b)))
            .map(Vec::as_slice)
    };
    // Only match `sym` directly when it is already a qualified `DefPath` (`::`);
    // bare unmangled linker symbols (`#[no_mangle]` / `#[export_name]`) must never
    // prefix-collide with `crate::<sym>` and instead fail closed to `file_to_tests`.
    sym.contains("::")
        .then(|| get(sym))
        .flatten()
        .or_else(|| demangle_legacy_path(sym).as_deref().and_then(get))
        .or_else(|| demangle_v0_path(sym).as_deref().and_then(get))
}

pub fn select_tests(graph: Result<&TestGraph, &GraphError>, input: &SelectionInput) -> TestSelection {
    let g = match graph {
        Ok(g) => g,
        Err(GraphError::Missing) => return run_all(FallbackReason::MissingGraph, None),
        Err(GraphError::Corrupt(m)) => return run_all(FallbackReason::CorruptGraph(m.clone()), None),
    };
    let total = g.all_tests.len();
    if let Some(why) = &g.global_fallback_reason {
        return run_all(FallbackReason::GlobalFallback(why.clone()), Some(total));
    }
    if total == 0 {
        return run_all(FallbackReason::NoTestsRecorded, Some(0));
    }
    if !input.new_files.is_empty()
        || !input.deleted_files.is_empty()
        || input
            .changed_files
            .iter()
            .any(|p| p.extension().is_none_or(|e| e != "rs"))
    {
        return run_all(FallbackReason::NewOrDeletedFile, Some(total));
    }
    let top = input.tree_top.as_deref();
    if let Some(known) = &input.known_files {
        let norm: BTreeSet<PathBuf> = known.iter().map(|p| normalize_source_path(p, top)).collect();
        if input
            .changed_files
            .iter()
            .any(|f| !known.contains(f) && !norm.contains(&normalize_source_path(f, top)))
        {
            return run_all(FallbackReason::NewOrDeletedFile, Some(total));
        }
    }
    let all_set: BTreeSet<&str> = g.all_tests.iter().map(String::as_str).collect();
    for pf in &input.prior_failures {
        if !all_set.contains(pf.as_str()) {
            return run_all(FallbackReason::StalePriorFailure(pf.clone()), Some(total));
        }
    }
    let mut selected: BTreeSet<String> = input.prior_failures.clone();
    for n in &g.always_run {
        if !all_set.contains(n.as_str()) {
            return run_all(FallbackReason::CorruptGraph(format!("bad always_run `{n}`")), Some(total));
        }
        selected.insert(n.clone());
    }
    let mut used_syms = false;
    if !input.changed_symbols.is_empty() {
        let mut hits = Vec::new();
        if input.changed_symbols.iter().all(|s| {
            lookup_def_tests(g, s).is_some_and(|t| {
                hits.extend(t.iter().cloned());
                true
            })
        }) {
            selected.extend(hits);
            used_syms = true;
        } else if input.changed_files.is_empty() {
            return run_all(FallbackReason::GlobalFallback("unmatched changed symbol".into()), Some(total));
        }
    }
    if !used_syms {
        let mut norm_files: BTreeMap<PathBuf, Vec<&str>> = BTreeMap::new();
        for (raw, tests) in &g.file_to_tests {
            norm_files
                .entry(normalize_source_path(Path::new(raw), top))
                .or_default()
                .extend(tests.iter().map(String::as_str));
        }
        for f in &input.changed_files {
            if let Some(k) = f.to_str()
                && let Some(t) = g.file_to_tests.get(k)
            {
                selected.extend(t.iter().cloned());
            } else if let Some(t) = norm_files.get(&normalize_source_path(f, top)) {
                selected.extend(t.iter().map(|s| (*s).to_string()));
            }
        }
    }
    if selected.iter().any(|n| !all_set.contains(n.as_str())) {
        return run_all(FallbackReason::CorruptGraph("test not in all_tests".into()), Some(total));
    }
    if selected.len() * 100 > total * MAX_SCOPED_PERCENT {
        return run_all(
            FallbackReason::ThresholdExceeded {
                affected: selected.len(),
                total,
            },
            Some(total),
        );
    }
    if selected.iter().map(|t| t.len() + 1).sum::<usize>() > MAX_FILTER_ARG_BYTES {
        return run_all(FallbackReason::CommandLineTooLong, Some(total));
    }
    TestSelection::Scoped {
        tests: selected.into_iter().collect(),
        total,
    }
}
