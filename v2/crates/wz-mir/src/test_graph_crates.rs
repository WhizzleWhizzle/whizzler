//! Crate classification, daemon RAM caching, and zero-DOM JSON codec for [`crate::test_graph`].

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use rustc_hash::FxHashSet;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{CrateNum, LOCAL_CRATE};
use rustc_middle::ty::{self, Instance, TyCtxt};
use rustc_span::{FileName, RemapPathScopeComponents};

use crate::pruning_loader::FileFingerprint;
use crate::test_graph::{TEST_GRAPH_VERSION, TestGraph};

pub(crate) fn is_stdlib_crate_name(name: &str) -> bool {
    matches!(
        name,
        "core"
            | "alloc"
            | "std"
            | "test"
            | "proc_macro"
            | "panic_unwind"
            | "panic_abort"
            | "unwind"
            | "compiler_builtins"
            | "std_detect"
            | "rustc_demangle"
    ) || name.starts_with("rustc_std_workspace_")
}

pub(crate) fn is_stdlib_crate(tcx: TyCtxt<'_>, krate: CrateNum) -> bool {
    if krate == LOCAL_CRATE {
        return false;
    }
    if is_stdlib_crate_name(tcx.crate_name(krate).as_str()) {
        return true;
    }
    let dir: &Path = &tcx.sess.target_tlib_path.dir;
    let dir_canon = fs::canonicalize(dir).ok();
    let src = tcx.used_crate_source(krate);
    let mut found = false;
    for path in src.paths() {
        let in_dir = path.parent() == Some(dir)
            || (dir_canon.is_some()
                && fs::canonicalize(path)
                    .ok()
                    .and_then(|p| p.parent().map(Path::to_path_buf))
                    == dir_canon);
        if !in_dir || !crate::lto::is_prebuilt_sysroot_rlib(path) {
            return false;
        }
        found = true;
    }
    found
}

fn crate_source_is_registry(tcx: TyCtxt<'_>, cnum: CrateNum) -> bool {
    let span = tcx.def_span(cnum.as_def_id()).source_callsite();
    if span.is_dummy() {
        return false;
    }
    let sf = tcx.sess.source_map().lookup_source_file(span.lo());
    let is_reg = |s: &str| {
        let norm = s.replace('\\', "/");
        !norm.starts_with("/whizzler-workspace")
            && (norm.contains("/registry/src/")
                || norm.contains("/.cargo/git/checkouts/")
                || norm.starts_with("/whizzler-cargo/registry/src/")
                || norm.starts_with("/whizzler-cargo/git/checkouts/"))
    };
    if let FileName::Real(real) = &sf.name
        && let Some(local) = real.local_path()
        && is_reg(&local.to_string_lossy())
    {
        return true;
    }
    is_reg(&sf.name.display(RemapPathScopeComponents::DEBUGINFO).to_string_lossy())
}

/// Returns the set of external crates guaranteed immutable and incapable of reaching
/// any editable workspace crate without receiving a callback parameter.
pub(crate) fn compute_immutable_external_crates(tcx: TyCtxt<'_>) -> FxHashSet<CrateNum> {
    let mut stdlib = FxHashSet::default();
    let mut all_immutable = true;
    for &c in tcx.crates(()) {
        if is_stdlib_crate(tcx, c) {
            stdlib.insert(c);
        } else if !crate_source_is_registry(tcx, c) {
            all_immutable = false;
        }
    }
    if all_immutable {
        tcx.crates(()).iter().copied().collect()
    } else {
        stdlib
    }
}

pub(crate) fn is_safe_immutable_ext_call<'tcx>(
    tcx: TyCtxt<'tcx>,
    child: Instance<'tcx>,
    immutable_crates: &FxHashSet<CrateNum>,
    ty_has_indirect: fn(ty::Ty<'tcx>, usize) -> bool,
) -> bool {
    let did = child.def_id();
    if !immutable_crates.contains(&did.krate) || tcx.is_foreign_item(did) {
        return false;
    }
    if child.args.types().any(|t| ty_has_indirect(t, 0)) {
        return false;
    }
    if matches!(tcx.def_kind(did), DefKind::Fn | DefKind::AssocFn) {
        let sig = tcx.fn_sig(did).instantiate(tcx, child.args).skip_binder();
        if sig.inputs_and_output.iter().any(|t| ty_has_indirect(t, 0)) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Bounded in-RAM daemon cache for parsed `TestGraph` sidecars
// ---------------------------------------------------------------------------

const MAX_CACHED_GRAPHS: usize = 8;

struct CachedGraph {
    path: PathBuf,
    fp: FileFingerprint,
    graph: Arc<TestGraph>,
}

static TEST_GRAPH_CACHE: OnceLock<Mutex<Vec<CachedGraph>>> = OnceLock::new();

fn graph_cache() -> &'static Mutex<Vec<CachedGraph>> {
    TEST_GRAPH_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

pub(crate) fn cache_evict(path: &Path) {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut guard = graph_cache().lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|e| e.path != canon && e.path != path);
}

pub(crate) fn cache_put(path: &Path, graph: TestGraph) {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let Some(fp) = FileFingerprint::capture(&canon) else {
        cache_evict(&canon);
        return;
    };
    let mut guard = graph_cache().lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|e| e.path != canon);
    if guard.len() >= MAX_CACHED_GRAPHS {
        guard.remove(0);
    }
    guard.push(CachedGraph { path: canon, fp, graph: Arc::new(graph) });
}

pub(crate) fn cache_get_or_load(path: &Path) -> Result<Arc<TestGraph>, String> {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let cur_fp = FileFingerprint::capture(&canon);
    if let Some(fp) = cur_fp {
        let mut guard = graph_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|e| e.path == canon && e.fp == fp) {
            let entry = guard.remove(pos);
            let arc = Arc::clone(&entry.graph);
            guard.push(entry);
            return Ok(arc);
        }
    }
    let loaded = TestGraph::load(&canon)?;
    let post_fp = FileFingerprint::capture(&canon);
    let arc = Arc::new(loaded);
    if let (Some(a), Some(b)) = (cur_fp, post_fp)
        && a == b
    {
        let mut guard = graph_cache().lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|e| e.path != canon);
        if guard.len() >= MAX_CACHED_GRAPHS {
            guard.remove(0);
        }
        guard.push(CachedGraph { path: canon, fp: b, graph: Arc::clone(&arc) });
    }
    Ok(arc)
}

// ---------------------------------------------------------------------------
// Zero-DOM JSON writer and strict RFC 8259 streaming parser for `TestGraph`
// ---------------------------------------------------------------------------

#[inline]
fn push_json_str(out: &mut Vec<u8>, s: &str) {
    if !s.bytes().any(|b| b < 0x20 || b == b'"' || b == b'\\') {
        out.push(b'"');
        out.extend_from_slice(s.as_bytes());
        out.push(b'"');
    } else {
        let _ = serde_json::to_writer(out, s);
    }
}

fn push_str_list(out: &mut Vec<u8>, list: &[String]) {
    out.push(b'[');
    for (i, s) in list.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        push_json_str(out, s);
    }
    out.push(b']');
}

fn push_str_map(out: &mut Vec<u8>, map: &BTreeMap<String, Vec<String>>) {
    out.push(b'{');
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        push_json_str(out, k);
        out.push(b':');
        push_str_list(out, v);
    }
    out.push(b'}');
}

pub(crate) fn write_test_graph_json(g: &TestGraph) -> Vec<u8> {
    let est = 256
        + g.all_tests.len() * 40
        + g.file_to_tests.len() * 128
        + g.def_to_tests.len() * 256;
    let mut out = Vec::with_capacity(est);
    out.extend_from_slice(b"{\"version\":");
    out.extend_from_slice(g.version.to_string().as_bytes());
    out.extend_from_slice(b",\"crate_name\":");
    push_json_str(&mut out, &g.crate_name);
    out.extend_from_slice(b",\"all_tests\":");
    push_str_list(&mut out, &g.all_tests);
    out.extend_from_slice(b",\"always_run\":");
    push_str_list(&mut out, &g.always_run);
    out.extend_from_slice(b",\"file_to_tests\":");
    push_str_map(&mut out, &g.file_to_tests);
    out.extend_from_slice(b",\"def_to_tests\":");
    push_str_map(&mut out, &g.def_to_tests);
    out.extend_from_slice(b",\"global_fallback_reason\":");
    match &g.global_fallback_reason {
        None => out.extend_from_slice(b"null"),
        Some(s) => push_json_str(&mut out, s),
    }
    out.push(b'}');
    out
}

struct JsonCursor<'a> {
    src: &'a str,
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, b: src.as_bytes(), i: 0 }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&c) = self.b.get(self.i) {
            if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
                self.i += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }

    #[inline]
    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        if self.b.get(self.i) == Some(&expected) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("invalid test graph JSON: expected `{}` at byte {}", expected as char, self.i))
        }
    }

    fn parse_str_raw(&mut self) -> Result<(usize, usize, bool), String> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err(format!("invalid test graph JSON: expected string at byte {}", self.i));
        }
        let q_start = self.i;
        self.i += 1;
        let mut escaped = false;
        while let Some(&c) = self.b.get(self.i) {
            if c == b'"' {
                let q_end = self.i;
                self.i += 1;
                return Ok((q_start, q_end, escaped));
            }
            if c == b'\\' {
                escaped = true;
                self.i += 2;
                if self.i > self.b.len() {
                    return Err("invalid test graph JSON: truncated escape".to_owned());
                }
                continue;
            }
            if c < 0x20 {
                return Err("invalid test graph JSON: unescaped control character".to_owned());
            }
            self.i += 1;
        }
        Err("invalid test graph JSON: unterminated string".to_owned())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let (qs, qe, escaped) = self.parse_str_raw()?;
        if !escaped {
            Ok(self.src[qs + 1..qe].to_owned())
        } else {
            serde_json::from_str::<String>(&self.src[qs..=qe])
                .map_err(|e| format!("invalid test graph JSON string: {e}"))
        }
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.i;
        while let Some(&c) = self.b.get(self.i) {
            if c.is_ascii_digit() {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start {
            return Err("invalid test graph JSON: expected integer".to_owned());
        }
        self.src[start..self.i]
            .parse::<u64>()
            .map_err(|e| format!("invalid test graph JSON integer: {e}"))
    }

    fn parse_str_list(&mut self, field: &str) -> Result<Vec<String>, String> {
        self.expect_byte(b'[')
            .map_err(|_| format!("bad `{field}`"))?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_string().map_err(|_| format!("bad `{field}` item"))?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(out);
                }
                _ => return Err(format!("bad `{field}`")),
            }
        }
    }

    fn parse_str_map(&mut self, field: &str) -> Result<BTreeMap<String, Vec<String>>, String> {
        self.expect_byte(b'{')
            .map_err(|_| format!("bad `{field}`"))?;
        let mut out = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(out);
        }
        loop {
            let key = self.parse_string().map_err(|_| format!("bad `{field}`"))?;
            self.expect_byte(b':').map_err(|_| format!("bad `{field}`"))?;
            let vals = self.parse_str_list(field)?;
            out.insert(key, vals);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(out);
                }
                _ => return Err(format!("bad `{field}`")),
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), String> {
        if depth > 64 {
            return Err("invalid test graph JSON: nesting too deep".to_owned());
        }
        match self.peek() {
            Some(b'"') => {
                let (qs, qe, escaped) = self.parse_str_raw()?;
                if escaped {
                    serde_json::from_str::<String>(&self.src[qs..=qe])
                        .map_err(|e| format!("invalid test graph JSON: {e}"))?;
                }
                Ok(())
            }
            Some(b'{') => {
                self.i += 1;
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err("invalid test graph JSON object".to_owned()),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err("invalid test graph JSON array".to_owned()),
                    }
                }
            }
            Some(b't') if self.b[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(())
            }
            Some(b'f') if self.b[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(())
            }
            Some(b'n') if self.b[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = self.i;
                while let Some(&c) = self.b.get(self.i) {
                    if c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.' | b'e' | b'E') {
                        self.i += 1;
                    } else {
                        break;
                    }
                }
                serde_json::from_str::<serde_json::Number>(&self.src[start..self.i])
                    .map(|_| ())
                    .map_err(|e| format!("invalid test graph JSON number: {e}"))
            }
            _ => Err("invalid test graph JSON value".to_owned()),
        }
    }
}

pub(crate) fn parse_test_graph_json(bytes: &[u8]) -> Result<TestGraph, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("invalid test graph UTF-8: {e}"))?;
    let mut cur = JsonCursor::new(text);
    if cur.peek() != Some(b'{') {
        return Err("test graph root must be object".to_owned());
    }
    cur.i += 1;
    let mut version: Option<u32> = None;
    let mut crate_name: Option<String> = None;
    let mut all_tests: Option<Vec<String>> = None;
    let mut always_run: Option<Vec<String>> = None;
    let mut file_to_tests: Option<BTreeMap<String, Vec<String>>> = None;
    let mut def_to_tests: Option<BTreeMap<String, Vec<String>>> = None;
    let mut global_fallback_reason: Option<String> = None;

    if cur.peek() != Some(b'}') {
        loop {
            let key = cur.parse_string()?;
            cur.expect_byte(b':')?;
            match key.as_str() {
                "version" => {
                    let n = cur.parse_u64().map_err(|_| "missing `version`".to_owned())?;
                    version = Some(u32::try_from(n).map_err(|_| "missing `version`".to_owned())?);
                }
                "crate_name" => crate_name = Some(cur.parse_string().map_err(|_| "missing `crate_name`".to_owned())?),
                "all_tests" => all_tests = Some(cur.parse_str_list("all_tests")?),
                "always_run" => always_run = Some(cur.parse_str_list("always_run")?),
                "file_to_tests" => file_to_tests = Some(cur.parse_str_map("file_to_tests")?),
                "def_to_tests" => def_to_tests = Some(cur.parse_str_map("def_to_tests")?),
                "global_fallback_reason" => match cur.peek() {
                    Some(b'n') if cur.b[cur.i..].starts_with(b"null") => {
                        cur.i += 4;
                        global_fallback_reason = None;
                    }
                    Some(b'"') => global_fallback_reason = Some(cur.parse_string()?),
                    _ => return Err("invalid `global_fallback_reason`".to_owned()),
                },
                _ => cur.skip_value(0)?,
            }
            match cur.peek() {
                Some(b',') => cur.i += 1,
                Some(b'}') => {
                    cur.i += 1;
                    break;
                }
                _ => return Err("invalid test graph JSON: expected `,` or `}`".to_owned()),
            }
        }
    } else {
        cur.i += 1;
    }
    cur.skip_ws();
    if cur.i != cur.b.len() {
        return Err("invalid test graph JSON: trailing characters".to_owned());
    }
    let version = version.ok_or_else(|| "missing `version`".to_owned())?;
    if version != TEST_GRAPH_VERSION {
        return Err(format!("unsupported test graph version {version}"));
    }
    Ok(TestGraph {
        version,
        crate_name: crate_name.ok_or_else(|| "missing `crate_name`".to_owned())?,
        all_tests: all_tests.ok_or_else(|| "bad `all_tests`".to_owned())?,
        always_run: always_run.ok_or_else(|| "bad `always_run`".to_owned())?,
        file_to_tests: file_to_tests.ok_or_else(|| "bad `file_to_tests`".to_owned())?,
        def_to_tests: def_to_tests.ok_or_else(|| "bad `def_to_tests`".to_owned())?,
        global_fallback_reason,
    })
}
