//! Parses `<test_binary>.whizzler-testgraph` (JSON v1) and selects affected tests fail-closed.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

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

struct JsonScanner<'a> {
    src: &'a str,
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonScanner<'a> {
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
    fn expect(&mut self, expected: u8) -> Result<(), GraphError> {
        self.skip_ws();
        if self.b.get(self.i) == Some(&expected) {
            self.i += 1;
            Ok(())
        } else {
            Err(GraphError::Corrupt(format!("expected `{}`", expected as char)))
        }
    }

    fn scan_str_raw(&mut self) -> Result<(usize, usize, bool), GraphError> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err(GraphError::Corrupt("expected string".into()));
        }
        let qs = self.i;
        self.i += 1;
        let mut escaped = false;
        while let Some(&c) = self.b.get(self.i) {
            if c == b'"' {
                let qe = self.i;
                self.i += 1;
                return Ok((qs, qe, escaped));
            }
            if c == b'\\' {
                escaped = true;
                self.i += 2;
                if self.i > self.b.len() {
                    return Err(GraphError::Corrupt("truncated string escape".into()));
                }
                continue;
            }
            if c < 0x20 {
                return Err(GraphError::Corrupt("unescaped control char".into()));
            }
            self.i += 1;
        }
        Err(GraphError::Corrupt("unterminated string".into()))
    }

    fn parse_string(&mut self) -> Result<String, GraphError> {
        let (qs, qe, escaped) = self.scan_str_raw()?;
        if !escaped {
            Ok(self.src[qs + 1..qe].to_string())
        } else {
            serde_json::from_str::<String>(&self.src[qs..=qe])
                .map_err(|e| GraphError::Corrupt(e.to_string()))
        }
    }

    fn parse_u64(&mut self) -> Result<u64, GraphError> {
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
            return Err(GraphError::Corrupt("missing version".into()));
        }
        self.src[start..self.i]
            .parse::<u64>()
            .map_err(|_| GraphError::Corrupt("missing version".into()))
    }

    fn parse_str_list(&mut self, f: &str) -> Result<Vec<String>, GraphError> {
        self.expect(b'[')
            .map_err(|_| GraphError::Corrupt(format!("missing `{f}`")))?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(out);
        }
        loop {
            out.push(
                self.parse_string()
                    .map_err(|_| GraphError::Corrupt(format!("bad `{f}`")))?,
            );
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(out);
                }
                _ => return Err(GraphError::Corrupt(format!("bad `{f}`"))),
            }
        }
    }

    fn skip_str_list(&mut self, f: &str) -> Result<(), GraphError> {
        self.expect(b'[')
            .map_err(|_| GraphError::Corrupt(format!("missing `{f}`")))?;
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(());
        }
        loop {
            let (qs, qe, escaped) = self
                .scan_str_raw()
                .map_err(|_| GraphError::Corrupt(format!("bad `{f}`")))?;
            if escaped {
                serde_json::from_str::<String>(&self.src[qs..=qe])
                    .map_err(|_| GraphError::Corrupt(format!("bad `{f}`")))?;
            }
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(());
                }
                _ => return Err(GraphError::Corrupt(format!("bad `{f}`"))),
            }
        }
    }

    fn parse_str_map(
        &mut self,
        f: &str,
        keep_keys: Option<&BTreeSet<String>>,
    ) -> Result<BTreeMap<String, Vec<String>>, GraphError> {
        self.expect(b'{')
            .map_err(|_| GraphError::Corrupt(format!("missing `{f}`")))?;
        let mut out = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(out);
        }
        loop {
            let (qs, qe, escaped) = self
                .scan_str_raw()
                .map_err(|_| GraphError::Corrupt(format!("bad `{f}`")))?;
            self.expect(b':')
                .map_err(|_| GraphError::Corrupt(format!("bad `{f}`")))?;
            let key_opt = match keep_keys {
                None => {
                    let k = if !escaped {
                        self.src[qs + 1..qe].to_string()
                    } else {
                        serde_json::from_str::<String>(&self.src[qs..=qe])
                            .map_err(|_| GraphError::Corrupt(format!("bad `{f}`")))?
                    };
                    Some(k)
                }
                Some(filter) => {
                    if !escaped {
                        let slice = &self.src[qs + 1..qe];
                        filter.contains(slice).then(|| slice.to_string())
                    } else {
                        let k = serde_json::from_str::<String>(&self.src[qs..=qe])
                            .map_err(|_| GraphError::Corrupt(format!("bad `{f}`")))?;
                        filter.contains(&k).then_some(k)
                    }
                }
            };
            if let Some(k) = key_opt {
                out.insert(k, self.parse_str_list(f)?);
            } else {
                self.skip_str_list(f)?;
            }
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(out);
                }
                _ => return Err(GraphError::Corrupt(format!("bad `{f}`"))),
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), GraphError> {
        if depth > 64 {
            return Err(GraphError::Corrupt("nesting too deep".into()));
        }
        match self.peek() {
            Some(b'"') => {
                let (qs, qe, escaped) = self.scan_str_raw()?;
                if escaped {
                    serde_json::from_str::<String>(&self.src[qs..=qe])
                        .map_err(|e| GraphError::Corrupt(e.to_string()))?;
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
                    self.expect(b':')?;
                    self.skip_value(depth + 1)?;
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err(GraphError::Corrupt("bad object".into())),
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
                        _ => return Err(GraphError::Corrupt("bad array".into())),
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
                    .map_err(|e| GraphError::Corrupt(e.to_string()))
            }
            _ => Err(GraphError::Corrupt("unexpected JSON token".into())),
        }
    }
}

fn candidate_def_keys(crate_name: &str, changed_symbols: &[String]) -> BTreeSet<String> {
    let pfx = format!("{crate_name}::");
    let mut keys = BTreeSet::new();
    let mut add = |k: &str| {
        keys.insert(k.to_string());
        keys.insert(format!("{pfx}{k}"));
        if let Some(bare) = k.strip_prefix(&pfx) {
            keys.insert(bare.to_string());
        }
    };
    for sym in changed_symbols {
        if sym.contains("::") {
            add(sym);
        }
        if let Some(d) = demangle_legacy_path(sym) {
            add(&d);
        }
        if let Some(d) = demangle_v0_path(sym) {
            add(&d);
        }
    }
    keys
}

impl TestGraph {
    pub fn parse(text: &str) -> Result<Self, GraphError> {
        Self::parse_for_symbols(text, None)
    }

    fn parse_for_symbols(
        text: &str,
        changed_symbols: Option<&[String]>,
    ) -> Result<Self, GraphError> {
        let mut sc = JsonScanner::new(text);
        if sc.peek() != Some(b'{') {
            return Err(GraphError::Corrupt("root not object".into()));
        }
        sc.i += 1;
        let mut version: Option<u64> = None;
        let mut crate_name: Option<String> = None;
        let mut global_fallback_reason: Option<String> = None;
        let mut all_tests: Option<Vec<String>> = None;
        let mut always_run: Option<Vec<String>> = None;
        let mut file_to_tests: Option<BTreeMap<String, Vec<String>>> = None;
        let mut def_to_tests: Option<BTreeMap<String, Vec<String>>> = None;

        if sc.peek() != Some(b'}') {
            loop {
                let key = sc.parse_string()?;
                sc.expect(b':')?;
                match key.as_str() {
                    "version" => version = Some(sc.parse_u64()?),
                    "crate_name" => {
                        let s = sc
                            .parse_string()
                            .map_err(|_| GraphError::Corrupt("missing crate_name".into()))?;
                        if s.is_empty() {
                            return Err(GraphError::Corrupt("missing crate_name".into()));
                        }
                        crate_name = Some(s);
                    }
                    "global_fallback_reason" => match sc.peek() {
                        Some(b'n') if sc.b[sc.i..].starts_with(b"null") => {
                            sc.i += 4;
                            global_fallback_reason = None;
                        }
                        Some(b'"') => global_fallback_reason = Some(sc.parse_string()?),
                        _ => return Err(GraphError::Corrupt("bad global_fallback_reason".into())),
                    },
                    "all_tests" => all_tests = Some(sc.parse_str_list("all_tests")?),
                    "always_run" => always_run = Some(sc.parse_str_list("always_run")?),
                    "file_to_tests" => file_to_tests = Some(sc.parse_str_map("file_to_tests", None)?),
                    "def_to_tests" => {
                        let filter = changed_symbols.and_then(|syms| {
                            if syms.is_empty() {
                                Some(BTreeSet::new())
                            } else {
                                crate_name.as_deref().map(|cn| candidate_def_keys(cn, syms))
                            }
                        });
                        def_to_tests = Some(sc.parse_str_map("def_to_tests", filter.as_ref())?);
                    }
                    _ => sc.skip_value(0)?,
                }
                match sc.peek() {
                    Some(b',') => sc.i += 1,
                    Some(b'}') => {
                        sc.i += 1;
                        break;
                    }
                    _ => return Err(GraphError::Corrupt("expected `,` or `}`".into())),
                }
            }
        } else {
            sc.i += 1;
        }
        sc.skip_ws();
        if sc.i != sc.b.len() {
            return Err(GraphError::Corrupt("trailing characters".into()));
        }
        let version = version.ok_or_else(|| GraphError::Corrupt("missing version".into()))?;
        if version != TESTGRAPH_VERSION {
            return Err(GraphError::Corrupt(format!("version {version}")));
        }
        Ok(Self {
            version,
            crate_name: crate_name
                .ok_or_else(|| GraphError::Corrupt("missing crate_name".into()))?,
            global_fallback_reason,
            all_tests: all_tests
                .ok_or_else(|| GraphError::Corrupt("missing `all_tests`".into()))?,
            always_run: always_run
                .ok_or_else(|| GraphError::Corrupt("missing `always_run`".into()))?,
            file_to_tests: file_to_tests
                .ok_or_else(|| GraphError::Corrupt("missing `file_to_tests`".into()))?,
            def_to_tests: def_to_tests
                .ok_or_else(|| GraphError::Corrupt("missing `def_to_tests`".into()))?,
        })
    }

    pub fn load_for_binary(test_binary: &Path) -> Result<Self, GraphError> {
        match std::fs::read_to_string(testgraph_path(test_binary)) {
            Ok(t) => Self::parse(&t),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(GraphError::Missing),
            Err(e) => Err(GraphError::Corrupt(e.to_string())),
        }
    }

    /// Loads `<test_binary>.whizzler-testgraph`, skipping heap allocation for unrelated
    /// `def_to_tests` entries while still strictly validating every JSON token.
    pub fn load_for_selection(
        test_binary: &Path,
        changed_symbols: &[String],
    ) -> Result<Self, GraphError> {
        match std::fs::read_to_string(testgraph_path(test_binary)) {
            Ok(t) => Self::parse_for_symbols(&t, Some(changed_symbols)),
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

#[cfg(test)]
mod streaming_parse_tests {
    use super::*;

    #[test]
    fn filtered_streaming_load_matches_full_parse_for_symbols_files_and_corrupt_json() {
        let json = r#"{
            "version": 1,
            "crate_name": "demo",
            "all_tests": ["t_a", "t_b", "t_c"],
            "always_run": [],
            "file_to_tests": {"/ws/src/a.rs": ["t_a"], "/ws/src/b.rs": ["t_b"]},
            "def_to_tests": {
                "demo::fn_a": ["t_a"],
                "demo::fn_b": ["t_b"],
                "demo::escaped_\"k\"": ["t_c"]
            },
            "global_fallback_reason": null
        }"#;
        let full = TestGraph::parse(json).expect("full parse");
        let syms = vec!["demo::fn_a".to_string()];
        let filtered = TestGraph::parse_for_symbols(json, Some(&syms)).expect("filtered parse");
        assert_eq!(filtered.def_to_tests.len(), 1);
        assert_eq!(filtered.def_to_tests["demo::fn_a"], vec!["t_a"]);

        let input = SelectionInput {
            changed_files: vec![PathBuf::from("/ws/src/a.rs")],
            changed_symbols: syms,
            ..SelectionInput::default()
        };
        assert_eq!(select_tests(Ok(&filtered), &input), select_tests(Ok(&full), &input));

        // Corrupt unselected entry in `def_to_tests` is still rejected fail-closed.
        let bad = json.replace(r#""demo::fn_b": ["t_b"]"#, r#""demo::fn_b": [123]"#);
        assert!(TestGraph::parse_for_symbols(&bad, Some(&["demo::fn_a".to_string()])).is_err());
    }
}
