//! Which changed sources a per-file delta compile provably handles, from the
//! baseline input record (`<artifact>.whizzler-inputs`): a file rustc loaded as a
//! module of the crate (`m`) that is not also in the session's file dep-info set
//! (`r`: `include_str!`, `include_bytes!` of any path form, macro- and proc-macro-made
//! reads, tracked paths), and that defines no macros (their bodies expand in other
//! files' code). The backend recompiles the code of the files that changed and keeps
//! the rest; anything else would leave code stale. A missing, unreadable or older
//! record: nothing is diffable.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// One lexical piece of Rust source, with the brace depth it sits at.
#[derive(Debug, PartialEq)]
enum Grain {
    Word(String),
    Mark(char),
    Text(String),
}

/// Splits source text into words, punctuation and string literals, dropping comments
/// and char literals. Good enough to find items at the top level of a file.
fn grains(src: &str) -> Vec<(Grain, usize)> {
    let b: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let (mut i, mut depth) = (0usize, 0usize);
    while i < b.len() {
        let c = b[i];
        let next = b.get(i + 1).copied();
        if c == '/' && next == Some('/') {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && next == Some('*') {
            let mut nest = 1;
            i += 2;
            while i < b.len() && nest > 0 {
                if b[i] == '/' && b.get(i + 1) == Some(&'*') {
                    nest += 1;
                    i += 2;
                } else if b[i] == '*' && b.get(i + 1) == Some(&'/') {
                    nest -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else if c == '"' || ((c == 'r' || c == 'b') && raw_or_byte_string_at(&b, i)) {
            let (text, end) = string_at(&b, i);
            out.push((Grain::Text(text), depth));
            i = end;
        } else if c == '\'' {
            if next == Some('\\') {
                i += 2;
                while i < b.len() && b[i] != '\'' {
                    i += 1;
                }
                i += 1;
            } else if b.get(i + 2) == Some(&'\'') {
                i += 3;
            } else {
                out.push((Grain::Mark('\''), depth));
                i += 1;
            }
        } else if c.is_alphanumeric() || c == '_' {
            let start = i;
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') {
                i += 1;
            }
            out.push((Grain::Word(b[start..i].iter().collect()), depth));
        } else if c.is_whitespace() {
            i += 1;
        } else {
            if c == '}' {
                depth = depth.saturating_sub(1);
            }
            out.push((Grain::Mark(c), depth));
            if c == '{' {
                depth += 1;
            }
            i += 1;
        }
    }
    out
}

/// `r"`, `r#"`, `b"`, `br"`, `br#"` start at `i` (not an identifier like `bar`).
fn raw_or_byte_string_at(b: &[char], i: usize) -> bool {
    if i > 0 && (b[i - 1].is_alphanumeric() || b[i - 1] == '_') {
        return false;
    }
    let mut j = i;
    if b[j] == 'b' {
        j += 1;
    }
    if b.get(j) == Some(&'r') {
        j += 1;
        while b.get(j) == Some(&'#') {
            j += 1;
        }
    }
    j > i && b.get(j) == Some(&'"')
}

/// The contents of the string literal starting at `i`, and the index after it.
fn string_at(b: &[char], i: usize) -> (String, usize) {
    let mut j = i;
    if b[j] == 'b' {
        j += 1;
    }
    let raw = b.get(j) == Some(&'r');
    let mut hashes = 0;
    if raw {
        j += 1;
        while b.get(j) == Some(&'#') {
            hashes += 1;
            j += 1;
        }
    }
    j += 1; // the opening quote
    let mut text = String::new();
    while j < b.len() {
        if !raw && b[j] == '\\' {
            text.push(b[j]);
            if let Some(&e) = b.get(j + 1) {
                text.push(e);
            }
            j += 2;
            continue;
        }
        if b[j] == '"' && (0..hashes).all(|k| b.get(j + 1 + k) == Some(&'#')) {
            return (text, j + 1 + hashes);
        }
        text.push(b[j]);
        j += 1;
    }
    (text, j)
}


/// FNV-1a 64-bit incremental hash feed for macro token digests.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_feed(state: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *state ^= u64::from(b);
        *state = state.wrapping_mul(FNV_PRIME);
    }
    *state ^= 0xff;
    *state = state.wrapping_mul(FNV_PRIME);
}

fn feed_grain(state: &mut u64, grain: &Grain, depth: usize) {
    fnv_feed(state, &(depth as u64).to_le_bytes());
    match grain {
        Grain::Word(w) => {
            fnv_feed(state, b"W");
            fnv_feed(state, w.as_bytes());
        }
        Grain::Mark(c) => {
            fnv_feed(state, b"M");
            let mut buf = [0u8; 4];
            fnv_feed(state, c.encode_utf8(&mut buf).as_bytes());
        }
        Grain::Text(t) => {
            fnv_feed(state, b"T");
            fnv_feed(state, t.as_bytes());
        }
    }
}

/// Scans a balanced delimiter group (`{...}`, `(...)`, `[...]`) starting at `start`,
/// feeding every grain into `hash`, and returns the index immediately after the closing
/// delimiter. Returns `None` if `start` is not an opening delimiter or is unbalanced.
fn feed_delim_group(gs: &[(Grain, usize)], start: usize, hash: &mut u64) -> Option<usize> {
    let open = match gs.get(start) {
        Some((Grain::Mark(c @ ('{' | '(' | '[')), _)) => *c,
        _ => return None,
    };
    let close = match open {
        '{' => '}',
        '(' => ')',
        '[' => ']',
        _ => unreachable!(),
    };
    let mut stack = vec![close];
    feed_grain(hash, &gs[start].0, gs[start].1);
    let mut i = start + 1;
    while i < gs.len() {
        let (ref g, d) = gs[i];
        feed_grain(hash, g, d);
        if let Grain::Mark(c) = g {
            match c {
                '{' => stack.push('}'),
                '(' => stack.push(')'),
                '[' => stack.push(']'),
                '}' | ')' | ']' => {
                    if stack.pop() != Some(*c) {
                        return None;
                    }
                    if stack.is_empty() {
                        return Some(i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Computes a deterministic structural digest of every `macro_rules!` / `macro`
/// definition and `#[macro_export]` / `#[macro_use]` attribute in `src`.
///
/// - `Ok(None)`: `src` defines no macros (fast path skips lexing when `"macro"` is absent).
/// - `Ok(Some(digest))`: `src` defines at least one macro; edits elsewhere in the file
///   leave this digest unchanged while any change to macro definitions, names, bodies,
///   enclosing brace depth, or `#[macro_export]`/`#[macro_use]` attributes changes it.
/// - `Err(())`: malformed or unbalanced macro syntax (fail closed).
#[allow(clippy::result_unit_err)]
pub fn macro_definitions_digest(src: &str) -> Result<Option<u64>, ()> {
    if !src.contains("macro") {
        return Ok(None);
    }
    let gs = grains(src);
    let mut hash = FNV_OFFSET;
    let mut found_macro = false;
    let mut i = 0usize;
    while i < gs.len() {
        // Track `#[macro_export]` / `#[macro_use]` / `#![macro_use]` attributes so
        // toggling macro visibility or export scope always changes the digest.
        if matches!(gs[i].0, Grain::Mark('#')) {
            let bracket_at = if matches!(gs.get(i + 1), Some((Grain::Mark('!'), _))) { i + 2 } else { i + 1 };
            if matches!(gs.get(bracket_at), Some((Grain::Mark('['), _))) {
                let mut attr_hash = FNV_OFFSET;
                if let Some(end) = feed_delim_group(&gs, bracket_at, &mut attr_hash) {
                    let is_macro_attr = gs[bracket_at..end].iter().any(|(g, _)| {
                        matches!(g, Grain::Word(w) if w == "macro_export" || w == "macro_use")
                    });
                    if is_macro_attr {
                        fnv_feed(&mut hash, b"macro-attr");
                        fnv_feed(&mut hash, &(gs[i].1 as u64).to_le_bytes());
                        fnv_feed(&mut hash, &attr_hash.to_le_bytes());
                    }
                    i = end;
                    continue;
                }
            }
        }
        // `macro_rules! <name> <delim-body> [;]`
        if matches!(&gs[i].0, Grain::Word(w) if w == "macro_rules")
            && matches!(gs.get(i + 1), Some((Grain::Mark('!'), _)))
        {
            found_macro = true;
            fnv_feed(&mut hash, b"macro_rules");
            feed_grain(&mut hash, &gs[i].0, gs[i].1);
            feed_grain(&mut hash, &gs[i + 1].0, gs[i + 1].1);
            let Some((name_g, name_d)) = gs.get(i + 2) else { return Err(()) };
            feed_grain(&mut hash, name_g, *name_d);
            let body_end = feed_delim_group(&gs, i + 3, &mut hash).ok_or(())?;
            i = body_end;
            if matches!(gs.get(i), Some((Grain::Mark(';'), _))) {
                feed_grain(&mut hash, &gs[i].0, gs[i].1);
                i += 1;
            }
            continue;
        }
        // Rust 2.0 `macro <name> [(params)] { body }`
        if matches!(&gs[i].0, Grain::Word(w) if w == "macro")
            && matches!(gs.get(i + 1), Some((Grain::Word(_), _)))
        {
            found_macro = true;
            fnv_feed(&mut hash, b"macro_decl");
            feed_grain(&mut hash, &gs[i].0, gs[i].1);
            feed_grain(&mut hash, &gs[i + 1].0, gs[i + 1].1);
            let mut cursor = i + 2;
            if matches!(gs.get(cursor), Some((Grain::Mark('('), _))) {
                cursor = feed_delim_group(&gs, cursor, &mut hash).ok_or(())?;
            }
            let body_end = feed_delim_group(&gs, cursor, &mut hash).ok_or(())?;
            i = body_end;
            continue;
        }
        i += 1;
    }
    if found_macro { Ok(Some(hash)) } else { Ok(None) }
}

/// The tag of the baseline input record. Version 2 ends in a sealing trailer:
/// `end\t<m count>\t<r count>\t<FNV-1a 64 of every byte before the trailer, 16 hex>`.
const RECORD_TAG: &str = "whizzler-inputs-v2";

/// FNV-1a 64, delegating to `wz-runtime`'s canonical helper.
fn fnv1a(bytes: &[u8]) -> u64 {
    wz_runtime::conductor::driver_contract::fnv1a64(bytes)
}

/// The trailer that seals a record body (a test helper's and the plugin's format).
#[cfg(test)]
pub(crate) fn sealed(modules: &[&Path], reads: &[(&str, &Path)]) -> String {
    let mut text = format!("{RECORD_TAG}\n");
    for m in modules {
        text.push_str(&format!("m\t{}\n", m.display()));
    }
    for (print, r) in reads {
        text.push_str(&format!("r\t{print}\t{}\n", r.display()));
    }
    let print = fnv1a(text.as_bytes());
    text.push_str(&format!("end\t{}\t{}\t{print:016x}\n", modules.len(), reads.len()));
    text
}

/// The suffix of the plugin's input record among a baseline's sidecars.
pub const INPUTS_SUFFIX: &str = "whizzler-inputs";

/// rustc's record of a baseline's inputs: its module files and its file dep-info set.
pub struct ModuleWeb {
    modules: BTreeSet<PathBuf>,
    included: BTreeSet<PathBuf>,
}

/// Why a changed file cannot go through the plugin's per-file diff.
#[derive(Debug, PartialEq, Eq)]
pub enum NotDiffable {
    NotAModule,
    Included,
    DefinesMacros,
}

impl ModuleWeb {
    /// Reads the record the plugin wrote with `artifact`'s baseline. `None` when it is
    /// missing, unreadable or of another format.
    pub fn of_baseline(artifact: &Path) -> Option<ModuleWeb> {
        let text = std::fs::read_to_string(crate::splice::image::sidecar(artifact, INPUTS_SUFFIX)).ok()?;
        ModuleWeb::parse(&text)
    }

    /// `None` unless the record is whole: its tag, then entries, then a trailer whose
    /// counts and hash match everything before it, and nothing after.
    fn parse(text: &str) -> Option<ModuleWeb> {
        let open = text.strip_suffix('\n')?;
        let (body, trailer) = open.rfind('\n').map(|at| text.split_at(at + 1))?;
        let trailer = trailer.strip_suffix('\n')?;
        let fields: Vec<&str> = trailer.split('\t').collect();
        let ["end", m_count, r_count, print] = fields.as_slice() else { return None };
        let count = |t: &str| t.bytes().all(|b| b.is_ascii_digit()).then(|| t.parse::<usize>().ok()).flatten();
        let (m_count, r_count) = (count(m_count)?, count(r_count)?);
        (*print == format!("{:016x}", fnv1a(body.as_bytes()))).then_some(())?;
        let mut lines = body.lines();
        (lines.next()? == RECORD_TAG).then_some(())?;
        let mut web = ModuleWeb { modules: BTreeSet::new(), included: BTreeSet::new() };
        let (mut m_seen, mut r_seen) = (0, 0);
        for line in lines {
            let mut parts = line.splitn(3, '\t');
            match (parts.next()?, parts.next()?, parts.next()) {
                ("m", path, None) => {
                    m_seen += 1;
                    web.modules.insert(settled(Path::new(path)));
                }
                ("r", _, Some(path)) => {
                    r_seen += 1;
                    web.included.insert(settled(Path::new(path)));
                }
                _ => return None,
            }
        }
        (m_seen == m_count && r_seen == r_count).then_some(web)
    }

    /// Whether the plugin's per-file diff handles a change to `file` (conservative: any
    /// macro definition in `file` is rejected when no baseline macro digest is supplied).
    pub fn diffable(&self, file: &Path) -> Result<(), NotDiffable> {
        self.diffable_with_baseline(file, None)
    }

    /// Whether the plugin's per-file diff handles a change to `file`, comparing its
    /// macro definitions against `baseline_macro_hash` (recorded at baseline time):
    /// untouched `macro_rules!` / `macro` definitions allow edits elsewhere in the file
    /// to fast-patch, while adding, removing, or modifying any macro definition fails closed.
    pub fn diffable_with_baseline(&self, file: &Path, baseline_macro_hash: Option<u64>) -> Result<(), NotDiffable> {
        let key = settled(file);
        if self.included.contains(&key) {
            return Err(NotDiffable::Included);
        }
        if !self.modules.contains(&key) {
            return Err(NotDiffable::NotAModule);
        }
        let Ok(src) = std::fs::read_to_string(file) else { return Err(NotDiffable::NotAModule) };
        match macro_definitions_digest(&src) {
            Ok(None) if baseline_macro_hash.is_none() => Ok(()),
            Ok(Some(cur)) if baseline_macro_hash == Some(cur) => Ok(()),
            _ => Err(NotDiffable::DefinesMacros),
        }
    }
}

/// The canonical spelling when the file exists; otherwise the path as given.
fn settled(path: &Path) -> PathBuf {
    match path.canonicalize() {
        Ok(real) => real,
        Err(_) => path.to_owned(),
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modweb_reads_the_plugin_record_and_refuses_doubt() {
        let root = std::env::temp_dir().join(format!("wz-modweb-{}", std::process::id()));
        if root.exists() {
            std::fs::remove_dir_all(&root).unwrap();
        }
        let src = root.join("src");
        std::fs::DirBuilder::new().recursive(true).create(&src).unwrap();
        let bodies = [("lib.rs", "mod m;\n"), ("m.rs", "pub fn mv() -> u32 { 1 }\n"), ("mac.rs", "macro_rules! m { () => { 1 } }\n"), ("plain.rs", "pub fn p() {}\n")];
        // m.rs is a module and is also read with include_bytes! (a proc macro's, or one
        // with a concat! path): rustc lists it in both.
        let [lib, m, mac, plain] = bodies.map(|(name, body)| {
            let file = src.join(name);
            std::fs::write(&file, body).unwrap();
            file
        });
        let text = sealed(&[&lib, &m, &mac, &plain], &[("abc-1", &m)]);
        let web = ModuleWeb::parse(&text).unwrap();
        assert_eq!(web.diffable(&plain), Ok(()));
        assert_eq!(web.diffable(&m), Err(NotDiffable::Included));
        assert_eq!(web.diffable(&mac), Err(NotDiffable::DefinesMacros));
        assert_eq!(web.diffable(&src.join("other.rs")), Err(NotDiffable::NotAModule));
        assert!(ModuleWeb::parse(&text.replacen(RECORD_TAG, "whizzler-inputs-v1", 1)).is_none(), "an older record is doubt");
        assert!(ModuleWeb::parse("").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A record cut short anywhere (at a line boundary or inside a line), with a byte
    /// changed, or with its trailer's counts off, is refused: the crate compiles in full.
    #[test]
    fn modweb_refuses_a_cut_or_altered_record() {
        let (lib, m, plain) = (Path::new("/w/src/lib.rs"), Path::new("/w/src/m.rs"), Path::new("/w/src/plain.rs"));
        let text = sealed(&[lib, m, plain], &[("0123456789abcdef-28", m), ("absent", Path::new("/w/data.txt"))]);
        assert!(ModuleWeb::parse(&text).is_some());
        let mut cuts: Vec<usize> = text.match_indices('\n').map(|(at, _)| at + 1).collect();
        cuts.push(0);
        for (at, _) in text.match_indices('\n') {
            cuts.extend([at, at.saturating_sub(3), at + 2].into_iter().filter(|c| *c < text.len()));
        }
        cuts.retain(|c| *c < text.len());
        for cut in cuts {
            assert!(ModuleWeb::parse(&text[..cut]).is_none(), "cut at byte {cut}: {:?}", &text[..cut]);
        }
        // The reviewer's case: every include line dropped, the trailer kept.
        let no_reads: String = text.lines().filter(|l| !l.starts_with("r\t")).map(|l| format!("{l}\n")).collect();
        assert!(ModuleWeb::parse(&no_reads).is_none());
        assert!(ModuleWeb::parse(&text.replacen("plain.rs", "plain.rz", 1)).is_none(), "a changed byte");
        assert!(ModuleWeb::parse(&format!("{text}m\t/w/src/x.rs\n")).is_none(), "nothing after the trailer");
        let body = &text[..text.rfind("end\t").unwrap()];
        let print = fnv1a(body.as_bytes());
        assert!(ModuleWeb::parse(&format!("{body}end\t2\t2\t{print:016x}\n")).is_none(), "counts must match");
        assert!(ModuleWeb::parse(&format!("{body}end\t3\t2\t{print:016x}\n")).is_some());
        assert!(ModuleWeb::parse(&format!("{body}end\t+3\t2\t{print:016x}\n")).is_none(), "a malformed trailer");
    }

    #[test]
    fn modweb_reads_literals_and_lifetimes() {
        let gs = grains("let s = r#\"a \"q\" }\"#; let c = '}'; fn f<'a>() {} b\"x\" br\"y\"");
        let texts: Vec<&str> = gs.iter().filter_map(|(g, _)| if let Grain::Text(t) = g { Some(t.as_str()) } else { None }).collect();
        assert_eq!(texts, vec!["a \"q\" }", "x", "y"]);
        assert_eq!(gs.last().map(|(_, d)| *d), Some(0), "braces inside literals do not count");
    }

    #[test]
    fn modweb_allows_edits_outside_untouched_macro_rules_and_rejects_macro_changes() {
        let root = std::env::temp_dir().join(format!("wz-modweb-macro-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("main.rs");
        let v0 = "macro_rules! log_dbg { ($x:expr) => { let _ = $x; }; }\nfn helper() -> u32 { 1 }\n";
        std::fs::write(&file, v0).unwrap();
        let web = ModuleWeb::parse(&sealed(&[&file], &[])).unwrap();

        let base_hash = macro_definitions_digest(v0).unwrap().expect("macro digest present");
        // Without a baseline hash, conservative `diffable` still rejects macro-defining files.
        assert_eq!(web.diffable(&file), Err(NotDiffable::DefinesMacros));
        assert_eq!(web.diffable_with_baseline(&file, Some(base_hash)), Ok(()));

        // Edit `helper()` without touching `macro_rules! log_dbg` -> MUST be diffable!
        let v1 = "macro_rules! log_dbg { ($x:expr) => { let _ = $x; }; }\nfn helper() -> u32 { 42 }\n";
        std::fs::write(&file, v1).unwrap();
        assert_eq!(web.diffable_with_baseline(&file, Some(base_hash)), Ok(()));

        // Edit the macro body -> MUST reject!
        let v2 = "macro_rules! log_dbg { ($x:expr) => { let _ = ($x) + 1; }; }\nfn helper() -> u32 { 42 }\n";
        std::fs::write(&file, v2).unwrap();
        assert_eq!(web.diffable_with_baseline(&file, Some(base_hash)), Err(NotDiffable::DefinesMacros));

        // Add `#[macro_export]` -> MUST reject!
        let v3 = "#[macro_export]\nmacro_rules! log_dbg { ($x:expr) => { let _ = $x; }; }\nfn helper() -> u32 { 1 }\n";
        std::fs::write(&file, v3).unwrap();
        assert_eq!(web.diffable_with_baseline(&file, Some(base_hash)), Err(NotDiffable::DefinesMacros));

        // Remove the macro definition -> MUST reject!
        let v4 = "fn helper() -> u32 { 1 }\n";
        std::fs::write(&file, v4).unwrap();
        assert_eq!(web.diffable_with_baseline(&file, Some(base_hash)), Err(NotDiffable::DefinesMacros));

        // Add a macro to a previously macro-free file -> MUST reject!
        std::fs::write(&file, v0).unwrap();
        assert_eq!(web.diffable_with_baseline(&file, None), Err(NotDiffable::DefinesMacros));

        let _ = std::fs::remove_dir_all(&root);
    }
}
