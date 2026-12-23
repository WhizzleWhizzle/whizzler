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

    /// Whether the plugin's per-file diff handles a change to `file`.
    pub fn diffable(&self, file: &Path) -> Result<(), NotDiffable> {
        let key = settled(file);
        if self.included.contains(&key) {
            return Err(NotDiffable::Included);
        }
        if !self.modules.contains(&key) {
            return Err(NotDiffable::NotAModule);
        }
        let Ok(src) = std::fs::read_to_string(file) else { return Err(NotDiffable::NotAModule) };
        let gs = grains(&src);
        let defines = gs.windows(2).any(|w| match (&w[0].0, &w[1].0) {
            (Grain::Word(a), Grain::Mark('!')) => a == "macro_rules",
            (Grain::Word(a), Grain::Word(_)) => a == "macro",
            _ => false,
        });
        if defines {
            return Err(NotDiffable::DefinesMacros);
        }
        Ok(())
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
}
