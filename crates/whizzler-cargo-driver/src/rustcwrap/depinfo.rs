//! Dep-info files and path templates (§3.9.1 level 2, §3.9.2, D5 unit templates).
//!
//! Stored dep-info and stderr carry `@@wz:<root>@@` instead of machine paths; JSON
//! diagnostics carry `@@wz:<root>:json@@` where the JSON spelling differs (Windows).

use std::path::{Path, PathBuf};

/// The marker every template starts with; a path already containing it is never templated.
pub const TEMPLATE_MARK: &str = "@@wz";
/// The prefix rustc writes for remapped workspace paths.
pub const WORKSPACE_ALIAS: &str = "/whizzler-workspace";

/// The roots a unit's text may mention, as (token name, real spellings).
#[derive(Clone, Debug, Default)]
pub struct PathTemplates {
    /// (spelling, token), longest spelling first.
    pairs: Vec<(String, String)>,
    /// (token, spelling used when expanding).
    expansions: Vec<(String, String)>,
    /// 256-bit bitmap of the first byte of every spelling in `pairs`.
    first_bytes: [u64; 4],
    /// Up to 3 distinct first bytes for SIMD `memchr`/`memchr2`/`memchr3` skipping.
    unique_first: [u8; 3],
    /// Number of distinct first bytes (`0..=3` uses `memchr*`, `>3` uses `first_bytes`).
    unique_first_len: u8,
}

/// One named root and every spelling of it (as given, and canonical).
pub struct TemplateRoot {
    pub name: &'static str,
    pub spellings: Vec<PathBuf>,
}

/// A root spelling usable in a template: UTF-8, no trailing separator, no space, no marker.
fn templatable_text(spelling: &Path) -> Option<String> {
    let text = spelling.to_str()?.trim_end_matches(['/', '\\']);
    let usable = !text.is_empty() && !text.contains(' ') && !text.contains(TEMPLATE_MARK);
    usable.then(|| text.to_owned())
}

/// The JSON-string spelling of a path.
fn json_spelling(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

impl PathTemplates {
    /// `None` when a root cannot be templated (not UTF-8, a space, or already a template).
    pub fn from_roots(roots: &[TemplateRoot]) -> Option<PathTemplates> {
        let mut out = PathTemplates::default();
        for root in roots {
            let texts = root.spellings.iter().map(|p| templatable_text(p)).collect::<Option<Vec<String>>>()?;
            let plain_token = format!("{TEMPLATE_MARK}:{}@@", root.name);
            let json_token = format!("{TEMPLATE_MARK}:{}:json@@", root.name);
            for (rank, text) in texts.into_iter().enumerate() {
                let json = Some(json_spelling(&text)).filter(|j| *j != text);
                if let Some(j) = &json {
                    out.pairs.push((j.clone(), json_token.clone()));
                }
                out.pairs.push((text.clone(), plain_token.clone()));
                if rank == 0 {
                    out.expansions.extend(json.map(|j| (json_token.clone(), j)));
                    out.expansions.push((plain_token.clone(), text));
                }
            }
        }
        // Longest spelling first; the stable sort keeps insertion order among equals.
        out.pairs.sort_by(|a, b| (b.0.len(), &a.0).cmp(&(a.0.len(), &b.0)));
        out.pairs.dedup();
        out.rebuild_first_byte_index();
        Some(out)
    }

    fn rebuild_first_byte_index(&mut self) {
        self.first_bytes = [0u64; 4];
        self.unique_first = [0u8; 3];
        let mut distinct = 0u8;
        for (spelling, _) in &self.pairs {
            let Some(&b) = spelling.as_bytes().first() else { continue };
            let word = (b >> 6) as usize;
            let bit = 1u64 << (b & 63);
            if self.first_bytes[word] & bit == 0 {
                self.first_bytes[word] |= bit;
                if (distinct as usize) < self.unique_first.len() {
                    self.unique_first[distinct as usize] = b;
                }
                distinct = distinct.saturating_add(1);
            }
        }
        self.unique_first_len = distinct;
    }

    #[inline]
    fn find_next_start(&self, haystack: &[u8]) -> Option<usize> {
        match self.unique_first_len {
            0 => None,
            1 => memchr::memchr(self.unique_first[0], haystack),
            2 => memchr::memchr2(self.unique_first[0], self.unique_first[1], haystack),
            3 => memchr::memchr3(self.unique_first[0], self.unique_first[1], self.unique_first[2], haystack),
            _ => haystack.iter().position(|&b| (self.first_bytes[(b >> 6) as usize] & (1u64 << (b & 63))) != 0),
        }
    }

    /// Replaces every root spelling that ends at a path boundary with its token.
    pub fn apply(&self, text: &str) -> String {
        if self.is_empty() || text.is_empty() {
            return text.to_owned();
        }
        let bytes = text.as_bytes();
        let mut out: Option<String> = None;
        let mut copied = 0usize;
        let mut scan = 0usize;
        while scan < bytes.len() {
            let Some(rel) = self.find_next_start(&bytes[scan..]) else {
                break;
            };
            let idx = scan + rel;
            // Every spelling is a valid non-empty UTF-8 `&str`, so its first byte is
            // never a UTF-8 continuation byte (0x80..=0xBF); any matching byte in `text`
            // is therefore guaranteed to lie on a UTF-8 character boundary.
            let rest = &bytes[idx..];
            let hit = self.pairs.iter().find(|(spelling, _)| {
                let sb = spelling.as_bytes();
                rest.starts_with(sb) && ends_at_boundary(rest, sb.len())
            });
            if let Some((spelling, token)) = hit {
                let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
                buf.push_str(&text[copied..idx]);
                buf.push_str(token);
                copied = idx + spelling.len();
                scan = copied;
            } else {
                scan = idx + 1;
            }
        }
        match out {
            Some(mut buf) => {
                buf.push_str(&text[copied..]);
                buf
            }
            None => text.to_owned(),
        }
    }

    /// Replaces every token with this machine's spelling.
    pub fn expand(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (token, spelling) in &self.expansions {
            if out.contains(token.as_str()) {
                out = out.replace(token.as_str(), spelling);
            }
        }
        out
    }

    /// True when `text` still mentions one of these spellings (a leak after templating).
    pub fn mentions_any(&self, text: &[u8]) -> bool {
        self.pairs.iter().any(|(spelling, _)| contains_bytes(text, spelling.as_bytes()))
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// The spellings, for the output leak scan.
    pub fn spellings(&self) -> impl Iterator<Item = &str> {
        self.pairs.iter().map(|(s, _)| s.as_str())
    }
}

fn ends_at_boundary(bytes: &[u8], at: usize) -> bool {
    match bytes.get(at) {
        None => true,
        Some(b) => !(b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'~' | b'+' | b'@')),
    }
}

pub fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.len() >= needle.len() && memchr::memmem::find(haystack, needle).is_some()
}

/// What a dep-info file says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DotDFacts {
    /// Input files, as written (relative to the compile's cwd, or absolute).
    pub inputs: Vec<String>,
    /// `# env-dep:` lines: name and value (`None` = unset), as written.
    pub env_deps: Vec<(String, Option<String>)>,
}

/// Splits a Makefile dependency list on unescaped spaces and on tabs (`\ ` is a literal space).
pub(crate) fn split_make_words(list: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut held = String::new();
    let mut pieces = list.split(' ').peekable();
    while let Some(piece) = pieces.next() {
        match piece.strip_suffix('\\') {
            // A backslash right before a space escapes it.
            Some(body) if pieces.peek().is_some() => {
                held.push_str(body);
                held.push(' ');
            }
            _ => {
                held.push_str(piece);
                words.extend(held.split('\t').filter(|w| !w.is_empty()).map(str::to_owned));
                held.clear();
            }
        }
    }
    words
}

/// Finds the `: ` separating a Makefile target from its inputs (Windows drive colons are skipped).
fn split_depline(line: &str) -> Option<(&str, &str)> {
    line.match_indices(':')
        .map(|(at, _)| at)
        .find(|&at| matches!(line.as_bytes().get(at + 1), None | Some(b' ')))
        .map(|at| (&line[..at], &line[at + 1..]))
}

/// Reads rustc's dep-info text.
pub fn read_depinfo(text: &str) -> DotDFacts {
    let env_deps = text
        .lines()
        .filter_map(|line| line.strip_prefix("# env-dep:"))
        .map(|dep| match dep.split_once('=') {
            Some((name, value)) => (name.to_owned(), Some(value.to_owned())),
            None => (dep.to_owned(), None),
        })
        .collect();
    let mut inputs: Vec<String> = Vec::new();
    let listed = text
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .filter_map(split_depline)
        .flat_map(|(_target, list)| split_make_words(list));
    for word in listed {
        if !inputs.contains(&word) {
            inputs.push(word);
        }
    }
    DotDFacts { inputs, env_deps }
}

/// rustc's escaping of env-dep values (`\` `\n` `\r`).
pub fn escape_env_value(value: &str) -> String {
    value.replace('\\', "\\\\").replace('\n', "\\n").replace('\r', "\\r")
}

/// Appends `# env-dep:` lines for names not already listed (`None` = unset).
pub fn add_env_deps(text: &str, extra: &[(String, Option<String>)]) -> String {
    let have = read_depinfo(text).env_deps;
    let mut out = text.to_string();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    for (name, value) in extra {
        if have.iter().any(|(n, _)| n == name) {
            continue;
        }
        match value {
            Some(v) => out.push_str(&format!("# env-dep:{name}={}\n", escape_env_value(v))),
            None => out.push_str(&format!("# env-dep:{name}\n")),
        }
    }
    out
}

/// Rewrites `/whizzler-workspace` back to the workspace root, so Cargo never sees it.
pub fn unremap_workspace(text: &str, tree_top: Option<&Path>) -> String {
    let Some(top) = tree_top.and_then(Path::to_str) else {
        return text.to_string();
    };
    if !text.contains(WORKSPACE_ALIAS) {
        return text.to_string();
    }
    text.replace(WORKSPACE_ALIAS, top.trim_end_matches('/'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_templates() -> PathTemplates {
        PathTemplates::from_roots(&[
            TemplateRoot { name: "ws", spellings: vec![PathBuf::from("/w/proj"), PathBuf::from("/private/w/proj")] },
            TemplateRoot { name: "target", spellings: vec![PathBuf::from("/w/proj/target")] },
            TemplateRoot { name: "outdir", spellings: vec![PathBuf::from("/w/proj/target/debug/build/x-1/out")] },
        ])
        .unwrap()
    }

    #[test]
    fn templates_apply_longest_first_at_boundaries_and_round_trip() {
        let t = sample_templates();
        let text = "/w/proj/target/debug/build/x-1/out/gen.rs /w/proj/src/lib.rs /w/project2/a.rs /private/w/proj/b.rs";
        let applied = t.apply(text);
        assert_eq!(applied, "@@wz:outdir@@/gen.rs @@wz:ws@@/src/lib.rs /w/project2/a.rs @@wz:ws@@/b.rs");
        assert_eq!(t.expand(&applied), "/w/proj/target/debug/build/x-1/out/gen.rs /w/proj/src/lib.rs /w/project2/a.rs /w/proj/b.rs");
        assert!(t.mentions_any(b"x /w/proj/target y"));
        assert!(!t.mentions_any(b"@@wz:ws@@/src"));
    }

    #[test]
    fn templates_refuse_spaces_and_template_marks() {
        let spaced = TemplateRoot { name: "ws", spellings: vec![PathBuf::from("/my proj")] };
        assert!(PathTemplates::from_roots(&[spaced]).is_none());
        let marked = TemplateRoot { name: "ws", spellings: vec![PathBuf::from("/x/@@wz/y")] };
        assert!(PathTemplates::from_roots(&[marked]).is_none());
    }

    #[test]
    fn templates_cover_json_spellings_separately() {
        let t = PathTemplates::from_roots(&[TemplateRoot { name: "ws", spellings: vec![PathBuf::from(r"C:\w\p")] }]).unwrap();
        let json = r#"{"artifact":"C:\\w\\p\\target\\a.rmeta"}"#;
        let applied = t.apply(json);
        assert_eq!(applied, r#"{"artifact":"@@wz:ws:json@@\\target\\a.rmeta"}"#);
        assert_eq!(t.expand(&applied), json);
        assert_eq!(t.apply(r"C:\w\p\src\lib.rs"), r"@@wz:ws@@\src\lib.rs");
    }

    #[test]
    fn depinfo_reads_inputs_and_env_deps_and_injects_once() {
        let text = "/t/deps/foo-1.d: src/lib.rs src/my\\ file.rs /c/reg/x.rs\n\n/t/deps/libfoo-1.rlib: src/lib.rs\n\nsrc/lib.rs:\n\n# env-dep:CARGO_PKG_NAME=foo\n# env-dep:MAYBE\n";
        let DotDFacts { inputs, env_deps } = read_depinfo(text);
        assert_eq!(inputs, ["src/lib.rs", "src/my file.rs", "/c/reg/x.rs"]);
        let owned = |n: &str, v: Option<&str>| (n.to_owned(), v.map(str::to_owned));
        assert_eq!(env_deps, [owned("CARGO_PKG_NAME", Some("foo")), owned("MAYBE", None)]);
        let extra = [owned("__WHIZZLER_CONFIG_ID", Some("abc")), owned("MAYBE", Some("x")), owned("SDKROOT", None)];
        let injected = add_env_deps(text, &extra);
        assert!(injected.ends_with("# env-dep:__WHIZZLER_CONFIG_ID=abc\n# env-dep:SDKROOT\n"), "{injected}");
        assert_eq!(read_depinfo(&injected).env_deps.len(), 4);
    }

    #[test]
    fn make_words_keep_escapes_and_split_on_tabs() {
        let cases: [(&str, &[&str]); 9] = [
            ("", &[]),
            ("  \t ", &[]),
            (r"a\ \ b", &["a  b"]),
            (r"a\\ b", &[r"a\ b"]),
            ("a\\\tb", &["a\\", "b"]),
            ("a\\ \tb  c", &["a ", "b", "c"]),
            (r"\ ", &[" "]),
            (r"tail\", &[r"tail\"]),
            ("x\ty\\ z é", &["x", "y z", "é"]),
        ];
        for (list, want) in cases {
            assert_eq!(split_make_words(list), want, "{list:?}");
        }
        assert_eq!(split_depline("C:\\a.d: C:\\b.rs"), Some(("C:\\a.d", " C:\\b.rs")));
        assert_eq!(split_depline("x:"), Some(("x", "")));
        assert_eq!(split_depline("C:\\nope"), None);
        let t = PathTemplates::from_roots(&[TemplateRoot { name: "r", spellings: vec![PathBuf::from("/r/")] }]).unwrap();
        assert_eq!(t.apply("é/r é/rx /r"), "é@@wz:r@@ é/rx @@wz:r@@");
    }

    #[test]
    fn templates_apply_handles_utf8_roots_and_many_distinct_first_bytes() {
        let utf8 = PathTemplates::from_roots(&[TemplateRoot {
            name: "u",
            spellings: vec![PathBuf::from("é/proj")],
        }])
        .unwrap();
        assert_eq!(utf8.apply("prefix é/proj/a.rs é/project/b.rs"), "prefix @@wz:u@@/a.rs é/project/b.rs");
        assert_eq!(utf8.apply("no matches at all"), "no matches at all");

        // >3 distinct first bytes exercises the 256-bit bitmap fallback path.
        let many = PathTemplates::from_roots(&[
            TemplateRoot { name: "a", spellings: vec![PathBuf::from("a:/ws")] },
            TemplateRoot { name: "b", spellings: vec![PathBuf::from("b:/tg")] },
            TemplateRoot { name: "c", spellings: vec![PathBuf::from("c:/od")] },
            TemplateRoot { name: "d", spellings: vec![PathBuf::from("d:/ch")] },
            TemplateRoot { name: "e", spellings: vec![PathBuf::from("e:/sr")] },
        ])
        .unwrap();
        assert_eq!(many.unique_first_len, 5);
        assert_eq!(
            many.apply("x a:/ws/1 b:/tg/2 c:/od/3 d:/ch/4 e:/sr/5 a:/ws2/6"),
            "x @@wz:a@@/1 @@wz:b@@/2 @@wz:c@@/3 @@wz:d@@/4 @@wz:e@@/5 a:/ws2/6"
        );
    }

    #[test]
    fn depinfo_handles_windows_drive_colons() {
        let info = read_depinfo("C:\\t\\foo.d: C:\\w\\src\\lib.rs\n");
        assert_eq!(info.inputs, vec!["C:\\w\\src\\lib.rs"]);
    }

    #[test]
    fn workspace_alias_never_reaches_cargo() {
        let text = "/whizzler-workspace/src/lib.rs: \n";
        assert_eq!(unremap_workspace(text, Some(Path::new("/w/proj"))), "/w/proj/src/lib.rs: \n");
        assert_eq!(escape_env_value("a\\b\nc"), "a\\\\b\\nc");
    }
}
