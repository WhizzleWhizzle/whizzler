//! The cast record text format (D3.6) and the shared "wz-escape" field encoding.

use crate::hexkey::HexKey;

/// Version 2 added the `ext` lines; version 1 records no longer decode (a miss).
const CAST_HEADER: &str = "whizzler-cast 2";
/// Records larger than this are rejected unread.
pub(crate) const CAST_RECORD_LIMIT_BYTES: u64 = 64 << 20;
/// Sub-directories of the profile directory a cast may restore into.
pub(crate) const EXAMPLES_DIR: &str = "examples";
pub(crate) const DEPS_DIR: &str = "deps";
pub(crate) const BUILD_DIR: &str = "build";
pub(crate) const OUT_DIR: &str = "out";

/// wz-escape: bytes `0x21..=0x7E` except `%` are literal; every other byte is `%XX`.
pub(crate) fn escape_field(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        if (0x21..=0x7E).contains(&b) && b != b'%' {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Inverse of [`escape_field`]; rejects lowercase or malformed escapes and any byte
/// that should have been escaped.
pub(crate) fn unescape_field(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if !bytes.contains(&b'%') {
        return bytes.iter().all(|&b| (0x21..=0x7E).contains(&b)).then(|| bytes.to_vec());
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%' {
            let hi = upper_hex_digit(*bytes.get(i + 1)?)?;
            let lo = upper_hex_digit(*bytes.get(i + 2)?)?;
            let decoded = (hi << 4) | lo;
            if (0x21..=0x7E).contains(&decoded) && decoded != b'%' {
                return None; // non-canonical escape
            }
            out.push(decoded);
            i += 3;
        } else if (0x21..=0x7E).contains(&b) {
            out.push(b);
            i += 1;
        } else {
            return None;
        }
    }
    Some(out)
}

/// Unescapes a field that must be UTF-8 text.
pub(crate) fn unescape_text(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    if !bytes.contains(&b'%') {
        return bytes.iter().all(|&b| (0x21..=0x7E).contains(&b)).then(|| text.to_owned());
    }
    String::from_utf8(unescape_field(text)?).ok()
}

fn upper_hex_digit(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// A git tree id: 40 (SHA-1) or 64 (SHA-256) lowercase hex.
pub(crate) fn is_tree_id(text: &str) -> bool {
    (text.len() == 40 || text.len() == 64) && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A safe artifact leaf: not empty, no leading `.`, no `/ \ : NUL`.
pub(crate) fn leaf_is_safe(leaf: &str) -> bool {
    !leaf.is_empty() && !leaf.starts_with('.') && !leaf.contains(['/', '\\', ':', '\0'])
}

/// `<leaf>`, `examples/<leaf>`, `deps/<leaf>`, or Cargo 1.102+ `build/<pkg>/<hash>/out/<leaf>`.
pub(crate) fn artifact_rel_is_safe(rel: &str) -> bool {
    let mut parts = rel.split('/');
    let (Some(a), b, c, d, e, rest) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return false;
    };
    match (a, b, c, d, e, rest) {
        (leaf, None, _, _, _, _) => leaf_is_safe(leaf),
        (dir, Some(leaf), None, _, _, _) => {
            (dir == EXAMPLES_DIR || dir == DEPS_DIR) && leaf_is_safe(leaf)
        }
        (build, Some(pkg), Some(hash), Some(out), Some(leaf), None) => {
            build == BUILD_DIR
                && leaf_is_safe(pkg)
                && leaf_is_safe(hash)
                && out == OUT_DIR
                && leaf_is_safe(leaf)
        }
        _ => false,
    }
}

/// One restored artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CastArtifact {
    pub rel: String,
    pub key: HexKey,
    pub size: u64,
    pub executable: bool,
}

/// The fingerprint of an unseen input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SeenPrint {
    File(HexKey),
    Dir(HexKey),
    Gone,
}

/// One unseen input: a path (relative to the checkout top when inside it) and its print.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SeenInput {
    pub path: String,
    pub print: SeenPrint,
}

/// A whole-tree record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CastRecord {
    pub tree: String,
    pub artifacts: Vec<CastArtifact>,
    pub seen: Vec<SeenInput>,
    pub env: Vec<(String, Option<String>)>,
    /// Files and directories outside the work tree that build scripts named (link
    /// arguments, `rerun-if-changed`, libraries in outside search directories), by
    /// absolute path. Never `Gone`.
    pub external: Vec<SeenInput>,
}

impl CastRecord {
    pub(crate) fn encode(&self) -> String {
        let mut out = format!("{CAST_HEADER}\ntree {}\n", self.tree);
        for art in &self.artifacts {
            let flag = if art.executable { "x" } else { "-" };
            out.push_str(&format!("art {flag} {} {} {}\n", art.size, art.key, escape_field(art.rel.as_bytes())));
        }
        for seen in &self.seen {
            let path = escape_field(seen.path.as_bytes());
            match &seen.print {
                SeenPrint::File(sha) => out.push_str(&format!("seen file {sha} {path}\n")),
                SeenPrint::Dir(sha) => out.push_str(&format!("seen dir {sha} {path}\n")),
                SeenPrint::Gone => out.push_str(&format!("seen gone - {path}\n")),
            }
        }
        for (name, value) in &self.env {
            let name = escape_field(name.as_bytes());
            match value {
                Some(value) => out.push_str(&format!("env set {name} {}\n", escape_field(value.as_bytes()))),
                None => out.push_str(&format!("env unset {name}\n")),
            }
        }
        for ext in &self.external {
            let path = escape_field(ext.path.as_bytes());
            match &ext.print {
                SeenPrint::File(sha) => out.push_str(&format!("ext file {sha} {path}\n")),
                SeenPrint::Dir(sha) => out.push_str(&format!("ext dir {sha} {path}\n")),
                SeenPrint::Gone => out.push_str(&format!("ext gone - {path}\n")),
            }
        }
        let count = self.artifacts.len() + self.seen.len() + self.env.len() + self.external.len();
        out.push_str(&format!("end {count}\n"));
        out
    }

    /// Strict: any unknown line, bad hash, unsafe path, wrong order or count rejects.
    pub(crate) fn decode(bytes: &[u8]) -> Option<CastRecord> {
        if bytes.len() as u64 > CAST_RECORD_LIMIT_BYTES {
            return None;
        }
        let text = std::str::from_utf8(bytes).ok()?;
        let mut lines = text.strip_suffix('\n')?.split('\n');
        let last = lines.next_back()?;
        if lines.next()? != CAST_HEADER {
            return None;
        }
        let tree = lines.next()?.strip_prefix("tree ")?;
        if !is_tree_id(tree) {
            return None;
        }
        let mut record = CastRecord { tree: tree.to_string(), artifacts: Vec::new(), seen: Vec::new(), env: Vec::new(), external: Vec::new() };
        // 0 = art, 1 = seen, 2 = env, 3 = ext
        let mut phase = 0u8;
        for line in lines {
            let mut fields = line.split(' ');
            match fields.next()? {
                "art" if phase == 0 => {
                    let flag = fields.next()?;
                    let size = fields.next()?;
                    let sha = fields.next()?;
                    let rel = fields.next()?;
                    if fields.next().is_some() {
                        return None;
                    }
                    let executable = match flag {
                        "x" => true,
                        "-" => false,
                        _ => return None,
                    };
                    let rel = unescape_text(rel)?;
                    if !artifact_rel_is_safe(&rel) || size.is_empty() || !size.bytes().all(|b| b.is_ascii_digit()) {
                        return None;
                    }
                    record.artifacts.push(CastArtifact { rel, key: HexKey::parse(sha)?, size: size.parse().ok()?, executable });
                }
                "seen" if phase <= 1 && !record.artifacts.is_empty() => {
                    let kind = fields.next()?;
                    let sha = fields.next()?;
                    let path = fields.next()?;
                    if fields.next().is_some() {
                        return None;
                    }
                    phase = 1;
                    let print = match kind {
                        "file" => SeenPrint::File(HexKey::parse(sha)?),
                        "dir" => SeenPrint::Dir(HexKey::parse(sha)?),
                        "gone" if sha == "-" => SeenPrint::Gone,
                        _ => return None,
                    };
                    let path = unescape_text(path)?;
                    if path.is_empty() {
                        return None;
                    }
                    record.seen.push(SeenInput { path, print });
                }
                "env" if phase <= 2 && !record.artifacts.is_empty() => {
                    let sub = fields.next()?;
                    let name = fields.next()?;
                    phase = 2;
                    match sub {
                        "set" => {
                            let value = fields.next()?;
                            if fields.next().is_some() {
                                return None;
                            }
                            record.env.push((unescape_text(name)?, Some(unescape_text(value)?)));
                        }
                        "unset" => {
                            if fields.next().is_some() {
                                return None;
                            }
                            record.env.push((unescape_text(name)?, None));
                        }
                        _ => return None,
                    }
                }
                "ext" if !record.artifacts.is_empty() => {
                    let kind = fields.next()?;
                    let sha = fields.next()?;
                    let path = fields.next()?;
                    if fields.next().is_some() {
                        return None;
                    }
                    phase = 3;
                    let print = match kind {
                        "file" => SeenPrint::File(HexKey::parse(sha)?),
                        "dir" => SeenPrint::Dir(HexKey::parse(sha)?),
                        _ => return None,
                    };
                    let path = unescape_text(path)?;
                    if !std::path::Path::new(&path).is_absolute() {
                        return None;
                    }
                    record.external.push(SeenInput { path, print });
                }
                _ => return None,
            }
        }
        let count = last.strip_prefix("end ")?;
        let expected = record.artifacts.len() + record.seen.len() + record.env.len() + record.external.len();
        if record.artifacts.is_empty() || count.is_empty() || !count.bytes().all(|b| b.is_ascii_digit()) || count.parse::<usize>().ok()? != expected {
            return None;
        }
        Some(record)
    }

    /// Object keys (and sizes) this record references.
    pub(crate) fn object_refs(&self) -> Vec<(HexKey, u64)> {
        self.artifacts.iter().map(|a| (a.key, a.size)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hexkey::hash_of_bytes;

    fn abs_sample(unix: &str) -> String {
        if cfg!(windows) { format!("C:{unix}") } else { unix.to_string() }
    }

    fn sample() -> CastRecord {
        CastRecord {
            tree: "a".repeat(40),
            artifacts: vec![
                CastArtifact { rel: "app".into(), key: hash_of_bytes(b"app"), size: 3, executable: true },
                CastArtifact { rel: "examples/demo".into(), key: hash_of_bytes(b"demo"), size: 4, executable: false },
            ],
            seen: vec![
                SeenInput { path: "assets/logo with space.png".into(), print: SeenPrint::File(hash_of_bytes(b"l")) },
                SeenInput { path: "/abs/dir%".into(), print: SeenPrint::Dir(hash_of_bytes(b"d")) },
                SeenInput { path: "gone\tfile".into(), print: SeenPrint::Gone },
            ],
            env: vec![("CC".into(), Some("clang -O2\n✓".into())), ("EMPTY".into(), Some(String::new())), ("NONE".into(), None)],
            external: vec![
                SeenInput { path: abs_sample("/opt/bs data/bs.bin"), print: SeenPrint::File(hash_of_bytes(b"bs")) },
                SeenInput { path: abs_sample("/opt/watched"), print: SeenPrint::Dir(hash_of_bytes(b"w")) },
            ],
        }
    }

    #[test]
    fn cast_codec_round_trip_and_escaping() {
        let rec = sample();
        let text = rec.encode();
        assert!(text.contains("assets/logo%20with%20space.png"));
        assert!(text.contains("/abs/dir%25"));
        assert!(text.ends_with("end 10\n"));
        assert!(text.contains("ext file ") && text.contains("/opt/bs%20data/bs.bin"));
        assert_eq!(CastRecord::decode(text.as_bytes()), Some(rec));
        assert_eq!(escape_field(b"a b%\xff"), "a%20b%25%FF");
        assert_eq!(unescape_field("a%20b%25%FF"), Some(b"a b%\xff".to_vec()));
        assert_eq!(unescape_field("a%2fb"), None, "lowercase escapes are not canonical");
        assert_eq!(unescape_field("%41"), None, "printable bytes are never escaped");
    }

    #[test]
    fn unescape_text_fast_path_matches_strict_rules() {
        assert_eq!(unescape_text(""), Some(String::new()));
        assert_eq!(unescape_text("deps/libfoo-1234.rlib"), Some("deps/libfoo-1234.rlib".to_string()));
        assert_eq!(unescape_text("a%20b%25%C3%A9"), Some("a b%é".to_string()));
        for bad in ["a b", "a\tb", "a\nb", "a\x7fb", "é", "a%2fb", "%41", "%", "%2", "a%FF"] {
            assert_eq!(unescape_text(bad), None, "{bad:?}");
        }
        for bad in ["a b", "a\tb", "a\nb", "a\x7fb", "é", "a%2fb", "%41", "%", "%2"] {
            assert_eq!(unescape_field(bad), None, "{bad:?}");
        }
        assert_eq!(unescape_field("plain/path"), Some(b"plain/path".to_vec()));
    }

    #[test]
    fn cast_codec_rejects_strictly() {
        let good = sample().encode();
        let watched = abs_sample("/opt/watched");
        let variants = [
            good.replace("whizzler-cast 2", "whizzler-cast 1"),
            good.replace("end 10", "end 9"),
            good.replace("ext dir ", "ext gone "),
            good.replace(&watched, "opt/watched"),
            good.replace("art x 3", "art y 3"),
            good.replace("examples/demo", "examples/.demo"),
            good.replace("examples/demo", "other/demo"),
            good.replace("art - 4", "art - 4x"),
            format!("{good}extra\n"),
            good.trim_end().to_string(),
            good.replace("seen gone -", "seen gone 0"),
            good.replace(&format!("tree {}", "a".repeat(40)), "tree xyz"),
            good.replace("env unset NONE", "env what NONE"),
        ];
        for bad in variants {
            assert!(CastRecord::decode(bad.as_bytes()).is_none(), "{bad}");
        }
        let no_art = CastRecord { artifacts: vec![], ..sample() }.encode();
        assert!(CastRecord::decode(no_art.as_bytes()).is_none());
        // Order: env before seen is rejected.
        let mut lines: Vec<&str> = good.lines().collect();
        let env_at = lines.iter().position(|l| l.starts_with("env ")).unwrap();
        let env_line = lines.remove(env_at);
        let seen_at = lines.iter().position(|l| l.starts_with("seen ")).unwrap();
        lines.insert(seen_at, env_line);
        let reordered = format!("{}\n", lines.join("\n"));
        assert!(CastRecord::decode(reordered.as_bytes()).is_none());
        // Order: ext before env is rejected.
        let mut lines: Vec<&str> = good.lines().collect();
        let ext_at = lines.iter().position(|l| l.starts_with("ext ")).unwrap();
        let ext_line = lines.remove(ext_at);
        let env_at = lines.iter().position(|l| l.starts_with("env ")).unwrap();
        lines.insert(env_at, ext_line);
        let reordered = format!("{}\n", lines.join("\n"));
        assert!(CastRecord::decode(reordered.as_bytes()).is_none());
        // Unsafe leaves and nested paths.
        for leaf in [
            "",
            ".hidden",
            "a:b",
            "a\\b",
            "deps/..",
            "deps/.hidden",
            "deps/sub/app",
            "build/pkg/hash/other/app",
            "build/../hash/out/app",
            "build/pkg/.hash/out/app",
            "build/pkg/hash/out/.hidden",
            "build/pkg/hash/out/sub/app",
            "build/pkg/out/app",
        ] {
            assert!(!artifact_rel_is_safe(leaf), "{leaf:?}");
        }
        // Safe test artifact paths.
        for rel in [
            "app",
            "examples/demo",
            "deps/tiny-1234",
            "deps/libtiny-1234.rlib",
            "build/tiny/48584d8f8555a092/out/tiny-48584d8f8555a092",
            "build/my-pkg_1/45e298ea1afd29f7/out/libmy_pkg-45e298ea1afd29f7.rlib",
        ] {
            assert!(artifact_rel_is_safe(rel), "{rel:?}");
        }
    }
}
