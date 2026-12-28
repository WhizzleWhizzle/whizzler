//! Reading a linker command line (§2.5 step 1): response files expanded, then the
//! direct objects, the rlibs, the output and everything else (the static part).

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use wz_runtime::conductor::sha256::Sha256;

/// A parsed link.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkLine {
    /// Every argument after response-file expansion (`None` when a file could not be read).
    pub words: Vec<String>,
    pub output: Option<PathBuf>,
    pub objects: Vec<PathBuf>,
    pub rlibs: Vec<PathBuf>,
    /// Arguments that are neither objects, rlibs nor the output, normalised.
    pub statics: Vec<String>,
    /// Other input files named on the line (archives, dylibs, import libraries).
    pub other_files: Vec<PathBuf>,
}

/// Splits one response file. GNU style: whitespace separates, `\` escapes, quotes group.
/// MSVC style (`msvc`): whitespace separates, double quotes group, backslashes are literal
/// except before a quote.
pub fn split_response(text: &str, msvc: bool) -> Vec<String> {
    let mut words = Vec::new();
    // `Some` once a word has begun, even an empty quoted one.
    let mut word: Option<String> = None;
    let mut open_quote: Option<char> = None;
    let mut stream = text.chars().peekable();
    while let Some(c) = stream.next() {
        let literal = match (c, open_quote) {
            ('\\', _) if msvc => {
                if stream.next_if_eq(&'"').is_some() {
                    '"'
                } else {
                    '\\'
                }
            }
            ('\\', _) => match stream.next() {
                Some(escaped) => escaped,
                None => continue,
            },
            (_, Some(q)) if q == c => {
                open_quote = None;
                continue;
            }
            ('"' | '\'', None) if c == '"' || !msvc => {
                open_quote = Some(c);
                word.get_or_insert_default();
                continue;
            }
            (_, None) if c.is_whitespace() => {
                words.extend(word.take());
                continue;
            }
            _ => c,
        };
        word.get_or_insert_default().push(literal);
    }
    words.extend(word);
    words
}

/// Expands `@file` arguments; `None` when an argument is not UTF-8 or a file cannot be read.
pub fn unfold_link_words(args: &[OsString], msvc: bool) -> Option<Vec<String>> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        let text = arg.to_str()?;
        match text.strip_prefix('@') {
            Some(file) if !file.is_empty() => {
                let bytes = std::fs::read(file).ok()?;
                let body = unwrap_response_file(&bytes)?;
                out.extend(split_response(&body, msvc));
            }
            _ => out.push(text.to_string()),
        }
    }
    Some(out)
}

/// UTF-8, or UTF-16LE with a byte-order mark (MSVC response files).
fn unwrap_response_file(bytes: &[u8]) -> Option<String> {
    match bytes {
        [0xFF, 0xFE, wide @ ..] => {
            let (pairs, _odd_tail) = wide.as_chunks::<2>();
            char::decode_utf16(pairs.iter().copied().map(u16::from_le_bytes)).collect::<Result<String, _>>().ok()
        }
        _ => std::str::from_utf8(bytes).ok().map(str::to_owned),
    }
}

/// Replaces a rustc temp directory in a word with a fixed marker, so the per-link
/// `rustcXXXXXX` directory does not change the static signature.
pub fn normalise_word(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    let mut rest = word;
    while let Some(at) = find_rustc_tmp(rest) {
        out.push_str(&rest[..at.0]);
        out.push_str("<rustc-tmp>");
        rest = &rest[at.1..];
    }
    out.push_str(rest);
    out
}

/// The byte range of a `/rustcXXXXXX` (or `\rustcXXXXXX`) path component.
fn find_rustc_tmp(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let mut from = 0;
    while let Some(pos) = s[from..].find("rustc") {
        let start = from + pos;
        let sep_before = start > 0 && matches!(bytes[start - 1], b'/' | b'\\');
        let mut end = start + "rustc".len();
        while end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
            end += 1;
        }
        let tail_len = end - start - "rustc".len();
        let sep_after = end == bytes.len() || matches!(bytes[end], b'/' | b'\\');
        if sep_before && tail_len >= 4 && sep_after {
            // Replace the whole temp-dir path: from where the path starts in the word.
            let path_start = s[..start].rfind([',', '=']).map_or(0, |p| p + 1);
            return Some((path_start, end));
        }
        from = start + 1;
    }
    None
}

/// The object key used in the manifest: paths inside rustc's temp dir by leaf name, and
/// a codegen unit's object without the per-session segment rustc puts in its name
/// (`app.<cgu>.<session>.rcgu.o` → `app.<cgu>.rcgu.o`), so a recompiled executable's
/// objects line up with the snapshot's.
pub fn object_key(path: &Path) -> String {
    let word = normalise_word(&path.to_string_lossy());
    let leaf_at = word.rfind(['/', '\\']).map_or(0, |p| p + 1);
    let (dir, leaf) = word.split_at(leaf_at);
    let parts: Vec<&str> = leaf.split('.').collect();
    let session_named = parts.len() == 5
        && parts[3] == "rcgu"
        && parts[4] == "o"
        && parts[1].len() >= 16
        && (6..=8).contains(&parts[2].len())
        && parts[2].bytes().all(|b| b.is_ascii_digit() || b.is_ascii_lowercase());
    if !session_named {
        return word;
    }
    format!("{dir}{}.{}.rcgu.o", parts[0], parts[1])
}

/// Parses a linker command line.
pub fn read_link_line(words: Vec<String>, msvc: bool) -> LinkLine {
    let mut line = LinkLine { words: words.clone(), ..LinkLine::default() };
    let mut i = 0;
    while i < words.len() {
        let w = &words[i];
        if !msvc && w == "-o" {
            line.output = words.get(i + 1).map(PathBuf::from);
            i += 2;
            continue;
        }
        if msvc
            && let Some(out) = w.strip_prefix("/OUT:").or_else(|| w.strip_prefix("/out:")).or_else(|| w.strip_prefix("-out:"))
        {
            line.output = Some(PathBuf::from(out));
            i += 1;
            continue;
        }
        let lower = w.to_ascii_lowercase();
        let is_flag = w.starts_with('-') || (msvc && w.starts_with('/') && !Path::new(w).is_file());
        if !is_flag && (lower.ends_with(".o") || lower.ends_with(".obj")) {
            line.objects.push(PathBuf::from(w));
        } else if !is_flag && lower.ends_with(".rlib") {
            line.rlibs.push(PathBuf::from(w));
        } else {
            if !is_flag && Path::new(w).is_file() {
                line.other_files.push(PathBuf::from(w));
            }
            line.statics.push(normalise_word(w));
        }
        i += 1;
    }
    line
}

impl LinkLine {
    /// The static signature: every non-object argument, the stamps of other input
    /// files and the real linker's identity.
    pub fn static_print(&self, real_linker: &Path) -> String {
        let stamped = |path: &Path| (path.as_os_str().as_encoded_bytes().to_vec(), crate::pool::berth::artifact_stamp(path));
        let (linker_name, linker_stamp) = stamped(real_linker);
        let mut print = Sha256::new();
        print.field("whizzler-splice-statics/1");
        print.field(linker_name);
        print.field(linker_stamp);
        self.statics.iter().for_each(|word| print.field(word));
        for (name, stamp) in self.other_files.iter().map(|file| stamped(file)) {
            print.field(name);
            print.field(stamp);
        }
        print.hex()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().copied().map(String::from).collect()
    }

    #[test]
    fn splice_response_files_split_both_styles() {
        assert_eq!(split_response("-o\n/a b/out\n", false), s(&["-o", "/a", "b/out"]));
        assert_eq!(split_response("-o\n/a\\ b/out\n\"x y\" 'z w'\n", false), s(&["-o", "/a b/out", "x y", "z w"]));
        assert_eq!(split_response("/OUT:\"C:\\a b\\x.exe\" C:\\o\\x.o\r\n", true), s(&["/OUT:C:\\a b\\x.exe", "C:\\o\\x.o"]));
        assert_eq!(split_response("\"\"", false), s(&[""]), "an empty quoted argument survives");
        assert_eq!(split_response("a\\", false), s(&["a"]), "a trailing backslash is dropped");
        assert_eq!(split_response("'a \"b' c", false), s(&["a \"b", "c"]));
        assert_eq!(split_response("a\\\"b c\\d 'e f'", true), s(&["a\"b", "c\\d", "'e", "f'"]));
        assert!(split_response(" \t\n", false).is_empty());
    }

    #[test]
    fn splice_unfolds_response_files() {
        let dir: PathBuf = [std::env::temp_dir(), format!("wzsplice-rsp-{}", std::process::id()).into()].iter().collect();
        std::fs::create_dir_all(&dir).unwrap();
        let rsp = dir.join("args");
        let at = |path: &Path| OsString::from(format!("@{}", path.display()));
        std::fs::write(&rsp, "a.o\nb.rlib\n-o\nout\n").unwrap();
        assert_eq!(unfold_link_words(&["-arch".into(), at(&rsp)], false).unwrap(), s(&["-arch", "a.o", "b.rlib", "-o", "out"]));
        assert!(unfold_link_words(&[at(&dir.join("missing"))], false).is_none());
        let wide: Vec<u8> = [0xFF, 0xFE].into_iter().chain("x.obj /OUT:y.exe".encode_utf16().flat_map(u16::to_le_bytes)).collect();
        std::fs::write(&rsp, wide).unwrap();
        assert_eq!(unfold_link_words(&[at(&rsp)], true).unwrap(), s(&["x.obj", "/OUT:y.exe"]));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn splice_link_line_sorts_inputs() {
        let line = read_link_line(
            s(&["-arch", "arm64", "/t/deps/a.a1.rcgu.o", "/var/folders/x/T/rustcAbC123/symbols.o", "/t/deps/libb-1.rlib", "-o", "/t/deps/app-1", "-Wl,-dead_strip"]),
            false,
        );
        assert_eq!(line.output, Some(PathBuf::from("/t/deps/app-1")));
        assert_eq!(line.objects.len(), 2);
        assert_eq!(line.rlibs, vec![PathBuf::from("/t/deps/libb-1.rlib")]);
        assert_eq!(line.statics, s(&["-arch", "arm64", "-Wl,-dead_strip"]));
        assert_eq!(object_key(&line.objects[1]), "<rustc-tmp>/symbols.o");
        let msvc = read_link_line(s(&["/NOLOGO", "a.o", "/OUT:C:\\t\\app.exe", "libz-1.rlib"]), true);
        assert_eq!(msvc.output, Some(PathBuf::from("C:\\t\\app.exe")));
        assert_eq!(msvc.statics, s(&["/NOLOGO"]));
    }

    #[test]
    fn splice_temp_dirs_do_not_change_the_static_print() {
        let a = read_link_line(s(&["-Wl,-exported_symbols_list,/tmp/rustcAAAA11/list", "-o", "x"]), false);
        let b = read_link_line(s(&["-Wl,-exported_symbols_list,/tmp/rustcBBBB22/list", "-o", "x"]), false);
        assert_eq!(a.statics, b.statics);
        let c = read_link_line(s(&["-Wl,-dead_strip", "-o", "x"]), false);
        assert_ne!(a.static_print(Path::new("/usr/bin/cc")), c.static_print(Path::new("/usr/bin/cc")));
        assert_eq!(normalise_word("/a/rustc/b"), "/a/rustc/b", "a plain rustc component is not a temp dir");
    }

    #[test]
    fn splice_object_keys_drop_the_session_segment_of_codegen_units() {
        let a = object_key(Path::new("/t/out/app.22gvq1l8noka6p34dv6rheuos.0zvns68.rcgu.o"));
        let b = object_key(Path::new("/t/out/app.22gvq1l8noka6p34dv6rheuos.18vze70.rcgu.o"));
        assert_eq!(a, "/t/out/app.22gvq1l8noka6p34dv6rheuos.rcgu.o");
        assert_eq!(a, b, "a recompiled executable's objects match the snapshot's");
        assert_ne!(a, object_key(Path::new("/t/out/app.3wbncqwk81qlrgk8ac8yxnpwb.18vze70.rcgu.o")));
        // Other shapes keep their names, so distinct units never share a key.
        assert_eq!(object_key(Path::new("/t/deps/a.a1.rcgu.o")), "/t/deps/a.a1.rcgu.o");
        assert_eq!(object_key(Path::new("/t/deps/app.app.4f1e-cgu.0.rcgu.o")), "/t/deps/app.app.4f1e-cgu.0.rcgu.o");
    }
}
