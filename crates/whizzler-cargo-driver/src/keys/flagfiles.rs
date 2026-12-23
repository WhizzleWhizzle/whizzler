//! Files named inside compiler flags (§3.9.1: "file operands mentioned in `-C` / `-Z`
//! values … are hashed by content"). One collector serves both the unit key (on rustc's
//! own argument list) and the whole-tree restore key (on the flags Cargo will pass:
//! RUSTFLAGS and friends, `@argfiles`, config `rustflags`), so the two never disagree.

use std::path::{Path, PathBuf};

use whizzler_depot::digest_file;

/// One file a flag names: its spelling in the flag and the SHA of its contents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedFile {
    pub spelling: String,
    pub sha: String,
}

/// The value of a `-C` / `-Z` / `--codegen` option, glued (`-Cx=y`) or as the word after it.
pub fn option_value(word: &str, prev_was_option: bool) -> Option<&str> {
    if prev_was_option {
        return Some(word);
    }
    word.strip_prefix("--codegen=").or_else(|| word.strip_prefix("-C")).or_else(|| word.strip_prefix("-Z")).filter(|v| !v.is_empty())
}

/// True for the words after which the next word is an option value.
pub fn takes_value(word: &str) -> bool {
    matches!(word, "-C" | "-Z" | "--codegen")
}

/// Every `=`, `,` or whitespace separated token of an option value that names a regular
/// file under `base`, hashed. A file that exists but cannot be read is an error.
pub fn files_in_value(value: &str, base: &Path) -> Result<Vec<NamedFile>, String> {
    let mut out = Vec::new();
    for token in value.split(|c: char| c == '=' || c == ',' || c.is_whitespace()) {
        if token.is_empty() || token.starts_with('-') {
            continue;
        }
        let path = base.join(token);
        if path.is_file() {
            let (sha, _) = digest_file(&path).map_err(|e| cannot_read(&path, e))?;
            out.push(NamedFile { spelling: token.to_string(), sha: sha.as_str().to_string() });
        }
    }
    Ok(out)
}

/// The files a whole flag list names, for each candidate working directory in `bases`:
/// `@argfile`s (hashed, and their lines read as more flags) and the files in option
/// values. A missing or unreadable `@argfile` is an error: the caller must not key
/// around it.
pub fn files_in_flags(words: &[String], bases: &[PathBuf]) -> Result<Vec<NamedFile>, String> {
    let mut out = Vec::new();
    walk_flags(words, bases, &mut out, 0)?;
    out.sort_by(|a, b| (&a.spelling, &a.sha).cmp(&(&b.spelling, &b.sha)));
    out.dedup();
    Ok(out)
}

fn walk_flags(words: &[String], bases: &[PathBuf], out: &mut Vec<NamedFile>, depth: u32) -> Result<(), String> {
    let mut expecting_value = false;
    for word in words {
        let argfile = if expecting_value { None } else { word.strip_prefix('@') };
        match argfile {
            Some(file) => {
                expecting_value = false;
                take_argfile(word, file, bases, out, depth)?;
            }
            None => {
                let value = option_value(word, expecting_value);
                expecting_value = takes_value(word);
                let Some(value) = value else { continue };
                for base in bases {
                    out.extend(files_in_value(value, base)?);
                }
            }
        }
    }
    Ok(())
}

/// Hashes one `@argfile` and walks the flags on its non-empty lines.
fn take_argfile(word: &str, file: &str, bases: &[PathBuf], out: &mut Vec<NamedFile>, depth: u32) -> Result<(), String> {
    if depth > 0 {
        return Err(format!("nested argument file {word}"));
    }
    let Some(path) = bases.iter().map(|b| b.join(file)).find(|p| p.is_file()) else {
        return Err(format!("cannot read the argument file {file}"));
    };
    let text = std::fs::read_to_string(&path).map_err(|e| cannot_read(&path, e))?;
    let sha = digest_file(&path).map_err(|e| cannot_read(&path, e))?.0;
    out.push(NamedFile { spelling: word.to_string(), sha: sha.as_str().to_string() });
    let inner: Vec<String> = text.lines().filter(|l| !l.is_empty()).map(String::from).collect();
    walk_flags(&inner, bases, out, depth + 1)
}

fn cannot_read(path: &Path, err: impl std::fmt::Display) -> String {
    format!("cannot read {}: {err}", path.display())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_files_follow_values_and_argfiles() {
        let dir = std::env::temp_dir().join(format!("wz-flagfiles-{}", std::process::id()));
        if dir.is_dir() {
            std::fs::remove_dir_all(&dir).expect("clear old flagfiles scratch");
        }
        std::fs::DirBuilder::new().recursive(true).create(&dir).expect("flagfiles scratch");
        std::fs::write(dir.join("sect.bin"), b"one").unwrap();
        std::fs::write(dir.join("flags.txt"), "-C\nlink-arg=-Wl,-sectcreate,__DATA,__wz,sect.bin\n").unwrap();
        let bases = vec![dir.clone()];
        let words = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();

        let glued = files_in_flags(&words("-Clink-arg=-Wl,-sectcreate,__DATA,__wz,sect.bin"), &bases).unwrap();
        assert_eq!(glued.len(), 1);
        assert_eq!(glued[0].spelling, "sect.bin");
        assert_eq!(files_in_flags(&words("-C link-arg=sect.bin --cfg sect.bin"), &bases).unwrap(), glued, "only option values");

        let via_file = files_in_flags(&words("@flags.txt"), &bases).unwrap();
        assert_eq!(via_file.len(), 2, "the argument file and the file it names: {via_file:?}");
        std::fs::write(dir.join("sect.bin"), b"two").unwrap();
        assert_ne!(files_in_flags(&words("@flags.txt"), &bases).unwrap(), via_file, "named contents are keyed");
        std::fs::write(dir.join("flags.txt"), "-Copt-level=3\n").unwrap();
        assert_eq!(files_in_flags(&words("@flags.txt"), &bases).unwrap().len(), 1);

        assert!(files_in_flags(&words("@missing.txt"), &bases).is_err(), "never keyed around");
        assert!(files_in_flags(&words("-Clink-arg=absent.bin"), &bases).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
