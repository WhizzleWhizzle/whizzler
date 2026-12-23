//! The slow cleanliness check (§11.8.3): `git status` porcelain v2, NUL-separated,
//! normal untracked mode, no rename detection.

use std::path::Path;

use super::gitdir::git_output;

const STATUS_ARGS: [&str; 5] = ["status", "--porcelain=v2", "-z", "--untracked-files=normal", "--no-renames"];

/// Clean only when every entry is an untracked path equal to or inside `yard_rel`
/// (the target directory relative to the work-tree root, `/`-separated; `None`
/// when the target directory is outside the work tree).
pub(crate) fn porcelain_clean(output: &[u8], yard_rel: Option<&str>) -> bool {
    let mut records = output.split(|b| *b == 0).filter(|r| !r.is_empty());
    while let Some(record) = records.next() {
        if record.starts_with(b"# ") {
            continue;
        }
        if record.starts_with(b"2 ") {
            // A rename record carries a second path; it is never clean anyway.
            let _ = records.next();
            return false;
        }
        let Some(path) = record.strip_prefix(b"? ") else { return false };
        let Ok(path) = std::str::from_utf8(path) else { return false };
        let path = path.trim_end_matches('/');
        let Some(yard) = yard_rel else { return false };
        let inside = path == yard || path.strip_prefix(yard).is_some_and(|rest| rest.starts_with('/'));
        if !inside {
            return false;
        }
    }
    true
}

/// Runs `git status` in the work tree. `None` when `git` fails.
pub(crate) fn tree_is_clean(checkout_top: &Path, yard: &Path) -> Option<bool> {
    let out = git_output(checkout_top, &STATUS_ARGS)?;
    let yard_rel = yard.strip_prefix(checkout_top).ok().map(|r| r.to_string_lossy().replace('\\', "/"));
    let yard_rel = yard_rel.filter(|r| !r.is_empty());
    Some(porcelain_clean(&out, yard_rel.as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn git_status_parsing() {
        assert!(porcelain_clean(b"", Some("target")));
        assert!(porcelain_clean(b"? target/\0", Some("target")));
        assert!(porcelain_clean(b"? target/debug/app\0? target\0", Some("target")));
        assert!(porcelain_clean(b"# branch.oid abc\0? target/\0", Some("target")));
        assert!(!porcelain_clean(b"? targets/\0", Some("target")));
        assert!(!porcelain_clean(b"? new.rs\0", Some("target")));
        assert!(!porcelain_clean(b"? target/\0", None));
        assert!(!porcelain_clean(b"1 .M N... 100644 100644 100644 abc abc src/lib.rs\0", Some("target")));
        assert!(!porcelain_clean(b"u UU N... 1 2 3 4 a b c f\0", Some("target")));
        assert!(!porcelain_clean(b"2 R. N... 1 2 3 a b R100 new\0old\0", Some("target")));
        assert!(!porcelain_clean(b"! ignored\0", Some("target")));
        assert!(porcelain_clean(b"? out/x/y\0", Some("out/x")));
        assert!(!porcelain_clean(b"? out/\0", Some("out/x")));
    }
}
