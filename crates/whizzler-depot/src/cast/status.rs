//! The slow cleanliness check (§11.8.3): `git status` porcelain v2, NUL-separated,
//! normal untracked mode, no rename detection. Also extracts dirty delta paths so
//! fresh/divergent dirty worktrees can seed from their matching `HEAD` ancestor cast.

use std::path::Path;

use super::gitdir::{empty_gitlink, git_output, tracked_entries};

const STATUS_ARGS: [&str; 6] = ["status", "--porcelain=v2", "-z", "--untracked-files=normal", "--no-renames", "--ignore-submodules=none"];

/// Outcome of parsing `git status --porcelain=v2 -z --untracked-files=normal --no-renames`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WorktreeStatus {
    /// No tracked modifications and no untracked files outside `yard_rel`.
    Clean,
    /// Dirty worktree with the exact `/`-separated relative paths that differ from `HEAD`
    /// (excluding paths inside `yard_rel`). `None` if an unparseable/untracked/non-UTF-8
    /// record was seen and exact path-scoped seeding is unsafe.
    Dirty(Option<Vec<String>>),
}

fn path_inside_yard(path: &str, yard_rel: Option<&str>) -> bool {
    let trimmed = path.trim_end_matches('/');
    let Some(yard) = yard_rel else { return false };
    trimmed == yard || trimmed.strip_prefix(yard).is_some_and(|rest| rest.starts_with('/'))
}

/// Extracts the dirty relative paths from `git status --porcelain=v2 -z` output.
pub(crate) fn porcelain_status(output: &[u8], yard_rel: Option<&str>) -> WorktreeStatus {
    let mut dirty = Vec::new();
    let mut unsafe_dirty = false;
    let mut records = output.split(|b| *b == 0).filter(|r| !r.is_empty());
    while let Some(record) = records.next() {
        if record.starts_with(b"# ") {
            continue;
        }
        if let Some(rest) = record.strip_prefix(b"2 ") {
            // Rename/copy record carries two paths: new path in this record (after 9 space-separated fields),
            // and original path in the next NUL-delimited record.
            let orig = records.next();
            if let Some(new_path) = nth_space_tail(rest, 8).and_then(|b| std::str::from_utf8(b).ok()) {
                dirty.push(new_path.to_string());
            } else {
                unsafe_dirty = true;
            }
            if let Some(old_path) = orig.and_then(|b| std::str::from_utf8(b).ok()) {
                dirty.push(old_path.to_string());
            } else {
                unsafe_dirty = true;
            }
            continue;
        }
        if let Some(rest) = record.strip_prefix(b"1 ") {
            // Ordinary changed entry: `1 <XY> <sub> <mH> <mI> <mW> <hH> <hI> <path>` (7 spaces before path).
            // A changed gitlink cannot be represented by an ordinary dirty file seed.
            if rest.split(|&b| b == b' ').skip(2).take(3).any(|mode| mode == b"160000") {
                return WorktreeStatus::Dirty(None);
            }
            if let Some(path) = nth_space_tail(rest, 7).and_then(|b| std::str::from_utf8(b).ok()) {
                dirty.push(path.to_string());
            } else {
                unsafe_dirty = true;
            }
            continue;
        }
        if let Some(rest) = record.strip_prefix(b"u ") {
            // Unmerged entry: `u <XY> <sub> <m1> <m2> <m3> <mW> <h1> <h2> <h3> <path>` (9 spaces before path).
            if let Some(path) = nth_space_tail(rest, 9).and_then(|b| std::str::from_utf8(b).ok()) {
                dirty.push(path.to_string());
            } else {
                unsafe_dirty = true;
            }
            continue;
        }
        if let Some(path) = record.strip_prefix(b"? ") {
            let Ok(path) = std::str::from_utf8(path) else {
                unsafe_dirty = true;
                continue;
            };
            if !path_inside_yard(path, yard_rel) {
                dirty.push(path.trim_end_matches('/').to_string());
            }
            continue;
        }
        // Any other record (e.g. `! ` ignored or unknown format) marks dirty conservatively.
        unsafe_dirty = true;
    }
    if unsafe_dirty {
        WorktreeStatus::Dirty(None)
    } else if dirty.is_empty() {
        WorktreeStatus::Clean
    } else {
        dirty.sort();
        dirty.dedup();
        WorktreeStatus::Dirty(Some(dirty))
    }
}

/// Returns the slice immediately following the `n`-th ASCII space in `bytes`.
fn nth_space_tail(bytes: &[u8], n: usize) -> Option<&[u8]> {
    let mut spaces = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b' ' {
            spaces += 1;
            if spaces == n {
                return Some(&bytes[idx + 1..]);
            }
        }
    }
    None
}

/// Clean only when every entry is an untracked path equal to or inside `yard_rel`
/// (the target directory relative to the work-tree root, `/`-separated; `None`
/// when the target directory is outside the work tree).
#[cfg(test)]
pub(crate) fn porcelain_clean(output: &[u8], yard_rel: Option<&str>) -> bool {
    porcelain_status(output, yard_rel) == WorktreeStatus::Clean
}

/// Runs `git status` in the work tree, returning `Clean`, `Dirty(Some(paths))`,
/// `Dirty(None)`, or `None` when `git` fails.
pub(crate) fn tree_status(checkout_top: &Path, yard: &Path) -> Option<WorktreeStatus> {
    let out = git_output(checkout_top, &STATUS_ARGS)?;
    // Git can report a populated submodule as clean. Match the fast index
    // check even when the submodule is at the expected commit.
    if tracked_entries(checkout_top)?.iter().any(|(path, gitlink)| *gitlink && !empty_gitlink(&checkout_top.join(path))) {
        return Some(WorktreeStatus::Dirty(None));
    }
    let yard_rel = yard.strip_prefix(checkout_top).ok().map(|r| r.to_string_lossy().replace('\\', "/"));
    let yard_rel = yard_rel.filter(|r| !r.is_empty());
    Some(porcelain_status(&out, yard_rel.as_deref()))
}

/// Runs `git status` in the work tree. `None` when `git` fails.
pub(crate) fn tree_is_clean(checkout_top: &Path, yard: &Path) -> Option<bool> {
    tree_status(checkout_top, yard).map(|s| s == WorktreeStatus::Clean)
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

    #[test]
    fn git_status_extracts_dirty_delta_paths() {
        assert_eq!(
            porcelain_status(
                b"1 .M N... 100644 100644 100644 abc def src/main.rs\0? target/\0? src/new.rs\0",
                Some("target")
            ),
            WorktreeStatus::Dirty(Some(vec!["src/main.rs".to_string(), "src/new.rs".to_string()]))
        );
        assert_eq!(
            porcelain_status(b"2 R. N... 100644 100644 100644 abc def R100 src/b.rs\0src/a.rs\0", Some("target")),
            WorktreeStatus::Dirty(Some(vec!["src/a.rs".to_string(), "src/b.rs".to_string()]))
        );
        assert_eq!(porcelain_status(b"! ignored\0", Some("target")), WorktreeStatus::Dirty(None));
    }
}
