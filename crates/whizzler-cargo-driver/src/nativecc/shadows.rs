//! SDK sealing checks for headers, existing search directories, and nonexistent
//! search directories (`ladder.missing`), plus directory-entry digest helpers for
//! collapsing hot-directory absent shadow marks into a single `dir:<blake3>` record.

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use crate::nativecc::keying::yard_of_out_dir;

/// Record value prefix: the directory must exist as a non-symlink searchable directory
/// whose sorted child entry names hash to the trailing BLAKE3 hex digest.
pub(crate) const DIR_ENTRIES_PREFIX: &str = "dir:";
/// Minimum absent shadow candidates in one real directory before collapsing them into a
/// single `dir:<blake3>` directory-entry digest record.
pub(super) const DIR_COLLAPSE_THRESHOLD: usize = 4;

/// True when a directory entry name looks like a compiled/intermediate build artifact
/// created concurrently during parallel C/C++ builds (`.o`, `.d`, `.sym`, `.a`, etc.).
/// Directories holding such files must not collapse absent shadows into `dir:<blake3>`,
/// because parallel `make -j` / `cmake` writes change the directory listing nondeterministically.
pub(super) fn is_volatile_artifact_name(raw: &[u8]) -> bool {
    const EXTS: &[&[u8]] = &[
        b".o", b".obj", b".d", b".lo", b".la", b".a", b".so", b".dylib", b".dll", b".sym",
        b".tmp", b".pch", b".gch",
    ];
    EXTS.iter().any(|ext| {
        raw.len() > ext.len()
            && raw[raw.len() - ext.len()..].eq_ignore_ascii_case(ext)
    })
}

/// Active build-output directories that must never collapse absent shadows into
/// `dir:<blake3>` (falling back to sound per-leaf `ABSENT` records instead).
#[derive(Clone, Debug, Default)]
pub(super) struct VolatileBuildDirs {
    /// Subtrees whose entire contents are build outputs (`OUT_DIR` and Cargo's target yard).
    roots: Vec<PathBuf>,
    /// Specific directories receiving outputs for this compile (`-o` and `-MF` parents).
    exact_dirs: Vec<PathBuf>,
}

fn push_unique_path(list: &mut Vec<PathBuf>, p: PathBuf) {
    if !list.iter().any(|existing| existing == &p) {
        list.push(p);
    }
}

fn push_lexical_and_canon(list: &mut Vec<PathBuf>, p: &Path) {
    if let Some(lex) = lexically_normalize_abs(p) {
        push_unique_path(list, lex);
    } else if !p.as_os_str().is_empty() {
        push_unique_path(list, p.to_path_buf());
    }
    if let Ok(canon) = std::fs::canonicalize(p) {
        push_unique_path(list, canon);
    }
}

impl VolatileBuildDirs {
    pub(super) fn from_compile(
        cwd: &Path,
        out_dir: Option<&Path>,
        object: &str,
        depfile: Option<&str>,
    ) -> Self {
        let mut this = Self::default();
        if let Some(out_path) = out_dir.filter(|p| !p.as_os_str().is_empty()) {
            push_lexical_and_canon(&mut this.roots, out_path);
            if let Some(yard) = yard_of_out_dir(out_path) {
                push_lexical_and_canon(&mut this.roots, &yard);
            }
        }
        let obj_full = cwd.join(object);
        if let Some(parent) = obj_full.parent().filter(|p| !p.as_os_str().is_empty()) {
            push_lexical_and_canon(&mut this.exact_dirs, parent);
        }
        if let Some(mf) = depfile {
            let dep_full = cwd.join(mf);
            if let Some(parent) = dep_full.parent().filter(|p| !p.as_os_str().is_empty()) {
                push_lexical_and_canon(&mut this.exact_dirs, parent);
            }
        }
        this
    }

    pub(super) fn is_volatile(&self, dir: &Path, canon_dir: &Path) -> bool {
        if self.roots.is_empty() && self.exact_dirs.is_empty() {
            return false;
        }
        let lex = lexically_normalize_abs(dir);
        let matches_root = |p: &Path| self.roots.iter().any(|r| p.starts_with(r));
        let matches_exact = |p: &Path| self.exact_dirs.iter().any(|d| d == p);
        matches_root(dir)
            || matches_root(canon_dir)
            || matches_exact(dir)
            || matches_exact(canon_dir)
            || lex.as_deref().is_some_and(|l| matches_root(l) || matches_exact(l))
    }
}

/// Computes the canonical BLAKE3 hex digest of a directory's child entry names.
/// Length-prefixed so entry boundaries are unambiguous even for unusual filenames.
pub(super) fn hash_dir_entry_names(names: &mut [Vec<u8>]) -> String {
    names.sort_unstable();
    let cap = 18 + names.iter().map(|n| 4 + n.len()).sum::<usize>();
    let mut buf = Vec::with_capacity(cap);
    buf.extend_from_slice(b"wz-dir-entries/v1\0");
    for name in names.iter() {
        let len = u32::try_from(name.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(name);
    }
    wz_runtime::hash::blake3_hex(&buf)
}

/// Returns the sorted child-entry-name BLAKE3 digest of `dir` when `dir` is a real
/// (non-symlink), searchable (`+x`), readable directory. Returns `None` on any error,
/// symlink, non-directory, or unreadable entry so cache validation fails closed.
pub(crate) fn dir_entries_digest(dir: &Path) -> Option<String> {
    let meta = std::fs::symlink_metadata(dir).ok()?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return None;
    }
    // `read_dir` only needs `r` permission; checking `dir/.` proves `+x` searchability.
    std::fs::symlink_metadata(dir.join(".")).ok()?;
    let rd = std::fs::read_dir(dir).ok()?;
    let mut names = Vec::new();
    for entry in rd {
        let entry = entry.ok()?;
        names.push(entry.file_name().as_encoded_bytes().to_vec());
    }
    Some(hash_dir_entry_names(&mut names))
}

/// Extracts the clean parent directory mark for a direct single-component shadow leaf path
/// (no trailing slash, no `..`, final component is a normal filename). Returns `None` for
/// unusual spellings so the caller falls back to a per-file `ABSENT` record.
pub(super) fn dir_mark_for_shadow_leaf(spot: &str) -> Option<String> {
    if spot.is_empty() || spot.ends_with('/') {
        return None;
    }
    let path = Path::new(spot);
    let mut last_normal = false;
    for comp in path.components() {
        match comp {
            Component::ParentDir => return None,
            Component::Normal(_) => last_normal = true,
            _ => last_normal = false,
        }
    }
    if !last_normal {
        return None;
    }
    let parent = path.parent()?;
    if parent.as_os_str().is_empty() {
        return Some(".".to_string());
    }
    parent.to_str().map(str::to_string)
}

/// Lexically normalizes an absolute path (resolving `.` and `..` without following symlinks).
/// Returns `None` if `path` is not absolute or if `..` would traverse above the root.
pub(super) fn lexically_normalize_abs(path: &Path) -> Option<PathBuf> {
    if !path.is_absolute() {
        return None;
    }
    let mut normalized = PathBuf::new();
    let mut depth = 0usize;
    for comp in path.components() {
        match comp {
            Component::RootDir => normalized.push(comp.as_os_str()),
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if depth == 0 {
                    return None;
                }
                normalized.pop();
                depth -= 1;
            }
            Component::Normal(part) => {
                normalized.push(part);
                depth += 1;
            }
        }
    }
    Some(normalized)
}

pub(super) fn path_strictly_inside(path: &Path, sdk_roots: &[PathBuf]) -> bool {
    sdk_roots.iter().any(|root| path.starts_with(root) && path != root)
}

pub(super) fn path_inside_or_eq(path: &Path, sdk_roots: &[PathBuf]) -> bool {
    sdk_roots.iter().any(|root| path.starts_with(root))
}

/// True when `dir` is an immutable sealed SDK/builtin directory (both lexically and
/// canonically inside or equal to `sdk_roots`), reusing `sealed_parent_cache`.
pub(super) fn is_sealed_dir_cached(
    dir: &Path,
    sdk_roots: &[PathBuf],
    sealed_parent_cache: &mut HashMap<PathBuf, bool>,
) -> bool {
    if sdk_roots.is_empty() {
        return false;
    }
    let Some(lexical) = lexically_normalize_abs(dir) else {
        return false;
    };
    if !path_inside_or_eq(&lexical, sdk_roots) {
        return false;
    }
    if dir.components().any(|c| matches!(c, Component::ParentDir)) {
        return std::fs::canonicalize(dir)
            .is_ok_and(|c| path_inside_or_eq(&c, sdk_roots) && std::fs::metadata(&c).is_ok_and(|m| m.is_dir()));
    }
    if let Some(&cached) = sealed_parent_cache.get(&lexical) {
        return cached;
    }
    let sealed = std::fs::canonicalize(&lexical)
        .is_ok_and(|c| path_inside_or_eq(&c, sdk_roots) && std::fs::metadata(&c).is_ok_and(|m| m.is_dir()));
    sealed_parent_cache.insert(lexical, sealed);
    sealed
}

/// True when a nonexistent directory `dir` (e.g. from `ladder.missing`) lies lexically
/// inside an immutable SDK/builtin root AND every existing component from the nearest
/// existing ancestor up to `sdk_roots` is canonically inside `sdk_roots`, so no live
/// symlink, dangling symlink, or `..` traversal can escape `sdk_roots`.
pub(super) fn is_sealed_missing_dir(
    dir: &Path,
    sdk_roots: &[PathBuf],
    sealed_parent_cache: &mut HashMap<PathBuf, bool>,
) -> bool {
    if sdk_roots.is_empty() || !dir.is_absolute() {
        return false;
    }
    let Some(lexical) = lexically_normalize_abs(dir) else {
        return false;
    };
    if !path_inside_or_eq(&lexical, sdk_roots) {
        return false;
    }
    // When `dir` contains `..`, walk components in order so symlinks before `..` cannot
    // escape `sdk_roots` and `..` cannot traverse through an unsealed or missing dir.
    let target = if dir.components().any(|c| matches!(c, Component::ParentDir)) {
        let mut cur = PathBuf::new();
        let mut saw_missing = false;
        for comp in dir.components() {
            match comp {
                Component::RootDir => cur.push(comp.as_os_str()),
                Component::Prefix(prefix) => cur.push(prefix.as_os_str()),
                Component::CurDir => {}
                Component::ParentDir => {
                    if saw_missing
                        || !is_sealed_dir_cached(&cur, sdk_roots, sealed_parent_cache)
                        || !std::fs::metadata(&cur).is_ok_and(|m| m.is_dir())
                    {
                        return false;
                    }
                    let Ok(canon) = std::fs::canonicalize(&cur) else {
                        return false;
                    };
                    cur = canon;
                    if !cur.pop() || !path_inside_or_eq(&cur, sdk_roots) {
                        return false;
                    }
                }
                Component::Normal(part) => {
                    cur.push(part);
                    let inside = path_inside_or_eq(&cur, sdk_roots);
                    if !inside && !sdk_roots.iter().any(|r| r.starts_with(&cur)) {
                        return false;
                    }
                    if !saw_missing {
                        match std::fs::symlink_metadata(&cur) {
                            Ok(meta) => {
                                if meta.file_type().is_symlink() {
                                    let Ok(canon) = std::fs::canonicalize(&cur) else {
                                        return false;
                                    };
                                    if inside {
                                        if !path_inside_or_eq(&canon, sdk_roots) {
                                            return false;
                                        }
                                    } else if !sdk_roots.iter().any(|r| r.starts_with(&canon)) {
                                        return false;
                                    }
                                    cur = canon;
                                }
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                                saw_missing = true;
                            }
                            Err(_) => return false,
                        }
                    }
                }
            }
        }
        if !path_inside_or_eq(&cur, sdk_roots) {
            return false;
        }
        cur
    } else {
        lexical
    };

    // Find the nearest existing ancestor using `symlink_metadata` (never `exists()`, which
    // would skip over a dangling symlink inside `sdk_roots`).
    let mut anc = target.as_path();
    loop {
        if !path_inside_or_eq(anc, sdk_roots) {
            return false;
        }
        match std::fs::symlink_metadata(anc) {
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let Some(parent) = anc.parent() else {
                    return false;
                };
                anc = parent;
            }
            Err(_) => return false,
        }
    }

    // Nearest existing ancestor must resolve to an actual directory.
    if !std::fs::metadata(anc).is_ok_and(|m| m.is_dir()) {
        return false;
    }

    // Check every existing ancestor inside `sdk_roots` so a bounce symlink
    // (`sdk/out -> project`, `project/back -> sdk/real`) cannot slip through.
    let mut check = anc;
    while path_inside_or_eq(check, sdk_roots) {
        if !is_sealed_dir_cached(check, sdk_roots, sealed_parent_cache) {
            return false;
        }
        let Some(parent) = check.parent() else {
            break;
        };
        check = parent;
    }
    true
}

/// True when `path` lies strictly inside one of the compiler's immutable SDK or builtin
/// toolchain include roots both lexically (so user symlinks reached via `..` cannot be
/// falsely sealed) and after canonicalization (so symlinks inside a sealed root cannot
/// escape it). Normal project headers fail on the lexical check with 0 syscalls; non-symlink
/// sealed headers reuse `sealed_parent_cache` to avoid repeated `canonicalize()` calls.
pub(super) fn is_sealed_header_cached(
    path: &Path,
    sdk_roots: &[PathBuf],
    sealed_parent_cache: &mut HashMap<PathBuf, bool>,
) -> bool {
    if sdk_roots.is_empty() {
        return false;
    }
    let Some(lexical) = lexically_normalize_abs(path) else {
        return false;
    };
    if !path_strictly_inside(&lexical, sdk_roots) {
        return false;
    }
    let raw_bytes = path.as_os_str().as_encoded_bytes();
    let simple_non_dotdot = !raw_bytes.ends_with(b"/")
        && !raw_bytes.ends_with(b"/.")
        && !path.components().any(|c| matches!(c, Component::ParentDir));
    if simple_non_dotdot {
        let Ok(meta) = std::fs::symlink_metadata(path) else {
            return false;
        };
        if !meta.file_type().is_symlink() {
            let Some(parent) = lexical.parent() else {
                return false;
            };
            if let Some(&cached) = sealed_parent_cache.get(parent) {
                return cached;
            }
            let parent_sealed = std::fs::canonicalize(parent).is_ok_and(|c| path_inside_or_eq(&c, sdk_roots));
            sealed_parent_cache.insert(parent.to_path_buf(), parent_sealed);
            return parent_sealed;
        }
    }
    std::fs::canonicalize(path).is_ok_and(|canon| path_strictly_inside(&canon, sdk_roots))
}

#[cfg(test)]
fn is_sealed_header(path: &Path, sdk_roots: &[PathBuf]) -> bool {
    is_sealed_header_cached(path, sdk_roots, &mut HashMap::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let tmp = std::env::temp_dir().canonicalize().expect("canonical temp dir");
        let dir = tmp.join(format!("wz-cc-shadows-{}-{tag}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clear scratch dir");
        }
        std::fs::create_dir(&dir).expect("scratch dir");
        dir
    }

    #[test]
    fn nativecc_sealed_header_check_seals_builtin_include_and_tracks_user_headers() {
        let dir = scratch_dir("sealed-check");
        let builtin_inc = dir.join("toolchain/lib/clang/17/include");
        let sibling_inc = dir.join("toolchain/lib/clang/17/include_user");
        let user_inc = dir.join("inc");
        for d in [&builtin_inc, &sibling_inc, &user_inc] {
            std::fs::create_dir_all(d).unwrap();
        }
        let stddef = builtin_inc.join("stddef.h");
        let nested = builtin_inc.join("sub/arm_neon.h");
        let sibling = sibling_inc.join("foo.h");
        let user_hdr = user_inc.join("user.h");
        std::fs::create_dir_all(nested.parent().unwrap()).unwrap();
        std::fs::write(&stddef, b"typedef unsigned long size_t;\n").unwrap();
        std::fs::write(&nested, b"/* neon */\n").unwrap();
        std::fs::write(&sibling, b"int s;\n").unwrap();
        std::fs::write(&user_hdr, b"int u;\n").unwrap();

        let sdk_roots = vec![builtin_inc.clone()];
        assert!(is_sealed_header(&stddef, &sdk_roots));
        assert!(is_sealed_header(&nested, &sdk_roots));
        assert!(is_sealed_header(&builtin_inc.join("../include/stddef.h"), &sdk_roots));
        assert!(!is_sealed_header(&builtin_inc, &sdk_roots), "root directory itself is not a sealed header");
        assert!(!is_sealed_header(Path::new("inc/user.h"), &sdk_roots), "relative path is never sealed");
        assert!(!is_sealed_header(&user_hdr, &sdk_roots));
        assert!(!is_sealed_header(&sibling, &sdk_roots));
        assert!(!is_sealed_header(&builtin_inc.join("../../../../inc/user.h"), &sdk_roots));

        // (a) A user-controlled symlink pointing to a sealed header (including when reached via `..`)
        // must NOT be treated as sealed.
        let src_dir = dir.join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        let user_link = user_inc.join("my_stddef.h");
        std::os::unix::fs::symlink(&stddef, &user_link).unwrap();
        assert!(!is_sealed_header(&user_link, &sdk_roots));
        assert!(!is_sealed_header(&src_dir.join("../inc/my_stddef.h"), &sdk_roots));

        // (b) A symlink inside a sealed root pointing outside `sdk_roots` must NOT be treated as sealed.
        let escape_link = builtin_inc.join("escape.h");
        std::os::unix::fs::symlink(&user_hdr, &escape_link).unwrap();
        assert!(!is_sealed_header(&escape_link, &sdk_roots));

        // A symlink inside a sealed root pointing to another header inside `sdk_roots` stays sealed.
        let internal_link = builtin_inc.join("stddef_alias.h");
        std::os::unix::fs::symlink(&stddef, &internal_link).unwrap();
        assert!(is_sealed_header(&internal_link, &sdk_roots));

        // Parent-dir cache hits on non-symlink siblings, rejects symlinked parent escape,
        // and rejects `..` traversal through a symlinked directory inside `sdk_roots`.
        let sub_dir = builtin_inc.join("sub");
        let sibling_in_sub = sub_dir.join("arm_acle.h");
        std::fs::write(&sibling_in_sub, b"/* acle */\n").unwrap();
        let escape_dir_link = builtin_inc.join("escape_dir");
        std::os::unix::fs::symlink(&user_inc, &escape_dir_link).unwrap();
        let mut parent_cache = HashMap::new();
        assert!(is_sealed_header_cached(&nested, &sdk_roots, &mut parent_cache));
        assert_eq!(parent_cache.get(&sub_dir), Some(&true));
        assert!(is_sealed_header_cached(&sibling_in_sub, &sdk_roots, &mut parent_cache));
        assert!(!is_sealed_header_cached(&escape_dir_link.join("user.h"), &sdk_roots, &mut parent_cache));
        assert_eq!(parent_cache.get(&escape_dir_link), Some(&false));
        assert!(!is_sealed_header_cached(&escape_dir_link.join("../inc/user.h"), &sdk_roots, &mut parent_cache));
        assert!(!is_sealed_header_cached(&escape_link, &sdk_roots, &mut parent_cache));
        assert!(is_sealed_header_cached(&internal_link, &sdk_roots, &mut parent_cache));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_sealed_missing_dir_seals_sdk_subpaths_and_rejects_escapes() {
        let dir = scratch_dir("sealed-missing");
        let sdk = dir.join("MacOSX.sdk");
        let sdk_usr = sdk.join("usr");
        let sdk_real = sdk.join("real_sub");
        let project = dir.join("project");
        let sibling_sdk = dir.join("MacOSX.sdk_extra");
        for d in [&sdk_usr, &sdk_real, &project, &sibling_sdk] {
            std::fs::create_dir_all(d).unwrap();
        }
        let sdk_roots = vec![sdk.clone()];
        let mut cache = HashMap::new();

        // Missing subdirs lexically inside `sdk_roots` with sealed existing ancestors are sealed.
        assert!(is_sealed_missing_dir(&sdk.join("usr/local/include"), &sdk_roots, &mut cache));
        assert!(is_sealed_missing_dir(&sdk.join("Library/Frameworks"), &sdk_roots, &mut cache));
        assert!(is_sealed_missing_dir(&sdk.join("usr/../Library/Frameworks"), &sdk_roots, &mut cache));

        // Relative paths, project dirs, and sibling prefixes are never sealed.
        assert!(!is_sealed_missing_dir(Path::new("project/missing"), &sdk_roots, &mut cache));
        assert!(!is_sealed_missing_dir(&project.join("missing"), &sdk_roots, &mut cache));
        assert!(!is_sealed_missing_dir(&sibling_sdk.join("usr/local/include"), &sdk_roots, &mut cache));

        // Missing dir under a symlink escaping `sdk_roots` must NOT be sealed.
        let escape_link = sdk.join("escape_link");
        std::os::unix::fs::symlink(&project, &escape_link).unwrap();
        assert!(!is_sealed_missing_dir(&escape_link.join("missing"), &sdk_roots, &mut cache));
        assert!(!is_sealed_missing_dir(&escape_link.join("deep/missing"), &sdk_roots, &mut cache));

        // Missing dir under a dangling symlink inside `sdk_roots` must NOT be sealed.
        let dangling_link = sdk.join("dangling_link");
        std::os::unix::fs::symlink(project.join("future_dir"), &dangling_link).unwrap();
        assert!(!is_sealed_missing_dir(&dangling_link.join("missing"), &sdk_roots, &mut cache));

        // Double-bounce symlink (`sdk/escape_link -> project`, `project/back -> sdk/real_sub`)
        // must NOT be sealed because an intermediate component escapes `sdk_roots`.
        let back_link = project.join("back");
        std::os::unix::fs::symlink(&sdk_real, &back_link).unwrap();
        assert!(!is_sealed_missing_dir(&escape_link.join("back/missing"), &sdk_roots, &mut cache));

        // `..` through an unsealed project dir or through a missing dir must NOT be sealed.
        assert!(!is_sealed_missing_dir(&project.join("../MacOSX.sdk/usr/local/include"), &sdk_roots, &mut cache));
        assert!(!is_sealed_missing_dir(&sdk.join("nonexistent/../usr/local/include"), &sdk_roots, &mut cache));

        // Regression #1: user-controlled symlink outside `sdk_roots` pointing into `sdk/usr`
        // followed by `..` must NOT be sealed.
        let user_link = dir.join("user_link");
        std::os::unix::fs::symlink(&sdk_usr, &user_link).unwrap();
        assert!(!is_sealed_missing_dir(&user_link.join("../MacOSX.sdk/usr/local/include"), &sdk_roots, &mut cache));

        // Regression #2: `..` popping above `sdk_root` into its unsealed parent must NOT be sealed.
        assert!(!is_sealed_missing_dir(&sdk.join("../MacOSX.sdk/usr/local/include"), &sdk_roots, &mut cache));

        // Missing dir under a regular file inside `sdk_roots` is not sealed, including via `..`
        // (Regression #3: `plain_file/..` is ENOTDIR and must never be treated as a sealed dir).
        let reg_file = sdk.join("plain_file");
        std::fs::write(&reg_file, b"not a dir").unwrap();
        assert!(!is_sealed_dir_cached(&reg_file, &sdk_roots, &mut cache));
        assert!(!is_sealed_missing_dir(&reg_file.join("missing"), &sdk_roots, &mut cache));
        assert!(!is_sealed_missing_dir(&reg_file.join("../usr/local/include"), &sdk_roots, &mut cache));

        // Missing dir when the SDK root itself does not exist is not sealed.
        let missing_sdk = vec![dir.join("DoesNotExist.sdk")];
        assert!(!is_sealed_missing_dir(&dir.join("DoesNotExist.sdk/usr/include"), &missing_sdk, &mut cache));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_entries_digest_tracks_add_remove_symlink_and_preserves_in_place_edits() {
        let dir = scratch_dir("dir-digest");
        let inc = dir.join("inc");
        std::fs::create_dir_all(&inc).unwrap();
        let hdr = inc.join("existing.h");
        std::fs::write(&hdr, b"#define A 1\n").unwrap();

        let d0 = dir_entries_digest(&inc).expect("real dir produces digest");
        assert_eq!(dir_entries_digest(&inc).as_deref(), Some(d0.as_str()));

        // Editing an existing file in place leaves directory entry names unchanged.
        std::fs::write(&hdr, b"#define A 2\n#define B 3\n").unwrap();
        assert_eq!(dir_entries_digest(&inc).as_deref(), Some(d0.as_str()));

        // Adding a new file (e.g. a newly created shadowing header) invalidates the digest.
        let shadow = inc.join("stdio.h");
        std::fs::write(&shadow, b"/* shadow */\n").unwrap();
        let d1 = dir_entries_digest(&inc).expect("digest after add");
        assert_ne!(d1, d0);

        // Removing the added file restores the exact original digest.
        std::fs::remove_file(&shadow).unwrap();
        assert_eq!(dir_entries_digest(&inc).as_deref(), Some(d0.as_str()));

        // A dangling symlink inside `inc` still changes the entry list digest.
        let dangling = inc.join("dangling.h");
        std::os::unix::fs::symlink(dir.join("nonexistent.h"), &dangling).unwrap();
        let d2 = dir_entries_digest(&inc).expect("digest with dangling entry");
        assert_ne!(d2, d0);
        std::fs::remove_file(&dangling).unwrap();

        // A symlink to a directory fails closed (`None`).
        let link = dir.join("inc_link");
        std::os::unix::fs::symlink(&inc, &link).unwrap();
        assert_eq!(dir_entries_digest(&link), None);

        // A regular file or missing path fails closed (`None`).
        assert_eq!(dir_entries_digest(&hdr), None);
        assert_eq!(dir_entries_digest(&dir.join("missing")), None);

        // `records_hold` honors `dir:<digest>` records and invalidates when a new header appears.
        let masks = crate::nativecc::keying::PathMasks::new(&dir, None, None);
        let records = vec![("inc".to_string(), format!("{DIR_ENTRIES_PREFIX}{d0}"))];
        assert!(crate::nativecc::workbench::records_hold(&records, &masks, &dir));
        std::fs::write(inc.join("Availability.h"), b"/* hijack */\n").unwrap();
        assert!(!crate::nativecc::workbench::records_hold(&records, &masks, &dir));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_mark_for_shadow_leaf_handles_clean_and_rejects_unusual_paths() {
        assert_eq!(dir_mark_for_shadow_leaf("foo.h").as_deref(), Some("."));
        assert_eq!(dir_mark_for_shadow_leaf("./Availability.h").as_deref(), Some("."));
        assert_eq!(dir_mark_for_shadow_leaf("libgit2/src/util/stdio.h").as_deref(), Some("libgit2/src/util"));
        assert_eq!(dir_mark_for_shadow_leaf("/opt/inc/stdio.h").as_deref(), Some("/opt/inc"));
        assert_eq!(dir_mark_for_shadow_leaf(""), None);
        assert_eq!(dir_mark_for_shadow_leaf("inc/"), None);
        assert_eq!(dir_mark_for_shadow_leaf("inc/../foo.h"), None);
        assert_eq!(dir_mark_for_shadow_leaf("../foo.h"), None);
        assert_eq!(dir_mark_for_shadow_leaf("."), None);
        assert_eq!(dir_mark_for_shadow_leaf("/"), None);
    }

    #[test]
    fn volatile_build_dirs_and_artifact_names_exclude_active_output_dirs_from_collapse() {
        assert!(is_volatile_artifact_name(b"jemalloc.o"));
        assert!(is_volatile_artifact_name(b"jemalloc.pic.o"));
        assert!(is_volatile_artifact_name(b"jemalloc.sym.o"));
        assert!(is_volatile_artifact_name(b"jemalloc.d"));
        assert!(is_volatile_artifact_name(b"jemalloc.sym"));
        assert!(is_volatile_artifact_name(b"libfoo.a"));
        assert!(is_volatile_artifact_name(b"FOO.OBJ"));
        assert!(!is_volatile_artifact_name(b".o"));
        assert!(!is_volatile_artifact_name(b"stdio.h"));
        assert!(!is_volatile_artifact_name(b"arena.c"));
        assert!(!is_volatile_artifact_name(b"README.md"));

        let dir = scratch_dir("volatile-dirs");
        let target = dir.join("target");
        let out_dir = target.join("debug/build/jemalloc-sys/abc123/out");
        let build_src = out_dir.join("build/src");
        let static_inc = dir.join("registry/jemalloc-sys/include");
        let obj_dir = dir.join("standalone_obj");
        for d in [&build_src, &static_inc, &obj_dir] {
            std::fs::create_dir_all(d).unwrap();
        }

        let v = VolatileBuildDirs::from_compile(
            &out_dir.join("build"),
            Some(&out_dir),
            "src/arena.o",
            Some("src/arena.d"),
        );
        assert!(v.is_volatile(&build_src, &build_src));
        assert!(v.is_volatile(&out_dir.join("build"), &out_dir.join("build")));
        assert!(v.is_volatile(&target, &target));
        assert!(!v.is_volatile(&static_inc, &static_inc));

        // Standalone (no OUT_DIR): `-o` and `-MF` parents are volatile, static include dir is not.
        let standalone = VolatileBuildDirs::from_compile(&dir, None, "standalone_obj/foo.o", None);
        assert!(standalone.is_volatile(&obj_dir, &obj_dir));
        assert!(!standalone.is_volatile(&static_inc, &static_inc));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
