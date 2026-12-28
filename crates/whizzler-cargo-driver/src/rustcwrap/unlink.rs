//! Pre-compile unlinking of read-only (`0o444`) or multi-linked (`nlink > 1`) outputs.
//!
//! When Whizzler hard-links immutable `.rlib`/`.rmeta`/`.a` (or frozen-exec) artifacts from
//! `ed1/bare/` into `target/<profile>/deps/` on non-CoW Unix filesystems (`ext4`), a later
//! `rustc` rebuild for the same `-C extra-filename` opens the output with `O_TRUNC`.
//! Unlinking any existing read-only or shared-inode candidate output before invoking `rustc`
//! ensures `rustc` creates a fresh inode—preventing both `EACCES` failures and accidental
//! in-place mutation of depot blobs.

use std::path::Path;

use crate::rustcwrap::invocation::RustcLine;

/// Removes any existing read-only or multi-linked candidate output files for `line` in its
/// `--out-dir` or explicit `-o` path before `rustc` / `whizzlerd` runs. Never follows symlinks.
pub(crate) fn unlink_shared_outputs_before_compile(line: &RustcLine) {
    #[cfg(unix)]
    {
        if let Some(out_file) = line.out_file.as_deref() {
            unlink_if_shared_or_readonly(out_file);
        }
        if let (Some(out_dir), Some(stem)) = (line.out_dir.as_deref(), line.artifact_stem()) {
            let include_bare =
                line.is_setup_script() || whizzler_depot::frozen_exec_leaf(std::ffi::OsStr::new(&stem));
            unlink_shared_candidates(out_dir, &stem, include_bare);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = line;
    }
}

#[cfg(unix)]
fn unlink_if_shared_or_readonly(path: &Path) {
    use std::os::unix::fs::MetadataExt;

    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if !meta.file_type().is_file() {
        return;
    }
    let shared = meta.nlink() > 1;
    let read_only = (meta.mode() & 0o200) == 0;
    if shared || read_only {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(unix)]
fn unlink_shared_candidates(out_dir: &Path, stem: &str, include_bare: bool) {
    let candidates = [
        format!("lib{stem}.rlib"),
        format!("lib{stem}.rmeta"),
        format!("lib{stem}.a"),
        format!("lib{stem}.so"),
        format!("lib{stem}.dylib"),
        format!("{stem}.rlib"),
        format!("{stem}.rmeta"),
        format!("{stem}.a"),
        format!("{stem}.so"),
        format!("{stem}.dylib"),
    ];
    for name in candidates {
        unlink_if_shared_or_readonly(&out_dir.join(name));
    }
    if include_bare {
        unlink_if_shared_or_readonly(&out_dir.join(stem));
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn unlinks_readonly_and_hardlinked_outputs_but_keeps_writable_unshared_and_symlinks() {
        let dir = crate::chores::burrow::scratch_den("rustcwrap-unlink");
        let bare = dir.join("bare-blob");
        std::fs::write(&bare, b"depot bytes").unwrap();
        std::fs::set_permissions(&bare, std::fs::Permissions::from_mode(0o444)).unwrap();

        let out_dir = dir.join("deps");
        std::fs::create_dir_all(&out_dir).unwrap();

        // 1. Hard-linked read-only `.rlib` -> unlinked, bare blob stays intact.
        let rlib = out_dir.join("libdemo-1234.rlib");
        std::fs::hard_link(&bare, &rlib).unwrap();

        // 2. Unshared read-only `.rmeta` -> unlinked.
        let rmeta = out_dir.join("libdemo-1234.rmeta");
        std::fs::write(&rmeta, b"old meta").unwrap();
        std::fs::set_permissions(&rmeta, std::fs::Permissions::from_mode(0o444)).unwrap();

        // 3. Writable unshared `.a` -> preserved.
        let archive = out_dir.join("libdemo-1234.a");
        std::fs::write(&archive, b"writable").unwrap();
        std::fs::set_permissions(&archive, std::fs::Permissions::from_mode(0o644)).unwrap();

        // 4. Symlink -> never unlinked or followed.
        let victim = dir.join("victim.rlib");
        std::fs::write(&victim, b"keep").unwrap();
        let sym = out_dir.join("demo-1234.rlib");
        std::os::unix::fs::symlink(&victim, &sym).unwrap();

        unlink_shared_candidates(&out_dir, "demo-1234", false);

        assert!(!rlib.exists(), "hard-linked 0o444 .rlib must be unlinked");
        assert!(!rmeta.exists(), "read-only 0o444 .rmeta must be unlinked");
        assert_eq!(std::fs::read(&bare).unwrap(), b"depot bytes", "depot blob must stay intact");
        assert!(archive.exists(), "writable unshared .a stays untouched");
        assert!(std::fs::symlink_metadata(&sym).is_ok(), "symlinks are never touched");
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep");

        // 5. Explicit `-o` output and hard-linked `0o555` `build_script_build-<hash>` binary are unlinked.
        let explicit = dir.join("explicit-out.rlib");
        std::fs::hard_link(&bare, &explicit).unwrap();
        let bs = out_dir.join("build_script_build-9999");
        std::fs::write(&bs, b"bs").unwrap();
        std::fs::set_permissions(&bs, std::fs::Permissions::from_mode(0o555)).unwrap();
        let line = RustcLine {
            crate_name: Some("build_script_build".into()),
            codegen: vec![("extra-filename".into(), Some("-9999".into()))],
            out_dir: Some(out_dir.clone()),
            out_file: Some(explicit.clone()),
            ..RustcLine::default()
        };
        unlink_shared_outputs_before_compile(&line);
        assert!(!explicit.exists(), "explicit -o shared output must be unlinked");
        assert!(!bs.exists(), "read-only build_script_build binary must be unlinked");
        assert_eq!(std::fs::read(&bare).unwrap(), b"depot bytes");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
