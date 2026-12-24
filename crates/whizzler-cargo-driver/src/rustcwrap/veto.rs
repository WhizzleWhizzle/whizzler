//! LLVM-only markers (§3.9.4): `<veto area>/<sha(tag, rustc ID, backend ID, hashed args)>`,
//! content `<crate>: <reason>`. Without a depot the marker lives in the session's memo
//! directory, so the retry of the same build still learns it.

use std::path::{Path, PathBuf};

use crate::keys::veto_name;

/// Where this unit's marker lives, if anywhere.
pub fn veto_file(area: &Path, rustc_id: &str, engine_id: &str, hashed_args: &[String]) -> PathBuf {
    area.join(veto_name(rustc_id, engine_id, hashed_args).as_str())
}

/// The reason recorded in an existing marker.
pub fn read_veto(file: &Path) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    let line = text.lines().next().unwrap_or_default();
    Some(line.split_once(": ").map_or(line, |(_, why)| why).to_string())
}

/// Writes the marker (never in strict mode; the caller checks). Errors are ignored.
pub fn write_veto(file: &Path, krate: &str, reason: &str) {
    if let Some(dir) = file.parent()
        && whizzler_depot::mint_owner_dirs(dir).is_err()
    {
        return;
    }
    let reason = reason.replace(['\n', '\r', '\t'], " ");
    let _ = whizzler_depot::swap_in_owner_file(file, format!("{krate}: {reason}\n").as_bytes());
}

/// Why a failed plugin compile counts as a backend failure, or `None` for a user error.
pub fn backend_failure(exit: Option<i32>, signalled: bool, stderr: &[u8]) -> Option<&'static str> {
    if signalled {
        return Some("killed by a signal");
    }
    let text = String::from_utf8_lossy(stderr);
    if text.contains("couldn't load codegen backend") {
        return Some("the plugin failed to load");
    }
    if text.contains("internal compiler error") {
        return Some("internal compiler error");
    }
    if exit == Some(101) && text.contains("panicked at") {
        return Some("panicked");
    }
    if text.contains("[wz-fallback:unsupported-intrinsic]") {
        return Some("unsupported LLVM intrinsic");
    }
    let assembler = text.contains("error: unknown directive")
        || text.contains("error: invalid instruction")
        || (text.contains("assembler") && text.contains("error:"));
    if assembler {
        return Some("assembler rejected its output");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn veto_names_follow_rustc_backend_and_args_and_round_trip() {
        let dir = std::env::temp_dir().join(format!("wz-veto-{}", std::process::id()));
        let args = vec!["--crate-name".to_string(), "foo".to_string()];
        let a = veto_file(&dir, "r1", "whizzler:aa", &args);
        assert_ne!(a, veto_file(&dir, "r1", "whizzler:bb", &args), "a new plugin retries whizzler");
        assert_ne!(a, veto_file(&dir, "r1", "whizzler:aa", &["--crate-name".into(), "bar".into()]));
        assert_eq!(read_veto(&a), None);
        write_veto(&a, "foo", "panicked\tbadly");
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "foo: panicked badly\n");
        assert_eq!(read_veto(&a).as_deref(), Some("panicked badly"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_backend_failures_count() {
        assert_eq!(backend_failure(Some(1), false, b"error[E0308]: mismatched types"), None);
        assert_eq!(backend_failure(Some(101), false, b"error: internal compiler error: x"), Some("internal compiler error"));
        assert_eq!(backend_failure(Some(101), false, b"thread 'rustc' panicked at src/x.rs"), Some("panicked"));
        assert_eq!(backend_failure(None, true, b""), Some("killed by a signal"));
        assert_eq!(backend_failure(Some(1), false, b"error: couldn't load codegen backend /x.dylib"), Some("the plugin failed to load"));
    }

    #[test]
    fn unsupported_llvm_intrinsic_requires_opt_in_fallback_marker() {
        assert_eq!(
            backend_failure(
                Some(1),
                false,
                b"error: wz-mir: unsupported LLVM intrinsic `llvm.aarch64.neon.foo` for target `aarch64` (set WHIZZLER_FALLBACK=llvm to retry this crate with LLVM)\n",
            ),
            None,
            "default fail-closed diagnostic must not trigger LLVM fallback",
        );
        assert_eq!(
            backend_failure(
                Some(1),
                false,
                b"error: wz-mir: unsupported LLVM intrinsic `llvm.aarch64.neon.foo` for target `aarch64` [wz-fallback:unsupported-intrinsic]\n",
            ),
            Some("unsupported LLVM intrinsic"),
            "explicit opt-in marker must trigger crate-level LLVM fallback",
        );
    }
}
