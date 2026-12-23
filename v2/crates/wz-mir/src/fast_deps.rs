//! Guarded `fast_deps` provider bypass (spec 04 §6.5) — **deliberately installs no
//! query-provider overrides** on the pinned `nightly-2026-11-13` toolchain.
//!
//! # Why no override is installed
//!
//! Spec 04 §6.5 allows bypassing "redundant lint/stability/mir-validation passes" for
//! immutable upstream crates and serving their metadata from `RmetaCache`, *without*
//! altering type checking, trait resolution, borrow checking, or ABI layout of the
//! local crate. On this toolchain:
//!
//! 1. Every query about an upstream crate (`CrateNum != LOCAL_CRATE`) is answered by
//!    `rustc_middle::util::Providers::extern_queries`, which decodes that crate's
//!    already-validated `.rmeta`. Lint, stability, and MIR-validation passes are
//!    local-crate queries; they are never executed for upstream crates in a
//!    downstream session. There is therefore no redundant upstream pass that an
//!    override could skip.
//! 2. The metadata-serving half of §6.5 is already active: `WzCodegenBackend::
//!    metadata_loader` returns `CachingMetadataLoader`, backed by the stat-validated
//!    `wz_runtime::RmetaCache` (§6.4).
//! 3. Replacing `extern_queries` entries would mean re-implementing `rustc_metadata`
//!    decoders against private, version-specific encodings, and replacing local
//!    `queries` entries would change how the *local* crate is checked — both are
//!    forbidden by §6.5 ("zero behavioral change") and §1.3.3 (fail-closed).
//!
//! So [`install_fast_deps_providers`] honours `WHIZZLER_FAST_DEPS` for policy/reporting
//! but leaves `Providers` untouched and reports [`FastDepsStatus`] honestly. Gate G5's
//! "`WHIZZLER_FAST_DEPS=0` produces identical binaries" holds trivially.

use std::path::Path;

use rustc_middle::util::Providers;

/// Human-readable reason why no `fast_deps` override is installed.
pub const FAST_DEPS_NO_OVERRIDE_REASON: &str = "upstream-crate queries are already served from validated metadata \
     (CachingMetadataLoader + RmetaCache) and upstream lint/stability/MIR-validation \
     passes never run downstream; no provider override can soundly remove work";

/// Result of [`install_fast_deps_providers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastDepsStatus {
    /// `WHIZZLER_FAST_DEPS=0` (or `false`): explicit opt-out; nothing installed.
    OptedOut,
    /// `fast_deps` is enabled by policy, but no provider override is installed
    /// because none is sound on this toolchain (see [`FAST_DEPS_NO_OVERRIDE_REASON`]).
    EnabledNoSoundOverride,
}

/// Parses a `WHIZZLER_FAST_DEPS` value (`None` = unset). Default: enabled.
pub fn parse_fast_deps_env(value: Option<&str>) -> Result<bool, String> {
    let Some(v) = value else {
        return Ok(true);
    };
    match v.trim() {
        "" | "1" => Ok(true),
        "0" => Ok(false),
        t if t.eq_ignore_ascii_case("true") => Ok(true),
        t if t.eq_ignore_ascii_case("false") => Ok(false),
        other => Err(format!(
            "invalid WHIZZLER_FAST_DEPS value `{other}` (expected `0`, `1`, `true`, or `false`)"
        )),
    }
}

/// Returns `true` if `WHIZZLER_FAST_DEPS` is enabled in the process environment
/// (default enabled; malformed values are treated as disabled, fail-closed).
pub fn fast_deps_enabled() -> bool {
    parse_fast_deps_env(std::env::var("WHIZZLER_FAST_DEPS").ok().as_deref()).unwrap_or(false)
}

/// Fail-closed predicate determining whether a crate source path belongs to an
/// immutable external dependency cache (Cargo registry, git checkout, or sysroot).
///
/// Workspace-local crates, path dependencies, and unknown locations always return `false`.
pub fn is_eligible_fast_dep_path(path: &Path) -> bool {
    let s = path.to_string_lossy();
    let normalized = s.replace('\\', "/");
    normalized.contains("/.cargo/registry/src/")
        || normalized.contains("/cargo/registry/src/")
        || normalized.contains("/.cargo/git/checkouts/")
        || normalized.contains("/rustlib/src/rust/")
}

/// `CodegenBackend::provide` hook for spec 04 §6.5. Never modifies `providers`
/// (see the module documentation for the toolchain-specific justification).
pub fn install_fast_deps_providers(_providers: &mut Providers, enabled: bool) -> FastDepsStatus {
    if enabled {
        FastDepsStatus::EnabledNoSoundOverride
    } else {
        FastDepsStatus::OptedOut
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_dep_path_classification_is_fail_closed() {
        assert!(is_eligible_fast_dep_path(Path::new(
            "/Users/dev/.cargo/registry/src/index.crates.io-1234/serde-1.0.0/src/lib.rs"
        )));
        assert!(is_eligible_fast_dep_path(Path::new(
            "C:\\Users\\dev\\.cargo\\registry\\src\\index\\syn-2.0\\src\\lib.rs"
        )));
        assert!(is_eligible_fast_dep_path(Path::new(
            "/Users/dev/.cargo/git/checkouts/foo-abc/deadbeef/src/lib.rs"
        )));
        assert!(!is_eligible_fast_dep_path(Path::new(
            "/Users/dev/my_project/src/main.rs"
        )));
        assert!(!is_eligible_fast_dep_path(Path::new(
            "/tmp/local_dep/src/lib.rs"
        )));
    }

    #[test]
    fn fast_deps_env_parsing_is_strict() {
        assert_eq!(parse_fast_deps_env(None), Ok(true));
        assert_eq!(parse_fast_deps_env(Some("1")), Ok(true));
        assert_eq!(parse_fast_deps_env(Some("0")), Ok(false));
        assert_eq!(parse_fast_deps_env(Some("FALSE")), Ok(false));
        assert!(parse_fast_deps_env(Some("maybe")).is_err());
    }

    #[test]
    fn fast_deps_reports_that_no_override_is_installed() {
        let mut providers = Providers::default();
        assert_eq!(
            install_fast_deps_providers(&mut providers, true),
            FastDepsStatus::EnabledNoSoundOverride
        );
        assert_eq!(
            install_fast_deps_providers(&mut providers, false),
            FastDepsStatus::OptedOut
        );
        assert!(!FAST_DEPS_NO_OVERRIDE_REASON.is_empty());
    }
}
