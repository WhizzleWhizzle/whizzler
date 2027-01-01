//! The front end's handoff as the wrapper reads it, and the route of a unit (§2.4 step 6).

use std::path::PathBuf;

use wz_runtime::conductor::env_registry::flag_is_on;

use crate::envplan::child::ConductorEnv;
use crate::envplan::knobs::FallbackPolicy;
use crate::envplan::names;
use crate::rustcwrap::invocation::RustcLine;

/// How nightly-only flags may be used (`__WHIZZLER_TC_BOOTSTRAP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NightlyGate {
    /// `RUSTC_BOOTSTRAP=-1`, or nothing known: never.
    Closed,
    /// A stable toolchain: plugin units only, under `RUSTC_BOOTSTRAP=1`.
    PluginUnits,
    /// A nightly toolchain: always.
    Open,
}

/// The value of `__WHIZZLER_TC_BOOTSTRAP` for a gate.
pub fn nightly_gate_value(gate: NightlyGate) -> Option<&'static str> {
    match gate {
        NightlyGate::Closed => None,
        NightlyGate::PluginUnits => Some("1"),
        NightlyGate::Open => Some("nightly"),
    }
}

/// Everything the front end hands to the wrapper (Appendix A §5b).
#[derive(Clone, Debug)]
pub struct Handoff {
    pub engine_id: String,
    pub plugin: Option<PathBuf>,
    pub rustc_id: Option<String>,
    pub host: Option<String>,
    pub release: Option<String>,
    pub commit: Option<String>,
    pub nightly: NightlyGate,
    pub landing_pads: bool,
    pub landing_pads_msvc: bool,
    pub foreign: bool,
    pub macro_epoch: Option<String>,
    pub macro_opt: Option<String>,
    pub remap: bool,
    pub tree_top: Option<PathBuf>,
    pub yard: Option<PathBuf>,
    pub zthreads: Option<u32>,
    pub config_id: Option<String>,
    pub bypass: bool,
    pub cache_root: Option<PathBuf>,
    pub strict: bool,
    pub fallback: FallbackPolicy,
    pub explain: bool,
    pub keylog: Option<PathBuf>,
    pub lazy_libs_off: bool,
    pub lto_auto: bool,
    pub dev_early_cutoff: bool,
    pub fast_deps_skip: bool,
    pub pool_off: bool,
    pub prune_off: bool,
    pub compile_std: bool,
}

/// `None` when the front end's context is missing: then rustc runs unchanged.
pub fn read_handoff(env: &ConductorEnv) -> Option<Handoff> {
    let engine_id = env.text(names::GEN_ENGINE)?.to_string();
    let flag = |name: &str| flag_is_on(env.get(name));
    let path = |name: &str| env.present_value(name).map(PathBuf::from);
    let text = |name: &str| env.text(name).map(str::to_string);
    let nightly = match env.text(names::TC_BOOTSTRAP) {
        Some("nightly") => NightlyGate::Open,
        Some(v) if flag_is_on(Some(std::ffi::OsStr::new(v))) => NightlyGate::PluginUnits,
        _ => NightlyGate::Closed,
    };
    let fast_deps_skip = crate::rustcwrap::fast_deps::verify_fast_deps_auth(env, &engine_id);
    Some(Handoff {
        plugin: path(names::GEN_DYLIB).filter(|_| engine_id != crate::keys::LLVM_ENGINE),
        engine_id,
        rustc_id: text(names::TC_FINGERPRINT),
        host: text(names::TC_HOST),
        release: text(names::TC_RELEASE),
        commit: text(names::TC_COMMIT),
        nightly,
        landing_pads: flag(names::GEN_EH),
        landing_pads_msvc: flag(names::GEN_EH_MSVC),
        foreign: flag(names::GEN_FOREIGN),
        macro_epoch: text(names::GEN_MACRO_EPOCH),
        macro_opt: text(names::GEN_MACRO_OPT),
        remap: flag(names::TREE_REMAP),
        tree_top: path(names::TREE_TOP),
        yard: path(names::TREE_YARD),
        zthreads: env.text(names::CPU_ZTHREADS).and_then(|v| v.parse().ok()),
        config_id: text(names::SETUP_PRINT_ID),
        bypass: flag(names::CACHE_BYPASS),
        cache_root: path(names::CACHE_ROOT),
        strict: flag(names::STRICT),
        fallback: FallbackPolicy::parse(env.text(names::FALLBACK)),
        explain: flag(names::EXPLAIN),
        keylog: path(names::KEYLOG_DIR),
        lazy_libs_off: env.text(names::LAZY_LIBS) == Some("0"),
        lto_auto: env.text(names::LTO) == Some("auto"),
        dev_early_cutoff: env.text(names::DEV_EARLY_CUTOFF).is_none_or(wz_runtime::keyword_flag_default_on),
        fast_deps_skip,
        pool_off: flag(names::POOL_OFF),
        prune_off: flag(names::HOTEDIT_PRUNE_OFF),
        compile_std: flag(names::COMPILE_STD),
    })
}

/// Resolves the pinned compiler's content fingerprint from the direct env var or,
/// during cold-build overlap with Cargo startup, from the atomic session file written
/// by the front end's `compiler-id` thread. Fails closed (`None`) if unpinned or missing.
pub fn resolve_rustc_id(handoff: &Handoff, env: &ConductorEnv, pinned: bool) -> Option<String> {
    if !pinned {
        return None;
    }
    if let Some(id) = handoff.rustc_id.as_deref().filter(|s| !s.is_empty()) {
        return Some(id.to_string());
    }
    let path = env.present_value(names::TC_FINGERPRINT_FILE).map(PathBuf::from)?;
    wait_for_tc_fingerprint_file(&path, std::time::Duration::from_secs(10))
}

fn wait_for_tc_fingerprint_file(path: &std::path::Path, limit: std::time::Duration) -> Option<String> {
    let deadline = std::time::Instant::now() + limit;
    loop {
        if let Ok(text) = std::fs::read_to_string(path) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        if let Some(parent) = path.parent()
            && !parent.is_dir()
        {
            return None;
        }
        if std::time::Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Returns `true` when the active `rustc` release supports `-Zmetadata-crate-hash=no`
/// (introduced in Rust 1.101 where `-Zmetadata-crate-hash` defaults to `yes`).
/// Returns `true` when the release string is absent (e.g. synthetic unit tests).
pub fn rustc_supports_metadata_crate_hash(release: Option<&str>) -> bool {
    let Some(raw) = release.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let core = raw.split('-').next().unwrap_or(raw);
    let mut parts = core.split('.');
    let Some(major) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return true;
    };
    let Some(minor) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
        return true;
    };
    (major, minor) >= (1, 101)
}

/// Drop Cargo's incremental directory on fresh trees unless explicitly requested.
pub(crate) fn should_strip_cold_incremental(line: &RustcLine, env: &ConductorEnv) -> bool {
    line.incremental()
        && flag_is_on(env.get(names::TREE_FRESH))
        && !flag_is_on(env.get(names::COLD_INCREMENTAL))
}

/// The three routes of §2.4 step 6.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitRoute {
    /// No store at all (`--uncached`, or no usable depot was handed down).
    PassThrough,
    /// Incremental compilation: compile (or delta) only, never stored.
    Direct,
    /// Look up, restore or compile and store.
    Depot,
}

impl UnitRoute {
    pub fn label(self) -> &'static str {
        match self {
            UnitRoute::PassThrough => "pass-through",
            UnitRoute::Direct => "direct",
            UnitRoute::Depot => "depot",
        }
    }
}

pub fn choose_route(handoff: &Handoff, line: &RustcLine, depot_ready: bool) -> UnitRoute {
    if handoff.bypass || !depot_ready {
        UnitRoute::PassThrough
    } else if line.incremental() {
        UnitRoute::Direct
    } else {
        UnitRoute::Depot
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
        ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
    }

    #[test]
    fn handoff_needs_the_engine_marker() {
        assert!(read_handoff(&env_of(&[("__WHIZZLER_CACHE_ROOT", "/d")])).is_none());
        let h = read_handoff(&env_of(&[
            ("__WHIZZLER_GEN_ENGINE", "llvm"),
            ("__WHIZZLER_GEN_DYLIB", "/p/lib.dylib"),
            ("__WHIZZLER_TC_BOOTSTRAP", "nightly"),
        ]))
        .unwrap();
        assert_eq!(h.plugin, None, "an llvm build never loads the plugin");
        assert_eq!(h.nightly, NightlyGate::Open);
        assert!(h.dev_early_cutoff, "dev early cutoff defaults on");
        let h = read_handoff(&env_of(&[("__WHIZZLER_GEN_ENGINE", "whizzler:ab"), ("__WHIZZLER_GEN_DYLIB", "/p/x"), ("__WHIZZLER_TC_BOOTSTRAP", "1")])).unwrap();
        assert_eq!(h.plugin, Some(PathBuf::from("/p/x")));
        assert_eq!(h.nightly, NightlyGate::PluginUnits);
        assert!(h.dev_early_cutoff);
        assert!(!h.fast_deps_skip, "fast_deps_skip defaults off");
        let off = read_handoff(&env_of(&[("__WHIZZLER_GEN_ENGINE", "whizzler:ab"), (names::DEV_EARLY_CUTOFF, "0")])).unwrap();
        assert!(!off.dev_early_cutoff);
        let home_dir = std::env::temp_dir().join(format!(
            "wz-route-fd-auth-{}-{}",
            std::process::id(),
            crate::session::mint_token_hex()
        ));
        let (tok, guard) = crate::rustcwrap::fast_deps::issue_fast_deps_auth(&home_dir, "whizzler:ab").unwrap();
        let home_str = home_dir.to_string_lossy().into_owned();
        let on = read_handoff(&env_of(&[
            (names::HOME, &home_str),
            ("__WHIZZLER_GEN_ENGINE", "whizzler:ab"),
            (names::FAST_DEPS_SKIP_ACTIVE, &tok),
        ]))
        .unwrap();
        assert!(on.fast_deps_skip);
        let spoofed_public = read_handoff(&env_of(&[
            (names::HOME, &home_str),
            ("__WHIZZLER_GEN_ENGINE", "whizzler:ab"),
            (names::FAST_DEPS_SKIP, "1"),
        ]))
        .unwrap();
        assert!(!spoofed_public.fast_deps_skip, "public WHIZZLER_FAST_DEPS_SKIP alone must not authorize");
        let forged_engine = read_handoff(&env_of(&[
            (names::HOME, &home_str),
            ("__WHIZZLER_GEN_ENGINE", "whizzler:ab"),
            (names::FAST_DEPS_SKIP_ACTIVE, "whizzler:ab"),
        ]))
        .unwrap();
        assert!(!forged_engine.fast_deps_skip, "copying __WHIZZLER_GEN_ENGINE must not authorize");
        let forged_hex = read_handoff(&env_of(&[
            (names::HOME, &home_str),
            ("__WHIZZLER_GEN_ENGINE", "whizzler:ab"),
            (names::FAST_DEPS_SKIP_ACTIVE, "0123456789abcdef0123456789abcdef"),
        ]))
        .unwrap();
        assert!(!forged_hex.fast_deps_skip, "nonexistent 32-hex nonce must not authorize");
        let wrong_engine = read_handoff(&env_of(&[
            (names::HOME, &home_str),
            ("__WHIZZLER_GEN_ENGINE", "other-engine"),
            (names::FAST_DEPS_SKIP_ACTIVE, &tok),
        ]))
        .unwrap();
        assert!(!wrong_engine.fast_deps_skip, "mismatched engine_id must not authorize");
        drop(guard);
        let after_drop = read_handoff(&env_of(&[
            (names::HOME, &home_str),
            ("__WHIZZLER_GEN_ENGINE", "whizzler:ab"),
            (names::FAST_DEPS_SKIP_ACTIVE, &tok),
        ]))
        .unwrap();
        assert!(!after_drop.fast_deps_skip, "dropping auth guard must revoke token");
        let _ = std::fs::remove_dir_all(&home_dir);
    }

    #[test]
    fn routes_follow_bypass_depot_and_incremental() {
        let h = read_handoff(&env_of(&[("__WHIZZLER_GEN_ENGINE", "llvm")])).unwrap();
        let plain = crate::rustcwrap::invocation::read_rustc_line(vec!["a.rs".into()]).unwrap();
        let incr = crate::rustcwrap::invocation::read_rustc_line(vec!["a.rs".into(), "-Cincremental=/i".into()]).unwrap();
        assert_eq!(choose_route(&h, &plain, true), UnitRoute::Depot);
        assert_eq!(choose_route(&h, &incr, true), UnitRoute::Direct);
        assert_eq!(choose_route(&h, &plain, false), UnitRoute::PassThrough);
        let bypass = read_handoff(&env_of(&[("__WHIZZLER_GEN_ENGINE", "llvm"), ("__WHIZZLER_CACHE_BYPASS", "1")])).unwrap();
        assert_eq!(choose_route(&bypass, &plain, true), UnitRoute::PassThrough);
    }
}
