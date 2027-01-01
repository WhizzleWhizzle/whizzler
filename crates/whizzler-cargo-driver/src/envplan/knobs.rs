//! `Knobs`: one snapshot of the binary-owned public knobs (Appendix A §5a).
//!
//! Booleans follow the one rule of §12.3 (`environment_registry::flag_is_on`):
//! unset, empty or `0` is off; anything else is on.

use std::path::PathBuf;

use wz_runtime::conductor::env_registry::{default_on_flag_is_on, flag_is_on};

use super::child::ConductorEnv;
use super::names;

/// Per-crate LLVM fallback policy controlled by `WHIZZLER_FALLBACK`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FallbackPolicy {
    /// Fail closed on unsupported backend constructs; crashes/load errors still fall back.
    #[default]
    Default,
    /// Opt in to per-crate LLVM fallback for unsupported constructs and backend fatal errors.
    Llvm,
    /// Refuse all LLVM fallbacks.
    Forbid,
}

impl FallbackPolicy {
    pub fn parse(raw: Option<&str>) -> Self {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Default;
        };
        if trimmed.eq_ignore_ascii_case("llvm") || trimmed == "1" {
            Self::Llvm
        } else if trimmed.eq_ignore_ascii_case("forbid") {
            Self::Forbid
        } else {
            Self::Default
        }
    }

    pub fn allows_unsupported(self) -> bool {
        self == Self::Llvm
    }

    pub fn forbids_all(self) -> bool {
        self == Self::Forbid
    }
}

/// The binary-owned public knobs, read once per command.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Knobs {
    pub plugin: Option<PathBuf>,
    pub v2_plugin: Option<PathBuf>,
    pub plugin_allow_untrusted: bool,
    pub strict: bool,
    pub fallback: FallbackPolicy,
    pub pool_off: bool,
    pub pool_size: Option<u32>,
    pub pool_exe: Option<PathBuf>,
    pub zygote_off: bool,
    pub zygote_full_throttle: bool,
    pub hotedit_off: bool,
    pub hotedit_explain: bool,
    pub hotedit_prune_off: bool,
    pub splice_off: bool,
    pub splice_report: bool,
    pub macro_force: bool,
    pub macro_off: bool,
    pub cpu_budget: Option<String>,
    pub cpu_concurrency: Option<u32>,
    pub cpu_frontend: Option<u32>,
    pub cpu_sharing_off: bool,
    pub cc_off: bool,
    pub cc_builtin: bool,
    pub cc_metal: bool,
    pub cc_metal_explicit: bool,
    pub cc_metal_bin: Option<PathBuf>,
    pub compile_std: bool,
    pub remap_off: bool,
    pub cold_incremental: bool,
    pub pin_cargo: Option<PathBuf>,
    pub pin_rustc: Option<PathBuf>,
    pub fast_install_off: bool,
    pub linker: Option<String>,
    pub dev_dylib: Option<bool>,
    pub dev_early_cutoff: Option<bool>,
    pub fast_deps_skip: bool,
    pub pgo: Option<String>,
    pub pgo_profile: Option<PathBuf>,
    pub pgo_out: Option<PathBuf>,
    pub explain: bool,
    pub keylog_dir: Option<PathBuf>,
    pub reprobe: bool,
    pub kit_repo: Option<String>,
    pub live_debounce: Option<String>,
}

/// Workers per lane are capped at 32 (§3.3.6).
pub const POOL_SIZE_LIMIT_COUNT: u32 = 32;

impl Knobs {
    pub fn read(env: &ConductorEnv) -> Knobs {
        let on = |name: &str| flag_is_on(env.get(name));
        let path = |name: &str| env.present_value(name).map(PathBuf::from);
        let text = |name: &str| env.text(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let count = |name: &str| text(name).and_then(|v| v.parse::<u32>().ok()).filter(|n| *n > 0);
        Knobs {
            plugin: path(names::PLUGIN),
            v2_plugin: path(names::V2_PLUGIN),
            plugin_allow_untrusted: on(names::PLUGIN_ALLOW_UNTRUSTED),
            strict: on(names::STRICT),
            fallback: FallbackPolicy::parse(env.text(names::FALLBACK)),
            pool_off: on(names::POOL_OFF),
            pool_size: count(names::POOL_SIZE).map(|n| n.min(POOL_SIZE_LIMIT_COUNT)),
            pool_exe: path(names::POOL_EXE),
            zygote_off: on(names::ZYGOTE_OFF),
            zygote_full_throttle: on(names::ZYGOTE_FULL_THROTTLE),
            hotedit_off: on(names::HOTEDIT_OFF),
            hotedit_explain: on(names::HOTEDIT_EXPLAIN),
            hotedit_prune_off: on(names::HOTEDIT_PRUNE_OFF),
            splice_off: on(names::SPLICE_OFF),
            splice_report: on(names::SPLICE_REPORT),
            macro_force: on(names::MACRO_FORCE),
            macro_off: on(names::MACRO_OFF),
            cpu_budget: text(names::CPU_BUDGET),
            cpu_concurrency: count(names::CPU_CONCURRENCY),
            cpu_frontend: count(names::CPU_FRONTEND),
            cpu_sharing_off: on(names::CPU_SHARING_OFF),
            cc_off: on(names::CC_OFF),
            cc_builtin: on(names::CC_BUILTIN),
            cc_metal: default_on_flag_is_on(env.get(names::CC_METAL)),
            cc_metal_explicit: on(names::CC_METAL),
            cc_metal_bin: path(names::CC_METAL_BIN),
            compile_std: on(names::COMPILE_STD),
            remap_off: on(names::REMAP_OFF),
            cold_incremental: on(names::COLD_INCREMENTAL),
            pin_cargo: path(names::PIN_CARGO),
            pin_rustc: path(names::PIN_RUSTC),
            fast_install_off: on(names::FAST_INSTALL_OFF),
            linker: text(names::LINKER),
            dev_dylib: env
                .get(names::DEV_DYLIB)
                .filter(|v| !v.is_empty())
                .map(|v| flag_is_on(Some(v))),
            dev_early_cutoff: env
                .text(names::DEV_EARLY_CUTOFF)
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(wz_runtime::keyword_flag_default_on),
            fast_deps_skip: env.text(names::FAST_DEPS_SKIP).is_some_and(wz_runtime::keyword_flag_is_on),
            pgo: text(names::PGO),
            pgo_profile: path(names::PGO_PROFILE),
            pgo_out: path(names::PGO_OUT),
            explain: on(names::EXPLAIN),
            keylog_dir: path(names::KEYLOG_DIR),
            reprobe: on(names::REPROBE),
            kit_repo: text(names::KIT_REPO),
            live_debounce: text(names::LIVE_DEBOUNCE),
        }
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
    fn knobs_follow_the_one_boolean_rule() {
        assert!(!Knobs::read(&env_of(&[])).strict, "unset is off");
        assert!(!Knobs::read(&env_of(&[("WHIZZLER_STRICT", "")])).strict, "empty is off");
        assert!(!Knobs::read(&env_of(&[("WHIZZLER_STRICT", "0")])).strict, "0 is off");
        assert!(Knobs::read(&env_of(&[("WHIZZLER_STRICT", "1")])).strict);
        assert!(Knobs::read(&env_of(&[("WHIZZLER_STRICT", "false")])).strict, "anything else is on");
        assert!(Knobs::read(&env_of(&[("WHIZZLER_POOL_OFF", "yes")])).pool_off);
        assert!(!Knobs::read(&env_of(&[])).zygote_off);
        assert!(Knobs::read(&env_of(&[(names::ZYGOTE_OFF, "1")])).zygote_off);
        assert!(!Knobs::read(&env_of(&[])).zygote_full_throttle);
        assert!(Knobs::read(&env_of(&[(names::ZYGOTE_FULL_THROTTLE, "1")])).zygote_full_throttle);
    }

    #[test]
    fn knobs_read_paths_counts_and_text() {
        let knobs = Knobs::read(&env_of(&[
            ("WHIZZLER_PLUGIN", "/p/lib.so"),
            ("WHIZZLER_POOL_SIZE", "99"),
            ("WHIZZLER_CPU_CONCURRENCY", "0"),
            ("WHIZZLER_CPU_FRONTEND", "4"),
            ("WHIZZLER_PIN_CARGO", ""),
            ("WHIZZLER_LIVE_DEBOUNCE", " 300ms "),
        ]));
        assert_eq!(knobs.plugin, Some(PathBuf::from("/p/lib.so")));
        assert_eq!(knobs.pool_size, Some(32), "capped at 32");
        assert_eq!(knobs.cpu_concurrency, None, "0 is not a count");
        assert_eq!(knobs.cpu_frontend, Some(4));
        assert_eq!(knobs.pin_cargo, None, "empty is unset");
        assert_eq!(knobs.live_debounce.as_deref(), Some("300ms"));
    }

    #[test]
    fn fallback_policy_parses_default_llvm_and_forbid() {
        for raw in [None, Some(""), Some("0"), Some("off"), Some("OFF"), Some("unknown")] {
            assert_eq!(FallbackPolicy::parse(raw), FallbackPolicy::Default, "{raw:?}");
        }
        for raw in [Some("llvm"), Some("LLVM"), Some(" llvm "), Some("1"), Some(" 1 ")] {
            assert_eq!(FallbackPolicy::parse(raw), FallbackPolicy::Llvm, "{raw:?}");
            assert!(FallbackPolicy::parse(raw).allows_unsupported());
        }
        for raw in [Some("forbid"), Some("FORBID"), Some(" forbid ")] {
            assert_eq!(FallbackPolicy::parse(raw), FallbackPolicy::Forbid, "{raw:?}");
            assert!(FallbackPolicy::parse(raw).forbids_all());
        }
        assert_eq!(Knobs::read(&env_of(&[("WHIZZLER_FALLBACK", "llvm")])).fallback, FallbackPolicy::Llvm);
        assert_eq!(Knobs::read(&env_of(&[("WHIZZLER_FALLBACK", "forbid")])).fallback, FallbackPolicy::Forbid);
    }

    #[test]
    fn dev_early_cutoff_knob_defaults_on_and_honors_off_keywords() {
        assert_eq!(Knobs::read(&env_of(&[])).dev_early_cutoff, None);
        assert_eq!(Knobs::read(&env_of(&[(names::DEV_EARLY_CUTOFF, "")])).dev_early_cutoff, None);
        for off in ["0", "false", "FALSE", "no", "off"] {
            assert_eq!(Knobs::read(&env_of(&[(names::DEV_EARLY_CUTOFF, off)])).dev_early_cutoff, Some(false), "{off}");
        }
        for on in ["1", "true", "yes", "on"] {
            assert_eq!(Knobs::read(&env_of(&[(names::DEV_EARLY_CUTOFF, on)])).dev_early_cutoff, Some(true), "{on}");
        }
    }

    #[test]
    fn fast_deps_skip_knob_defaults_off_and_honors_keywords() {
        assert!(!Knobs::read(&env_of(&[])).fast_deps_skip);
        for off in ["", "0", "false", "FALSE", "no", "off", "maybe"] {
            assert!(!Knobs::read(&env_of(&[(names::FAST_DEPS_SKIP, off)])).fast_deps_skip, "{off}");
        }
        for on in ["1", "true", "TRUE", "yes", "on", " 1 "] {
            assert!(Knobs::read(&env_of(&[(names::FAST_DEPS_SKIP, on)])).fast_deps_skip, "{on}");
        }
    }
}
