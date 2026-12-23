//! `Knobs`: one snapshot of the binary-owned public knobs (Appendix A §5a).
//!
//! Booleans follow the one rule of §12.3 (`environment_registry::flag_is_on`):
//! unset, empty or `0` is off; anything else is on.

use std::path::PathBuf;

use wz_runtime::conductor::env_registry::flag_is_on;

use super::child::ConductorEnv;
use super::names;

/// The binary-owned public knobs, read once per command.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Knobs {
    pub plugin: Option<PathBuf>,
    pub v2_plugin: Option<PathBuf>,
    pub plugin_allow_untrusted: bool,
    pub strict: bool,
    pub pool_off: bool,
    pub pool_size: Option<u32>,
    pub pool_exe: Option<PathBuf>,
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
    pub compile_std: bool,
    pub remap_off: bool,
    pub cold_incremental: bool,
    pub pin_cargo: Option<PathBuf>,
    pub pin_rustc: Option<PathBuf>,
    pub fast_install_off: bool,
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
            pool_off: on(names::POOL_OFF),
            pool_size: count(names::POOL_SIZE).map(|n| n.min(POOL_SIZE_LIMIT_COUNT)),
            pool_exe: path(names::POOL_EXE),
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
            compile_std: on(names::COMPILE_STD),
            remap_off: on(names::REMAP_OFF),
            cold_incremental: on(names::COLD_INCREMENTAL),
            pin_cargo: path(names::PIN_CARGO),
            pin_rustc: path(names::PIN_RUSTC),
            fast_install_off: on(names::FAST_INSTALL_OFF),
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
}
