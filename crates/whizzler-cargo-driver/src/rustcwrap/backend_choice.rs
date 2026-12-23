//! Which backend compiles a unit (§2.4 step 4, §4.1, §4.3).

use crate::rustcwrap::invocation::RustcLine;
use crate::rustcwrap::route::Handoff;

/// Targets the plugin compiles (§4.1).
const PLUGIN_TARGETS: &[&str] = &[
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-musl",
    "x86_64-unknown-linux-musl",
    "aarch64-linux-android",
    "aarch64-pc-windows-msvc",
    "x86_64-pc-windows-msvc",
];

/// Apple device, simulator and macabi targets (iOS, tvOS, watchOS, visionOS).
fn apple_mobile(target: &str) -> bool {
    let apple_os = ["-apple-ios", "-apple-tvos", "-apple-watchos", "-apple-visionos"];
    (target.starts_with("aarch64-") || target.starts_with("x86_64-") || target.starts_with("arm64_32-") || target.starts_with("arm64e-"))
        && apple_os.iter().any(|os| target.contains(os))
}

pub fn plugin_compiles_target(target: &str) -> bool {
    PLUGIN_TARGETS.contains(&target) || apple_mobile(target)
}

/// Why a unit is compiled by LLVM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlvmWhy {
    /// An LLVM-only marker exists for this unit.
    Vetoed(String),
    UnsupportedTarget(String),
    UnwindNeedsLandingPads(String),
    /// The build has no plugin (`--codegen llvm`, check-class commands, or the plugin is unavailable).
    NoPlugin,
    /// The unit makes no machine code a linker uses (e.g. `--emit=metadata`).
    NoLink,
    HostMacrosOff,
    CompilerBuiltins,
    ProcMacroCrate,
    StaticNativeLib,
}

impl std::fmt::Display for LlvmWhy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let fixed = match self {
            LlvmWhy::Vetoed(why) => why.as_str(),
            LlvmWhy::UnsupportedTarget(t) => return write!(f, "target {t} is not supported by the plugin"),
            LlvmWhy::UnwindNeedsLandingPads(t) => return write!(f, "panic=unwind on {t} needs landing pads"),
            LlvmWhy::NoPlugin => "no plugin in this build",
            LlvmWhy::NoLink => "no machine code emitted",
            LlvmWhy::HostMacrosOff => "host code with macros on LLVM",
            LlvmWhy::CompilerBuiltins => "compiler_builtins always uses LLVM",
            LlvmWhy::ProcMacroCrate => "the proc_macro crate uses LLVM on this target",
            LlvmWhy::StaticNativeLib => "links a static native library",
        };
        f.write_str(fixed)
    }
}

impl LlvmWhy {
    pub fn describe(&self) -> String {
        self.to_string()
    }
}

/// The facts of one unit that decide its backend.
pub struct UnitPlace<'a> {
    pub target: &'a str,
    pub host_side: bool,
}

/// True for host code: proc-macros, build scripts, and units without `--target` in a cross build.
pub fn host_side(handoff: &Handoff, line: &RustcLine) -> bool {
    line.makes_macro_lib() || line.is_setup_script() || (handoff.foreign && line.target.is_none())
}

/// The unit's target triple (`--target`, else the host).
pub fn unit_target<'a>(handoff: &'a Handoff, line: &'a RustcLine) -> &'a str {
    line.target.as_deref().or(handoff.host.as_deref()).unwrap_or("")
}

/// §2.4 step 4 without the marker check (the caller looks the marker up only for plugin units).
pub fn pick_backend(handoff: &Handoff, line: &RustcLine, place: &UnitPlace<'_>) -> Result<(), LlvmWhy> {
    if handoff.plugin.is_none() {
        return Err(LlvmWhy::NoPlugin);
    }
    if !line.emits_link() {
        return Err(LlvmWhy::NoLink);
    }
    let target = place.target;
    let is_v2 = handoff.engine_id.starts_with(crate::toolchain::V2_PREFIX);
    if !plugin_compiles_target(target) {
        return Err(LlvmWhy::UnsupportedTarget(target.to_string()));
    }
    let unwinding = line.panic_flavour() != "abort";
    if target.starts_with("wasm32-") && unwinding {
        return Err(LlvmWhy::UnwindNeedsLandingPads(target.to_string()));
    }
    if target.ends_with("-windows-msvc") && unwinding && !(is_v2 || handoff.landing_pads || handoff.landing_pads_msvc) {
        return Err(LlvmWhy::UnwindNeedsLandingPads(target.to_string()));
    }
    if place.host_side && handoff.macro_epoch.is_none() {
        return Err(LlvmWhy::HostMacrosOff);
    }
    match line.crate_name.as_deref() {
        Some("compiler_builtins") => return Err(LlvmWhy::CompilerBuiltins),
        Some("proc_macro") if !target.starts_with("aarch64") && !target.starts_with("arm") => {
            return Err(LlvmWhy::ProcMacroCrate);
        }
        _ => {}
    }
    if !is_v2 && line.pulls_native_static() {
        return Err(LlvmWhy::StaticNativeLib);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envplan::child::ConductorEnv;
    use crate::rustcwrap::invocation::read_rustc_line;
    use crate::rustcwrap::route::read_handoff;
    use std::ffi::OsString;

    fn handoff(extra: &[(&str, &str)]) -> Handoff {
        let mut pairs = vec![
            ("__WHIZZLER_GEN_ENGINE", "whizzler:aa"),
            ("__WHIZZLER_GEN_DYLIB", "/p/plugin"),
            ("__WHIZZLER_TC_HOST", "aarch64-apple-darwin"),
            ("__WHIZZLER_GEN_MACRO_EPOCH", "1"),
        ];
        pairs.extend_from_slice(extra);
        read_handoff(&ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))).unwrap()
    }

    fn line(s: &str) -> RustcLine {
        read_rustc_line(s.split_whitespace().map(str::to_string).collect()).unwrap()
    }

    fn decide(h: &Handoff, l: &RustcLine) -> Result<(), LlvmWhy> {
        let place = UnitPlace { target: unit_target(h, l), host_side: host_side(h, l) };
        pick_backend(h, l, &place)
    }

    #[test]
    fn backend_rules_of_step_four() {
        let h = handoff(&[]);
        assert_eq!(decide(&h, &line("--crate-name a a.rs --crate-type lib --emit=dep-info,metadata,link")), Ok(()));
        assert_eq!(decide(&h, &line("--crate-name a a.rs --crate-type lib --emit=dep-info,metadata")), Err(LlvmWhy::NoLink));
        assert_eq!(decide(&h, &line("--crate-name compiler_builtins a.rs --crate-type lib")), Err(LlvmWhy::CompilerBuiltins));
        assert_eq!(decide(&h, &line("--crate-name a a.rs --crate-type lib -l static=z")), Err(LlvmWhy::StaticNativeLib));
        assert!(matches!(decide(&h, &line("--crate-name a a.rs --target wasm32-unknown-unknown")), Err(LlvmWhy::UnsupportedTarget(_))));
        assert!(matches!(
            decide(&h, &line("--crate-name a a.rs --target x86_64-pc-windows-msvc")),
            Err(LlvmWhy::UnwindNeedsLandingPads(_))
        ));
        assert_eq!(decide(&h, &line("--crate-name a a.rs --target x86_64-pc-windows-msvc -C panic=abort")), Ok(()));
        let eh = handoff(&[("__WHIZZLER_GEN_EH", "1")]);
        assert_eq!(decide(&eh, &line("--crate-name a a.rs --target x86_64-pc-windows-msvc")), Ok(()));
        let v2 = handoff(&[("__WHIZZLER_GEN_ENGINE", "whizzler-v2:aa")]);
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --target x86_64-pc-windows-msvc")), Ok(()));
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --target aarch64-pc-windows-msvc")), Ok(()));
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --crate-type lib -l static=deck_paint")), Ok(()));
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --crate-type lib -l static:+whole-archive=call_devices")), Ok(()));
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --crate-type lib --target x86_64-pc-windows-msvc -l static=z")), Ok(()));
        assert_eq!(decide(&h, &line("--crate-name a a.rs --target aarch64-apple-ios-sim")), Ok(()));
    }

    #[test]
    fn llvm_reasons_read_as_before() {
        assert_eq!(LlvmWhy::NoPlugin.describe(), "no plugin in this build");
        assert_eq!(LlvmWhy::UnsupportedTarget("t".into()).describe(), "target t is not supported by the plugin");
        assert_eq!(LlvmWhy::UnwindNeedsLandingPads("t".into()).describe(), "panic=unwind on t needs landing pads");
        assert_eq!(LlvmWhy::Vetoed("marker".into()).describe(), "marker");
        assert_eq!(LlvmWhy::StaticNativeLib.describe(), "links a static native library");
    }

    #[test]
    fn host_units_need_host_macros() {
        let on = handoff(&[]);
        let off = handoff(&[("__WHIZZLER_GEN_MACRO_EPOCH", "")]);
        let pm = line("--crate-name m m.rs --crate-type proc-macro");
        let bs = line("--crate-name build_script_build build.rs --crate-type bin");
        assert_eq!(decide(&on, &pm), Ok(()));
        assert_eq!(decide(&off, &pm), Err(LlvmWhy::HostMacrosOff));
        assert_eq!(decide(&off, &bs), Err(LlvmWhy::HostMacrosOff));
        let cross = handoff(&[("__WHIZZLER_GEN_FOREIGN", "1"), ("__WHIZZLER_GEN_MACRO_EPOCH", "")]);
        assert_eq!(decide(&cross, &line("--crate-name l l.rs --crate-type lib")), Err(LlvmWhy::HostMacrosOff));
        assert_eq!(decide(&cross, &line("--crate-name l l.rs --crate-type lib --target x86_64-unknown-linux-musl")), Ok(()));
        let no_plugin = handoff(&[("__WHIZZLER_GEN_ENGINE", "llvm")]);
        assert_eq!(decide(&no_plugin, &line("--crate-name a a.rs")), Err(LlvmWhy::NoPlugin));
        let x86 = handoff(&[("__WHIZZLER_TC_HOST", "x86_64-apple-darwin")]);
        assert_eq!(decide(&x86, &line("--crate-name proc_macro a.rs --crate-type lib")), Err(LlvmWhy::ProcMacroCrate));
    }
}
