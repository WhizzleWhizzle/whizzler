//! Which backend compiles a unit (§2.4 step 4, §4.1, §4.3).

use std::path::{Path, PathBuf};

use whizzler_depot::{Depot, RootState};
use wz_runtime::pgo::{WzPgoMode, WzPgoProfile};

use crate::chores::pgo_cmd::canonical_workspace_key;
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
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
    "x86_64-linux-android",
    "wasm32-unknown-unknown",
    "wasm32-wasip1",
    "aarch64-pc-windows-msvc",
    "x86_64-pc-windows-msvc",
    "x86_64-pc-windows-gnu",
    "x86_64-pc-windows-gnullvm",
    "aarch64-pc-windows-gnullvm",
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
    if target.starts_with("wasm32-") && line.knob("panic") == Some("unwind") {
        return Err(LlvmWhy::UnwindNeedsLandingPads(target.to_string()));
    }
    if target.ends_with("-windows-msvc") && unwinding && !(is_v2 || handoff.landing_pads || handoff.landing_pads_msvc) {
        return Err(LlvmWhy::UnwindNeedsLandingPads(target.to_string()));
    }
    if place.host_side && handoff.macro_epoch.is_none() {
        return Err(LlvmWhy::HostMacrosOff);
    }
    if line.crate_name.as_deref() == Some("compiler_builtins") {
        return Err(LlvmWhy::CompilerBuiltins);
    }
    if !is_v2 && line.pulls_native_static() {
        return Err(LlvmWhy::StaticNativeLib);
    }
    Ok(())
}

/// Effective PGO action resolved for one compilation unit (`TS-1602`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnitPgoPlan {
    /// PGO disabled: strip all `WHIZZLER_PGO*` env vars and emit no PGO cache key fields.
    Off,
    /// Instrumentation recording on an eligible release crate.
    Record,
    /// Profile-guided optimization using a resolved `.wzpgo` v1 profile and its BLAKE3 hex digest.
    Use {
        profile_path: PathBuf,
        profile_sha: String,
    },
}

/// Hard exclusion invariant (`TS-1602`): proc-macros, build scripts, and host-side cross helpers
/// MUST NEVER enable PGO or fold PGO metadata into their depot cache keys.
#[inline]
pub fn is_pgo_excluded(line: &RustcLine, place: &UnitPlace<'_>) -> bool {
    line.makes_macro_lib() || line.is_setup_script() || place.host_side
}

/// Returns `true` for release optimization levels eligible for PGO (`-C opt-level=2|3|s|z`).
/// Debug builds (`-O0` / no opt-level / `-O1`) stay PGO-off for zero compile-time overhead.
#[inline]
pub fn is_pgo_release_opt(line: &RustcLine) -> bool {
    matches!(line.opt_level(), Some("2" | "3" | "s" | "z"))
}

fn depot_for_handoff(handoff: &Handoff) -> Option<Depot> {
    handoff
        .cache_root
        .as_deref()
        .map(Depot::at)
        .filter(|d| d.state() == RootState::Ready)
        .or_else(Depot::from_handoff)
}

fn resolve_explicit_profile(raw: &std::ffi::OsStr, cwd: &Path) -> Result<(PathBuf, String), String> {
    let p = Path::new(raw);
    let path = if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) };
    let prof = WzPgoProfile::read_file(&path)
        .map_err(|e| format!("invalid WHIZZLER_PGO_PROFILE {}: {e}", path.display()))?;
    let sha = prof.blake3_hex();
    Ok((path, sha))
}

/// Resolves the effective PGO plan for one unit from its crate kind, opt level, environment,
/// rustc `-C profile-generate` / `-C profile-use=<path>` flags, and depot PGO index.
pub fn resolve_unit_pgo(
    handoff: &Handoff,
    line: &RustcLine,
    place: &UnitPlace<'_>,
    base_env: &ConductorEnv,
    cwd: &Path,
) -> Result<UnitPgoPlan, String> {
    if is_pgo_excluded(line, place) || !is_pgo_release_opt(line) {
        return Ok(UnitPgoPlan::Off);
    }
    let env_mode = base_env
        .text(names::PGO)
        .and_then(WzPgoMode::parse)
        .unwrap_or(WzPgoMode::Off);
    let rustc_profile_gen = line.has_knob("profile-generate");
    let rustc_profile_use = line.knob("profile-use").filter(|p| !p.trim().is_empty());

    // 1. Record mode (`WHIZZLER_PGO=record` or `-C profile-generate` when env did not select use/auto).
    if env_mode == WzPgoMode::Record || (env_mode == WzPgoMode::Off && rustc_profile_gen) {
        return Ok(UnitPgoPlan::Record);
    }

    // 2. Explicit use mode (`WHIZZLER_PGO=use` or `-C profile-use=<path>`).
    if env_mode == WzPgoMode::Use || rustc_profile_use.is_some() {
        let explicit_path = base_env
            .present_value(names::PGO_PROFILE)
            .or_else(|| rustc_profile_use.map(std::ffi::OsStr::new));
        if let Some(raw) = explicit_path {
            let (profile_path, profile_sha) = resolve_explicit_profile(raw, cwd)?;
            return Ok(UnitPgoPlan::Use { profile_path, profile_sha });
        }
        let ws_key = canonical_workspace_key(handoff.tree_top.as_deref().unwrap_or(cwd));
        if let Some(depot) = depot_for_handoff(handoff)
            && let Some(entry) = depot.latest_pgo(&ws_key, place.target)
        {
            return Ok(UnitPgoPlan::Use {
                profile_path: entry.path,
                profile_sha: entry.digest,
            });
        }
        return Err("WHIZZLER_PGO=use requires WHIZZLER_PGO_PROFILE, -C profile-use=<path>, or a stored depot profile".to_owned());
    }

    // 3. Auto mode (`WHIZZLER_PGO=auto`): apply explicit profile or latest depot profile if present.
    if env_mode == WzPgoMode::Auto {
        if let Some(raw) = base_env.present_value(names::PGO_PROFILE)
            && let Ok((profile_path, profile_sha)) = resolve_explicit_profile(raw, cwd)
        {
            return Ok(UnitPgoPlan::Use { profile_path, profile_sha });
        }
        let ws_key = canonical_workspace_key(handoff.tree_top.as_deref().unwrap_or(cwd));
        if let Some(depot) = depot_for_handoff(handoff)
            && let Some(entry) = depot.latest_pgo(&ws_key, place.target)
        {
            return Ok(UnitPgoPlan::Use {
                profile_path: entry.path,
                profile_sha: entry.digest,
            });
        }
        return Ok(UnitPgoPlan::Off);
    }

    Ok(UnitPgoPlan::Off)
}

/// Applies the resolved PGO policy directly to a unit's child compiler environment (`dress.env`):
/// - Strips `WHIZZLER_PGO`, `WHIZZLER_PGO_PROFILE`, `WHIZZLER_PGO_OUT` for proc-macros,
///   build scripts, host helpers, debug builds, and `auto` with no stored profile.
/// - Rewrites `WHIZZLER_PGO=auto` (or `use`) into `WHIZZLER_PGO=use` + `WHIZZLER_PGO_PROFILE=<path>`
///   when a matching depot profile is found on release builds.
pub fn apply_pgo_env(handoff: &Handoff, line: &RustcLine, place: &UnitPlace<'_>, env: &mut ConductorEnv) {
    let cwd = std::env::current_dir().unwrap_or_default();
    match resolve_unit_pgo(handoff, line, place, env, &cwd) {
        Ok(UnitPgoPlan::Off) => {
            env.remove(names::PGO);
            env.remove(names::PGO_PROFILE);
            env.remove(names::PGO_OUT);
        }
        Ok(UnitPgoPlan::Record) => {
            env.set(names::PGO, "record");
            env.remove(names::PGO_PROFILE);
        }
        Ok(UnitPgoPlan::Use { profile_path, .. }) => {
            env.set(names::PGO, "use");
            env.set(names::PGO_PROFILE, profile_path);
            env.remove(names::PGO_OUT);
        }
        Err(_) => {
            // Preserve explicit `WHIZZLER_PGO=use` so the backend reports the missing/corrupt profile.
        }
    }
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
        for target in ["wasm32-unknown-unknown", "wasm32-wasip1"] {
            assert_eq!(decide(&h, &line(&format!("--crate-name a a.rs --target {target}"))), Ok(()));
            assert_eq!(decide(&h, &line(&format!("--crate-name a a.rs --target {target} -C panic=abort"))), Ok(()));
            assert!(matches!(
                decide(&h, &line(&format!("--crate-name a a.rs --target {target} -C panic=unwind"))),
                Err(LlvmWhy::UnwindNeedsLandingPads(_))
            ));
        }
        for target in ["aarch64-apple-ios", "aarch64-linux-android", "x86_64-linux-android"] {
            assert_eq!(decide(&h, &line(&format!("--crate-name a a.rs --target {target}"))), Ok(()));
        }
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
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --target x86_64-pc-windows-gnu")), Ok(()));
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --target x86_64-pc-windows-gnullvm")), Ok(()));
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --target aarch64-pc-windows-gnullvm")), Ok(()));
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --target x86_64-unknown-linux-musl")), Ok(()));
        assert_eq!(decide(&v2, &line("--crate-name a a.rs --target aarch64-unknown-linux-musl")), Ok(()));
        for target in [
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-musl",
            "aarch64-pc-windows-msvc",
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            assert!(plugin_compiles_target(target), "plugin_compiles_target({target})");
        }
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
        assert_eq!(decide(&x86, &line("--crate-name proc_macro a.rs --crate-type lib")), Ok(()));
        let x86_linux = handoff(&[("__WHIZZLER_TC_HOST", "x86_64-unknown-linux-gnu")]);
        assert_eq!(decide(&x86_linux, &line("--crate-name proc_macro a.rs --crate-type lib")), Ok(()));
        let x86_musl = handoff(&[("__WHIZZLER_TC_HOST", "x86_64-unknown-linux-musl")]);
        assert_eq!(decide(&x86_musl, &line("--crate-name proc_macro a.rs --crate-type lib")), Ok(()));
        let x86_win = handoff(&[("__WHIZZLER_TC_HOST", "x86_64-pc-windows-msvc"), ("__WHIZZLER_GEN_ENGINE", "whizzler-v2:aa")]);
        assert_eq!(decide(&x86_win, &line("--crate-name proc_macro a.rs --crate-type lib")), Ok(()));
    }
}
