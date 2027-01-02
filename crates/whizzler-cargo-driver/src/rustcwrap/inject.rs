//! What the wrapper adds to a unit (§2.4 step 5, §3.2.4, §4.3, §4.7): flags on top of
//! Cargo's arguments and the per-unit environment of the compiler.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use wz_runtime::conductor::env_registry::{lookup, Readers};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::rustcwrap::backend_choice::UnitPlace;
use crate::rustcwrap::invocation::RustcLine;
use crate::rustcwrap::remap::UnitRelocation;
use crate::rustcwrap::route::{Handoff, NightlyGate};
use crate::seams::UnitShape;

/// Per-unit variables the wrapper owns; inherited copies are always dropped first.
const PER_UNIT_VARS: [&str; 5] = [names::LTO_STASH, names::LTO_STASH_ID, names::LTO_SKIP, names::LIBS_LAZY_ONE, names::CLOCK_RUN_ID];

/// The default host-macro optimisation level.
const HOST_MACRO_OPT_DEFAULT: &str = "1";

/// A unit as the compiler will see it.
#[derive(Clone, Debug, Default)]
pub struct UnitDress {
    /// Every injected flag, in order, appended after Cargo's arguments.
    pub flags: Vec<String>,
    /// Non-UTF-8 injected flags (such as a non-UTF-8 `-Zcodegen-backend=<path>`) so they
    /// are never silently dropped when spawning rustc.
    pub os_flags: Vec<OsString>,
    /// The injected flags that enter the unit key (no `-Zthreads`, no plugin path).
    pub keyed_flags: Vec<String>,
    /// Policy tags that enter the unit key.
    pub tags: Vec<&'static str>,
    /// The compiler's environment.
    pub env: ConductorEnv,
    /// A linker redirect was added (the unit is then never stored).
    pub redirected: bool,
}

/// What `dress_unit` needs besides the parsed line.
pub struct DressInputs<'a> {
    pub handoff: &'a Handoff,
    pub line: &'a RustcLine,
    pub place: &'a UnitPlace<'a>,
    pub plugin_unit: bool,
    pub relocation: &'a UnitRelocation,
    pub timings_tag: Option<&'a str>,
}

/// Environment override for direct `rustc` `-Zthreads` parallelism.
pub const RUSTC_THREADS_ENV: &str = "WHIZZLER_RUSTC_THREADS";

/// Unstable flag injected for dev/test `-O0` early-cutoff library crates so rustc never
/// serializes unhashed non-`#[inline]` MIR bodies into `.rmeta`.
pub const DEV_EARLY_CUTOFF_FLAG: &str = "-Zcross-crate-inline-threshold=never";

/// Unstable flag paired with [`DEV_EARLY_CUTOFF_FLAG`] on rustc 1.101+ (where
/// `-Zmetadata-crate-hash` defaults to `yes`) so `.rmeta` encodes `tcx.crate_hash(LOCAL_CRATE)`
/// from our `dev_cutoff` provider instead of bypassing it with a body-sensitive metadata hash.
pub const DEV_EARLY_CUTOFF_NO_META_HASH_FLAG: &str = "-Zmetadata-crate-hash=no";

/// Front-end-only variables §3.2.4 strips from plugin units by name: relocation-off,
/// the host-macro defaults, and driver-only cold-pool/threading/shelving switches.
const FRONT_END_ONLY: [&str; 13] = [
    names::COLD_DEV_DEPS,
    names::REMAP_OFF,
    names::MACRO_FORCE,
    names::MACRO_OFF,
    names::ZYGOTE_FULL_THROTTLE,
    RUSTC_THREADS_ENV,
    crate::pool::berth::POOL_WORKERS_ENV,
    "WHIZZLER_ASYNC_SHELVE",
    crate::frontdesk::shelf_worker::SHELF_SOCK_ENV,
    names::CRITPATH,
    names::EARLY_START,
    names::CRITPATH_FILE,
    names::DEPOT_EMPTY,
];

fn explicit_zthreads_override(base: &ConductorEnv) -> Option<u32> {
    base.text(RUSTC_THREADS_ENV)
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
        .or_else(|| {
            base.text(names::CPU_FRONTEND)
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|&n| n > 0)
        })
}

fn nightly_gate_allows(handoff: &Handoff, plugin_unit: bool) -> bool {
    handoff.nightly == NightlyGate::Open || (plugin_unit && handoff.nightly == NightlyGate::PluginUnits)
}

fn mir_inliner_requested(line: &RustcLine) -> bool {
    line.unstable.iter().any(|z| {
        matches!(z.as_str(), "inline-mir" | "inline-mir=yes" | "inline-mir=y" | "inline-mir=true" | "inline-mir=on")
            || z.strip_prefix("mir-opt-level=").and_then(|v| v.parse::<u8>().ok()).is_some_and(|lvl| lvl >= 3)
            || z.strip_prefix("mir-enable-passes=").is_some_and(|list| list.split(',').any(|p| p.trim() == "+Inline"))
    })
}

/// Layer-3 release & soundness isolation gate for dev/test-only `-O0` Cargo `.rmeta` early cutoff.
pub fn dev_early_cutoff_eligible(
    handoff: &Handoff,
    line: &RustcLine,
    place: &UnitPlace<'_>,
    plugin_unit: bool,
    base: &ConductorEnv,
) -> bool {
    if !plugin_unit || !nightly_gate_allows(handoff, plugin_unit) {
        return false;
    }
    if !handoff.dev_early_cutoff
        || !base.text(names::DEV_EARLY_CUTOFF).is_none_or(wz_runtime::keyword_flag_default_on)
    {
        return false;
    }
    if place.host_side
        || line.makes_macro_lib()
        || line.is_setup_script()
        || line.test_harness
        || !line.only_rlib()
        || !line.emits_link()
    {
        return false;
    }
    if line.opt_level().is_some_and(|o| o != "0")
        || base.text("WHIZZLER_OPT_LEVEL").is_some_and(|v| !matches!(v.trim(), "" | "0"))
        || line.wants_whole_lto()
        || handoff.lto_auto
        || crate::frontdesk::plan::user_lto_is_active(base.text(names::LTO))
    {
        return false;
    }
    // Debug `-O0` units are hard-excluded from `WHIZZLER_PGO` (`apply_pgo_env` strips
    // `WHIZZLER_PGO*` from child env), so only explicit rustc `-C profile-*` flags opt out here.
    !(line.has_knob("prefer-dynamic")
        || line.has_knob("profile-generate")
        || line.has_knob("profile-use")
        || line.has_knob("profile-sample-use")
        || line.has_unstable("cross-crate-inline-threshold")
        || line.has_unstable("metadata-crate-hash")
        || line.has_unstable("always-encode-mir")
        || line.has_unstable("hint-mostly-unused")
        || mir_inliner_requested(line))
}

/// Replaces any driver-injected `-Zthreads=...` entry in `flags` (preserving zero duplicates),
/// appending `-Zthreads=<n>` when `n > 1` or removing it when `n <= 1`.
pub fn set_injected_zthreads(flags: &mut Vec<String>, n: u32) {
    flags.retain(|f| !f.starts_with("-Zthreads="));
    if n > 1 {
        flags.push(format!("-Zthreads={n}"));
    }
}

/// Resolves the dynamic `-Zthreads` setting for a direct `rustc` invocation based on live
/// `active_units` and `host_cpus`. Returns `None` when nightly flags are disallowed or the
/// user explicitly passed `-Zthreads` on the command line (leaving Cargo's args untouched).
pub fn resolve_direct_zthreads(
    handoff: &Handoff,
    line: &RustcLine,
    base_env: &ConductorEnv,
    plugin_unit: bool,
    active_units: usize,
    host_cpus: usize,
) -> Option<u32> {
    if !nightly_gate_allows(handoff, plugin_unit) || line.has_unstable("threads") {
        return None;
    }
    if let Some(pinned) = explicit_zthreads_override(base_env) {
        return Some(pinned);
    }
    if base_env.get(names::CPU_QOS).is_some() || handoff.zthreads.is_none() || handoff.zthreads == Some(1) {
        return handoff.zthreads;
    }
    if let Some(wide) = super::cold::cold_debug_zthreads_for(base_env, line, host_cpus) {
        return Some(wide);
    }
    Some(crate::budget::dynamic_direct_zthreads(active_units, host_cpus))
}

/// Resolves `-Zthreads` for a pooled `whizzlerd-v2` request (`Lane::Many`).
pub fn resolve_pool_zthreads(
    handoff: &Handoff,
    line: &RustcLine,
    base_env: &ConductorEnv,
    plugin_unit: bool,
) -> Option<u32> {
    if !nightly_gate_allows(handoff, plugin_unit) || line.has_unstable("threads") {
        return None;
    }
    if let Some(pinned) = explicit_zthreads_override(base_env) {
        return Some(pinned);
    }
    let z = handoff.zthreads?;
    if z <= 1 {
        return Some(z);
    }
    let is_cold = base_env.get(names::TREE_COLD).is_some() || base_env.get(names::TREE_FRESH).is_some();
    if is_cold {
        Some(super::cold::cold_debug_zthreads_for(base_env, line, super::host_logical_cpus()).unwrap_or(crate::budget::POOL_WIDE_ZTHREADS))
    } else {
        Some(z.clamp(2, 3))
    }
}

/// True when §3.2.4 keeps this variable away from a plugin unit: a named front-end-only
/// variable, or a registered binary-owned name the plugin neither reads nor knows (it
/// would turn the LTO object cache off). Everything the compiler reads, every
/// LTO-cache-safe name and every unregistered name reaches rustc unchanged.
fn kept_from_plugin(name: &OsStr) -> bool {
    let Some(name) = name.to_str() else { return false };
    if FRONT_END_ONLY.contains(&name) {
        return true;
    }
    lookup(name).is_some_and(|var| !var.lto_cache_safe && !var.readers.contains(Readers::COMPILER))
}

pub fn dress_unit(inputs: &DressInputs<'_>, base: &ConductorEnv) -> UnitDress {
    let DressInputs { handoff, line, place, plugin_unit, relocation, .. } = *inputs;
    let mut dress = UnitDress { env: base.clone(), ..UnitDress::default() };
    for var in PER_UNIT_VARS {
        dress.env.remove(var);
    }
    let push = |dress: &mut UnitDress, flag: String, keyed: bool| {
        if keyed {
            dress.keyed_flags.push(flag.clone());
        }
        dress.flags.push(flag);
    };

    if plugin_unit && let Some(plugin) = handoff.plugin.as_deref() {
        match plugin.to_str() {
            Some(text) => push(&mut dress, format!("-Zcodegen-backend={text}"), false),
            None => {
                let mut raw = OsString::from("-Zcodegen-backend=");
                raw.push(plugin.as_os_str());
                dress.os_flags.push(raw);
            }
        }
    }
    for remap in &relocation.remaps {
        push(&mut dress, remap.clone(), true);
    }
    if relocation.relocated {
        dress.tags.push("relocated");
    }
    let nightly_ok = nightly_gate_allows(handoff, plugin_unit);
    let initial_zthreads = explicit_zthreads_override(base).or(handoff.zthreads);
    if let Some(n) = initial_zthreads.filter(|n| *n > 1)
        && nightly_ok
        && !line.has_unstable("threads")
    {
        push(&mut dress, format!("-Zthreads={n}"), false);
    }
    if plugin_unit && place.host_side && !line.is_setup_script() && line.opt_level().is_none() {
        let opt = handoff.macro_opt.as_deref().unwrap_or(HOST_MACRO_OPT_DEFAULT);
        push(&mut dress, format!("-Copt-level={opt}"), true);
    }
    if plugin_unit && handoff.compile_std && line.opt_level() == Some("3") && sysroot_crate(line) {
        push(&mut dress, "-Copt-level=2".to_string(), true);
    }
    let host = handoff.host.as_deref().unwrap_or("");
    let target = place.target;
    let zig_or_lld = is_zig_or_lld_linker(line, base);
    if target.contains("-linux-musl") && !host.contains("-linux-") && !line.user_linker() && line.links_artifact() {
        push(&mut dress, "-Clinker=rust-lld".to_string(), true);
    } else if target.contains("-linux-gnu")
        && !host.is_empty()
        && target != host
        && !line.user_linker()
        && line.links_artifact()
        && let Some(driver) = find_cross_gnu_linker(target, base)
    {
        push(&mut dress, format!("-Clinker={driver}"), true);
    }
    if (target.ends_with("-windows-gnu") || target.ends_with("-windows-gnullvm"))
        && !host.contains("-windows-")
        && !line.user_linker()
        && !line.has_knob("linker-flavor")
        && line.links_artifact()
    {
        push(&mut dress, "-Clinker=rust-lld".to_string(), true);
        push(&mut dress, "-Clinker-flavor=ld.lld".to_string(), true);
    }
    let fast_linker = base.text(names::FAST_LINKER);
    let apple_link = host.contains("-apple-darwin") && target.contains("-apple-darwin") && line.links_artifact();
    let direct_ld64 = if zig_or_lld || matches!(fast_linker, Some("system" | "lld")) {
        None
    } else {
        direct_macos_ld64_eligible(host, target, line, base)
    };
    let user_has_oso_prefix = line.words.iter().any(|w| w.contains("-oso_prefix"));
    if apple_link
        && !zig_or_lld
        && !user_has_oso_prefix
        && (relocation.relocated || (handoff.remap && line.user_remap))
        && let Some(yard) = handoff.yard.as_deref()
    {
        // Use the canonical yard path when available (e.g. `/private/tmp/...` on macOS) so
        // ld64 strips `N_OSO` prefixes even when Cargo's `trim-paths` sets `line.user_remap`.
        let resolved = std::fs::canonicalize(yard).unwrap_or_else(|_| yard.to_path_buf());
        if let Some(yard_str) = resolved.to_str() {
            let prefix = format!("{}/", yard_str.trim_end_matches('/'));
            if direct_ld64.is_some() {
                push(&mut dress, "-Clink-arg=-oso_prefix".to_string(), false);
                push(&mut dress, format!("-Clink-arg={prefix}"), false);
            } else if !yard_str.contains(',') {
                // Skip if `yard` contains `,` (which splits `-Wl,` arguments).
                push(&mut dress, format!("-Clink-arg=-Wl,-oso_prefix,{prefix}"), false);
            }
        }
    }
    if apple_link && !zig_or_lld && line.makes_macro_lib() && let Some(stem) = line.artifact_stem() {
        if direct_ld64.is_some() {
            push(&mut dress, "-Clink-arg=-install_name".to_string(), true);
            push(&mut dress, format!("-Clink-arg=@rpath/lib{stem}.dylib"), true);
        } else {
            push(&mut dress, format!("-Clink-arg=-Wl,-install_name,@rpath/lib{stem}.dylib"), true);
        }
    }
    let user_has_dead_strip = line.words.iter().any(|w| {
        w.split([',', '=', ' '])
            .any(|tok| matches!(tok.trim_matches(['"', '\'']), "-dead_strip" | "-no_dead_strip"))
    });
    let user_keeps_dead_code = line.has_knob("link-dead-code")
        && line
            .knob("link-dead-code")
            .is_none_or(|v| !matches!(v, "n" | "no" | "off" | "false"));
    if plugin_unit
        && apple_link
        && !zig_or_lld
        && line.yields_exe()
        && line.opt_level().is_some_and(|o| o != "0")
        && !user_has_dead_strip
        && !user_keeps_dead_code
    {
        if direct_ld64.is_some() {
            push(&mut dress, "-Clink-arg=-dead_strip".to_string(), true);
        } else {
            push(&mut dress, "-Clink-arg=-Wl,-dead_strip".to_string(), true);
        }
    }
    if direct_ld64.is_some()
        && let Some((minos, sdk_ver)) = resolve_direct_ld64_platform_version(line, base, direct_ld64.as_deref())
    {
        // `rustc -Clinker-flavor=ld` passes `-platform_version macos <minos> <minos>`,
        // stamping `sdk = minos` (e.g. `11.0`) instead of the host macOS SDK version.
        // On modern macOS, `libmalloc` gates `xzone_malloc` on `dyld_program_sdk_at_least`,
        // so stamping the real SDK version from `SDKSettings.json` matches `clang` linking.
        push(&mut dress, "-Clink-arg=-platform_version".to_string(), false);
        push(&mut dress, "-Clink-arg=macos".to_string(), false);
        push(&mut dress, format!("-Clink-arg={minos}"), false);
        push(&mut dress, format!("-Clink-arg={sdk_ver}"), false);
    }
    if line.links_artifact() && line.yields_exe() && !zig_or_lld {
        let shape = UnitShape {
            target,
            host,
            // §2.5: never build scripts; LLVM units have no deltas to patch in.
            dev_exe: plugin_unit && !line.is_setup_script() && line.opt_level().is_none_or(|o| o == "0"),
            user_linker: line.user_linker(),
            opt: line.opt_level().is_some_and(|o| o != "0"),
            stripped: line.knob("strip").is_some_and(|s| s != "none"),
        };
        if let Some(redirect) = crate::splice::redirect_for_with_ld64(&shape, base, direct_ld64.as_deref()) {
            for flag in redirect.rustc_args {
                push(&mut dress, flag, true);
            }
            for (k, v) in redirect.env {
                dress.env.set(k, v);
            }
            dress.redirected = true;
        }
        // Phase 1 dev-only live-dispatch agent link hook: when `WHIZZLER_LIVE_DISPATCH=1`
        // is active on a `-O0` executable, link `libwhizzler_core` so its constructor starts
        // the `WHIZZLER_PATCH_SOCK` loader thread in unmodified Rust binaries.
        if shape.dev_exe && base.text("WHIZZLER_LIVE_DISPATCH").is_some_and(wz_runtime::keyword_flag_is_on) {
            dress.tags.push("live-dispatch");
            let core_leaf = if apple_link { "libwhizzler_core.dylib" } else { "libwhizzler_core.so" };
            let core_dir = base
                .text("WHIZZLER_CORE_LIB")
                .map(PathBuf::from)
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .or_else(|| handoff.plugin.as_deref().and_then(Path::parent).map(Path::to_path_buf));
            if let Some(dir) = core_dir.filter(|d| d.join(core_leaf).is_file())
                && let Some(dir_str) = dir.to_str()
                && !dir_str.contains(',')
            {
                push(&mut dress, format!("-Clink-arg=-L{dir_str}"), true);
                if apple_link {
                    if direct_ld64.is_some() {
                        push(&mut dress, "-Clink-arg=-needed-lwhizzler_core".to_string(), true);
                        push(&mut dress, "-Clink-arg=-rpath".to_string(), false);
                        push(&mut dress, format!("-Clink-arg={dir_str}"), false);
                    } else {
                        push(&mut dress, "-Clink-arg=-Wl,-needed-lwhizzler_core".to_string(), true);
                        push(&mut dress, format!("-Clink-arg=-Wl,-rpath,{dir_str}"), false);
                    }
                } else if target.contains("-linux-") {
                    push(
                        &mut dress,
                        "-Clink-arg=-Wl,--no-as-needed,-lwhizzler_core,--as-needed".to_string(),
                        true,
                    );
                    push(&mut dress, format!("-Clink-arg=-Wl,-rpath,{dir_str}"), false);
                }
            }
        }
    }
    // Non-macOS / explicit fast linker injection (`wild`, `mold`, `lld`, `lld-link`, and
    // auto-detected Linux/MSVC fast linkers on non-splice links) when the user did not
    // specify an explicit `-Clinker` or `-Clinker-flavor`.
    if !dress.redirected && line.links_artifact() && !line.user_linker() && !line.has_knob("linker-flavor") {
        match fast_linker {
            Some("wild" | names::FAST_LINKER_AUTO_WILD) if host.contains("-linux-") && target == host => {
                push(&mut dress, "-Clink-arg=-fuse-ld=wild".to_string(), true);
            }
            Some("mold" | names::FAST_LINKER_AUTO_MOLD) if host.contains("-linux-") && target == host => {
                push(&mut dress, "-Clink-arg=-fuse-ld=mold".to_string(), true);
            }
            Some("lld" | names::FAST_LINKER_AUTO_LLD) if host.contains("-linux-") && target == host => {
                push(&mut dress, "-Clink-arg=-fuse-ld=lld".to_string(), true);
            }
            Some("lld") if target == host => {
                if host.contains("-apple-darwin") {
                    push(&mut dress, "-Clinker=ld64.lld".to_string(), true);
                    push(&mut dress, "-Clinker-flavor=ld64.lld".to_string(), true);
                } else if host.ends_with("-windows-gnu") || host.ends_with("-windows-gnullvm") {
                    push(&mut dress, "-Clinker=rust-lld".to_string(), true);
                    push(&mut dress, "-Clinker-flavor=ld.lld".to_string(), true);
                }
            }
            Some("lld-link" | names::FAST_LINKER_AUTO_LLD_LINK)
                if target.ends_with("-windows-msvc") && target == host =>
            {
                // Use stable `-Clinker-flavor=msvc` with `lld-link`: `-Clinker-flavor=msvc-lld`
                // is unstable (rejected on stable rustc without `-Z unstable-options`, breaking
                // build scripts), and `-Clinker-flavor=lld-link` passes `-flavor link` which
                // standalone `lld-link` rejects.
                push(&mut dress, "-Clinker=lld-link".to_string(), true);
                push(&mut dress, "-Clinker-flavor=msvc".to_string(), true);
            }
            _ => {}
        }
    }
    if super::inflight_client::should_inject_cold_leaf_cgu1(line, base, plugin_unit) {
        push(&mut dress, "-Ccodegen-units=1".to_string(), true);
    }
    // Fail-closed opt-in dev-dylib (`-Cprefer-dynamic`) for eligible `-O0` third-party registry libs.
    if base.text(names::DEV_DYLIB_ACTIVE) == Some("1")
        && !line.has_knob("prefer-dynamic")
        && !place.host_side
    {
        let manifest_dir = base.present_value(names::CARGO_MANIFEST_DIR).map(std::path::Path::new);
        let cargo_home = crate::frontdesk::aliases::cargo_home_of(base);
        if crate::frontdesk::plan::dev_dylib_eligible_for_unit(
            manifest_dir,
            cargo_home.as_deref(),
            line.opt_level(),
            &line.crate_types,
            line.is_setup_script(),
            line.user_linker(),
        ) {
            push(&mut dress, "-Cprefer-dynamic".to_string(), true);
        }
    }
    // Layer-3 release/LTO/host isolation gate for dev-only -O0 Cargo .rmeta early cutoff.
    let dev_cutoff_active = dev_early_cutoff_eligible(handoff, line, place, plugin_unit, base)
        && !dress.flags.iter().any(|f| f == "-Cprefer-dynamic");
    // Cargo treats registry/git sources as immutable. Only editable crates benefit
    // from a separate HIR walk to keep the interface hash stable across body edits.
    // Retain the normal per-unit gates, including user-supplied rustc overrides.
    if dev_cutoff_active && base.text(names::COLD_DEV_DEPS) == Some("1")
        && base.text(names::GEN_TIER) == Some("dev")
        && base.text(names::TREE_COLD) == Some("1")
        && base.get(names::DEV_EARLY_CUTOFF).is_none()
        && !line.has_knob("instrument-coverage") && !line.incremental()
        && line.cap_lints.as_deref() == Some("allow")
        && super::fast_deps::is_immutable_dep_checkout(line, base)
    {
        dress.env.set(names::DEV_EARLY_CUTOFF, "0");
        dress.tags.push(super::cold::STOCK_METADATA);
    } else if dev_cutoff_active {
        push(&mut dress, DEV_EARLY_CUTOFF_FLAG.to_string(), true);
        if crate::rustcwrap::route::rustc_supports_metadata_crate_hash(handoff.release.as_deref()) {
            push(&mut dress, DEV_EARLY_CUTOFF_NO_META_HASH_FLAG.to_string(), true);
        }
        if dress.env.text(names::DEV_EARLY_CUTOFF).is_some_and(wz_runtime::keyword_flag_default_on) {
            dress.env.remove(names::DEV_EARLY_CUTOFF);
        }
    } else if dress.env.text(names::DEV_EARLY_CUTOFF).is_some_and(wz_runtime::keyword_flag_default_on)
        || line.opt_level().is_some_and(|o| o != "0")
        || line.wants_whole_lto()
        || handoff.lto_auto
        || crate::frontdesk::plan::user_lto_is_active(base.text(names::LTO))
        || place.host_side
        || line.makes_macro_lib()
        || line.is_setup_script()
    {
        dress.env.remove(names::DEV_EARLY_CUTOFF);
    }
    #[cfg(target_os = "macos")]
    if !dress.redirected {
        if let Some(ref ld) = direct_ld64 {
            // Invoke Xcode/CLT `ld64` directly, bypassing the `clang` driver completely.
            // `rustc -Clinker-flavor=ld` already emits `-lSystem -lc -lm -arch arm64
            // -platform_version macos ... -syslibroot <sdk>`, so we do not duplicate
            // `-lSystem` or `-syslibroot`. Kept unkeyed (matching default `cc` behavior
            // where `explicit-linker` stays `0`) so depot keys remain portable.
            if let Some(ld_str) = ld.to_str() {
                push(&mut dress, format!("-Clinker={ld_str}"), false);
                push(&mut dress, "-Clinker-flavor=ld".to_string(), false);
            }
        } else if apple_link
            && !line.user_linker()
            && !line.has_knob("linker-flavor")
            && let Some(linker) = base.present_value(names::MACOS_LINKER).and_then(|v| v.to_str())
            && is_executable_file(Path::new(linker))
        {
            // Bypass `whizzler cc-alias` and `/usr/bin/cc` (`xcrun`) by invoking the resolved
            // Xcode/CLT `clang` directly. Kept unkeyed (matching default `cc` behavior where
            // `explicit-linker` stays `0`) so depot keys remain portable across Xcode paths.
            push(&mut dress, format!("-Clinker={linker}"), false);
        }
    }

    if plugin_unit {
        let strip: Vec<_> = dress
            .env
            .pairs()
            .into_iter()
            .map(|(k, _)| k)
            .filter(|k| kept_from_plugin(k))
            .collect();
        for name in strip {
            if let Some(name) = name.to_str() {
                dress.env.remove(name);
            }
        }
        if let Some(tag) = inputs.timings_tag {
            dress.env.set(names::CLOCK_RUN_ID, tag);
        }
        if handoff.nightly == NightlyGate::PluginUnits && base.present_value(names::RUSTC_BOOTSTRAP).is_none() {
            dress.env.set(names::RUSTC_BOOTSTRAP, "1");
        }
        if dress.env.get(names::CACHE_DIR).is_none()
            && let Some(root) = handoff.cache_root.as_deref()
        {
            dress.env.set(names::CACHE_DIR, whizzler_depot::Depot::at(root.to_path_buf()).mono_dir());
        }
    }
    crate::rustcwrap::backend_choice::apply_pgo_env(handoff, line, place, &mut dress.env);
    crate::rustcwrap::fast_deps::apply_fast_deps_skip(handoff, line, place, plugin_unit, base, &mut dress);
    dress
}

/// True when the active linker is Zig (`zig`, `zigcc`, `cargo-zigbuild`) or LLD
/// (`lld`, `ld.lld`, `ld64.lld`, `rust-lld`, `-fuse-ld=lld`), so Apple ld64-only
/// flags (`-oso_prefix`, `-dead_strip`, `-headerpad`, `-install_name`) must be guarded.
pub(crate) fn is_zig_or_lld_linker(line: &RustcLine, base: &ConductorEnv) -> bool {
    let mentions_zig_or_lld = |raw: &str| {
        let lower = raw.to_ascii_lowercase();
        let leaf = std::path::Path::new(&lower)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&lower);
        leaf == "zig"
            || leaf == "zigcc"
            || leaf.starts_with("zig-")
            || leaf.contains("zigbuild")
            || leaf == "lld"
            || leaf == "ld.lld"
            || leaf == "ld64.lld"
            || leaf == "rust-lld"
            || leaf == "lld-link"
            || lower.contains("-fuse-ld=lld")
            || lower.contains("ld64.lld")
            || lower.contains("rust-lld")
    };
    if line.knob("linker").is_some_and(mentions_zig_or_lld) {
        return true;
    }
    if line.knob("linker-flavor").is_some_and(|f| f.to_ascii_lowercase().contains("lld")) {
        return true;
    }
    if line.words.iter().any(|w| mentions_zig_or_lld(w)) {
        return true;
    }
    if base.text(names::FAST_LINKER).is_some_and(|v| matches!(v, "lld" | "lld-link")) {
        return true;
    }
    if base
        .text(names::LINKER)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "lld" | "lld-link"))
    {
        return true;
    }
    false
}
/// Probes `PATH` in `env` for a target-specific GNU cross-compiler driver when
/// cross-linking a `-linux-gnu` target. Never injects bare `rust-lld` without a glibc sysroot.
fn find_cross_gnu_linker(target: &str, env: &ConductorEnv) -> Option<&'static str> {
    let driver = match target {
        "aarch64-unknown-linux-gnu" => "aarch64-linux-gnu-gcc",
        "x86_64-unknown-linux-gnu" => "x86_64-linux-gnu-gcc",
        _ => return None,
    };
    let path_var = env.present_value("PATH")?;
    for dir in std::env::split_paths(path_var) {
        let candidate = dir.join(driver);
        if is_executable_on_path(&candidate) {
            return Some(driver);
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{driver}.exe"));
            if is_executable_on_path(&exe) {
                return Some(driver);
            }
        }
    }
    None
}

fn is_executable_on_path(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
    }
    #[cfg(not(unix))]
    {
        std::fs::metadata(path).is_ok_and(|m| m.is_file())
    }
}

/// A standard-library crate built from the sysroot sources (`-Zbuild-std`).
fn sysroot_crate(line: &RustcLine) -> bool {
    line.input.as_deref().is_some_and(|i| i.contains("/lib/rustlib/src/rust/library/") || i.contains("\\lib\\rustlib\\src\\rust\\library\\"))
}

#[cfg(target_os = "macos")]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_absolute()
        && std::fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
}

#[cfg(target_os = "macos")]
fn is_valid_macos_sdk_dir(path: &Path) -> bool {
    path.is_absolute()
        && path.is_dir()
        && (path.join("SDKSettings.json").is_file() || path.join("SDKSettings.plist").is_file())
}

#[cfg(target_os = "macos")]
fn is_valid_apple_version(ver: &str) -> bool {
    let mut parts = ver.split('.');
    let mut count = 0usize;
    for p in &mut parts {
        if p.is_empty() || p.len() > 4 || !p.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        count += 1;
    }
    (2..=3).contains(&count)
}

#[cfg(target_os = "macos")]
fn sdk_dir_from_ld_path(ld: &Path) -> Option<PathBuf> {
    for anc in ld.ancestors() {
        let xcode_sdk = anc.join("Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk");
        if is_valid_macos_sdk_dir(&xcode_sdk) {
            return Some(xcode_sdk);
        }
        let clt_sdk = anc.join("SDKs/MacOSX.sdk");
        if is_valid_macos_sdk_dir(&clt_sdk) {
            return Some(clt_sdk);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn read_sdk_version_from_dir(sdk_dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(sdk_dir.join("SDKSettings.json")).ok()?;
    let parsed: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let ver = parsed.get("Version")?.as_str()?.trim();
    is_valid_apple_version(ver).then(|| ver.to_string())
}

#[cfg(not(target_os = "macos"))]
fn resolve_direct_ld64_platform_version(
    _line: &RustcLine,
    _env: &ConductorEnv,
    _ld: Option<&Path>,
) -> Option<(String, String)> {
    None
}

#[cfg(target_os = "macos")]
fn resolve_direct_ld64_platform_version(
    line: &RustcLine,
    env: &ConductorEnv,
    ld: Option<&Path>,
) -> Option<(String, String)> {
    let user_set_platform = line.words.iter().any(|w| {
        w.contains("-platform_version")
            || w.contains("-macos_version_min")
            || w.contains("-macosx_version_min")
            || w.contains("-sdk_version")
    }) || line.codegen.iter().any(|(k, v)| {
        k == "link-arg"
            && v.as_deref().is_some_and(|s| {
                matches!(
                    s.trim(),
                    "-platform_version"
                        | "-macos_version_min"
                        | "-macosx_version_min"
                        | "-sdk_version"
                )
            })
    });
    if user_set_platform {
        return None;
    }
    macos_platform_version(env, ld)
}

#[cfg(target_os = "macos")]
pub(crate) fn macos_platform_version(
    env: &ConductorEnv,
    ld: Option<&Path>,
) -> Option<(String, String)> {
    let sdk_dir = env
        .present_value(names::SDKROOT)
        .or_else(|| env.present_value(names::CC_SDK))
        .map(PathBuf::from)
        .filter(|p| is_valid_macos_sdk_dir(p))
        .or_else(|| ld.and_then(sdk_dir_from_ld_path))?;
    let sdk_ver = read_sdk_version_from_dir(&sdk_dir)?;
    let minos = env
        .text("MACOSX_DEPLOYMENT_TARGET")
        .map(str::trim)
        .filter(|v| is_valid_apple_version(v))
        .filter(|v| !cfg!(target_arch = "aarch64") || v.split('.').next().and_then(|m| m.parse::<u32>().ok()).is_none_or(|m| m >= 11))
        .unwrap_or("11.0.0")
        .to_string();
    Some((minos, sdk_ver))
}

#[cfg(target_os = "macos")]
fn is_cpp_or_runtime_native_lib(lib: &str) -> bool {
    let check = |name: &str| {
        matches!(name, "c++" | "stdc++" | "c++abi" | "libc++" | "libstdc++" | "libc++abi")
            || name.starts_with("clang_rt")
            || name.starts_with("libclang_rt")
            || name.starts_with("gcc")
            || name.starts_with("libgcc")
    };
    lib.split(':').any(check)
}

#[cfg(target_os = "macos")]
fn is_known_ld64_dash_f_flag(flag: &str) -> bool {
    matches!(
        flag,
        "-framework"
            | "-force_load"
            | "-fatal_warnings"
            | "-filelist"
            | "-final_output"
            | "-fixup_chains"
            | "-function_starts"
            | "-flat_namespace"
            | "-force_flat_namespace"
    )
}

#[cfg(target_os = "macos")]
fn is_clang_driver_only_link_flag(flag: &str) -> bool {
    let flag = flag.trim();
    flag.starts_with("--")
        || flag.starts_with("-g")
        || flag.starts_with("-W")
        || flag.starts_with("-Q")
        || flag.starts_with("-B")
        || flag.starts_with("-X")
        || flag.starts_with("-ccc-")
        || flag.starts_with("-m")
        || (flag.starts_with("-f") && !is_known_ld64_dash_f_flag(flag))
        || flag == "-coverage"
        || flag.starts_with("-stdlib=")
        || flag == "-nodefaultlibs"
        || flag == "-nostartfiles"
        || flag.starts_with("-nostdlib")
        || flag == "-nolibc"
        || flag.starts_with("-rtlib")
        || flag.starts_with("-unwindlib")
        || flag == "-no-canonical-prefixes"
        || flag == "-isysroot"
        || flag.starts_with("-isysroot=")
        || (flag.starts_with("-isysroot") && flag.len() > "-isysroot".len())
        || flag == "-iframework"
        || flag.starts_with("-iframework=")
        || flag == "-iframeworkwithsysroot"
        || flag.starts_with("-iframeworkwithsysroot=")
        || flag == "-target"
        || flag.starts_with("-target=")
        || flag == "-pthread"
        || flag == "-static"
        || flag == "-shared"
        || flag == "-dynamiclib"
        || flag == "-bundle"
        || flag == "-pie"
        || flag == "-no-pie"
        || flag == "-rdynamic"
        || flag == "-Zsanitizer"
        || flag.starts_with("-Zsanitizer=")
}

#[cfg(target_os = "macos")]
fn has_clang_driver_only_link_flag(line: &RustcLine) -> bool {
    if line.has_unstable("sanitizer") {
        return true;
    }
    if line
        .codegen
        .iter()
        .any(|(k, v)| k == "link-arg" && v.as_deref().is_some_and(is_clang_driver_only_link_flag))
    {
        return true;
    }
    line.words.iter().any(|w| {
        if w == "-Zsanitizer" || w.starts_with("-Zsanitizer=") {
            return true;
        }
        let extracted = w
            .strip_prefix("-Clink-arg=")
            .or_else(|| w.strip_prefix("-Clink_arg="))
            .or_else(|| w.strip_prefix("--codegen=link-arg="))
            .or_else(|| w.strip_prefix("--codegen=link_arg="))
            .or_else(|| w.strip_prefix("link-arg="))
            .or_else(|| w.strip_prefix("link_arg="));
        extracted.is_some_and(is_clang_driver_only_link_flag)
    })
}

/// Returns `Some(ld_path)` only when direct macOS `ld64` linking
/// (`-Clinker=<xcode ld> -Clinker-flavor=ld`) satisfies every safety invariant;
/// otherwise returns `None` so callers fall back seamlessly to the existing
/// Xcode `clang` + `-Wl,...` path.
pub(crate) fn direct_macos_ld64_eligible(
    host: &str,
    target: &str,
    line: &RustcLine,
    env: &ConductorEnv,
) -> Option<PathBuf> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (host, target, line, env);
        None
    }
    #[cfg(target_os = "macos")]
    {
        direct_macos_ld64_eligible_with_usr_local_lib(host, target, line, env, Path::new("/usr/local/lib"))
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn macos_ld_environment_supported(env: &ConductorEnv, usr_local_lib: &Path) -> bool {
    // clang honors extra library paths and toolchain choices that ld doesn't.
    env.present_value("TOOLCHAINS").is_none()
        && env.present_value("LIBRARY_PATH").is_none()
        && !usr_local_lib.is_dir()
        && env.present_value(names::SDKROOT).is_none_or(|raw| {
            raw.to_str().is_some() && is_valid_macos_sdk_dir(Path::new(raw))
        })
}

#[cfg(target_os = "macos")]
fn direct_macos_ld64_eligible_with_usr_local_lib(
    host: &str,
    target: &str,
    line: &RustcLine,
    env: &ConductorEnv,
    usr_local_lib: &Path,
) -> Option<PathBuf> {
    // 1. macOS arm64 host & target linking an artifact.
    if host != "aarch64-apple-darwin" || target != "aarch64-apple-darwin" || !line.links_artifact() {
        return None;
    }
    if !macos_ld_environment_supported(env, usr_local_lib) {
        return None;
    }
    // 2. Crate types strictly within `{bin, test, proc-macro, dylib}`.
    let crate_types_ok = if line.crate_types.is_empty() {
        line.test_harness
    } else {
        line.crate_types
            .iter()
            .all(|t| matches!(t.as_str(), "bin" | "test" | "proc-macro" | "dylib"))
    };
    if !crate_types_ok {
        return None;
    }
    // 3. No user linker / flavor / self-contained / bulk link-args overrides.
    if line.user_linker()
        || line.has_knob("linker-flavor")
        || line.has_knob("link-self-contained")
        || line.has_knob("link-args")
    {
        return None;
    }
    // 4. No C++ or compiler-runtime native libraries.
    if line.native_libs.iter().any(|(_, lib)| is_cpp_or_runtime_native_lib(lib)) {
        return None;
    }
    // 5. No clang-driver-only link flags or sanitizers.
    if has_clang_driver_only_link_flag(line) {
        return None;
    }
    // 6. Validated executable `__WHIZZLER_MACOS_LD`.
    let ld = env.present_value(names::MACOS_LD).and_then(|v| v.to_str()).map(PathBuf::from)?;
    if !is_executable_file(&ld) {
        return None;
    }
    Some(ld)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rustcwrap::backend_choice::{host_side, unit_target};
    use crate::rustcwrap::invocation::read_rustc_line;
    use crate::rustcwrap::route::read_handoff;
    use std::ffi::OsString;

    fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
        ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
    }

    fn handoff(host: &str, extra: &[(&str, &str)]) -> Handoff {
        let mut pairs = vec![
            ("__WHIZZLER_GEN_ENGINE", "whizzler:aa"),
            ("__WHIZZLER_GEN_DYLIB", "/p/libplugin.dylib"),
            ("__WHIZZLER_TC_HOST", host),
            ("__WHIZZLER_GEN_MACRO_EPOCH", "1"),
            ("__WHIZZLER_TC_BOOTSTRAP", "1"),
            ("__WHIZZLER_CPU_ZTHREADS", "4"),
            ("__WHIZZLER_TREE_YARD", "/w/target"),
            ("WHIZZLER_LTO", "auto"),
        ];
        pairs.extend_from_slice(extra);
        read_handoff(&env_of(&pairs)).unwrap()
    }

    fn dress(h: &Handoff, args: &str, plugin_unit: bool, relocated: bool, base: &ConductorEnv) -> UnitDress {
        let line = read_rustc_line(args.split_whitespace().map(str::to_string).collect()).unwrap();
        let place = UnitPlace { target: unit_target(h, &line), host_side: host_side(h, &line) };
        let relocation = UnitRelocation { relocated, remaps: vec!["--remap-path-prefix=/w=/whizzler-workspace".into()], ..Default::default() };
        let inputs = DressInputs {
            handoff: h,
            line: &line,
            place: &place,
            plugin_unit,
            relocation: &relocation,
            timings_tag: Some("t1"),
        };
        dress_unit(&inputs, base)
    }

    #[test]
    fn v2_uses_the_selected_plugin_with_pool_and_splice_enabled_and_without_v1_link_hooks() {
        let host = if cfg!(windows) { "x86_64-pc-windows-msvc" } else { "aarch64-apple-darwin" };
        let h_v1 = handoff(host, &[]);
        let h_v2 = handoff(host, &[("__WHIZZLER_GEN_ENGINE", "whizzler-v2:ab")]);
        assert!(!h_v2.pool_off && !h_v2.lazy_libs_off);
        let h_no_pool = handoff(
            host,
            &[("__WHIZZLER_GEN_ENGINE", "whizzler-v2:ab"), ("WHIZZLER_POOL_OFF", "1")],
        );
        assert!(h_no_pool.pool_off && !h_no_pool.lazy_libs_off);
        let h_eager = handoff(
            host,
            &[("__WHIZZLER_GEN_ENGINE", "whizzler-v2:ab"), ("WHIZZLER_LAZY_LIBS", "0")],
        );
        assert!(h_eager.lazy_libs_off);
        let exe_shape = UnitShape { target: host, host, dev_exe: true, user_linker: false, opt: false, stripped: false };
        let expected_redirect = crate::splice::redirect_for(&exe_shape);
        for kind in ["lib", "bin", "proc-macro"] {
            let args = format!("--crate-name example main.rs --crate-type {kind} --emit=link");
            let d_v1 = dress(&h_v1, &args, true, false, &ConductorEnv::default());
            let d_v2 = dress(&h_v2, &args, true, false, &ConductorEnv::default());
            assert!(d_v2.flags.iter().any(|f| f == "-Zcodegen-backend=/p/libplugin.dylib"));
            assert_eq!(d_v2.flags, d_v1.flags, "{kind}: v2 flags match v1");
            assert_eq!(d_v2.tags, d_v1.tags, "{kind}: v2 tags match v1");
            assert_eq!(d_v2.redirected, d_v1.redirected, "{kind}: v2 redirect matches v1");
            if kind == "bin" {
                assert_eq!(d_v2.redirected, expected_redirect.is_some());
                if let Some(redirect) = &expected_redirect {
                    for flag in &redirect.rustc_args {
                        assert!(d_v2.flags.contains(flag), "missing splice flag {flag} in {:?}", d_v2.flags);
                    }
                    for (k, v) in &redirect.env {
                        let key = k.to_str().expect("UTF-8 redirect env key");
                        assert_eq!(d_v2.env.get(key), Some(v.as_os_str()), "missing splice env {key}");
                    }
                }
            } else {
                assert!(!d_v2.redirected, "{kind} must not redirect");
            }
            for name in [names::LIBS_LAZY_ONE, names::LTO_SKIP, names::LTO_STASH, names::LTO_STASH_ID] {
                assert!(d_v2.env.get(name).is_none(), "{kind}: {name}");
            }
        }
    }

    #[test]
    fn plugin_units_on_stable_get_the_backend_bootstrap_and_threads() {
        let h = handoff("aarch64-apple-darwin", &[]);
        let base = env_of(&[("WHIZZLER_LTO", "auto"), ("WHIZZLER_STRICT", "1"), ("WHIZZLER_SPLICE_REPORT", "1"), ("__WHIZZLER_NO_LTO", "x")]);
        let d = dress(&h, "--crate-name a a.rs --crate-type lib", true, true, &base);
        assert_eq!(d.flags[0], "-Zcodegen-backend=/p/libplugin.dylib");
        assert!(d.flags.contains(&"-Zthreads=4".to_string()));
        assert!(!d.keyed_flags.iter().any(|f| f.starts_with("-Zthreads") || f.starts_with("-Zcodegen-backend")));
        assert_eq!(d.env.text("RUSTC_BOOTSTRAP"), Some("1"));
        assert_eq!(d.env.text("__WHIZZLER_LAZY_LIB"), None);
        assert_eq!(d.env.text("__WHIZZLER_NO_LTO"), None, "inherited per-unit variables are dropped");
        assert_eq!(d.env.text("__WHIZZLER_LTO_CACHE"), None);
        assert_eq!(d.env.text("__WHIZZLER_LTO_CACHE_ID"), None);
        assert_eq!(d.env.text("__WHIZZLER_TIMINGS_ID"), Some("t1"));
        for (name, _) in d.env.pairs() {
            assert!(!kept_from_plugin(&name), "{name:?} should have been stripped");
        }
        assert_eq!(d.tags, vec!["relocated"]);
    }

    #[test]
    fn plugin_units_keep_compiler_knobs_and_lose_only_front_end_variables() {
        let h = handoff("aarch64-apple-darwin", &[]);
        let kept = ["WHIZZLER_LTO_RAW", "WHIZZLER_DYLIB_LTO", "WHIZZLER_VERIFY", "WHIZZLER_STRICT", "WHIZZLER_GATE_UNREGISTERED"];
        let gone = ["WHIZZLER_REMAP_OFF", "WHIZZLER_MACRO_FORCE", "WHIZZLER_MACRO_OFF", "WHIZZLER_FAST_INSTALL_OFF"];
        let all_on: Vec<(&str, &str)> = kept.iter().chain(&gone).map(|name| (*name, "1")).collect();
        let d = dress(&h, "--crate-name a a.rs --crate-type lib", true, false, &env_of(&all_on));
        let seen: Vec<Option<&str>> = kept.iter().chain(&gone).map(|name| d.env.text(name)).collect();
        assert_eq!(seen[..kept.len()], [Some("1"); 5], "compiler knobs reach the plugin");
        assert_eq!(seen[kept.len()..], [None; 4], "front-end-only variables are stripped");
        // Every registered compiler-read variable survives.
        for var in wz_runtime::conductor::env_registry::REGISTRY {
            if var.readers.contains(Readers::COMPILER) {
                assert!(!kept_from_plugin(OsStr::new(var.name)), "{}", var.name);
            }
        }
    }

    #[test]
    fn llvm_units_on_stable_get_no_nightly_flags() {
        let h = handoff("aarch64-apple-darwin", &[]);
        let base = env_of(&[("WHIZZLER_STRICT", "1")]);
        let d = dress(&h, "--crate-name a a.rs --crate-type lib", false, false, &base);
        assert!(!d.flags.iter().any(|f| f.starts_with("-Z")), "{:?}", d.flags);
        assert_eq!(d.env.text("RUSTC_BOOTSTRAP"), None);
        assert_eq!(d.env.text("WHIZZLER_STRICT"), Some("1"), "LLVM units keep the environment");
        let nightly = handoff("aarch64-apple-darwin", &[("__WHIZZLER_TC_BOOTSTRAP", "nightly")]);
        assert!(dress(&nightly, "--crate-name a a.rs", false, false, &base).flags.contains(&"-Zthreads=4".to_string()));
        assert!(!dress(&nightly, "--crate-name a a.rs -Zthreads=2", false, false, &base).flags.contains(&"-Zthreads=4".to_string()));
    }

    #[test]
    fn budget_share_puts_dressed_units_on_the_parallel_lane() {
        use wz_runtime::conductor::driver_contract::wants_parallel_frontend;
        let lane_args = |zthreads: &str, args: &str| {
            let h = handoff("aarch64-apple-darwin", &[("__WHIZZLER_CPU_ZTHREADS", zthreads)]);
            let d = dress(&h, args, true, false, &env_of(&[]));
            let mut all: Vec<String> = args.split_whitespace().map(str::to_string).collect();
            all.extend(d.flags);
            all
        };
        assert!(wants_parallel_frontend(&lane_args("4", "--crate-name a a.rs --crate-type lib")));
        assert!(wants_parallel_frontend(&lane_args("2", "--crate-name a a.rs --crate-type lib")));
        assert!(!wants_parallel_frontend(&lane_args("1", "--crate-name a a.rs --crate-type lib")), "1 = serial lane");
        assert!(!wants_parallel_frontend(&lane_args("4", "--crate-name a a.rs -Zthreads=1")), "the user's flag wins");
    }

    #[test]
    fn host_units_get_macro_opt_and_no_lto_and_apple_link_args() {
        let h = handoff("aarch64-apple-darwin", &[]);
        let base = env_of(&[]);
        let pm = dress(&h, "--crate-name m m.rs --crate-type proc-macro -C extra-filename=-9", true, true, &base);
        let wanted = ["-Copt-level=1", "-Clink-arg=-Wl,-install_name,@rpath/libm-9.dylib", "-Clink-arg=-Wl,-oso_prefix,/w/target/"];
        let missing: Vec<&str> = wanted.into_iter().filter(|flag| !pm.flags.iter().any(|f| f == flag)).collect();
        assert!(missing.is_empty(), "missing {missing:?} in {:?}", pm.flags);
        assert_eq!((pm.env.text("__WHIZZLER_NO_LTO"), pm.env.text("__WHIZZLER_LAZY_LIB")), (None, None));
        let opt = dress(&h, "--crate-name m m.rs --crate-type proc-macro -C opt-level=3", true, true, &base);
        assert!(!opt.flags.iter().any(|f| f.starts_with("-Copt-level")), "the user's opt-level wins");
    }

    #[test]
    fn apple_link_emits_oso_prefix_even_when_cargo_trim_paths_sets_user_remap() {
        let h = handoff("aarch64-apple-darwin", &[("__WHIZZLER_TREE_REMAP", "1")]);
        let base = env_of(&[]);
        // Cargo `trim-paths = "all"` passes `--remap-path-prefix=...`, which sets `line.user_remap = true`
        // and leaves `relocation.relocated = false`. We must still emit `-Wl,-oso_prefix,<yard>/`.
        let d = dress(
            &h,
            "--crate-name omp_diff src/lib.rs --crate-type bin --emit=link --remap-path-prefix=/w=.",
            true,
            false,
            &base,
        );
        assert!(
            d.flags.contains(&"-Clink-arg=-Wl,-oso_prefix,/w/target/".to_string()),
            "expected -Wl,-oso_prefix even with user_remap: {:?}",
            d.flags
        );
        // When WHIZZLER_REMAP_OFF disables remap in handoff, do not emit -oso_prefix.
        let h_off = handoff("aarch64-apple-darwin", &[("__WHIZZLER_TREE_REMAP", "0")]);
        let d_off = dress(
            &h_off,
            "--crate-name omp_diff src/lib.rs --crate-type bin --emit=link --remap-path-prefix=/w=.",
            true,
            false,
            &base,
        );
        assert!(!d_off.flags.iter().any(|f| f.contains("-oso_prefix")), "{:?}", d_off.flags);
        // Skip if user args already pass -oso_prefix or yard contains a comma.
        let d_existing = dress(
            &h,
            "--crate-name omp_diff src/lib.rs --crate-type bin --emit=link -Clink-arg=-Wl,-oso_prefix,/custom/",
            true,
            true,
            &base,
        );
        assert!(!d_existing.flags.iter().any(|f| f.contains("-oso_prefix")), "{:?}", d_existing.flags);
        let h_comma = handoff("aarch64-apple-darwin", &[("__WHIZZLER_TREE_YARD", "/w/a,b/target")]);
        let d_comma = dress(
            &h_comma,
            "--crate-name omp_diff src/lib.rs --crate-type bin --emit=link",
            true,
            true,
            &base,
        );
        assert!(!d_comma.flags.iter().any(|f| f.contains("-oso_prefix")), "{:?}", d_comma.flags);
    }

    #[test]
    fn cross_linker_for_musl_off_linux() {
        let mac = handoff("aarch64-apple-darwin", &[]);
        let base = env_of(&[]);
        let d = dress(&mac, "--crate-name b b.rs --crate-type bin --target x86_64-unknown-linux-musl", true, false, &base);
        assert!(d.flags.contains(&"-Clinker=rust-lld".to_string()));
        let linux = handoff("x86_64-unknown-linux-gnu", &[]);
        let d = dress(&linux, "--crate-name b b.rs --crate-type bin --target x86_64-unknown-linux-musl", true, false, &base);
        assert!(!d.flags.contains(&"-Clinker=rust-lld".to_string()));
        let user = dress(&mac, "--crate-name b b.rs --crate-type bin --target x86_64-unknown-linux-musl -C linker=cc", true, false, &base);
        assert!(!user.flags.contains(&"-Clinker=rust-lld".to_string()));
    }

    #[test]
    fn cross_linker_for_linux_gnu_probes_path_driver() {
        let dir = crate::chores::burrow::scratch_den("inject-gnu-cross");
        let aarch64_gcc = dir.join("aarch64-linux-gnu-gcc");
        let x86_gcc = dir.join("x86_64-linux-gnu-gcc");
        std::fs::write(&aarch64_gcc, "#!/bin/sh\n").unwrap();
        std::fs::write(&x86_gcc, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for p in [&aarch64_gcc, &x86_gcc] {
                let mut perms = std::fs::metadata(p).unwrap().permissions();
                perms.set_mode(0o755);
                std::fs::set_permissions(p, perms).unwrap();
            }
        }
        let path_str = dir.to_str().unwrap();
        let with_tools = env_of(&[("PATH", path_str)]);
        let empty_path = env_of(&[("PATH", "")]);

        let linux_x64 = handoff("x86_64-unknown-linux-gnu", &[]);
        let d_a64 = dress(
            &linux_x64,
            "--crate-name b b.rs --crate-type bin --target aarch64-unknown-linux-gnu",
            true,
            false,
            &with_tools,
        );
        assert!(d_a64.flags.contains(&"-Clinker=aarch64-linux-gnu-gcc".to_string()), "{:?}", d_a64.flags);
        assert!(d_a64.keyed_flags.contains(&"-Clinker=aarch64-linux-gnu-gcc".to_string()));

        // Never inject bare rust-lld when GNU cross driver is absent from PATH.
        let d_missing = dress(
            &linux_x64,
            "--crate-name b b.rs --crate-type bin --target aarch64-unknown-linux-gnu",
            true,
            false,
            &empty_path,
        );
        assert!(!d_missing.flags.iter().any(|f| f.starts_with("-Clinker=")), "{:?}", d_missing.flags);

        // Native Linux x86_64 -> x86_64 (target == host) does not inject a cross driver.
        let d_native = dress(
            &linux_x64,
            "--crate-name b b.rs --crate-type bin --target x86_64-unknown-linux-gnu",
            true,
            false,
            &with_tools,
        );
        assert!(!d_native.flags.iter().any(|f| f.starts_with("-Clinker=")), "{:?}", d_native.flags);

        // Respect explicit user `-C linker=...` and non-linking rlibs.
        let d_user = dress(
            &linux_x64,
            "--crate-name b b.rs --crate-type bin --target aarch64-unknown-linux-gnu -C linker=custom-cc",
            true,
            false,
            &with_tools,
        );
        assert!(!d_user.flags.iter().any(|f| f.starts_with("-Clinker=")), "{:?}", d_user.flags);
        let d_rlib = dress(
            &linux_x64,
            "--crate-name b b.rs --crate-type lib --target aarch64-unknown-linux-gnu",
            true,
            false,
            &with_tools,
        );
        assert!(!d_rlib.flags.iter().any(|f| f.starts_with("-Clinker=")), "{:?}", d_rlib.flags);

        // Cross-compiling from macOS ARM64 to Linux x86_64 GNU picks x86_64-linux-gnu-gcc when present.
        let mac = handoff("aarch64-apple-darwin", &[]);
        let d_x64 = dress(
            &mac,
            "--crate-name b b.rs --crate-type bin --target x86_64-unknown-linux-gnu",
            true,
            false,
            &with_tools,
        );
        assert!(d_x64.flags.contains(&"-Clinker=x86_64-linux-gnu-gcc".to_string()), "{:?}", d_x64.flags);
    }

    #[test]
    fn apple_release_exe_gets_dead_strip_only_when_appropriate() {
        let mac = handoff("aarch64-apple-darwin", &[]);
        let base = env_of(&[]);
        let flag = "-Clink-arg=-Wl,-dead_strip".to_string();

        let rel_exe = dress(&mac, "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3", true, false, &base);
        assert!(rel_exe.flags.contains(&flag), "{:?}", rel_exe.flags);
        assert!(rel_exe.keyed_flags.contains(&flag), "{:?}", rel_exe.keyed_flags);

        let rel_test = dress(&mac, "--crate-name app src/lib.rs --test --emit=link -C opt-level=2", true, false, &base);
        assert!(rel_test.flags.contains(&flag), "{:?}", rel_test.flags);

        // Debug -O0, default opt, dylib, cdylib, proc-macro, non-plugin, and non-Apple stay untouched.
        for (h, args, plugin_unit) in [
            (&mac, "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=0", true),
            (&mac, "--crate-name app src/main.rs --crate-type bin --emit=link", true),
            (&mac, "--crate-name lib src/lib.rs --crate-type dylib --emit=link -C opt-level=3", true),
            (&mac, "--crate-name lib src/lib.rs --crate-type cdylib --emit=link -C opt-level=3", true),
            (&mac, "--crate-name m src/lib.rs --crate-type proc-macro --emit=link -C opt-level=3", true),
            (&mac, "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3", false),
            (&mac, "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-Wl,-no_dead_strip", true),
            (&mac, "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-Wl,-dead_strip", true),
        ] {
            let d = dress(h, args, plugin_unit, false, &base);
            assert!(!d.flags.contains(&flag), "unexpected -dead_strip for `{args}` (plugin={plugin_unit}): {:?}", d.flags);
        }
        let linux = handoff("x86_64-unknown-linux-gnu", &[]);
        let d_linux = dress(&linux, "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3", true, false, &base);
        assert!(!d_linux.flags.contains(&flag), "{:?}", d_linux.flags);

        // `-dead_strip_dylibs` is distinct from `-dead_strip`.
        let d_dylibs = dress(&mac, "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-Wl,-dead_strip_dylibs", true, false, &base);
        assert!(d_dylibs.flags.contains(&flag), "{:?}", d_dylibs.flags);
    }

    #[test]
    fn apple_linker_flags_are_guarded_for_zig_and_lld() {
        let mac = handoff("aarch64-apple-darwin", &[]);
        let base = env_of(&[]);
        for args in [
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -C linker=zigcc",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -C linker=ld64.lld",
            "--crate-name m src/lib.rs --crate-type proc-macro --emit=link -C extra-filename=-9 -C linker=rust-lld",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C link-arg=-fuse-ld=lld",
        ] {
            let d = dress(&mac, args, true, true, &base);
            assert!(!d.flags.iter().any(|f| f.contains("-oso_prefix")), "{args}: {:?}", d.flags);
            assert!(!d.flags.iter().any(|f| f.contains("-dead_strip")), "{args}: {:?}", d.flags);
            assert!(!d.flags.iter().any(|f| f.contains("-headerpad")), "{args}: {:?}", d.flags);
            assert!(!d.flags.iter().any(|f| f.contains("-install_name")), "{args}: {:?}", d.flags);
        }
        // Linux fast linker handoff injects `-Clink-arg=-fuse-ld=mold` / `wild` / `lld`.
        let linux = handoff("x86_64-unknown-linux-gnu", &[]);
        let d_mold = dress(
            &linux,
            "--crate-name app src/main.rs --crate-type bin --emit=link",
            true,
            false,
            &env_of(&[(names::FAST_LINKER, "mold")]),
        );
        assert!(d_mold.flags.contains(&"-Clink-arg=-fuse-ld=mold".to_string()), "{:?}", d_mold.flags);
    }

    #[test]
    fn host_macro_honors_debug_opt_zero_handoff() {
        let h = handoff("aarch64-apple-darwin", &[("__WHIZZLER_GEN_MACRO_OPT", "0")]);
        let pm = dress(&h, "--crate-name m m.rs --crate-type proc-macro", true, false, &env_of(&[]));
        assert!(pm.flags.contains(&"-Copt-level=0".to_string()), "{:?}", pm.flags);
        assert!(!pm.flags.contains(&"-Copt-level=1".to_string()), "{:?}", pm.flags);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_linker_handoff_injects_direct_clang_without_perturbing_keys_or_redirects() {
        use std::os::unix::fs::PermissionsExt;

        let dir = crate::chores::burrow::scratch_den("inject-macos-linker");
        let fake_clang = dir.join("clang");
        std::fs::write(&fake_clang, b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&fake_clang, std::fs::Permissions::from_mode(0o755)).unwrap();
        let non_exec = dir.join("not-exec");
        std::fs::write(&non_exec, b"nope").unwrap();

        let mac = handoff("aarch64-apple-darwin", &[]);
        let clang_str = fake_clang.to_str().unwrap();
        let expected_flag = format!("-Clinker={clang_str}");
        let base = env_of(&[(names::MACOS_LINKER, clang_str)]);

        // Release exe, build script, proc-macro, and dylib receive direct `-Clinker=<clang>` unkeyed.
        for args in [
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3",
            "--crate-name build_script_build build.rs --crate-type bin --emit=link",
            "--crate-name m src/lib.rs --crate-type proc-macro --emit=link",
            "--crate-name d src/lib.rs --crate-type dylib --emit=link",
        ] {
            let d = dress(&mac, args, true, false, &base);
            assert!(d.flags.contains(&expected_flag), "missing {expected_flag} for `{args}`: {:?}", d.flags);
            assert!(
                !d.keyed_flags.contains(&expected_flag),
                "driver-injected macOS clang must stay unkeyed for `{args}`: {:?}",
                d.keyed_flags
            );
        }

        // User-specified `-Clinker`, explicit `-C linker-flavor=...`, non-linking rlib, and non-Apple targets stay untouched.
        for args in [
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -C linker=/custom/ld",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -C linker-flavor=ld",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clinker-flavor=ld",
            "--crate-name lib src/lib.rs --crate-type rlib --emit=link -C opt-level=3",
            "--crate-name app src/main.rs --crate-type bin --emit=link --target x86_64-unknown-linux-gnu",
        ] {
            let d = dress(&mac, args, true, false, &base);
            assert!(!d.flags.contains(&expected_flag), "unexpected {expected_flag} for `{args}`: {:?}", d.flags);
        }

        // Missing or non-executable path falls back cleanly to default `cc`.
        let bad_base = env_of(&[(names::MACOS_LINKER, non_exec.to_str().unwrap())]);
        let d_bad = dress(&mac, "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3", true, false, &bad_base);
        assert!(!d_bad.flags.iter().any(|f| f.starts_with("-Clinker=")), "{:?}", d_bad.flags);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_macos_ld64_injects_raw_flags_and_coordinates_with_splice_and_guards() {
        use std::os::unix::fs::PermissionsExt;

        let dir = crate::chores::burrow::scratch_den("inject-direct-ld64");
        let fake_ld = dir.join("ld");
        let fake_clang = dir.join("clang");
        let fake_sdk = dir.join("MacOSX.sdk");
        let bad_sdk_dir = dir.join("NotAnSdk");
        let fake_usr_local_lib = dir.join("usr_local_lib");
        let absent_usr_local_lib = dir.join("no_usr_local_lib");
        std::fs::create_dir_all(&fake_sdk).unwrap();
        std::fs::create_dir_all(&bad_sdk_dir).unwrap();
        std::fs::create_dir_all(&fake_usr_local_lib).unwrap();
        std::fs::write(fake_sdk.join("SDKSettings.json"), b"{\"Version\":\"1\"}").unwrap();
        for tool in [&fake_ld, &fake_clang] {
            std::fs::write(tool, b"#!/bin/sh\nexit 0\n").unwrap();
            std::fs::set_permissions(tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let non_exec = dir.join("non-exec-ld");
        std::fs::write(&non_exec, b"nope").unwrap();

        let mac = handoff("aarch64-apple-darwin", &[]);
        let ld_str = fake_ld.to_str().unwrap();
        let clang_str = fake_clang.to_str().unwrap();
        let sdk_str = fake_sdk.to_str().unwrap();
        let base = env_of(&[(names::MACOS_LD, ld_str), (names::MACOS_LINKER, clang_str)]);

        if !Path::new("/usr/local/lib").is_dir() {
            // 1. Release bin: direct ld64 + raw -oso_prefix + raw -dead_strip, unkeyed linker/flavor,
            //    and NO duplicate `-syslibroot` or `-lSystem` (which rustc already emits).
            let rel = dress(
                &mac,
                "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3",
                true,
                true,
                &base,
            );
            assert!(!rel.redirected);
            for expected in [
                format!("-Clinker={ld_str}"),
                "-Clinker-flavor=ld".to_string(),
                "-Clink-arg=-oso_prefix".to_string(),
                "-Clink-arg=/w/target/".to_string(),
                "-Clink-arg=-dead_strip".to_string(),
            ] {
                assert!(rel.flags.contains(&expected), "missing {expected} in {:?}", rel.flags);
            }
            assert!(!rel.flags.iter().any(|f| f.contains("-Wl,")), "no -Wl, flags in direct ld64 mode: {:?}", rel.flags);
            assert!(!rel.flags.iter().any(|f| f.contains("-syslibroot") || f.contains("-lSystem")), "{:?}", rel.flags);
            assert!(rel.keyed_flags.contains(&"-Clink-arg=-dead_strip".to_string()));
            for unkeyed in [
                format!("-Clinker={ld_str}"),
                "-Clinker-flavor=ld".to_string(),
                "-Clink-arg=-oso_prefix".to_string(),
                "-Clink-arg=/w/target/".to_string(),
            ] {
                assert!(!rel.keyed_flags.contains(&unkeyed), "{unkeyed} must stay unkeyed: {:?}", rel.keyed_flags);
            }

            // 2. Proc-macro: direct ld64 + two-arg raw -install_name + -oso_prefix.
            let pm = dress(
                &mac,
                "--crate-name m src/lib.rs --crate-type proc-macro --emit=link -C extra-filename=-9",
                true,
                true,
                &base,
            );
            assert!(!pm.redirected);
            let install_idx = pm.flags.iter().position(|f| f == "-Clink-arg=-install_name").expect("raw -install_name");
            assert_eq!(pm.flags.get(install_idx + 1).map(String::as_str), Some("-Clink-arg=@rpath/libm-9.dylib"));
            assert!(pm.keyed_flags.contains(&"-Clink-arg=-install_name".to_string()));
            assert!(pm.keyed_flags.contains(&"-Clink-arg=@rpath/libm-9.dylib".to_string()));
            assert!(!pm.flags.iter().any(|f| f.contains("-Wl,")), "{:?}", pm.flags);

            // 3. Dylib, build script, and allowed ld64 `-f*` flags (`-fatal_warnings`, `-framework`, etc.) + top-level `-g`/`-W`.
            for args in [
                "--crate-name d src/lib.rs --crate-type dylib --emit=link",
                "--crate-name build_script_build build.rs --crate-type bin --emit=link",
                "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=2 -g -Wunused -Clink-arg=-fatal_warnings -Clink-arg=-framework -Clink-arg=CoreFoundation",
            ] {
                let d = dress(&mac, args, true, false, &base);
                assert!(!d.redirected);
                assert!(d.flags.contains(&format!("-Clinker={ld_str}")), "{args}: {:?}", d.flags);
                assert!(d.flags.contains(&"-Clinker-flavor=ld".to_string()), "{args}: {:?}", d.flags);
            }

            // 4. Dev bin / test harness (splice redirected): coordinates with splice for raw ld64 + -headerpad 0x200.
            for args in [
                "--crate-name app src/main.rs --crate-type bin --emit=link",
                "--crate-name tests tests/t.rs --test --emit=link",
            ] {
                let dev = dress(&mac, args, true, true, &base);
                assert!(dev.redirected, "expected splice redirect for `{args}`");
                assert_eq!(dev.env.text(names::REAL_LINKER), Some(ld_str));
                assert_eq!(dev.env.text(names::ROLE_LINK), Some("1"));
                assert!(dev.flags.contains(&"-Clinker-flavor=ld".to_string()), "{:?}", dev.flags);
                assert!(!dev.flags.iter().any(|f| f.contains("-syslibroot") || f.contains("-lSystem")), "{:?}", dev.flags);
                let hp_idx = dev.flags.iter().position(|f| f == "-Clink-arg=-headerpad").expect("raw -headerpad");
                assert_eq!(dev.flags.get(hp_idx + 1).map(String::as_str), Some("-Clink-arg=0x200"));
                assert!(dev.flags.contains(&"-Clink-arg=-oso_prefix".to_string()), "{:?}", dev.flags);
                assert!(!dev.flags.iter().any(|f| f.contains("-Wl,")), "{:?}", dev.flags);
                // Must NOT inject a duplicate `-Clinker=<ld>` alongside splice's `-Clinker=<self_exe>`.
                assert_eq!(dev.flags.iter().filter(|f| f.starts_with("-Clinker=")).count(), 1, "{:?}", dev.flags);
            }
        }

        // 5. Negative guards: every single one must reject direct ld64 and fall back to MACOS_LINKER (clang).
        let negative_arg_cases = [
            "--crate-name c src/lib.rs --crate-type cdylib --emit=link -C opt-level=3",
            "--crate-name s src/lib.rs --crate-type staticlib --emit=link -C opt-level=3",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -C linker-flavor=gcc",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -C link-self-contained=yes",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -C link-args=-dead_strip",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -l c++",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -l dylib=stdc++",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -l static=c++abi",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -l static=clang_rt.osx",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -l dylib=gcc_s.1",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-Wl,-rpath,@loader_path",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-Wno-unused-command-line-argument",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-g",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-gdwarf-4",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-Qunused-arguments",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-B/usr/local/bin",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-Xlinker",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-ccc-gcc-name",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-fuse-ld=lld",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-flto",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-fobjc-arc",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-fsanitize=address",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-fprofile-instr-generate",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-coverage",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-stdlib=libc++",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=--stdlib=libc++",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=--target=arm64-apple-macos12",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=--ld-path=/custom/ld",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=--sysroot=/sdk",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-nodefaultlibs",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-nostartfiles",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-nostdlib",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-nostdlib++",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-nolibc",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-rtlib=compiler-rt",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-unwindlib=libunwind",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-no-canonical-prefixes",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-isysroot",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-target",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-pthread",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-static",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-shared",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-dynamiclib",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-bundle",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-pie",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-no-pie",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-rdynamic",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-mmacosx-version-min=12.0",
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Zsanitizer=address",
        ];
        for args in negative_arg_cases {
            let line = read_rustc_line(args.split_whitespace().map(str::to_string).collect()).unwrap();
            assert_eq!(
                direct_macos_ld64_eligible_with_usr_local_lib(
                    "aarch64-apple-darwin",
                    "aarch64-apple-darwin",
                    &line,
                    &base,
                    &absent_usr_local_lib,
                ),
                None,
                "guard failed for `{args}`"
            );
            let d = dress(&mac, args, true, false, &base);
            assert!(
                !d.flags.contains(&format!("-Clinker={ld_str}")),
                "unexpected direct ld64 for `{args}`: {:?}",
                d.flags
            );
            if !args.contains("linker-flavor") {
                assert!(
                    d.flags.contains(&format!("-Clinker={clang_str}")),
                    "expected fallback to MACOS_LINKER for `{args}`: {:?}",
                    d.flags
                );
            }
        }

        // 6. Negative environment & filesystem guards: invalid SDKROOT, non-exec ld, TOOLCHAINS,
        //    LIBRARY_PATH, existing /usr/local/lib, and non-arm64 target.
        let plain_line = read_rustc_line(
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3"
                .split_whitespace()
                .map(str::to_string)
                .collect(),
        )
        .unwrap();
        for bad_env in [
            env_of(&[(names::MACOS_LD, ld_str), (names::SDKROOT, "macosx")]),
            env_of(&[(names::MACOS_LD, ld_str), (names::SDKROOT, bad_sdk_dir.to_str().unwrap())]),
            env_of(&[(names::MACOS_LD, non_exec.to_str().unwrap())]),
            env_of(&[(names::MACOS_LD, ld_str), ("TOOLCHAINS", "swift")]),
            env_of(&[(names::MACOS_LD, ld_str), ("LIBRARY_PATH", "/opt/custom/lib")]),
        ] {
            assert_eq!(
                direct_macos_ld64_eligible_with_usr_local_lib(
                    "aarch64-apple-darwin",
                    "aarch64-apple-darwin",
                    &plain_line,
                    &bad_env,
                    &absent_usr_local_lib,
                ),
                None,
                "expected None for bad env {bad_env:?}"
            );
        }
        // Existing `/usr/local/lib` disables direct ld64 so clang's implicit `-L/usr/local/lib` is preserved.
        assert_eq!(
            direct_macos_ld64_eligible_with_usr_local_lib(
                "aarch64-apple-darwin",
                "aarch64-apple-darwin",
                &plain_line,
                &base,
                &fake_usr_local_lib,
            ),
            None,
        );
        // Valid absolute SDKROOT is accepted.
        let sdkroot_env = env_of(&[(names::MACOS_LD, ld_str), (names::SDKROOT, sdk_str)]);
        assert_eq!(
            direct_macos_ld64_eligible_with_usr_local_lib(
                "aarch64-apple-darwin",
                "aarch64-apple-darwin",
                &plain_line,
                &sdkroot_env,
                &absent_usr_local_lib,
            ),
            Some(fake_ld.clone()),
        );
        // Non-arm64 target rejected.
        assert_eq!(
            direct_macos_ld64_eligible_with_usr_local_lib(
                "aarch64-apple-darwin",
                "x86_64-apple-darwin",
                &plain_line,
                &base,
                &absent_usr_local_lib,
            ),
            None
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn host_rustc_links_bin_proc_macro_and_dylib_with_injected_direct_ld64_flags() {
        use std::process::Command;

        if Path::new("/usr/local/lib").is_dir() {
            return;
        }
        let Ok(ld_out) = Command::new("/usr/bin/xcrun").args(["--find", "ld"]).output() else {
            return;
        };
        if !ld_out.status.success() {
            return;
        }
        let ld = String::from_utf8_lossy(&ld_out.stdout).trim().to_string();
        if !is_executable_file(Path::new(&ld)) {
            return;
        }

        let dir = crate::chores::burrow::scratch_den("host-rustc-direct-ld64");
        let yard = dir.join("target");
        std::fs::create_dir_all(&yard).unwrap();
        let h = handoff(
            "aarch64-apple-darwin",
            &[("__WHIZZLER_TREE_YARD", yard.to_str().unwrap())],
        );
        let base = env_of(&[(names::MACOS_LD, &ld)]);

        // Link `bin` (with -oso_prefix, -headerpad 0x200, -dead_strip, and `-fatal_warnings`
        // proving zero duplicate `-lSystem` or mismatched `-syslibroot` warnings), `proc-macro`
        // (-install_name + -oso_prefix), and `dylib` (-oso_prefix).
        let bin_src = dir.join("app.rs");
        std::fs::write(&bin_src, b"fn main() { println!(\"direct-ld64-ok\"); }\n").unwrap();
        let pm_src = dir.join("pm.rs");
        std::fs::write(
            &pm_src,
            b"extern crate proc_macro; use proc_macro::TokenStream; #[proc_macro] pub fn id(t: TokenStream) -> TokenStream { t }\n",
        )
        .unwrap();
        let dy_src = dir.join("dy.rs");
        std::fs::write(&dy_src, b"pub fn add(a: i32, b: i32) -> i32 { a + b }\n").unwrap();

        let cases = [
            (
                "bin",
                format!(
                    "--crate-name app {} --crate-type bin --emit=link -C opt-level=2 -Clink-arg=-fatal_warnings --out-dir {}",
                    bin_src.display(),
                    yard.display()
                ),
            ),
            (
                "proc-macro",
                format!(
                    "--crate-name pm {} --crate-type proc-macro --emit=link -C extra-filename=-7 -Clink-arg=-fatal_warnings --out-dir {}",
                    pm_src.display(),
                    yard.display()
                ),
            ),
            (
                "dylib",
                format!(
                    "--crate-name dy {} --crate-type dylib --emit=link -Clink-arg=-fatal_warnings --out-dir {}",
                    dy_src.display(),
                    yard.display()
                ),
            ),
        ];
        for (label, raw_args) in cases {
            let d = dress(&h, &raw_args, false, true, &base);
            assert!(d.flags.contains(&format!("-Clinker={ld}")), "{label}: {:?}", d.flags);
            assert!(d.flags.contains(&"-Clinker-flavor=ld".to_string()), "{label}: {:?}", d.flags);
            assert!(d.flags.contains(&"-Clink-arg=-oso_prefix".to_string()), "{label}: {:?}", d.flags);
            assert!(!d.flags.iter().any(|f| f.contains("-syslibroot") || f.contains("-lSystem")), "{label}: {:?}", d.flags);
            if label == "proc-macro" {
                assert!(d.flags.contains(&"-Clink-arg=-install_name".to_string()), "{:?}", d.flags);
            }
            let mut cmd = Command::new("rustc");
            cmd.args(raw_args.split_whitespace());
            cmd.args(d.flags.iter().filter(|f| !f.starts_with("-Z")));
            if label == "bin" {
                cmd.args(["-Clink-arg=-headerpad", "-Clink-arg=0x200", "-Clink-arg=-dead_strip"]);
            }
            let out = cmd.output().expect("spawn host rustc");
            assert!(
                out.status.success(),
                "{label} rustc direct ld64 failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }
        let run_out = Command::new(yard.join("app")).output().expect("run linked bin");
        assert!(run_out.status.success());
        assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "direct-ld64-ok");
        assert!(yard.join("libpm-7.dylib").is_file());
        assert!(yard.join("libdy.dylib").is_file());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dynamic_direct_and_pool_zthreads_dedup_and_preserve_overrides() {
        let h = handoff("aarch64-apple-darwin", &[("__WHIZZLER_CPU_ZTHREADS", "6")]);
        let plain = read_rustc_line(vec!["--crate-name".into(), "demo".into(), "lib.rs".into(), "--crate-type".into(), "lib".into()]).unwrap();
        let with_cli = read_rustc_line(vec!["--crate-name".into(), "demo".into(), "lib.rs".into(), "-Zthreads=3".into()]).unwrap();

        // Dynamic direct scaling across active = 1, 2, 4, 14 on a 14-core host.
        let empty = env_of(&[]);
        assert_eq!(resolve_direct_zthreads(&h, &plain, &empty, true, 1, 14), Some(8));
        assert_eq!(resolve_direct_zthreads(&h, &plain, &empty, true, 2, 14), Some(6));
        assert_eq!(resolve_direct_zthreads(&h, &plain, &empty, true, 4, 14), Some(6));
        assert_eq!(resolve_direct_zthreads(&h, &plain, &empty, true, 14, 14), Some(4));

        // User CLI `-Zthreads` always wins (returns None so injected flags omit `-Zthreads`).
        assert_eq!(resolve_direct_zthreads(&h, &with_cli, &empty, true, 1, 14), None);

        // Explicit `WHIZZLER_RUSTC_THREADS` and `WHIZZLER_CPU_FRONTEND` overrides win over dynamic scaling.
        let rustc_threads = env_of(&[(RUSTC_THREADS_ENV, "5")]);
        assert_eq!(resolve_direct_zthreads(&h, &plain, &rustc_threads, true, 1, 14), Some(5));
        assert_eq!(resolve_direct_zthreads(&h, &plain, &rustc_threads, true, 14, 14), Some(5));
        let d_override = dress(&h, "--crate-name demo lib.rs --crate-type lib", true, false, &rustc_threads);
        assert!(d_override.flags.contains(&"-Zthreads=5".to_string()));
        assert_eq!(d_override.env.get(RUSTC_THREADS_ENV), None, "driver-only knob stripped from plugin env");

        let cpu_frontend = env_of(&[(names::CPU_FRONTEND, "3")]);
        assert_eq!(resolve_direct_zthreads(&h, &plain, &cpu_frontend, true, 1, 14), Some(3));

        // Quiet QoS clamp keeps handoff value instead of widening.
        let quiet = env_of(&[(names::CPU_QOS, "1")]);
        let h_quiet = handoff("aarch64-apple-darwin", &[("__WHIZZLER_CPU_ZTHREADS", "1")]);
        assert_eq!(resolve_direct_zthreads(&h_quiet, &plain, &quiet, true, 1, 14), Some(1));

        let cold_env = env_of(&[(names::TREE_COLD, "1"), (names::SLOT_COUNT, "8")]);
        let opt_line = read_rustc_line(vec!["--crate-name".into(), "demo".into(), "lib.rs".into(), "-Copt-level=3".into()]).unwrap();
        assert_eq!(resolve_direct_zthreads(&h, &plain, &cold_env, true, 8, 8), Some(8));
        assert_eq!(resolve_pool_zthreads(&h, &opt_line, &cold_env, true), Some(2));
        assert_eq!(resolve_pool_zthreads(&h, &plain, &empty, true), Some(3));

        // `set_injected_zthreads` deduplicates cleanly and removes when <= 1.
        let mut flags = vec!["-Zcodegen-backend=/p/lib.dylib".into(), "-Zthreads=6".into(), "-Zthreads=4".into()];
        set_injected_zthreads(&mut flags, 10);
        assert_eq!(flags.iter().filter(|f| f.starts_with("-Zthreads=")).count(), 1);
        assert_eq!(flags.last().map(String::as_str), Some("-Zthreads=10"));
        set_injected_zthreads(&mut flags, 1);
        assert!(!flags.iter().any(|f| f.starts_with("-Zthreads=")));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_ld64_injects_platform_version_sdk_from_sdk_settings_and_honors_overrides() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("wz-inject-sdkver-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sdk = dir.join("MacOSX.sdk");
        std::fs::create_dir_all(&sdk).unwrap();
        std::fs::write(sdk.join("SDKSettings.json"), r#"{"Version":"26.2"}"#).unwrap();
        let fake_ld = dir.join("fake-ld");
        std::fs::write(&fake_ld, "#!/bin/sh\nexit 0\n").unwrap();
        let mut p = std::fs::metadata(&fake_ld).unwrap().permissions();
        p.set_mode(0o755);
        std::fs::set_permissions(&fake_ld, p).unwrap();

        let mac = handoff("aarch64-apple-darwin", &[]);
        let ld_str = fake_ld.to_str().unwrap();
        let sdk_str = sdk.to_str().unwrap();

        if !Path::new("/usr/local/lib").is_dir() {
            let env_default = env_of(&[(names::MACOS_LD, ld_str), (names::SDKROOT, sdk_str)]);
            let d = dress(
                &mac,
                "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3",
                true,
                false,
                &env_default,
            );
            let idx = d.flags.iter().position(|f| f == "-Clink-arg=-platform_version").expect("platform_version");
            assert_eq!(d.flags[idx + 1], "-Clink-arg=macos");
            assert_eq!(d.flags[idx + 2], "-Clink-arg=11.0.0");
            assert_eq!(d.flags[idx + 3], "-Clink-arg=26.2");
            assert!(!d.keyed_flags.contains(&"-Clink-arg=-platform_version".to_string()));

            let env_dep = env_of(&[
                (names::MACOS_LD, ld_str),
                (names::SDKROOT, sdk_str),
                ("MACOSX_DEPLOYMENT_TARGET", "14.5"),
            ]);
            let d_dep = dress(
                &mac,
                "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3",
                true,
                false,
                &env_dep,
            );
            let idx2 = d_dep.flags.iter().position(|f| f == "-Clink-arg=-platform_version").unwrap();
            assert_eq!(d_dep.flags[idx2 + 2], "-Clink-arg=14.5");
            assert_eq!(d_dep.flags[idx2 + 3], "-Clink-arg=26.2");

            let d_user = dress(
                &mac,
                "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3 -Clink-arg=-platform_version",
                true,
                false,
                &env_default,
            );
            assert!(!d_user.flags.iter().any(|f| f == "-Clink-arg=-platform_version"));
        }
        let env_old = env_of(&[(names::SDKROOT, sdk_str), ("MACOSX_DEPLOYMENT_TARGET", "10.12")]);
        let (clamped, _) = macos_platform_version(&env_old, None).unwrap();
        assert_eq!(clamped, if cfg!(target_arch = "aarch64") { "11.0.0" } else { "10.12" });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_linker_lld_emits_matching_flavor_and_dev_dylib_is_fail_closed() {
        let h_mac = handoff("aarch64-apple-darwin", &[]);
        let lld_env = env_of(&[(names::FAST_LINKER, "lld")]);
        let d_mac = dress(&h_mac, "--crate-name app src/main.rs --crate-type bin --emit=link", true, true, &lld_env);
        assert!(d_mac.flags.contains(&"-Clinker=ld64.lld".to_string()), "{:?}", d_mac.flags);
        assert!(d_mac.flags.contains(&"-Clinker-flavor=ld64.lld".to_string()), "{:?}", d_mac.flags);
        assert!(!d_mac.flags.iter().any(|f| f.contains("-oso_prefix") || f.contains("-headerpad")), "{:?}", d_mac.flags);

        let h_win = handoff("x86_64-pc-windows-msvc", &[]);
        let lld_link_env = env_of(&[(names::FAST_LINKER, "lld-link")]);
        let d_win = dress(&h_win, "--crate-name app src/main.rs --crate-type bin --emit=link", true, false, &lld_link_env);
        assert!(d_win.flags.contains(&"-Clinker=lld-link".to_string()), "{:?}", d_win.flags);
        assert!(d_win.flags.contains(&"-Clinker-flavor=msvc".to_string()), "{:?}", d_win.flags);
        assert!(!d_win.flags.iter().any(|f| f.contains("msvc-lld")), "{:?}", d_win.flags);

        // Fail-closed dev-dylib: injects `-Cprefer-dynamic` only for `-O0` third-party registry `lib`/`rlib`.
        let reg_env = env_of(&[
            (names::DEV_DYLIB_ACTIVE, "1"),
            ("CARGO_HOME", "/cargo-home"),
            (names::CARGO_MANIFEST_DIR, "/cargo-home/registry/src/index/serde-1.0.0"),
        ]);
        let d_reg = dress(&h_mac, "--crate-name serde src/lib.rs --crate-type rlib", true, false, &reg_env);
        assert!(d_reg.flags.contains(&"-Cprefer-dynamic".to_string()), "{:?}", d_reg.flags);
        assert!(d_reg.keyed_flags.contains(&"-Cprefer-dynamic".to_string()));

        // Workspace crate or `-Copt-level=2` fails closed (never gets `-Cprefer-dynamic`).
        let d_opt = dress(&h_mac, "--crate-name serde src/lib.rs --crate-type rlib -Copt-level=2", true, false, &reg_env);
        assert!(!d_opt.flags.contains(&"-Cprefer-dynamic".to_string()));
        let ws_env = env_of(&[
            (names::DEV_DYLIB_ACTIVE, "1"),
            ("CARGO_HOME", "/cargo-home"),
            (names::CARGO_MANIFEST_DIR, "/work/my-app"),
        ]);
        let d_ws = dress(&h_mac, "--crate-name my_app src/lib.rs --crate-type rlib", true, false, &ws_env);
        assert!(!d_ws.flags.contains(&"-Cprefer-dynamic".to_string()));
    }

    #[test]
    fn windows_gnu_never_gets_lld_link_and_msvc_auto_lld_link_preserves_splice() {
        // Native MinGW (`windows-gnu`) and `windows-gnullvm` NEVER receive MSVC `lld-link` or `/OPT:REF` flags.
        for gnu_host in [
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            let h_gnu = handoff(gnu_host, &[]);
            for fast in ["lld-link", names::FAST_LINKER_AUTO_LLD_LINK] {
                let env = env_of(&[(names::FAST_LINKER, fast)]);
                let d = dress(&h_gnu, "--crate-name app src/main.rs --crate-type bin --emit=link", true, false, &env);
                assert!(
                    !d.flags.iter().any(|f| f.contains("lld-link") || f.contains("msvc-lld") || f.contains("OPT:REF")),
                    "{gnu_host}/{fast}: {:?}",
                    d.flags
                );
            }
            // Explicit GNU `lld` selects GNU-style `rust-lld` + `ld.lld` (never `lld-link` or `/OPT:REF`).
            let lld_env = env_of(&[(names::FAST_LINKER, "lld")]);
            let d_lld = dress(&h_gnu, "--crate-name app src/main.rs --crate-type bin --emit=link", true, false, &lld_env);
            assert!(d_lld.flags.contains(&"-Clinker=rust-lld".to_string()), "{gnu_host}: {:?}", d_lld.flags);
            assert!(d_lld.flags.contains(&"-Clinker-flavor=ld.lld".to_string()), "{gnu_host}: {:?}", d_lld.flags);
            assert!(!d_lld.flags.iter().any(|f| f.contains("lld-link") || f.contains("msvc-lld") || f.contains("OPT:REF")));
        }

        // Cross-compiling from macOS/Linux to Windows GNU / gnullvm selects GNU `rust-lld` (`ld.lld`).
        let h_mac = handoff("aarch64-apple-darwin", &[]);
        let empty = env_of(&[]);
        for gnu_target in [
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            let cmd = format!("--crate-name app src/main.rs --crate-type bin --emit=link --target {gnu_target}");
            let d = dress(&h_mac, &cmd, true, false, &empty);
            assert!(d.flags.contains(&"-Clinker=rust-lld".to_string()), "{gnu_target}: {:?}", d.flags);
            assert!(d.flags.contains(&"-Clinker-flavor=ld.lld".to_string()), "{gnu_target}: {:?}", d.flags);
            assert!(!d.flags.iter().any(|f| f.contains("lld-link") || f.contains("msvc-lld") || f.contains("OPT:REF")));
        }

        // Cross-compiling from MSVC host to `windows-gnu` / `windows-gnullvm` NEVER receives `lld-link`.
        let h_msvc = handoff("x86_64-pc-windows-msvc", &[]);
        let cross_env = env_of(&[(names::FAST_LINKER, names::FAST_LINKER_AUTO_LLD_LINK)]);
        for gnu_target in [
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            let cmd = format!("--crate-name app src/main.rs --crate-type bin --emit=link --target {gnu_target}");
            let d_cross = dress(&h_msvc, &cmd, true, false, &cross_env);
            assert!(
                !d_cross.flags.iter().any(|f| f.contains("lld-link") || f.contains("msvc-lld") || f.contains("OPT:REF")),
                "{gnu_target}: {:?}",
                d_cross.flags
            );
        }

        // Plant a fake MSVC `link.exe` so PE64 splice discovery succeeds deterministically on any OS.
        let dir = crate::chores::burrow::scratch_den("inject-win-auto-splice");
        let link_exe = dir.join("bin").join("Hostx64").join("x64").join("link.exe");
        std::fs::create_dir_all(link_exe.parent().unwrap()).unwrap();
        std::fs::write(&link_exe, b"stub").unwrap();
        let vc_dir = dir.to_str().unwrap();

        let auto_env = env_of(&[
            (names::FAST_LINKER, names::FAST_LINKER_AUTO_LLD_LINK),
            ("VCToolsInstallDir", vc_dir),
            (names::SPLICE_OFF, "0"),
        ]);

        // Dev executable under `auto:lld-link` stays PE64 splice-redirected (`link.exe`), no `lld-link` conflict.
        let d_dev = dress(&h_msvc, "--crate-name app src/main.rs --crate-type bin --emit=link", true, false, &auto_env);
        assert!(d_dev.redirected, "auto:lld-link must preserve PE64 splice for dev exe");
        assert!(d_dev.flags.contains(&"-Clinker-flavor=msvc".to_string()), "{:?}", d_dev.flags);
        assert!(!d_dev.flags.iter().any(|f| f.contains("lld-link") || f.contains("msvc-lld")), "{:?}", d_dev.flags);
        assert_eq!(d_dev.env.get(names::REAL_LINKER), Some(link_exe.as_os_str()));

        // Non-splice units (release bin, proc-macro, cdylib) still get fast auto `lld-link`.
        for args in [
            "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3",
            "--crate-name pm src/lib.rs --crate-type proc-macro --emit=link",
            "--crate-name cd src/lib.rs --crate-type cdylib --emit=link",
        ] {
            let d = dress(&h_msvc, args, true, false, &auto_env);
            assert!(!d.redirected, "expected no splice redirect for `{args}`");
            assert!(d.flags.contains(&"-Clinker=lld-link".to_string()), "{args}: {:?}", d.flags);
            assert!(d.flags.contains(&"-Clinker-flavor=msvc".to_string()), "{args}: {:?}", d.flags);
            assert!(!d.flags.iter().any(|f| f.contains("msvc-lld")), "{args}: {:?}", d.flags);
        }

        // With `WHIZZLER_SPLICE_OFF=1`, dev exe falls through to fast auto `lld-link`.
        let splice_off_env = env_of(&[
            (names::FAST_LINKER, names::FAST_LINKER_AUTO_LLD_LINK),
            ("VCToolsInstallDir", vc_dir),
            (names::SPLICE_OFF, "1"),
        ]);
        let d_off = dress(&h_msvc, "--crate-name app src/main.rs --crate-type bin --emit=link", true, false, &splice_off_env);
        assert!(!d_off.redirected);
        assert!(d_off.flags.contains(&"-Clinker=lld-link".to_string()), "{:?}", d_off.flags);
        assert!(d_off.flags.contains(&"-Clinker-flavor=msvc".to_string()), "{:?}", d_off.flags);
        assert!(!d_off.flags.iter().any(|f| f.contains("msvc-lld")), "{:?}", d_off.flags);

        // Explicit `--linker lld` / `WHIZZLER_LINKER=lld-link` disables PE64 splice and uses `lld-link`.
        for explicit_env in [
            env_of(&[(names::FAST_LINKER, "lld-link"), ("VCToolsInstallDir", vc_dir), (names::SPLICE_OFF, "0")]),
            env_of(&[
                (names::FAST_LINKER, names::FAST_LINKER_AUTO_LLD_LINK),
                (names::LINKER, "lld-link"),
                ("VCToolsInstallDir", vc_dir),
                (names::SPLICE_OFF, "0"),
            ]),
        ] {
            let d_exp = dress(&h_msvc, "--crate-name app src/main.rs --crate-type bin --emit=link", true, false, &explicit_env);
            assert!(!d_exp.redirected, "explicit lld-link must disable splice");
            assert!(d_exp.flags.contains(&"-Clinker=lld-link".to_string()), "{:?}", d_exp.flags);
            assert!(d_exp.flags.contains(&"-Clinker-flavor=msvc".to_string()), "{:?}", d_exp.flags);
            assert!(!d_exp.flags.iter().any(|f| f.contains("msvc-lld")), "{:?}", d_exp.flags);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
