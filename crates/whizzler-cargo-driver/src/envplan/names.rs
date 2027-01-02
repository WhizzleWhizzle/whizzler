//! Every environment name the binary reads or sets (design D7 rule 6).
//!
//! Public knobs follow Appendix A §5a, internal markers §5b; contract names keep
//! their fixed spelling (§3.0). Every `WHIZZLER_*` name here is registered in
//! `wz_runtime::conductor::env_registry`.

// ---- public knobs owned by the binary (Appendix A §5a) --------------------------
pub const PLUGIN: &str = "WHIZZLER_PLUGIN";
pub const V2_PLUGIN: &str = "WHIZZLER_V2_PLUGIN";
pub const CORE_LIB: &str = "WHIZZLER_CORE_LIB";
pub const PLUGIN_ALLOW_UNTRUSTED: &str = "WHIZZLER_PLUGIN_ALLOW_UNTRUSTED";
pub const STRICT: &str = "WHIZZLER_STRICT";
pub const FALLBACK: &str = "WHIZZLER_FALLBACK";
pub const POOL_OFF: &str = "WHIZZLER_POOL_OFF";
pub const POOL_SIZE: &str = "WHIZZLER_POOL_SIZE";
pub const POOL_EXE: &str = "WHIZZLER_POOL_EXE";
/// Opt-in to route cold (`TREE_FRESH`) builds through the `whizzlerd` pool instead of direct `rustc`.
pub const POOL_COLD: &str = "WHIZZLER_POOL_COLD";
/// Disable early Zygote cold-pool worker pre-forking.
pub const ZYGOTE_OFF: &str = "WHIZZLER_ZYGOTE_OFF";
/// Opt-in full-throttle mode pushing Zygote cold workers to max RAM usage.
pub const ZYGOTE_FULL_THROTTLE: &str = "WHIZZLER_ZYGOTE_FULL_THROTTLE";
/// Path to the baseline artifact passed to direct `rustc` so the plugin writes `.whizzler-abi` / `.whizzler-inputs`.
pub const DELTA_BASELINE: &str = "WHIZZLER_DELTA_BASELINE";
pub const HOTEDIT_OFF: &str = "WHIZZLER_HOTEDIT_OFF";
pub const HOTEDIT_EXPLAIN: &str = "WHIZZLER_HOTEDIT_EXPLAIN";
pub const HOTEDIT_PRUNE_OFF: &str = "WHIZZLER_HOTEDIT_PRUNE_OFF";
pub const SPLICE_OFF: &str = "WHIZZLER_SPLICE_OFF";
pub const SPLICE_REPORT: &str = "WHIZZLER_SPLICE_REPORT";
pub const MACRO_FORCE: &str = "WHIZZLER_MACRO_FORCE";
pub const MACRO_OFF: &str = "WHIZZLER_MACRO_OFF";
pub const CPU_BUDGET: &str = "WHIZZLER_CPU_BUDGET";
pub const CPU_CONCURRENCY: &str = "WHIZZLER_CPU_CONCURRENCY";
pub const CPU_FRONTEND: &str = "WHIZZLER_CPU_FRONTEND";
pub const CPU_SHARING_OFF: &str = "WHIZZLER_CPU_SHARING_OFF";
pub const CC_OFF: &str = "WHIZZLER_CC_OFF";
pub const CC_BUILTIN: &str = "WHIZZLER_CC_BUILTIN";
pub const CC_METAL: &str = "WHIZZLER_CC_METAL";
pub const CC_METAL_BIN: &str = "WHIZZLER_CC_METAL_BIN";
pub const COMPILE_STD: &str = "WHIZZLER_COMPILE_STD";
pub const REMAP_OFF: &str = "WHIZZLER_REMAP_OFF";
pub const COLD_INCREMENTAL: &str = "WHIZZLER_COLD_INCREMENTAL";
pub const PIN_CARGO: &str = "WHIZZLER_PIN_CARGO";
pub const PIN_RUSTC: &str = "WHIZZLER_PIN_RUSTC";
pub const FAST_INSTALL_OFF: &str = "WHIZZLER_FAST_INSTALL_OFF";
pub const LINKER: &str = "WHIZZLER_LINKER";
pub const DEV_DYLIB: &str = "WHIZZLER_DEV_DYLIB";
pub const DEV_EARLY_CUTOFF: &str = "WHIZZLER_DEV_EARLY_CUTOFF";
pub const FAST_DEPS_SKIP: &str = "WHIZZLER_FAST_DEPS_SKIP";
pub const SCOPED_TESTS: &str = "WHIZZLER_SCOPED_TESTS";
pub const CRITPATH: &str = "WHIZZLER_CRITPATH";
pub const EARLY_START: &str = "WHIZZLER_EARLY_START";
pub const PGO: &str = "WHIZZLER_PGO";
pub const PGO_PROFILE: &str = "WHIZZLER_PGO_PROFILE";
pub const PGO_OUT: &str = "WHIZZLER_PGO_OUT";
pub const EXPLAIN: &str = "WHIZZLER_EXPLAIN";
pub const KEYLOG_DIR: &str = "WHIZZLER_KEYLOG_DIR";
pub const REPROBE: &str = "WHIZZLER_REPROBE";
pub const KIT_REPO: &str = "WHIZZLER_KIT_REPO";
pub const LIVE_DEBOUNCE: &str = "WHIZZLER_LIVE_DEBOUNCE";

// ---- contract names the binary reads or sets (§3.0) ------------------------------
pub const HOME: &str = "WHIZZLER_HOME";
pub const STORE: &str = "WHIZZLER_STORE";
pub const UPSTREAM_STORE: &str = "WHIZZLER_UPSTREAM_STORE";
pub const STORE_NO_CLONE: &str = "WHIZZLER_STORE_NO_CLONE";
pub const STORE_PACK: &str = "WHIZZLER_STORE_PACK";
pub const STORE_HARDLINK: &str = "WHIZZLER_STORE_HARDLINK";
pub const STORE_MAX_SIZE: &str = "WHIZZLER_STORE_MAX_SIZE";
pub const TARGET_SWEEP: &str = "WHIZZLER_TARGET_SWEEP";
pub const STORE_VERIFY: &str = "WHIZZLER_STORE_VERIFY";
pub const REPLAY: &str = "WHIZZLER_REPLAY";
pub const REPLAY_SYNC: &str = "WHIZZLER_REPLAY_SYNC";
pub const HOTEDIT_SYNC: &str = "WHIZZLER_HOTEDIT_SYNC";
pub const REPLAY_TRACE: &str = "WHIZZLER_REPLAY_TRACE";
pub const BUILD_SCRIPT_CACHE: &str = "WHIZZLER_BUILD_SCRIPT_CACHE";
pub const BUILD_SCRIPT_CACHE_LOG: &str = "WHIZZLER_BUILD_SCRIPT_CACHE_LOG";
pub const TIMINGS_LOG: &str = "WHIZZLER_TIMINGS_LOG";
pub const TIME: &str = "WHIZZLER_TIME";
pub const DELTA: &str = "WHIZZLER_DELTA";
pub const LAZY_LIBS: &str = "WHIZZLER_LAZY_LIBS";
pub const CODEGEN_THREADS: &str = "WHIZZLER_CODEGEN_THREADS";
pub const GENERIC_CACHE: &str = "WHIZZLER_GENERIC_CACHE";
pub const CACHE_DIR: &str = "WHIZZLER_CACHE_DIR";
pub const RAM_CACHE_MB: &str = "WHIZZLER_RAM_CACHE_MB";
pub const RMETA_CACHE_MB: &str = "WHIZZLER_RMETA_CACHE_MB";
pub const WORKER_SOFT_RSS_MB: &str = "WHIZZLER_WORKER_SOFT_RSS_MB";
pub const WORKER_MAX_RSS_MB: &str = "WHIZZLER_WORKER_MAX_RSS_MB";
pub const DAEMON_SOCK: &str = "WHIZZLERD_SOCK";

// ---- internal markers and context (Appendix A §5b) -------------------------------
/// Every internal name starts with this; the front end drops the family on start.
pub const HANDOFF_FAMILY: &str = "__WHIZZLER_";
pub const ROLE_WRAPPER: &str = "__WHIZZLER_WRAPPER";
pub const ROLE_RUSTDOC: &str = "__WHIZZLER_RUSTDOC";
pub const ROLE_LINK: &str = "__WHIZZLER_ROLE_LINK";
pub const ROLE_CC: &str = "__WHIZZLER_ROLE_CC";
pub const REAL_LINKER: &str = "__WHIZZLER_REAL_LINKER";
pub const NATIVE_WRAPPERS: &str = "__WHIZZLER_NATIVE_WRAPPERS";
pub const SESSION: &str = "__WHIZZLER_SESSION";
pub const CACHE_ROOT: &str = whizzler_depot::ROOT_HANDOFF_VAR;
pub const CACHE_BYPASS: &str = "__WHIZZLER_CACHE_BYPASS";
pub const CC_OBJDIR: &str = "__WHIZZLER_CC_OBJDIR";
/// §3.2.3 SDK pin: the cached `xcrun` SDK path handed to the C/C++ wrapper.
pub const CC_SDK: &str = "__WHIZZLER_CC_SDK";
/// §3.2.3 developer dir pin: the pinned `DEVELOPER_DIR`.
pub const CC_DEVDIR: &str = "__WHIZZLER_CC_DEVDIR";
/// Part C (internal): ccache mode is on; the C/C++ aliases run this ccache in front of the real compiler.
pub const CC_CCACHE: &str = "__WHIZZLER_CC_CCACHE";
/// Part C (internal): absolute path to the `whizzler` driver binary for the thin `whizzler-cc` launcher.
pub const CC_DRIVER: &str = "__WHIZZLER_CC_DRIVER";
/// Part C (internal): `AF_UNIX` socket path of the resident Apple Silicon `metal-tscc` daemon.
pub const CC_METAL_SOCK: &str = "__WHIZZLER_CC_METAL_SOCK";
/// Part C (internal): resolved absolute path to the `metal-tscc` binary.
pub const CC_METAL_EXE: &str = "__WHIZZLER_CC_METAL_EXE";
/// Part C (internal): the executable's own crate was compiled without Cargo incremental,
/// so its snapshot comes from a cold link (§3.10 "rebuild after a dependency fast patch").
pub const SPLICE_COLD: &str = "__WHIZZLER_SPLICE_COLD";

// ---- build path: internal context (Appendix A §5b) and fixed internals (§3.0) ----
pub const TC_FINGERPRINT: &str = "__WHIZZLER_TC_FINGERPRINT";
/// Per-build session file written atomically when cold compiler fingerprinting overlaps Cargo startup.
pub const TC_FINGERPRINT_FILE: &str = "__WHIZZLER_TC_FINGERPRINT_FILE";
pub const TC_COMMIT: &str = "__WHIZZLER_TC_COMMIT";
pub const TC_RELEASE: &str = "__WHIZZLER_TC_RELEASE";
pub const TC_HOST: &str = "__WHIZZLER_TC_HOST";
pub const TC_BOOTSTRAP: &str = "__WHIZZLER_TC_BOOTSTRAP";
pub const GEN_DYLIB: &str = "__WHIZZLER_GEN_DYLIB";
pub const GEN_ENGINE: &str = "__WHIZZLER_GEN_ENGINE";
/// Cached 64-char lowercase hex BLAKE3 digest of the active backend plugin binary.
pub const BACKEND_BLAKE3: &str = "__WHIZZLER_BACKEND_BLAKE3";
/// Cached resolved macOS Xcode/CLT `clang` path to bypass `/usr/bin/cc` (`xcrun`) and cc-alias.
pub const MACOS_LINKER: &str = "__WHIZZLER_MACOS_LINKER";
/// Cached resolved macOS Xcode/CLT `ld` (`ld64`) path for direct linking without clang driver overhead.
pub const MACOS_LD: &str = "__WHIZZLER_MACOS_LD";
/// Resolved fast linker policy/tool handed from frontdesk to `rustcwrap`
/// (`ld64|wild|mold|lld|auto:wild|auto:mold|auto:lld|lld-link|auto:lld-link|system`).
pub const FAST_LINKER: &str = "__WHIZZLER_FAST_LINKER";
/// Values of [`FAST_LINKER`] when `LinkerChoice::Auto` detected a Linux fast linker:
/// preserves ELF `splice` (`cc`) for dev executables while passing `-fuse-ld=<ld>` for
/// cold and non-splice links.
pub const FAST_LINKER_AUTO_WILD: &str = "auto:wild";
pub const FAST_LINKER_AUTO_MOLD: &str = "auto:mold";
pub const FAST_LINKER_AUTO_LLD: &str = "auto:lld";
/// Value of [`FAST_LINKER`] when `LinkerChoice::Auto` detected `lld-link` on Windows MSVC:
/// preserves PE64 `splice` (`link.exe`) for dev executables while using `lld-link` elsewhere.
pub const FAST_LINKER_AUTO_LLD_LINK: &str = "auto:lld-link";
/// Set to `1` when fail-closed auto dev-dylib eligibility is enabled for third-party `-O0` registry crates.
pub const DEV_DYLIB_ACTIVE: &str = "__WHIZZLER_DEV_DYLIB_ACTIVE";
/// Set to a per-build 128-bit random hex nonce by frontdesk when opt-in `--fast-deps` /
/// `WHIZZLER_FAST_DEPS_SKIP` passed build-level release/LTO/PGO isolation; verified by
/// `rustcwrap` against an owner-only token file under `<home>/run/fast-deps-<nonce>.tok`
/// containing the active engine ID (prevents `build.rs` `cargo:rustc-env` spoofing).
pub const FAST_DEPS_SKIP_ACTIVE: &str = "__WHIZZLER_FAST_DEPS_SKIP";
pub const GEN_EH: &str = "__WHIZZLER_GEN_EH";
pub const GEN_EH_MSVC: &str = "__WHIZZLER_GEN_EH_MSVC";
pub const GEN_FOREIGN: &str = "__WHIZZLER_GEN_FOREIGN";
pub const GEN_MACRO_EPOCH: &str = "__WHIZZLER_GEN_MACRO_EPOCH";
pub const GEN_MACRO_OPT: &str = "__WHIZZLER_GEN_MACRO_OPT";
pub const GEN_TIER: &str = "__WHIZZLER_GEN_TIER";
pub const CPU_ZTHREADS: &str = "__WHIZZLER_CPU_ZTHREADS";
pub const CPU_LLVM: &str = "__WHIZZLER_CPU_LLVM";
pub const CPU_QOS: &str = "__WHIZZLER_CPU_QOS";
pub const TREE_REMAP: &str = "__WHIZZLER_TREE_REMAP";
pub const TREE_TOP: &str = "__WHIZZLER_TREE_TOP";
pub const TREE_FRESH: &str = "__WHIZZLER_TREE_FRESH";
/// Enable native dev dependency scheduling on a cold build.
pub const COLD_DEV_DEPS: &str = "__WHIZZLER_COLD_DEV_DEPS";
/// Set on every cold shelf build (even when project config specifies `incremental`),
/// used for cold direct-`rustc` routing and cold `-Zthreads` scaling.
pub const TREE_COLD: &str = "__WHIZZLER_TREE_COLD";
/// The resolved target dir of the build (templating and the leak scan of the wrapper).
pub const TREE_YARD: &str = "__WHIZZLER_TREE_YARD";
pub const DOC_TOOL: &str = "__WHIZZLER_DOC_TOOL";
pub const DOC_CODEGEN: &str = "__WHIZZLER_DOC_CODEGEN";
pub const SLOT_DIR: &str = "__WHIZZLER_SLOT_DIR";
pub const SLOT_COUNT: &str = "__WHIZZLER_SLOT_COUNT";
pub const SLOT_BUILD: &str = "__WHIZZLER_SLOT_BUILD";
pub const SLOT_JOBS: &str = "__WHIZZLER_SLOT_JOBS";
pub const SLOT_JOBSERVER: &str = "__WHIZZLER_SLOT_JOBSERVER";
pub const SLOT_HELD: &str = "__WHIZZLER_SLOT_HELD";
pub const SETUP_PRINT_ID: &str = "__WHIZZLER_CONFIG_ID";
pub const LTO_STASH: &str = "__WHIZZLER_LTO_CACHE";
pub const LTO_STASH_ID: &str = "__WHIZZLER_LTO_CACHE_ID";
pub const LTO_SKIP: &str = "__WHIZZLER_NO_LTO";
pub const LIBS_LAZY_ONE: &str = "__WHIZZLER_LAZY_LIB";
pub const CLOCK_RUN_ID: &str = "__WHIZZLER_TIMINGS_ID";
pub const CPU_BACKEND_LANES: &str = "__WHIZZLER_BACKEND_THREADS";
/// Build-start live available host RAM snapshot (MiB) shared between Zygote and pool requests.
pub const ZYGOTE_AVAIL_MB: &str = "__WHIZZLER_ZYGOTE_AVAIL_MB";
/// Per-build TSV table of critical-path crate priority tiers (`<crate>\t<tier>\t<weight>`).
pub const CRITPATH_FILE: &str = "__WHIZZLER_CRITPATH_FILE";
/// Per-build 64-byte `mmap` coordination page tracking active spine frontends and bg rlibs.
pub const SCHED_SHM: &str = "__WHIZZLER_SCHED_SHM";
/// Per-build Unix domain socket path for `frontdesk::inflight` background `.rlib` coordination.
pub const INFLIGHT_SOCK: &str = "__WHIZZLER_INFLIGHT_SOCK";
/// Requests atomic temp-file + `rename` `.rlib` emission in `wz-mir` for handed-off libraries.
pub const EARLY_RLIB_ATOMIC: &str = "__WHIZZLER_EARLY_RLIB_ATOMIC";
/// Marks a critical-path spine library for lowered `early_rmeta` activation thresholds.
pub const SPINE_UNIT: &str = "__WHIZZLER_SPINE_UNIT";
/// Marks a cold build whose depot had zero units at build start (skips futile hit probes).
pub const DEPOT_EMPTY: &str = "__WHIZZLER_DEPOT_EMPTY";

// ---- build path: contract knobs the front end derives (§3.2.1) -------------------
pub const LTO: &str = "WHIZZLER_LTO";
pub const DEV_LAZY: &str = "WHIZZLER_DEV_LAZY";
pub const GENERIC_CACHE_STATS: &str = "WHIZZLER_GENERIC_CACHE_STATS";

// ---- build path: names owned by Cargo, rustc, rustup, clippy or the OS -----------
pub const RUSTC_WRAPPER: &str = "RUSTC_WRAPPER";
pub const RUSTC_WORKSPACE_WRAPPER: &str = "RUSTC_WORKSPACE_WRAPPER";
pub const RUSTDOC_WRAPPER: &str = "RUSTDOC_WRAPPER";
pub const RUSTC: &str = "RUSTC";
pub const RUSTDOC: &str = "RUSTDOC";
pub const RUSTC_BOOTSTRAP: &str = "RUSTC_BOOTSTRAP";
pub const CARGO: &str = "CARGO";
pub const CARGO_HOME: &str = "CARGO_HOME";
pub const CARGO_INSTALL_ROOT: &str = "CARGO_INSTALL_ROOT";
pub const CARGO_ENCODED_RUSTFLAGS: &str = "CARGO_ENCODED_RUSTFLAGS";
pub const CARGO_BUILD_RUSTC_WRAPPER: &str = "CARGO_BUILD_RUSTC_WRAPPER";
pub const RUST_TARGET_PATH: &str = "RUST_TARGET_PATH";
pub const USER_HOME: &str = "HOME";
pub const USERPROFILE: &str = "USERPROFILE";
pub const RUSTUP_HOME: &str = "RUSTUP_HOME";
pub const CARGO_TARGET_DIR: &str = "CARGO_TARGET_DIR";
pub const CARGO_BUILD_TARGET_DIR: &str = "CARGO_BUILD_TARGET_DIR";
pub const CARGO_BUILD_JOBS: &str = "CARGO_BUILD_JOBS";
pub const CARGO_INCREMENTAL: &str = "CARGO_INCREMENTAL";
pub const CARGO_BUILD_INCREMENTAL: &str = "CARGO_BUILD_INCREMENTAL";
pub const CARGO_MAKEFLAGS: &str = "CARGO_MAKEFLAGS";
pub const MAKEFLAGS: &str = "MAKEFLAGS";
pub const CARGO_MANIFEST_DIR: &str = "CARGO_MANIFEST_DIR";
pub const CARGO_PKG_NAME: &str = "CARGO_PKG_NAME";
pub const CARGO_CRATE_NAME: &str = "CARGO_CRATE_NAME";
pub const OUT_DIR: &str = "OUT_DIR";
pub const DYLD_FALLBACK_LIBRARY_PATH: &str = "DYLD_FALLBACK_LIBRARY_PATH";
pub const SDKROOT: &str = "SDKROOT";
pub const DEVELOPER_DIR: &str = "DEVELOPER_DIR";
pub const CLIPPY_DISABLE_DOCS_LINKS: &str = "CLIPPY_DISABLE_DOCS_LINKS";
pub const CLIPPY_ARGS: &str = "CLIPPY_ARGS";
pub const CLIPPY_INTERNAL_ARGS: &str = "__CLIPPY_INTERNAL_ARGS";
pub const CLIPPY_CONF_DIR: &str = "CLIPPY_CONF_DIR";
pub const MSVC_LIB: &str = "LIB";
pub const DISPLAY: &str = "DISPLAY";
pub const WAYLAND_DISPLAY: &str = "WAYLAND_DISPLAY";
pub const SSH_CONNECTION: &str = "SSH_CONNECTION";
pub const SSH_TTY: &str = "SSH_TTY";
/// Suffix of the Apple deployment-target variables (`MACOSX_DEPLOYMENT_TARGET`, …).
pub const DEPLOYMENT_TARGET_SUFFIX: &str = "_DEPLOYMENT_TARGET";

// ---- names owned by Cargo, rustup or the OS ------------------------------------------
pub const PATH: &str = "PATH";
pub const RUSTUP_TOOLCHAIN: &str = "RUSTUP_TOOLCHAIN";
pub const CI: &str = "CI";
pub const SOURCE_DATE_EPOCH: &str = "SOURCE_DATE_EPOCH";
pub const TMPDIR: &str = "TMPDIR";
pub const PATHEXT: &str = "PATHEXT";

/// The process environment the pool worker keeps on Unix (§3.3.1); the rest is sent per request.
pub const POOL_BASELINE_UNIX: [&str; 16] = [
    "PATH",
    "HOME",
    "TMPDIR",
    "USER",
    "LANG",
    "LC_ALL",
    "RUSTUP_HOME",
    "CARGO_HOME",
    HOME,
    CORE_LIB,
    STORE,
    GENERIC_CACHE,
    RMETA_CACHE_MB,
    WORKER_SOFT_RSS_MB,
    WORKER_MAX_RSS_MB,
    CACHE_DIR,
];

/// Additional baseline names on Windows (§3.3.1); `ProgramFiles*` is matched as a prefix.
pub const POOL_BASELINE_WINDOWS: [&str; 24] = [
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "HOMEDRIVE",
    "HOMEPATH",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "ProgramFiles",
    "ProgramData",
    "VCToolsInstallDir",
    "VSINSTALLDIR",
    "WindowsSdkDir",
    "INCLUDE",
    "LIB",
    CORE_LIB,
    RMETA_CACHE_MB,
    WORKER_SOFT_RSS_MB,
    WORKER_MAX_RSS_MB,
];

/// One row of `whizzler help env`.
pub struct PublicKnob {
    pub name: &'static str,
    pub default: &'static str,
    pub summary: &'static str,
}

const fn knob(name: &'static str, default: &'static str, summary: &'static str) -> PublicKnob {
    PublicKnob { name, default, summary }
}

/// The public `WHIZZLER_*` knobs listed by `whizzler help env`, grouped as the help shows them.
pub const PUBLIC_KNOBS: &[PublicKnob] = &[
    knob(HOME, "~/.whizzler", "Home of the installation, the default depot and caches"),
    knob(STORE, "pins, then <home>/depot", "Depot root, used verbatim; overrides every pin"),
    knob(UPSTREAM_STORE, "unset", "Read-only upstream depot: a path or an http(s):// mirror"),
    knob(STORE_NO_CLONE, "off", "Copy outputs instead of cloning them"),
    knob(STORE_PACK, "on (Unix)", "Pack objects that cannot be cloned; 0 turns it off"),
    knob(STORE_HARDLINK, "on (Unix non-CoW)", "Hard-link read-only library deps on non-CoW Unix; 0 turns it off"),
    knob(STORE_MAX_SIZE, "auto (5% vol, 5-50 GiB)", "Automatic depot size cap: SIZE (e.g. 20G), auto, or off"),
    knob(TARGET_SWEEP, "on", "Sweep superseded target/ binaries and deps in the background; 0 turns it off"),
    knob(STORE_VERIFY, "off", "Fully re-hash every object read and quarantine damaged ones"),
    knob(REPLAY, "on", "Restore a whole unchanged tree without running Cargo; 0 turns it off"),
    knob(REPLAY_SYNC, "off", "Record whole-tree restores before exiting instead of in the background"),
    knob(REPLAY_TRACE, "off", "Explain whole-tree restore decisions"),
    knob(BUILD_SCRIPT_CACHE, "on (Unix)", "Cache build-script output; 0 turns it off"),
    knob(BUILD_SCRIPT_CACHE_LOG, "off", "Log build-script cache hits and stores"),
    knob(PLUGIN, "discovered", "The backend plugin file to use"),
    knob(V2_PLUGIN, "discovered", "Plugin file for --codegen whizzler / --codegen whizzler-v2"),
    knob(CORE_LIB, "discovered", "Explicit path to the shared libwhizzler_core compiler library"),
    knob(PLUGIN_ALLOW_UNTRUSTED, "off", "Accept a plugin that fails the trust check, with a warning"),
    knob(STRICT, "off", "Never fall back to LLVM; fail with exit 1 instead"),
    knob(FALLBACK, "off", "Fallback policy for unsupported backend constructs: off, llvm (or 1), or forbid"),
    knob(POOL_OFF, "off", "Turn off the whizzlerd pool; every unit spawns rustc"),
    knob(POOL_SIZE, "CPUs, 2-8", "Pool workers per lane, 1-32"),
    knob(POOL_EXE, "discovered", "The whizzlerd executable to use"),
    knob(POOL_COLD, "off", "Route cold builds through the whizzlerd pool instead of direct rustc"),
    knob(ZYGOTE_OFF, "off", "Disable early Zygote cold-pool worker pre-forking"),
    knob(ZYGOTE_FULL_THROTTLE, "off", "Opt-in full-throttle mode pushing Zygote to max RAM usage"),
    knob(HOTEDIT_OFF, "off", "Never skip Cargo for a fast edit"),
    knob(HOTEDIT_EXPLAIN, "off", "Explain fast-edit hits and misses"),
    knob(HOTEDIT_PRUNE_OFF, "off", "Compile whole bodies in fast-edit compiles"),
    knob(SPLICE_OFF, "off", "Always run the real linker (also disables fast edit on x86-64)"),
    knob(SPLICE_REPORT, "off", "Print a Patch-linked line for every patched link"),
    knob(MACRO_FORCE, "off", "Compile host macros with whizzler where the default is LLVM"),
    knob(MACRO_OFF, "off", "Compile host macros with LLVM; wins over WHIZZLER_MACRO_FORCE"),
    knob(CPU_BUDGET, "adaptive", "CPU budget: adaptive, quiet, full or a number of cores"),
    knob(CPU_CONCURRENCY, "from the budget", "Cargo job count, passed as -j when you give none"),
    knob(CPU_FRONTEND, "adaptive", "Frontend threads (-Zthreads); 1 means serial"),
    knob(CPU_SHARING_OFF, "off", "Turn off the CPU slots concurrent builds share"),
    knob(CODEGEN_THREADS, "unlimited", "Cap on extra codegen threads"),
    knob(CC_OFF, "off", "Turn off the C/C++ cache (built-in and ccache mode)"),
    knob(CC_BUILTIN, "off", "Use the built-in C/C++ cache even when ccache qualifies"),
    knob(COMPILE_STD, "off", "Compile std with whizzler (-Zbuild-std)"),
    knob(REMAP_OFF, "off", "No --remap-path-prefix and no relocatable keys"),
    knob(COLD_INCREMENTAL, "off", "Keep Cargo incremental on cold builds"),
    knob(PIN_CARGO, "resolved", "The cargo executable to run"),
    knob(PIN_RUSTC, "resolved", "The rustc executable to pin as RUSTC"),
    knob(FAST_INSTALL_OFF, "off", "Send install --path through Cargo every time"),
    knob(LINKER, "auto", "Fast linker policy override: auto, ld64, wild, mold, lld or system"),
    knob(DEV_DYLIB, "off", "Fail-closed auto dev-dylib linking for third-party -O0 crates (0 disables)"),
    knob(DEV_EARLY_CUTOFF, "on (dev -O0)", "Dev/test-only -O0 Cargo rmeta early cutoff and downstream depot reuse; 0 turns it off"),
    knob(FAST_DEPS_SKIP, "off", "Opt-in: skip redundant checks on -O0 registry dependencies"),
    knob(SCOPED_TESTS, "on", "Call-graph-scoped warm test runs; 0 runs the full test suite"),
    knob(PGO, "off", "Profile-guided optimization mode (off, record, sample, use, auto)"),
    knob(PGO_PROFILE, "unset", "Path to a .wzpgo v1 profile file for PGO use mode"),
    knob(PGO_OUT, "unset", "Output file or directory for recorded .wzpgo profile shards"),
    knob(EXPLAIN, "off", "Print routing decisions per unit"),
    knob(KEYLOG_DIR, "unset", "Directory for one key log per unit"),
    knob(REPROBE, "off", "Always run rustc probes fresh"),
    knob(TIMINGS_LOG, "unset", "Append TSV timing rows to this file"),
    knob(KIT_REPO, "the official repository", "owner/repo that kit upgrade downloads from"),
    knob(LIVE_DEBOUNCE, "150ms", "Wait after a change before rebuilding (3ms by default for hot reload)"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use wz_runtime::conductor::env_registry::lookup;

    #[test]
    fn names_every_public_knob_is_registered() {
        for knob in PUBLIC_KNOBS {
            assert!(lookup(knob.name).is_some(), "{} is not in the environment registry", knob.name);
        }
    }

    #[test]
    fn names_internal_markers_keep_the_double_underscore() {
        for name in [ROLE_WRAPPER, ROLE_RUSTDOC, ROLE_LINK, ROLE_CC, CACHE_ROOT, CACHE_BYPASS, CC_OBJDIR, SESSION, BACKEND_BLAKE3, MACOS_LINKER, MACOS_LD] {
            assert!(name.starts_with(HANDOFF_FAMILY), "{name}");
        }
    }
}
