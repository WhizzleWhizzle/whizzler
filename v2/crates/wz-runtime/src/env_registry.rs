//! Declarative environment variable allow-list (`EnvRegistry`) and immutable
//! environment snapshots (`EnvSource`, `ChildEnv`).
//!
//! Strictly enforces Whizzler v2 environment contracts with zero legacy retired names.

use std::collections::BTreeMap;
use std::fmt;
use std::process::Command;
use std::sync::OnceLock;

use crate::conductor::env_registry::{
    EnvClass as ConductorEnvClass, EnvVar as ConductorEnvVar, Readers,
};
use crate::hash::{Blake3Hasher, Digest};

/// Classification of an environment variable in the Whizzler v2 registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EnvClass {
    /// Can alter generated machine code, ABI, symbols, debug paths, or diagnostics.
    /// MUST be folded into compilation and depot cache keys.
    CodegenAffecting,
    /// Operational knob (cache paths, daemon sockets, thread caps, telemetry/logs)
    /// that MUST NOT invalidate compiled artifact cache keys.
    CacheKeyNeutral,
    /// Diagnostic, debug, or testing flag with explicit cache-key and bypass annotations.
    InternalFlag {
        affects_cache_key: bool,
        bypass_cache: bool,
    },
}

/// Alias matching the specification's category terminology.
pub type EnvCategory = EnvClass;

/// Declarative registry entry for a single allow-listed environment variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvSpec {
    pub name: &'static str,
    pub class: EnvClass,
    pub disables_lto_object_cache: bool,
    pub description: &'static str,
}

impl EnvSpec {
    /// Returns `true` if this variable must be folded into compilation/depot cache keys.
    #[inline]
    pub const fn affects_codegen(&self) -> bool {
        match self.class {
            EnvClass::CodegenAffecting => true,
            EnvClass::CacheKeyNeutral => false,
            EnvClass::InternalFlag {
                affects_cache_key, ..
            } => affects_cache_key,
        }
    }

    /// Returns `true` if setting this variable active requests bypassing compilation caches.
    #[inline]
    pub const fn bypasses_cache(&self) -> bool {
        match self.class {
            EnvClass::InternalFlag { bypass_cache, .. } => bypass_cache,
            EnvClass::CodegenAffecting | EnvClass::CacheKeyNeutral => false,
        }
    }
}

/// Error returned when attempting to insert an unregistered environment variable into [`ChildEnv`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownEnvVarError {
    pub name: String,
}

impl fmt::Display for UnknownEnvVarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "environment variable {:?} is not registered in the Whizzler v2 EnvRegistry",
            self.name
        )
    }
}

impl std::error::Error for UnknownEnvVarError {}

const CODEGEN: EnvClass = EnvClass::CodegenAffecting;
const NEUTRAL: EnvClass = EnvClass::CacheKeyNeutral;

#[derive(Clone, Copy)]
enum CanonicalKind {
    DriverOnly,
    Diagnostic,
    Codegen,
    Internal {
        conductor_class: ConductorEnvClass,
        bypass_cache: bool,
    },
}

#[derive(Clone, Copy)]
struct CanonicalWhizzlerSpec {
    name: &'static str,
    kind: CanonicalKind,
    readers: Readers,
    lto_cache_safe: bool,
    description: &'static str,
}

impl CanonicalWhizzlerSpec {
    const fn env_class(self) -> EnvClass {
        match self.kind {
            CanonicalKind::Codegen => CODEGEN,
            CanonicalKind::DriverOnly | CanonicalKind::Diagnostic => NEUTRAL,
            CanonicalKind::Internal {
                conductor_class,
                bypass_cache,
            } => EnvClass::InternalFlag {
                affects_cache_key: matches!(conductor_class, ConductorEnvClass::AffectsCodegen),
                bypass_cache,
            },
        }
    }

    const fn conductor_class(self) -> ConductorEnvClass {
        match self.kind {
            CanonicalKind::DriverOnly => ConductorEnvClass::DriverOnly,
            CanonicalKind::Diagnostic => ConductorEnvClass::Diagnostic,
            CanonicalKind::Codegen => ConductorEnvClass::AffectsCodegen,
            CanonicalKind::Internal { conductor_class, .. } => conductor_class,
        }
    }
}

/// Single authoritative table of every live `WHIZZLER_*` / `WHIZZLERD_*` variable.
///
/// Both [`EnvRegistry::global`] and `conductor::env_registry::REGISTRY` project directly
/// from this table so names, codegen impact, and LTO-cache safety (`lto_cache_safe ==
/// !disables_lto_object_cache`) cannot drift.
const WHIZZLER_VARS: &[CanonicalWhizzlerSpec] = &[
    // --- Depot & storage ---
    CanonicalWhizzlerSpec { name: "WHIZZLER_HOME", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Home of the installation, the default depot and caches" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_STORE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Depot root, used verbatim; overrides every pin" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_UPSTREAM_STORE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Read-only upstream depot: a path or an http(s):// mirror" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_STORE_NO_CLONE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Copy outputs instead of cloning them" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_STORE_PACK", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Pack objects that cannot be cloned; 0 turns it off" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_STORE_HARDLINK", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Hard-link read-only library deps on non-CoW Unix; 0 turns it off" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_STORE_MAX_SIZE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Automatic depot size cap: SIZE (e.g. 20G), auto, or off" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_TARGET_SWEEP", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Sweep superseded target/ binaries and deps in the background; 0 turns it off" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_STORE_VERIFY", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Fully re-hash every object read and quarantine damaged ones" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_REPLAY", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Restore a whole unchanged tree without running Cargo; 0 turns it off" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_REPLAY_SYNC", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Record whole-tree restores before exiting instead of in the background" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_HOTEDIT_SYNC", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Record fast-edit hot-state before exiting instead of in the background" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_REPLAY_TRACE", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Explain whole-tree restore decisions" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_BUILD_SCRIPT_CACHE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Cache build-script output; 0 turns it off" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_BUILD_SCRIPT_CACHE_LOG", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER.union(Readers::STORE), lto_cache_safe: true, description: "Log build-script cache hits and stores" },
    // --- Plugin, pool & strictness ---
    CanonicalWhizzlerSpec { name: "WHIZZLER_PLUGIN", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "The backend plugin file to use" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_V2_PLUGIN", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Plugin file for --codegen whizzler / --codegen whizzler-v2" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CORE_LIB", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Explicit path to the shared libwhizzler_core compiler library" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_PLUGIN_ALLOW_UNTRUSTED", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Accept a plugin that fails the trust check, with a warning" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_STRICT", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Never fall back to LLVM; fail with exit 1 instead" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_POOL_OFF", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Turn off the whizzlerd pool; every unit spawns rustc" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_POOL_SIZE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Pool workers per lane, 1-32" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_POOL_EXE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "The whizzlerd executable to use" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_POOL_COLD", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Route cold builds through the whizzlerd pool instead of direct rustc" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_ZYGOTE_OFF", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Disable early Zygote cold-pool worker pre-forking" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_ZYGOTE_FULL_THROTTLE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Opt-in full-throttle mode pushing Zygote cold workers to max RAM usage" },
    CanonicalWhizzlerSpec { name: "WHIZZLERD_SOCK", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Explicit whizzlerd daemon socket or endpoint file" },
    // --- Hot-edit & binary patching ---
    CanonicalWhizzlerSpec { name: "WHIZZLER_HOTEDIT_OFF", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Never skip Cargo for a fast edit" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_HOTEDIT_EXPLAIN", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER, lto_cache_safe: true, description: "Explain fast-edit hits and misses" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_HOTEDIT_PRUNE_OFF", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Compile whole bodies in fast-edit compiles" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_SPLICE_OFF", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Always run the real linker (also disables fast edit on x86-64)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_SPLICE_REPORT", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER, lto_cache_safe: true, description: "Print a Patch-linked line for every patched link" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DELTA", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Enable incremental delta compilation in the resident daemon" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DELTA_TRACE", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Emit incremental delta compilation trace diagnostics" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DISABLE_DELTA_PATCH", kind: CanonicalKind::Internal { conductor_class: ConductorEnvClass::DriverOnly, bypass_cache: false }, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Force full relink instead of binary hot-patching" },
    // --- Host macros, CPU budget & C/C++ cache ---
    CanonicalWhizzlerSpec { name: "WHIZZLER_MACRO_FORCE", kind: CanonicalKind::Codegen, readers: Readers::DRIVER, lto_cache_safe: false, description: "Compile host macros with whizzler where the default is LLVM" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_MACRO_OFF", kind: CanonicalKind::Codegen, readers: Readers::DRIVER, lto_cache_safe: false, description: "Compile host macros with LLVM; wins over WHIZZLER_MACRO_FORCE" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CPU_BUDGET", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "CPU budget: adaptive, quiet, full or a number of cores" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CPU_CONCURRENCY", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Cargo job count, passed as -j when you give none" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CPU_FRONTEND", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Frontend threads (-Zthreads); 1 means serial" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CPU_SHARING_OFF", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Turn off the CPU slots concurrent builds share" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CODEGEN_THREADS", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Cap on extra codegen threads" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CC_OFF", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Turn off the C/C++ cache (built-in and ccache mode)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CC_BUILTIN", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Use the built-in C/C++ cache even when ccache qualifies" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CC_METAL", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Accelerate tree-sitter parser.c compiles via the Apple Silicon Metal daemon (default on; 0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CC_METAL_BIN", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Path to the metal-tscc binary used for Apple Silicon tree-sitter acceleration" },
    // --- Driver build behavior ---
    CanonicalWhizzlerSpec { name: "WHIZZLER_COMPILE_STD", kind: CanonicalKind::Codegen, readers: Readers::DRIVER, lto_cache_safe: false, description: "Compile std with whizzler (-Zbuild-std)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_REMAP_OFF", kind: CanonicalKind::Codegen, readers: Readers::DRIVER, lto_cache_safe: false, description: "No --remap-path-prefix and no relocatable keys" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_COLD_INCREMENTAL", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Keep Cargo incremental on cold builds" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_PIN_CARGO", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "The cargo executable to run" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_PIN_RUSTC", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "The rustc executable to pin as RUSTC" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_FAST_INSTALL_OFF", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: false, description: "Send install --path through Cargo every time" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LINKER", kind: CanonicalKind::Codegen, readers: Readers::DRIVER, lto_cache_safe: false, description: "Fast linker policy override (auto, ld64, wild, mold, lld, system)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DEV_DYLIB", kind: CanonicalKind::Codegen, readers: Readers::DRIVER, lto_cache_safe: false, description: "Toggle fail-closed automatic dev-dylib linking for third-party crates (0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_EXPLAIN", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER, lto_cache_safe: true, description: "Print routing decisions per unit" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_KEYLOG_DIR", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER, lto_cache_safe: true, description: "Directory for one key log per unit" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_REPROBE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Always run rustc probes fresh" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_TIMINGS_LOG", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Append TSV timing rows to this file" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_TIME", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Print per-phase compilation timing breakdown" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_KIT_REPO", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "owner/repo that kit upgrade downloads from" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LIVE_DEBOUNCE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Wait this long after a change before live rebuilds" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LIVE_TRACE", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Show live revision timings and patch diagnostics" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LIVE_DISPATCH", kind: CanonicalKind::Codegen, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: false, description: "Emit dev-only frameless live-dispatch stubs and link the patch agent (-O0)" },
    // --- Clean-room v2 compiler knobs & runtime settings ---
    CanonicalWhizzlerSpec { name: "WHIZZLER_V2_EMITTER", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Select Whizzler v2 object emitter backend (arm64, x86_64, ir-only)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_OPT_LEVEL", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Override Whizzler v2 optimization level (0, 1, 2, 3, s, z)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CPU", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Target CPU microarchitecture override for Whizzler v2 codegen" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_TARGET_FEATURES", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Explicit comma-separated target CPU feature override list" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_PATCH_WIDE", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Emit 14-byte wide hotpatch prologues on x86-64 for >2 GiB detours" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LTO", kind: CanonicalKind::Codegen, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: false, description: "Whizzler v2 LTO mode override (off, thin, fat)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_PGO", kind: CanonicalKind::Codegen, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: false, description: "Profile-guided optimization mode (off, record, sample, use, auto)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_PGO_PROFILE", kind: CanonicalKind::Codegen, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: false, description: "Path to a .wzpgo v1 profile file for PGO use mode" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_PGO_OUT", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Output file or directory for recorded .wzpgo profile shards" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LTO_LOG", kind: CanonicalKind::Diagnostic, readers: Readers::COMPILER, lto_cache_safe: true, description: "Optional file path for cross-crate LTO phase telemetry" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LTO_RAW", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Emit raw pre-LTO WZIR envelopes without LTO compression" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DYLIB_LTO", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Enable LTO across dylib crate boundaries" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DEV_LAZY", kind: CanonicalKind::Codegen, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: false, description: "Enable lazy dev-mode codegen on demand" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DEV_EARLY_CUTOFF", kind: CanonicalKind::Codegen, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: false, description: "Dev/test-only -O0 Cargo rmeta early cutoff and downstream depot reuse (default on; 0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_SCOPED_TESTS", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Default-on compiler call-graph test scoping for warm whizzler test runs (0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CRITPATH", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Default-on cold debug critical-path thread and priority steering (0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_EARLY_START", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER, lto_cache_safe: true, description: "Default-on cold debug early binary and proc-macro start via background rlib handoff (0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LAZY_LIBS", kind: CanonicalKind::Codegen, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: false, description: "Enable lazy rlib materialization for dev builds" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DEBUGINFO", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Whizzler v2 debug information emission override" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_FALLBACK", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Fallback policy for unsupported backend constructs: off, llvm (or 1), or forbid" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_ENABLE_MONO_CACHE", kind: CanonicalKind::Codegen, readers: Readers::COMPILER, lto_cache_safe: false, description: "Toggle cross-crate WFC6 canonical monomorphization cache" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_MONO_MIN_INSTS", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Minimum IR instruction count for post-opt WFC6 mono body caching" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_MONO_STATS", kind: CanonicalKind::Diagnostic, readers: Readers::COMPILER, lto_cache_safe: true, description: "Print mono cache hit and miss counts by instruction count" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_CACHE_DIR", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Base directory for Whizzler v2 local caches" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_RMETA_CACHE_MB", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "RmetaCache mapped RAM budget ceiling in MiB (default 256)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_WORKER_SOFT_RSS_MB", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Soft RSS ceiling in MiB for clearing resident whizzlerd caches between compiles (default 640; 0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_WORKER_MAX_RSS_MB", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Hard RSS ceiling in MiB for recycling resident whizzlerd workers between compiles (default 768; 0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_FAST_DEPS", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Toggle guarded fast_deps metadata bypass (default on; 0 disables)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_FAST_DEPS_SKIP", kind: CanonicalKind::Codegen, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: false, description: "Opt-in: skip redundant checks on -O0 registry dependencies" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_FUNCTION_CACHE", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Path to WFC6 compiled-function snapshot cache" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_FUNCTION_CACHE_RAM_MB", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "WFC6 in-RAM LRU staging budget in MiB" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_JOBS", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Worker pool concurrency ceiling override" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_THREADS", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Parallel compilation thread cap override" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_PARALLEL_FRONTEND", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Toggle parallel rustc frontend execution (0/1)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DAEMON_SOCKET", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Unix domain socket path for resident whizzlerd-v2" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DAEMON_ADDR", kind: CanonicalKind::DriverOnly, readers: Readers::COMPILER, lto_cache_safe: true, description: "Loopback TCP address for resident whizzlerd-v2" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_GENERIC_CACHE", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Directory for the cross-crate generic-instance function cache" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_GENERIC_CACHE_STATS", kind: CanonicalKind::Diagnostic, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "Print generic-instance cache hit/miss statistics" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_RAM_CACHE_MB", kind: CanonicalKind::DriverOnly, readers: Readers::DRIVER.union(Readers::COMPILER), lto_cache_safe: true, description: "In-memory function body cache budget in MiB for whizzlerd" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_LOG", kind: CanonicalKind::Diagnostic, readers: Readers::COMPILER, lto_cache_safe: true, description: "Whizzler runtime diagnostic log filter" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_TRACE", kind: CanonicalKind::Diagnostic, readers: Readers::COMPILER, lto_cache_safe: true, description: "Whizzler compilation trace destination" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_TIMINGS", kind: CanonicalKind::Diagnostic, readers: Readers::COMPILER, lto_cache_safe: true, description: "Toggle per-phase compilation timing reports" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_VERIFY", kind: CanonicalKind::Diagnostic, readers: Readers::COMPILER, lto_cache_safe: true, description: "Enable extra IR and register-allocator verification checks" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_VERIFY_IR", kind: CanonicalKind::Internal { conductor_class: ConductorEnvClass::Diagnostic, bypass_cache: false }, readers: Readers::COMPILER, lto_cache_safe: true, description: "Enable pass-boundary WZIR verification checks" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DUMP_IR", kind: CanonicalKind::Internal { conductor_class: ConductorEnvClass::Diagnostic, bypass_cache: true }, readers: Readers::COMPILER, lto_cache_safe: false, description: "Dump lowered/optimized WZIR for inspection (bypasses caches)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DUMP_ASM", kind: CanonicalKind::Internal { conductor_class: ConductorEnvClass::Diagnostic, bypass_cache: true }, readers: Readers::COMPILER, lto_cache_safe: false, description: "Dump generated assembly for inspection (bypasses caches)" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DISABLE_CACHE", kind: CanonicalKind::Internal { conductor_class: ConductorEnvClass::DriverOnly, bypass_cache: true }, readers: Readers::COMPILER, lto_cache_safe: false, description: "Bypass all compilation and function caches" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_DISABLE_LTO_CACHE", kind: CanonicalKind::Internal { conductor_class: ConductorEnvClass::DriverOnly, bypass_cache: true }, readers: Readers::COMPILER, lto_cache_safe: false, description: "Disable LTO object caching for debugging" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_FORCE_FULL_LTO", kind: CanonicalKind::Internal { conductor_class: ConductorEnvClass::AffectsCodegen, bypass_cache: false }, readers: Readers::COMPILER, lto_cache_safe: false, description: "Force full LTO and disable cached LTO object reuse" },
    CanonicalWhizzlerSpec { name: "WHIZZLER_STRICT_DETERMINISM", kind: CanonicalKind::Internal { conductor_class: ConductorEnvClass::AffectsCodegen, bypass_cache: false }, readers: Readers::COMPILER, lto_cache_safe: false, description: "Enforce strict determinism invariants across backend passes" },
    // --- Build-time only (excluded from `whizzler help env`) ---
    CanonicalWhizzlerSpec { name: "WHIZZLER_BUILD_TAG", kind: CanonicalKind::DriverOnly, readers: Readers::BUILD, lto_cache_safe: true, description: "Build-time version tag embedded by build.rs" },
];

/// Standard Rust, Cargo, and OS environment variables allow-listed by [`EnvRegistry::global`].
const STANDARD_VARS: &[EnvSpec] = &[
    // --- Standard Rust / Cargo / platform codegen-affecting variables ---
    EnvSpec {
        name: "RUSTFLAGS",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Additional flags forwarded to rustc",
    },
    EnvSpec {
        name: "CARGO_ENCODED_RUSTFLAGS",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Unit-separator-encoded rustc flags from Cargo",
    },
    EnvSpec {
        name: "RUSTC_BOOTSTRAP",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Permits unstable rustc features on non-nightly channels",
    },
    EnvSpec {
        name: "CARGO_CFG_TARGET_ARCH",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Target architecture cfg passed by Cargo",
    },
    EnvSpec {
        name: "CARGO_CFG_TARGET_OS",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Target OS cfg passed by Cargo",
    },
    EnvSpec {
        name: "CARGO_CFG_TARGET_ENV",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Target ABI/env cfg passed by Cargo",
    },
    EnvSpec {
        name: "CARGO_CFG_TARGET_FEATURE",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Target CPU feature cfgs passed by Cargo",
    },
    EnvSpec {
        name: "CARGO_PKG_NAME",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Cargo package name visible to env!() macros",
    },
    EnvSpec {
        name: "CARGO_PKG_VERSION",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Cargo package version visible to env!() macros",
    },
    EnvSpec {
        name: "CARGO_CRATE_NAME",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Crate name visible to build and compilation",
    },
    EnvSpec {
        name: "OUT_DIR",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Build script output directory visible to include!() / env!()",
    },
    EnvSpec {
        name: "OPT_LEVEL",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Cargo build profile optimization level",
    },
    EnvSpec {
        name: "PROFILE",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Cargo build profile name",
    },
    EnvSpec {
        name: "TARGET",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Target triple configured by Cargo",
    },
    EnvSpec {
        name: "DEBUG",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Cargo debuginfo setting",
    },
    EnvSpec {
        name: "MACOSX_DEPLOYMENT_TARGET",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Minimum macOS deployment version affecting Mach-O/ABI output",
    },
    EnvSpec {
        name: "IPHONEOS_DEPLOYMENT_TARGET",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Minimum iOS deployment version affecting Mach-O/ABI output",
    },
    EnvSpec {
        name: "SDKROOT",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Apple SDK root path affecting headers and linker inputs",
    },
    EnvSpec {
        name: "SOURCE_DATE_EPOCH",
        class: CODEGEN,
        disables_lto_object_cache: false,
        description: "Reproducible build timestamp epoch",
    },
    // --- Standard operational / process-spawning variables (cache-key neutral) ---
    EnvSpec {
        name: "CARGO_MAKEFLAGS",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Cargo jobserver flags",
    },
    EnvSpec {
        name: "MAKEFLAGS",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "GNU Make jobserver flags",
    },
    EnvSpec {
        name: "PATH",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Executable search path",
    },
    EnvSpec {
        name: "HOME",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "User home directory",
    },
    EnvSpec {
        name: "TMPDIR",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Temporary directory path",
    },
    EnvSpec {
        name: "LANG",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Process locale setting",
    },
    EnvSpec {
        name: "LC_ALL",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Process locale override",
    },
    EnvSpec {
        name: "TERM",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Terminal type for diagnostics",
    },
    EnvSpec {
        name: "NO_COLOR",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Disables ANSI color output in diagnostics",
    },
    EnvSpec {
        name: "CLICOLOR",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Controls ANSI color output in CLI diagnostics",
    },
    EnvSpec {
        name: "CLICOLOR_FORCE",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Forces ANSI color output in CLI diagnostics",
    },
    EnvSpec {
        name: "LD_LIBRARY_PATH",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Dynamic linker library search path on ELF Unix",
    },
    EnvSpec {
        name: "DYLD_LIBRARY_PATH",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Dynamic linker library search path on macOS",
    },
    EnvSpec {
        name: "DYLD_FALLBACK_LIBRARY_PATH",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Fallback dynamic linker library search path on macOS",
    },
    EnvSpec {
        name: "SYSTEMROOT",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Windows system root directory",
    },
    EnvSpec {
        name: "PATHEXT",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Windows executable extension list",
    },
    EnvSpec {
        name: "__WHIZZLER_BACKEND_BLAKE3",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Driver-memoized 64-hex BLAKE3 digest of the active backend plugin binary",
    },
    EnvSpec {
        name: "__WHIZZLER_MACOS_LINKER",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Driver-resolved macOS Xcode/CLT clang path bypassing xcrun and cc-alias",
    },
    EnvSpec {
        name: "__WHIZZLER_MACOS_LD",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Driver-resolved macOS Xcode/CLT ld64 path bypassing clang driver overhead",
    },
    EnvSpec {
        name: "__WHIZZLER_ZYGOTE_AVAIL_MB",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Build-start live available host RAM snapshot in MiB for consistent Zygote sizing",
    },
    EnvSpec {
        name: "__WHIZZLER_CRITPATH_FILE",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Per-build TSV table of critical-path crate priority tiers and bottom-level weights",
    },
    EnvSpec {
        name: "__WHIZZLER_SCHED_SHM",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Per-build 64-byte shared-memory coordination page for active spine frontend counters",
    },
    EnvSpec {
        name: "__WHIZZLER_INFLIGHT_SOCK",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Per-build Unix domain socket path for frontdesk background rlib handoff and link barriers",
    },
    EnvSpec {
        name: "__WHIZZLER_EARLY_RLIB_ATOMIC",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Requests atomic temporary-file plus rename rlib archive writing for backgrounded libraries",
    },
    EnvSpec {
        name: "__WHIZZLER_SPINE_UNIT",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Marks a critical-path spine library eligible for lowered early-rmeta thresholds",
    },
    EnvSpec {
        name: "__WHIZZLER_DEPOT_EMPTY",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "Marks a cold build whose depot had zero units at start so empty-depot lookups can be skipped",
    },
];

/// Backing storage for `conductor::env_registry::REGISTRY`, projected from [`WHIZZLER_VARS`].
pub(crate) const CONDUCTOR_REGISTRY_STORAGE: [ConductorEnvVar; WHIZZLER_VARS.len()] = {
    let mut out = [ConductorEnvVar {
        name: "",
        doc: "",
        class: ConductorEnvClass::DriverOnly,
        lto_cache_safe: true,
        readers: Readers::DRIVER,
    }; WHIZZLER_VARS.len()];
    let mut i = 0;
    while i < WHIZZLER_VARS.len() {
        let s = WHIZZLER_VARS[i];
        out[i] = ConductorEnvVar {
            name: s.name,
            doc: s.description,
            class: s.conductor_class(),
            lto_cache_safe: s.lto_cache_safe,
            readers: s.readers,
        };
        i += 1;
    }
    out
};

/// Canonical declarative Whizzler v2 allow-list table, combining [`WHIZZLER_VARS`] and
/// [`STANDARD_VARS`].
static DEFAULT_SPECS: [EnvSpec; WHIZZLER_VARS.len() + STANDARD_VARS.len()] = {
    let mut out = [EnvSpec {
        name: "",
        class: NEUTRAL,
        disables_lto_object_cache: false,
        description: "",
    }; WHIZZLER_VARS.len() + STANDARD_VARS.len()];
    let mut i = 0;
    while i < WHIZZLER_VARS.len() {
        let s = WHIZZLER_VARS[i];
        out[i] = EnvSpec {
            name: s.name,
            class: s.env_class(),
            disables_lto_object_cache: !s.lto_cache_safe,
            description: s.description,
        };
        i += 1;
    }
    let mut j = 0;
    while j < STANDARD_VARS.len() {
        out[i + j] = STANDARD_VARS[j];
        j += 1;
    }
    out
};

/// Declarative allow-list registry of Whizzler v2 environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvRegistry {
    specs: &'static [EnvSpec],
}

impl Default for EnvRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl EnvRegistry {
    /// Constructs a handle to the canonical Whizzler v2 registry table.
    pub const fn new() -> Self {
        Self {
            specs: &DEFAULT_SPECS,
        }
    }

    /// Constructs a custom registry from a static table (primarily for testing).
    pub const fn from_specs(specs: &'static [EnvSpec]) -> Self {
        Self { specs }
    }

    /// Returns a process-wide reference to the canonical Whizzler v2 registry.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<EnvRegistry> = OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    /// Returns all registered declarative specs.
    pub const fn entries(&self) -> &'static [EnvSpec] {
        self.specs
    }

    /// Looks up an environment variable specification by exact name.
    pub fn lookup(&self, name: &str) -> Option<&'static EnvSpec> {
        self.specs.iter().find(|spec| spec.name == name)
    }

    /// Returns the [`EnvClass`] for a registered variable name, or `None` if unregistered.
    pub fn class_of(&self, name: &str) -> Option<EnvClass> {
        self.lookup(name).map(|spec| spec.class)
    }

    /// Returns `true` if `name` is registered and affects compilation/depot cache keys.
    pub fn affects_codegen(&self, name: &str) -> bool {
        self.lookup(name).is_some_and(EnvSpec::affects_codegen)
    }

    /// Returns `true` if `name` is registered and bypasses compilation caches when enabled.
    pub fn bypasses_cache(&self, name: &str) -> bool {
        self.lookup(name).is_some_and(EnvSpec::bypasses_cache)
    }

    /// Returns `true` if `name` is registered as disabling the LTO object cache when active.
    pub fn disables_lto_object_cache(&self, name: &str) -> bool {
        self.lookup(name)
            .is_some_and(|spec| spec.disables_lto_object_cache)
    }

    /// Validates that no duplicate variable names exist in this registry.
    pub fn validate_unique(&self) -> Result<(), &'static str> {
        for (i, a) in self.specs.iter().enumerate() {
            for b in &self.specs[i + 1..] {
                if a.name == b.name {
                    return Err(a.name);
                }
            }
        }
        Ok(())
    }
}

/// Immutable snapshot of raw environment key-value pairs before allow-list filtering.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnvSource {
    vars: BTreeMap<String, String>,
}

impl EnvSource {
    /// Creates an empty environment source.
    pub fn empty() -> Self {
        Self {
            vars: BTreeMap::new(),
        }
    }

    /// Captures a snapshot of the current process environment (`std::env::vars`).
    pub fn from_process() -> Self {
        Self {
            vars: std::env::vars().collect(),
        }
    }

    /// Creates an environment source from an arbitrary key-value iterator.
    pub fn from_pairs<I, K, V>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let vars = pairs
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
        Self { vars }
    }

    /// Looks up a variable value by name.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.vars.get(name).map(String::as_str)
    }

    /// Returns `true` if `name` is present in this source.
    pub fn contains(&self, name: &str) -> bool {
        self.vars.contains_key(name)
    }

    /// Returns the number of variables in this source.
    pub fn len(&self) -> usize {
        self.vars.len()
    }

    /// Returns `true` if this source contains no variables.
    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }

    /// Iterates over all `(key, value)` pairs in canonical lexicographical order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.vars.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// Returns `true` if `name` is present and set to an active truthy keyword value
    /// (`"1"`, `"true"`, `"yes"`, `"on"`, case-insensitive).
    pub fn keyword_flag_is_on(&self, name: &str) -> bool {
        self.get(name).is_some_and(keyword_flag_is_on)
    }

    /// Returns `true` unless `name` is explicitly set to an off keyword (`"0"`, `"false"`, `"no"`, `"off"`).
    pub fn keyword_flag_default_on(&self, name: &str) -> bool {
        match self.get(name) {
            None => true,
            Some(v) => keyword_flag_default_on(v),
        }
    }

    /// Returns `true` if any active variable in this source disables the LTO object cache.
    pub fn disables_lto_object_cache(&self, registry: &EnvRegistry) -> bool {
        self.vars
            .iter()
            .any(|(k, v)| registry.disables_lto_object_cache(k) && keyword_flag_is_on(v))
    }

    /// Filters this raw source through `registry` into an immutable allow-listed [`ChildEnv`].
    pub fn to_child_env(&self, registry: &EnvRegistry) -> ChildEnv {
        ChildEnv::from_source(self, registry)
    }
}

/// Immutable, canonically ordered environment snapshot constructed strictly through [`EnvRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildEnv {
    vars: BTreeMap<String, String>,
    registry: EnvRegistry,
}

impl Default for ChildEnv {
    fn default() -> Self {
        Self::empty()
    }
}

impl ChildEnv {
    /// Creates an empty `ChildEnv` bound to the canonical registry.
    pub fn empty() -> Self {
        Self {
            vars: BTreeMap::new(),
            registry: EnvRegistry::new(),
        }
    }

    /// Captures and allow-list filters the current process environment.
    pub fn from_process() -> Self {
        let source = EnvSource::from_process();
        Self::from_source(&source, EnvRegistry::global())
    }

    /// Constructs a `ChildEnv` retaining only variables allow-listed by `registry`.
    pub fn from_source(source: &EnvSource, registry: &EnvRegistry) -> Self {
        let mut vars = BTreeMap::new();
        for (k, v) in source.iter() {
            if registry.lookup(k).is_some() {
                vars.insert(k.to_owned(), v.to_owned());
            }
        }
        Self {
            vars,
            registry: registry.clone(),
        }
    }

    /// Returns the registry backing this `ChildEnv`.
    pub fn registry(&self) -> &EnvRegistry {
        &self.registry
    }

    /// Looks up a variable value by name.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.vars.get(name).map(String::as_str)
    }

    /// Returns `true` if `name` is present in this snapshot.
    pub fn contains(&self, name: &str) -> bool {
        self.vars.contains_key(name)
    }

    /// Returns the number of variables in this snapshot.
    pub fn len(&self) -> usize {
        self.vars.len()
    }

    /// Returns `true` if this snapshot is empty.
    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }

    /// Returns an iterator over all `(key, value)` pairs in deterministic sorted order.
    pub fn iter_all(&self) -> impl Iterator<Item = (&str, &str)> {
        self.vars.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// Returns an iterator over all codegen/cache-key-affecting `(key, value)` pairs in sorted order.
    pub fn iter_codegen_affecting(&self) -> impl Iterator<Item = (&str, &str)> {
        self.vars
            .iter()
            .filter(|(k, _)| self.registry.affects_codegen(k))
            .map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// Clones all codegen-affecting variables into a deterministic `BTreeMap`.
    pub fn codegen_map(&self) -> BTreeMap<String, String> {
        self.iter_codegen_affecting()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    /// Computes a deterministic 32-byte BLAKE3 fingerprint over all sorted `CodegenAffecting`
    /// and cache-key-affecting `InternalFlag` pairs.
    ///
    /// Adding, removing, or modifying `CacheKeyNeutral` variables never changes this digest.
    pub fn codegen_fingerprint(&self) -> Digest {
        let mut hasher = Blake3Hasher::new_domain("wz-runtime.child_env.codegen.v1");
        for (k, v) in self.iter_codegen_affecting() {
            hasher.field(k, v.as_bytes());
        }
        hasher.finalize()
    }

    /// Returns `true` if `name` is present and parses as an active truthy keyword value
    /// (`"1"`, `"true"`, `"yes"`, `"on"`, case-insensitive).
    pub fn keyword_flag_is_on(&self, name: &str) -> bool {
        self.get(name).is_some_and(keyword_flag_is_on)
    }

    /// Returns `true` unless `name` is explicitly set to an off keyword (`"0"`, `"false"`, `"no"`, `"off"`).
    pub fn keyword_flag_default_on(&self, name: &str) -> bool {
        match self.get(name) {
            None => true,
            Some(v) => keyword_flag_default_on(v),
        }
    }

    /// Returns `true` if any active variable in this snapshot disables LTO object caching.
    pub fn disables_lto_object_cache(&self) -> bool {
        self.vars
            .iter()
            .any(|(k, v)| self.registry.disables_lto_object_cache(k) && keyword_flag_is_on(v))
    }

    /// Returns `true` if any active variable in this snapshot requests bypassing caches.
    pub fn bypasses_cache(&self) -> bool {
        self.vars
            .iter()
            .any(|(k, v)| self.registry.bypasses_cache(k) && keyword_flag_is_on(v))
    }

    /// Returns a new `ChildEnv` with `name` set to `value`, rejecting unregistered variables.
    pub fn with_override(
        &self,
        name: impl Into<String>,
        value: impl Into<String>,
    ) -> Result<Self, UnknownEnvVarError> {
        let name = name.into();
        if self.registry.lookup(&name).is_none() {
            return Err(UnknownEnvVarError { name });
        }
        let mut next = self.clone();
        next.vars.insert(name, value.into());
        Ok(next)
    }

    /// Returns a new `ChildEnv` with `name` removed.
    pub fn without(&self, name: &str) -> Self {
        let mut next = self.clone();
        next.vars.remove(name);
        next
    }

    /// Applies this immutable environment deterministically to a child [`Command`].
    pub fn apply_to_command(&self, cmd: &mut Command) {
        cmd.env_clear();
        cmd.envs(self.iter_all());
    }
}

/// Looks up an environment variable in the canonical Whizzler v2 registry.
pub fn lookup(name: &str) -> Option<&'static EnvSpec> {
    EnvRegistry::global().lookup(name)
}

/// Returns the [`EnvClass`] of `name` in the canonical Whizzler v2 registry.
pub fn class_of(name: &str) -> Option<EnvClass> {
    EnvRegistry::global().class_of(name)
}

/// Returns `true` if `name` is registered and affects compilation/depot cache keys.
pub fn affects_codegen(name: &str) -> bool {
    EnvRegistry::global().affects_codegen(name)
}

/// Returns `true` if `name` is registered as disabling the LTO object cache when active.
pub fn disables_lto_object_cache(name: &str) -> bool {
    EnvRegistry::global().disables_lto_object_cache(name)
}

/// Parses a keyword boolean flag value (`"1"`, `"true"`, `"yes"`, `"on"`, case-insensitive).
///
/// Distinct from `conductor::env_registry::flag_is_on`, which follows the CLI rule where only
/// unset, empty, or `"0"` is off and anything else is on.
pub fn keyword_flag_is_on(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Parses an explicit keyword disable value (`"0"`, `"false"`, `"no"`, `"off"`, case-insensitive).
pub fn keyword_flag_is_off(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// Evaluates a default-on keyword boolean flag value: empty or non-off values return `true`;
/// explicit off keywords (`"0"`, `"false"`, `"no"`, `"off"`) return `false`.
pub fn keyword_flag_default_on(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return true;
    }
    !keyword_flag_is_off(trimmed)
}

/// Evaluates a default-on keyword boolean flag from the current process environment (`std::env::var`).
///
/// Returns `true` if `name` is unset, empty, or set to a non-off value; returns `false` only
/// when explicitly disabled (`"0"`, `"false"`, `"no"`, `"off"`).
pub fn keyword_env_flag_default_on(name: &str) -> bool {
    match std::env::var(name) {
        Ok(val) => keyword_flag_default_on(&val),
        Err(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_has_unique_clean_v2_entries() {
        let reg = EnvRegistry::global();
        assert_eq!(reg.validate_unique(), Ok(()));
        assert!(!reg.entries().is_empty());

        for spec in reg.entries() {
            assert!(!spec.name.is_empty());
            assert!(!spec.description.is_empty());
            assert!(
                !spec.name.starts_with("FORGE_"),
                "legacy prefix forbidden: {}",
                spec.name
            );
        }
    }

    #[test]
    fn classification_and_lookup_helpers() {
        assert_eq!(class_of("WHIZZLER_OPT_LEVEL"), Some(EnvClass::CodegenAffecting));
        assert!(affects_codegen("WHIZZLER_OPT_LEVEL"));
        assert!(affects_codegen("RUSTFLAGS"));
        assert!(affects_codegen("WHIZZLER_STRICT_DETERMINISM"));

        assert_eq!(
            class_of("WHIZZLER_RMETA_CACHE_MB"),
            Some(EnvClass::CacheKeyNeutral)
        );
        assert!(!affects_codegen("WHIZZLER_RMETA_CACHE_MB"));
        assert_eq!(
            class_of("WHIZZLER_WORKER_SOFT_RSS_MB"),
            Some(EnvClass::CacheKeyNeutral)
        );
        assert!(!affects_codegen("WHIZZLER_WORKER_SOFT_RSS_MB"));
        assert!(!disables_lto_object_cache("WHIZZLER_WORKER_SOFT_RSS_MB"));
        assert_eq!(
            class_of("WHIZZLER_WORKER_MAX_RSS_MB"),
            Some(EnvClass::CacheKeyNeutral)
        );
        assert!(!affects_codegen("WHIZZLER_WORKER_MAX_RSS_MB"));
        assert!(!disables_lto_object_cache("WHIZZLER_WORKER_MAX_RSS_MB"));
        assert!(!affects_codegen("WHIZZLER_V2_PLUGIN"));
        assert!(!affects_codegen("WHIZZLER_FAST_DEPS"));
        assert_eq!(class_of("WHIZZLER_POOL_COLD"), Some(EnvClass::CacheKeyNeutral));
        assert!(!affects_codegen("WHIZZLER_POOL_COLD"));
        assert!(!disables_lto_object_cache("WHIZZLER_POOL_COLD"));
        assert_eq!(class_of("WHIZZLER_ZYGOTE_OFF"), Some(EnvClass::CacheKeyNeutral));
        assert!(!affects_codegen("WHIZZLER_ZYGOTE_OFF"));
        assert!(!disables_lto_object_cache("WHIZZLER_ZYGOTE_OFF"));
        assert_eq!(class_of("WHIZZLER_ZYGOTE_FULL_THROTTLE"), Some(EnvClass::CacheKeyNeutral));
        assert!(!affects_codegen("WHIZZLER_ZYGOTE_FULL_THROTTLE"));
        assert!(!disables_lto_object_cache("WHIZZLER_ZYGOTE_FULL_THROTTLE"));
        assert_eq!(class_of("__WHIZZLER_ZYGOTE_AVAIL_MB"), Some(EnvClass::CacheKeyNeutral));
        assert!(!affects_codegen("__WHIZZLER_ZYGOTE_AVAIL_MB"));
        assert!(!disables_lto_object_cache("__WHIZZLER_ZYGOTE_AVAIL_MB"));
        assert_eq!(class_of("__WHIZZLER_BACKEND_BLAKE3"), Some(EnvClass::CacheKeyNeutral));
        assert!(!affects_codegen("__WHIZZLER_BACKEND_BLAKE3"));
        assert!(!disables_lto_object_cache("__WHIZZLER_BACKEND_BLAKE3"));
        assert_eq!(class_of("__WHIZZLER_MACOS_LINKER"), Some(EnvClass::CacheKeyNeutral));
        assert!(!affects_codegen("__WHIZZLER_MACOS_LINKER"));
        assert!(!disables_lto_object_cache("__WHIZZLER_MACOS_LINKER"));
        assert_eq!(class_of("__WHIZZLER_MACOS_LD"), Some(EnvClass::CacheKeyNeutral));
        assert!(!affects_codegen("__WHIZZLER_MACOS_LD"));
        assert!(!disables_lto_object_cache("__WHIZZLER_MACOS_LD"));
        assert!(!affects_codegen("UNREGISTERED_VAR"));
        assert_eq!(lookup("UNREGISTERED_VAR"), None);

        assert!(disables_lto_object_cache("WHIZZLER_DISABLE_LTO_CACHE"));
        assert!(disables_lto_object_cache("WHIZZLER_DUMP_IR"));
        assert!(disables_lto_object_cache("WHIZZLER_FORCE_FULL_LTO"));
        assert!(disables_lto_object_cache("WHIZZLER_OPT_LEVEL"));
        assert!(disables_lto_object_cache("WHIZZLER_V2_EMITTER"));
        assert!(!disables_lto_object_cache("WHIZZLER_RMETA_CACHE_MB"));
    }

    #[test]
    fn unified_registry_matches_conductor_with_zero_drift_or_legacy_depot_vars() {
        use crate::conductor::env_registry as conductor_reg;

        let reg = EnvRegistry::global();

        // (a) Bidirectional equality between conductor::REGISTRY and EnvRegistry::global()
        // for every WHIZZLER_* / WHIZZLERD_* entry, with matching codegen and LTO-cache safety.
        for var in conductor_reg::REGISTRY {
            let spec = reg
                .lookup(var.name)
                .unwrap_or_else(|| panic!("{} missing from EnvRegistry::global()", var.name));
            assert_eq!(
                spec.affects_codegen(),
                matches!(var.class, ConductorEnvClass::AffectsCodegen),
                "affects_codegen drift for {}",
                var.name
            );
            assert_eq!(
                !spec.disables_lto_object_cache, var.lto_cache_safe,
                "lto_cache_safe drift for {}",
                var.name
            );
            assert_eq!(spec.description, var.doc, "doc drift for {}", var.name);
        }

        for spec in reg.entries() {
            if spec.name.starts_with("WHIZZLER_") || spec.name.starts_with("WHIZZLERD_") {
                let var = conductor_reg::lookup(spec.name).unwrap_or_else(|| {
                    panic!(
                        "{} missing from conductor::env_registry::REGISTRY",
                        spec.name
                    )
                });
                assert_eq!(
                    spec.affects_codegen(),
                    conductor_reg::affects_codegen(spec.name),
                    "affects_codegen drift for {}",
                    spec.name
                );
                assert_eq!(
                    !spec.disables_lto_object_cache, var.lto_cache_safe,
                    "lto_cache_safe drift for {}",
                    spec.name
                );
            }
            // (b) Zero dead WHIZZLER_DEPOT_* legacy vars remain.
            assert!(
                !spec.name.starts_with("WHIZZLER_DEPOT_"),
                "dead legacy var remained: {}",
                spec.name
            );
        }

        // (c) All 9 live v2 runtime/MIR vars are registered and return Some(...) from class_of.
        for name in [
            "WHIZZLER_CACHE_DIR",
            "WHIZZLER_RMETA_CACHE_MB",
            "WHIZZLER_FAST_DEPS",
            "WHIZZLER_FUNCTION_CACHE",
            "WHIZZLER_FUNCTION_CACHE_RAM_MB",
            "WHIZZLER_JOBS",
            "WHIZZLER_THREADS",
            "WHIZZLER_DAEMON_SOCKET",
            "WHIZZLER_V2_EMITTER",
        ] {
            assert!(
                conductor_reg::class_of(name).is_some(),
                "{name} missing from conductor::env_registry::class_of"
            );
            assert!(reg.lookup(name).is_some(), "{name} missing from EnvRegistry::global()");
        }
        assert_eq!(
            conductor_reg::class_of("WHIZZLER_V2_EMITTER"),
            Some(ConductorEnvClass::AffectsCodegen)
        );
        assert!(affects_codegen("WHIZZLER_V2_EMITTER"));
    }

    #[test]
    fn child_env_filters_unregistered_and_fingerprints_codegen_only() {
        let reg = EnvRegistry::global();
        let src_a = EnvSource::from_pairs([
            ("WHIZZLER_OPT_LEVEL", "2"),
            ("WHIZZLER_RMETA_CACHE_MB", "128"),
            ("UNREGISTERED_SECRET", "do-not-leak"),
            ("RUSTFLAGS", "-C target-cpu=native"),
        ]);
        let src_b = EnvSource::from_pairs([
            ("RUSTFLAGS", "-C target-cpu=native"),
            ("WHIZZLER_OPT_LEVEL", "2"),
            ("WHIZZLER_RMETA_CACHE_MB", "512"),
            ("WHIZZLER_LOG", "debug"),
        ]);

        let child_a = ChildEnv::from_source(&src_a, reg);
        let child_b = ChildEnv::from_source(&src_b, reg);

        assert!(!child_a.contains("UNREGISTERED_SECRET"));
        assert_eq!(child_a.get("WHIZZLER_OPT_LEVEL"), Some("2"));

        // Cache-key-neutral mutations MUST NOT perturb codegen_fingerprint.
        assert_eq!(child_a.codegen_fingerprint(), child_b.codegen_fingerprint());

        // Codegen-affecting mutation MUST perturb codegen_fingerprint.
        let child_c = child_a.with_override("WHIZZLER_OPT_LEVEL", "3").unwrap();
        assert_ne!(child_a.codegen_fingerprint(), child_c.codegen_fingerprint());

        // Rejects unregistered override.
        assert!(child_a.with_override("NOT_IN_REGISTRY", "1").is_err());

        // Canonical sorted ordering.
        let keys: Vec<&str> = child_a.iter_all().map(|(k, _)| k).collect();
        assert_eq!(
            keys,
            vec!["RUSTFLAGS", "WHIZZLER_OPT_LEVEL", "WHIZZLER_RMETA_CACHE_MB"]
        );
    }

    #[test]
    fn flag_parsing_and_lto_cache_disable_semantics() {
        for truthy in ["1", "true", "TRUE", "Yes", " on "] {
            assert!(keyword_flag_is_on(truthy), "expected {truthy:?} to be on");
            assert!(keyword_flag_default_on(truthy));
        }
        for falsy in ["0", "false", "FALSE", "No", " off "] {
            assert!(!keyword_flag_is_on(falsy), "expected {falsy:?} to be off");
            assert!(!keyword_flag_default_on(falsy));
        }
        assert!(!keyword_flag_is_on(""));
        assert!(keyword_flag_default_on(""));

        // Non-existent env var defaults to ON.
        assert!(keyword_env_flag_default_on(
            "WHIZZLER_DEFINITELY_UNSET_TEST_FLAG_9911"
        ));

        let src = EnvSource::from_pairs([
            ("WHIZZLER_FAST_DEPS", "0"),
            ("WHIZZLER_DISABLE_LTO_CACHE", "1"),
        ]);
        let child = ChildEnv::from_source(&src, EnvRegistry::global());
        assert!(!child.keyword_flag_default_on("WHIZZLER_FAST_DEPS"));
        assert!(child.keyword_flag_default_on("WHIZZLER_PARALLEL_FRONTEND"));
        assert!(child.disables_lto_object_cache());
        assert!(child.bypasses_cache());
    }

    #[test]
    fn live_dispatch_is_codegen_affecting_and_separates_fingerprints() {
        use crate::conductor::env_registry as conductor_reg;

        assert_eq!(class_of("WHIZZLER_LIVE_DISPATCH"), Some(EnvClass::CodegenAffecting));
        assert!(affects_codegen("WHIZZLER_LIVE_DISPATCH"));
        assert!(disables_lto_object_cache("WHIZZLER_LIVE_DISPATCH"));

        let var = conductor_reg::lookup("WHIZZLER_LIVE_DISPATCH")
            .expect("WHIZZLER_LIVE_DISPATCH registered in conductor registry");
        assert_eq!(var.class, ConductorEnvClass::AffectsCodegen);
        assert!(conductor_reg::affects_codegen("WHIZZLER_LIVE_DISPATCH"));
        assert!(!var.lto_cache_safe);
        assert!(var.readers.contains(Readers::DRIVER));
        assert!(var.readers.contains(Readers::COMPILER));

        let reg = EnvRegistry::global();
        let ordinary = ChildEnv::from_source(&EnvSource::from_pairs([("WHIZZLER_LTO", "auto")]), reg);
        let live = ChildEnv::from_source(
            &EnvSource::from_pairs([("WHIZZLER_LTO", "auto"), ("WHIZZLER_LIVE_DISPATCH", "1")]),
            reg,
        );
        let off = ChildEnv::from_source(
            &EnvSource::from_pairs([("WHIZZLER_LTO", "auto"), ("WHIZZLER_LIVE_DISPATCH", "0")]),
            reg,
        );

        assert_eq!(live.get("WHIZZLER_LIVE_DISPATCH"), Some("1"));
        assert_ne!(ordinary.codegen_fingerprint(), live.codegen_fingerprint());
        assert_ne!(off.codegen_fingerprint(), live.codegen_fingerprint());
        assert_eq!(
            ordinary.with_override("WHIZZLER_LIVE_DISPATCH", "1").unwrap().codegen_fingerprint(),
            live.codegen_fingerprint(),
        );
    }

    #[test]
    fn dev_early_cutoff_is_codegen_affecting_and_separates_fingerprints() {
        use crate::conductor::env_registry as conductor_reg;

        assert_eq!(class_of("WHIZZLER_DEV_EARLY_CUTOFF"), Some(EnvClass::CodegenAffecting));
        assert!(affects_codegen("WHIZZLER_DEV_EARLY_CUTOFF"));
        assert!(disables_lto_object_cache("WHIZZLER_DEV_EARLY_CUTOFF"));

        let var = conductor_reg::lookup("WHIZZLER_DEV_EARLY_CUTOFF")
            .expect("WHIZZLER_DEV_EARLY_CUTOFF registered in conductor registry");
        assert_eq!(var.class, ConductorEnvClass::AffectsCodegen);
        assert!(!var.lto_cache_safe);
        assert!(var.readers.contains(Readers::DRIVER));
        assert!(var.readers.contains(Readers::COMPILER));

        let reg = EnvRegistry::global();
        let default_env = ChildEnv::from_source(&EnvSource::from_pairs::<[(&str, &str); 0], &str, &str>([]), reg);
        let off_env = ChildEnv::from_source(&EnvSource::from_pairs([("WHIZZLER_DEV_EARLY_CUTOFF", "0")]), reg);
        assert_ne!(default_env.codegen_fingerprint(), off_env.codegen_fingerprint());
    }

    #[test]
    fn fast_deps_skip_is_codegen_affecting_and_separates_fingerprints() {
        use crate::conductor::env_registry as conductor_reg;

        assert_eq!(class_of("WHIZZLER_FAST_DEPS_SKIP"), Some(EnvClass::CodegenAffecting));
        assert!(affects_codegen("WHIZZLER_FAST_DEPS_SKIP"));
        assert!(disables_lto_object_cache("WHIZZLER_FAST_DEPS_SKIP"));

        let var = conductor_reg::lookup("WHIZZLER_FAST_DEPS_SKIP")
            .expect("WHIZZLER_FAST_DEPS_SKIP registered in conductor registry");
        assert_eq!(var.class, ConductorEnvClass::AffectsCodegen);
        assert!(conductor_reg::affects_codegen("WHIZZLER_FAST_DEPS_SKIP"));
        assert!(!var.lto_cache_safe);
        assert!(var.readers.contains(Readers::DRIVER));
        assert!(var.readers.contains(Readers::COMPILER));

        let reg = EnvRegistry::global();
        let default_env = ChildEnv::from_source(&EnvSource::from_pairs::<[(&str, &str); 0], &str, &str>([]), reg);
        let on_env = ChildEnv::from_source(&EnvSource::from_pairs([("WHIZZLER_FAST_DEPS_SKIP", "1")]), reg);
        assert_ne!(default_env.codegen_fingerprint(), on_env.codegen_fingerprint());
    }
}
