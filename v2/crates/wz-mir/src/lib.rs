//! Clean-Room Whizzler v2 `rustc_codegen_ssa` Bridge (`wz-mir`).
//!
//! Lowers rustc MIR directly into verified `wz-ir` SSA modules with zero LLVM
//! dependency, plugs into `wz-opt` / `wz-arm64` / `wz-x86_64` via the clean
//! [`ModuleOptimizer`] and [`CodegenEmitter`] traits, and exports the exact
//! 6 daemon symbols required by `whizzlerd-v2`.

#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_driver;
extern crate rustc_errors;
extern crate rustc_hir;
#[cfg(wz_rustc_1_101_plus)]
extern crate rustc_incremental;
extern crate rustc_index;
extern crate rustc_interface;
extern crate rustc_lint_defs;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
#[cfg(wz_has_rustc_structures)]
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

pub mod abi;
pub mod allocator;
pub mod asm;
pub mod builder;
pub mod cfg_prune;
pub mod consts;
pub mod core_ffi;
pub mod cx;
pub mod debuginfo;
pub mod delta_compile;
pub mod dev_cutoff;
pub mod driver;
pub(crate) mod early_rlib;
pub(crate) mod early_rmeta;
pub mod fast_delta;
pub mod fast_deps;
pub mod intrinsics;
pub mod live_patch;
pub(crate) mod import_linkage;
pub(crate) mod llvm_intrinsics;
pub(crate) mod llvm_intrinsics_ext;
pub mod lto;
pub(crate) mod parallel_cgu;
pub(crate) mod parallel_mono;
pub mod pgo;
pub mod pre_lto;
pub mod pruning_loader;
pub mod repr;
pub mod rmeta_loader;
pub mod rustc_compat;
pub mod simd;
pub(crate) mod simd_ext;
pub(crate) mod simd_param_lanes;
pub mod targeted_check;
pub mod targeted_prune;
pub mod test_graph;
pub(crate) mod test_graph_crates;
pub(crate) mod test_graph_rta;
pub mod timings;
pub mod types;
pub(crate) mod va_arg;
pub(crate) mod vendor_intrinsics;
pub(crate) mod win_dll;
#[cfg(windows)]
pub mod win_fs;
pub(crate) mod win_seh;

use rustc_codegen_ssa::traits::CodegenBackend;

// The 6 authoritative daemon seam exports + pluggable backend pipeline traits.
pub use crate::delta_compile::{
    DeltaCompileReport, DeltaFallbackReason, compile_hotpatch_direct, try_compile_delta,
    verify_delta_module_against_base, verify_delta_module_against_symbols,
};
pub use crate::live_patch::compile_live_patch_in_memory;
pub use crate::driver::{
    Arm64Emitter, CodegenEmitter, EmitOptions, ModuleOptimizer, NoMachineBackendEmitter,
    NoopOptimizer, WzCodegenBackend, WzIrObjectEmitter, WzOptOptimizer, X86_64Emitter,
    enable_ram_body_cache, register_pipeline, reset_daemon_state,
};
pub use crate::pruning_loader::{
    PruningFileLoader, VaultStats, make_pruning_file_loader, reset_vault_stats,
    snapshot_vault_stats,
};
pub use crate::targeted_prune::{
    PruneOptions, TargetedPruneFileLoader, clear_targeted_prune_cache,
    make_targeted_check_file_loader, prune_rust_bodies_with_options,
    prune_rust_bodies_without_header,
};
pub use crate::rmeta_loader::{CachingMetadataLoader, retire_if_dylib_replaced};

/// Entry point dynamically loaded by `rustc -Zcodegen-backend=librustc_codegen_whizzler_v2.dylib`.
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(WzCodegenBackend::new())
}
