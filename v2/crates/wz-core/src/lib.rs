//! Shared Clean-Room Whizzler v2 Compiler Core (`libwhizzler_core`).
//!
//! Contains all toolchain-independent compiler stages — SSA optimization
//! (`wz-opt`), ThinLTO/FatLTO/cross-crate LTO, pre-LTO `WZLT` v1 codecs,
//! native codegen (`wz-arm64`, `wz-x86_64`, `wz-wasm`), relocatable object
//! emission (`wz-obj`), `WFC6` mono/object caches, zero-copy `rmeta` slicing,
//! and delta-patch verification (`wz-patcher`) — behind a versioned C ABI
//! (`WZ_CORE_ABI_VERSION = 1`) consumed by thin per-toolchain `wz-mir` adapters.

pub mod abi;
pub mod delta_verify;
pub mod emit;
pub mod lto;
mod lto_import_cost;
pub mod module;
pub mod pre_lto;
pub mod rmeta_slice;

pub use abi::{
    WZ_CORE_ABI_VERSION, WZ_CORE_FEAT_WZCM_COMPACT_DEBUG, WZ_CORE_FEAT_WZIR_UNHASHED,
    WzCoreBuf, WzCoreSlice, wz_core_abi_version, wz_core_features,
};
