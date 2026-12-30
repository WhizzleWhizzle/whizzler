//! Clean-room WebAssembly (`wasm32-wasip1` & `wasm32-unknown-unknown`) codegen
//! backend and `tool-conventions` Linking v2 relocatable object writer for Whizzler v2.
//!
//! Zero external crates.io dependencies beyond `rustc-hash` (already in the
//! workspace lockfile).

pub mod cfg;
pub mod emit;
pub mod encode;
pub mod encode_eh;
pub mod encode_simd;
pub mod leb128;
pub mod opt_size;

use core::fmt;

use rustc_hash::FxHashSet;
use wz_ir::{DataId, Module as IrModule};
use wz_target::OptLevel;

/// Structured error returned by the clean-room `wz-wasm` backend.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WasmError {
    /// Fail-closed error for constructs not supported on `wasm32` (e.g., Itanium/SEH
    /// exception pads, native inline assembly, unsupported scalar/vector types).
    Unsupported(String),
    /// Malformed or inconsistent `wz-ir` input detected during lowering.
    InvalidIr(String),
}

impl fmt::Display for WasmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(msg) => write!(f, "wz-wasm unsupported: {msg}"),
            Self::InvalidIr(msg) => write!(f, "wz-wasm invalid IR: {msg}"),
        }
    }
}

impl std::error::Error for WasmError {}

/// Compiles a verified `wz-ir` [`IrModule`] targeting `Arch::Wasm32` into a
/// standards-compliant relocatable WebAssembly `.o` binary (`tool-conventions`
/// Linking v2 with `"linking"`, `"reloc.CODE"`, `"reloc.DATA"`, and
/// `"target_features"`).
pub fn compile_module(
    module: &IrModule,
    pic: bool,
    opt_level: OptLevel,
) -> Result<Vec<u8>, WasmError> {
    emit::compile_module_impl(module, &FxHashSet::default(), pic, opt_level, Default::default())
}

/// Compiles a verified `wz-ir` [`IrModule`] targeting `Arch::Wasm32`, treating every
/// [`DataId`] in `extern_data` (in addition to `AvailableExternally` and empty
/// external declarations) as an undefined Linking v2 `WASM_SYM_UNDEFINED` data symbol.
pub fn compile_module_with_extern_data(
    module: &IrModule,
    extern_data: &FxHashSet<DataId>,
    pic: bool,
    opt_level: OptLevel,
) -> Result<Vec<u8>, WasmError> {
    emit::compile_module_impl(module, extern_data, pic, opt_level, Default::default())
}

/// Emits a minimal valid relocatable WebAssembly `.o` stub containing a sentinel
/// data symbol and an embedded `".wzir"` custom section carrying `wzlt_bytes`.
pub fn emit_lazy_stub_object(sentinel_name: &str, wzlt_bytes: &[u8]) -> Vec<u8> {
    encode::emit_lazy_stub_object(sentinel_name, wzlt_bytes)
}
