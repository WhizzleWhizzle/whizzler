//! Clean-room binary hot-patching, incremental Mach-O ad-hoc code signing,
//! multi-format symbol verification, and `WJ1\0` JIT patch bundles for
//! Whizzler v2.
//!
//! Supported platforms:
//! - [`arm64_macho`]: Apple Silicon (`aarch64-apple-darwin`) Mach-O 64 hot-patching
//!   with `__WHIZZLER_P` / `__WHIZZLER_D` slack segments and `Sha256Hasher`-backed
//!   incremental `LC_CODE_SIGNATURE` page-hash updates.
//! - [`x86_64_elf`]: Linux (`x86_64-unknown-linux-gnu`) ELF64 slack `PT_LOAD`
//!   (`.wz.patch`, `.wz.data`, `.wz.symidx`) hot-patching with 5-byte `jmp rel32`
//!   / 14-byte wide-mode trampolines, full x86-64 relocation resolution, and
//!   `.eh_frame` CIE/FDE delta updates.
//! - [`x86_64_macho`]: Intel macOS (`x86_64-apple-darwin`) Mach-O 64 non-leaf
//!   hot-patching with `__WHIZZLER_P` / `__WHIZZLER_D` slack segments, 5-byte
//!   `jmp rel32` detours, full x86-64 Mach-O relocations, and `__eh_frame`
//!   unwind preservation.
//! - [`x86_64_pe`]: Windows (`x86_64-pc-windows-msvc`) PE32+ hot-patching with
//!   `.wztxt` / `.wzdat` / `.wzrel` / `.wzpda` slack sections, 5-byte / 14-byte
//!   wide ASLR DIR64 base-relocated trampolines, and sorted Win64 `.pdata`
//!   unwind registration.
//! - [`x86_64_leaf_functions`]: Bounded zero-growth in-place leaf function
//!   hot-patching on x86-64 ELF64 and Mach-O 64.
//! - [`jit_patch_bundle`]: Format-neutral `WJ1\0` hotpatch bundle serializer and
//!   checked parser.
//! - [`symbols`]: Multi-format [`BaseBinarySymbols`], [`SymbolVerifyReport`],
//!   [`verify_patchable_symbols`], and [`verify_patchable_bundle`].

pub mod arm64_macho;
#[cfg(unix)]
pub(crate) mod code_signature;
pub(crate) mod eh_frame;
pub mod jit_patch_bundle;
pub mod patch_error;
pub mod symbols;
pub mod x86_64_elf;
pub mod x86_64_leaf_functions;
pub mod x86_64_macho;
pub mod x86_64_pe;

pub use arm64_macho::{PatchOutcome, PatchReport, prepared_base_matches_source};
pub use patch_error::PatchError;
pub(crate) use patch_error::parse_symbol_name;
pub use symbols::{
    BaseBinarySymbols, SymbolVerifyReport, verify_patchable_bundle, verify_patchable_symbols,
};
