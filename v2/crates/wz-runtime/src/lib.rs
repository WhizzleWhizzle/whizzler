//! Clean-room Whizzler v2 runtime infrastructure.
//!
//! Provides:
//! - [`codegen_threads`]: Dynamic intra-module thread-budget coordination and cross-process token leasing.
//! - [`conductor`]: Conductor and depot runtime helpers (`sha256`, `env_registry`, `driver_contract`).
//! - [`worker_pool`]: Jobserver-aware bounded parallel worker pool (FIFO, pipe FDs, safe fallback).
//! - [`hash`]: Audited `blake3` and `sha2::Sha256` wrappers with domain-separated `field(...)` framing.
//! - [`content_cache`]: `WFC6` immutable `MAP_SHARED` snapshot cache + optional RAM LRU tier.
//! - [`env_registry`]: Declarative allow-list `EnvRegistry` and immutable `EnvSource` / `ChildEnv`.
//! - [`lto_envelope`]: Fresh checked `WZLT` v1 LTO container with BLAKE3 integrity verification.
//! - [`deferred_symbols`]: Deferred native-code symbol prefix and ELF64/Mach-O 64/COFF 64 scanner.
//! - [`driver_contract`]: Shared driver/daemon delta path, FNV-1a berth hashing, and parallel-frontend helpers.
//! - [`rmeta_cache`]: Canonical-path, stat-validated `mmap` + bounded RAM LRU `.rmeta` cache.

pub mod codegen_threads;
pub mod conductor;
pub mod content_cache;
pub mod deferred_symbols;
pub mod driver_contract;
pub mod env_registry;
pub mod hash;
pub mod lto_envelope;
mod mmap;
pub mod pgo;
mod ram_lru;
pub mod rmeta_cache;
pub mod worker_pool;

pub use codegen_threads::{
    ThreadLease, WorkerToken, WorkerTokenPool, acquire_module_threads, acquire_module_threads_bounded,
};
pub use content_cache::{
    ContentCache, ContentCacheConfig, ContentCacheError, MAX_SNAPSHOT_BYTES, PublishStats,
    Wfc6Snapshot, max_index_entries_for_snapshot, with_function_cache, with_function_cache_at,
};
pub use deferred_symbols::{
    DEFERRED_SYMBOL_PREFIX, DeferredSymbolError, DefinedSymbol, SymbolBinding, SymbolInventory,
    SymbolVisibility, find_all_deferred_native_code_symbols, find_deferred_native_code_symbol,
    is_deferred_native_code_symbol, scan_symbols,
};
pub use driver_contract::{
    DELTA_DIR_NAME, delta_dir_for, fnv1a64, hashed_delta_dir_for, path_hash64,
    pruned_incremental_dir, wants_parallel_frontend, wants_parallel_frontend_with_env,
};
pub use env_registry::{
    ChildEnv, EnvCategory, EnvClass, EnvRegistry, EnvSource, EnvSpec, UnknownEnvVarError,
    affects_codegen, class_of, disables_lto_object_cache, keyword_env_flag_default_on,
    keyword_flag_default_on, keyword_flag_is_off, keyword_flag_is_on, lookup,
};
pub use hash::{Blake3Hasher, Digest, HexDecodeError, Sha256Hasher};
pub use lto_envelope::{
    LtoEnvelopeBuilder, LtoEnvelopeError, LtoEnvelopeRef, LtoRecordRef, RecordKind, WZLT_MAGIC,
    WZLT_PREFIX_V1, WZLT_VERSION_1, WzltStreamWriter,
};
pub use pgo::{
    WZPGO_CHECKSUM_LEN, WZPGO_MAGIC, WzPgoError, WzPgoInstrRecord, WzPgoKind, WzPgoMode,
    WzPgoProfile, WzPgoSampleRecord, merge_profiles, normalize_pgo_symbol,
    parse_macos_sample_text, parse_perf_script_text,
};
pub use rmeta_cache::{FileStamp, RmetaCache, RmetaCacheError, RmetaCacheStats, RmetaSlice};
pub use worker_pool::{JobserverKind, PoolScope, WorkerPool};
