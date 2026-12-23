# Whizzler v2 — Wave 1 Outer Crates & Driver Contract Specification

This document defines the behavioral contracts for Wave 1 outer infrastructure crates (`wz-runtime`, `wz-patcher`) and the driver/daemon integration seam (`--codegen whizzler-v2` and `whizzlerd-v2` wire protocol).

---

## 1. `wz-runtime` — Compiler Runtime, Caching, Environment, LTO Envelope & Incremental Paths

`wz-runtime` is a ground-up clean-room runtime library with zero legacy code and zero dependency on `rustc_private`.

### 1.1 Jobserver-Aware Worker Pool

`wz-runtime` provides a bounded, deadlock-free parallel worker pool that cooperates strictly with Cargo / GNU Make jobservers.

#### Jobserver Protocol Discovery
1. Inspect `CARGO_MAKEFLAGS` first, falling back to `MAKEFLAGS`.
2. Parse the last occurring jobserver directive:
   - **GNU Make FIFO**: `--jobserver-auth=fifo:<path>` (Unix named pipe opened non-blocking for read/write).
   - **Inherited Pipe FDs**: `--jobserver-auth=<rfd>,<wfd>` or `--jobserver-fds=<rfd>,<wfd>` (validated with `fcntl(fd, F_GETFD)` before use so stale/closed descriptors never trigger `EBADF` bugs).
3. **Safe Caller-Only Fallback**:
   - If no jobserver is advertised, compute the local cap from explicit runtime configuration / `std::thread::available_parallelism()`.
   - If a jobserver directive is present with an unrecognized protocol, unreachable FIFO, closed/invalid file descriptor, or unsupported token mechanism, NEVER block indefinitely or abort: fall back safely to **caller-only execution** (`limit() == 1`).

#### Token Accounting & Panic Safety
- The calling process implicitly owns 1 jobserver token. Every additional concurrent worker thread MUST acquire 1 byte token from the jobserver before running user code and MUST return that exact token via an RAII guard when the task finishes OR unwinds via panic.
- Non-blocking token acquisition is used for speculative spawning (`try_spawn`), ensuring a worker never deadlocks waiting for a token while holding shared locks.

#### Required Public API
- `refresh_runtime_cap(&self) -> usize`: re-evaluates dynamic runtime concurrency ceilings (e.g., environment overrides or updated core limits) without exceeding active jobserver constraints; returns the effective cap (`>= 1`).
- `limit(&self) -> usize`: returns the maximum number of tasks that may execute concurrently (including the caller thread; always `>= 1`).
- `run<F, R>(&self, f: F) -> R where F: FnOnce() -> R + Send, R: Send`: executes `f` inside the pool context, propagating panics back to the caller deterministically.
- `try_spawn<F>(&self, f: F) -> Result<(), F> where F: FnOnce() + Send + 'static`: attempts to acquire a worker slot/jobserver token without blocking; if capacity is available, dispatches `f` to a pool worker and returns `Ok(())`; otherwise returns `Err(f)` so the caller can execute `f` inline.
- `run_exactly<T, R, F>(&self, items: Vec<T>, f: F) -> Vec<R> where T: Send, R: Send, F: Fn(T) -> R + Sync`: executes `f` for every element of `items`, utilizing available jobserver tokens in parallel and draining remaining work inline on the caller thread so progress is guaranteed even when 0 extra tokens are available. Output order MUST match input index order. If any task panics, pending tokens are returned and the panic is resumed on the caller.

### 1.2 Audited Cryptographic Hashing

- Primary fast content/cache/bundle hashing MUST use the audited **`blake3`** crate (`[u8; 32]` digests).
- Standard SHA-256 digests (where required by external platform specs) MUST use the audited **`sha2`** crate.
- Custom or hand-rolled SHA-256 or cryptographic hash routines are strictly forbidden.

### 1.3 `WFC6` Immutable `MAP_SHARED` Snapshot Cache & Optional RAM LRU Tier

`wz-runtime` provides a high-throughput, zero-copy key-value cache backed by an immutable memory-mapped file format (`WFC6`) plus an optional bounded in-RAM LRU write-through/staging tier.

#### `WFC6` Binary File Layout (Little-Endian)

| Region | Offset | Size | Fields |
| :--- | :--- | :--- | :--- |
| **Header** | `0` | **44 bytes** | `magic: [u8; 4]` = `b"WFC6"`<br>`version_flags: u32` = `1` (upper flag bits reserved = `0`)<br>`digest: [u8; 32]` = BLAKE3 hash of bytes `40..file_len`<br>`entry_count: u32` |
| **Index Table** | `44` | `entry_count * 44` bytes | Sorted ascending by `(id, key)`. Each record is **44 bytes**:<br>`id: u32` (namespace/kind tag)<br>`key: [u8; 32]`<br>`offset: u32` (byte offset from start of file)<br>`length: u32` (payload byte length) |
| **Payload Blob** | `44 + entry_count * 44` | remaining bytes | Concatenated immutable entry payloads |

#### Hard Invariants & Limits
- **Snapshot Size Cap**: maximum valid file size is **256 MiB** (`268_435_456` bytes). Opening a file larger than 256 MiB returns a structured error; publishing evicts oldest/LRU entries so the output file never exceeds 256 MiB.
- **Validation on Open**:
  1. `file_len >= 44` and `file_len <= 256 MiB`.
  2. `magic == *b"WFC6"` and `version_flags == 1`.
  3. `44 + (entry_count as u64) * 44 <= file_len`.
  4. Index entries are strictly ascending in `(id, key)` (no duplicates) and every entry satisfies `offset >= payload_start` and `offset.checked_add(length) <= Some(file_len as u32)`.
  5. BLAKE3 integrity verification of `bytes[40..]` against `header.digest` (mandatory on verify/load unless an explicit verified-trusted mode is selected; mismatch rejects the snapshot safely).
- **Zero-Copy Borrowed Lookup**:
  - Maps the file read-only via `MAP_SHARED` (`mmap` on Unix; read-only file mapping on Windows).
  - Lookup API: `pub fn get(&self, id: u32, key: [u8; 32]) -> Option<&[u8]>`.
  - Uses binary search over the 44-byte index records and returns a borrowed slice directly into the mapped memory with **zero heap allocation**.
- **Immutability & Safety**:
  - A published `WFC6` file is **never modified in place**. Existing readers holding a `MAP_SHARED` mapping remain safe against torn reads and `SIGBUS` when newer snapshots are published.
- **Optional Bounded RAM LRU Tier**:
  - Thread-safe, byte-budgeted in-memory LRU cache holding newly produced values prior to snapshot publication.
  - Read path checks RAM LRU (if configured) then `WFC6` mmap snapshot.
- **Atomic Publish (`PublishStats`)**:
  - Merges RAM LRU entries with retained `WFC6` entries (deduplicating by `(id, key)`, preferring newer values, and enforcing the 256 MiB cap), computes the BLAKE3 digest over `bytes[40..]`, writes to a unique temporary sibling file in the same directory, flushes, and atomically `rename`s onto the target snapshot path.
  - Returns `PublishStats`:
    ```rust
    pub struct PublishStats {
        pub entries_written: u32,
        pub entries_evicted: u32,
        pub total_bytes: u64,
        pub publish_ms: u64,
        pub digest: [u8; 32],
    }
    ```

### 1.4 Declarative `EnvRegistry` & Immutable `ChildEnv`

`wz-runtime` centralizes all environment variable handling via a declarative allow-list registry:

- **`EnvCategory`**:
  - `CodegenAffecting`: variables that can alter generated machine code, symbols, debug paths, or diagnostics (MUST be included in compilation & depot cache keys).
  - `CacheKeyNeutral`: operational variables (cache paths, socket paths, parallelism caps, telemetry/log destinations) that MUST NOT invalidate compiled artifact cache keys.
  - `InternalFlag`: diagnostic/debug/testing flags explicitly annotated with `affects_cache_key: bool` or `bypass_cache: bool`.
- **`EnvRegistry`**:
  - Static declarative table of `(name, EnvCategory, description)` entries.
  - Provides lookup, classification, and validation helpers so driver, daemon, depot, and backend never drift on which variables perturb cache keys.
- **`ChildEnv`**:
  - Immutable, canonically ordered (`BTreeMap<String, String>`) environment snapshot constructed through `EnvRegistry`.
  - Exposes deterministic `codegen_fingerprint(&self) -> [u8; 32]` (BLAKE3 over sorted `CodegenAffecting` + cache-affecting `InternalFlag` pairs) and `iter_all()` for deterministic subprocess spawning.

### 1.5 Fresh Versioned LTO Bundle Envelope (`WZLT` v1) & Deferred Native-Code Symbol Scanner

`wz-runtime` defines a clean-room binary container for cross-crate LTO bitcode and deferred codegen metadata with **zero legacy wire magic**:

#### `WZLT` v1 Wire Layout (Little-Endian)
- **Envelope Header (52 bytes)**:
  - `0..4`: Magic `b"WZLT"`
  - `4..6`: Format version `u16` = `1`
  - `6..8`: Envelope flags `u16`
  - `8..12`: Record count `u32`
  - `12..20`: Total payload byte length `u64` (must equal `input.len() - 52`)
  - `20..52`: 32-byte BLAKE3 checksum of `input[52..]`
- **Length-Prefixed Records** (repeated `record_count` times):
  - `kind: u32` (`1` = `WzirBitcode`, `2` = `TargetMeta`, `3` = `SymbolSummary`, `4` = `LinkerDirectives`, `5` = `NativeObjectFallback`)
  - `flags: u32`
  - `len: u64`
  - `payload: [u8; len]`
- **Checked Framing**:
  - Decoder validates magic, version, header length, BLAKE3 digest, record count, and every record's `checked_add(len) <= payload.len()`. Truncated or corrupted bundles return a typed `LtoEnvelopeError` with zero panics and zero unbounded pre-allocations.

#### Deferred Native-Code Symbol Scanner
- Inspects `WZLT` v1 `SymbolSummary` records and embedded native objects (ELF64 / Mach-O 64 / PE-COFF 64) to extract:
  - Defined global/weak symbol names and visibility.
  - Undefined external symbol references.
  - Address-significant / inline-asm referenced symbols.
- Enables link-time symbol resolution and deferred CGU compilation without deserializing full IR bodies or running codegen eagerly.

### 1.6 Shared Daemon / Driver Incremental Path Contract

Driver, depot, and `whizzlerd-v2` share one canonical path derivation module inside `wz-runtime`:

- **`path_hash64(path: &Path) -> u64`**: deterministic 64-bit hash derived from the first 8 little-endian bytes of `blake3::hash` over normalized path bytes (independent of `std::hash::RandomState` and Rust version).
- **`delta_dir_for(base_dir: &Path, key_path: &Path) -> PathBuf`**: constructs `<base_dir>/delta-<16-hex-path_hash64>` for resident delta/incremental artifacts.
- **`pruned_incremental_dir(args: &[String]) -> Vec<String>`**: returns a normalized argument vector with `-C incremental=...` / `-Cincremental=...` flags stripped cleanly (handling both split two-arg and single-arg forms) when preparing cacheable or daemon-managed invocations.
- **`wants_parallel_frontend(args: &[String], env: &ChildEnv, pool_limit: usize) -> bool`**: deterministic predicate returning whether parallel frontend compilation should be requested based on explicit `-Z threads`, env overrides, and `pool_limit > 1`.

### 1.7 `rmeta_cache::RmetaCache` — Validated `mmap` + Bounded RAM LRU Metadata Cache

`wz-runtime` provides `wz_runtime::rmeta_cache::RmetaCache` (re-exported as `wz_runtime::RmetaCache`) so `wz-mir` and resident `whizzlerd-v2` sessions can read immutable `.rmeta` / `.rlib` metadata files with zero repeated disk reads and zero heap copying while failing closed on any file mutation:

- **Canonical Path Keying**: Every entry is keyed by the canonicalized filesystem path (`std::fs::canonicalize`).
- **Mandatory Stat Validation on Every Lookup**: Before serving a cached mapping, `RmetaCache` performs a fast `stat` (`std::fs::metadata`) and verifies:
  1. Canonical path equality.
  2. Exact `(mtime, byte_len)` match (`modified()` timestamp with nanosecond precision where supported by the OS, plus exact file byte length).
  3. Exact platform file identity (`(dev, ino)` on Unix; file creation/change token when available on Windows).
- **Immutable `mmap` Tier & Zero-Copy Slice Lookup**:
  - Validated files are mapped read-only (`MAP_SHARED` on Unix; read-only file mapping on Windows) and wrapped in a reference-counted handle `RmetaSlice` implementing `Deref<Target = [u8]>` and `as_bytes(&self) -> &[u8]`.
  - Callers obtain zero-copy slices directly into mapped memory; active workers holding an `RmetaSlice` stay memory-safe even if the entry is later evicted or invalidated by another thread.
- **Bounded RAM LRU Eviction**:
  - Thread-safe LRU table tracking total mapped bytes against a configurable ceiling (default **256 MiB**, overridable via `WHIZZLER_RMETA_CACHE_MB` or `RmetaCache::with_max_bytes(max_bytes)`).
  - On insert, evicts least-recently-used entries until `mapped_bytes + entry_len <= max_bytes` (entries larger than `max_bytes` bypass cache cleanly rather than thrashing or failing).
- **Fail-Closed Stale Handling**:
  - Any `(mtime, byte_len)` or file-identity mismatch immediately invalidates the stale entry, drops the cache's reference, and re-maps the current file from disk. Unreadable, truncated, or non-regular files return a typed `RmetaCacheError` without panicking.
- **Required Public API**:
  ```rust
  pub struct RmetaCacheStats {
      pub entries: usize,
      pub mapped_bytes: usize,
      pub hits: u64,
      pub misses: u64,
      pub evictions: u64,
      pub stale_invalidations: u64,
  }

  impl RmetaCache {
      pub fn new() -> Self; // default 256 MiB ceiling (or WHIZZLER_RMETA_CACHE_MB)
      pub fn with_max_bytes(max_bytes: usize) -> Self;
      pub fn get_or_load(&self, path: &Path) -> Result<RmetaSlice, RmetaCacheError>;
      pub fn get_cached(&self, path: &Path) -> Option<RmetaSlice>;
      pub fn invalidate(&self, path: &Path);
      pub fn clear(&self);
      pub fn stats(&self) -> RmetaCacheStats;
  }
  ```

---

## 2. `wz-patcher` — Binary Hot-Patching, Code Signing & JIT Bundles

`wz-patcher` detaches and extends binary hot-patching into a self-contained crate depending only on `wz-target`, `sha2`, and binary format parsers (`object`).

### 2.1 Structured Error Contract (`PatchError`)

```rust
#[derive(Debug)]
pub enum PatchError {
    Io(std::io::Error),
    FormatParse { format: &'static str, detail: String },
    RelocationOverflow { symbol: String, kind: String, offset: u64, delta: i64 },
    SignatureFailure(String),
    InsufficientSlack { needed: usize, available: usize },
    UnsupportedTarget(String),
}
```

`PatchError` implements `Display`, `std::error::Error`, and `From<std::io::Error>`. Non-fatal conditions where a full relink can recover cleanly MUST be returned as `Ok(PatchOutcome::Fallback(reason))` rather than aborting a build.

### 2.2 `sha2`-Based Mach-O Ad-Hoc Code Signing

- Computes Mach-O ad-hoc `LC_CODE_SIGNATURE` signatures using **exclusively `sha2::Sha256`** (zero custom SHA-256 code).
- Produces a valid `CSMAGIC_EMBEDDED_SIGNATURE` SuperBlob containing a `CSMAGIC_CODEDIRECTORY` (version `0x20400`, SHA-256 hash type `2`, 4 KiB page size `pageSize = 12`, ad-hoc flag `0x0002_0000`, `execSegBase`/`execSegLimit`/`execSegFlags` for main binaries).
- Updates `__LINKEDIT` `filesize`/`vmsize` and `LC_CODE_SIGNATURE` `dataoff`/`datasize` cleanly, truncating any stale trailing signature bytes so macOS AMFI / Apple Silicon kernel validation accepts patched binaries without `SIGKILL`.

### 2.3 Public Patching Contract

```rust
pub struct PatchReport {
    pub functions_patched: usize,
    pub data_objects_patched: usize,
    pub relocations_applied: usize,
    pub slack_bytes_used: usize,
    pub slack_bytes_remaining: usize,
    pub elapsed_us: u64,
}

pub enum PatchOutcome {
    Patched(PatchReport),
    Fallback(String),
}
```

#### `BaseBinarySymbols` & `verify_patchable_symbols`
`BaseBinarySymbols` parses an existing linked Mach-O 64, ELF64, or PE32+ base binary and exposes symbol and slack-segment queries:
- `open(path: &Path) -> Result<Self, PatchError>`
- `contains(&self, name: &str) -> bool`
- `address_of(&self, name: &str) -> Option<u64>`
- `size_of(&self, name: &str) -> Option<u64>`
- `has_slack_segment(&self) -> bool`
- `slack_capacity(&self) -> usize`

Built directly on `BaseBinarySymbols`, `wz_patcher::verify_patchable_symbols` validates whether a set of dirty function symbols (and their external relocation targets) can be patched in-place against a prepared base binary, reporting exact present, missing, and unpatchable symbols for fail-closed `delta_compile` fallback in `wz-mir`:

```rust
pub struct SymbolVerifyReport {
    pub has_slack_segment: bool,
    pub slack_capacity: usize,
    pub present: Vec<String>,
    pub missing: Vec<String>,
    pub unpatchable: Vec<(String, String)>, // (symbol_name, reason)
    pub unresolved_externs: Vec<String>,
}

impl SymbolVerifyReport {
    pub fn is_patchable(&self) -> bool {
        self.has_slack_segment
            && self.missing.is_empty()
            && self.unpatchable.is_empty()
            && self.unresolved_externs.is_empty()
    }
}

pub fn verify_patchable_symbols(
    base: &BaseBinarySymbols,
    dirty_symbols: &[&str],
    required_externs: &[&str],
    min_trampoline_bytes: usize,
) -> SymbolVerifyReport;

pub fn verify_patchable_bundle(
    base: &BaseBinarySymbols,
    bundle: &JitPatchBundle,
    min_trampoline_bytes: usize,
) -> SymbolVerifyReport;
```

Behavioral contract:
1. Records `base.has_slack_segment()` and `base.slack_capacity()`.
2. For each name in `dirty_symbols`:
   - If `!base.contains(name)`, appends `name` to `missing`.
   - Else if `base.size_of(name)` is known and `< min_trampoline_bytes as u64` (`4` bytes on ARM64; `5` bytes or `14` bytes wide-detour on x86-64), appends `(name, reason)` to `unpatchable`.
   - Otherwise appends `name` to `present`.
3. For each external relocation target in `required_externs` (symbols not defined inside the patch bundle itself), verifies the symbol resolves in the base binary's static or dynamic symbol table; any unresolved target is appended to `unresolved_externs`.
4. `verify_patchable_bundle` extracts dirty function names and external relocation targets from `bundle`, invokes `verify_patchable_symbols`, and additionally checks that the bundle's aligned code/data/unwind footprint fits within `base.slack_capacity()` (recording an `unpatchable` reason on overflow so callers fail closed to a full relink rather than aborting).

### 2.4 Platform Hot-Patching Specifications

All platform patchers support **full non-leaf function patching** (functions calling external symbols, accessing globals/GOT/rodata, allocating stack frames, and participating in stack unwinding) — never restricted to leaf-only functions.

1. **ARM64 Mach-O (`aarch64-apple-darwin`)**:
   - `prepare_patchable_base(path: &Path, slack_bytes: usize) -> Result<(), PatchError>`: verifies or prepares a linked ARM64 Mach-O binary containing a page-aligned RX slack segment (and optional RW data slack) with valid load commands and ad-hoc signature.
   - `patch_macho_arm64(base: &Path, bundle: &JitPatchBundle) -> Result<PatchOutcome, PatchError>`:
     - Places patched function bodies and immutable/mutable data into slack space respecting section alignment.
     - Overwrites each existing function's entry point with an ARM64 trampoline:
       - Single-instruction `B imm26` when displacement is within `[-128 MiB, +128 MiB - 4]`.
       - Multi-instruction branch (`ADRP x16, page; ADD x16, x16, off; BR x16`, or PC-relative literal load `LDR x16, #8; BR x16; .quad target`) when farther.
     - Resolves ARM64 Mach-O relocations (`BRANCH26`, `PAGE21`, `PAGEOFF12`, `GOT_LOAD_PAGE21`, `GOT_LOAD_PAGEOFF12`, `UNSIGNED`, `SUBTRACTOR`) against both base binary symbols and newly placed slack symbols; returns `RelocationOverflow` or `Fallback` if displacement cannot be encoded.
     - Re-signs the modified binary using the `sha2` ad-hoc code signer.
2. **Intel macOS Mach-O (`x86_64-apple-darwin`)**:
   - Full slack-segment patching matching ARM64 capability (not leaf-only).
   - Installs 5-byte `JMP rel32` trampoline (within ±2 GiB) or 14-byte `JMP QWORD PTR [RIP+0]; .quad target` at original function entry.
   - Resolves x86-64 Mach-O relocations (`BRANCH`, `SIGNED`, `GOT_LOAD`, `UNSIGNED`), handles RIP-relative data/GOT references, preserves unwind integrity, and re-signs via `sha2`.
3. **Linux ELF64 (`x86_64-unknown-linux-gnu` & `aarch64-unknown-linux-gnu`)**:
   - Full slack-segment patching (not leaf-only) using a reserved `PT_LOAD` RX (+ optional RW) slack segment with deterministic virtual-to-file offset mapping.
   - Installs architecture-appropriate entry trampolines (`JMP rel32`/indirect on x86-64; `B imm26`/`ADRP+ADD+BR` on AArch64).
   - Resolves ELF64 relocations (`R_X86_64_PC32`, `R_X86_64_PLT32`, `R_X86_64_64`, `R_X86_64_GOTPCREL*`; `R_AARCH64_CALL26`, `JUMP26`, `ADR_PREL_PG_HI21`, `ADD_ABS_LO12_NC`, `LDST*_ABS_LO12_NC`, `ABS64`) against base dynamic/static symbols and slack symbols.
   - Preserves program headers, section headers, and `.eh_frame` registration.
4. **Windows PE32+ x86-64 (`x86_64-pc-windows-msvc`)**:
   - Places patched code/data into slack PE section, installs x86-64 entry trampolines at original function RVAs.
   - Resolves COFF/PE relocations (`REL32`, `ADDR64`, `ADDR32NB`, `SECREL`, `SECTION`) and appends required `.reloc` base-relocation fixups for ASLR images.
   - Emits/updates `.pdata` (`RUNTIME_FUNCTION`, kept strictly sorted by `BeginAddress`) and `.xdata` (`UNWIND_INFO`) entries so Win64 unwinding and SEH operate cleanly across patched frames.

### 2.5 Format-Neutral JIT Patch Bundle Builder

Provides a single format-agnostic representation bridging compiled machine code (or parsed `.o` files) into any platform patcher:

```rust
pub struct JitPatchBundle {
    pub functions: Vec<JitFunction>,
    pub data: Vec<JitData>,
}

pub struct JitFunction {
    pub name: String,
    pub code: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<JitRelocation>,
    pub unwind_bytes: Option<Vec<u8>>,
}

pub struct JitData {
    pub name: String,
    pub bytes: Vec<u8>,
    pub align: u32,
    pub writable: bool,
    pub relocs: Vec<JitRelocation>,
}

pub struct JitRelocation {
    pub offset: u32,
    pub target: String,
    pub kind: JitRelocKind,
    pub addend: i64,
}
```

The builder validates power-of-two alignments, checks relocation offset bounds against `code.len()` / `bytes.len()`, detects duplicate definitions, and supports constructing a `JitPatchBundle` directly from in-memory sections or an emitted object file.

---

## 3. Build Store (Superseded)

The standalone `v2` build-store crate originally specified here has been removed; content-addressed compilation caching, build-script caching, build replay, and remote sharing are provided by the clean-room `whizzler-depot` workspace crate.

---

## 4. Driver Contract Cleanup, `--codegen whizzler-v2` Seam & Resident Daemon Protocol

### 4.1 Driver Contract Cleanup

- **Flag Retirement**: `--backend` is retired in all driver fixtures and test suites; all invocations MUST use `--codegen <whizzler|whizzler-v2|llvm>`.
- **Runtime Alignment**: the driver delegates all environment classification (`EnvRegistry` / `ChildEnv`), worker scheduling (jobserver-aware pool), incremental path hashing (`delta_dir_for`, `pruned_incremental_dir`, `wants_parallel_frontend`), and cache/depot coordination exclusively to `wz-runtime` and `wz-patcher`. Legacy timing, relocation, env, and scheduler contracts are removed.

### 4.2 `--codegen whizzler-v2` Dispatch & Plugin Discovery

Driver CLI switches:
- `--codegen whizzler-v2`: compiles using the clean-room v2 backend shared library `librustc_codegen_whizzler_v2.{dylib,so}` (`.dylib` on macOS, `.so` on Linux) or `rustc_codegen_whizzler_v2.dll` (Windows, no `lib` prefix).
- `--codegen whizzler`: alias selecting the clean-room v2 backend (post-cutover default).
- `--codegen llvm`: stock LLVM codegen backend.
- `--macros`: selects macro compilation behavior (enabling fast/native codegen policy for proc-macro crates).

Plugin resolution order when `--codegen whizzler-v2` is active:
1. **`WHIZZLER_V2_PLUGIN`** environment variable (if set, MUST point to an existing readable file; if invalid, fail immediately with a clear diagnostic rather than silently falling back).
2. **Sibling dylib discovery**:
   - `<driver_exe_dir>/librustc_codegen_whizzler_v2.{dylib,so}` (macOS/Linux) or `<driver_exe_dir>/rustc_codegen_whizzler_v2.dll` (Windows)
   - `<driver_exe_dir>/../lib/librustc_codegen_whizzler_v2.{dylib,so}` (macOS/Linux) or `<driver_exe_dir>/../lib/rustc_codegen_whizzler_v2.dll` (Windows)
3. If unresolved, exit non-zero listing all searched paths.

Resolved plugins are passed to `rustc` (or resident `whizzlerd-v2`) via `-Z codegen-backend=<resolved_path>`.

### 4.3 Resident Daemon (`whizzlerd-v2`) Wire Protocol

This section defines the **single authoritative `whizzlerd-v2` wire protocol** shared by the driver, `whizzlerd-v2`, and `wz-mir`'s `WhizzlerDriverHook` (see [04-wz-mir.md](04-wz-mir.md) §7.2).

#### Transport
- **Unix (macOS / Linux)**: Unix domain socket (`AF_UNIX`, stream socket created with `0600` directory/file permissions).
- **Windows / Loopback TCP**: `127.0.0.1:<port>` with mandatory per-instance secret token authentication.

#### Control Commands (Newline-Terminated UTF-8 Lines)
| Command (Client -> Daemon) | Response (Daemon -> Client) | Semantics |
| :--- | :--- | :--- |
| `AUTH <hex-token>\n` | `READY\n` or `ERROR <reason>\n` | Authenticates connection (mandatory first command on TCP; accepted on Unix sockets). |
| `PING\n` | `READY\n` | Liveness / health check. |
| `SHUTDOWN\n` | `READY\n` | Gracefully stops accepting new jobs, drains active jobs, and exits daemon. |

Any malformed control command or unauthorized request receives `ERROR <reason>\n` and closes the connection.

#### Compile Request (Single JSON Line Ending in `\n`)
```json
{
  "protocol_version": 1,
  "request_id": "req-0001",
  "codegen": "whizzler-v2",
  "cwd": "/abs/path/to/workspace",
  "crate_name": "my_crate",
  "args": ["--edition=2021", "src/lib.rs", "..."],
  "env": { "CARGO_PKG_NAME": "my_crate" },
  "incremental_dir": "/abs/path/to/delta-..."
}
```

#### 5-Byte Framed Stdio & Reply Stream (Daemon -> Client)
Once a compile request is accepted, the daemon streams zero or more output frames followed by exactly one terminal reply frame:

```text
+---------------+-----------------------------------+-------------------------+
| tag (1 byte)  | length (4 bytes, big-endian u32)  | payload (length bytes)  |
+---------------+-----------------------------------+-------------------------+
```

- **Hard Frame Limit**: `length <= 67_108_864` (**64 MiB**). Receiving a frame header declaring `length > 64 MiB` MUST be treated as a fatal protocol violation without allocating the payload buffer.
- **Frame Tags**:
  - `O` (`0x4F`): chunk of raw `stdout` bytes.
  - `E` (`0x45`): chunk of raw `stderr` bytes.
  - `R` (`0x52`): terminal UTF-8 JSON reply object ending the request stream.

#### Terminal JSON Reply (`R` Frame Payload)
```json
{
  "ok": true,
  "exit_code": 0,
  "compile_ms": 42,
  "delta_hit": true
}
```

Required fields:
- `ok: bool`: `true` iff compilation exited with status `0` and no internal daemon error occurred.
- `exit_code: i32`: compiler process/invocation exit code (`0` on success).
- `compile_ms: u64`: wall-clock compile duration in milliseconds measured inside the daemon.
- `delta_hit: bool`: `true` iff the resident incremental/delta state accelerated the compilation.
- Optional `error: String`: populated when `ok == false` due to a daemon-side fault (missing plugin, invalid request, internal panic).
