# Compiler Internals

The Cargo front end (`crates/whizzler-cargo-driver/`, package `whizzler-conductor`) and its build cache (`crates/whizzler-depot/`) live in `crates/`. The clean-room v2 compiler backend crates live in `v2/crates/`: the `rustc` plugin and resident daemon (`v2/crates/wz-mir/`), SSA representation, optimization passes, register allocator, machine code emitters, object writer, and binary patcher.

---

## Crate Architecture

| Path | Package | Responsibility |
|---|---|---|
| [`crates/whizzler-cargo-driver/`](../crates/whizzler-cargo-driver) | `whizzler-conductor` | `whizzler` binary (`lib.rs` + thin `main.rs`, role detection in `routing.rs`, cross-module types in `seams.rs`): `surface/` (one declarative grammar for parsing and generated help), `voice/` (`[wz …]` diagnostics, status lines, exit codes), `envplan/` (every variable name, public knobs, explicit child environments), `toolfacts/` (plugin files and markers, trust walk, rustup facts, bounded spawning, Cargo layout), `toolchain/` (toolchain resolution, plugin choice, backend ID), `session/` (session directory and logs, interrupts), `budget/` (CPU budget, cross-build scheduler), `keys/` (unit, variant and configuration keys), `frontdesk/` (Cargo front end: plan, whole-build replay, fast edit, retries, summary, `install --path`), `rustcwrap/` (`RUSTC_WRAPPER` role: routing, injected flags, remapping, depot lookup and store), `doctool.rs` (rustdoc wrapper), `poolmap/` and `pool/` (`whizzlerd-v2` pool layout and client), `nativecc/` (C/C++ compiler cache), `splice/` (patch-linker), `hotedit/` (fast edit), `selfmodes.rs` (build-script shim, replay recorder, base staging) and `chores/` (`kit`, `checkup`, `depot`, `footprint`, `timeline`, `pool`, `live`, `help`). |
| [`crates/whizzler-depot/`](../crates/whizzler-depot) | `whizzler-depot` | The depot: root resolution and pin book, content-addressed objects with clone/copy and LZ4 packing, sealed unit entries, restore, per-entry locks, whole-build replay (`cast/`), build-script output cache (`yields/`), maintenance (`upkeep/`: info, trim, audit, footprint), quarantine, HTTP(S) sharing and upstream mirrors (`relay/`). |
| [`v2/crates/wz-mir/`](../v2/crates/wz-mir) | `wz-mir` (`rustc_codegen_whizzler_v2`, `whizzlerd-v2`) | Standalone nightly `rustc` `-Zcodegen-backend` dylib (`crate-type = ["dylib", "rlib"]`) and `whizzlerd-v2` resident daemon: MIR lowering, SIMD/inline-asm lowering, debug info, `WZLT` v1 / `WZIR` v2 LTO, `CachingMetadataLoader`, `PruningFileLoader`, and standalone delta compilation. |
| [`v2/crates/wz-ir/`](../v2/crates/wz-ir) | `wz-ir` | Explicit **Phi-node CFG-SSA** IR with flat arenas, Itanium (`Invoke`/`LandingPad`/`Resume`) and Win64 SEH (`CleanupPad`/`CatchSwitch`/`CatchPad`) unwind instructions, builder, verifier, `WZIR` v2 wire codec, text printer/parser, and reference interpreter. |
| [`v2/crates/wz-opt/`](../v2/crates/wz-opt) | `wz-opt` | Optimization pipeline, analyses (CFG, dominators, loops, alias, SCEV, callgraph), and passes (inlining, SROA, GVN, SCCP, DCE/DSE, instcombine, LICM, stack coloring, vectorization/prefix scans, ICF, and cross-crate `mono_cache`). |
| [`v2/crates/wz-regalloc/`](../v2/crates/wz-regalloc) | `wz-regalloc` | Target-neutral register operands with a zero-heap leaf fast path, full Ion-style priority-queue allocator (bitset liveness, live intervals, coalescing, splitting/eviction, parallel-move resolution, dual-hole spill-slot packing), and automatic verifier (`WZ_VERIFY_REGALLOC=1`). |
| [`v2/crates/wz-arm64/`](../v2/crates/wz-arm64) | `wz-arm64` | Apple Silicon & Linux AArch64 instruction selection, ABI lowering, frame layout, unwind tables, outlining, and direct binary encoding. |
| [`v2/crates/wz-x86_64/`](../v2/crates/wz-x86_64) | `wz-x86_64` | x86-64 System V and Windows x64 (Win64 SEH) instruction selection, SIMD/inline-asm lowering, and direct binary encoding. |
| [`v2/crates/wz-obj/`](../v2/crates/wz-obj) | `wz-obj` | Mach-O / ELF / COFF emission, DWARF v4/v5 and Microsoft CodeView C13 debug info, `.eh_frame`, ICF folding, and object validation. |
| [`v2/crates/wz-patcher/`](../v2/crates/wz-patcher) | `wz-patcher` | In-place Mach-O (ARM64 & x86-64), PE (x86-64), and ELF (x86-64) binary patching, ad-hoc codesigning, and JIT hotpatch bundles. |
| [`v2/crates/wz-runtime/`](../v2/crates/wz-runtime) | `wz-runtime` | Jobserver-aware worker pool, `WFC6` content cache engine, `WZLT` v1 LTO envelope, deferred-symbol scanning, `RmetaCache`, driver contract, unified environment registry, and SHA-256/BLAKE3 hashing. |
| [`v2/crates/wz-target/`](../v2/crates/wz-target) | `wz-target` | Target triples, `TargetSpec`, CPU features, ABI/OS metadata, and platform capabilities. |

---

## End-to-End Compilation Pipeline

```mermaid
flowchart TD
  RUSTC["rustc frontend<br/>parse · typeck · borrowck · MIR opts · monomorphization · CGUs"]
  LOWER["v2/crates/wz-mir/<br/>MIR → wz-ir::Module"]
  OPT["v2/crates/wz-opt/<br/>inlining · SROA · GVN · DSE · LICM · stack-coloring · vectorize"]
  GCACHE["v2/crates/wz-opt (mono_cache) + v2/crates/wz-runtime<br/>canonicalized cross-crate machine-code cache"]
  CG["v2/crates/wz-regalloc + v2/crates/wz-arm64 + v2/crates/wz-x86_64<br/>legalization · regalloc · direct binary encoding"]
  OBJ["v2/crates/wz-obj/<br/>Mach-O / ELF / COFF + DWARF v4/v5 / CodeView C13 + ICF"]
  LINK["Linker (ld64 / ld / link.exe / whizzler patch-linker)"]

  RUSTC --> LOWER --> OPT --> GCACHE --> CG --> OBJ --> LINK
```

### Design Principles

- **Explicit Phi-node CFG-SSA IR:** Fixed-size instruction records in flat arenas with `u32` handles, explicit Phi nodes (not block parameters), and both Itanium (`Invoke`/`LandingPad`/`Resume`) and Win64 SEH (`CleanupPad`/`CatchSwitch`/`CatchPad`) unwind instructions.
- **Zero-heap fast path + Ion-style register allocation:** `wz-regalloc` allocates single-block leaf functions (≤ 64 vregs, no calls) in a single zero-heap scan and falls back to a full Ion-style priority-queue allocator with splitting/eviction, parallel-move resolution, dual-hole spill packing, and an automatic verifier (debug builds, tests, or `WZ_VERIFY_REGALLOC=1`).
- **Zero external assembler:** Instruction selection lowers directly to machine-code bytes in memory.
- **Cross-crate generic caching:** Identical monomorphizations (`Vec::push`, `HashMap::insert`, `core::fmt`, `serde`) are canonicalized, hashed with `blake3`, and reused across crates and workspaces.
- **Crate-wide & whole-program optimization:** LTO serializes `WZIR` v2 modules inside BLAKE3-checksummed `WZLT` v1 envelopes written to `rustc`'s `OutputType::Bitcode` path (`CompiledModule.bytecode` in `v2/crates/wz-mir/src/driver.rs`), merges modules, internalizes non-exported symbols, optimizes once, and compiles functions in parallel.

---

## Stack-Slot Lifetime Contract

When optimizing, `v2/crates/wz-mir/` lowers MIR `StorageLive`/`StorageDead` into `LifetimeStart`/`LifetimeEnd` markers. Late in the pipeline, `StackColoringPass` (`stack-coloring`, [`v2/crates/wz-opt/src/passes/stack_coloring.rs`](../v2/crates/wz-opt/src/passes/stack_coloring.rs)) packs non-interfering stack slots and rewrites all `AddrOfSlot`, `LifetimeStart`, and `LifetimeEnd` references to compacted canonical `SlotId`s before backend lowering.

**Invariants for optimization passes:**
- Markers are non-pure ordering barriers: never move a `LifetimeStart` later, a `LifetimeEnd` earlier, or a memory access/call across its slot's marker.
- Never delete one `LifetimeStart` while other starts for the same slot remain.
- Removing conflicting or dead `LifetimeEnd` markers—or conservatively leaving a slot uncolorable—is always sound when a transform cannot preserve the boundary.
- `StackColoringPass` computes forward `may_live` and `must_live` bitsets over `LifetimeStart`/`LifetimeEnd` markers across reachable CFG blocks, defensively blocks slots with global escape, pointer-identity observation (`ICmp`), unreachable-block uses, accesses outside `must_live`, or live-out exits, constructs an exact row-compressed triangular bit-matrix for `<= 8,192` colorable slots (`<= 4.03 MiB`) with an `O(F log F)` linear interval-sweep fallback for `> 8,192` slots, and applies greedy size-first coloring minimizing size waste while keeping `max(size)` and `max(align)`.

---

## Whole-Program LTO

Instead of LLVM LTO, `wz-mir` serializes each `wz_ir::Module` into the **`WZIR` v2** wire format wrapped inside a BLAKE3-checksummed, uncompressed **`WZLT` v1** envelope ([`v2/crates/wz-runtime/src/lto_envelope.rs`](../v2/crates/wz-runtime/src/lto_envelope.rs)), carrying typed records (`WzirBitcode`, `TargetMeta`, `SymbolSummary`, `LinkerDirectives`, `NativeObjectFallback`) written to `rustc`'s `OutputType::Bitcode` path (`CompiledModule.bytecode` in [`v2/crates/wz-mir/src/driver.rs`](../v2/crates/wz-mir/src/driver.rs)) rather than a `.wzir` object section or separate LZ4-compressed `lib<name>.whizzler-lto` sidecar files. During FatLTO and ThinLTO ([`v2/crates/wz-mir/src/lto.rs`](../v2/crates/wz-mir/src/lto.rs)), `wz-mir` merges module IR or reads `SymbolSummary` records without decoding full bodies on the thin-link fast path, internalizes non-exported symbols, runs `wz-opt`, and compiles in parallel.

| Variable | Current Role |
|---|---|
| `WHIZZLER_LTO` | Driver LTO mode knob (`auto` / `1` / `0`) folded into unit store keys and forwarded from Cargo's profile `lto` setting; `wz-mir` itself currently executes FatLTO/ThinLTO according to `rustc`'s `Lto` session config. |
| `WHIZZLER_LTO_RAW` | Forwarded by the driver and registered in `wz-runtime::env_registry`; not yet read directly inside `wz-mir`. |
| `WHIZZLER_DYLIB_LTO` | Forwarded by the driver and registered in `wz-runtime::env_registry`; not yet read directly inside `wz-mir`. |
| `WHIZZLER_LAZY_LIBS` | Driver knob (`0` forces eager libraries when retrying an LLVM link) folded into unit store keys. |
| `WHIZZLER_DEV_LAZY` | Driver knob set by `--on-demand` and registered in `wz-runtime::env_registry`. |

---

## Resident Daemon, Delta Compile & Binary Patching

- **`whizzlerd-v2` pool (`crates/whizzler-cargo-driver/src/pool/`, [`v2/crates/wz-mir/src/bin/whizzlerd_v2.rs`](../v2/crates/wz-mir/src/bin/whizzlerd_v2.rs)):** Detached workers keep `librustc_driver`, `WzCodegenBackend`, in-RAM `body_cache`, and stat-validated source text warm (default idle timeout 1800 s in `whizzlerd-v2`, launched with `--idle-secs 300` by the driver pool), closing inherited FDs (`> 2`) via `FD_CLOEXEC` before `exec`. Unix uses an owner-private `AF_UNIX` `0600` socket plus `<socket>.token`; Windows uses loopback TCP (`127.0.0.1:<port>`) plus a `<port> <token>` endpoint file with a 256-bit OS CSPRNG auth token.
- **Fail-closed `delta_compile` & driver↔daemon sidecar bridge ([`v2/crates/wz-mir/src/delta_compile.rs`](../v2/crates/wz-mir/src/delta_compile.rs), [`v2/crates/wz-mir/src/pruning_loader.rs`](../v2/crates/wz-mir/src/pruning_loader.rs)):** After a clean full compile, `whizzlerd-v2` persists both the standalone `.wz-delta-abi.json` baseline sidecar and the driver's `<artifact>.whizzler-abi` / `<artifact>.whizzler-inputs` sidecars. On subsequent body-only edits, `whizzler-cargo-driver`'s `hotedit`/`splice` orchestrator dispatches a zero-Cargo delta compile (`delta_rlib`) to the resident `whizzlerd-v2` pool; `PruningFileLoader` serves stat-validated source text from RAM, `delta_compile.rs` verifies body-only edits and patchability via `wz-patcher`, and writes `<artifact>.whizzler-delta.o` + `<artifact>.whizzler-delta.roots` (or `<delta_dir>/delta.o` in standalone mode, removing stale delta outputs on fallback). Any structural, layout, signature, or unsupported-relocation change fails closed with a structured `DeltaFallbackReason` back to Cargo.
- **PE32+ x86-64 binary patcher (`crates/whizzler-cargo-driver/src/splice/`, [`v2/crates/wz-patcher/src/x86_64_pe.rs`](../v2/crates/wz-patcher/src/x86_64_pe.rs)):** Patches changed functions in-place on Windows x86-64 executables using `.wztxt`/`.wzdat`/`.wzrel`/`.wzpda` patch sections, ASLR `DIR64` base relocations, Win64 `.pdata` unwind entries, and `E9 rel32` trampolines; any unsupported case fails closed to `link.exe`.
- **x86-64 Unix leaf patcher ([`hotedit/leaf.rs`](../crates/whizzler-cargo-driver/src/hotedit/leaf.rs), [`x86_64_leaf_functions.rs`](../v2/crates/wz-patcher/src/x86_64_leaf_functions.rs)):** Patches single-function relocation-free leaf replacements on Intel macOS and Linux glibc, rejecting ambiguous symbols, new relocations, stack-frame changes, or oversized bodies back to Cargo.
- **ARM64 Mach-O patcher (`crates/whizzler-cargo-driver/src/splice/`, [`v2/crates/wz-patcher/src/arm64_macho.rs`](../v2/crates/wz-patcher/src/arm64_macho.rs)):** Patches changed functions directly into `__TEXT,__text` or pre-reserved `__WHIZZLER_P` / `__WHIZZLER_D` segments with ARM64 branch trampolines, resolves relocations, updates `__DATA,__const` fixups, and refreshes the ad-hoc code signature via `mmap`. Any unsupported case fails closed to `ld64`.

---

## Measuring warm edits

On Apple Silicon, build the release CLI, daemon and backend together using the
pinned nightly. From the repository root, run
`python3 bench/edit_paths.py 30 --control > target/edit-paths.csv`.
The script creates isolated homes with one worker each. It changes a constant
in a binary containing 512 unchanged helper functions and one codegen unit.
It excludes initial builds and the first warm edit, reverses the execution
order on alternate rounds and checks both the route and executable output.

* **regular** disables fast edit and delta compilation for an ordinary incremental build.
* **delta** requires a successful direct compile and in-place patch.
* **control** optionally sets `CARGO_INCREMENTAL=0` to exercise the store-backed
  path. It checks that the instrumented compiler actually copies previous entries.

Wall time covers the CLI invocation through process exit. Running the resulting
executable is outside the timer. The delta compile interval includes daemon
communication and the diff, lowering and codegen intervals. Patch time includes
signature maintenance. A worker may still be finishing cleanup after an early reply.
Regular backend and link times cover separate parts of the Cargo build.

For custom runs, set `WHIZZLER_TIMINGS_LOG` to an absolute TSV path before
`whizzler build`. The raw log includes `snapshot`, `delta` and `patch` rows
as read by [tsv.rs](../crates/whizzler-cargo-driver/src/chores/timeline/tsv.rs). A snapshot row counts RAM
cache opens, nonempty publishes, changed entries and previous entries cloned,
including overwritten ones. Bytes cover serialized body payloads only. Heap
overhead, disk I/O, generic code and patch writes are excluded. Publish time
is summed across codegen units in nanoseconds. The diagnostic traversal that
counts bytes is excluded from that timer but included in wall time. Zero opens
means this compilation did not successfully open a RAM snapshot cache.

---

## Backend & Driver Environment Flags

`whizzler help env` prints the complete unified environment registry ([`v2/crates/wz-runtime/src/env_registry.rs`](../v2/crates/wz-runtime/src/env_registry.rs)). The live variables read directly by the v2 backend, register allocator, daemon, and driver diagnostics today are:

| Variable | Reader | Effect |
|---|---|---|
| `WHIZZLER_FAST_DEPS` | `wz-mir` | Policy toggle for `fast_deps` (default enabled; `0` or `false` disables; `1`, `true`, empty, or unset enables; metadata caching runs via `CachingMetadataLoader` + `RmetaCache`). |
| `WHIZZLER_RMETA_CACHE_MB` | `wz-mir` / `wz-runtime` | Positive integer MiB ceiling for `RmetaCache`'s stat-validated `mmap` + RAM LRU cache (default `256`). |
| `WHIZZLER_CACHE_DIR` | `wz-mir` | Non-empty base directory for persistent `WFC6` object cache snapshots. |
| `WHIZZLER_V2_EMITTER` | `wz-mir` | Select emitter explicitly: `arm64`, `x86_64`, or `ir-only` (testing skeleton emitter). |
| `WHIZZLER_DAEMON_SOCKET` | `whizzlerd-v2` | Socket or endpoint file path fallback when `--socket` is omitted. |
| `WZ_VERIFY_REGALLOC=1` | `wz-regalloc` | Force the register-allocation verifier on in release builds (always on in debug builds and tests). |
| `WHIZZLER_STRICT=1` | driver | Refuse LLVM fallback and fail with exit code `1` when a unit cannot compile with `whizzler`. |
| `WHIZZLER_HOTEDIT_EXPLAIN=1` | driver | Explain fast-edit hits and misses. |
| `WHIZZLER_SPLICE_REPORT=1` | driver | Print a `Patch-linked …` line for every patched link. |
| `WHIZZLER_TIMINGS_LOG` | driver / `wz-mir` | Append TSV timing rows (`phase`, `snapshot`, `delta`, `patch`) to the specified path. |
| `WHIZZLER_DELTA_TRACE` | `whizzlerd-v2` | Emit delta-compile diagnostics and fallback reasons to daemon stderr. |

> **Compatibility note:** `WHIZZLER_TIME` remains registered in `wz-runtime::env_registry` and forwarded by the driver for compatibility, but is not currently read directly by `wz-mir` or `whizzlerd-v2`.
