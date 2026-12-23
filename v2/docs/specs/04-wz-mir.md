# Specification 04: `wz-mir` — Clean-Room `rustc_codegen_ssa` Bridge & Daemon Seam

**Status**: Authoritative Architecture & Behavioral Specification (Clean-Room v2)  
**Crate**: `wz-mir` (`crate-type = ["dylib", "rlib"]`, building `librustc_codegen_whizzler_v2.{dylib,so}` on macOS/Linux and `rustc_codegen_whizzler_v2.dll` on Windows)  
**Target Toolchain**: `nightly-2026-11-13` (`rustc 1.102.0-nightly (8eb778d04 2026-11-12)`, commit `8eb778d04094d3af4b26580cab327e0413eb1e02`)  
**Upstream Contracts**: `wz-target`, `wz-ir`, `wz-opt`, `wz-arm64`, `wz-x86_64`, `wz-obj`, `wz-runtime`, `wz-patcher`

---

## 1. Purpose, Scope & Entrypoint Contract

`wz-mir` is the clean-room Rust compiler backend bridge that connects `rustc_codegen_ssa` to the Whizzler v2 IR (`wz-ir`), optimizer (`wz-opt`), machine backends (`wz-arm64`, `wz-x86_64`), object emitter (`wz-obj`), shared runtime/cache layer (`wz-runtime`), and binary patcher (`wz-patcher`).

### 1.1 Artifact & Entrypoint

The `wz-mir` crate builds with `crate-type = ["dylib", "rlib"]` — producing both a Rust library (embeddable by `whizzlerd-v2` and integration harnesses) and a dynamic library loaded by `rustc -Z codegen-backend=...`:

- **macOS**: `librustc_codegen_whizzler_v2.dylib`
- **Linux**: `librustc_codegen_whizzler_v2.so`
- **Windows**: `rustc_codegen_whizzler_v2.dll` (and import lib)

The dynamic library MUST export the exact C-ABI factory symbol required by `rustc_interface`:

```rust
#[no_mangle]
pub fn __rustc_codegen_backend() -> Box<dyn rustc_codegen_ssa::traits::CodegenBackend> {
    Box::new(WzCodegenBackend::new())
}
```

### 1.2 Toolchain Pin & `rustc_private` Surface

`wz-mir` is pinned strictly to:
- Channel: `nightly-2026-11-13`
- Version: `rustc 1.102.0-nightly (8eb778d04 2026-11-12)`
- Commit: `8eb778d04094d3af4b26580cab327e0413eb1e02`

`wz-mir` enables `#![feature(rustc_private)]` and links exclusively against public `rustc_*` compiler crates (`rustc_abi`, `rustc_ast`, `rustc_codegen_ssa`, `rustc_data_structures`, `rustc_driver`, `rustc_errors`, `rustc_fs_util`, `rustc_hir`, `rustc_index`, `rustc_interface`, `rustc_metadata`, `rustc_middle`, `rustc_session`, `rustc_span`, `rustc_symbol_mangling`, `rustc_target`). All rustc-version-sensitive shims MUST be isolated inside a single `src/rustc_compat.rs` module so future toolchain upgrades touch one boundary.

### 1.3 Architectural Boundary Rules

1. **No target-ISA machine instructions in `wz-mir`**: `wz-mir` emits strictly `wz-ir` operations, ABI attributes, and target-feature annotations. Machine encoding, register allocation, and frame lowering remain isolated in `wz-arm64`, `wz-x86_64`, and `wz-regalloc`.
2. **Thread-safe & re-entrant**: Multiple codegen units (CGUs) compile concurrently on worker threads, and `whizzlerd-v2` runs repeated compilation requests inside one long-lived process. Zero mutable global state may survive across requests.
3. **Fail-closed semantics**: Unsupported features, malformed ABI conditions, or broken fast-edit preconditions MUST either emit an explicit compiler error or fail closed to the full path (never silently emit unsound code).

---

## 2. Original MIR-to-`wz-ir` Value & Place Model

`wz-mir` replaces traditional pointer-hierarchy operand abstractions with a flat, two-type lowering model: **`ValRepr`** for SSA values and **`PlaceRef`** for addressable memory locations.

### 2.1 `ValRepr`

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValRepr {
    /// Zero-sized types ((), [T; 0], PhantomData, uninhabited markers).
    /// Produces zero IR instructions on load, store, copy, or pass.
    ZeroSized,

    /// Single SSA register value: integer (I1..I128), float (F16/F32/F64),
    /// opaque pointer (Ptr), or SIMD vector (V128/V256/V512).
    Immediate(wz_ir::ValueId),

    /// Two-scalar aggregate matching `BackendRepr::ScalarPair`:
    /// fat pointers (data_ptr, metadata), (i64, i64), Result/Option pairs, etc.
    Pair(wz_ir::ValueId, wz_ir::ValueId),

    /// Memory-backed aggregate, array, unsized value, or address-taken local.
    ByRef(PlaceRef),
}
```

#### Value Lowering Rules
- **Scalar & ScalarPair**: Any `TyAndLayout` with `BackendRepr::Scalar(_)` lowers to `ValRepr::Immediate` when loaded into SSA; `BackendRepr::ScalarPair(_, _)` lowers to `ValRepr::Pair`.
- **SIMD Vectors**: `BackendRepr::SimdVector { element, count }` maps to `ValRepr::Immediate(ValueId)` of `wz-ir` type `V128`, `V256`, or `V512` when total bit width is 128/256/512 and element type is native; non-native widths lower via legalization (§5.3) or `ByRef`.
- **ZST Invariant**: Operations on `ValRepr::ZeroSized` MUST short-circuit before emitting any `Load`, `Store`, `Memcpy`, or `StackSlot` allocation. Side-effecting expressions producing ZST (e.g., volatile reads or function calls returning `()`) still execute their side effects, then yield `ValRepr::ZeroSized`.
- **Metadata Propagation**: When loading `Scalar` values, `wz-mir` attaches `wz-ir` value attributes derived from `Scalar::valid_range`:
  - `NonNull` when valid range excludes `0` for pointers.
  - `ValueRange { lo, hi }` for niche-constrained scalars (`bool` `[0..=1]`, `char`, `NonZero*`, enums) enabling `wz-opt` SCCP and branch elimination.
  - `NoAlias` / `ReadOnly` / `Dereferenceable(bytes)` on pointer parameters derived from `rustc_abi::PassMode` and `ArgAttributes`.

### 2.2 `PlaceRef`

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceRef {
    /// Directly backed by a function-local `wz-ir` StackSlot at offset 0.
    /// Does not materialize a `slot_addr` instruction until an actual memory
    /// operation, projection, or address-of occurs.
    Stack(wz_ir::SlotId, wz_ir::Align),

    /// General addressable memory location with optional unsized metadata
    /// (slice length in elements or dyn-trait vtable pointer).
    Address {
        ptr: wz_ir::ValueId,
        meta: Option<wz_ir::ValueId>,
        align: wz_ir::Align,
    },
}
```

#### Clean Offset & Projection Calculation
Rather than building nested base-pointer wrappers, `wz-mir` uses a pure, stateless `PlaceProjector` that folds consecutive projections directly into minimal `wz-ir` address arithmetic:

1. **Lazy Materialization**: `PlaceRef::Stack(slot, align)` avoids emitting `AddrOfSlot(slot)` prematurely when lowering directly to stack-slot operations or before final offset folding, keeping stack locals maximally visible to `wz-opt`'s SROA/`mem2reg` and IR stack-slot coloring passes.
2. **Field & Constant-Offset Projection**:
   - `project_offset(place, delta: u64, field_align)`:
     - Computes effective alignment: `eff_align = Align::min(place.align, Align::from_offset(delta))` (clamped by `#[repr(packed)]` field alignment; never assumes stronger alignment than the enclosing container).
     - If `delta == 0` and `place` is `Stack(slot, _)` with compatible alignment and no metadata change, returns `Stack(slot, eff_align)`.
     - Otherwise materializes `base = AddrOfSlot(slot)` (if `Stack`) and emits `PtrOffset(base, delta)` -> `PlaceRef::Address { ptr, meta, align: eff_align }`.
3. **Dynamic Indexing**:
   - `project_index(place, idx_val, elem_stride)`: emits `scaled = Mul(idx_val, elem_stride)` (or `Shl` for power-of-two strides) + `PtrOffset(base, scaled)`, setting `eff_align = Align::min(place.align, Align::from_offset(elem_stride))`.
4. **Unsized Tail Projections (`[T]`, `dyn Trait`)**:
   - Accessing an unsized struct field preserves `meta` and adds the static prefix offset (rounded up to the dynamically known alignment from vtable when the unsized tail is `dyn Trait`!).
   - Computing `size_of_val` / `align_of_val` reads `vtable[1]` (size) and `vtable[2]` (align) for `dyn Trait`, or multiplies `meta * elem_size` for slices.
5. **Packed & Unaligned Accesses**:
   - Every `Load`/`Store`/`Memcpy` emitted from a `PlaceRef` carries the exact computed `align: wz_ir::Align`. Backends MUST handle `align < natural_align` without faulting (unaligned accesses on ARM64/x86-64 or byte-split fallback where architecturally required).
6. **Lifetime Markers**:
   - `StorageLive(local)` / `StorageDead(local)` on `PlaceRef::Stack(slot, _)` emit `wz_ir::Inst::LifetimeStart(slot)` and `wz_ir::Inst::LifetimeEnd(slot)`, feeding `wz-opt`'s IR stack-slot coloring pass directly.

---

## 3. Complete `rustc_codegen_ssa::traits` Coverage

`wz-mir` implements the full `rustc_codegen_ssa` trait matrix cleanly without stubs that silently miscompile.

| Trait | Concrete Type | Key Behavioral Responsibilities |
|---|---|---|
| `CodegenBackend` | `WzCodegenBackend` | `name()` (`"whizzler_v2"`), `init()` (session flags, `WHIZZLER_*` env parsing), `target_config()` (supported target features & CPU features), `provide()` (guarded `fast_deps` query overrides), `codegen_crate()` (invokes `rustc_codegen_ssa::base::codegen_crate` or `delta_compile`), `join_codegen()`, `link()` (delegates to `rustc_codegen_ssa::back::link::link_binary` + optional `wz-patcher` artifact export). |
| `ExtraBackendMethods` | `WzCodegenBackend` | Defines `Module = WzModule`, `ModuleBuffer = WzModuleBuffer` (`WZIR`), `ThinData = WzThinData`, `ThinBuffer = WzThinBuffer`; implements `compile_codegen_unit`, `target_machine_factory`, `spawn_named_thread`, `supports_parallel_cgus` (`true`). |
| `WriteBackendMethods` | `WzCodegenBackend` | Implements `run_link`, `run_fat_lto`, `run_thin_lto`, `optimize` (invokes `wz-opt::OptPipeline`), `optimize_thin`, `codegen` (dispatches `WFC6` lookup -> `wz-arm64`/`wz-x86_64` -> `wz-obj`), `prepare_thin`, `serialize_module` (`WZIR` wire encoding). |
| `BackendTypes` / `HasCodegen` | `WzCodegenCx<'ll, 'tcx>` | Associates `Value = wz_ir::ValueId`, `Metadata = WzDebugMeta`, `Function = wz_ir::FuncId`, `BasicBlock = wz_ir::BlockId`, `Type = wz_ir::TypeId`, `Funclet = WzFunclet`, `DIScope`/`DILocation`/`DIVariable`. |
| `BuilderMethods` | `WzBuilder<'a, 'll, 'tcx>` | Emits all SSA arithmetic (wrapping, `nsw`/`nuw`, checked, floating-point with fast-math flags), shifts, bitwise ops, integer/float casts, `icmp`/`fcmp`, `select`, `br`/`cond_br`/`switch`/`unreachable`, `call`/`invoke` (Itanium) & `catchswitch`/`catchpad`/`cleanuppad`/`catchret`/`cleanupret` (Win64 SEH), `alloca`, `load`/`store`/`volatile`/`atomic_rmw`/`atomic_cmpxchg`/`fence`, `memcpy`/`memmove`/`memset`, `va_start`/`va_arg`/`va_end`, `assume`/`expect`. |
| `BaseTypeCodegenMethods` & `LayoutTypeCodegenMethods` & `ArgAbiMethods` | `WzCodegenCx` | Maps `rustc_abi::Layout` to `wz-ir` `TypeId`/`StackSlot`; constructs `wz_ir::Signature` from `FnAbi` (`PassMode::{Ignore, Direct, Pair, Cast, Indirect}`); applies `sret`, `byval`, `noalias`, `nonnull`, `readonly`, `noundef`, and `zext`/`sext` attributes. |
| `ConstCodegenMethods` | `WzCodegenCx` | Lowers `ConstValue` and `Allocation` (including nested relocations pointing to functions, statics, vtables, and string slices) to `wz-ir::DataObject` (`DataId`) with exact relocation offsets/addends; deduplicates unnamed `.rodata` blobs via content hash (`static_addr_of`). |
| `IntrinsicCallBuilderMethods` | `WzBuilder` | Complete implementation of `codegen_intrinsic_call`: `transmute`, `copy`/`copy_nonoverlapping`/`write_bytes`, `ctlz`/`cttz`/`ctpop`/`bitreverse`/`bswap`, `*_with_overflow`, `carrying_mul_add`, `saturating_*`, `exact_div`, `unchecked_*`, `rotate_left`/`rotate_right`, `likely`/`unlikely`/`assume`/`abort`/`unreachable`, `fadd_fast`/`fmaf`/`sqrt`/`pow`/`sin`/`cos`/`exp`/`log`/`round`/`trunc`/`floor`/`ceil`/`copysign`/`minnum`/`maxnum`, `try` (`catch_unwind` -> personality wrapper), `raw_eq`, `compare_bytes`, `black_box`, `vtable_size`/`vtable_align`, `caller_location`, `type_id`, and all `simd_*` intrinsics. |
| `AsmBuilderMethods` & `GlobalAsm` | `WzBuilder` & `WzCodegenCx` | Parses Rust `asm!` / `global_asm!` template pieces, operand modifiers (`w`/`x`/`v`/`s`/`d`/`q` on ARM64; `e`/`r`/`x`/`y`/`z`/`l`/`h`/`w` on x86-64), dialect (`att` vs `intel` on x86-64), `In`/`Out`/`LateOut`/`InOut`/`SymFn`/`SymStatic`/`Const`/`Label` operands, `clobber_abi(...)` expansion to target `CallClobberSet`, and `options(pure, nomem, readonly, preserves_flags, noreturn, nostack, may_unwind)`. Emits `wz_ir::Inst::InlineAsm` or module-level `wz_ir::GlobalAsm`. |
| `DebugInfoCodegenMethods` | `WzCodegenCx` | Maps `rustc_span::Span` to deduplicated `SourceLoc { file_id, line, col, scope_id }`; records variable `DbgDeclare`/`DbgValue` bindings for `DebugInfoLevel::LineTablesOnly` and `DebugInfoLevel::Full`; feeds DWARF (ELF/Mach-O) and CodeView (PE/COFF) builders in `wz-obj`. |
| `CoverageInfoBuilderMethods` | `WzBuilder` & `WzCodegenCx` | Currently unimplemented / fail-closed: `-C instrument-coverage` is rejected with `COVERAGE_UNSUPPORTED_MSG` (does not yet emit `__llvm_covmap`/`__llvm_covfun` sections). |
| `StaticCodegenMethods` | `WzCodegenCx` | Lowers `static` items, `#[thread_local]` statics (Darwin TLV, ELF TLS GD/LD/IE/LE, Win64 `.tls$`), `#[link_section]`, `#[used]` (`add_used_global`, `add_compiler_used_global`), linkage (`External`, `Internal`, `WeakAny`, `WeakOdr`, `LinkOnceOdr`, `Common`), visibility (`Default`, `Hidden`, `Protected`), and `#[export_name]`/`#[no_mangle]`. |

### 3.1 `PreDefineMethods` & Symbol Mangling

`wz-mir` pre-defines all mono items in a CGU (`predefine_fn`, `predefine_static`) before lowering bodies so mutually recursive calls, static self-references, and vtable pointers resolve directly to valid `FuncId`/`DataId` handles without placeholder patching. Symbol names come verbatim from `tcx.symbol_name(instance)` (supporting both legacy and `v0` Rust mangling).

---

## 4. Multi-Target ABI Lowering

`wz-mir` translates `rustc_target::callconv::FnAbi` into explicit `wz-ir` `Signature` and `ParamAbi`/`RetAbi` descriptors using `wz_target::CallingConv` (re-exported as `wz_ir::CallingConv`, covering all 12 authoritative variants: `C`, `Rust`, `SysV64`, `Win64`, `Aapcs64`, `AppleAapcs64`, `Fast`, `Tail`, `Cold`, `PreserveMost`, `PreserveAll`, `Naked`):

| Target Triple | Primary Platform `wz_target::CallingConv` | Unwind Model |
|---|---|---|
| `aarch64-apple-darwin` | `CallingConv::AppleAapcs64` | `Itanium` (+ Apple Compact Unwind) |
| `aarch64-unknown-linux-{gnu,musl}` | `CallingConv::Aapcs64` | `Itanium` (`.eh_frame` + LSDA) |
| `aarch64-pc-windows-msvc` | `CallingConv::Aapcs64` (WinARM64 variant) | `Win64Seh` (`.pdata`/`.xdata`) |
| `x86_64-unknown-linux-{gnu,musl}` | `CallingConv::SysV64` | `Itanium` (`.eh_frame` + LSDA) |
| `x86_64-apple-darwin` | `CallingConv::SysV64` (Darwin Mach-O variant) | `Itanium` (+ Apple Compact Unwind) |
| `x86_64-pc-windows-msvc` | `CallingConv::Win64` | `Win64Seh` (`__CxxFrameHandler3`) |

### 4.1 Scalar, Pair, HFA/HVA, `sret`, `byval`, and `CastTarget`

1. **`PassMode::Ignore`**: Parameter/return omitted from `wz_ir::Signature`; represented as `ValRepr::ZeroSized`.
2. **`PassMode::Direct(attrs)`**: Single scalar or vector passed directly by value in a GPR/SIMD register (or stack slot once registers are exhausted), annotated with `zext`/`sext` for sub-32-bit integers on ABIs that require caller extension (`AppleAapcs64` requires caller extension of narrow scalars; `SysV64`/`Win64` respect `ArgExtension`).
3. **`PassMode::Pair(a, b)`**: Lowered to two consecutive IR parameters (or two-value struct return), keeping register allocation independent for each half (`(ptr, len)`, `(i64, i64)`, etc.).
4. **HFA / HVA (`AppleAapcs64` & `Aapcs64`)**:
   - Homogeneous Floating-Point Aggregates (`1..=4` identical `f16`/`f32`/`f64`) and Homogeneous Short-Vector Aggregates (`1..=4` identical `v64`/`v128`) are lowered as `CastTarget` or `Hfa { elem_ty, count }` passing each element in consecutive `v0..v7` registers (or contiguous stack memory if fewer than `count` `v` registers remain; never split partially between registers and stack!).
5. **`sret` (Indirect Return)**:
   - When `FnAbi.ret.mode == PassMode::Indirect { .. }`, `wz-mir` prepends a hidden `ParamAbi::SRet(align)` pointer parameter:
     - `AppleAapcs64` / `Aapcs64`: assigned to dedicated indirect result register `x8` (does NOT consume `x0`!).
     - `SysV64`: consumes first integer arg register `rdi` (and returns the same pointer in `rax` per SysV64).
     - `Win64`: consumes `rcx` (or `rdx` if instance `this` pointer precedes it, matching MSVC `sret` rules) and returns the pointer in `rax`.
6. **`byval` (Indirect By-Value Parameter)**:
   - When `PassMode::Indirect { on_stack: true, .. }`, emits `ParamAbi::ByVal { size, align }`: caller copies argument into outgoing stack frame (or dedicated caller stack slot for `on_stack: false` hidden pointer passing on `Win64` / `Aapcs64` >16B structs) without mutating the caller's original local.
7. **`CastTarget` Lowering**:
   - `rustc_abi::CastTarget { prefix, rest, attrs }` specifies casting a composite layout to a sequence of register-sized scalar/vector units (`prefix` elements + `rest.unit` repeated to cover `rest.total`).
   - `wz-mir` materializes a properly aligned stack temporary of size `max(orig_size, cast_size)` when needed (NEVER reading past the end of an unowned source buffer — partial final chunks use exact sub-width loads/bit-shifts when `orig_size < cast_size`!), packs into the exact `CastTarget` scalar/vector IR values, and unpacks symmetrically on the callee side.

### 4.2 Variadic Calls (`c_variadic`)

- **Fixed-vs-Variadic Stack Layout (`AppleAapcs64`)**: Non-variadic sub-8-byte stack args pack tightly to natural alignment on Darwin, whereas ALL variadic arguments on `AppleAapcs64` are passed on the stack with 8-byte alignment (never in `x0..x7`/`v0..v7`). `wz-ir::Call` tags `fixed_arg_count: Option<u16>` so backends enforce this boundary cleanly.
- **`SysV64`**: Caller sets `al` to the number of `xmm` registers used (`0..=8`) in variadic calls. `va_list` lowers to the 24-byte `__va_list_tag` struct.
- **`Win64`**: Variadic floating-point arguments in positions `0..3` are mirrored into BOTH `xmm{i}` and the corresponding integer register (`rcx`/`rdx`/`r8`/`r9`). `va_list` is a `char*` walking the 32-byte home space + stack.
- **Linux `Aapcs64`**: `va_list` lowers to the 32-byte AAPCS64 `__va_list` (`__stack`, `__gr_top`, `__vr_top`, `__gr_offs`, `__vr_offs`).

### 4.3 `#[target_feature]` Propagation

Every `wz_ir::Function` carries an architecture-typed `wz_target::CpuFeatures` (`CpuFeatures::AArch64(Arm64Features)` or `CpuFeatures::X86_64(X86_64Features)`) in `FunctionMeta::target_features`, constructed via `CpuFeatures::union`:
```rust
fn_features = target_baseline_features
    .union(&session_minus_C_target_feature_flags)
    .expect("same-arch features")
    .union(&instance_target_feature_attrs)
    .expect("same-arch features");
```
- `wz-mir` maps rustc feature strings directly onto the authoritative `wz-target` feature structs:
  - **`Arm64Features`**: `neon`, `dotprod`, `lse`, `fp16`, `crc`, `sha2`, `rcpc`.
  - **`X86_64Features`** (`sse2` is unconditional x86-64 baseline): `sse3`, `ssse3`, `sse4.1` -> `sse41`, `sse4.2` -> `sse42`, `popcnt`, `bmi1`, `bmi2`, `lzcnt`, `avx`, `avx2`, `fma`, `f16c`, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`, `avx512vbmi`, `avx512vpopcntdq`, and `xsave`/`xgetbv` -> `xsave_xgetbv`.
- **Inlining Safety Contract**: `wz-opt` MUST NEVER inline a callee unless `callee.meta.target_features.is_subset_of(&caller.meta.target_features)` holds (enforced by the `wz-opt` inliner, with feature-gated intrinsics checked against `FunctionMeta::target_features` by the `wz-ir` verifier).

### 4.4 Unwind ABI Lowering (`Itanium` vs `Win64 SEH`)

- **Itanium (`AppleAapcs64`, `Aapcs64` Linux, `SysV64`)**:
  - Potentially unwinding calls inside cleanup scopes emit `wz_ir::Inst::Invoke { callee, args, normal_bb, unwind_bb }`.
  - `unwind_bb` begins with `LandingPad { personality, is_cleanup, clauses }`, extracting `{ exception_ptr, selector }` and finishing cleanup paths with `Resume(exception_ptr)`.
- **Win64 SEH (`Win64`, `aarch64-pc-windows-msvc`)**:
  - Personality function set to `__CxxFrameHandler3` (or `__C_specific_handler` for SEH-only stubs).
  - Unwind targets use structured pad instructions:
    - `CleanupPad { parent_pad, args }` ... `CleanupRet { pad, unwind_dest }`
    - `CatchSwitch { parent_pad, handlers, unwind_dest }` -> `CatchPad { switch, args }` ... `CatchRet { pad, target_bb }`
  - Every `Call`/`Invoke` executed inside an active pad carries a `funclet: Option<ValueId>` token operand referencing the active `CleanupPad`/`CatchPad`, enabling `wz-x86_64` to outline funclets and emit exact `__CxxFrameHandler3` state tables.

---

## 5. SIMD Lowering

`wz-mir` lowers Rust SIMD intrinsics directly to `wz-ir` vector types (`V128`, `V256`, `V512`) and platform-neutral or target-tagged vector ops so `wz-opt` can optimize vector code before backend selection.

### 5.1 `core::simd` Platform-Independent Intrinsics

| Intrinsic Family | `wz-ir` Lowering | Semantics Notes |
|---|---|---|
| `simd_add/sub/mul/div/rem` | `VecBinOp` (`Add`/`Sub`/`Mul`/`SDiv`/`UDiv`/`FAdd`/...) | Wrapping for integer; IEEE-754 for float; division-by-zero UB per Rust spec. |
| `simd_and/or/xor/shl/shr` | `VecBitOp` / `VecShift` | Per-lane shift amounts masked or unchecked matching `rustc` `simd_shl`/`simd_shr` precondition. |
| `simd_eq/ne/lt/le/gt/ge` | `VecCmp` | Produces all-ones (`-1`) per true lane and `0` per false lane of the target mask integer lane width. |
| `simd_select` / `simd_select_bitmask` | `VecSelect` / `VecBitmaskSelect` | `simd_select` selects per lane by MSB/all-ones mask; `simd_select_bitmask` expands scalar bitmask (`u8`..`u64`) into lane mask (or direct AVX-512 `k`-register opmask!). |
| `simd_shuffle` | `VecShuffle(v0, v1, const_indices)` | Constant lane permutation array preserved intact for `wz-x86_64` constant shuffle planner and `wz-arm64` NEON `tbl`/`ext`/`zip`/`uzp`/`trn`. |
| `simd_bitmask` | `VecMovemask(v)` | Packs MSB (or LSB per intrinsic spec) of each lane into a scalar integer (`pmovmskb` / `vpmovmskb` / ARM64 `shrn` or bit-weight `addv`). |
| `simd_reduce_*` | `VecReduce { op, ordered }` | Horizontal add/mul/min/max/and/or/xor/any/all; preserves ordered FP accumulation when `simd_reduce_add_ordered` is called. |
| `simd_gather` / `simd_scatter` / `simd_masked_{load,store}` | `VecGather`/`VecScatter`/`VecMaskedLoad`/`VecMaskedStore` | Preserves per-lane mask; backends emit native AVX2/AVX-512 gathers or safe predicated lane-by-lane loops on ARM64/SSE. |
| `simd_saturating_*`, `simd_fma`, `simd_cast`, `simd_as`, `simd_ctlz/cttz/ctpop/bswap/bitreverse` | Dedicated `wz-ir` vector intrinsics | Direct mapping to NEON (`vqadd`, `vfma`, `vcnt`, `vclz`, `vrev`) and x86 (`vpaddsb`, `vfmadd`, `vpopcnt`). |

### 5.2 `core::arch::aarch64` & `core::arch::x86_64` Vendor Intrinsics

- **AArch64**: Recognizes `llvm.aarch64.neon.*` / `core::arch::aarch64` intrinsics and maps common operations (`vaddq`, `vsubq`, `vmulq`, `vfmaq`, `vcntq`, `vaddvq`, `vmaxvq`, `vminvq`, `vqtbl1q`, `vdotq` (`sdot`/`udot`), `vshrn`, `vzip`/`vuzp`/`vtrn`, `vextq`, `crc32*`) directly to `wz-ir` vector ops or `TargetIntrinsic::Arm64(Arm64Op)`.
- **x86-64**: Recognizes SSE/SSE2/SSSE3/SSE4.1/SSE4.2/AVX/AVX2/FMA/AVX-512/BMI/LZCNT intrinsics (`_mm_*`, `_mm256_*`, `_mm512_*`, `pmovmskb`, `pshufb`, `vperm*`, `vpternlog*`, `vpopcnt*`, `pdep`/`pext`, `aes*`, `pclmul*`) and lowers to canonical `wz-ir` vector ops where semantics match identically, or `TargetIntrinsic::X86(X86Op)` for exact ISA-specific instructions (e.g., `pmaddubsw`, `mpsadbw`, `vpternlogd`).

### 5.3 Safe Fallback for Non-Native Widths

When a `core::simd` operation uses a lane count or bit-width not natively supported by the function's `wz_target::CpuFeatures` (e.g., 256-bit `Simd<u8, 32>` on ARM64 or SSE2-only x86-64; 512-bit `Simd<f32, 16>` without `avx512f`; or non-power-of-two/sub-64-bit vectors like `Simd<u8, 3>` or `Simd<u16, 2>`):

1. **Power-of-Two Wide Vectors (`total_bits > max_native_bits`)**: Deterministically split into `K = total_bits / max_native_bits` native vectors (e.g., `V256` -> `2 × V128`, `V512` -> `2 × V256` or `4 × V128`), applying lane-wise ops per chunk and decomposing cross-chunk `simd_shuffle`/`simd_reduce`/`simd_bitmask` cleanly into chunk ops + scalar combine.
2. **Sub-Native / Odd Lane Counts**: Lower via bounded unrolled lane-wise scalar ops (or padded native vector with masked/ignored tail lanes for memory-safe pure arithmetic, NEVER over-reading or over-writing memory beyond `count * size_of::<T>()`).
3. **Exact Semantic Preservation**: Masked loads/stores MUST NOT fault on masked-off lanes; out-of-range shifts and signed/unsigned saturating casts preserve identical bit-level results across native and fallback paths.

---

## 6. LTO, `WFC6` Function Cache, `RmetaCache` & `fast_deps`

### 6.1 `pre_lto` & `WZIR` Wire Buffers

Each CGU serializes its lowered `wz_ir::Module` into the compact, self-contained **`WZIR` v2** binary format (`WzModuleBuffer`), wrapped in `wz-runtime`'s **`WZLT` v1** LTO envelope for cross-crate transport:
- **In-process LTO**: Buffers are held as zero-copy `Arc<[u8]>` slices in memory (no filesystem round-trip during single-crate ThinLTO/FatLTO).
- **Cross-process / `.rlib` LTO**: `WZLT` v1 envelopes (carrying `WZIR` v2 module payloads and summary/symbol headers) are embedded in a dedicated `.wzir` object section inside `.rlib` archive members (parallel to LLVM bitcode sections), tagged with `(WZLT_MAGIC, schema_version, target_triple_hash, wz_compiler_fingerprint)`. Version mismatches fail cleanly with an explicit rebuild diagnostic. *(Implementation note: the current `wz-mir` driver serializes `WZLT` v1 payloads via `rustc`'s `OutputType::Bitcode` path / `CompiledModule.bytecode` in `v2/crates/wz-mir/src/driver.rs` rather than a `.wzir` object section.)*

### 6.2 ThinLTO & FatLTO Module Merging

- **FatLTO (`Lto::Fat`)**:
  1. Deserializes all crate + upstream `.rlib` `WZIR` modules into a merged `wz_ir::Module`.
  2. Applies symbol internalization (`External` -> `Internal` for symbols absent from `ModuleConfig::exported_symbols`).
  3. Runs full module-level `wz-opt` (whole-program SCC inlining, global DCE, pre-late bisimulation ICF).
  4. Partitions functions across `N` parallel backend codegen shards (respecting COMDAT / section-group constraints) and emits native objects via `wz-obj`.
- **ThinLTO (`Lto::Thin` / `ThinLocal`)**:
  1. Each CGU computes a lightweight `WzThinSummary` (symbol table, linkage, call graph edges, IR instruction cost, `cold_tier` flags, `wz_target::CpuFeatures`, BLAKE3 body hash).
  2. Global thin-link pass computes the cross-CGU import plan (importing hot small callees below the inline threshold, never importing `cold_tier` or feature-mismatched callees) and dead-symbol pruning list.
  3. Worker threads execute in parallel: each CGU imports selected callees as `Linkage::AvailableExternally`, runs `wz-opt`, checks `WFC6`, and emits its native object.

### 6.3 `WFC6` Compiled-Function Cache Integration (`wz-runtime`)

Before running `wz-opt` + backend codegen on a function (or after mid-level canonicalization per `06-wz-opt.md` §5.8), `wz-mir` queries `wz-runtime`'s **`WFC6`** content-addressed cache:

- **Cache Key (BLAKE3-256)**:
  ```
  key = BLAKE3(
      "WFC6" || compiler_build_id || target_triple || cpu_model ||
      fn_target_features || opt_level || reloc_model || code_model ||
      unwind_model || debug_info_level || canonical_fn_wzir_bytes ||
      referenced_callee_abi_digests
  )
  ```
- **Cache Value**: Compiled machine-code bytes, alignment, relocation template list (referencing external symbols by canonical ordinal), unwind record template (compact unwind / CFI / `.pdata`+`.xdata`), literal-pool data, and patchability metadata.
- **Cache Hit**: Instantiates the cached machine-code artifact directly into `wz-obj` by binding the function's concrete symbol table to the relocation template—bypassing both `wz-opt` and register allocation/instruction selection.
- **Determinism Guarantee**: Cached output MUST be bit-for-bit identical to a fresh compilation (verified in CI by comparing cached vs uncached object hashes).

### 6.4 `RmetaCache` (Validated `mmap` + Bounded RAM LRU)

In repeated `rustc` compilations and `whizzlerd-v2` daemon sessions, decoding `.rmeta`/`.rlib` metadata dominates front-end latency. `wz-mir` integrates `wz_runtime::rmeta_cache::RmetaCache` (re-exported as `wz_runtime::RmetaCache`; see [01-outer-crates.md](01-outer-crates.md) §1.7):

- **Backing Store**: Read-only `mmap` segments managed by a thread-safe bounded-RAM LRU cache (default ceiling `256 MiB`, configurable via `WHIZZLER_RMETA_CACHE_MB`).
- **Mandatory Stat Validation**: Every cache lookup performs a fast `stat` (`fs::metadata`) on the target file and verifies:
  1. Canonical file path match
  2. `mtime_ns` exact match
  3. `file_len_bytes` exact match
  4. `(dev, ino)` exact match on Unix (or file creation/change token on Windows)
- **Fail-Closed Eviction**: Any mismatch immediately invalidates and unmaps the stale entry and re-maps the updated file from disk. Unreadable or truncated files bypass cache without panicking.
- **Eviction Policy**: Strictly enforces the RAM byte ceiling via LRU eviction (ref-counted handles prevent unmapping a slice currently borrowed by an active compilation worker).

### 6.5 Guarded `fast_deps` Provider Bypass

When compiling workspace crates against unchanged upstream dependencies, `CodegenBackend::provide` installs guarded query bypasses (`fast_deps`) for upstream crates:

- **Eligibility Criteria (ALL must hold)**:
  1. `WHIZZLER_FAST_DEPS` is NOT set to `"0"` (default enabled; explicit opt-out `WHIZZLER_FAST_DEPS=0` disables all overrides completely).
  2. Crate is an external upstream dependency (`CrateNum != LOCAL_CRATE`), NOT a workspace member, NOT a `path` dependency, and NOT a `proc-macro`.
  3. Crate artifact resides in an immutable location (Cargo registry cache or toolchain sysroot) and passes `RmetaCache` stat/checksum validation.
- **Bypass Scope**: Skips redundant lint/stability/mir-validation passes and serves pre-validated metadata/ABI summaries directly from `RmetaCache`, without altering type checking, trait resolution, borrow checking, or ABI layout for the local crate.
- **Fail-Closed**: Any crate failing eligibility falls straight through to standard `rustc` query providers with zero behavioral change.

---

## 7. Daemon (`whizzlerd-v2`) & Fast-Edit (`delta_compile`) Seam

### 7.1 Per-Request State Reset

When embedded in `whizzlerd-v2`, every compilation request executes inside an isolated `CompileRequestScope`:
- Fresh bump arenas for `wz-ir::Module`, `WzCodegenCx`, symbol interners, local `FuncId`/`GlobalId` counters, and diagnostic buffers.
- Zero leakage of `rustc_session` globals, span maps, or `wz_target::CpuFeatures` overrides between requests.
- Shared read-through caches (`WFC6`, `RmetaCache`) are strictly content-addressed or stat-validated; per-request drop verifies zero lingering arena allocations.

### 7.2 `whizzlerd-v2` Framed Stdio Driver Hook

`wz-mir` exposes `WhizzlerDriverHook` so `whizzlerd-v2` drives compilations directly over the **single authoritative `whizzlerd-v2` wire protocol** specified in [01-outer-crates.md](01-outer-crates.md) §4.3:

- **Control & Request Framing** (handled by `whizzlerd-v2` over Unix `AF_UNIX` `0600` socket or authenticated loopback TCP `127.0.0.1:<port>`):
  - Newline-delimited UTF-8 control commands (`AUTH <hex-token>\n`, `PING\n`, `SHUTDOWN\n`) returning `READY\n` or `ERROR <reason>\n`.
  - Single newline-delimited JSON compile request (`protocol_version`, `request_id`, `codegen`, `cwd`, `crate_name`, `args`, `env`, `incremental_dir`).
- **5-Byte Big-Endian Framed Stdio & Reply Stream** (emitted by `WhizzlerDriverHook` -> client):
  ```text
  +---------------+-----------------------------------+-------------------------+
  | tag (1 byte)  | length (4 bytes, big-endian u32)  | payload (length bytes)  |
  +---------------+-----------------------------------+-------------------------+
  ```
  - `tag = b'O'` (`0x4F`): raw `stdout` byte chunk.
  - `tag = b'E'` (`0x45`): raw `stderr` byte chunk (streaming `rustc` diagnostics as CGUs execute).
  - `tag = b'R'` (`0x52`): terminal UTF-8 JSON reply object (`ok: bool`, `exit_code: i32`, `compile_ms: u64`, `delta_hit: bool`, optional `error: String`) ending the request stream.
  - **Hard Frame Cap**: `length <= 67_108_864` (**64 MiB**); oversized frames are rejected immediately as a protocol violation without allocating.
- **Warm Session Pool**: Keeps the `wz-mir` backend library, `RmetaCache`, and `WFC6` memory-mapped across edit-compile-run cycles while resetting all per-request compiler state via `CompileRequestScope` (§7.1).

### 7.3 `PruningFileLoader` Attachment

`wz-mir` attaches a custom `PruningFileLoader` implementing `rustc_span::source_map::FileLoader` to `rustc_interface::Config`:
- Serves dirty/unsaved editor buffers directly from `whizzlerd-v2`'s in-memory overlay map (avoiding disk writes for speculative checks).
- Maintains a content-hash index (`BLAKE3`) of watched workspace source files; unchanged files return cached metadata/buffers without repeated `read()` syscalls while preserving exact `SourceMap` spans and byte offsets.
- Computes the exact set of modified `SourceFile` spans (`DirtySpanSet`) handed directly to `delta_compile`.

### 7.4 Fail-Closed Body-Only `delta_compile`

`delta_compile` accelerates inner-loop edit-run cycles by recompiling and binary-patching ONLY modified function bodies without relinking the full executable.

#### Strict Preconditions (Fail-Closed Gate)
Before taking the delta path, `delta_compile` computes a structural fingerprint comparing the current crate HIR/MIR against the baseline snapshot recorded on the last full link:
1. **Body-Only Diff**: Modified spans lie strictly inside function, method, or closure bodies. Any edit to `struct`/`enum`/`union` definitions, `trait` items, `impl` headers, function signatures, generic parameters, `const`/`static` items, `macro_rules!`, `use` imports, attributes (`#[repr]`, `#[inline]`, `#[no_mangle]`, `#[target_feature]`), or module structure **immediately fails closed**.
2. **No Monomorphization Set Expansion**: The set of instantiated `MonoItem`s referenced by dirty functions MUST NOT introduce new uncompiled monomorphizations or new external symbols absent from the baseline binary (unless resolved purely against existing exported symbols in the baseline symbol table).
3. **Inline Visibility Guard**: If a dirty function was previously inlined into any clean caller (`baseline_inline_dependents(fn)` is non-empty), either all dependent callers are added to the dirty set (if local and bounded `<= 32` functions) OR `delta_compile` fails closed to normal incremental compilation.

Every fail-closed exit returns a structured `DeltaFallbackReason` (`SignatureChanged`, `LayoutChanged`, `NewMonoItem`, `InlineFanoutExceeded`, `SymbolNotPatchable`, `UnwindTableOverflow`) and transparently invokes standard incremental compilation + link.

#### Delta Execution & `wz-patcher` Symbol-Presence Verification
1. Lower ONLY the dirty `MonoItem::Fn` bodies to a minimal `wz_ir::Module`.
2. Run `wz-opt` (using baseline `wz_target::OptLevel`) + backend codegen (`wz-arm64` / `wz-x86_64`) to produce a `wz_patcher::JitPatchBundle` (or standalone delta object via `wz-obj`) containing dirty function machine code, relocations, literal pools, and unwind records.
3. Open `base = wz_patcher::BaseBinarySymbols::open(&baseline_binary)` and invoke `wz_patcher::verify_patchable_symbols` / `wz_patcher::verify_patchable_bundle` (see [01-outer-crates.md](01-outer-crates.md) §2.3):
   - Verifies the baseline binary has a prepared slack segment with sufficient remaining capacity.
   - Verifies every dirty function symbol exists in `base` (`report.missing.is_empty()`) with a patch-compatible prologue (`>= 4B` branchable slot on ARM64; `>= 5B` or `>= 14B` wide-detour prologue on x86-64; `report.unpatchable.is_empty()`).
   - Verifies every external symbol referenced by the delta bundle's relocations is resolvable in `base` (`report.unresolved_externs.is_empty()`).
   - Verifies unwind table updates fit within target runtime patch constraints.
4. If `!report.is_patchable()` -> fail closed cleanly (`DeltaFallbackReason::SymbolNotPatchable` or `DeltaFallbackReason::UnwindTableOverflow`) to standard incremental compilation + link. If `report.is_patchable()` -> apply/return the verified binary patch payload.

---

## 8. Acceptance Gates & Verification Plan

| Gate | Requirement | Pass Criterion |
|---|---|---|
| **G1: Sysroot Build** | Build `core`, `alloc`, and `std` `.rlib`s using `librustc_codegen_whizzler_v2.{dylib,so}` (macOS/Linux) / `rustc_codegen_whizzler_v2.dll` (Windows) on `nightly-2026-11-13`. | 100% clean build on `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, `x86_64-apple-darwin`, and `x86_64-pc-windows-msvc` (object/rlib validation). |
| **G2: `rustc` Test Suites** | Run `rustc` `ui`, `codegen-units`, `run-make`, `mir-opt` execution, and `std` unit tests. | Zero miscompiles, zero ABI/unwind failures, zero panics inside `wz-mir`. |
| **G3: Top-500 Crates Zero-Fallback** | Compile & run test suites for the top-500 crates.io corpus with `WHIZZLER_STRICT=1`. | 0% fallback rate, 100% compilation success, parity with upstream `rustc` test results. |
| **G4: SIMD & ABI Torture** | Execute cross-ABI FFI tests (`AppleAapcs64`, `Aapcs64`, `SysV64`, `Win64`: HFA/HVA, `sret`, `byval`, `CastTarget`, variadics) and `core::simd` / `core::arch` suites. | Exact bit-for-bit parity with C reference compiler (`clang`/`cl`) across all calling conventions and non-native SIMD widths. |
| **G5: `WFC6`, `RmetaCache` & `fast_deps`** | Build corpus cold vs warm, mutate upstream crates mid-run, toggle `WHIZZLER_FAST_DEPS=0/1`. | Bit-identical artifacts warm vs cold; 0 stale reads upon file mutation; `WHIZZLER_FAST_DEPS=0` produces identical binaries. |
| **G6: `whizzlerd-v2` & `delta_compile`** | Run scripted edit-compile-run suite covering body-only edits, signature edits, inline-callee edits, and missing-symbol cases. | Body-only edits produce bit-exact runtime behavior via `wz-patcher`; all structural edits fail closed cleanly with expected `DeltaFallbackReason`. |
