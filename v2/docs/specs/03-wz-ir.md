# Whizzler v2 — `wz-ir` Clean-Room SSA IR, Codec, Parser & Reference Interpreter Specification

## 1. Architectural Overview

`wz-ir` is the central compiler intermediate representation of Whizzler v2. It bridges `wz-mir` (Rust MIR lowering), `wz-opt` (optimizations), `wz-regalloc` (register allocation), and the machine backends (`wz-arm64`, `wz-x86_64`). It depends ONLY on `wz-target` and `blake3` (zero `rustc_private`, zero legacy code).

### Core Design Choices
- **Explicit Phi-Node CFG-SSA (NOT Block-Argument SSA)**:
  - Control flow is represented as a standard Control-Flow Graph of basic blocks (`BlockId`).
  - SSA value merges at join points are represented explicitly by `Phi` instructions positioned at the head of each non-entry basic block, storing `(pred_block: BlockId, value: ValueId)` pairs.
- **Layered Optional Region Metadata**:
  - Structural program regions—natural loops (header, latches, nesting depth), cold regions, and structured exception-handling scopes/funclet hierarchies—are represented as optional side metadata (`RegionId` table) layered cleanly on top of the CFG without complicating CFG mutations.
- **Flat Compact Value-Graph Arena**:
  - Every `Function` stores its blocks, instructions, values, operands, stack slots, auxiliary payloads, and regions in contiguous flat `Vec` arenas indexed by dense `u32` newtype IDs.
  - **Zero per-instruction heap allocations**: instructions never own a `Vec`, `Box`, or `String`.

---

## 2. Arena & Memory Layout Invariants

### 2.1 Dense `u32` Newtype Handles

All IR entity IDs are `#[repr(transparent)]` `u32` wrappers (`Copy + Clone + Eq + PartialEq + Ord + PartialOrd + Hash`) with `u32::MAX` reserved as `INVALID`:
- `BlockId(u32)` — basic block within a `Function`
- `InstId(u32)` — instruction within a `Function`
- `ValueId(u32)` — SSA value (instruction result or function parameter) within a `Function`
- `SlotId(u32)` — stack allocation slot within a `Function`
- `FuncId(u32)` — defined or external function within a `Module`
- `DataId(u32)` — static data object / global within a `Module`
- `RegionId(u32)` — optional loop / cold / EH region within a `Function`

### 2.2 Fixed 16-Byte `Inst` Layout (Statically Asserted)

`Inst` MUST have an exact size of **16 bytes** (`<= 16 bytes`), statically verified at compile time:

```rust
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Inst {
    pub op: Opcode,         // u16 (2 bytes): instruction opcode tag
    pub flags: InstFlags,   // u16 (2 bytes): wrapping/overflow, volatile/nontemporal, atomic order, cmp/fastmath flags
    pub result: ValueId,    // u32 (4 bytes): defined SSA value, or ValueId::INVALID for void ops
    pub ops_start: u32,     // u32 (4 bytes): start index into Function::operand_pool (or inline aux index)
    pub ops_len: u16,       // u16 (2 bytes): operand word count in operand_pool (0xFFFF -> length in aux table)
    pub aux: u16,           // u16 (2 bytes): sub-tag / alignment log2 / lane descriptor / index into side aux pool
}

const _: () = assert!(core::mem::size_of::<Inst>() == 16);
```

- All instruction operands (`ValueId`, `BlockId`, `SlotId`, `FuncId`, `DataId` encoded as raw `u32` words) live in the function's contiguous `operand_pool: Vec<u32>`.
- Variable-size or wide descriptors (64/128-bit constants, vector constant bytes, call signatures/ABI attributes, switch case tables, inline-asm templates/constraints, memory alignments > 16-bit, EH clause lists) live in typed side pools (`aux_consts`, `aux_calls`, `aux_switches`, `aux_asm`, `aux_eh`) referenced via `aux` / `ops_start`.
- Intrusive doubly-linked instruction order within each block (`InstLink { prev: InstId, next: InstId, block: BlockId }`) lives in a parallel flat `Vec<InstLink>` so `Inst` stays 16 bytes while supporting O(1) insertion, removal, and splicing during optimizations.

### 2.3 Fixed 8-Byte `ValueMeta` Layout (Statically Asserted)

`ValueMeta` MUST have an exact size of **8 bytes** for L1 cache density (8 records per 64-byte cache line), statically verified at compile time:

```rust
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ValueMeta {
    pub def: u32,           // u32 (4 bytes): defining InstId (or param index when ValueFlags::IS_PARAM is set)
    pub ty: TypeId,         // u16 (2 bytes): compact scalar / ptr / vector type descriptor
    pub flags: ValueFlags,  // u16 (2 bytes): IS_PARAM, IS_DEAD, NON_NULL, NO_UNDEF, ZERO_EXT, SIGN_EXT, CONST
}

const _: () = assert!(core::mem::size_of::<ValueMeta>() == 8);
```

### 2.4 Flat Function & Module Arenas

- **`Block`**: `{ first_inst: InstId, last_inst: InstId, pred_start: u32, pred_len: u16, succ_len: u16, succ_start: u32, region: RegionId, cold: bool }`.
- **`Region`**: `{ id: RegionId, parent: RegionId, kind: RegionKind }` where `RegionKind` is `Loop { header: BlockId, depth: u16 }`, `Cold`, or `EhScope { pad_inst: InstId, is_funclet: bool }`.
- **`Module`**: flat `functions: Vec<Function>`, `extern_funcs: Vec<ExternFunc>`, `data_objects: Vec<DataObject>`, interned symbol string table, and `TargetSpec`.

---

## 3. Type System

Every SSA value carries an exact `TypeId` (compact 16-bit encoding) representing:

| Category | Types | Semantics |
| :--- | :--- | :--- |
| **Void** | `Void` | Zero-value result (for stores, terminators, fences, lifetimes). |
| **Integers** | `I1`, `I8`, `I16`, `I32`, `I64`, `I128` | Exact bit-width two's-complement integers (`I1` represents boolean `0`/`1`). |
| **IEEE-754 Floats** | `F16`, `F32`, `F64`, `F128` | IEEE-754 binary16, binary32, binary64, binary128 floating-point numbers. |
| **Pointer** | `Ptr` | Single opaque pointer type; width matches `TargetSpec::pointer_bits()` (`64` on ARM64/x86-64). |
| **Fixed SIMD Vectors** | `V128(Lane)`, `V256(Lane)`, `V512(Lane)` | Fixed-width vectors parameterized by typed `Lane ∈ { I8, I16, I32, I64, F16, F32, F64 }`. Lane count = `width_bits / lane_bits` (e.g., `V128(I8)` = 16 lanes, `V256(F32)` = 8 lanes, `V512(I64)` = 8 lanes). |

### Stack-Slot Descriptors (`StackSlot`)
```rust
pub struct StackSlot {
    pub size: u32,        // byte size (may be 0 for ZST slots)
    pub align: u32,       // non-zero power-of-two byte alignment
    pub addr_taken: bool, // true if AddrOfSlot escapes beyond direct load/store
}
```
Functions MUST cleanly support **`>= 8,192` stack slots** (dense `SlotId(u32)` with zero artificial 12-bit/13-bit slot-count ceilings).

### 3.1 Signatures & Per-Parameter / Per-Return ABI Attributes

A `Signature` is attached to every defined function, every extern declaration, and every
indirect call site (`CallTarget::Indirect` on `IndirectCall`, `Invoke`, `TailCall`). A direct
call (`CallTarget::Direct(FuncId)`) carries no signature of its own: it uses the callee's
signature verbatim, so definitions and all call sites agree by construction. Backends MUST be
able to apply the target calling convention (AAPCS64, Apple ARM64, x86-64 SysV/Win64) from the
`Signature` alone.

```rust
pub struct Signature {
    pub params: Vec<TypeId>,          // fixed params in ABI order
    pub returns: Vec<TypeId>,         // 0, 1, or 2 (scalar pair) direct return values
    pub calling_conv: CallingConv,
    pub variadic: bool,
    pub param_attrs: Vec<ParamAttrs>, // empty = all plain, else len == params.len()
    pub ret_attrs: Vec<RetAttrs>,     // empty = all plain, else len == returns.len()
}
pub enum AbiExt { None, Zext, Sext }
pub enum ParamKind { Plain, SRet, ByVal { size: u32, align: u32 } }
pub struct ParamAttrs { pub ext: AbiExt, pub kind: ParamKind }
pub struct RetAttrs { pub ext: AbiExt }
```

Semantics:
- **`SRet`** — hidden indirect-return pointer: the callee writes its aggregate result through it.
  AAPCS64/Apple ARM64 pass it in `x8` (not `x0`, so the remaining params still start at `x0`);
  x86-64 passes it in the first integer argument register. Every producer MUST mark the hidden
  return pointer, for every calling convention including `Rust` (separately compiled native
  code expects it in `x8`).
- **`ByVal { size, align }`** — aggregate passed by value in the outgoing stack-argument area.
  The IR operand is a `ptr` to the source bytes; the backend copies `size` bytes into the
  argument area at `align` (the caller makes the copy) and the callee's `ptr` parameter
  addresses that copy. Aggregates that the ABI passes as a plain pointer to a caller-owned
  temporary (e.g. AAPCS64 composites > 16 bytes) are `Plain` `ptr` params: the IR producer
  already materialises the temporary, so no backend action is required.
- **`Zext` / `Sext`** — integer extension contract for narrow values. The IR value is always
  exactly its type's width; the attribute fixes the upper bits of the 32-bit register image at
  the call boundary. For a parameter the **caller** extends (Apple ARM64 requires this for
  `i8`/`i16`); for a return value the **callee** extends.

Invariants (enforced by the verifier, `VerifyErrorKind::AbiAttr`):
1. `param_attrs.len() ∈ {0, params.len()}` and `ret_attrs.len() ∈ {0, returns.len()}`; for
   variadic signatures attrs cover only the fixed params.
2. Canonical form: a non-empty attr vector contains at least one non-plain entry (so derived
   `Eq`/`Hash` are semantic and stay cheap). `Signature::with_param_attrs` /
   `with_ret_attrs`, the parser, and producers canonicalise; the decoder stores attrs verbatim
   and leaves this check to the verifier.
3. At most one `SRet` param; it MUST have type `ptr` and be param 0 or 1.
4. `ByVal` params MUST have type `ptr`, `size > 0`, and a non-zero power-of-two `align`.
5. `Zext`/`Sext` are allowed only on `Plain` params and returns of type `i1`, `i8`, or `i16`
   (integers narrower than 32 bits).
6. Call sites: an indirect call/invoke/tail call whose callee operand is `global_addr` of a
   function `F` and whose signature has the same params/returns/cc/variadic as `F`'s MUST carry
   identical ABI attributes (`Signature::abi_attrs_eq`).

Textual syntax: attributes follow the type — kind first (`sret` | `byval(SIZE, ALIGN)`), then
extension (`zext` | `sext`). Plain entries print nothing.

```text
extern func @narrow(i8 zext, i16 sext) -> i8 zext [cc=c linkage=external vis=default]
func @big(%v0: ptr sret, %v1: ptr byval(24, 8), %v2: i8 sext [noundef]) -> i16 zext [opt=default cc=c ...] { ... }
  %v9: i16 = indirect_call %v8 sig((ptr sret, i8 zext) -> i16 sext cc=c) (%v5, %v6)
```
(`[zext]` / `[sext]` inside a parameter's `[...]` value-flag list are unrelated `ValueFlags`
hints; the ABI contract is the bare keyword after the type.)

---

## 4. Opcode & Semantics Families

### 4.1 Constants, SSA & Control Flow
- **Constants**: `ConstInt`, `ConstFloat`, `ConstZero`, `ConstUndef`, `ConstVec`.
- **SSA Merge**: `Phi` — pairs of `(BlockId, ValueId)` in operand pool; all incoming values have the exact same type as the `Phi` result.
- **Intra-Procedural Control**:
  - `Jump(target: BlockId)`
  - `Branch(cond: I1, then_bb: BlockId, else_bb: BlockId)`
  - `Switch(scrutinee: Int, default_bb: BlockId, cases: [(u128, BlockId)])` — case keys are distinct and fit in `scrutinee`'s bit width.
- **Calls & Returns**:
  - `Call(callee: FuncId, args...)` — direct call; optional ABI return/arg descriptors (including small multi-register Rust return pairs via `ExtractRet` or companion result values).
  - `IndirectCall(callee_ptr: Ptr, sig, args...)` — indirect call through function pointer.
  - `TailCall(callee | callee_ptr, args...)` — guaranteed tail call terminator (must match caller return contract).
  - `Return(vals...)` — returns zero, one, or ABI-packed return values.
  - `Unreachable` — static UB marker (trap/error in interpreter).
  - `Trap(code: TrapCode)` — deterministic runtime trap (overflow, bounds check, unreachable panic, division by zero).

### 4.2 First-Class Structured Exception Handling (Both Models)

Both Itanium EH (Linux/macOS) and Windows MSVC SEH funclets are first-class IR constructs:

1. **Itanium EH**:
   - `Invoke(callee | callee_ptr, args..., normal_bb: BlockId, unwind_bb: BlockId)`: call terminator branching to `normal_bb` on normal return or `unwind_bb` on thrown exception.
   - `LandingPad(ty, personality: FuncId, clauses, is_cleanup: bool)`: MUST be the first non-`Phi` instruction in an unwind target block; produces the exception selector/pointer pair (e.g., `(Ptr, I32)` / `{exn_ptr, selector}` accessible via result/extract).
   - `Resume(exn_val)`: terminator resuming exception propagation up the call stack.
2. **Windows MSVC SEH Funclets**:
   - `CatchSwitch(parent_pad: Option<ValueId>, handlers: [BlockId], unwind_dest: Option<BlockId>)`: terminator dispatching an exception to one of `handlers` (each beginning with `CatchPad`), or unwinding out to `unwind_dest` / caller; produces a catch-switch token.
   - `CatchPad(switch_token: ValueId, args...)`: entry instruction of a catch funclet; produces an active funclet pad token.
   - `CleanupPad(parent_pad: Option<ValueId>, args...)`: entry instruction of a cleanup funclet; produces an active funclet pad token.
   - `CatchRet(pad_token: ValueId, target_bb: BlockId)`: terminator returning normally from a catch funclet to `target_bb` in the parent scope.
   - `CleanupRet(pad_token: ValueId, unwind_dest: Option<BlockId>)`: terminator finishing a cleanup funclet and continuing unwind to `unwind_dest` or caller.
   - Calls and invokes executing inside a funclet carry an explicit `funclet: Option<ValueId>` token reference so `wz-x86_64` and `wz-obj` emit exact `__CxxFrameHandler3` state transitions.

### 4.3 Arithmetic, Bitwise, Conversions & Float Operations

- **Integer Arithmetic**:
  - Wrapping & poison-checked: `Add`, `Sub`, `Mul` (flags: `Wrap`, `Nsw`, `Nuw`), `Neg`, `SDiv`, `UDiv`, `SRem`, `URem`.
  - Overflow-producing: `AddOverflow`, `SubOverflow`, `MulOverflow` (produce `(result: Int, overflowed: I1)`).
  - Multi-precision carry/borrow: `AddCarry(a, b, carry_in: I1) -> (sum, carry_out: I1)`, `SubBorrow(a, b, borrow_in: I1) -> (diff, borrow_out: I1)`.
- **Bitwise & Bit-Manipulation**:
  - `And`, `Or`, `Xor`, `Not`, `Shl`, `LShr`, `AShr`, `Rotl`, `Rotr`.
  - `Clz`, `Ctz`, `Popcnt`, `Bswap`, `BitRev`.
- **Comparisons, Selection & Conversions**:
  - `ICmp(pred: Eq|Ne|Slt|Sle|Sgt|Sge|Ult|Ule|Ugt|Uge, a, b) -> I1` (or lane mask vector when operands are vectors).
  - `Select(cond: I1, true_val, false_val)`.
  - `Trunc`, `ZExt`, `SExt`, `PtrToInt`, `IntToPtr`, `Bitcast`.
- **IEEE-754 Floating-Point**:
  - `FAdd`, `FSub`, `FMul`, `FDiv`, `FRem`, `FNeg`, `FAbs`, `FSqrt`, `FMin`, `FMax`, `FCeil`, `FFloor`, `FTrunc`, `FRound`, `FCopySign`.
  - `Fma(a, b, c)`: exact single-rounding fused multiply-add `(a * b) + c`.
  - `FCmp(pred, a, b) -> I1` supporting complete IEEE-754 **ordered** (`Oeq`, `One`, `Olt`, `Ole`, `Ogt`, `Oge`, `Ord`) and **unordered** (`Ueq`, `Une`, `Ult`, `Ule`, `Ugt`, `Uge`, `Uno`) predicates.
  - Float conversions: `FPTrunc`, `FPExt`, `SIToFP`, `UIToFP`, `FPToSI`, `FPToUI`, `FPToSISat`, `FPToUISat`.

### 4.4 Memory, Stack Lifetimes & Atomics

- **Addressing**:
  - `AddrOfSlot(SlotId) -> Ptr`
  - `AddrOfGlobal(DataId | FuncId) -> Ptr`
  - `PtrOffset(base: Ptr, byte_offset: I32|I64) -> Ptr`
- **Typed Loads & Stores**:
  - `Load(ptr: Ptr, ty, align: u32, flags: { volatile, nontemporal }) -> ty`
  - `Store(ptr: Ptr, val, align: u32, flags: { volatile, nontemporal })`
- **Bulk Memory**:
  - `Memcpy(dst: Ptr, src: Ptr, len: I64, align: u32, volatile: bool)` (non-overlapping)
  - `Memmove(dst: Ptr, src: Ptr, len: I64, align: u32, volatile: bool)` (overlap-safe)
  - `Memset(dst: Ptr, byte: I8, len: I64, align: u32, volatile: bool)`
- **Stack Slot Lifetimes**:
  - `LifetimeStart(SlotId)` — marks stack slot live (contents become uninitialized).
  - `LifetimeEnd(SlotId)` — marks stack slot dead (subsequent reads/writes before another `LifetimeStart` are UB/caught by interpreter; enables register/stack-slot coloring across `>= 8,192` slots).
- **Atomics**:
  - Memory orderings (`AtomicOrder`): `Relaxed`, `Acquire`, `Release`, `AcqRel`, `SeqCst` (full C++11 / Rust memory model).
  - `AtomicLoad(ptr, ty, align, order) -> ty` (`order ∈ {Relaxed, Acquire, SeqCst}`)
  - `AtomicStore(ptr, val, align, order)` (`order ∈ {Relaxed, Release, SeqCst}`)
  - `AtomicRmw(op: Xchg|Add|Sub|And|Nand|Or|Xor|Max|Min|UMax|UMin, ptr, val, align, order) -> old_val`
  - `AtomicCmpXchg(ptr, expected, desired, align, success_order, failure_order, weak: bool) -> (old_val, succeeded: I1)` (`failure_order` cannot be `Release` or `AcqRel` and cannot exceed `success_order`).
  - `Fence(order, single_thread: bool)` (`order ∈ {Acquire, Release, AcqRel, SeqCst}`).

### 4.5 Native Wide SIMD (`V128`, `V256`, `V512`)

Elementwise integer/bitwise/float arithmetic and comparisons operate directly on matching `V128`/`V256`/`V512` types (vector `ICmp`/`FCmp` yield same-width integer mask vectors with all-ones or all-zeros per lane). Dedicated vector opcodes:
- **Lane Construction & Access**: `VecSplat(scalar) -> Vec`, `VecExtractLane(vec, lane: u8) -> scalar`, `VecInsertLane(vec, lane: u8, scalar) -> Vec`.
- **Shuffles & Swizzles**:
  - `VecShuffle(a: Vec, b: Vec, mask: [u8; N]) -> Vec`: compile-time constant lane indices in `0..2*N` (selecting from `a` for `< N` and `b` for `>= N`).
  - `VecSwizzle(table: Vec, indices: Vec) -> Vec`: runtime index lookup into `table` (out-of-range lane index yields `0`).
- **Horizontal Reductions**:
  - `VecReduceAdd(vec) -> scalar`
  - `VecReduceMin(vec) -> scalar` (signed/unsigned/float per lane type & flag)
  - `VecReduceMax(vec) -> scalar`
  - `VecReduceOr(vec) -> scalar`
  - `VecReduceAnd(vec) -> scalar`
  - `VecPopcnt(vec) -> vec` (per-lane population count; composable with `VecReduceAdd` for full vector popcount).
- **Saturating Arithmetic**:
  - `VecAddSatS`, `VecAddSatU`, `VecSubSatS`, `VecSubSatU`.
- **Dot Product**:
  - `VecSDot(acc: V*(I32), a: V*(I8), b: V*(I8)) -> V*(I32)` (and two-operand zero-acc form): computes 4-lane signed `i8*i8` dot products accumulated into `i32` lanes.
  - `VecUDot(acc: V*(I32), a: V*(I8), b: V*(I8)) -> V*(I32)`: unsigned `u8*u8` widening dot products into `i32` lanes.
- **Masking & Predicated Memory**:
  - `VecMovemask(vec) -> I16|I32|I64`: extracts the MSB of each lane into a scalar bitmask.
  - `VecSelect(mask: Vec, true_vec: Vec, false_vec: Vec) -> Vec`: bitwise/lane-wise selection (`(mask & true_vec) | (!mask & false_vec)` or MSB-lane select per flag).
  - `VecMaskedLoad(ptr: Ptr, mask: Vec, passthru: Vec, align: u32) -> Vec`: loads only active lanes (never faults on inactive lanes), substituting `passthru` for inactive lanes.
  - `VecMaskedStore(ptr: Ptr, mask: Vec, val: Vec, align: u32)`: writes only active lanes (never writes or faults on inactive lanes).

### 4.6 Inline Assembly (`InlineAsm`)

`InlineAsm` references an `AsmData` auxiliary record:
- `template: String` (assembly template string with operand placeholders)
- `operands: Vec<AsmOperand>` (`In`, `Out`, `InOut`, `LateOut`, `InLateOut`, `Sym(FuncId | DataId)`, `Const(i128)` with register class or explicit register constraint)
- `clobbers: Vec<String>` (explicitly clobbered physical registers or ABI clobber sets)
- `options: AsmOptions` (`pure`, `nomem`, `readonly`, `preserves_flags`, `noreturn`, `nostack`, `att_syntax`, `may_unwind`)

---

## 5. Per-Function Optimization & ABI Metadata (`FunctionMeta`)

`wz-ir` does NOT redefine target ABI, optimization-level, or CPU-feature enums locally; it re-exports the single authoritative definitions from `wz-target`:

```rust
pub use wz_target::{Arm64Features, CallingConv, CpuFeatures, OptLevel, X86_64Features};

pub struct FunctionMeta {
    pub opt_level: OptLevel,
    pub calling_conv: CallingConv,
    pub target_features: CpuFeatures,
    pub cold: bool,
    pub inline_hint: bool,
    pub no_inline: bool,
    pub always_inline: bool,
    pub personality: Option<FuncId>,
}
```

Authoritative `wz-target` contracts used across `wz-ir`, `wz-opt`, `wz-mir`, `wz-arm64`, and `wz-x86_64`:
- **`wz_target::OptLevel`**: `{ None, Less, Default, Aggressive, Size, MinSize }`.
- **`wz_target::CallingConv`** (12 variants): `{ C, Rust, SysV64, Win64, Aapcs64, AppleAapcs64, Fast, Tail, Cold, PreserveMost, PreserveAll, Naked }`.
- **`wz_target::CpuFeatures`**: `CpuFeatures::AArch64(Arm64Features)` | `CpuFeatures::X86_64(X86_64Features)` providing `is_subset_of(&self, superset: &Self) -> bool`, `union(&self, other: &Self) -> Option<Self>`, and `intersection(&self, other: &Self) -> Option<Self>`:
  - `Arm64Features`: `{ neon, dotprod, lse, fp16, crc, sha2, rcpc }`
  - `X86_64Features`: `{ sse3, ssse3, sse41, sse42, popcnt, bmi1, bmi2, lzcnt, avx, avx2, fma, f16c, avx512f, avx512dq, avx512bw, avx512vl, avx512vbmi, avx512vpopcntdq, xsave_xgetbv }`

`wz-opt`, `wz-regalloc`, `wz-arm64`, `wz-x86_64`, and `wz-obj` MUST respect these per-function attributes (e.g., skipping heavy passes on `OptLevel::None`, emitting cold functions to `.text.unlikely.` / `__TEXT,__text_cold`, and enforcing `CpuFeatures::is_subset_of` for `#[target_feature]` legality and inlining).

---

## 6. Binary Codec (`WZIR` v2)

### 6.1 Wire Format
- **Header**:
  - Bytes `0..8`: exact 8-byte little-endian header prefix `b"WZIR\x02\x00\x00\x00"` (`magic: [u8; 4] = *b"WZIR"`, `major: u16 LE = 2`, `minor: u16 LE = 0`) so all header integers are uniformly little-endian.
  - **Version policy**: the decoder accepts exactly `2.0`. Major 2 added §3.1 ABI attributes to every encoded `Signature` (after the return list: `uleb n` + `n` param attrs, each a `u8` tag `ext | kind << 2` with `ext ∈ {0 none, 1 zext, 2 sext}`, `kind ∈ {0 plain, 1 sret, 2 byval}`, `byval` followed by `uleb size, uleb align`; then `uleb m` + `m` `u8` return ext tags). `1.x` streams are rejected with `CodecError::UnsupportedVersion { major: 1, .. }` instead of being decoded as attribute-free: a v1 producer could not express `sret`/`byval`/`zext`/`sext`, so treating its signatures as plain would silently miscompile (e.g. sret in `x0` instead of `x8`). Cached v1 artifacts are therefore rebuilt.
  - Little-endian fixed header fields: module flags (`u32`), section directory count (`u32`), uncompressed payload size (`u64`).
- **Framing & Sections**:
  - Indexed sections: String Table, Target Spec, Data Objects, Extern Functions, Function Index Table (storing per-function byte offsets and lengths for random-access/parallel decoding), and Function Bodies.
  - Dense integer streams (operand pools, IDs, line deltas) use unsigned/signed LEB128 varints; fixed headers and raw float/vector constants use little-endian fixed widths.
- **Integrity Trailer**:
  - Final **32 bytes**: BLAKE3 digest over bytes `0..len-32` (optionally preceded by a 4-byte CRC32 fast-check in the header/section directory).

### 6.2 Hardened Decoder Contract
- MUST NEVER panic (`unwrap`, slice-index out of bounds, arithmetic overflow) on arbitrary fuzz/malformed byte inputs.
- MUST verify magic, version, BLAKE3 integrity trailer, remaining byte bounds before every allocation (preventing OOM bombs from forged length prefixes), and valid enum/ID ranges for every decoded `Opcode`, `TypeId`, `BlockId`, `InstId`, `ValueId`, `SlotId`, `FuncId`, `DataId`, and `RegionId`.
- **Lossless Round-Trip Invariant**: for every valid `Module`, `decode(&encode(&module)) == Ok(module)`.

---

## 7. Textual IR Syntax & Recursive-Descent Parser

### 7.1 Human-Readable Textual Grammar
`wz-ir` defines an unambiguous, canonical textual representation:

```text
target = "aarch64-apple-darwin"

data @msg align 1 rodata = [72, 101, 108, 108, 111]
extern func @puts(ptr) -> i32 [cc=c]

func @sum_loop(%v0: i64) -> i64 [opt=default cc=rust cold=false inline_hint=false no_inline=false] {
  slot %s0: size 8, align 8
  region r0: loop(header=bb1, depth=1)

bb0:
  %v1: i64 = const.i64 0
  %c1: i64 = const.i64 1
  jmp bb1

bb1 [region=r0]:
  %v2: i64 = phi [bb0: %v1], [bb1: %v4]
  %v3: i64 = phi [bb0: %v0], [bb1: %v5]
  %v4: i64 = add.wrap %v2, %v3
  %v5: i64 = sub.wrap %v3, %c1
  %v6: i1 = icmp.sgt %v5, %v1
  br %v6, bb1, bb2

bb2:
  ret %v4
}
```

### 7.2 Parser & Round-Trip Invariant
- Implemented as a clean, hand-written **recursive-descent parser** returning precise `ParseError { line: usize, col: usize, message: String }` diagnostics.
- Function attribute lists parse all 6 `wz_target::OptLevel` variants (`none`, `less`, `default`, `aggressive`, `size`, `min_size`), all 12 `wz_target::CallingConv` variants (`c`, `rust`, `sysv64`, `win64`, `aapcs64`, `apple_aapcs64`, `fast`, `tail`, `cold`, `preserve_most`, `preserve_all`, `naked`), and architecture-typed `wz_target::CpuFeatures` flags.
- **Lossless Round-Trip Invariant**: for every valid `Module`, `parse(&print(&module)) == Ok(module)` (preserving types, opcodes, flags, metadata, stack slots, regions, EH pads, constants, and canonical structure verbatim).

---

## 8. Complete SSA Verifier (`verify_module` / `verify_function`)

Every IR producer, parser, decoder, and optimization pass is checked by `verify_module(&module) -> Result<(), Vec<VerifyError>>`. The verifier collects structured diagnostics without panicking and enforces:

1. **Entry Block Rules**:
   - Every defined function has at least one block (`bb0`).
   - Entry block `bb0` contains **zero `Phi` instructions** and has **zero incoming CFG edges**.
2. **Phi Ordering & CFG Consistency**:
   - Every `Phi` instruction appears strictly before the first non-`Phi` instruction of its block.
   - Each `Phi`'s incoming predecessor block set equals the **exact** CFG predecessor set of its containing block (no missing predecessors, no duplicates, no non-predecessors).
   - Every incoming value matches the `Phi`'s result `TypeId`.
3. **Terminator & CFG Discipline**:
   - Every block contains at least one instruction, ends with a terminator instruction, and contains no terminator prior to its last instruction.
   - All target `BlockId`s in `Jump`, `Branch`, `Switch`, `Invoke`, `CatchSwitch`, `CatchRet`, `CleanupRet` are in bounds, and `Switch` case keys are unique.
4. **Strict SSA Dominance**:
   - Builds the exact CFG dominator tree from `bb0`.
   - Every `ValueId` is defined exactly once (either as a function parameter or by a single instruction).
   - In every reachable block, every non-`Phi` operand use is **strictly dominated** by its defining instruction (or parameter).
   - For every `Phi` incoming pair `(pred_bb, val)` where `pred_bb` is reachable, `val`'s definition dominates the terminator of `pred_bb`.
5. **Exact Type & Flag Rules**:
   - Operand counts, operand types, result types, comparison predicates, atomic ordering rules, power-of-two alignments, vector lane compatibility, and `VecShuffle` mask bounds (`< 2 * lanes`) are strictly validated for every opcode.
6. **Structured EH Pad Nesting**:
   - **Itanium**: `LandingPad` appears only as the first non-`Phi` instruction of a block targeted exclusively by `Invoke` unwind edges.
   - **MSVC SEH**: `CatchPad` blocks are targeted exclusively by `CatchSwitch`; `CleanupPad` blocks are targeted exclusively by unwind edges; parent pad token references form a strict tree with no cycles; `CatchRet`/`CleanupRet` tokens match the active enclosing funclet pad; control cannot jump directly into or out of a funclet bypassing `CatchSwitch`/`CatchRet`/`CleanupRet`.
7. **Bounds & Table Integrity**:
   - Every `SlotId`, `FuncId`, `DataId`, and `RegionId` lies strictly within table bounds; `LifetimeStart`/`LifetimeEnd` reference valid slots; `Region` headers and parent links are valid and acyclic.
8. **Signature ABI Attributes** (`VerifyErrorKind::AbiAttr`):
   - Every function, extern, and indirect call-site signature satisfies the §3.1 invariants (attr vector lengths, canonical form, single `ptr` `sret` at param 0/1, `ptr` `byval` with non-zero size and power-of-two align, `zext`/`sext` only on plain `i1`/`i8`/`i16`).
   - An indirect call site whose callee is a statically known `global_addr` function with the same signature shape MUST match that function's attributes exactly. Direct calls use the callee's signature and cannot mismatch.

---

## 9. Reference Interpreter & Structure-Aware Differential Fuzzer

### 9.1 Deterministic Small-Step Reference Interpreter

`wz-ir` ships a standalone, deterministic reference interpreter executing any verified `wz-ir` `Module`:

- **Bounded Execution**:
  - Enforces a caller-supplied `step_fuel: u64` instruction budget and `max_call_depth: usize`. Exceeding either returns `Err(InterpError::OutOfFuel)` or `Err(InterpError::StackOverflow)` cleanly.
- **Shadow Memory Model**:
  - Tracks every allocation (stack slot, static data object, external buffer) with unique `AllocId`, byte range `[0, size)`, mutability (`rodata` vs writable), liveness state (`Live` vs `Dead`, flipped on `LifetimeStart`, `LifetimeEnd`, and function return), and per-byte initialization bitmap (`Init` vs `Uninit`).
  - Immediately traps with structured diagnostics on:
    - **OOB**: any load/store/bulk-mem/atomic/masked-active-lane access outside `[0, size)`.
    - **UAF**: any access to a dead stack frame or a slot after `LifetimeEnd` / before `LifetimeStart`.
    - **Uninit**: reading any uninitialized byte (except raw byte-copying in `Memcpy`/`Memmove` which propagates `Uninit` tags per byte).
    - **Mutability / Alignment**: writing to immutable `rodata` or violating explicit alignment requirements.
- **Exact Operational Semantics**:
  - Exact two's-complement arithmetic across `I1..I128`, carry/borrow, shifts, rotates, bit-counting.
  - Exact IEEE-754 float arithmetic (`F16`..`F128`), ordered/unordered `FCmp`, single-rounding `Fma`, and saturating float-to-int conversions.
  - Exact SIMD semantics for `V128`/`V256`/`V512` (splat, extract/insert, constant shuffle, runtime swizzle with OOB-zeroing, reductions, saturating ops, `SDot`/`UDot`, movemask, masked load/store with inactive-lane fault suppression).
  - Exact single-threaded/sequential atomic semantics (`AtomicLoad`, `AtomicStore`, `AtomicRmw`, `AtomicCmpXchg`, `Fence`).
  - Exact Itanium (`Invoke`/`LandingPad`/`Resume`) and Windows MSVC SEH (`CatchSwitch`/`CatchPad`/`CleanupPad`/`CatchRet`/`CleanupRet`) stack unwinding.
  - Deterministic observable output: returns `InterpOutcome { return_values, steps_executed, memory_digest: [u8; 32], unwind_or_trap }`.
- **ABI attributes**: `sret`/`byval` are pointer-passing conventions and do not change IR semantics (the interpreter passes the `ptr` operand). Integers are held at exactly their IR width, so `zext`/`sext` are unobservable for IR-to-IR calls (no IR operation can read bits above a value's width) and host extern handlers receive arguments at exact IR width. At the host-extern boundary a handler MAY return the 32-bit register image of a narrow `zext`/`sext` return; the interpreter checks the upper bits against the declared extension, narrows the value, and reports `InterpError::InvalidRuntimeState` on a violation.

### 9.2 Structure-Aware Random Valid-IR Generator & Differential Fuzzer

- **Generator**: seeded deterministic PRNG (`u64` seed) that synthesizes random valid `wz-ir` modules by construction:
  - Generates reducible and irreducible CFGs with bounded loop counters (ensuring high termination rates under fuel).
  - Tracks live dominating SSA values by `TypeId` to construct type-correct expressions, valid `Phi` nodes, stack slots with `LifetimeStart`/`LifetimeEnd`, wide SIMD operations, and optional EH paths.
  - Emits an `abi_helper` with randomly chosen `zext`/`sext` param/return attrs (plus `sret` and `byval(16, 8)` params when memory is enabled), called directly or through `global_addr` + `indirect_call`; attr choices use an independent PRNG stream so pre-existing seeds keep their shape.
  - Invariant: **100% of generated modules MUST pass `verify_module`**.
- **Differential Verification Oracles**:
  1. **Codec & Text Parser Oracle**: `decode(encode(M)) == Ok(M)` and `parse(print(M)) == Ok(M)`.
  2. **Optimization Pass Oracle**: for every pass `P` in `wz-opt`, `verify_module(P(M)) == Ok(())` and `interpret(M, args) == interpret(P(M), args)` (whenever `M` executes without UB/fuel exhaustion).
  3. **Native Backend Oracle**: compiles `opt(M)` through `wz-arm64` / `wz-x86_64` + `wz-obj`, links and runs natively, and asserts exact return-value & memory-output equality against `interpret(M, args)`.
- **Test Case Shrinking**: deterministic reducer removes unused blocks, simplifies constants, and trims instructions while preserving verifier validity and failure reproduction so every discovered bug reduces to a minimal `.wzir` regression test.
