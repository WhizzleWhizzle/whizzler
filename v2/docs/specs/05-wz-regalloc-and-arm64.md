# Specification 05: `wz-regalloc` & `wz-arm64` — SSA Register Allocator & Apple Silicon Vertical Slice

**Status**: Authoritative Architecture & Behavioral Specification (Clean-Room v2)  
**Crates**: `wz-regalloc`, `wz-arm64`  
**Standards Basis**: ARM Architecture Reference Manual (ARMv8-A), AAPCS64, Apple Silicon Darwin ABI, Ion/Backtracking SSA Register Allocation Literature  
**Upstream Contracts**: `wz-regalloc` -> `wz-target`, `wz-ir`; `wz-arm64` -> `wz-target`, `wz-ir`, `wz-regalloc`, `wz-obj`, `wz-patcher`

---

## Part I: `wz-regalloc` — Graph-Coloring / Ion-Style SSA Register Allocator

`wz-regalloc` is a target-independent SSA register allocator shared by `wz-arm64` and `wz-x86_64`. It delivers near-zero-overhead compile time on small leaf functions via a zero-heap fast path while achieving high-quality code generation, minimal stack frame sizes, and formal post-allocation soundness verification on complex functions.

---

### 1. Target-Independent Machine IR Contract

Targets communicate with `wz-regalloc` exclusively through a clean trait & plain-data contract (`MachineFunc`, `MachineEnv`, `AllocOutput`).

#### 1.1 Registers & Classes

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VReg(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PReg(pub u8); // Target-defined compact physical register ID (0..=127)

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RegClass {
    Gpr64     = 0, // 64-bit integer GPR (sub-widths w0/eax share the 64-bit register)
    Vec128    = 1, // 128-bit SIMD/FP (ARM64 v0..v31; x86-64 xmm0..xmm31)
    Vec256    = 2, // 256-bit SIMD (x86-64 ymm0..ymm31)
    Vec512    = 3, // 512-bit SIMD (x86-64 zmm0..zmm31)
    Predicate = 4, // Opmask / predicate register (x86-64 k0..k7; future SVE p0..p15)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpillSlot(pub u32);
```

#### 1.2 Target Environment (`MachineEnv`)

Each backend supplies a static `MachineEnv` defining:
- **Allocatable Register Pools**: Per `RegClass`, ordered lists of `preferred_caller_saved: &[PReg]` and `non_preferred_callee_saved: &[PReg]` (callee-saved registers incur a one-time prologue/epilogue save cost if newly dirtied).
- **Reserved & Scratch Registers**: Unallocatable registers (e.g., `sp`, `x18`, `x29`, `rsp`) plus per-class optional scratch register(s) (e.g., ARM64 `x16`/`x17`, `v31` if reserved or opportunistic free-reg probing) for parallel-move cycle breaking and reload materialization.
- **Physical Register Aliasing Table (`alias_mask(PReg) -> PRegSet`)**: Explicitly encodes sub/super-register overlap. On `wz-x86_64`, `xmmN`, `ymmN`, and `zmmN` occupy the same underlying vector bank `N`, so allocating `ymm3` marks `xmm3`, `ymm3`, and `zmm3` interfered simultaneously. On `wz-arm64`, `Gpr64` and `Vec128` are disjoint.
- **Spill Size & Alignment**: Per `RegClass` (`Gpr64`: 8B/8B, `Vec128`: 16B/16B, `Vec256`: 32B/32B, `Vec512`: 64B/64B, `Predicate`: 8B/8B).

#### 1.3 Operand Constraints & Program Points

Every machine instruction `i` occupies two consecutive integer program points:
- **`UsePt(i) = 2 * i`**: Normal inputs are read; `EarlyClobber` outputs begin interfering here.
- **`DefPt(i) = 2 * i + 1`**: Normal outputs are defined; `CallClobberSet` kills live registers here.

Operands are declared via `OperandConstraint`:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Constraint {
    /// Any allocatable PReg in the VReg's RegClass.
    AnyReg,
    /// Must be assigned this exact physical register.
    Fixed(PReg),
    /// Output operand MUST receive the identical PReg as input operand `idx`.
    Tied(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Use(VReg, Constraint),
    Def(VReg, Constraint),
    /// Def whose live range starts at UsePt(i), forbidding sharing a PReg with
    /// ANY Use operand of instruction `i`.
    EarlyClobber(VReg, Constraint),
    /// Explicit set of physical registers clobbered across instruction `i`
    /// (Calls, InlineAsm with clobber_abi, target-specific implicit kills).
    CallClobberSet(PRegSet),
}
```

#### 1.4 Machine CFG Invariants & Output Table

- **Input Contract**: Basic blocks MUST be ordered in Reverse Post-Order (RPO) with critical edges split (every edge from a multi-successor block to a multi-predecessor block passes through a split block so edge moves have an unambiguous insertion point). Every `VReg` is in explicit `Phi`-node CFG-SSA form (single static definition, with explicit `Phi` nodes at block heads lowered into parallel edge copies) and carries an optional `RematKind` (`None`, `ConstInt(u64)`, `ConstF32(u32)`, `ConstF64(u64)`, `StackSlotAddr(u32)`, `GlobalAddr(u32)`).
- **Output Contract (`AllocOutput`)**:
  - Concrete `PReg` assignment for every instruction operand.
  - Inserted `Edit` stream (`Move { from, to }`, `Spill { src, slot }`, `Reload { slot, dst }`, `Remat { kind, dst }`) keyed by `(InstPoint, Order)`.
  - Explicit **`SpillSlotTable`**: `Vec<SpillSlotDesc { offset: i32, size: u32, align: u32, class: RegClass }>` and total spill frame size + max spill alignment.
  - Exact `clobbered_callee_saved: PRegSet` used by prologue/epilogue and shrink-wrapping.

---

### 2. Fast Path: Zero-Heap Leaf Allocator

Small leaf functions represent a large fraction of compiled Rust functions (getters, iterators, trait wrappers, arithmetic helpers). `wz-regalloc` intercepts eligible functions with a dedicated single-pass stack-only allocator performing **zero heap allocations**.

#### 2.1 Eligibility Predicate

The fast path runs if and only if ALL four conditions hold:
1. `blocks.len() == 1` (single basic block, no phis or CFG merges).
2. `call_count == 0` and zero `CallClobberSet` operands exceeding class capacity.
3. No conflicting `Fixed(PReg)` constraints that exceed available physical registers in any class.
4. `vreg_count <= 64`.

#### 2.2 Zero-Heap Algorithm

All working structures live strictly on the Rust call stack:
- `last_use: [u16; 64]` — index of last instruction reading each `VReg`.
- `live_mask: u64` — bitset of currently live `VReg`s.
- `vreg_to_preg: [u8; 64]` — assigned `PReg` (or `UNASSIGNED`).
- `free_pregs: [u64; 5]` — bitmask of currently free caller-saved `PReg`s per `RegClass`.
- `fixed_hint: [u8; 64]` — preferred `PReg` propagated backward from future `Fixed(p)` or return operands.

**Execution**:
1. **Backward scan (`i = n - 1 ..= 0`)**: Record `last_use[v]`, propagate `Fixed(p)` hints backward through `Tied` chains and moves.
2. **Forward scan (`i = 0 .. n`)**:
   - Release registers of `Use` operands whose `last_use[v] == i` (ONLY for non-`EarlyClobber` defs; `EarlyClobber` defs allocate BEFORE releasing `Use` operands!).
   - Honor `Tied(k)` by reusing operand `k`'s `PReg` if `last_use[use_k] == i` (otherwise emit a register move before `i` into a fresh `PReg`).
   - Honor `Fixed(p)`: if `p` is occupied by a live `VReg w`, evict `w` into any free caller-saved register via a `Move` edit.
   - Allocate normal `Def`s from `preferred_caller_saved` (checking `fixed_hint[v]` first so values land directly in return registers `x0`/`rax`/`v0`/`xmm0` with zero trailing moves!).
3. **Fallback Guard**: If register pressure exhausts caller-saved + callee-saved registers (a spill is required) or a complex fixed-constraint conflict arises, abort cleanly in O(1) and hand off to the Full Allocator (§3).

---

### 3. Full Allocator: Graph-Coloring / Ion-Style SSA Allocator

For general multi-block functions, functions with calls, or `> 64` vregs, `wz-regalloc` executes a backtracking, priority-ordered Ion-style SSA register allocator with graph-coloring coalescing, eviction, live-range splitting, rematerialization, parallel-move resolution, and dual-hole spill packing.

#### 3.1 Step 1: Liveness & Loop-Weighted Live Ranges

1. **Block-Level Liveness**: Compute `live_in[b]` and `live_out[b]` over RPO blocks via backward bitset dataflow until fixed point (`O(B * V / 64)` bit-vector ops).
2. **Interval Construction**: For each `VReg`, construct a sorted, disjoint sequence of half-open intervals `LiveRange = Vec<Range { from: InstPoint, to: InstPoint }>`:
   - Normal def at instruction `i` starts at `DefPt(i)`; `EarlyClobber` def starts at `UsePt(i)`.
   - Last use at instruction `j` ends at `UsePt(j) + 1` (or `DefPt(j)` if tied/reused).
   - Live-through blocks add `[block_start(b), block_end(b))` and merge adjacent contiguous ranges.
3. **Call Clobbers**: Every `CallClobberSet(mask)` at instruction `i` reserves fixed-occupancy intervals `[DefPt(i), DefPt(i) + 1)` on every `PReg ∈ mask`.
4. **Loop-Depth-Weighted Spill Costs**:
   - Each use/def occurrence `u` in block `b` with loop nesting depth `d = loop_depth[b]` has weight:
     `w(u) = 10^min(d, 6) * op_factor(u)`
     where `op_factor = 1.0` for standard register operands and `1.5` for `Fixed` operands.
   - Bundle spill weight:
     `spill_weight(B) = (sum_{u ∈ B} w(u) * remat_factor(B)) / max(1, total_len(B))`
     where `remat_factor = 0.25` for rematerializable bundles (preferring cheap rematerialization over spilling non-rematerializable values) and `1.0` otherwise.
   - **Minimal-Range Infinite Weight**: Any unsplit single-instruction bundle (e.g., an immediate reload directly feeding one instruction, `len <= 2`) receives `spill_weight = +INF` (non-evictable), guaranteeing strict termination.

#### 3.2 Step 2: Move & Phi Coalescing (`LiveBundle` Formation)

- Initialize one `LiveBundle` per `VReg`.
- Collect coalescing candidates ordered by descending edge/block frequency (`10^loop_depth`):
  1. `Tied(k)` operand pairs (highest priority — avoids copy before two-address op).
  2. Phi edge moves (`pred_incoming -> phi_def`).
  3. Explicit register-to-register `Copy` instructions.
- Merge bundles `B1` and `B2` iff:
  - Same `RegClass`;
  - Their interval sets are strictly disjoint (zero overlap at any `InstPoint`);
  - Their `Fixed(PReg)` requirements do not conflict;
  - Merging does not violate an `EarlyClobber` interference edge.

#### 3.3 Step 3: Priority-Ordered Allocation, Eviction, Splitting & Rematerialization

Maintain a max-heap priority queue `worklist` ordered by `(has_fixed_constraint, total_len, spill_weight)` and per-`PReg` occupancy maps `alloc_map[preg]` (storing disjoint allocated ranges with O(log K) overlap queries).

While `worklist` is non-empty, pop bundle `B`:
1. **Candidate Register Ordering**:
   - Check preferred hint `PReg` (from `Fixed` constraints or adjacent coalesced bundles).
   - If `B` crosses ZERO call points: probe caller-saved `PReg`s first, then already-dirtied callee-saved `PReg`s, then fresh callee-saved `PReg`s.
   - If `B` crosses `>= 1` call points: probe already-dirtied callee-saved `PReg`s first, then fresh callee-saved `PReg`s (avoiding useless call-clobber interference).
2. **Free Allocation**: For each candidate `p` in order, check interference against `alloc_map[q]` for all `q ∈ alias_mask(p)`. If interference-free -> commit `B -> p` and continue.
3. **Conflict Eviction**: If no candidate `p` is free, find the candidate `p*` minimizing `max_conflict_weight(p*)` across all overlapping bundles `C_1, ..., C_k` currently occupying `alias_mask(p*)`:
   - If `max_conflict_weight(p*) < spill_weight(B)` AND none of `C_1..C_k` are fixed-pinned / `+INF` minimal bundles:
     - Evict `C_1..C_k` from `alloc_map`, push them back onto `worklist`, and assign `B -> p*`.
4. **Rematerialization & Live-Range Splitting** (when `B` cannot win eviction):
   - **Split around call sites**: If `B` spans one or more calls where only caller-saved registers are available, split `B` immediately before the first call and after the last call so hot loop segments stay in caller-saved registers while only the cross-call segment spills/remats.
   - **Split around cold blocks / loop boundaries**: If `B` is hot inside a loop and live across a cold/high-pressure region (or vice versa), split at loop preheader/exit points so hot uses stay register-resident while cold segments spill.
   - **Conflict-point split**: Split `B` right before the first conflicting point with a higher-weight bundle, keeping the prefix in a register.
   - Re-enqueue split register fragments onto `worklist`.
5. **Spill / Rematerialize Fallback**: When a fragment cannot profitably split further:
   - If `B.remat_kind.is_some()` and recomputation cost `<` memory reload cost: emit `Remat` into minimal single-instruction bundles right before each register use (zero spill slot consumed!).
   - Otherwise: attach `B` to a `SpillGroup` (all fragments originating from the same SSA `VReg` share ONE spill slot!) and create minimal single-instruction reload/store bundles (weight `+INF`) around every register-requiring use/def.

**Termination Proof**:
- Every eviction strictly increases the minimum `spill_weight` occupying the contested `PReg` at the overlap point (and `+INF` minimal bundles can never be evicted).
- Every split strictly decreases total interval length or converts a bundle into spilled/rematerialized state + minimal `+INF` reload/def bundles.
- Therefore, the allocator terminates in bounded polynomial steps on every valid SSA CFG.

#### 3.4 Step 4: Parallel-Move Cycle Breaking

At CFG block edges (for explicit `Phi` resolution and split-bundle transitions) and at multi-fixed-reg sites (calls, returns, `InlineAsm`), `wz-regalloc` resolves simultaneous parallel copies `{(src_1 -> dst_1), ..., (src_m -> dst_m)}`:

1. Remove self-moves (`src == dst`).
2. **Acyclic resolution**: Repeatedly emit any move `(src -> dst)` whose `dst` does not appear as a `src` of any remaining move, removing it from the pending set.
3. **Cycle breaking**: Any remaining pending moves form disjoint directed cycles `r_0 -> r_1 -> ... -> r_{k-1} -> r_0`:
   - **Case A (Scratch Register Available)**: If a free register `tmp` exists in the same `RegClass` (either a target scratch register or any register not live at that program point), emit:
     `tmp <- r_0; r_0 <- r_{k-1}; ...; r_2 <- r_1; r_1 <- tmp`.
   - **Case B (Swap / Emergency Spill Slot)**: If every register in `RegClass` is simultaneously live in the cycle:
     - On x86-64 `Gpr64`: emit hardware `xchg` swaps along the cycle.
     - On ARM64 or SIMD classes: spill `r_0` to a dedicated 1-slot emergency scratch slot (allocated once per function if ever needed), break the cycle, and reload into `r_1`.
4. **Memory-to-Memory Moves**: Lowered via a free/scratch register (`Load(slot_a -> tmp); Store(tmp -> slot_b)`), never requiring two-memory-operand hardware instructions.

#### 3.5 Step 5: Dual-Hole Spill-Slot Bin-Packer

After register assignment, every spilled SSA value (and split group) holds a `SpillBundle` with:
- Exact stack-slot liveness interval `[first_store_pt, last_reload_pt]` (computed over the finalized RPO program points, extended across loop backedges if live across a loop latch!).
- Required `(size, align)` from its `RegClass`.

The **Dual-Hole Bin-Packer** minimizes stack frame size using two cooperating free-hole structures:

1. **Hole Pool 1 — Temporal Reuse Pool (`expired_slots`)**:
   - Process spill bundles in ascending `first_store_pt` order (tie-breaking by `align DESC, size DESC`), maintaining an active min-heap ordered by `last_reload_pt`.
   - Before allocating bundle `S`, pop all active slots whose `last_reload_pt <= S.first_store_pt` into `expired_slots`, indexed by `(size, align)` (and byte range `[off, off + size)`).
   - Search `expired_slots` for an exact `(size, align)` match first, then smallest-fit range `>= S.size` meeting `S.align` (splitting any leftover tail `>= 8B` back into Hole Pool 2!).
2. **Hole Pool 2 — Alignment-Padding Sub-Slot Pool (`padding_holes`)**:
   - Whenever appending a large-aligned spill (e.g., 16B `Vec128`, 32B `Vec256`, or 64B `Vec512`) advances the spill-area bump pointer across an alignment gap `[old_top, aligned_top)`, record the skipped padding bytes `[old_top, aligned_top)` as a permanent free hole in `padding_holes`!
   - Subsequent smaller spills (e.g., 8B `Gpr64` or `Predicate`) preferentially pack into `padding_holes` via best-fit `(size, align)` matching before ever bumping the frame high-water mark!
3. **Coalescing**: Adjacent free temporal/padding ranges are coalesced when non-active so larger slots can later reuse reclaimed contiguous sub-regions.
4. **Output**: Populates `SpillSlotTable` with exact frame-relative offsets and final spill-area byte size rounded to target stack alignment.

---

### 4. Mandatory Post-Allocation Regalloc Verifier

`wz-regalloc` includes a built-in static verifier that MUST run on every allocated function in debug builds, all test suites, and whenever `WZ_VERIFY_REGALLOC=1` or `verify_each=true` is active.

#### Verifier Algorithm & Checked Invariants
The verifier runs an abstract forward dataflow interpretation over the post-allocation physical CFG, tracking `state[loc] -> Option<SsaValId>` for every physical register `PReg` (respecting `alias_mask`) and every byte range of `SpillSlotTable`:

1. **Def-Before-Use Integrity**: At every instruction `i` and `Edit`, every `Use(vreg)` physical location MUST hold the exact expected `SsaValId` (detecting clobbered registers, missing reloads, wrong parallel-move ordering, or uninitialized reads).
2. **Clobber Non-Interference**:
   - At `EarlyClobber(d)` on instruction `i`, `PReg(d)` MUST NOT equal `PReg(u)` (or alias it) for any `Use(u)` on instruction `i`.
   - Across `CallClobberSet(mask)`, all `PReg ∈ mask` (and their aliases) are set to `Undefined`; any subsequent read of a clobbered register before re-definition fails immediately.
3. **Fixed & Tied Constraint Satisfaction**:
   - Every `Fixed(p)` operand MUST have been assigned `p`.
   - Every `Tied(k)` output operand MUST have been assigned the exact same `PReg` as input operand `k`.
4. **Block-Boundary Live-In Consistency**:
   - After applying edge `Edit`s along every CFG edge `pred -> succ`, every `VReg` live-in to `succ` (including resolved `Phi` destinations) MUST reside in the exact `PReg` or `SpillSlot` expected at `succ`'s entry across ALL predecessors of `succ`.
5. **Spill-Slot Non-Interference**:
   - Writing to `SpillSlot(s)` invalidates all byte offsets `[s.offset, s.offset + s.size)`; two distinct live SSA values may NEVER overlap in stack byte offsets simultaneously.

Any failure panics/returns a structured `RegallocVerifyError` dumping the function IR, offending `BlockId`, `InstPoint`, expected vs actual `SsaValId`, and physical location trace.

---

## Part II: `wz-arm64` — Clean-Room AArch64 Backend (Apple Silicon Vertical Slice)

`wz-arm64` lowers `wz-ir` functions to native AArch64 machine code targeting ARMv8-A and Apple M-series extensions, emitting object sections, relocations, and unwind metadata directly to `wz-obj` (and `wz_patcher::JitPatchBundle` payloads with patchable `>= 4B` entry prologues for `delta_compile`) without any external assembler dependency for standard IR code.

---

### 5. Target Profiles, Registers & ISA Feature Matrix

`wz-arm64` reads per-function feature flags from `FunctionMeta::target_features` as `wz_target::CpuFeatures::AArch64(Arm64Features)` (`{ neon, dotprod, lse, fp16, crc, sha2, rcpc }`) and calling conventions from `wz_target::CallingConv`:

| Profile | Triple | Baseline `Arm64Features` | Platform Rules |
|---|---|---|---|
| **Apple Silicon** (Primary Vertical Slice) | `aarch64-apple-darwin` | ARMv8.4-A: `neon`, `dotprod`, `lse`, `fp16`, `crc`, `sha2`, `rcpc` | `CallingConv::AppleAapcs64`, `x18` reserved, Mach-O relocs, Apple Compact Unwind, `___chkstk_darwin`. |
| **Linux ARM64** | `aarch64-unknown-linux-{gnu,musl}` | ARMv8.0-A (`neon`); optional `lse`, `dotprod`, `fp16`, `crc`, `sha2`, `rcpc` via `CpuFeatures::AArch64(Arm64Features)` | `CallingConv::Aapcs64`, ELF64 relocs, `.eh_frame` + LSDA, `tpidr_el0` TLS. |
| **Windows ARM64** | `aarch64-pc-windows-msvc` | ARMv8.0-A (`neon`); optional `lse`, `dotprod`, `fp16`, `crc`, `sha2`, `rcpc` via `CpuFeatures::AArch64(Arm64Features)` | `CallingConv::Aapcs64` (Win64 variant), `x18` TEB reserved, `__chkstk`, `.pdata`/`.xdata`. |

#### Physical Register Assignment (`MachineEnv`)
- **Caller-saved GPRs (`Gpr64`)**: `x0..x15` (`x0..x7` args/returns, `x8` indirect `sret` pointer, `x9..x15` volatile temporaries).
- **Intra-procedural scratch / veneer GPRs**: `x16` (`IP0`), `x17` (`IP1`) — reserved from general allocation for literal/veneer jumps, large frame offsets (`> 4095`), and parallel-move cycle breaking.
- **Platform-reserved**: `x18` (strictly NEVER allocated or touched on `AppleAapcs64` and Windows ARM64; allocatable caller-saved on Linux `Aapcs64`), `sp` (`x31`), `x29` (FP — reserved when non-frameless; kept intact for Darwin frame chains), `x30` (LR).
- **Callee-saved GPRs**: `x19..x28`.
- **SIMD/FP (`Vec128`)**: `v0..v7` (args/returns/caller-saved), `v8..v15` (low 64 bits `d8..d15` callee-saved per AAPCS64; upper 64 bits caller-saved — `wz-regalloc` models `v8..v15` as caller-saved for 128-bit values across calls and callee-saved for `<= 64`-bit scalar FP values, or saves full `q8..q15` only when needed), `v16..v31` (caller-saved; `v31` available or emergency scratch if needed).

---

### 6. Bottom-Up Tree/DAG Instruction Selection

`wz-arm64` lowers each `wz-ir` basic block using a bottom-up tree/DAG pattern matcher. A producer instruction `P` may be folded into a consumer `C` when `P` is in the same block, has single use (or is pure & cheap to fold), and no intervening memory/side-effect/flag barrier separates `P` and `C`.

#### 6.1 Scalar ALU, Immediates & Shifted-Register Operands
- **12-bit Add/Sub Immediates**: Fold `imm ∈ [0, 4095]` or `(imm & 0xFFF) == 0 && (imm >> 12) <= 4095` into `add`/`sub`/`adds`/`subs` (`lsl #12`); fold negated immediates by flipping `add <-> sub`.
- **ARM64 Logical Bitmask Immediates (`N:immr:imms`)**: Implement the exact ARMv8-A bitmask immediate encoder for `and`/`orr`/`eor`/`ands`/`tst` (valid iff the 64-bit/32-bit pattern is a non-zero, non-all-ones repeating element of width `2, 4, 8, 16, 32, 64` containing a single cyclically contiguous run of `1` bits). Constants outside this set materialize via minimal `movz`/`movn` + `movk` sequence (1–4 instructions).
- **Shifted-Register & Extended-Register Folding**:
  - Fold `op(a, shl/lsr/asr(b, #k))` directly into `add/sub/and/orr/eor/bic/orn/eon Rd, Rn, Rm, {LSL|LSR|ASR} #k`.
  - Fold `add/sub(a, zext/sext(b) << #k)` (`k ∈ 0..=4`) into `add/sub Rd, Rn, Wm, {UXTB|UXTH|UXTW|SXTB|SXTH|SXTW} #k`.
  - Fold `and(a, !b)` -> `bic`, `orr(a, !b)` -> `orn`, `eor(a, !b)` -> `eon`.

#### 6.2 Multiply-Accumulate & Wide Arithmetic
- Fold `add(acc, mul(a, b))` -> `madd Rd, Rn, Rm, Ra`.
- Fold `sub(acc, mul(a, b))` -> `msub Rd, Rn, Rm, Ra`.
- Fold `neg(mul(a, b))` -> `mneg Rd, Rn, Rm`.
- Fold `add(acc, mul(sext32(a), sext32(b)))` -> `smaddl` / `umaddl` (and `smull`/`umull`, `smsubl`/`umsubl`).
- 128-bit multiplies and magic-constant divisions lower to `mul` + `umulh`/`smulh`; 128-bit `add`/`sub` lower to `adds`+`adc` / `subs`+`sbc` keeping `NZCV.C` live directly.

#### 6.3 Bitfields & Bit Manipulation
- `(x >> lsb) & ((1 << width) - 1)` -> `ubfx Rd, Rn, #lsb, #width` (and `sbfx` for arithmetic sign-extended extractions).
- `(dst & ~mask) | ((src << lsb) & mask)` -> `bfi Rd, Rn, #lsb, #width` (using `Tied(0)` on `Rd`) or `bfxil`.
- `(hi << (W - k)) | (lo >> k)` -> `extr Rd, Rn, Rm, #k` (and `ror Rd, Rn, #k` when `Rn == Rm`).
- Intrinsics: `ctlz` -> `clz`, `cttz` -> `rbit` + `clz`, `bitreverse` -> `rbit`, `bswap` -> `rev` / `rev32` / `rev16`, `ctpop` -> `fmov d0, xN; cnt v0.8b, v0.8b; addv b0, v0.8b; umov wD, v0.b[0]`.

#### 6.4 Conditional Select & Multi-Condition `ccmp` Fusion
- `select(cmp(a, b), x, y)`:
  - General: `cmp a, b; csel Rd, Rx, Ry, cond`.
  - Special cases avoiding extra constant materializations:
    - `select(cond, x, y + 1)` -> `csinc Rd, Rx, Ry, cond` (and `cset` when `x=1, y=0`, `cinc` when `x=y+1`).
    - `select(cond, x, !y)` -> `csinv Rd, Rx, Ry, cond` (and `csetm` when `x=-1, y=0`).
    - `select(cond, x, -y)` -> `csneg Rd, Rx, Ry, cond` (and `abs(x)` -> `cmp x, #0; cneg Rd, Rx, lt`!).
- **Multi-Condition `ccmp` Fusion**:
  - Matches short-circuit / bitwise-combined comparison trees `(c1 && c2)` or `(c1 || c2)` where `c1` and `c2` are side-effect-free scalar comparisons (`a == b && c < d`, range checks `x >= lo && x <= hi`):
    - For `c1 && c2`: emit `cmp_1; ccmp_2 (nzcv_fail_for_cond2), cond1; b.cond2 / csel.cond2`.
    - For `c1 || c2`: emit `cmp_1; ccmp_2 (nzcv_pass_for_cond2), inv(cond1); b.cond2 / csel.cond2`.
  - Eliminates intermediate branches and branch-predictor pressure across chained comparisons (`<= 4` chained clauses).

#### 6.5 Memory Addressing Modes & Pair Coalescing
- Fold `base + scaled_imm12` (`0..=4095 * access_size`), `base + simm9` (`-256..=255` via `ldur`/`stur`), `base + idx << log2(size)`, and `base + {sxtw|uxtw}(idx) << log2(size)`.
- **Load/Store Pair Coalescing (`ldp`/`stp`)**: Coalesce adjacent non-volatile 64-bit/128-bit loads or stores at `[base, #off]` and `[base, #off + stride]` (within signed 7-bit scaled range `[-64*stride, +63*stride]`) when no aliasing store intervenes.

#### 6.6 Atomics (`LSE` & LL/SC Fallback)
- **Ordering suffixes**: `Relaxed` -> `""`, `Acquire` -> `a`, `Release` -> `l`, `AcqRel`/`SeqCst` -> `al`.
- **When `features.lse` is `true` in `CpuFeatures::AArch64(features)`** (default on Apple Silicon):
  - `AtomicRmw`: `ldadd{,a,l,al}`, `ldclr*` (for `And` with inverted operand), `ldeor*`, `ldset*`, `ldsmax*`/`ldumax*`/`ldsmin*`/`ldumin*`, `swp{,a,l,al}`. (For `Sub`, negate operand and emit `ldadd*`.)
  - `AtomicCmpXchg`: `cas{,a,l,al}` (for 8/16/32/64-bit) and `casp{,a,l,al}` (for 128-bit, pinned to consecutive even/odd register pairs `x2k, x2k+1`!).
- **When `features.lse` is `false` in `CpuFeatures::AArch64(features)`** (baseline ARMv8.0):
  - Lower `AtomicRmw` and `AtomicCmpXchg` into self-contained LL/SC retry loops using `ldxr`/`ldaxr` + ALU + `stxr`/`stlxr` + `cbnz` (and `ldxp`/`ldaxp`/`stxp`/`stlxp` for 128-bit), emitting `clrex` on early compare failure so exclusive monitors are cleanly cleared.
- **Fences & Load/Store**: `Acquire`/`SeqCst` load -> `ldar`; `Release`/`SeqCst` store -> `stlr`; `Fence(Acquire)` -> `dmb ishld`, `Fence(Release|AcqRel|SeqCst)` -> `dmb ish`.

#### 6.7 NEON 128-Bit, DotProd, FP16, CRC & Movemask Combining
- **NEON 128-bit (`features.neon`)**: Direct selection for `vadd`/`vsub`/`vmul`/`vfmla`/`vfmls`/`vand`/`vorr`/`veor`/`vbic`/`vbsl` (select), `cmeq`/`cmgt`/`cmge`/`cmhi`/`cmhs`, `smin`/`smax`/`umin`/`umax`, `cnt`, `addv`/`smaxv`/`umaxv`/`sminv`/`uminv`, `ext`, `tbl` (`vqtbl1q`..`vqtbl4q`), `zip1/2`, `uzp1/2`, `trn1/2`, `shl`/`ushr`/`sshr`, `sqadd`/`uqadd`/`sqsub`/`uqsub`.
- **DotProd (`features.dotprod`)**: Pattern-match 4×i8 widened multiply-accumulate reductions into `sdot vD.4s, vN.16b, vM.16b` and `udot vD.4s, vN.16b, vM.16b`.
- **FP16 (`features.fp16`) & CRC (`features.crc`)**: Select native scalar/vector `fadd.8h`/`fmul.8h`/`fmla.8h` and `crc32{b,h,w,x}`/`crc32c{b,h,w,x}` when enabled.
- **Movemask Combining**:
  1. **Exact Scalar Bitmask (`simd_bitmask` via `cmeq`/`and`/`addv` & `addp`)**:
     - **4-lane / 8-lane masks (`v4i32`, `v4f32`, `v8i16`, `v8i8`)**: Fuses comparison (`cmeq`/`cmgt`/...) + `and` with power-of-two weight vector (`[1, 2, 4, 8]` or `[1, 2, 4, 8, 16, 32, 64, 128]`) + horizontal `addv` (`addv sD, vT.4s` / `addv hD, vT.8h` / `addv bD, vT.8b`) + `umov` directly into the exact scalar bitmask.
     - **16-lane byte mask (`v16i8 -> u16`)**: If input is MSB-only (not guaranteed `0x00`/`0xFF` from `cmeq`/compare), emit `sshr vM.16b, vIn.16b, #7` first; then `and vT.16b, vM.16b, vWeights.16b` (`[1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128]`), followed by three `addp vT.16b, vT.16b, vT.16b` + `umov wD, vT.h[0]` (or `addv bLo, vT.8b` + `ext` + `addv bHi, vHi.8b`), producing the exact little-endian 16-bit mask.
  2. **Fast 4-Bit-Per-Lane Nibble Extraction (`shrn`, Early-Exit Byte Scans)**:
     - When `wz-opt` or a SIMD search consumes `movemask(cmp_eq(v, needle)) != 0` or `ctz(movemask)` solely to find the first/last matching lane (`0..15`) on a `0x00`/`0xFF` byte comparison mask:
       - `shrn vT.8b, vMask.8h, #4` (packs each byte's top nibble into 4 consecutive bits of `dT`, yielding a 64-bit value with `0xF` at each matching lane and `0x0` otherwise!)
       - `fmov xD, dT`
       - Zero check: `cbz xD, ...`; first lane index: `rbit xTmp, xD; clz xTmp, xTmp; lsr xIdx, xTmp, #2`! (3 instructions total, ZERO constant pool loads!)

#### 6.8 Inline Assembly Lowering
- Maps `wz_ir::Inst::InlineAsm` inputs/outputs to `wz-regalloc` `Fixed(PReg)` / `AnyReg` / `EarlyClobber` / `CallClobberSet` constraints (supporting ARM64 classes `reg` (`x`/`w`), `vreg` (`v`/`b`/`h`/`s`/`d`/`q`), `vreg_low16` (`v0..v15`)).
- Expands template placeholders (`{0:w}`, `{0:x}`, `{1:v}`, `{1:d}`, etc.) and encodes instructions via the integrated AArch64 assembler table (with clean diagnostic error on unsupported exotic system mnemonics).

---

### 7. ABI & Frame Lowering

#### 7.1 `wz_target::CallingConv` (`AppleAapcs64` & `Aapcs64`) Conventions
(`wz-arm64` supports all applicable `wz_target::CallingConv` variants: `AppleAapcs64`, `Aapcs64`, `C`, `Rust`, `Fast`, `Tail`, `Cold`, `PreserveMost`, `PreserveAll`, `Naked`.)
- **Stack Alignment**: `sp` is strictly 16-byte aligned at every `bl`/`blr` call site.
- **Mach-O PIC & Relocation Sequences (`AppleAapcs64`)**:
  - Direct/local symbol: `adrp xD, sym@PAGE; add xD, xD, sym@PAGEOFF` (`ARM64_RELOC_PAGE21` + `ARM64_RELOC_PAGEOFF12`).
  - External/interposable GOT symbol: `adrp xD, sym@GOTPAGE; ldr xD, [xD, sym@GOTPAGEOFF]` (`ARM64_RELOC_GOT_LOAD_PAGE21` + `ARM64_RELOC_GOT_LOAD_PAGEOFF12`).
  - Darwin TLV (`#[thread_local]`): `adrp x0, sym@TLVPAGE; ldr x0, [x0, sym@TLVPAGEOFF]; ldr x8, [x0]; blr x8` (result in `x0`, preserving all non-clobbered regs per Darwin TLV calling convention: `tlv_get_addr` clobbers only `x0`, `x8`, `x16`, `x17`, `x30`, `NZCV`!).
  - Darwin stack probing: when total static frame size `> 4096` bytes, emit `mov x9, #frame_size; bl ___chkstk_darwin; sub sp, sp, x9` before touching deep stack slots.
  - **Apple Compact Unwind**: Encodes `UNWIND_ARM64_MODE_FRAMELESS` (stack size in 16B units up to 65520B) or `UNWIND_ARM64_MODE_FRAME` (with exact bitmasks for saved `x19..x28` pairs and `d8..d15` pairs), automatically falling back to `UNWIND_ARM64_MODE_DWARF` + `.eh_frame` when frame layout exceeds compact-unwind bitfield limits or uses non-standard shrink-wrapped ranges.
- **Linux ELF64 (`Aapcs64`)**: `R_AARCH64_ADR_PREL_PG_HI21` + `R_AARCH64_ADD_ABS_LO12_NC`, GOT `R_AARCH64_ADR_GOT_PAGE` + `R_AARCH64_LD64_GOT_LO12_NC`, TLS via `mrs xD, tpidr_el0` + `R_AARCH64_TLSLE_ADD_TPREL_HI12`/`LO12_NC` (or IE/GD), DWARF `.eh_frame` + LSDA.
- **Windows ARM64 (`Aapcs64` Win64)**: `x18` preserved, `__chkstk` (`mov x15, #(frame_size / 16); bl __chkstk; sub sp, sp, x15, lsl #4`), `.pdata` + `.xdata` unwind codes.

#### 7.2 Frameless Leaf Frames
A function emits a **frameless leaf frame** (omitting `stp x29, x30, [sp, #-16]!` and `mov x29, sp`) iff ALL hold:
1. Function is a leaf (`call_count == 0` and no `___chkstk_darwin` probe required).
2. Total stack locals + spill area `<= 1024` bytes.
3. Zero dynamic allocas (`alloca` with non-constant size) and zero callee-saved GPR/FP registers used.
4. No forced frame-pointer flag (`-C force-frame-pointers=yes` is NOT set) and no stack-unwinding landing pad.

Prologue/epilogue reduces to `sub sp, sp, #N` / `add sp, sp, #N` (or **0 instructions** when `N == 0`, just `ret`!). On Darwin, registers `UNWIND_ARM64_MODE_FRAMELESS | ((N / 16) << 12)` in compact unwind.

#### 7.3 Callee-Saved Shrink-Wrapping
When a function saves callee-saved registers (`x19..x28`, `d8..d15`, or `x29`/`x30` for calls) only along a subset of CFG paths (e.g., after a fast early-exit guard `if slice.is_empty() { return 0; }`):

1. Identify `ClobberBlocks`: all basic blocks containing a call, dynamic alloca, stack-frame access requiring FP, or instruction reading/writing any callee-saved register in `clobbered_callee_saved`.
2. Compute `save_bb = lowest_common_dominator(ClobberBlocks)`.
3. Walk `save_bb` upward along the dominator tree until `loop_depth[save_bb] == 0` (NEVER place prologue saves inside a loop!).
4. Compute `restore_bbs`: the frontier of blocks post-dominating `ClobberBlocks` that are dominated by `save_bb` and have `loop_depth == 0` (typically immediately preceding `ret`/tail-call exits reachable from `save_bb`; if no single clean post-dominating non-loop boundary exists, fall back to entry-block prologue + all-exit epilogues).
5. Safety guard: If `save_bb != entry_bb`, verify no block along any path from `entry_bb` to `save_bb` accesses spilled locals or `sp`-relative offsets that assume the saved frame is active (or adjust their offsets cleanly), and emit DWARF CFI / split compact-unwind records matching the exact `save_bb` PC offset!

---

### 8. Post-Regalloc & Post-Emission Passes

#### 8.1 Cross-Branch Post-Index Writeback Fusion
Post-regalloc MachIR is scanned to fold separate load/store + pointer-advance pairs into ARM64 post-index addressing (`ldr/str Rt, [Rn], #imm9`, saving 1 instruction and 1 issue slot per iteration):

- **Intra-Block Rule**: Match `ldr/str Rt, [Rn, #0]` followed by `add Rn, Rn, #imm9` (`-256 <= imm9 <= 255`, `Rn != Rt`, `Rn != sp` unless 16-byte aligned, no intervening read or write of `Rn`). Rewrite to `ldr/str Rt, [Rn], #imm9` and delete the `add`.
- **Cross-Branch Merge Rule**: Match `ldr/str Rt, [Rn, #0]` in block `B0` ending in a conditional branch (`B0 -> {B1, B2}`) where:
  1. Either BOTH successor paths immediately execute the identical `add Rn, Rn, #imm9` before any other use/def of `Rn` (including converging at a common merge block `Bm` whose sole predecessors are `B1`/`B2`), OR `Rn` is live-in to `B1` (which executes `add Rn, Rn, #imm9`) and **dead** along `B2`!
  2. **Trap-Safety Invariant**: Because post-index writeback executes AFTER the memory load/store completes (and leaves `Rn` unchanged if a synchronous fault occurs), AND if `B2` is an abnormal/unwind exit where `Rn` is dead, rewriting `ldr/str` in `B0` to `[Rn], #imm9` and deleting the `add` in `B1` (or `Bm`) preserves 100% exact trap and exception semantics!
  3. Never fuse if `B1` or `Bm` has any additional predecessor not matching the exact load/store writeback!

#### 8.2 Constant Literal Pools & Iterative Branch Relaxation
- **Literal Pools**: 64-bit/128-bit float/vector constants and jump tables that cannot be synthesized in `<= 2` instructions (`movz`/`movk`/`fmov`/`movi`) are placed in per-function constant pools accessed via PC-relative `ldr xD/qD, #imm19` (`±1 MiB`). For functions exceeding `512 KiB`, inline constant-pool islands are emitted behind unconditional branches (`b`/`ret`) so every `ldr` literal remains strictly within `±1 MiB`.
- **Iterative Fixed-Point Branch Relaxation**:
  1. Compute exact byte offset of every basic block and literal-pool island.
  2. Check every PC-relative branch against architectural range:
     - `tbz`/`tbnz`: `±32 KiB` (`imm14 * 4`) -> relax to inverted `tbnz/tbz .+8; b target` (extending range to `±128 MiB`).
     - `cbz`/`cbnz`/`b.cond`: `±1 MiB` (`imm19 * 4`) -> relax to inverted `cbnz/cbz/b.!cond .+8; b target`.
     - `b`/`bl`: `±128 MiB` (`imm26 * 4`) -> insert intra-section trampoline veneer (`adrp x16, target@PAGE; add x16, x16, target@PAGEOFF; br x16`) using reserved scratch `x16`.
  3. Repeat until zero branches relax (converges monotonically because relaxation only grows offsets).

#### 8.3 Post-Emission Code Outlining
Runs on finalized MachIR (prior to final branch-offset freeze) under `OptLevel::Size | MinSize`, and selectively on `ColdTier` panic/bounds-check/epilogue blocks under `OptLevel::Default | Aggressive`:

1. **Candidate Filtering**: Exclude instructions that read/write `PC` directly (`adr`/`adrp`/literal `ldr`), branch outside the candidate window, or modify `sp` incompatibly without matched framing.
2. **Repeated Subsequence Discovery**: Encode normalized instruction words into a module-wide suffix array / Rabin-Karp index (`min_len = 3` instructions for tail-outlined sequences; `min_len = 4` for `bl`-outlined sequences).
3. **Three Safe Outlining Modes**:
   - **Noreturn Tail Outlining (`b __wz_out_N`)**: Repeated panic/formatting/bounds-check argument setup + `bl core::panicking::*` tails — zero `x30` overhead (1 instruction = 4 bytes at each call site!).
   - **Epilogue Tail Outlining (`b __wz_epil_N`)**: Repeated callee-saved restore + stack dealloc + `ret` epilogue sequences (zero `x30` clobber because `x30` was already restored before `ret`!).
   - **LR-Safe Mid-Block Outlining (`bl __wz_out_N`)**: Only allowed when `x30` is dead or saved into a guaranteed-free scratch register (`x16`/`x17`) around the `bl` and the outlined block does not clobber `x30`/`x16`/`x17`, with net byte savings strictly positive: `count * (seq_bytes - 4) > seq_bytes + 4 + stub_overhead`.
4. Emits outlined stubs as local private symbols with valid unwind info (`UNWIND_ARM64_MODE_FRAMELESS` or DWARF CFI) so stack traces and panic unwinds remain 100% accurate.

#### 8.4 Clean-Room ARM64 Machine-Code Encoder
Derived directly from the ARMv8-A Architecture Reference Manual (fixed 32-bit little-endian instruction words):
- Encodes Data Processing (Immediate & Register), Branches/Exceptions/System (`b`, `bl`, `br`, `blr`, `ret`, `cbz`, `tbz`, `b.cond`, `dmb`, `mrs`, `clrex`, `brk`, `nop`), Loads & Stores (unsigned scaled imm, unscaled `ldur`/`stur`, pre/post-index, register-offset, `ldp`/`stp`, literal `ldr`, LL/SC `ldaxr`/`stlxr`, LSE `ldadd*`/`cas*`/`swp*`), Scalar FP, Advanced SIMD (NEON 64/128-bit), `DotProd` (`sdot`/`udot`), `FP16`, and `CRC32`.
- Every encoder routine validates bitfield widths via debug assertions (zero silent truncation).

---

### 9. Acceptance Gate: Apple Silicon Vertical Slice

The vertical slice (`wz-mir` -> `wz-ir` -> `wz-opt` -> `wz-regalloc` -> `wz-arm64` -> `wz-obj` -> system Mach-O `ld`) on `aarch64-apple-darwin` passes when ALL gates are green:

1. **Encoder Unit Matrix**: 100% instruction encoding parity against `otool -tV` / `llvm-mc -disassemble -triple=aarch64-apple-darwin` across all scalar, shifted, bitfield, `ccmp`, LSE/LL-SC atomic, NEON, `DotProd`, `FP16`, `CRC`, and post-index instructions.
2. **Mandatory Regalloc Verifier**: 0 verifier errors across all unit tests, synthetic high-pressure stress graphs (`> 200` simultaneous live vregs across calls + loops + phis + `EarlyClobber` + `Fixed` cycles), and zero-heap fast-path allocation assertions (`assert_eq!(alloc_count, 0)` on eligible leaf functions).
3. **Native Execution Suite (`aarch64-apple-darwin`)**: End-to-end compile, link, and execute covering:
   - Scalar/pair/HFA/HVA/`sret`/`byval`/variadic C FFI interop against system `clang` `.o` files.
   - NEON 128-bit, `DotProd`, `shrn` movemask, and `LSE` multi-threaded atomic stress tests.
   - Panic unwinding (`std::panic::catch_unwind`, nested drops, `___chkstk_darwin` large-frame probing, Apple Compact Unwind + DWARF fallback verification via `unwinddump` / live unwinding).
   - Frameless leaf verification, shrink-wrapped fast-path verification, cross-branch post-index writeback fusion, branch relaxation (`> 1 MiB` synthetic functions), and `-Os`/`-Oz` code outlining.
4. **Stdlib Smoke Suite**: Clean compilation and native test execution of `core`, `alloc`, and `std` smoke targets on Apple Silicon with zero fallback.
