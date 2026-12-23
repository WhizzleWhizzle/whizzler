# Specification 06: `wz-opt` — Size- & Speed-Aware Optimizer on `wz-ir`

**Status**: Authoritative Architecture & Behavioral Specification (Clean-Room v2)  
**Crate**: `wz-opt`  
**Upstream Contracts**: `wz-target`, `wz-ir` (Explicit Phi-Node CFG-SSA IR, Verifier, Reference Interpreter), `wz-runtime` (`WFC6` cache)

---

## 1. Pass Manager Architecture (`OptPipeline`)

`wz-opt` transforms `wz-ir` modules and functions through a composable, cache-aware pass manager parameterized by `OptLevel`, target cost hooks (`TargetTransformInfo`), and verification settings.

### 1.1 Optimization Levels & Pipeline Profiles

`wz-opt` uses and re-exports the single authoritative `wz_target::OptLevel` enum (`{ None, Less, Default, Aggressive, Size, MinSize }`):

```rust
pub use wz_target::OptLevel;

pub const fn optimize_for_size(level: OptLevel) -> bool {
    matches!(level, OptLevel::Size | OptLevel::MinSize)
}
```

| `wz_target::OptLevel` | Flag | Pipeline Profile |
|---|---|---|
| `OptLevel::None` | `-O0` | Legality prep only (zero destructive transforms). |
| `OptLevel::Less` | `-O1` | Fast compile core (SROA, InstCombine, basic CFG, DCE, tiny inline). |
| `OptLevel::Default` | `-O2` | Balanced speed & size (full SSA suite + high-value opt passes). |
| `OptLevel::Aggressive` | `-O3` | Max throughput + aggressive unroll/inline + `cold_tier` O3 auto-tiering. |
| `OptLevel::Size` | `-Os` | Release size discipline (LUT, bisimulation ICF, gated vectorization). |
| `OptLevel::MinSize` | `-Oz` | Minimum code size (zero size-expanding inline, strict LUT + ICF). |

### 1.2 Pipeline Configuration & Analysis Cache

```rust
pub struct OptPipelineConfig {
    pub level: OptLevel,
    pub target: TargetCostModel,
    pub verify_each: bool,              // Run full `wz-ir::verify_module` after EVERY pass
    pub enable_mono_cache: bool,        // Cross-crate WFC6 canonical monomorphization cache
    pub cold_tier_enabled: bool,        // Default true under OptLevel::Aggressive (-O3)
    pub max_inline_budget: u32,
}
```

- **Analysis Preservation Tokens (`PreservedAnalyses`)**: Each pass returns the exact bitset of analyses it preserved (`DomTree`, `PostDomTree`, `LoopForest`, `Scev`, `AliasInfo`, `CallGraph`). Unmodified analyses are reused without recomputation; mutated CFGs/SSA graphs automatically invalidate stale analyses.
- **Verification Mode (`verify_each`)**: When `verify_each == true` (always enabled in debug builds, unit tests, and fuzz runs), the pipeline executes `wz_ir::verify_function` / `wz_ir::verify_module` after every individual pass, immediately catching dominance violations, SSA type mismatches, invalid `wz_target::CpuFeatures` inlining, or malformed lifetime markers at the exact offending pass.
- **Pass-Level Differential Interpreter Fuzzing Harness**: `wz-opt` ships a built-in harness (`wz_opt::fuzz::diff_check_pass`) that evaluates a `wz-ir` function on `wz_ir::interp::Interpreter` before and after running an isolated pass or full `OptPipeline`, asserting bit-identical return values, final memory state, and trap/UB outcomes.

### 1.3 Canonical Pass Ordering (`Default` / `Aggressive` / `Size` / `MinSize`)

1. **Module Pre-Pass**: Cross-crate canonicalized `monomorphization_cache` lookup (§5.8) — skips optimization + backend on `WFC6` hit.
2. **Early Function Canonicalization**: CFG Simplify -> SROA/`mem2reg` -> InstCombine + Disjoint-OR-to-Add -> Early CSE/DCE.
3. **Interprocedural SCC Pass (Bottom-Up over Call Graph)**:
   - Compute function effect/escape summaries & `ColdTier` classification.
   - Cost-model Inliner (with `cold_tier` O3 auto-tiering) + Tail-Call / Accumulator-Recursion conversion.
   - Re-run SROA/`mem2reg` + SCCP + CFG Simplify on functions receiving inlined callees.
4. **Main Function Optimization Loop**:
   - GVN / Scoped CSE + Redundant Load Forwarding
   - In-Place Huffman Reassociation & Disjoint-OR-to-Add (§5.6)
   - LICM + `carried_values` Offset-Carrying Min/Max Shortening (§5.2)
   - `narrow_copies` Affine-Sum Copy Narrowing (§5.7)
   - Loop Vectorizers (gated by `SizeBudget` under `-Os`/`-Oz`):
     - Min-plus `PrefixScan` loop vectorizer (§5.1)
     - Bounded-chunk 4×16B byte/popcnt vectorizer (§5.3)
     - Early-exit SIMD scan unrolling with deferred vector-OR rewind (§5.4)
   - Jump Threading + InstCombine + DSE + ADCE.
5. **Release Size & Pre-Backend Late Passes**:
   - Dense Switch & Equality-Chain LUT Lowering (§4.1)
   - Pre-Late Bisimulation Identical Code Folding (ICF) (§4.2)
   - IR Stack-Slot Coloring (§5.5)
   - Final CFG cleanup & `wz-ir` verification.

---

## 2. Core Analyses

### 2.1 Dominator & Post-Dominator Trees
- **Small/Medium CFGs (`blocks <= 512`)**: Cooper-Harvey-Kennedy iterative postorder algorithm over RPO blocks (`O(V + E)` in practice, minimal constant overhead, zero auxiliary pointer-heavy graphs).
- **Large CFGs (`blocks > 512`)**: Automatically switches to Lengauer-Tarjan (`O(E * α(V))`) to guarantee worst-case near-linear time on giant machine-generated state machines and match tables.
- Computes both `DomTree` (with Euler-tour `tin`/`tout` timestamps for `O(1)` `dominates(a, b)` queries) and `PostDomTree` (from virtual exit node connecting all `Ret`/`Unreachable`/infinite-loop exits).

### 2.2 Natural Loop Forest & Scalar Evolution (SCEV)
- Detects all backedges `latch -> header` where `header` dominates `latch`; builds nested `LoopForest` with exact `loop_depth[bb]`, preheaders, latches, and exiting blocks.
- **Induction Variables & SCEV**: Represents loop-varying integers as:
  - `Scev::Constant(i128)`
  - `Scev::Unknown(ValueId)`
  - `Scev::AddRec { start, step, loop_id, flags: WrapFlags { nsw, nuw } }`
  - `Scev::Add` / `Scev::Mul` / `Scev::ZeroExt` / `Scev::SignExt`
- Computes exact or bounded loop trip counts (`BackedgeTakenCount`) from latch comparisons (`icmp lt/le/ne`), preserving exact signed/unsigned wrap proofs required by vectorizers and `carried_values`.

### 2.3 Escape, Alias & Effect Analysis
- **Stack-Slot Escape Lattice**: `NoEscape` (all uses are direct slot accesses or non-escaping GEP/loads/stores) < `ArgEscape` (passed only to `nocapture` callees) < `GlobalEscape` (stored to memory, cast to int, or passed to capturing callee).
- **Alias Query (`alias(p1, size1, p2, size2) -> AliasResult`)**:
  - `NoAlias` when pointers originate from distinct `NoEscape` stack slots, distinct `NoAlias` function parameters, distinct `DataId`s, OR same base pointer with provably disjoint constant/affine byte ranges `[off1, off1 + size1) ∩ [off2, off2 + size2) = ∅`.
  - `MustAlias` when identical base and equal offset.
  - `MayAlias` otherwise (strictly sound fallback).
- **Instruction & Function Effect Lattice**: Tracks `{ Pure, ReadOnly, WriteOnly, ReadWrite, MayTrap, AtomicSync, Diverges }`; propagated bottom-up over the call graph to produce `FnEffectSummary` (`readnone`, `readonly`, `nocapture` params, `nounwind`, `willreturn`).

### 2.4 Call Graph & Bottom-Up SCC Traversal
- Constructs direct module call graph (`FuncId -> Vec<CallSite>`) plus devirtualization edges where constant function pointers/vtables are resolved.
- Runs Tarjan's Strongly Connected Components (SCC) algorithm in bottom-up topological order so callees are optimized and summarized before callers consider inlining them.

---

## 3. Standard SSA Pass Suite & `cold_tier` O3 Auto-Tiering

1. **SROA & `mem2reg`**:
   - Splits `NoEscape` aggregate `StackSlot`s into per-field scalar `StackSlot`s whenever accesses partition cleanly by offset/size (respecting alignment and partial overlap — never splits across conflicting bit-overlapping slices unless bit-extractable).
   - Promotes all eligible scalar `StackSlot`s to SSA phis via dominance-frontier / Braun-et-al. minimal phi insertion, preserving `LifetimeStart`/`LifetimeEnd` on remaining non-promoted slots.
2. **SCCP (Sparse Conditional Constant Propagation)**:
   - Jointly propagates constants, known value ranges (`[lo, hi]` from `ValueRange` metadata and branch conditions), and block reachability over lattice `Top -> Const(c) / Range -> Bottom`; deletes dead branches and simplifies constant phis.
3. **GVN / Scoped CSE**:
   - Dominator-tree-scoped hash table over canonicalized pure expressions (`Commutative` ops sorted by operand ID; constant-folded), plus memory-versioned redundant load elimination (forwarding store->load and load->load when `MustAlias` and no intervening `MayAlias` write/barrier exists).
4. **LICM (Loop-Invariant Code Motion)**:
   - Hoists loop-invariant instructions to loop preheaders iff either: (a) instruction is `Pure` and non-trapping (`!MayTrap`), OR (b) instruction dominates all loop exits (guaranteed to execute at least once on every loop entry).
   - Hoists loop-invariant loads when no `MayAlias` write/atomic/call exists anywhere in the loop body.
5. **InstCombine & Algebraic Peepholes**:
   - Known-bits analysis (`known_zero`, `known_one`), identity/annihilator rules, shift/mask folding, strength reduction (`udiv`/`sdiv`/`urem` by constant -> magic multiply-high + shift), overflow-check elimination using range proofs, `min`/`max`/`abs`/`clamp` recognition, redundant cast/truncate/extend elimination.
6. **CFG Simplification & Jump Threading**:
   - Collapses unconditional single-predecessor merges, deletes unreachable blocks, folds trivial `br cond, B, B`, converts tiny diamonds into `select` (when branchless is profitable), and threads correlated branches across phi nodes (`if (x == 0)` followed by another test on `x`).
7. **DSE & ADCE**:
   - Eliminates overwritten non-volatile/non-atomic stores (`MustAlias` post-dominating store or `NoEscape` stack stores dead at function exit) and aggressive dead code elimination over reverse post-dominance.
8. **Tail-Call & Accumulator-Recursion Conversion**:
   - Marks eligible tail calls as `TailCall` (matching calling convention, no stack-slot pointer escaping to callee, no pending unwind cleanup).
   - Recognizes self-recursive functions of the form `f(x) = base_case | op(expr(x), f(step(x)))` where `op` is associative & commutative (`Add`, `Mul`, `And`, `Or`, `Xor`, `Min`, `Max`) and transforms recursion into an explicit loop with an accumulator phi node!
9. **Cost-Model Inliner with `cold_tier` O3 Auto-Tiering**:
   - Computes call-site inline score:
     `cost = callee_weighted_insts - constant_arg_fold_bonus - sroa_unlock_bonus - single_caller_bonus`
     Inlines iff `callee.meta.target_features.is_subset_of(&caller.meta.target_features)`, recursion depth is within bound, and `cost <= threshold(OptLevel, call_site_tier)`.
   - **`cold_tier` O3 Auto-Tiering**:
     - Classifies every basic block as `HotTier`, `DefaultTier`, or `ColdTier`:
       - A block is **`ColdTier`** if: (a) its function or any direct callee called in the block is marked `#[cold]` or `noreturn` (`panic`, `core::panicking::*`, `abort`), (b) the block is post-dominated by `Unreachable`, (c) its branch-weight metadata marks entry probability `< 1%` (`unlikely`), OR (d) it resides on an `unwind_bb` / `LandingPad` / `CleanupPad` / `CatchPad` path.
     - Under `OptLevel::Aggressive` (`-O3`), **hot loops and `HotTier` blocks** receive full `-O3` inline budgets, unroll factors, and vectorization thresholds, whereas **`ColdTier` blocks are automatically demoted to `-Os` thresholds** (disabling aggressive inlining of formatting/panic helpers, suppressing unrolling, and suppressing vectorization inside cold paths).
     - Result: Full `-O3` peak throughput on hot paths while curbing classic `-O3` binary bloat from panic/error/formatting code by 20–45%.

---

## 4. First-Class Release Binary Size Discipline (`-Os` / `-Oz`)

Binary size under `-Os`/`-Oz` is a first-class invariant, not an afterthought.

### 4.1 Dense Switch & Equality-Chain LUT Lowering

- **Pattern Detection**:
  1. Direct `Switch(key, default_bb, [(k_0, bb_0), ..., (k_{m-1}, bb_{m-1})])` where every target `bb_i` is a pure constant-producing block converging at a single merge phi (or immediately returning a constant scalar/pair/pointer).
  2. Cascading equality-comparison `if/else` chains (`if k == c_0 { v_0 } else if k == c_1 { v_1 } ... else { v_def }`) of length `>= 4` normalized into an equivalent constant-map switch.
- **Density & Profitability Gate**:
  - Let `k_min = min(k_i)`, `k_max = max(k_i)`, `span = k_max - k_min + 1`.
  - **Bitset-Packed Boolean LUT**: If output type is `I1` (`bool`) and `span <= 64`, lower directly to a 1-instruction constant bitmask shift/test: `(BITMASK >> (k - k_min)) & 1` with a single `<=u (span - 1)` bounds check — ZERO `.rodata` table!
  - **Constant `.rodata` LUT**: If `m >= 4`, `span <= 1024`, density `m / span >= 0.50`, and estimated emitted bytes (`bounds_check + indexed_load + span * elem_size`) `<` estimated branch/compare chain bytes (strictly required under `-Os`/`-Oz`; also enabled under `-O2`/`-O3` when latency improves):
    - Emit single unsigned bounds check `idx = k.wrapping_sub(k_min); if idx < span { load(LUT[idx]) } else { default_val }`.
    - Deduplicate identical `.rodata` LUT arrays across the module via content hash.
    - Supports multi-phi merges (e.g., mapping enum tag -> `(ptr, len)` string slice) via compact parallel tables or packed struct table entries.

### 4.2 Pre-Late Bisimulation Identical Code Folding (ICF)

Runs on `wz-ir` at the late module stage (after inlining, SROA, DCE, and LUT lowering, right before backend lowering) to collapse duplicate monomorphizations (`Vec<usize>::len` vs `Vec<*const u8>::len`, trait thunks, drop glue):

1. **Phase 1 — Structural Hash Partitioning**:
   - Compute a deterministic BLAKE3 structural hash per function ignoring local `BlockId`/`ValueId`/`SlotId` names and self-recursion target identity, hashing signature, `wz_target::CallingConv`, `wz_target::CpuFeatures`, `UnwindModel`, RPO CFG shape, instruction opcodes, types, constants, and external symbol references.
   - Partition functions into candidate hash buckets (`bucket.len() >= 2`).
2. **Phase 2 — Exact Alpha-Equivalence Bisimulation**:
   - Run Moore/Hopcroft-style partition refinement across all candidate buckets to fixed point: two functions `f, g` remain in the same equivalence class iff:
     - Identical `Signature`, `wz_target::CallingConv`, `wz_target::CpuFeatures`, `UnwindModel`, and alignment/linkage compatibility;
     - Bijective RPO CFG isomorphism preserving block order, terminator kinds, and operand indices;
     - Identical instruction sequence (opcodes, types, wrap/fast-math flags, alignment, immediates, stack-slot sizes/aligns);
     - For every callee/global reference: either identical external symbol OR both refer to functions currently in the SAME equivalence class (handling mutually recursive identical SCCs soundly!).
3. **Address-Significance Policy**:
   - **Non-address-taken / `UnnamedAddr`**: Fold `g` directly onto canonical representative `f` via zero-byte linker symbol alias (`Alias(g -> f)`).
   - **Address-Significant (`LocalUnnamedAddr` / address taken where Rust allows `fn_ptr_a == fn_ptr_b` inequality checks)**:
     - Under `-Os`/`-Oz`: replace `g`'s body with a minimal 1-instruction unconditional tail jump (`TailCall(f)` -> 4B `b f` on ARM64 / 5B `jmp f` on x86-64), preserving a distinct function address while folding 100% of the duplicated body!
     - Under `-O2`/`-O3`: fold only `UnnamedAddr` functions directly; avoid adding thunk indirection to hot address-significant functions.

### 4.3 Target-Wide `-Os` / `-Oz` Vectorizer & Unroller Gating

Every loop unroller and vectorization pass in `wz-opt` MUST query the centralized `SizeBudget` oracle before transforming a loop:

```rust
pub fn allow_loop_expansion(
    level: OptLevel,
    block_tier: Tier,
    orig_est_bytes: u32,
    new_est_bytes: u32,
) -> bool {
    if optimize_for_size(level) || block_tier == Tier::Cold {
        new_est_bytes <= orig_est_bytes
    } else {
        true // subject to pass-specific speed profitability model
    }
}
```

Under `-Os`/`-Oz` (and inside `ColdTier` blocks under `-O3`):
- Width-expanding loop vectorization (which introduces vector prologues, alignment checks, and scalar epilogue tails) is **suppressed** unless the entire loop has a known small constant trip count whose vectorized form encodes in `<= orig_est_bytes` (e.g., straight-line 16B copy or 4-lane constant-trip reduction).
- Speculative loop unrolling is **suppressed** unless unrolling eliminates the loop control overhead entirely at `<= orig_est_bytes`.

---

## 5. Mathematical Behavioral Specifications for High-Value Optimizations

Each optimization below is specified with exact algebraic preconditions, soundness invariants, transformation rules, and target lowering contracts so any clean-room implementation matches behavior identically.

---

### 5.1 Min-Plus `PrefixScan` Loop Vectorizer

#### Pattern & Mathematical Formulation
Recognizes single-block counted inner loops over contiguous row buffers `dp[0..N]` and optional previous row `prev[0..N]` (edit distance, Levenshtein, Myers/Needleman-Wunsch, Viterbi/DP row updates) of the canonical recurrence:

$$dp[j] = \min\big(dp_{\text{old}}[j] + c_{\text{up}},\; dp[j-1] + c_{\text{left}},\; prev[j-1] + c_{\text{diag}}\big)$$

(More generally, any associative min-plus or max-plus recurrence $dp[j] = \min(A[j],\; dp[j-1] + c_{\text{left}})$ where $A[j]$ depends ONLY on loop-independent loads `dp_old[j]`, `prev[j-1]`, `prev[j]`, etc., and $c_{\text{left}}$ is loop-invariant!)

#### Algebraic Decomposition (Min-Plus Semiring $(\mathbb{Z} \cup \{+\infty\}, \min, +)$)
Across a vector chunk of $W$ lanes ($j = b + 0, b + 1, \dots, b + W - 1$):
1. Compute the lane-independent vector $A = [A[b], A[b+1], \dots, A[b+W-1]]$ in parallel using standard vector loads, adds, and mins.
2. Expanding the recurrence inside the chunk yields:
   $$dp[b + k] = \min\Big(\min_{0 \le i \le k}\big(A[b+i] + (k - i) \cdot c_{\text{left}}\big),\; dp[b-1] + (k + 1) \cdot c_{\text{left}}\Big)$$
3. The inner term is an **intra-vector Hillis-Steele / Kogge-Stone min-plus prefix scan** computable in $\log_2 W$ parallel vector steps:
   - Initialize $V^{(0)} = A$.
   - For $s = 0, 1, \dots, \log_2(W) - 1$ (step distance $d = 2^s$):
     $$V^{(s+1)} = \min\Big(V^{(s)},\; \text{ShiftLanesLeft}(V^{(s)}, d, \text{pad} = +\infty) + \text{Splat}(d \cdot c_{\text{left}})\Big)$$
     where $\text{ShiftLanesLeft}(X, d, +\infty)$ moves lane $i$ to lane $i + d$ and fills lanes $0..d-1$ with sentinel $+\infty$ (using saturating add or clamped sentinel so $+\infty + d \cdot c_{\text{left}}$ NEVER wraps!).
4. **Inter-Vector Carry Propagation**:
   - Let $\text{carry} = dp[b - 1]$ (carried in a scalar or broadcast vector across chunks).
   - Compute $\text{Ramp} = [1 \cdot c_{\text{left}}, 2 \cdot c_{\text{left}}, \dots, W \cdot c_{\text{left}}]$ (hoisted invariant constant vector).
   - $V_{\text{final}} = \min\big(V^{(\log_2 W)},\; \text{Splat}(\text{carry}) + \text{Ramp}\big)$.
   - Store $V_{\text{final}}$ to $dp[b .. b + W]$; update $\text{carry} \leftarrow \text{ExtractLane}(V_{\text{final}}, W - 1)$.

#### Soundness Invariants (Mandatory Preconditions)
1. **No-Alias**: `alias(dp, N, prev, N) == NoAlias` (or runtime non-overlap guard generated when pointers are non-escaping slice args and `OptLevel` permits versioning).
2. **Overflow / Sentinel Safety**: MUST prove that neither $A[j]$, $d \cdot c_{\text{left}}$, nor sentinel $+\infty + d \cdot c_{\text{left}}$ can wrap/overflow! Satisfied if: (a) loop uses saturating `uadd_sat`/`sadd_sat` (where sentinel = `MAX`), OR (b) `nsw`/`nuw` + known input range proves $\max(A) + W \cdot |c_{\text{left}}| < \text{MAX} / 2$ (setting safe sentinel = $\text{MAX} / 2$), OR (c) lane width is widened (e.g., `u16 -> u32`) cleanly. If overflow safety cannot be proved, **do not transform**.
3. **Remainder Handling**: Scalar tail loop executes the final $N \bmod W$ elements starting from the exact final $\text{carry}$.
4. **Size Gate**: Respects `allow_loop_expansion` (§4.3; suppressed under `-Os`/`-Oz`).

---

### 5.2 `carried_values` Offset-Carrying Min/Max Shortening

#### Pattern & Mathematical Identity
In ordered integer arithmetic (without wrap/overflow on the active value domain), addition distributes over $\min$ and $\max$:

$$\min(x + k,\; y + k) = \min(x, y) + k \qquad \text{and} \qquad \max(x + k,\; y + k) = \max(x, y) + k$$

Consider a loop-carried recurrence updating an accumulator phi $a_i$:
$$a_{i+1} = \min(a_i + c_0,\; e_i + c_1) \quad (\text{or } \max)$$
where $c_0$ is loop-invariant (often $c_0 = 1$ in DP/distance/timeout recurrences). In the untransformed loop, the loop-carried critical dependency cycle has latency $\text{lat}(\text{add}) + \text{lat}(\min) = 2$ cycles per iteration.

#### Transformation
1. **Same-Offset Hoisting**: When $\min(x + k, y + k)$ shares a common loop-invariant offset $k$, rewrite directly to $\min(x, y) + k$ (hoisting `+ k` out of the phi cycle when applied across iterations).
2. **Linear Recurrence Offset Stripping (Constant-Step $c_0$)**:
   - Define the shifted recurrence variable $r_i = a_i - i \cdot c_0$ (initialized to $r_0 = a_0$).
   - Substituting into the recurrence:
     $$r_{i+1} = a_{i+1} - (i + 1) c_0 = \min\big(r_i,\; e_i + c_1 - (i + 1) c_0\big)$$
   - Now the loop-carried critical cycle on $r_i$ is a **single `min` instruction** (1 cycle latency!), while the independent expression $e_i + (c_1 - (i + 1) c_0)$ executes off the critical path in parallel with `min`!
   - At loop exit (or any mid-loop external read of $a_i$), reconstruct $a_i = r_i + i \cdot c_0$.

#### Soundness Precondition
- Requires exact no-wrap proof (`nsw` for signed min/max; `nuw` for unsigned min/max) verifying that neither $a_i + c_0$, $e_i + c_1$, nor the intermediate shifted values $r_i$ and $e_i + c_1 - (i+1)c_0$ can wrap across $[0, \text{TripCount}]$. If no wrap proof exists, abort cleanly.

---

### 5.3 Bounded-Chunk 4×16B Byte/Popcnt Vectorizer

#### Pattern
Counted loop over a contiguous byte slice `ptr[0..N]` accumulating an integer count:
- **Byte-predicate count**: `acc += (pred(ptr[i]) as usize)` where `pred(b)` is a pure byte predicate (`b == c`, `(b & m) == c`, `lo <= b && b <= hi`, `b == c1 || b == c2`, ASCII class check).
- **Bit-popcount reduction**: `acc += ptr[i].count_ones() as usize` (or `u64::count_ones` over aligned/unaligned slice).

#### Bounded-Chunk Overflow Invariant
Accumulating directly into narrow 8-bit SIMD vector lanes (`v16u8`) is 4–8× faster than widening every iteration, but each `u8` lane saturates/wraps past `255`!
- Let $\Delta_{\max}$ be the maximum increment per byte lane per step:
  - Byte predicate (`0` or `1` per byte): $\Delta_{\max} = 1$.
  - Byte `popcnt` (`0..=8` per byte): $\Delta_{\max} = 8$.
- Choose 4 independent 16-byte vector accumulators `acc0..acc3` (`4 × 16B = 64B` per inner iteration) and compute the maximum safe inner-chunk iteration count:
  $$K_{\max} = \left\lfloor \frac{255}{\Delta_{\max}} \right\rfloor \quad \text{(e.g., } K_{\max} = 255 \text{ for predicate; } K_{\max} = 31 \text{ for popcnt)}$$
- **Strict Invariant**: Every inner loop chunk executes at most $K \le K_{\max}$ iterations (`64 * K` bytes) before draining `acc0..acc3` into the wide 64-bit outer accumulator `total`, mathematically guaranteeing zero 8-bit lane overflow (`max_lane_value <= 255`)!

#### Transformation & Target Lowering Contract
1. **Outer chunk loop**: Processes chunks of `64 * K` bytes while `remaining >= 64`:
   - Zero `acc0 = acc1 = acc2 = acc3 = 0` (`v16u8`).
   - **Inner 4×16B unrolled loop** (`min(remaining / 64, K)` iterations):
     - Load `v0..v3` (64 contiguous bytes).
     - Compute per-lane increments `d0..d3` (predicate mask negated/masked to `0`/`1`, or `VecPopcnt(v)`).
     - `acc0 += d0; acc1 += d1; acc2 += d2; acc3 += d3` (all 4 dependency chains independent!).
   - **Chunk Drain (Horizontal Widening)**:
     - Emit `wz-ir` `VecReduceAddZeroExt` (or `sum = hadd(acc0) + hadd(acc1) + hadd(acc2) + hadd(acc3)`):
       - **`wz-arm64`**: `cnt` (for popcnt) + `uaddlp.8h` / `uadalp.4s` + `addv` -> scalar `add total, total, xTmp`.
       - **`wz-x86_64`**: `vpopcntb` (AVX-512VBMI/VPOPCNTDQ) or 16-entry `pshufb` nibble popcount LUT (SSSE3/AVX2) + `psadbw`/`vpsadbw` against zero vector -> 64-bit horizontal sum -> `add total, rTmp`.
2. **Cleanup**: 1×16B vector loop (while `remaining >= 16`) + exact scalar tail loop (`0..15` bytes).
3. **Size Gate**: Gated by `allow_loop_expansion` (§4.3).

---

### 5.4 Early-Exit SIMD Scan Unrolling with Deferred Vector-OR Rewind

#### Pattern
Early-exit byte search loop over `ptr[0..N]` (e.g., `memchr`, `memchr2`, `memchr3`, delimiter/JSON/UTF-8 scan):
```rust
for i in 0..len {
    if pred(ptr[i]) { return Found(i); }
}
return NotFound;
```
where `pred(b)` is pure, vectorizable into a per-byte `0x00`/`0xFF` lane mask, and the loop body has no side effects before exit.

#### Transformation Algorithm
Let $W \in \{16, 32\}$ be the target's profitable native byte-vector width (`16` on ARM64 / SSE2; `32` on x86-64 AVX2).

1. **Main 4× Unrolled Loop (`while i + 4*W <= len`)**:
   - Load 4 consecutive vectors: `v0 = load(ptr + i)`, `v1 = load(ptr + i + W)`, `v2 = load(ptr + i + 2*W)`, `v3 = load(ptr + i + 3*W)`.
   - Evaluate byte predicate on all 4 vectors: `m0..m3`.
   - Combine via balanced vector-OR tree: `any = (m0 | m1) | (m2 | m3)`.
   - Single branch per `4*W` bytes (`64B` or `128B`):
     - `if VecAnyNonZero(any) { goto cold_rewind_exit; }`
     - (`wz-x86_64`: `vpmovmskb eax, any; test eax, eax; jnz cold_rewind_exit`; `wz-arm64`: `umaxv bTmp, any.16b; fmov wTmp, sTmp; cbnz wTmp, cold_rewind_exit` or `shrn` 4-bit extraction).
   - `i += 4 * W`.
2. **Deferred Vector-OR Rewind (`cold_rewind_exit`, marked `ColdTier`)**:
   - Computes exact first matching index out-of-line without penalizing the hot loop:
     - Extract masks `k0 = VecMovemask(m0)`, `k1 = VecMovemask(m1)`, `k2 = VecMovemask(m2)`, `k3 = VecMovemask(m3)`.
     - Combine (for `W = 16`): `k64 = (k0 as u64) | ((k1 as u64) << 16) | ((k2 as u64) << 32) | ((k3 as u64) << 48)` -> `return Found(i + ctz(k64))`.
     - For `W = 32`: branch sequentially on `k0 != 0 -> i + ctz(k0)`, else `k1 != 0 -> i + 32 + ctz(k1)`, else `k2 != 0 -> i + 64 + ctz(k2)`, else `i + 96 + ctz(k3)`.
     - On `wz-arm64` (`W = 16`), each individual `m_r` uses the 3-instruction `shrn` + `fmov` + `rbit/clz >> 2` nibble trick (`05-wz-regalloc-and-arm64.md` §6.7).
3. **1× Vector & Scalar Remainder**: Handles remaining `< 4*W` bytes cleanly with `1×W` loop + scalar byte loop.

#### Memory Safety Invariant
- **ZERO speculative over-reads**: Every vector load strictly satisfies `offset + W <= len`. The pass NEVER reads past `ptr + len` (avoiding page-boundary segfaults on unaligned allocations).

---

### 5.5 IR Stack-Slot Coloring

Inlined Rust code (especially async state machines, iterators, and `format!`/`Result` combinators) frequently creates thousands of temporary `StackSlot`s with disjoint lifetimes. IR stack-slot coloring packs non-overlapping `StackSlot`s prior to backend lowering.

#### Algorithm (Scalable to `>= 8,192` Slots)
1. **Slot Liveness Dataflow**:
   - For each `StackSlot s`:
     - If `s` has explicit `LifetimeStart(s)` / `LifetimeEnd(s)` markers (from `wz-mir` `StorageLive`/`StorageDead`), compute exact live-in / live-out bitsets across basic blocks via standard iterative bitset dataflow (`s` becomes live at `LifetimeStart(s)` and dies at `LifetimeEnd(s)`).
     - Any slot lacking explicit `LifetimeStart`/`LifetimeEnd` markers, or referenced outside its marked lifetime (verified defensively!), is conservatively treated as live for the entire function (never unsafely merged).
     - Any slot marked `Pinned` / `AddressEscapedAcrossUnknownLifetime` without bounded `LifetimeEnd` is treated conservatively as live from first address-take to function exit.
2. **Interference Graph Construction (`>= 8,192` Scale Guarantee)**:
   - Number all colorable slots `0..S`.
   - Maintain a compact active bitset `live_slots: [u64; ceil(S / 64)]` during a linear sweep over each block's instructions: whenever slot `a` becomes live (`LifetimeStart(a)` or first use), add interference edges `(a, b)` for all `b ∈ live_slots`.
   - **Memory Bound**:
     - For `S <= 8,192`: triangular bit-matrix requires at most `8192 * 8192 / 16 = 4 MiB` (bit-parallel OR per `LifetimeStart` executes in `<= 128` 64-bit word ops — sub-millisecond!).
     - For `S > 8,192`: partition into top-8192 largest slots colored via exact bit-matrix + interval-sweep fallback for tiny remaining slots, bounding peak memory strictly `<= 8 MiB` even on pathological 50,000-slot generated code.
3. **Greedy Size-First Graph Coloring**:
   - Sort colorable slots by `(size DESC, align DESC, degree DESC)`.
   - Assign each slot `s` to the first existing `ColorGroup g` whose members have ZERO interference edges with `s` and minimal wasted space (`abs(g.size - s.size)` tie-breaker; never merging a tiny 4B slot into a 4 KiB slot if another small group fits!).
   - Merged group gets `group.size = max(m.size)` and `group.align = max(m.align)`.
4. **IR Rewrite**: Replace every `StackSlot` ID in each group with the group's canonical `SlotId`, remove redundant `LifetimeStart`/`LifetimeEnd` conflicts, and preserve alignment metadata on all memory ops.

---

### 5.6 In-Place Huffman Reassociation & Disjoint-OR-to-Add

#### A. In-Place Huffman Expression-Tree Reassociation
Long associative chains `(((a + b) + c) + d) + e` serialize execution along a height-$O(N)$ dependency chain.

- **Eligible Operations**: Integer `Add`, `Mul`, `And`, `Or`, `Xor` (exact mathematical associativity and commutativity in two's complement mod $2^W$!); floating-point `FAdd`/`FMul` ONLY when `FastMath::Reassoc` is explicitly enabled.
- **Safety Flag Rule**: Reassociating integer `Add`/`Mul` MUST drop `nsw`/`nuw` wrap flags on newly created intermediate nodes (since `(a + b) + c` can overflow differently when regrouped as `a + (b + c)` unless proven otherwise!).
- **Algorithm (Min-Heap Huffman Combining)**:
  1. Walk each basic block in forward order, computing `def_rank[v]`:
     - Constants: `rank = 0` (forces all constants in the tree to fold into ONE constant!).
     - Loop-invariant values (defined outside current loop `L`): `rank = 1` (clusters invariants together so LICM hoists them out!).
     - Function parameters / `Phi` results / loads / calls: `rank = 2`.
     - Intra-block instruction `v = op(x, y)`: `rank = max(def_rank[x], def_rank[y]) + 1`.
  2. At the root of an associative tree (of `>= 3` single-use internal nodes within the same basic block), flatten all leaves into a min-heap ordered by `(rank, canonical_value_id)`.
  3. While `heap.len() > 1`:
     - Pop the two minimum-rank nodes `a` and `b`.
     - If both are constants, fold immediately into a single constant (`rank = 0`).
     - Otherwise reuse an existing dead internal instruction slot **in-place** (zero extra instruction count!), assign `n = op(a, b)` with `rank = max(rank(a), rank(b)) + 1`, and push `n` back onto the heap.
  4. Result: Provably minimum critical-path latency tree (Huffman-optimal depth) with maximal constant folding and LICM exposure.

#### B. Disjoint-OR-to-Add (`a | b -> a + b`)
- Runs forward **Known-Bits Dataflow** tracking `(known_zero[v]: u128, known_one[v]: u128)` for every SSA integer value (propagating through constants, `And`, `Or`, `Xor`, `Shl`, `LShr`, `AShr`, `ZExt`, `Add`, `Select`, and `ValueRange` metadata).
- **Soundness Identity**: For any bit-vector values $a, b$:
  $$(a \mathbin{\&} b) = 0 \implies (a \mathbin{|} b) = (a + b) \quad \text{(with ZERO bit carries, hence provably } \texttt{nuw}\text{!)}$$
- **Check**: For every `v = Or(a, b)`, compute `possible_ones_a = !known_zero[a]` and `possible_ones_b = !known_zero[b]`.
- If `(possible_ones_a & possible_ones_b) == 0`:
  - Rewrite `Or(a, b)` -> `Add { nuw: true, nsw: is_sign_bit_safe }(a, b)`.
  - Downstream benefits: enables x86 `lea [base + idx + disp]`, ARM64 shifted `add`, address-offset folding, and further Huffman `Add` reassociation!

---

### 5.7 `narrow_copies` Affine-Sum Copy Narrowing

Rust aggregate manipulation, slice initialization, and `enum`/tuple projections frequently emit wide `memcpy` or wide load+store pairs over affine addresses `base + stride * i + offset`, followed by partial reads or overwrites of only a small subset of fields.

#### Pattern & Analysis
1. Identify memory copy operations `Memcpy(dst_ptr, src_ptr, const_len)` or wide aggregate load/store pairs where `dst_ptr` and `src_ptr` decompose via SCEV/address analysis into affine sums:
   $$\text{ptr} = \text{base} + \sum_k s_k \cdot i_k + \text{const\_off}$$
2. Track exact live/dirty byte intervals `[byte_lo, byte_hi)` of the copied destination region (e.g., via forward/backward byte-liveness analysis over `dst_ptr` uses within the block/function, or known uninitialized struct padding ranges from `TyAndLayout` metadata):
   - **Case 1 (Dead Padding / Partial Read Narrowing)**: Destination bytes outside `[live_lo, live_hi)` are dead (never read before overwrite or `LifetimeEnd` / function return).
   - **Case 2 (Overwritten Sub-Range Narrowing)**: A subsequent store immediately overwrites a prefix/suffix of the copied range without any intervening aliasing load/call/barrier.
   - **Case 3 (Affine Loop Slice Copy Narrowing)**: Inside a loop copying `struct S { a: u64, pad_or_dead: [u8; 24] }` from `src + 32*i` to `dst + 32*i` where only offset `0..8` is ever read from `dst`.
3. **Transformation**:
   - Narrow the copy into the minimal set of aligned typed scalar/vector loads and stores covering ONLY the live byte sub-intervals (strictly requiring `<= 4` typed ops so narrowing never expands code size!).
   - Preserve exact source/destination alignment (`Align::min(ptr_align, Align::from_offset(sub_off))`), never drop `volatile` or atomic operations, and prove `NoAlias` against any intervening writes between source read and narrowed destination write.

---

### 5.8 Cross-Crate Canonicalized `monomorphization_cache`

Generic Rust code (`Vec<T>`, `HashMap<K, V>`, `fmt`, `serde`, `tokio` futures) instantiates structurally identical machine code across independent crates in a workspace or dependency graph.

#### Alpha-Canonicalization Algorithm
Given an unoptimized (or mid-level-normalized) `wz_ir::Function`:
1. **Symbol Decoupling**: Strip crate-local mangling disambiguators and `DefPathHash` suffixes from the function's own name.
2. **Canonical Renaming**: Walk blocks in deterministic RPO and instructions in block order:
   - Rename `BlockId`s to `b0, b1, ...`, `ValueId`s to `v0, v1, ...`, `SlotId`s to `s0, s1, ...`.
   - Record every external reference (called `FuncId`, referenced `DataId`, constant `.rodata` blob) in first-encounter order into an ordered **Symbol Binding Table** `bindings: Vec<ConcreteSymbol>`, replacing each reference inside the canonical IR with its ordinal `ExtRef(0), ExtRef(1), ...` paired with its exact `Signature`/`wz_target::CallingConv`/relocation kind (and content hash for read-only constant globals!).
3. **BLAKE3 Cache Key**:
   ```
   cache_key = BLAKE3(
       "WZ_MONO_WFC6_V1" || compiler_fingerprint || target_triple ||
       cpu_tune || fn.meta.target_features || opt_level || reloc_model ||
       unwind_model || debug_level_mode || canonical_ir_stream ||
       ext_ref_abi_signatures
   )
   ```
4. **Lookup & Instantiation (`wz-runtime::WFC6`)**:
   - **Hit**: Retrieve cached machine-code bytes + relocation template (`RelocTemplate { offset, kind, ext_ref_ordinal, addend }`) + unwind template. Bind `ext_ref_ordinal -> bindings[ordinal]` to emit concrete relocations directly into `wz-obj`, bypassing `wz-opt` and backend codegen completely!
   - **Miss**: Execute full `wz-opt` + backend codegen, verify `RelocTemplate` invertibility (all relocations map cleanly to `bindings` or local labels), and store the template into `WFC6`.
5. **Debug Info Policy**: Under `DebugInfoLevel::None` and `LineTablesOnly` (with remapped file table or line-table bypass), caching is enabled; under `DebugInfoLevel::Full` where distinct crate source spans must be preserved per function, include source-span hash in `cache_key` (or bypass cache when spans differ) so debugger line/variable tables remain 100% accurate.

---

## 6. Verification & Fuzzing Criteria

Every pass in `wz-opt` MUST satisfy all three verification gates before merge:

1. **Structural Verifier Invariant (`verify_each = true`)**:
   - Every pass preserves valid SSA dominance, exact operand types, valid `wz_target::CpuFeatures` subset invariants (`is_subset_of`) on inlines and feature-gated intrinsics, valid `LifetimeStart`/`LifetimeEnd` well-formedness, and valid CFG terminator invariants.
2. **Differential Reference-Interpreter Fuzzing (`>= 10,000` Programs)**:
   - Automated fuzz harness generates **at least 10,000** random and targeted `wz-ir` programs (including wrapping/overflow edge cases, `i128`, IEEE-754 `-0.0`/`NaN`/subnormals, aliasing pointers, nested loops, edit-distance DP recurrences, byte-popcnt loops, early-exit scans, large stack-slot graphs up to 8,192 slots, dense/sparse switches, disjoint-OR bitmasks, and mutual recursion).
   - Executes every program on `wz-ir`'s reference interpreter **before** and **after** each isolated pass AND the full `OptPipeline` across all `OptLevel`s (`Less`, `Default`, `Aggressive`, `Size`, `MinSize`).
   - **Pass Criterion**: **ZERO** semantic mismatches (identical return bits, memory bytes, and deterministic trap/non-trap behavior; defined inputs never turn into traps or different outputs).
3. **Code-Size & Performance Gates**:
   - `-Os`/`-Oz` MUST demonstrate measurable `.text + .rodata` reduction over `-O2` on representative Rust crates (confirming LUT lowering, pre-late bisimulation ICF, and vectorizer/unroller gating work end-to-end).
   - `-O3` with `cold_tier` enabled MUST keep binary size significantly smaller than un-tiered `-O3` while retaining parity on hot-loop microbenchmarks (`PrefixScan`, `carried_values`, 4×16B popcnt, early-exit SIMD scan).
