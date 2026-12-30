//! Global Value Numbering (GVN), dominator-scoped CSE, and memory-versioned
//! redundant load forwarding (`06-wz-opt.md` §3.3).

#[path = "gvn_bool.rs"]
mod gvn_bool;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, AtomicOrder, BlockId, CallTarget, ConstData, EhAux, FuncId, Function, ICmpPred, Inst,
    InstFlags, InstId, Linkage, Module, Opcode, ShuffleMask, SlotId, TypeId, ValueFlags, ValueId,
};

use crate::analysis::alias::{
    BaseObj, alias_decomposed_with_param_safe, alias_with_module_and_param_safe,
    compute_noalias_param_safe, ptr_base_safe_noalias_param,
};
use crate::analysis::{
    AliasResult, AllocatorKind, CfgInfo, DomTree, EffectKind, EscapeKind, FnEffectSummary,
    PtrDecomp, classify_callee_allocator, classify_inst_effect, compute_escape_map, decompose_ptr,
    ptr_base_noescape_slot, ptr_base_slot, ptr_is_heap_alloc,
};
use crate::passes::util::{
    batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
    insert_const_int_at_block_top, insert_const_int_before, mask_bits, remove_phi_incoming,
    replace_use_in_inst, sign_extend_bits,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

/// Dominator-tree-scoped GVN / CSE + redundant load forwarding pass.
pub struct GvnPass;

/// Bounded inline operand storage for `ExprKey::PureOp` so unary/binary/ternary
/// pure instructions require zero heap allocation when hashing or inserting into `expr_table`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum KeyOps {
    Inline([ValueId; 3], u8),
    Heap(Vec<ValueId>),
}

/// Cap on tracked live memory entries per basic block to prevent O(L·S) quadratic alias
/// scans in large blocks while preserving full forwarding across recent memory operations.
const MAX_MEM_STATE: usize = 64;
/// Cap on entries scanned from the first predecessor when intersecting memory states at a
/// multi-predecessor merge block.
const MAX_MERGE_MEM_STATE: usize = 32;
/// Maximum number of fresh `Alloc`/`AllocZeroed` instructions tracked per function in a `u64`
/// escape bitmask for GVN call preservation.
const MAX_TRACKED_HEAP_ALLOCS: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ExprKey {
    ConstInt {
        ty: TypeId,
        bits: u128,
    },
    ConstZero {
        ty: TypeId,
    },
    ConstFloat {
        ty: TypeId,
        bits: u128,
    },
    ConstVec {
        ty: TypeId,
        bytes: [u8; 64],
        len: u8,
    },
    AddrOfSlot {
        slot: u32,
    },
    AddrOfGlobal {
        flags: InstFlags,
        id: u32,
    },
    PureOp {
        op: Opcode,
        ty: TypeId,
        flags: InstFlags,
        aux: u16,
        ops: KeyOps,
        shuffle: Option<ShuffleMask>,
    },
    PureCall {
        callee: FuncId,
        ty: TypeId,
        ops: KeyOps,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum MemConst {
    /// Every byte in `[ptr, ptr + size)` equals `byte` (e.g. `ConstZero`, `ConstInt(_, 0)`, `Memset`).
    FillByte(u8),
    /// Exact little-endian bytes of a byte-aligned `ConstInt` store (`size` in `1..=16`).
    Int { bits: u128, size: u8 },
}

/// Whether an atomic load or store orders no other access, so that what is known about other memory
/// still holds after it.
fn is_relaxed(inst: &Inst) -> bool {
    inst.aux == AtomicOrder::Relaxed as u16 && !inst.flags.contains(InstFlags::VOLATILE)
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct MemEntry {
    pub(crate) ptr: ValueId,
    pub(crate) size: u64,
    pub(crate) ty: TypeId,
    pub(crate) val: ValueId,
    pub(crate) const_mem: Option<MemConst>,
    pub(crate) iid: InstId,
}

enum EdgeFact {
    Bool(ValueId, bool),
    EqConst(ValueId, TypeId, u128),
}

enum WalkEvent {
    Enter(BlockId, Option<EdgeFact>),
    Leave,
}

type KnownConstEntry = (BlockId, TypeId, u128);

/// Thread-local reusable scratch buffers for [`GvnPass`] eliminating ~30 per-function
/// heap allocations/deallocations while keeping 100% deterministic, bit-identical output.
#[derive(Default)]
struct GvnScratch {
    decomp_cache: FxHashMap<ValueId, PtrDecomp>,
    arg_mem_only_memo: FxHashMap<(FuncId, bool), bool>,
    pure_loop_cache: FxHashMap<BlockId, Option<super::gvn_loop_mem::LoopEntryMemInfo>>,
    branch_eq_facts: Vec<(ValueId, TypeId, u128)>,
    expr_table: FxHashMap<ExprKey, ValueId>,
    undo_log: Vec<ExprKey>,
    scope_marks: Vec<usize>,
    div_table: FxHashMap<(bool, TypeId, ValueId, u128), ValueId>,
    div_undo: Vec<(bool, TypeId, ValueId, u128)>,
    div_marks: Vec<usize>,
    divs_to_clear_exact: Vec<ValueId>,
    rems_to_rewrite: Vec<(InstId, TypeId, ValueId, ValueId, u128)>,
    ovf: super::gvn_overflow::OvfGvnState,
    known_bools: FxHashMap<ValueId, bool>,
    bool_undo: Vec<(ValueId, Option<bool>)>,
    bool_marks: Vec<usize>,
    known_consts: FxHashMap<ValueId, KnownConstEntry>,
    const_undo: Vec<(ValueId, Option<KnownConstEntry>)>,
    const_marks: Vec<usize>,
    eq_const_rewrites: Vec<(InstId, ValueId, BlockId, TypeId, u128)>,
    phi_const_rewrites: Vec<(InstId, BlockId, ValueId, BlockId, TypeId, u128)>,
    known_cmps: FxHashMap<ExprKey, bool>,
    cmp_undo: Vec<(ExprKey, Option<bool>)>,
    cmp_marks: Vec<usize>,
    val_to_cmp_key: FxHashMap<ValueId, ExprKey>,
    mem_states: Vec<Option<Vec<MemEntry>>>,
    mem_consumers: Vec<u32>,
    replacements: Vec<Option<ValueId>>,
    dead_insts: Vec<InstId>,
    branches_to_fold: Vec<(BlockId, InstId, BlockId, BlockId)>,
    worklist: Vec<WalkEvent>,
}

impl GvnScratch {
    fn prepare(&mut self, num_blocks: usize, num_vals: usize) {
        self.decomp_cache.clear();
        self.arg_mem_only_memo.clear();
        self.pure_loop_cache.clear();
        self.branch_eq_facts.clear();
        self.expr_table.clear();
        self.undo_log.clear();
        self.scope_marks.clear();
        self.div_table.clear();
        self.div_undo.clear();
        self.div_marks.clear();
        self.divs_to_clear_exact.clear();
        self.rems_to_rewrite.clear();
        self.ovf.clear();
        self.known_bools.clear();
        self.bool_undo.clear();
        self.bool_marks.clear();
        self.known_consts.clear();
        self.const_undo.clear();
        self.const_marks.clear();
        self.eq_const_rewrites.clear();
        self.phi_const_rewrites.clear();
        self.known_cmps.clear();
        self.cmp_undo.clear();
        self.cmp_marks.clear();
        self.val_to_cmp_key.clear();
        self.mem_states.clear();
        self.mem_states.resize(num_blocks, None);
        self.mem_consumers.clear();
        self.mem_consumers.resize(num_blocks, 0);
        self.replacements.clear();
        self.replacements.resize(num_vals, None);
        self.dead_insts.clear();
        self.branches_to_fold.clear();
        self.worklist.clear();
    }

    fn reset_and_trim(&mut self) {
        self.decomp_cache.clear();
        self.arg_mem_only_memo.clear();
        self.pure_loop_cache.clear();
        self.branch_eq_facts.clear();
        self.expr_table.clear();
        self.undo_log.clear();
        self.scope_marks.clear();
        self.div_table.clear();
        self.div_undo.clear();
        self.div_marks.clear();
        self.divs_to_clear_exact.clear();
        self.rems_to_rewrite.clear();
        self.ovf.reset_and_trim();
        self.known_bools.clear();
        self.bool_undo.clear();
        self.bool_marks.clear();
        self.known_consts.clear();
        self.const_undo.clear();
        self.const_marks.clear();
        self.eq_const_rewrites.clear();
        self.phi_const_rewrites.clear();
        self.known_cmps.clear();
        self.cmp_undo.clear();
        self.cmp_marks.clear();
        self.val_to_cmp_key.clear();
        self.mem_states.clear();
        self.mem_consumers.clear();
        self.replacements.clear();
        self.dead_insts.clear();
        self.branches_to_fold.clear();
        self.worklist.clear();

        const MAX_MAP_KEEP: usize = 4096;
        const MAX_VEC_KEEP: usize = 8192;
        if self.decomp_cache.capacity() > MAX_MAP_KEEP {
            self.decomp_cache = FxHashMap::default();
        }
        if self.arg_mem_only_memo.capacity() > MAX_MAP_KEEP {
            self.arg_mem_only_memo = FxHashMap::default();
        }
        if self.pure_loop_cache.capacity() > MAX_MAP_KEEP {
            self.pure_loop_cache = FxHashMap::default();
        }
        if self.expr_table.capacity() > MAX_MAP_KEEP {
            self.expr_table = FxHashMap::default();
        }
        if self.div_table.capacity() > MAX_MAP_KEEP {
            self.div_table = FxHashMap::default();
        }
        if self.known_bools.capacity() > MAX_MAP_KEEP {
            self.known_bools = FxHashMap::default();
        }
        if self.known_consts.capacity() > MAX_MAP_KEEP {
            self.known_consts = FxHashMap::default();
        }
        if self.known_cmps.capacity() > MAX_MAP_KEEP {
            self.known_cmps = FxHashMap::default();
        }
        if self.val_to_cmp_key.capacity() > MAX_MAP_KEEP {
            self.val_to_cmp_key = FxHashMap::default();
        }
        if self.replacements.capacity() > MAX_VEC_KEEP {
            self.replacements = Vec::new();
        }
        if self.mem_states.capacity() > MAX_VEC_KEEP {
            self.mem_states = Vec::new();
        }
        if self.undo_log.capacity() > MAX_VEC_KEEP {
            self.undo_log = Vec::new();
        }
        if self.worklist.capacity() > MAX_VEC_KEEP {
            self.worklist = Vec::new();
        }
    }
}

std::thread_local! {
    static GVN_SCRATCH_TLS: std::cell::RefCell<GvnScratch> =
        std::cell::RefCell::new(GvnScratch::default());
}

struct GvnScratchGuard(Option<GvnScratch>);

impl GvnScratchGuard {
    #[inline]
    fn take() -> Self {
        let s = GVN_SCRATCH_TLS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        Self(Some(s))
    }

    #[inline]
    fn get_mut(&mut self) -> &mut GvnScratch {
        self.0.as_mut().unwrap()
    }
}

impl Drop for GvnScratchGuard {
    fn drop(&mut self) {
        if let Some(mut s) = self.0.take() {
            s.reset_and_trim();
            GVN_SCRATCH_TLS.with(|cell| {
                *cell.borrow_mut() = s;
            });
        }
    }
}

impl FunctionPass for GvnPass {
    fn name(&self) -> &'static str {
        "gvn"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let has_alloc_call = module.is_some_and(|m| {
            func.aux_calls.iter().any(|cd| {
                matches!(
                    cd.target,
                    CallTarget::Direct(callee)
                        if matches!(
                            classify_callee_allocator(m, callee),
                            Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                        )
                )
            })
        });

        // Fused single pre-scan: detects div/rem hoisting candidates, memory/call ops
        // (to skip escape/noalias analyses on pure functions), and tiny single-block
        // fast-skip without scanning the function multiple times.
        let mut has_div_rem = false;
        let mut has_mem_op = false;
        if func.blocks.len() == 1 {
            let mut non_trivial = 0usize;
            let mut const_count = 0usize;
            let mut has_zero_or_one_const = false;
            let mut has_alg_id_op = false;
            let mut seen_ops: [Option<Opcode>; 3] = [None; 3];
            let mut has_dup_or_store = false;
            for iid in func.block_insts(BlockId::new(0)) {
                let inst = &func.insts[iid.index()];
                let op = inst.op;
                if matches!(op, Opcode::UDiv | Opcode::SDiv | Opcode::URem | Opcode::SRem) {
                    has_div_rem = true;
                }
                if matches!(
                    op,
                    Opcode::Load
                        | Opcode::Store
                        | Opcode::Call
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::Invoke
                        | Opcode::Memcpy
                        | Opcode::Memset
                        | Opcode::Memmove
                        | Opcode::AtomicLoad
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                        | Opcode::VecMaskedLoad
                        | Opcode::VecMaskedStore
                        | Opcode::Fence
                        | Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::MemGrow | Opcode::AtomicWait | Opcode::AtomicNotify | Opcode::SveOp | Opcode::VaStart
                ) {
                    has_mem_op = true;
                }
                if op.is_terminator()
                    || matches!(op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                {
                    continue;
                }
                if matches!(
                    op,
                    Opcode::ConstInt
                        | Opcode::ConstFloat
                        | Opcode::ConstZero
                        | Opcode::ConstUndef
                        | Opcode::ConstPoison
                        | Opcode::ConstVec
                ) {
                    const_count += 1;
                    if const_count >= 2 {
                        has_dup_or_store = true;
                    }
                    if op == Opcode::ConstZero
                        || (op == Opcode::ConstInt
                            && func
                                .aux_consts
                                .get(inst.aux as usize)
                                .is_some_and(|v| matches!(v, wz_ir::ConstData::Int(0 | 1))))
                    {
                        has_zero_or_one_const = true;
                    }
                    continue;
                }
                if op == Opcode::Store {
                    has_dup_or_store = true;
                    continue;
                }
                if matches!(
                    op,
                    Opcode::Add
                        | Opcode::Sub
                        | Opcode::Mul
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::Shl
                        | Opcode::LShr
                        | Opcode::AShr
                ) {
                    has_alg_id_op = true;
                }
                if non_trivial < 4 {
                    if seen_ops[..non_trivial].contains(&Some(op)) {
                        has_dup_or_store = true;
                    } else if non_trivial < 3 {
                        seen_ops[non_trivial] = Some(op);
                        non_trivial += 1;
                    } else {
                        non_trivial = 4;
                    }
                }
            }
            if !(has_div_rem
                || has_alloc_call
                || non_trivial >= 4
                || has_dup_or_store
                || (has_zero_or_one_const && has_alg_id_op))
            {
                return Ok(PreservedAnalyses::ALL);
            }
        } else {
            'scan: for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let op = func.insts[iid.index()].op;
                    if !has_div_rem
                        && matches!(op, Opcode::UDiv | Opcode::SDiv | Opcode::URem | Opcode::SRem)
                    {
                        has_div_rem = true;
                    }
                    if !has_mem_op
                        && matches!(
                            op,
                            Opcode::Load
                                | Opcode::Store
                                | Opcode::Call
                                | Opcode::IndirectCall
                                | Opcode::TailCall
                                | Opcode::Invoke
                                | Opcode::Memcpy
                                | Opcode::Memset
                                | Opcode::Memmove
                                | Opcode::AtomicLoad
                                | Opcode::AtomicStore
                                | Opcode::AtomicRmw
                                | Opcode::AtomicCmpXchg
                                | Opcode::VecMaskedLoad
                                | Opcode::VecMaskedStore
                                | Opcode::Fence
                                | Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::MemGrow | Opcode::AtomicWait | Opcode::AtomicNotify | Opcode::SveOp | Opcode::VaStart
                        )
                    {
                        has_mem_op = true;
                    }
                    if has_div_rem && has_mem_op {
                        break 'scan;
                    }
                }
            }
        }

        // Pre-pass: if `URem(x, C)` / `SRem(x, C)` precedes `UDiv(x, C)` / `SDiv(x, C)`
        // in the same basic block with a safe non-zero non-pow2 constant divisor, move
        // the pure division before the remainder so dominator-scoped GVN rewrites the
        // remainder to `x - q * C`.
        let hoisted_div = if has_div_rem {
            hoist_same_block_div_before_rem(func)
        } else {
            false
        };

        let (cfg_info, dom, effects) = analyses.cfg_dom_effects(func);
        let hoisted_shared = super::gvn_side_block::hoist_shared(func, cfg_info);
        let hoisted_div = hoisted_div
            | (has_div_rem && super::gvn_div_rem::hoist_to_remainders(func, cfg_info, dom));
        let skip_mem_analyses = !has_mem_op;
        let escapes = if skip_mem_analyses {
            Vec::new()
        } else {
            compute_escape_map(func, effects)
        };
        let param_safe = if skip_mem_analyses {
            Vec::new()
        } else {
            compute_noalias_param_safe(func, effects)
        };
        let heap_escapes = if has_alloc_call {
            compute_heap_alloc_escapes(func, module, effects)
        } else {
            FxHashMap::default()
        };
        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let mut pre_cfg_changed = false;
        let mut scratch_guard = GvnScratchGuard::take();
        let scratch = scratch_guard.get_mut();
        scratch.prepare(func.blocks.len(), func.values.len());
        let GvnScratch {
            decomp_cache,
            arg_mem_only_memo,
            pure_loop_cache,
            branch_eq_facts,
            expr_table,
            undo_log,
            scope_marks,
            div_table,
            div_undo,
            div_marks,
            divs_to_clear_exact,
            rems_to_rewrite,
            ovf,
            known_bools,
            bool_undo,
            bool_marks,
            known_consts,
            const_undo,
            const_marks,
            eq_const_rewrites,
            phi_const_rewrites,
            known_cmps,
            cmp_undo,
            cmp_marks,
            val_to_cmp_key,
            mem_states,
            mem_consumers,
            replacements,
            dead_insts,
            branches_to_fold,
            worklist,
        } = scratch;

        let mut select_use_rewrites: Vec<(InstId, ValueId, ValueId)> = Vec::new();
        worklist.push(WalkEvent::Enter(BlockId::new(0), None));

        while let Some(ev) = worklist.pop() {
            match ev {
                WalkEvent::Leave => {
                    if let Some(mark) = scope_marks.pop() {
                        while undo_log.len() > mark {
                            if let Some(key) = undo_log.pop() {
                                expr_table.remove(&key);
                            }
                        }
                    }
                    if let Some(mark) = div_marks.pop() {
                        while div_undo.len() > mark {
                            if let Some(key) = div_undo.pop() {
                                div_table.remove(&key);
                            }
                        }
                    }
                    ovf.leave_scope();
                    if let Some(mark) = bool_marks.pop() {
                        while bool_undo.len() > mark {
                            if let Some((v, prev)) = bool_undo.pop() {
                                match prev {
                                    Some(b) => {
                                        known_bools.insert(v, b);
                                    }
                                    None => {
                                        known_bools.remove(&v);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(mark) = const_marks.pop() {
                        while const_undo.len() > mark {
                            if let Some((v, prev)) = const_undo.pop() {
                                match prev {
                                    Some(entry) => {
                                        known_consts.insert(v, entry);
                                    }
                                    None => {
                                        known_consts.remove(&v);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(mark) = cmp_marks.pop() {
                        while cmp_undo.len() > mark {
                            if let Some((k, prev)) = cmp_undo.pop() {
                                match prev {
                                    Some(b) => {
                                        known_cmps.insert(k, b);
                                    }
                                    None => {
                                        known_cmps.remove(&k);
                                    }
                                }
                            }
                        }
                    }
                }
                WalkEvent::Enter(bb, edge_pred) => {
                    scope_marks.push(undo_log.len());
                    div_marks.push(div_undo.len());
                    ovf.enter_scope();
                    bool_marks.push(bool_undo.len());
                    const_marks.push(const_undo.len());
                    cmp_marks.push(cmp_undo.len());

                    match edge_pred {
                        Some(EdgeFact::Bool(cond, truth)) => {
                            gvn_bool::record_peeled_bool_facts(
                                func,
                                replacements,
                                cond,
                                truth,
                                known_bools,
                                bool_undo,
                                val_to_cmp_key,
                                known_cmps,
                                cmp_undo,
                            );
                            branch_eq_facts.clear();
                            extract_branch_eq_consts(
                                func,
                                replacements,
                                cond,
                                truth,
                                branch_eq_facts,
                            );
                            for &(eq_key, ty, eq_val) in branch_eq_facts.iter() {
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    known_consts.entry(eq_key)
                                {
                                    e.insert((bb, ty, eq_val));
                                    const_undo.push((eq_key, None));
                                }
                            }
                        }
                        Some(EdgeFact::EqConst(key, ty, case_val)) => {
                            branch_eq_facts.clear();
                            push_peeled_ext_eq_const(
                                func,
                                replacements,
                                key,
                                ty,
                                case_val,
                                branch_eq_facts,
                            );
                            for &(eq_key, eq_ty, eq_val) in branch_eq_facts.iter() {
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    known_consts.entry(eq_key)
                                {
                                    e.insert((bb, eq_ty, eq_val));
                                    const_undo.push((eq_key, None));
                                }
                            }
                        }
                        None => {}
                    }

                    // Inherit memory forwarding state from immediate dominator when `idom` is the
                    // sole CFG predecessor, intersect predecessor exit states at small acyclic
                    // merge blocks (`2 <= preds.len() <= 8`), or preserve non-backedge
                    // preheader memory state across pure read-only single-entry loop headers.
                    // Move out of `mem_states[p]` on its final consumer to avoid cloning/retaining.
                    let preds = cfg_info.preds(bb);
                    let mut mem_state = match (preds, dom.idom(bb)) {
                        ([single_pred], Some(idom)) if *single_pred == idom => {
                            take_or_clone_mem_state(
                                mem_states,
                                mem_consumers,
                                *single_pred,
                            )
                        }
                        _ if (2..=12).contains(&preds.len()) && preds.iter().all(|&p| !dom.dominates(bb, p)) => {
                            let pre = super::gvn_load_pre::try_merge_load_pre(
                                func, module, cfg_info, dom, decomp_cache, ptr_bytes, bb, preds, mem_states, replacements, dead_insts, branches_to_fold, &mut pre_cfg_changed,
                            );
                            let mut st = intersect_pred_mem_states(
                                func, dom, decomp_cache, bb, preds, mem_states, mem_consumers,
                            );
                            st.extend(pre);
                            st
                        }
                        _ if preds.iter().any(|&p| dom.dominates(bb, p)) => {
                            if let Some(info) = super::gvn_loop_mem::analyze_loop_entry_mem(
                                func,
                                cfg_info,
                                dom,
                                effects,
                                ptr_bytes,
                                bb,
                                pure_loop_cache,
                            ) {
                                let mut inherited = if let [single_ph] = info.preheaders.as_slice()
                                {
                                    let mut inh = take_or_clone_mem_state(
                                        mem_states,
                                        mem_consumers,
                                        *single_ph,
                                    );
                                    inh.retain(|entry| {
                                        ((entry.val.is_valid()
                                            && val_dominates_block(func, dom, entry.val, bb))
                                            || (entry.val.is_invalid()
                                                && entry.const_mem.is_some()))
                                            && val_dominates_block(func, dom, entry.ptr, bb)
                                    });
                                    inh
                                } else {
                                    intersect_pred_mem_states(
                                        func,
                                        dom,
                                        decomp_cache,
                                        bb,
                                        &info.preheaders,
                                        mem_states,
                                        mem_consumers,
                                    )
                                };
                                super::gvn_loop_mem::filter_and_seed_loop_mem_state(
                                    func,
                                    module,
                                    dom,
                                    &escapes,
                                    &param_safe,
                                    decomp_cache,
                                    bb,
                                    &info,
                                    &mut inherited,
                                );
                                inherited
                            } else {
                                Vec::new()
                            }
                        }
                        _ => Vec::new(),
                    };

                    let mut outgoing_branch: Option<(ValueId, BlockId, BlockId)> = None;
                    let mut outgoing_switch: Option<(ValueId, TypeId, BlockId, u16)> = None;
                    let mut seen_phis = Vec::new();
                    let mut next_inst = func.blocks[bb.index()].first_inst;
                    while next_inst.is_valid() {
                        let inst_id = next_inst;
                        next_inst = func.inst_links[inst_id.index()].next;
                        let inst = func.insts[inst_id.index()];

                        // 1. Fold trivial or duplicate same-block Phi nodes.
                        if inst.op == Opcode::Phi {
                            if let Some(unique) = trivial_phi_value(
                                func, cfg_info, dom, bb, &inst, replacements, expr_table,
                            ) && inst.result.is_valid()
                            {
                                replacements[inst.result.index()] = Some(unique);
                                dead_insts.push(inst_id);
                            } else if let Some(dup) = super::gvn_loop_mem::dedup_identical_phi(
                                func, &inst, replacements, &mut seen_phis,
                            ) {
                                replacements[inst.result.index()] = Some(dup);
                                dead_insts.push(inst_id);
                            } else if !known_consts.is_empty() {
                                func.for_each_phi_incoming(&inst, |inc_pred, raw_v| {
                                    let vr = resolve_val(replacements, raw_v);
                                    if let Some(&(dom_root, ty, c)) = known_consts.get(&vr)
                                        && dom.dominates(dom_root, inc_pred)
                                    {
                                        phi_const_rewrites
                                            .push((inst_id, inc_pred, vr, dom_root, ty, c));
                                    }
                                });
                            }
                            continue;
                        }

                        // Record dominated `Switch`-case equality constant rewrites and
                        // dominated `Select` use-site rewrites for non-Phi uses.
                        if !known_consts.is_empty() {
                            for_each_inst_value_use(func, &inst, |u| {
                                let ur = resolve_val(replacements, u);
                                if let Some(&(dom_root, ty, c)) = known_consts.get(&ur) {
                                    eq_const_rewrites.push((inst_id, ur, dom_root, ty, c));
                                }
                            });
                        }
                        gvn_bool::record_dominated_select_uses(
                            func, inst_id, &inst, replacements, known_bools, known_consts,
                            val_to_cmp_key, known_cmps, &mut select_use_rewrites,
                        );

                        // 1b. Fold dominated Select or Branch using dominating branch predicates.
                        if inst.op == Opcode::Select && inst.result.is_valid() {
                            let ops = func.inst_raw_operands(&inst);
                            if ops.len() >= 3 {
                                let c = resolve_val(replacements, ValueId::new(ops[0]));
                                if let Some(truth) = gvn_bool::lookup_peeled_known_bool(
                                    func,
                                    replacements,
                                    c,
                                    known_bools,
                                    known_consts,
                                    val_to_cmp_key,
                                    known_cmps,
                                ) {
                                    let chosen = resolve_val(
                                        replacements,
                                        ValueId::new(if truth { ops[1] } else { ops[2] }),
                                    );
                                    replacements[inst.result.index()] = Some(chosen);
                                    dead_insts.push(inst_id);
                                    continue;
                                }
                            }
                        }
                        if inst.op == Opcode::Branch {
                            let ops = func.inst_raw_operands(&inst);
                            if ops.len() >= 3 {
                                let c = resolve_val(replacements, ValueId::new(ops[0]));
                                let then_bb = BlockId::new(ops[1]);
                                let else_bb = BlockId::new(ops[2]);
                                if let Some(truth) = gvn_bool::lookup_peeled_known_bool(
                                    func,
                                    replacements,
                                    c,
                                    known_bools,
                                    known_consts,
                                    val_to_cmp_key,
                                    known_cmps,
                                ) {
                                    let (taken, not_taken) = if truth {
                                        (then_bb, else_bb)
                                    } else {
                                        (else_bb, then_bb)
                                    };
                                    branches_to_fold.push((bb, inst_id, taken, not_taken));
                                } else if then_bb != else_bb {
                                    outgoing_branch = Some((c, then_bb, else_bb));
                                }
                            }
                            continue;
                        }
                        if inst.op == Opcode::Switch {
                            let ops = func.inst_raw_operands(&inst);
                            if ops.len() >= 2 {
                                let key = resolve_val(replacements, ValueId::new(ops[0]));
                                let default_bb = BlockId::new(ops[1]);
                                if const_int_of(func, key).is_none()
                                    && let Some(key_ty) = func.value_type(key)
                                    && key_ty.int_bits().is_some()
                                {
                                    outgoing_switch = Some((key, key_ty, default_bb, inst.aux));
                                }
                            }
                            continue;
                        }

                        // 2. Memory-versioned load forwarding & store/barrier invalidation.
                        match inst.op {
                            Opcode::Load => {
                                if inst.result.is_valid() && replacements[inst.result.index()].is_some() {
                                    continue;
                                }
                                if inst.flags.contains(InstFlags::VOLATILE) {
                                    mem_state.clear();
                                    continue;
                                }
                                let ops = func.inst_raw_operands(&inst);
                                if let Some(&ptr_raw) = ops.first()
                                    && inst.result.is_valid()
                                    && let Some(res_ty) = func.value_type(inst.result)
                                    && let Some(size) = res_ty.byte_size(ptr_bytes)
                                {
                                    let ptr = resolve_val(replacements, ValueId::new(ptr_raw));
                                    let size_u64 = u64::from(size);
                                    if !mem_state.is_empty() {
                                        ensure_decomp(decomp_cache, func, module, ptr);
                                    }
                                    if let Some(found) = mem_state.iter().rev().find(|e| {
                                        e.val.is_valid()
                                            && e.ty == res_ty
                                            && ((e.ptr == ptr && e.size == size_u64)
                                                || alias_cached(
                                                    func,
                                                    module,
                                                    &escapes,
                                                    &param_safe,
                                                    decomp_cache,
                                                    ptr,
                                                    size_u64,
                                                    e.ptr,
                                                    e.size,
                                                ) == AliasResult::MustAlias)
                                    }) {
                                        replacements[inst.result.index()] = Some(found.val);
                                        dead_insts.push(inst_id);
                                    } else if let Some(new_val) = try_forward_mem_const(
                                        func,
                                        decomp_cache,
                                        inst_id,
                                        ptr,
                                        res_ty,
                                        size_u64,
                                        &mem_state,
                                    ) {
                                        if replacements.len() < func.values.len() {
                                            replacements.resize(func.values.len(), None);
                                        }
                                        replacements[inst.result.index()] = Some(new_val);
                                        dead_insts.push(inst_id);
                                    } else {
                                        ensure_decomp(decomp_cache, func, module, ptr);
                                        if mem_state.len() >= MAX_MEM_STATE {
                                            mem_state.drain(..MAX_MEM_STATE / 4);
                                        }
                                        mem_state.push(MemEntry {
                                            ptr,
                                            size: size_u64,
                                            ty: res_ty,
                                            val: inst.result,
                                            const_mem: None,
                                            iid: inst_id,
                                        });
                                    }
                                }
                                continue;
                            }
                            Opcode::Store => {
                                if inst.flags.contains(InstFlags::VOLATILE) {
                                    mem_state.clear();
                                    continue;
                                }
                                let ops = func.inst_raw_operands(&inst);
                                if ops.len() >= 2 {
                                    let ptr = resolve_val(replacements, ValueId::new(ops[0]));
                                    let val = resolve_val(replacements, ValueId::new(ops[1]));
                                    if let Some(val_ty) = func.value_type(val)
                                        && let Some(size) = val_ty.byte_size(ptr_bytes)
                                    {
                                        let size_u64 = u64::from(size);
                                        ensure_decomp(decomp_cache, func, module, ptr);
                                        mem_state.retain(|e| {
                                            e.ptr != ptr
                                                && (crate::analysis::alias::ptr_base_readonly_noalias_param(func, e.ptr).is_some()
                                                    || crate::analysis::scoped_noalias(func, inst_id, e.iid)
                                                    || alias_cached(func, module, &escapes, &param_safe, decomp_cache, ptr, size_u64, e.ptr, e.size) == AliasResult::NoAlias)
                                        });
                                        if mem_state.len() >= MAX_MEM_STATE {
                                            mem_state.drain(..MAX_MEM_STATE / 4);
                                        }
                                        mem_state.push(MemEntry {
                                            ptr,
                                            size: size_u64,
                                            ty: val_ty,
                                            val,
                                            const_mem: mem_const_of(func, val, size_u64),
                                            iid: inst_id,
                                        });
                                    } else {
                                        mem_state.clear();
                                    }
                                } else {
                                    mem_state.clear();
                                }
                                continue;
                            }
                            Opcode::Call | Opcode::Invoke => {
                                let callee_sum = func
                                    .aux_calls
                                    .get(inst.aux as usize)
                                    .and_then(|cd| match cd.target {
                                        CallTarget::Direct(callee) => {
                                            effects.and_then(|m| m.get(&callee))
                                        }
                                        _ => None,
                                    });
                                if let Some(sum) = callee_sum {
                                    if sum.readonly {
                                        // Readonly/readnone calls cannot modify caller memory.
                                        // Pure (`readnone + nounwind + willreturn`) direct calls
                                        // with identical resolved arguments can be CSE'd directly.
                                        if inst.op == Opcode::Call
                                            && inst.result.is_valid()
                                            && sum.readnone
                                            && sum.nounwind
                                            && sum.willreturn
                                            && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                                            && cd.funclet.is_none()
                                            && let CallTarget::Direct(callee) = cd.target
                                            && let Some(ty) = func.value_type(inst.result)
                                        {
                                            let raw_ops = func.inst_raw_operands(&inst);
                                            let key_ops = if raw_ops.len() <= 3 {
                                                let mut arr = [ValueId::INVALID; 3];
                                                for (k, &w) in raw_ops.iter().enumerate() {
                                                    arr[k] = resolve_val(replacements, ValueId::new(w));
                                                }
                                                KeyOps::Inline(arr, raw_ops.len() as u8)
                                            } else {
                                                KeyOps::Heap(
                                                    raw_ops
                                                        .iter()
                                                        .map(|&w| resolve_val(replacements, ValueId::new(w)))
                                                        .collect(),
                                                )
                                            };
                                            let key = ExprKey::PureCall {
                                                callee,
                                                ty,
                                                ops: key_ops,
                                            };
                                            if let Some(&leader) = expr_table.get(&key) {
                                                replacements[inst.result.index()] = Some(leader);
                                                dead_insts.push(inst_id);
                                            } else {
                                                expr_table.insert(key.clone(), inst.result);
                                                undo_log.push(key);
                                            }
                                        }
                                    } else if matches!(
                                        sum.alloc_kind,
                                        Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                                    ) {
                                        // Extern fresh allocations take no pointer args and cannot
                                        // modify non-captured (`NoEscape`/`ArgEscape`) slots,
                                        // distinct live heap allocs, or safe `NO_ALIAS` params.
                                        mem_state.retain(|e| {
                                            ptr_base_slot(func, e.ptr).is_some_and(|s| matches!(escapes.get(s.index()).copied(), Some(EscapeKind::NoEscape | EscapeKind::ArgEscape)))
                                                || ptr_is_heap_alloc(func, module, e.ptr)
                                                || crate::analysis::alias::ptr_base_readonly_noalias_param(func, e.ptr).is_some()
                                                || ptr_base_safe_noalias_param(func, &param_safe, e.ptr).is_some()
                                        });
                                    } else if matches!(
                                        sum.alloc_kind,
                                        Some(AllocatorKind::Dealloc | AllocatorKind::Realloc)
                                    ) {
                                        let ops = func.inst_raw_operands(&inst);
                                        let arg0_idx = if inst.op == Opcode::Invoke { 2 } else { 0 };
                                        let freed_ptr = ops
                                            .get(arg0_idx)
                                            .map(|&w| resolve_val(replacements, ValueId::new(w)));
                                        if let Some(fp) = freed_ptr {
                                            ensure_decomp(decomp_cache, func, module, fp);
                                        }
                                        mem_state.retain(|e| {
                                            ptr_base_noescape_slot(func, &escapes, e.ptr).is_some()
                                                || crate::analysis::alias::ptr_base_readonly_noalias_param(func, e.ptr).is_some()
                                                || ((ptr_base_slot(func, e.ptr).is_some_and(|s| escapes.get(s.index()).copied() == Some(EscapeKind::ArgEscape))
                                                    || ptr_is_heap_alloc(func, module, e.ptr)
                                                    || ptr_base_safe_noalias_param(func, &param_safe, e.ptr).is_some())
                                                    && freed_ptr.is_some_and(|fp| {
                                                        alias_cached(func, module, &escapes, &param_safe, decomp_cache, fp, 0, e.ptr, e.size) == AliasResult::NoAlias
                                                    }))
                                        });
                                    } else {
                                        let ops = func.inst_raw_operands(&inst);
                                        let args = if inst.op == Opcode::Invoke {
                                            ops.get(2..).unwrap_or(&[])
                                        } else {
                                            ops
                                        };
                                        if !mem_state.is_empty() {
                                            for &w in args {
                                                let av = resolve_val(replacements, ValueId::new(w));
                                                if func.value_type(av) == Some(TypeId::PTR) {
                                                    ensure_decomp(decomp_cache, func, module, av);
                                                }
                                            }
                                        }
                                        let callee_arg_mem_only = if !mem_state.is_empty()
                                            && let Some(m) = module
                                            && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                                            && let CallTarget::Direct(callee) = cd.target
                                        {
                                            let mut visiting = FxHashSet::default();
                                            let mut hit_cycle = false;
                                            callee_is_arg_mem_only(
                                                callee,
                                                func.id,
                                                m,
                                                effects,
                                                arg_mem_only_memo,
                                                &mut visiting,
                                                &mut hit_cycle,
                                                4,
                                                inst.op == Opcode::Call,
                                            )
                                        } else {
                                            false
                                        };
                                        mem_state.retain(|e| {
                                            let heap_esc = ptr_base_tracked_heap_alloc(
                                                func,
                                                &heap_escapes,
                                                e.ptr,
                                            );
                                            ptr_base_noescape_slot(func, &escapes, e.ptr).is_some()
                                                || crate::analysis::alias::ptr_base_readonly_noalias_param(func, e.ptr).is_some()
                                                || heap_esc == Some(EscapeKind::NoEscape)
                                                || ((callee_arg_mem_only
                                                    || ptr_base_slot(func, e.ptr).is_some_and(|s| {
                                                        escapes.get(s.index()).copied()
                                                            == Some(EscapeKind::ArgEscape)
                                                    })
                                                    || ptr_base_safe_noalias_param(
                                                        func,
                                                        &param_safe,
                                                        e.ptr,
                                                    )
                                                    .is_some()
                                                    || heap_esc == Some(EscapeKind::ArgEscape))
                                                    && args.iter().enumerate().all(|(idx, &w)| {
                                                        let av = resolve_val(
                                                            replacements,
                                                            ValueId::new(w),
                                                        );
                                                        if func.value_type(av) != Some(TypeId::PTR)
                                                        {
                                                            return true;
                                                        }
                                                        match sum
                                                            .param_write_end
                                                            .get(idx)
                                                            .copied()
                                                            .flatten()
                                                        {
                                                            Some(0) => true,
                                                            Some(w_end) => {
                                                                alias_cached(
                                                                    func,
                                                                    module,
                                                                    &escapes,
                                                                    &param_safe,
                                                                    decomp_cache,
                                                                    e.ptr,
                                                                    e.size,
                                                                    av,
                                                                    w_end,
                                                                ) == AliasResult::NoAlias
                                                            }
                                                            None => {
                                                                alias_cached(
                                                                    func,
                                                                    module,
                                                                    &escapes,
                                                                    &param_safe,
                                                                    decomp_cache,
                                                                    e.ptr,
                                                                    e.size,
                                                                    av,
                                                                    0,
                                                                ) == AliasResult::NoAlias
                                                            }
                                                        }
                                                    }))
                                        });
                                    }
                                } else {
                                    let ops = func.inst_raw_operands(&inst);
                                    let args = if inst.op == Opcode::Invoke {
                                        ops.get(2..).unwrap_or(&[])
                                    } else {
                                        ops
                                    };
                                    if !mem_state.is_empty() {
                                        for &w in args {
                                            let av = resolve_val(replacements, ValueId::new(w));
                                            if func.value_type(av) == Some(TypeId::PTR) {
                                                ensure_decomp(decomp_cache, func, module, av);
                                            }
                                        }
                                    }
                                    mem_state.retain(|e| {
                                        let heap_esc = ptr_base_tracked_heap_alloc(
                                            func,
                                            &heap_escapes,
                                            e.ptr,
                                        );
                                        ptr_base_noescape_slot(func, &escapes, e.ptr).is_some()
                                            || heap_esc == Some(EscapeKind::NoEscape)
                                            || ((ptr_base_slot(func, e.ptr).is_some_and(|s| {
                                                escapes.get(s.index()).copied()
                                                    == Some(EscapeKind::ArgEscape)
                                            }) || ptr_base_safe_noalias_param(
                                                func,
                                                &param_safe,
                                                e.ptr,
                                            )
                                            .is_some()
                                                || heap_esc == Some(EscapeKind::ArgEscape))
                                                && args.iter().all(|&w| {
                                                    let av =
                                                        resolve_val(replacements, ValueId::new(w));
                                                    func.value_type(av) != Some(TypeId::PTR)
                                                        || alias_cached(
                                                            func,
                                                            module,
                                                            &escapes,
                                                            &param_safe,
                                                            decomp_cache,
                                                            e.ptr,
                                                            e.size,
                                                            av,
                                                            0,
                                                        ) == AliasResult::NoAlias
                                                }))
                                    });
                                }
                                continue;
                            }
                            Opcode::IndirectCall | Opcode::TailCall => {
                                mem_state.retain(|e| {
                                    ptr_base_noescape_slot(func, &escapes, e.ptr).is_some()
                                        || crate::analysis::alias::ptr_base_readonly_noalias_param(func, e.ptr).is_some()
                                });
                                continue;
                            }
                            Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                                let ops = func.inst_raw_operands(&inst);
                                if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 {
                                    mem_state.clear();
                                } else {
                                    let dst = resolve_val(replacements, ValueId::new(ops[0]));
                                    let len_v = resolve_val(replacements, ValueId::new(ops[2]));
                                    let len_const = const_int_of(func, len_v);
                                    if len_const.is_some_and(|(c, _)| c == 0) {
                                        continue;
                                    }
                                    let len_opt =
                                        len_const.and_then(|(c, _)| u64::try_from(c).ok());
                                    let len_alias = len_opt.unwrap_or(0);
                                    ensure_decomp(decomp_cache, func, module, dst);
                                    mem_state.retain(|e| {
                                        crate::analysis::alias::ptr_base_readonly_noalias_param(func, e.ptr).is_some()
                                            || crate::analysis::scoped_noalias(func, inst_id, e.iid)
                                            || alias_cached(func, module, &escapes, &param_safe, decomp_cache, dst, len_alias, e.ptr, e.size) == AliasResult::NoAlias
                                    });
                                    if inst.op == Opcode::Memset
                                        && let Some(len_u64) = len_opt
                                        && len_u64 > 0
                                        && let Some((fill_bits, _)) = const_int_of(
                                            func,
                                            resolve_val(replacements, ValueId::new(ops[1])),
                                        )
                                    {
                                        if mem_state.len() >= MAX_MEM_STATE {
                                            mem_state.drain(..MAX_MEM_STATE / 4);
                                        }
                                        mem_state.push(MemEntry {
                                            ptr: dst,
                                            size: len_u64,
                                            ty: TypeId::VOID,
                                            val: ValueId::INVALID,
                                            const_mem: Some(MemConst::FillByte(
                                                (fill_bits & 0xFF) as u8,
                                            )),
                                            iid: inst_id,
                                        });
                                    }
                                }
                                continue;
                            }
                            Opcode::InlineAsm | Opcode::InlineAsmBr if is_readonly_no_unwind_inline_asm(func, &inst) => {
                                continue;
                            }
                            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                                if let Some(&slot_raw) = func.inst_raw_operands(&inst).first() {
                                    let s = SlotId::new(slot_raw);
                                    mem_state.retain(|e| {
                                        let Some(d) = decomp_cache.get(&e.ptr) else {
                                            return false;
                                        };
                                        match d.base {
                                            BaseObj::Slot(es) => es != s,
                                            BaseObj::GlobalData(_)
                                            | BaseObj::GlobalFunc(_)
                                            | BaseObj::Param(_)
                                            | BaseObj::HeapAlloc(_) | BaseObj::HeapCache(_, _) => true,
                                            BaseObj::Value(v) => super::gvn_loop_mem::value_misses_slot(func, &escapes, s, v),
                                        }
                                    });
                                } else {
                                    mem_state.clear();
                                }
                                continue;
                            }
                            Opcode::AtomicLoad if is_relaxed(&inst) => continue,
                            Opcode::AtomicStore if is_relaxed(&inst) => {
                                let ops = func.inst_raw_operands(&inst);
                                let size = func.value_type(ValueId::new(ops[1])).and_then(|ty| ty.byte_size(ptr_bytes));
                                let dst = resolve_val(replacements, ValueId::new(ops[0]));
                                ensure_decomp(decomp_cache, func, module, dst);
                                mem_state.retain(|e| {
                                    crate::analysis::alias::ptr_base_readonly_noalias_param(func, e.ptr).is_some()
                                        || crate::analysis::scoped_noalias(func, inst_id, e.iid)
                                        || alias_cached(func, module, &escapes, &param_safe, decomp_cache, dst, size.map_or(0, u64::from), e.ptr, e.size) == AliasResult::NoAlias
                                });
                                continue;
                            }
                            Opcode::AtomicLoad
                            | Opcode::AtomicStore
                            | Opcode::AtomicRmw
                            | Opcode::AtomicCmpXchg
                            | Opcode::Fence
                            | Opcode::VecMaskedStore
                            | Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::MemGrow | Opcode::AtomicWait | Opcode::AtomicNotify | Opcode::SveOp | Opcode::VaStart => {
                                mem_state.clear();
                                continue;
                            }
                            _ => {}
                        }

                        // 2.5 Algebraic identity simplification using GVN-discovered constants
                        // (e.g., `Add(x, 0) -> x` after a forwarded load folds to 0, enabling
                        // downstream path-sensitive phi folding in the same GVN pass).
                        if inst.result.is_valid() {
                            let ops = func.inst_raw_operands(&inst);
                            let simplified = match inst.op {
                                Opcode::Add | Opcode::Or | Opcode::Xor if ops.len() == 2 => {
                                    let l = resolve_val(replacements, ValueId::new(ops[0]));
                                    let r = resolve_val(replacements, ValueId::new(ops[1]));
                                    if const_int_of(func, r).is_some_and(|(c, _)| c == 0) {
                                        Some(l)
                                    } else if const_int_of(func, l).is_some_and(|(c, _)| c == 0) {
                                        Some(r)
                                    } else {
                                        None
                                    }
                                }
                                Opcode::Sub | Opcode::Shl | Opcode::LShr | Opcode::AShr
                                    if ops.len() == 2 =>
                                {
                                    let l = resolve_val(replacements, ValueId::new(ops[0]));
                                    let r = resolve_val(replacements, ValueId::new(ops[1]));
                                    if const_int_of(func, r).is_some_and(|(c, _)| c == 0) {
                                        Some(l)
                                    } else {
                                        None
                                    }
                                }
                                Opcode::Mul if ops.len() == 2 => {
                                    let l = resolve_val(replacements, ValueId::new(ops[0]));
                                    let r = resolve_val(replacements, ValueId::new(ops[1]));
                                    if const_int_of(func, r).is_some_and(|(c, _)| c == 1) {
                                        Some(l)
                                    } else if const_int_of(func, l).is_some_and(|(c, _)| c == 1) {
                                        Some(r)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(rep) = simplified {
                                replacements[inst.result.index()] = Some(rep);
                                dead_insts.push(inst_id);
                                continue;
                            }
                        }

                        // 2b. Share constant-divisor `UDiv`/`URem` and `SDiv`/`SRem` across
                        //     the dominator tree: rewrite `rem(x, C)` to `x - q * C`.
                        if matches!(
                            inst.op,
                            Opcode::UDiv | Opcode::SDiv | Opcode::URem | Opcode::SRem
                        ) && inst.result.is_valid()
                        {
                            let ops = func.inst_raw_operands(&inst);
                            if ops.len() >= 2
                                && let Some(res_ty) = func.value_type(inst.result)
                                && let Some((c, bits)) =
                                    const_int_of(func, resolve_val(replacements, ValueId::new(ops[1])))
                            {
                                let is_signed = matches!(inst.op, Opcode::SDiv | Opcode::SRem);
                                let safe_const = if is_signed {
                                    let s = sign_extend_bits(c, bits);
                                    s != 0 && s != -1 && !s.unsigned_abs().is_power_of_two()
                                } else {
                                    c != 0 && !c.is_power_of_two()
                                };
                                if safe_const {
                                    let lhs = resolve_val(replacements, ValueId::new(ops[0]));
                                    let dkey = (is_signed, res_ty, lhs, c);
                                    if matches!(inst.op, Opcode::UDiv | Opcode::SDiv) {
                                        if let Some(&leader) = div_table.get(&dkey) {
                                            if !inst.flags.contains(InstFlags::EXACT) {
                                                divs_to_clear_exact.push(leader);
                                            }
                                            replacements[inst.result.index()] = Some(leader);
                                            dead_insts.push(inst_id);
                                            continue;
                                        }
                                        div_table.insert(dkey, inst.result);
                                        div_undo.push(dkey);
                                    } else if let Some(&q) = div_table.get(&dkey) {
                                        rems_to_rewrite.push((inst_id, res_ty, lhs, q, c));
                                        continue;
                                    }
                                }
                            }
                        }

                        // 2c. Reuse dominating `*Overflow(a, b)` lane 0 for plain `Add`/`Sub`/`Mul`.
                        if let Some((ty, ovf_pair)) = ovf.lookup_plain(func, &inst, replacements) {
                            let ext_key = ExprKey::PureOp {
                                op: Opcode::ExtractResult,
                                ty,
                                flags: InstFlags::NONE,
                                aux: 0,
                                ops: KeyOps::Inline([ovf_pair, ValueId::INVALID, ValueId::INVALID], 1),
                                shuffle: None,
                            };
                            if let Some(&leader) = expr_table.get(&ext_key) {
                                replacements[inst.result.index()] = Some(leader);
                                dead_insts.push(inst_id);
                            } else {
                                ovf.extracts.push((inst_id, ovf_pair));
                                expr_table.insert(ext_key.clone(), inst.result);
                                undo_log.push(ext_key);
                            }
                            continue;
                        }

                        // 3. Pure expression value numbering.
                        if let Some(key) = build_expr_key(func, &inst, replacements)
                            && inst.result.is_valid()
                        {
                            if inst.op == Opcode::ICmp {
                                val_to_cmp_key.insert(inst.result, key.clone());
                                if let Some(&truth) = known_cmps.get(&key) {
                                    let prev = known_bools.insert(inst.result, truth);
                                    bool_undo.push((inst.result, prev));
                                }
                            }
                            if let Some(&leader) = expr_table.get(&key) {
                                replacements[inst.result.index()] = Some(leader);
                                keep_shared_promises(func, leader, &inst);
                                dead_insts.push(inst_id);
                            } else {
                                expr_table.insert(key.clone(), inst.result);
                                undo_log.push(key);
                                ovf.record_overflow(func, &inst, replacements);
                            }
                        }
                    }

                    let dom_children = dom.children(bb);
                    if !mem_state.is_empty() {
                        let mut consumers = dom_children
                            .iter()
                            .filter(|&&c| cfg_info.preds(c) == [bb])
                            .count() as u32;
                        for &s in cfg_info.succs(bb) {
                            let sp = cfg_info.preds(s);
                            if sp.iter().all(|&p| !dom.dominates(s, p)) {
                                if (2..=12).contains(&sp.len()) { consumers += 1; }
                            } else if !dom.dominates(s, bb)
                                && let Some(info) = super::gvn_loop_mem::analyze_loop_entry_mem(
                                    func,
                                    cfg_info,
                                    dom,
                                    effects,
                                    ptr_bytes,
                                    s,
                                    pure_loop_cache,
                                )
                                && info.preheaders.contains(&bb)
                            {
                                consumers += 1;
                            }
                        }
                        if consumers > 0 {
                            mem_states[bb.index()] = Some(mem_state);
                            mem_consumers[bb.index()] = consumers;
                        }
                    }

                    worklist.push(WalkEvent::Leave);
                    let sorted_buf = (dom_children.len() > 1).then(|| {
                        let mut v = dom_children.to_vec();
                        v.sort_by_key(|&c| cfg_info.rpo_index(c).unwrap_or(usize::MAX));
                        v
                    });
                    let ordered_children = sorted_buf.as_deref().unwrap_or(dom_children);
                    for &child in ordered_children.iter().rev() {
                        let child_pred = if let Some((c, then_bb, else_bb)) = outgoing_branch
                            && (child == then_bb || child == else_bb)
                            && !cfg_info.preds(child).is_empty()
                            && cfg_info
                                .preds(child)
                                .iter()
                                .all(|&p| p == bb || dom.dominates(child, p))
                        {
                            Some(EdgeFact::Bool(c, child == then_bb))
                        } else if let Some((key, key_ty, default_bb, sw_aux)) = outgoing_switch
                            && child != default_bb
                            && !cfg_info.preds(child).is_empty()
                            && cfg_info
                                .preds(child)
                                .iter()
                                .all(|&p| p == bb || dom.dominates(child, p))
                            && let Some(case_val) =
                                unique_switch_case_val(func, key_ty, sw_aux, child)
                        {
                            Some(EdgeFact::EqConst(key, key_ty, case_val))
                        } else {
                            None
                        };
                        worklist.push(WalkEvent::Enter(child, child_pred));
                    }
                }
            }
        }

        if dead_insts.is_empty() && branches_to_fold.is_empty() && !pre_cfg_changed && rems_to_rewrite.is_empty()
            && !ovf.has_rewrites()
            && !hoisted_div
            && !hoisted_shared
            && eq_const_rewrites.is_empty()
            && phi_const_rewrites.is_empty()
            && select_use_rewrites.is_empty()
        {
            return Ok(PreservedAnalyses::ALL);
        }

        for raw_div in divs_to_clear_exact.drain(..) {
            let q = resolve_val(replacements, raw_div);
            if let Some(def_idx) = func
                .value_meta(q)
                .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                .map(|m| m.def as usize)
                && def_idx < func.insts.len()
            {
                let f = &mut func.insts[def_idx].flags;
                *f = InstFlags(f.raw() & !InstFlags::EXACT.raw());
            }
        }

        // Materialize `rem(x, C) -> x - q * C` and `*Overflow` lane-0 rewrites before applying replacements.
        super::gvn_overflow::materialize_rem_rewrites(func, rems_to_rewrite, replacements, dead_insts);
        ovf.apply_rewrites(func, replacements);

        // Apply all canonical replacements safely (never modifying raw align/slot/block words).
        if !dead_insts.is_empty() {
            apply_replacements(func, replacements);
            batch_unlink_insts_clean(func, dead_insts);
        }
        gvn_bool::apply_dominated_select_uses(func, replacements, &mut select_use_rewrites);

        // Apply dominator-scoped `Switch`-case constant replacements.
        if !eq_const_rewrites.is_empty() || !phi_const_rewrites.is_empty() {
            let mut const_cache: FxHashMap<(BlockId, TypeId, u128), ValueId> = FxHashMap::default();
            for (use_iid, raw_old_val, dom_root, ty, c) in eq_const_rewrites.drain(..) {
                if func.inst_links[use_iid.index()].block.is_invalid() {
                    continue;
                }
                let old_val = resolve_val(replacements, raw_old_val);
                let c_val = *const_cache
                    .entry((dom_root, ty, c))
                    .or_insert_with(|| insert_const_int_at_block_top(func, dom_root, ty, c));
                replace_use_in_inst(func, use_iid, old_val, c_val);
            }
            for (phi_iid, inc_pred, raw_old_val, dom_root, ty, c) in phi_const_rewrites.drain(..) {
                if func.inst_links[phi_iid.index()].block.is_invalid() {
                    continue;
                }
                let old_val = resolve_val(replacements, raw_old_val);
                let inst = func.insts[phi_iid.index()];
                let (start, len) = operand_pool_range(func, &inst);
                let mut i = 0;
                let mut has_match = false;
                while i + 1 < len {
                    if BlockId::new(func.operand_pool[start + i]) == inc_pred
                        && ValueId::new(func.operand_pool[start + i + 1]) == old_val
                    {
                        has_match = true;
                        break;
                    }
                    i += 2;
                }
                if !has_match {
                    continue;
                }
                let c_val = *const_cache
                    .entry((dom_root, ty, c))
                    .or_insert_with(|| insert_const_int_at_block_top(func, dom_root, ty, c));
                let mut j = 0;
                while j + 1 < len {
                    if BlockId::new(func.operand_pool[start + j]) == inc_pred
                        && ValueId::new(func.operand_pool[start + j + 1]) == old_val
                    {
                        func.operand_pool[start + j + 1] = c_val.raw();
                    }
                    j += 2;
                }
            }
        }

        if !branches_to_fold.is_empty() || pre_cfg_changed {
            for (bb, term_iid, taken, not_taken) in branches_to_fold.drain(..) {
                let (ops_start, ops_len) = func.push_operands(&[taken.raw()]);
                func.insts[term_iid.index()] = Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start,
                    ops_len,
                    aux: 0,
                };
                func.branch_weights.retain(|&(b, _, _)| b != bb);
                if taken != not_taken {
                    remove_phi_incoming(func, not_taken, bb);
                }
            }
            func.recompute_cfg();
            return Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS));
        }

        Ok(PreservedAnalyses::CFG_ONLY
            .union(PreservedAnalyses::CALL_GRAPH)
            .union(PreservedAnalyses::EFFECTS))
    }
}

/// Pre-pass for same-block `rem(x, C)` followed by `div(x, C)` (with safe non-zero,
/// non-pow2 constant `C`, and `C != -1` for signed): moves the pure `div(x, C)`
/// immediately before `rem(x, C)` so the dominator walk shares the quotient and rewrites
/// `rem(x, C)` to `x - q * C`.
#[inline]
pub(crate) fn ensure_decomp(
    cache: &mut FxHashMap<ValueId, PtrDecomp>,
    func: &Function,
    module: Option<&Module>,
    ptr: ValueId,
) {
    if ptr.is_valid() {
        cache
            .entry(ptr)
            .or_insert_with(|| decompose_ptr(func, module, ptr));
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn alias_cached(
    func: &Function,
    module: Option<&Module>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    cache: &FxHashMap<ValueId, PtrDecomp>,
    p1: ValueId,
    sz1: u64,
    p2: ValueId,
    sz2: u64,
) -> AliasResult {
    if p1.is_valid()
        && p2.is_valid()
        && let (Some(d1), Some(d2)) = (cache.get(&p1), cache.get(&p2))
    {
        return alias_decomposed_with_param_safe(func, escapes, param_safe, d1, sz1, d2, sz2);
    }
    alias_with_module_and_param_safe(func, module, escapes, param_safe, p1, sz1, p2, sz2)
}

fn take_or_clone_mem_state(
    mem_states: &mut [Option<Vec<MemEntry>>],
    mem_consumers: &mut [u32],
    pred: BlockId,
) -> Vec<MemEntry> {
    let idx = pred.index();
    let rem = &mut mem_consumers[idx];
    if *rem <= 1 {
        *rem = 0;
        mem_states[idx].take().unwrap_or_default()
    } else {
        *rem -= 1;
        mem_states[idx].clone().unwrap_or_default()
    }
}

fn mem_const_of(func: &Function, val: ValueId, size: u64) -> Option<MemConst> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(MemConst::FillByte(0)),
        Opcode::ConstInt => {
            let sz = usize::try_from(size).ok()?;
            if sz == 0 || sz > 16 {
                return None;
            }
            let bits = meta.ty.int_bits()?;
            let ConstData::Int(raw) = *func.aux_consts.get(inst.ops_start as usize)? else {
                return None;
            };
            let masked = mask_bits(raw, bits);
            if masked == 0 {
                return Some(MemConst::FillByte(0));
            }
            if usize::from(bits) != sz * 8 {
                return None;
            }
            let le = masked.to_le_bytes();
            let first = le[0];
            if le[1..sz].iter().all(|&b| b == first) {
                Some(MemConst::FillByte(first))
            } else {
                Some(MemConst::Int {
                    bits: masked,
                    size: sz as u8,
                })
            }
        }
        _ => None,
    }
}

fn try_forward_mem_const(
    func: &mut Function,
    decomp_cache: &FxHashMap<ValueId, PtrDecomp>,
    load_iid: InstId,
    load_ptr: ValueId,
    res_ty: TypeId,
    load_size: u64,
    mem_state: &[MemEntry],
) -> Option<ValueId> {
    if load_size == 0 {
        return None;
    }
    let d_load = decomp_cache.get(&load_ptr)?;
    for e in mem_state.iter().rev() {
        let Some(mc) = e.const_mem else {
            continue;
        };
        if e.size == 0 {
            continue;
        }
        let Some(d_store) = decomp_cache.get(&e.ptr) else {
            continue;
        };
        if d_load.base != d_store.base
            || !d_load.exact_terms
            || !d_store.exact_terms
            || d_load.terms != d_store.terms
        {
            continue;
        }
        let Some(rel_i128) = d_load.const_off.checked_sub(d_store.const_off) else {
            continue;
        };
        let Ok(rel) = u64::try_from(rel_i128) else {
            continue;
        };
        let Some(end) = rel.checked_add(load_size) else {
            continue;
        };
        if end > e.size {
            continue;
        }
        match mc {
            MemConst::FillByte(0) => {
                if res_ty.is_int() {
                    return Some(insert_const_int_before(func, load_iid, res_ty, 0));
                }
                if res_ty == TypeId::PTR || res_ty.is_float() {
                    let next_id = func.insts.len() as u32;
                    let v = func.alloc_value(next_id, res_ty, ValueFlags::NONE);
                    func.insert_inst_before(
                        load_iid,
                        Inst {
                            op: Opcode::ConstZero,
                            flags: InstFlags::NONE,
                            result: v,
                            ops_start: 0,
                            ops_len: 0,
                            aux: 0,
                        },
                    );
                    return Some(v);
                }
            }
            MemConst::FillByte(b) => {
                if load_size <= 16
                    && let Some(res_bits) = res_ty.int_bits()
                    && u64::from(res_bits) == load_size * 8
                {
                    let mut le = [0u8; 16];
                    for byte in &mut le[..load_size as usize] {
                        *byte = b;
                    }
                    let val = mask_bits(u128::from_le_bytes(le), res_bits);
                    return Some(insert_const_int_before(func, load_iid, res_ty, val));
                }
            }
            MemConst::Int { bits, size } => {
                if load_size <= 16
                    && end <= u64::from(size)
                    && let Some(res_bits) = res_ty.int_bits()
                    && u64::from(res_bits) == load_size * 8
                {
                    let src_le = bits.to_le_bytes();
                    let mut dst_le = [0u8; 16];
                    let r = rel as usize;
                    let sz = load_size as usize;
                    dst_le[..sz].copy_from_slice(&src_le[r..r + sz]);
                    let val = mask_bits(u128::from_le_bytes(dst_le), res_bits);
                    return Some(insert_const_int_before(func, load_iid, res_ty, val));
                }
            }
        }
    }
    None
}

fn intersect_pred_mem_states(
    func: &Function,
    dom: &DomTree,
    decomp_cache: &FxHashMap<ValueId, PtrDecomp>,
    bb: BlockId,
    preds: &[BlockId],
    mem_states: &mut [Option<Vec<MemEntry>>],
    mem_consumers: &mut [u32],
) -> Vec<MemEntry> {
    let intersected = if preds
        .iter()
        .all(|&p| mem_states[p.index()].as_ref().is_some_and(|v| !v.is_empty()))
    {
        let first = mem_states[preds[0].index()].as_deref().unwrap_or(&[]);
        let start = first.len().saturating_sub(MAX_MERGE_MEM_STATE);
        let mut common = Vec::new();
        for &entry in &first[start..] {
            if !val_dominates_block(func, dom, entry.ptr, bb) {
                continue;
            }
            let val_dom =
                entry.val.is_valid() && val_dominates_block(func, dom, entry.val, bb);
            if !val_dom && entry.const_mem.is_none() {
                continue;
            }
            let d_entry = decomp_cache.get(&entry.ptr);
            let mut all_exact = val_dom;
            let in_all = preds[1..].iter().all(|&p| {
                let Some(other) = mem_states[p.index()].as_deref() else {
                    return false;
                };
                if all_exact
                    && other.iter().any(|o| {
                        let same_ptr = o.ptr == entry.ptr
                            || (d_entry.is_some()
                                && decomp_cache.get(&o.ptr).is_some_and(|d_o| {
                                    let d_e = d_entry.unwrap();
                                    d_o.base == d_e.base
                                        && d_o.exact_terms
                                        && d_e.exact_terms
                                        && d_o.terms.is_empty()
                                        && d_e.terms.is_empty()
                                        && d_o.const_off == d_e.const_off
                                }));
                        same_ptr
                            && o.size == entry.size
                            && o.ty == entry.ty
                            && o.val.is_valid()
                            && o.val == entry.val
                    })
                {
                    return true;
                }
                if let Some(mc) = entry.const_mem
                    && other.iter().any(|o| {
                        let same_ptr = o.ptr == entry.ptr
                            || (d_entry.is_some()
                                && decomp_cache.get(&o.ptr).is_some_and(|d_o| {
                                    let d_e = d_entry.unwrap();
                                    d_o.base == d_e.base
                                        && d_o.exact_terms
                                        && d_e.exact_terms
                                        && d_o.terms.is_empty()
                                        && d_e.terms.is_empty()
                                        && d_o.const_off == d_e.const_off
                                }));
                        same_ptr && o.size == entry.size && o.const_mem == Some(mc)
                    })
                {
                    all_exact = false;
                    return true;
                }
                false
            });
            if in_all {
                if all_exact {
                    let mut merged = entry;
                    if !preds[1..].iter().all(|&p| mem_states[p.index()].as_deref().is_some_and(|v| v.iter().any(|o| o.iid == entry.iid))) {
                        merged.iid = InstId::INVALID;
                    }
                    common.push(merged);
                } else {
                    common.push(MemEntry {
                        ptr: entry.ptr, size: entry.size, ty: TypeId::VOID, val: ValueId::INVALID,
                        const_mem: entry.const_mem, iid: InstId::INVALID,
                    });
                }
            }
        }
        common
    } else {
        Vec::new()
    };
    for &p in preds {
        let p_idx = p.index();
        if mem_states[p_idx].is_some() {
            let rem = &mut mem_consumers[p_idx];
            if *rem <= 1 {
                *rem = 0;
                mem_states[p_idx] = None;
            } else {
                *rem -= 1;
            }
        }
    }
    intersected
}

/// Returns `true` when `inst` is a non-unwinding, non-diverging `InlineAsm` that
/// cannot write memory (`nomem` or `readonly`), preserving GVN's `mem_state` across it.
#[inline]
fn is_readonly_no_unwind_inline_asm(func: &Function, inst: &Inst) -> bool {
    func.aux_asm.get(inst.aux as usize).is_some_and(|asm| {
        !asm.options.may_unwind
            && !asm.options.noreturn
            && (asm.options.nomem || asm.options.readonly)
    })
}

/// Returns `true` when `inst` is a side-effect-free `InlineAsm` that neither reads nor
/// writes memory, does not touch the stack, cannot unwind or diverge, and has no clobbers.
#[inline]
pub(crate) fn is_pure_nomem_inline_asm(func: &Function, inst: &Inst) -> bool {
    func.aux_asm.get(inst.aux as usize).is_some_and(|asm| {
        asm.options.pure_asm
            && asm.options.nomem
            && asm.options.nostack
            && !asm.options.may_unwind
            && !asm.options.noreturn
            && asm.clobbers.is_empty()
    })
}

pub(crate) fn val_dominates_block(func: &Function, dom: &DomTree, v: ValueId, bb: BlockId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let Some(link) = func.inst_links.get(meta.def as usize) else {
        return false;
    };
    link.block.is_valid() && dom.dominates(link.block, bb)
}

/// Computes escape states (`NoEscape < ArgEscape < GlobalEscape`) for up to 64 fresh
/// `Alloc`/`AllocZeroed` call results so GVN only preserves heap-alloc entries across
/// general calls when the allocation base cannot alias escaped/caller-reachable memory.
/// `Realloc` is intentionally excluded because it may return an already-escaped pointer.
fn compute_heap_alloc_escapes(
    func: &Function,
    module: Option<&Module>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> FxHashMap<InstId, EscapeKind> {
    let Some(module) = module else {
        return FxHashMap::default();
    };
    if func.blocks.is_empty() || func.aux_calls.is_empty() {
        return FxHashMap::default();
    }

    let mut allocs: Vec<(InstId, ValueId)> = Vec::new();
    let mut live_insts: Vec<InstId> = Vec::new();
    let mut prop_insts: Vec<InstId> = Vec::new();

    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            live_insts.push(iid);
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Call | Opcode::Invoke if inst.result.is_valid() => {
                    if allocs.len() < MAX_TRACKED_HEAP_ALLOCS
                        && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(callee) = cd.target
                        && matches!(
                            classify_callee_allocator(module, callee),
                            Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                        )
                    {
                        allocs.push((iid, inst.result));
                    }
                }
                Opcode::PtrOffset | Opcode::Phi | Opcode::Select => prop_insts.push(iid),
                Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {
                    prop_insts.push(iid);
                }
                _ => {}
            }
        }
    }

    if allocs.is_empty() {
        return FxHashMap::default();
    }

    let mut flow: Vec<u64> = vec![0; func.values.len()];
    for (idx, &(_, res)) in allocs.iter().enumerate() {
        if res.index() < flow.len() {
            flow[res.index()] |= 1u64 << idx;
        }
    }

    loop {
        let mut changed = false;
        for &iid in &prop_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || inst.result.index() >= flow.len() {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            let mut bits = 0u64;
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if let Some(&src) = ops.first() {
                        bits |= flow.get(ValueId::new(src).index()).copied().unwrap_or(0);
                    }
                }
                Opcode::Select => {
                    for &raw in ops.iter().skip(1).take(2) {
                        bits |= flow.get(ValueId::new(raw).index()).copied().unwrap_or(0);
                    }
                }
                Opcode::Phi => {
                    let mut i = 1;
                    while i < ops.len() {
                        bits |= flow.get(ValueId::new(ops[i]).index()).copied().unwrap_or(0);
                        i += 2;
                    }
                }
                _ => {}
            }
            let dst = &mut flow[inst.result.index()];
            let merged = *dst | bits;
            if merged != *dst {
                *dst = merged;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut esc: Vec<EscapeKind> = vec![EscapeKind::NoEscape; allocs.len()];
    let mark = |esc: &mut [EscapeKind], flow: &[u64], v: ValueId, level: EscapeKind| {
        if v.is_invalid() {
            return;
        }
        let Some(&(mut mask)) = flow.get(v.index()) else {
            return;
        };
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            if esc[bit] < level {
                esc[bit] = level;
            }
            mask &= mask - 1;
        }
    };

    for iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::Fence
            | Opcode::LandingPad
            | Opcode::CatchPad
            | Opcode::CleanupPad
            | Opcode::PtrOffset
            | Opcode::Phi
            | Opcode::Select
            | Opcode::Load
            | Opcode::AtomicLoad
            | Opcode::VecMaskedLoad
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::ICmp
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Jump
            | Opcode::Branch
            | Opcode::Switch
            | Opcode::Unreachable
            | Opcode::Trap
            | Opcode::CatchSwitch
            | Opcode::CatchRet
            | Opcode::CleanupRet => {}
            Opcode::Bitcast => {
                if func.value_type(inst.result) != Some(TypeId::PTR)
                    && let Some(&src_raw) = ops.first()
                {
                    mark(&mut esc, &flow, ValueId::new(src_raw), EscapeKind::GlobalEscape);
                }
            }
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                if let Some(&val_raw) = ops.get(1) {
                    mark(&mut esc, &flow, ValueId::new(val_raw), EscapeKind::GlobalEscape);
                }
            }
            Opcode::VecMaskedStore => {
                if let Some(&val_raw) = ops.get(2) {
                    mark(&mut esc, &flow, ValueId::new(val_raw), EscapeKind::GlobalEscape);
                }
            }
            Opcode::AtomicCmpXchg => {
                if let Some(&exp_raw) = ops.get(1) {
                    mark(&mut esc, &flow, ValueId::new(exp_raw), EscapeKind::GlobalEscape);
                }
                if let Some(&des_raw) = ops.get(2) {
                    mark(&mut esc, &flow, ValueId::new(des_raw), EscapeKind::GlobalEscape);
                }
            }
            Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall => {
                let call_data = func.aux_calls.get(inst.aux as usize);
                match (inst.op, call_data.map(|c| &c.target)) {
                    (Opcode::Call, Some(CallTarget::Direct(callee))) => {
                        let csum = effects.and_then(|m| m.get(callee));
                        for (arg_idx, &arg_raw) in ops.iter().enumerate() {
                            let level = if csum.and_then(|s| s.nocapture_params.get(arg_idx))
                                == Some(&true)
                            {
                                EscapeKind::ArgEscape
                            } else {
                                EscapeKind::GlobalEscape
                            };
                            mark(&mut esc, &flow, ValueId::new(arg_raw), level);
                        }
                    }
                    (Opcode::Invoke, Some(CallTarget::Direct(callee))) => {
                        let csum = effects.and_then(|m| m.get(callee));
                        for (arg_idx, &arg_raw) in ops.iter().skip(2).enumerate() {
                            let level = if csum.and_then(|s| s.nocapture_params.get(arg_idx))
                                == Some(&true)
                            {
                                EscapeKind::ArgEscape
                            } else {
                                EscapeKind::GlobalEscape
                            };
                            mark(&mut esc, &flow, ValueId::new(arg_raw), level);
                        }
                    }
                    (Opcode::Invoke, _) => {
                        for &arg_raw in ops.iter().skip(2) {
                            mark(&mut esc, &flow, ValueId::new(arg_raw), EscapeKind::GlobalEscape);
                        }
                    }
                    _ => {
                        for &arg_raw in ops {
                            mark(&mut esc, &flow, ValueId::new(arg_raw), EscapeKind::GlobalEscape);
                        }
                    }
                }
            }
            Opcode::InlineAsm | Opcode::InlineAsmBr => {
                if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                    for op in &asm.operands {
                        match *op {
                            AsmOperandKind::In { value, .. }
                            | AsmOperandKind::InOut {
                                in_value: value, ..
                            }
                            | AsmOperandKind::InLateOut {
                                in_value: value, ..
                            } => mark(&mut esc, &flow, value, EscapeKind::GlobalEscape),
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                for &raw in ops {
                    mark(&mut esc, &flow, ValueId::new(raw), EscapeKind::GlobalEscape);
                }
            }
        }
    }

    let mut out = FxHashMap::default();
    for (idx, &(iid, _)) in allocs.iter().enumerate() {
        out.insert(iid, esc[idx]);
    }
    out
}

fn ptr_base_tracked_heap_alloc(
    func: &Function,
    heap_escapes: &FxHashMap<InstId, EscapeKind>,
    mut ptr: ValueId,
) -> Option<EscapeKind> {
    if heap_escapes.is_empty() {
        return None;
    }
    for _ in 0..32 {
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let def_iid = InstId::new(meta.def);
        if let Some(&esc) = heap_escapes.get(&def_iid) {
            return Some(esc);
        }
        let &inst = func.insts.get(def_iid.index())?;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::PtrOffset => {
                if ops.len() < 2 {
                    return None;
                }
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast => {
                let &src_raw = ops.first()?;
                let src = ValueId::new(src_raw);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

fn hoist_same_block_div_before_rem(func: &mut Function) -> bool {
    let mut moved_any = false;
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        // `(is_signed, ty, lhs, c) -> (rem_iid, rem_rhs_const_val)`
        let mut first_rem: FxHashMap<(bool, TypeId, ValueId, u128), (InstId, ValueId)> =
            FxHashMap::default();
        let mut moves: Vec<(InstId, InstId, ValueId)> = Vec::new();
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() {
                continue;
            }
            if !matches!(
                inst.op,
                Opcode::UDiv | Opcode::SDiv | Opcode::URem | Opcode::SRem
            ) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let Some(ty) = func.value_type(inst.result) else {
                continue;
            };
            let lhs = ValueId::new(ops[0]);
            let rhs = ValueId::new(ops[1]);
            let Some((c, bits)) = const_int_of(func, rhs) else {
                continue;
            };
            let is_signed = matches!(inst.op, Opcode::SDiv | Opcode::SRem);
            let safe_const = if is_signed {
                let s = sign_extend_bits(c, bits);
                s != 0 && s != -1 && !s.unsigned_abs().is_power_of_two()
            } else {
                c != 0 && !c.is_power_of_two()
            };
            if !safe_const {
                continue;
            }
            let key = (is_signed, ty, lhs, c);
            if matches!(inst.op, Opcode::URem | Opcode::SRem) {
                first_rem.entry(key).or_insert((iid, rhs));
            } else if let Some((rem_iid, rem_rhs)) = first_rem.remove(&key) {
                moves.push((iid, rem_iid, rem_rhs));
            }
        }
        for (div_iid, rem_iid, rem_rhs) in moves {
            // Soundness: clear `InstFlags::EXACT` when hoisting `div_iid` before `rem_iid`.
            let f = &mut func.insts[div_iid.index()].flags;
            *f = InstFlags(f.raw() & !InstFlags::EXACT.raw());
            // Reuse `rem_iid`'s constant operand (guaranteed to dominate `rem_iid`)
            // in case `div_iid`'s own constant was defined between `rem_iid` and `div_iid`.
            let start = func.insts[div_iid.index()].ops_start as usize;
            func.operand_pool[start + 1] = rem_rhs.raw();

            // Unlink `div_iid` from its current position in `bb`.
            let prev = func.inst_links[div_iid.index()].prev;
            let next = func.inst_links[div_iid.index()].next;
            if prev.is_valid() {
                func.inst_links[prev.index()].next = next;
            } else {
                func.blocks[bb.index()].first_inst = next;
            }
            if next.is_valid() {
                func.inst_links[next.index()].prev = prev;
            } else {
                func.blocks[bb.index()].last_inst = prev;
            }

            // Relink `div_iid` immediately before `rem_iid`.
            let rem_prev = func.inst_links[rem_iid.index()].prev;
            func.inst_links[div_iid.index()].prev = rem_prev;
            func.inst_links[div_iid.index()].next = rem_iid;
            func.inst_links[rem_iid.index()].prev = div_iid;
            if rem_prev.is_valid() {
                func.inst_links[rem_prev.index()].next = div_iid;
            } else {
                func.blocks[bb.index()].first_inst = div_iid;
            }
            moved_any = true;
        }
    }
    moved_any
}

/// Returns `true` if `callee` (and any non-`readonly` direct callees within `depth` steps)
/// provably only writes directly to its own stack slots or its direct pointer parameter bases
/// (never to globals, pointers loaded from memory, atomics, inline asm, or indirect/tail calls).
///
/// When `allow_skip_noreturn` is `true` (safe only when the caller invokes via `Opcode::Call`,
/// whose continuation cannot execute if a callee block traps/aborts/unwinds out), blocks
/// terminated by `Unreachable` or `Trap` are skipped.
#[allow(clippy::too_many_arguments)]
fn callee_is_arg_mem_only(
    callee: FuncId,
    caller_id: FuncId,
    module: &Module,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    memo: &mut FxHashMap<(FuncId, bool), bool>,
    visiting: &mut FxHashSet<FuncId>,
    hit_cycle: &mut bool,
    depth: u8,
    allow_skip_noreturn: bool,
) -> bool {
    if callee == caller_id {
        return false;
    }
    let key = (callee, allow_skip_noreturn);
    if let Some(&cached) = memo.get(&key) {
        return cached;
    }
    let Some(callee_fn) = module.defined_func(callee) else {
        return false;
    };
    if callee_fn.sig.variadic
        || callee_fn.blocks.is_empty()
        || callee_fn.insts.len() > 2048
        || matches!(
            callee_fn.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        memo.insert(key, false);
        return false;
    }
    if !visiting.insert(callee) {
        *hit_cycle = true;
        return false;
    }

    let mut local_cycle = false;
    let mut ok = true;
    let mut visited_blocks = vec![false; callee_fn.blocks.len()];
    let mut stack = vec![BlockId::new(0)];
    visited_blocks[0] = true;

    'walk: while let Some(bb) = stack.pop() {
        let blk = &callee_fn.blocks[bb.index()];
        let term_is_noreturn = blk.last_inst.is_valid()
            && matches!(
                callee_fn.insts[blk.last_inst.index()].op,
                Opcode::Unreachable | Opcode::Trap
            );
        if allow_skip_noreturn && term_is_noreturn {
            continue;
        }
        for iid in callee_fn.block_insts(bb) {
            let inst = callee_fn.insts[iid.index()];
            let ops = callee_fn.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        ok = false;
                        break 'walk;
                    }
                    let Some(&dst_raw) = ops.first() else {
                        ok = false;
                        break 'walk;
                    };
                    let base = decompose_ptr(callee_fn, None, ValueId::new(dst_raw)).base;
                    if !matches!(base, BaseObj::Slot(_) | BaseObj::Param(_)) {
                        ok = false;
                        break 'walk;
                    }
                }
                Opcode::Load | Opcode::VecMaskedLoad => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        ok = false;
                        break 'walk;
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr if is_pure_nomem_inline_asm(callee_fn, &inst) => {}
                Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedStore
                | Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::MemGrow | Opcode::AtomicWait | Opcode::AtomicNotify | Opcode::SveOp | Opcode::VaStart
                | Opcode::IndirectCall
                | Opcode::TailCall => {
                    ok = false;
                    break 'walk;
                }
                Opcode::Call | Opcode::Invoke => {
                    let Some(cd) = callee_fn.aux_calls.get(inst.aux as usize) else {
                        ok = false;
                        break 'walk;
                    };
                    let CallTarget::Direct(sub_fid) = cd.target else {
                        ok = false;
                        break 'walk;
                    };
                    let Some(sub_sum) = effects.and_then(|em| em.get(&sub_fid)) else {
                        ok = false;
                        break 'walk;
                    };
                    let sub_interposable = module.defined_func(sub_fid).is_some_and(|f| {
                        matches!(
                            f.meta.linkage,
                            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
                        )
                    }) || module.extern_func(sub_fid).is_some_and(|e| {
                        matches!(
                            e.linkage,
                            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
                        )
                    });
                    if sub_sum.readonly && !sub_interposable {
                        continue;
                    }
                    if depth == 0
                        || sub_interposable
                        || !callee_is_arg_mem_only(
                            sub_fid,
                            caller_id,
                            module,
                            effects,
                            memo,
                            visiting,
                            &mut local_cycle,
                            depth - 1,
                            allow_skip_noreturn && inst.op == Opcode::Call,
                        )
                    {
                        ok = false;
                        break 'walk;
                    }
                    let sub_args = if inst.op == Opcode::Invoke {
                        ops.get(2..).unwrap_or(&[])
                    } else {
                        ops
                    };
                    for (idx, &arg_raw) in sub_args.iter().enumerate() {
                        let arg_v = ValueId::new(arg_raw);
                        if callee_fn.value_type(arg_v) != Some(TypeId::PTR) {
                            continue;
                        }
                        if sub_sum.param_write_end.get(idx).copied().flatten() == Some(0) {
                            continue;
                        }
                        let base = decompose_ptr(callee_fn, None, arg_v).base;
                        if !matches!(base, BaseObj::Slot(_) | BaseObj::Param(_)) {
                            ok = false;
                            break 'walk;
                        }
                    }
                }
                _ => {}
            }
        }
        if blk.last_inst.is_valid() {
            let term = &callee_fn.insts[blk.last_inst.index()];
            callee_fn.for_each_terminator_succ(term, |succ| {
                if succ.is_valid()
                    && succ.index() < visited_blocks.len()
                    && !visited_blocks[succ.index()]
                {
                    visited_blocks[succ.index()] = true;
                    stack.push(succ);
                }
            });
        }
    }

    visiting.remove(&callee);
    if local_cycle {
        *hit_cycle = true;
    }
    if ok || !local_cycle {
        memo.insert(key, ok);
    }
    ok
}

fn push_eq_fact(out: &mut Vec<(ValueId, TypeId, u128)>, v: ValueId, ty: TypeId, c: u128) {
    if out.len() < 8 && !out.iter().any(|&(ev, _, _)| ev == v) {
        out.push((v, ty, c));
    }
}

fn push_peeled_ext_eq_const(
    func: &Function,
    replacements: &[Option<ValueId>],
    start_val: ValueId,
    start_ty: TypeId,
    start_c: u128,
    out: &mut Vec<(ValueId, TypeId, u128)>,
) {
    let Some(start_bits) = start_ty.int_bits() else {
        return;
    };
    let mut cur = resolve_val(replacements, start_val);
    let mut cur_ty = start_ty;
    let mut cur_bits = start_bits;
    let mut cur_c = mask_bits(start_c, cur_bits);
    push_eq_fact(out, cur, cur_ty, cur_c);

    for _ in 0..4 {
        let Some(meta) = func.value_meta(cur) else {
            break;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            break;
        };
        let ops = func.inst_raw_operands(inst);
        let Some(&inner_raw) = ops.first() else {
            break;
        };
        let inner = resolve_val(replacements, ValueId::new(inner_raw));
        let Some(inner_ty) = func.value_type(inner) else {
            break;
        };
        let Some(inner_bits) = inner_ty.int_bits() else {
            break;
        };
        match inst.op {
            Opcode::ZExt if inner_bits < cur_bits => {
                if cur_c > mask_bits(u128::MAX, inner_bits) {
                    break;
                }
                cur = inner;
                cur_ty = inner_ty;
                cur_bits = inner_bits;
                push_eq_fact(out, cur, cur_ty, cur_c);
            }
            Opcode::SExt if inner_bits < cur_bits => {
                let narrow = mask_bits(cur_c, inner_bits);
                let re_ext = mask_bits(sign_extend_bits(narrow, inner_bits) as u128, cur_bits);
                if re_ext != cur_c {
                    break;
                }
                cur = inner;
                cur_ty = inner_ty;
                cur_bits = inner_bits;
                cur_c = narrow;
                push_eq_fact(out, cur, cur_ty, cur_c);
            }
            Opcode::Trunc => {
                // Only peel `Trunc(ZExt(src, mid), dst)` when `src_bits <= dst_bits` so no
                // high bits of `src` can ever be lost.
                let Some(imeta) = func.value_meta(inner) else {
                    break;
                };
                if imeta.flags.contains(ValueFlags::IS_PARAM) {
                    break;
                }
                let Some(zinst) = func.insts.get(imeta.def as usize) else {
                    break;
                };
                if zinst.op != Opcode::ZExt {
                    break;
                }
                let Some(&src_raw) = func.inst_raw_operands(zinst).first() else {
                    break;
                };
                let src = resolve_val(replacements, ValueId::new(src_raw));
                let Some(src_ty) = func.value_type(src) else {
                    break;
                };
                let Some(src_bits) = src_ty.int_bits() else {
                    break;
                };
                if src_bits > cur_bits || cur_c > mask_bits(u128::MAX, src_bits) {
                    break;
                }
                cur = src;
                cur_ty = src_ty;
                cur_bits = src_bits;
                push_eq_fact(out, cur, cur_ty, cur_c);
            }
            _ => break,
        }
    }
}

fn extract_branch_eq_consts(
    func: &Function,
    replacements: &[Option<ValueId>],
    root_cond: ValueId,
    root_truth: bool,
    out: &mut Vec<(ValueId, TypeId, u128)>,
) {
    let mut stack: [(ValueId, bool, u8); 8] = [(root_cond, root_truth, 6); 8];
    let mut sp = 1usize;

    while sp > 0 && out.len() < 8 {
        sp -= 1;
        let (cond, truth, depth) = stack[sp];
        if depth == 0 {
            continue;
        }
        let cond = resolve_val(replacements, cond);
        let Some(meta) = func.value_meta(cond) else {
            continue;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            continue;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::Not if !ops.is_empty() && sp < stack.len() => {
                stack[sp] = (ValueId::new(ops[0]), !truth, depth - 1);
                sp += 1;
            }
            Opcode::Xor if ops.len() == 2 && func.value_type(cond) == Some(TypeId::I1) => {
                let lhs = resolve_val(replacements, ValueId::new(ops[0]));
                let rhs = resolve_val(replacements, ValueId::new(ops[1]));
                let next = if let Some((c, _)) = const_int_of(func, rhs) {
                    Some((lhs, if (c & 1) != 0 { !truth } else { truth }))
                } else if let Some((c, _)) = const_int_of(func, lhs) {
                    Some((rhs, if (c & 1) != 0 { !truth } else { truth }))
                } else {
                    None
                };
                if let Some((x, t)) = next
                    && sp < stack.len()
                {
                    stack[sp] = (x, t, depth - 1);
                    sp += 1;
                }
            }
            Opcode::And if truth && ops.len() == 2 && func.value_type(cond) == Some(TypeId::I1) => {
                if sp < stack.len() {
                    stack[sp] = (ValueId::new(ops[0]), true, depth - 1);
                    sp += 1;
                }
                if sp < stack.len() {
                    stack[sp] = (ValueId::new(ops[1]), true, depth - 1);
                    sp += 1;
                }
            }
            Opcode::Or if !truth && ops.len() == 2 && func.value_type(cond) == Some(TypeId::I1) => {
                if sp < stack.len() {
                    stack[sp] = (ValueId::new(ops[0]), false, depth - 1);
                    sp += 1;
                }
                if sp < stack.len() {
                    stack[sp] = (ValueId::new(ops[1]), false, depth - 1);
                    sp += 1;
                }
            }
            Opcode::Trunc if !ops.is_empty() && func.value_type(cond) == Some(TypeId::I1) => {
                // Only peel `Trunc(ZExt(b_i1, T), I1)`.
                let inner = resolve_val(replacements, ValueId::new(ops[0]));
                if let Some(imeta) = func.value_meta(inner)
                    && !imeta.flags.contains(ValueFlags::IS_PARAM)
                    && let Some(zinst) = func.insts.get(imeta.def as usize)
                    && zinst.op == Opcode::ZExt
                    && let Some(&b_raw) = func.inst_raw_operands(zinst).first()
                {
                    let b = resolve_val(replacements, ValueId::new(b_raw));
                    if func.value_type(b) == Some(TypeId::I1) && sp < stack.len() {
                        stack[sp] = (b, truth, depth - 1);
                        sp += 1;
                    }
                }
            }
            Opcode::ICmp if ops.len() == 2 => {
                let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                    continue;
                };
                let lhs = resolve_val(replacements, ValueId::new(ops[0]));
                let rhs = resolve_val(replacements, ValueId::new(ops[1]));
                gvn_bool::extract_range_implied_eq_const(func, replacements, pred, truth, lhs, rhs, out);
                if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                    continue;
                }
                let Some((key, c_val)) = (if let Some((c, _)) = const_int_of(func, rhs) {
                    if const_int_of(func, lhs).is_some() {
                        None
                    } else {
                        Some((lhs, c))
                    }
                } else if let Some((c, _)) = const_int_of(func, lhs) {
                    Some((rhs, c))
                } else {
                    None
                }) else {
                    continue;
                };
                let Some(ty) = func.value_type(key) else {
                    continue;
                };
                let Some(bits) = ty.int_bits() else {
                    continue;
                };
                let masked = mask_bits(c_val, bits);
                let eff_eq =
                    (truth && pred == ICmpPred::Eq) || (!truth && pred == ICmpPred::Ne);
                if eff_eq {
                    push_peeled_ext_eq_const(func, replacements, key, ty, masked, out);
                    if ty == TypeId::I1 && (masked == 0 || masked == 1) && sp < stack.len() {
                        stack[sp] = (key, masked == 1, depth - 1);
                        sp += 1;
                    } else if let Some(kmeta) = func.value_meta(key)
                        && !kmeta.flags.contains(ValueFlags::IS_PARAM)
                        && let Some(kinst) = func.insts.get(kmeta.def as usize)
                        && let Some(&b_raw) = func.inst_raw_operands(kinst).first()
                    {
                        let b = resolve_val(replacements, ValueId::new(b_raw));
                        if func.value_type(b) == Some(TypeId::I1) && sp < stack.len() {
                            if kinst.op == Opcode::ZExt && (masked == 0 || masked == 1) {
                                stack[sp] = (b, masked == 1, depth - 1);
                                sp += 1;
                            } else if kinst.op == Opcode::SExt
                                && (masked == 0 || masked == mask_bits(u128::MAX, bits))
                            {
                                stack[sp] = (b, masked != 0, depth - 1);
                                sp += 1;
                            }
                        }
                    }
                } else if ty == TypeId::I1 && (masked == 0 || masked == 1) && sp < stack.len() {
                    stack[sp] = (key, masked == 0, depth - 1);
                    sp += 1;
                } else if let Some(kmeta) = func.value_meta(key)
                    && !kmeta.flags.contains(ValueFlags::IS_PARAM)
                    && let Some(kinst) = func.insts.get(kmeta.def as usize)
                    && let Some(&b_raw) = func.inst_raw_operands(kinst).first()
                {
                    let b = resolve_val(replacements, ValueId::new(b_raw));
                    if func.value_type(b) == Some(TypeId::I1)
                        && sp < stack.len()
                        && ((kinst.op == Opcode::ZExt && (masked == 0 || masked == 1))
                            || (kinst.op == Opcode::SExt
                                && (masked == 0 || masked == mask_bits(u128::MAX, bits))))
                    {
                        stack[sp] = (b, masked == 0, depth - 1);
                        sp += 1;
                    }
                }
            }
            _ => {}
        }
    }
}

fn unique_switch_case_val(
    func: &Function,
    key_ty: TypeId,
    sw_aux: u16,
    target: BlockId,
) -> Option<u128> {
    let bits = key_ty.int_bits()?;
    let sw = func.aux_switches.get(sw_aux as usize)?;
    let mut found: Option<u128> = None;
    for &(raw_val, tgt) in &sw.cases {
        if tgt == target {
            let masked = mask_bits(raw_val, bits);
            match found {
                None => found = Some(masked),
                Some(prev) if prev == masked => {}
                Some(_) => return None,
            }
        }
    }
    found
}

fn lookup_known_bool(
    func: &Function,
    replacements: &[Option<ValueId>],
    cond: ValueId,
    known_bools: &FxHashMap<ValueId, bool>,
    val_to_cmp_key: &FxHashMap<ValueId, ExprKey>,
    known_cmps: &FxHashMap<ExprKey, bool>,
) -> Option<bool> {
    if let Some(&b) = known_bools.get(&cond) {
        return Some(b);
    }
    let key = val_to_cmp_key.get(&cond)?;
    if let Some(&b) = known_cmps.get(key) {
        return Some(b);
    }
    let ExprKey::PureOp {
        op: Opcode::ICmp,
        ty,
        flags,
        aux,
        ops: KeyOps::Inline(arr, 2),
        shuffle: None,
    } = key
    else {
        return None;
    };
    let pred = ICmpPred::from_u16(*aux)?;
    let (lhs, rhs) = (arr[0], arr[1]);

    // Strict ordering facts (`a <u b`, `b <u a`, `a <s b`, `b <s a`) imply `a != b` / `!(a == b)`.
    if matches!(pred, ICmpPred::Eq | ICmpPred::Ne) && !known_cmps.is_empty() {
        for strict_pred in [ICmpPred::Ult, ICmpPred::Slt] {
            for ops in [
                KeyOps::Inline([lhs, rhs, ValueId::INVALID], 2),
                KeyOps::Inline([rhs, lhs, ValueId::INVALID], 2),
            ] {
                let probe = ExprKey::PureOp {
                    op: Opcode::ICmp,
                    ty: *ty,
                    flags: *flags,
                    aux: strict_pred as u16,
                    ops,
                    shuffle: None,
                };
                if known_cmps.get(&probe) == Some(&true) {
                    return Some(pred == ICmpPred::Ne);
                }
            }
        }
    }

    // Unsigned range bounds on zero-extended narrow scalars (e.g. `ZExt(u8) <u 256` -> true,
    // `ZExt(u8) <=u 255` -> true, `ZExt(u8) >=u 256` -> false, `ZExt(u8) >u 255` -> false).
    if matches!(
        pred,
        ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge
    ) {
        let lhs_r = resolve_val(replacements, lhs);
        let rhs_r = resolve_val(replacements, rhs);
        let zext_max = |v: ValueId| -> Option<(u128, u8)> {
            let dst_ty = func.value_type(v)?;
            let dst_bits = dst_ty.int_bits()?;
            let meta = func.value_meta(v)?;
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let def = func.insts.get(meta.def as usize)?;
            if def.op != Opcode::ZExt {
                return None;
            }
            let src = ValueId::new(*func.inst_raw_operands(def).first()?);
            let src_bits = func.value_type(src)?.int_bits()?;
            if src_bits >= dst_bits {
                return None;
            }
            Some((mask_bits(u128::MAX, src_bits), dst_bits))
        };
        let const_masked = |v: ValueId, dst_bits: u8| -> Option<u128> {
            let (c, c_bits) = const_int_of(func, v)?;
            if c_bits != dst_bits {
                return None;
            }
            Some(mask_bits(c, dst_bits))
        };
        if let Some((max_src, dst_bits)) = zext_max(lhs_r)
            && let Some(c) = const_masked(rhs_r, dst_bits)
        {
            match pred {
                ICmpPred::Ult if c > max_src => return Some(true),
                ICmpPred::Ule if c >= max_src => return Some(true),
                ICmpPred::Uge if c > max_src => return Some(false),
                ICmpPred::Ugt if c >= max_src => return Some(false),
                _ => {}
            }
        }
        if let Some((max_src, dst_bits)) = zext_max(rhs_r)
            && let Some(c) = const_masked(lhs_r, dst_bits)
        {
            match pred {
                ICmpPred::Ugt if c > max_src => return Some(true),
                ICmpPred::Uge if c >= max_src => return Some(true),
                ICmpPred::Ule if c > max_src => return Some(false),
                ICmpPred::Ult if c >= max_src => return Some(false),
                _ => {}
            }
        }
    }

    None
}

fn invert_icmp_key(key: &ExprKey) -> Option<ExprKey> {
    let ExprKey::PureOp {
        op: Opcode::ICmp,
        ty,
        flags,
        aux,
        ops: KeyOps::Inline(arr, 2),
        shuffle: None,
    } = key
    else {
        return None;
    };
    let pred = ICmpPred::from_u16(*aux)?;
    let (lhs, rhs) = (arr[0], arr[1]);
    // Map each predicate directly to its canonical inverted `(pred, swap_operands)` form.
    let (canon_pred, swap) = match pred {
        ICmpPred::Eq => (ICmpPred::Ne, lhs.raw() > rhs.raw()),
        ICmpPred::Ne => (ICmpPred::Eq, lhs.raw() > rhs.raw()),
        ICmpPred::Slt => (ICmpPred::Sle, true),
        ICmpPred::Sle => (ICmpPred::Slt, true),
        ICmpPred::Sgt => (ICmpPred::Sle, false),
        ICmpPred::Sge => (ICmpPred::Slt, false),
        ICmpPred::Ult => (ICmpPred::Ule, true),
        ICmpPred::Ule => (ICmpPred::Ult, true),
        ICmpPred::Ugt => (ICmpPred::Ule, false),
        ICmpPred::Uge => (ICmpPred::Ult, false),
    };
    let new_ops = if swap {
        KeyOps::Inline([rhs, lhs, ValueId::INVALID], 2)
    } else {
        KeyOps::Inline([lhs, rhs, ValueId::INVALID], 2)
    };
    Some(ExprKey::PureOp {
        op: Opcode::ICmp,
        ty: *ty,
        flags: *flags,
        aux: canon_pred as u16,
        ops: new_ops,
        shuffle: None,
    })
}

fn resolve_val(replacements: &[Option<ValueId>], mut v: ValueId) -> ValueId {
    for _ in 0..64 {
        if v.is_invalid() || v.index() >= replacements.len() {
            return v;
        }
        match replacements[v.index()] {
            Some(next) if next != v => v = next,
            _ => return v,
        }
    }
    v
}

fn trivial_phi_value(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    phi_bb: BlockId,
    inst: &Inst,
    replacements: &[Option<ValueId>],
    expr_table: &FxHashMap<ExprKey, ValueId>,
) -> Option<ValueId> {
    let mut unique: Option<ValueId> = None;
    let mut all_same = true;
    let mut common_const: Option<Option<u128>> = None;
    func.for_each_phi_incoming(inst, |_, raw_v| {
        let v = resolve_val(replacements, raw_v);
        if v == inst.result {
            return;
        }
        let c = const_int_of(func, v).map(|(bits, _)| bits);
        common_const = match (common_const, c) {
            (None, Some(bits)) => Some(Some(bits)),
            (Some(Some(prev)), Some(bits)) if prev == bits => Some(Some(prev)),
            _ => Some(None),
        };
        match unique {
            None => unique = Some(v),
            Some(prev) if prev == v => {}
            Some(_) => {
                all_same = false;
            }
        }
    });
    if all_same {
        let val = unique?;
        if value_strictly_dominates_block(func, dom, val, phi_bb) {
            return Some(val);
        }
    }
    if let Some(Some(bits)) = common_const
        && let Some(res_ty) = func.value_type(inst.result)
        && let Some(&leader) = expr_table.get(&ExprKey::ConstInt { ty: res_ty, bits })
    {
        return Some(leader);
    }
    if all_same {
        return None;
    }

    // Path-sensitive Phi folding: if one dominating incoming `cand` equals every other incoming
    // on its respective incoming edge (via an edge-guarding `ICmp(Eq/Ne)` branch on `pred` or
    // `pred`'s unique predecessor), the Phi is always equal to `cand`.
    let mut found: Option<ValueId> = None;
    func.for_each_phi_incoming(inst, |_, raw_cand| {
        if found.is_some() {
            return;
        }
        let cand = resolve_val(replacements, raw_cand);
        if cand == inst.result || !value_strictly_dominates_block(func, dom, cand, phi_bb) {
            return;
        }
        let mut ok = true;
        func.for_each_phi_incoming(inst, |pred, raw_v| {
            if !ok {
                return;
            }
            let v = resolve_val(replacements, raw_v);
            if !(v == inst.result
                || v == cand
                || values_equal_on_edge(func, cfg, replacements, pred, phi_bb, v, cand))
            {
                ok = false;
            }
        });
        if ok {
            found = Some(cand);
        }
    });
    found
}

fn const_int_val_gvn(func: &Function, v: ValueId) -> Option<u128> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some(0),
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Int(c) => Some(*c),
            _ => None,
        },
        _ => None,
    }
}

fn same_val_or_const(func: &Function, a: ValueId, b: ValueId) -> bool {
    if a == b {
        return true;
    }
    if let (Some(ca), Some(cb)) = (const_int_val_gvn(func, a), const_int_val_gvn(func, b))
        && func.value_type(a) == func.value_type(b)
    {
        return ca == cb;
    }
    false
}

fn branch_eq_fact(
    func: &Function,
    replacements: &[Option<ValueId>],
    src: BlockId,
    dst: BlockId,
) -> Option<(ValueId, ValueId)> {
    let last = func.blocks[src.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let then_bb = BlockId::new(tops[1]);
    let else_bb = BlockId::new(tops[2]);
    if then_bb == else_bb || (dst != then_bb && dst != else_bb) {
        return None;
    }
    let cond = resolve_val(replacements, ValueId::new(tops[0]));
    let meta = func.value_meta(cond)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cinst = func.insts.get(meta.def as usize)?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let implies_eq = (pred == ICmpPred::Eq && dst == then_bb)
        || (pred == ICmpPred::Ne && dst == else_bb);
    if !implies_eq {
        return None;
    }
    let cops = func.inst_raw_operands(cinst);
    if cops.len() < 2 {
        return None;
    }
    Some((
        resolve_val(replacements, ValueId::new(cops[0])),
        resolve_val(replacements, ValueId::new(cops[1])),
    ))
}

fn values_equal_on_edge(
    func: &Function,
    cfg: &CfgInfo,
    replacements: &[Option<ValueId>],
    pred: BlockId,
    succ: BlockId,
    v: ValueId,
    cand: ValueId,
) -> bool {
    let matches_pair = |a: ValueId, b: ValueId| -> bool {
        (same_val_or_const(func, v, a) && same_val_or_const(func, cand, b))
            || (same_val_or_const(func, v, b) && same_val_or_const(func, cand, a))
    };
    if let Some((a, b)) = branch_eq_fact(func, replacements, pred, succ)
        && matches_pair(a, b)
    {
        return true;
    }
    if let [gp] = cfg.preds(pred)
        && let Some((a, b)) = branch_eq_fact(func, replacements, *gp, pred)
        && matches_pair(a, b)
    {
        return true;
    }
    false
}

pub(super) fn value_strictly_dominates_block(
    func: &Function,
    dom: &DomTree,
    val: ValueId,
    target_bb: BlockId,
) -> bool {
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_inst = InstId::new(meta.def);
    if def_inst.is_invalid() || def_inst.index() >= func.inst_links.len() {
        return false;
    }
    let def_bb = func.inst_links[def_inst.index()].block;
    if def_bb.is_invalid() {
        return false;
    }
    dom.strictly_dominates(def_bb, target_bb)
}

/// The bits of the no-wrap and exactness flags that say what makes the result poison, not what it is.
fn wrap_promises(op: Opcode) -> u16 {
    match op {
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Shl => InstFlags::NSW.union(InstFlags::NUW).raw(),
        Opcode::LShr | Opcode::AShr => InstFlags::EXACT.raw(),
        _ => 0,
    }
}

/// The flags of `inst` that tell its value apart from that of the same operation on the same operands.
fn without_wrap_promises(inst: &Inst) -> InstFlags {
    InstFlags(inst.flags.raw() & !wrap_promises(inst.op))
}

/// Takes from `leader` the promises that `twin`, whose uses it takes over, does not make too.
fn keep_shared_promises(func: &mut Function, leader: ValueId, twin: &Inst) {
    let promises = wrap_promises(twin.op);
    let Some(meta) = func.value_meta(leader).copied() else { return };
    if promises == 0 || meta.flags.contains(ValueFlags::IS_PARAM) {
        return;
    }
    let def = &mut func.insts[meta.def as usize];
    if def.op == twin.op {
        def.flags = InstFlags(def.flags.raw() & (twin.flags.raw() | !promises));
    }
}

fn build_expr_key(
    func: &Function,
    inst: &Inst,
    replacements: &[Option<ValueId>],
) -> Option<ExprKey> {
    if inst.result.is_invalid() || inst.op.is_terminator() || inst.op.is_eh_pad() {
        return None;
    }
    if matches!(
        inst.op,
        Opcode::Phi
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::InlineAsm | Opcode::InlineAsmBr
    ) {
        return None;
    }
    if classify_inst_effect(func, inst, None) != EffectKind::Pure {
        return None;
    }

    let res_ty = func.value_type(inst.result)?;
    match inst.op {
        Opcode::ConstZero => {
            if res_ty.is_int() {
                Some(ExprKey::ConstInt {
                    ty: res_ty,
                    bits: 0,
                })
            } else {
                Some(ExprKey::ConstZero { ty: res_ty })
            }
        }
        Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Int(c)) => {
                let bits = res_ty.int_bits().map_or(*c, |w| mask_bits(*c, w));
                Some(ExprKey::ConstInt { ty: res_ty, bits })
            }
            _ => None,
        },
        Opcode::ConstFloat => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Float(bits)) => Some(ExprKey::ConstFloat {
                ty: res_ty,
                bits: *bits,
            }),
            _ => None,
        },
        Opcode::ConstVec => match func.aux_consts.get(inst.ops_start as usize) {
            Some(ConstData::Vec { bytes, len }) => Some(ExprKey::ConstVec {
                ty: res_ty,
                bytes: *bytes,
                len: *len,
            }),
            _ => None,
        },
        Opcode::AddrOfSlot => {
            let slot = *func.inst_raw_operands(inst).first()?;
            Some(ExprKey::AddrOfSlot { slot })
        }
        Opcode::AddrOfGlobal => {
            let id = *func.inst_raw_operands(inst).first()?;
            Some(ExprKey::AddrOfGlobal {
                flags: inst.flags,
                id,
            })
        }
        _ => {
            let raw_ops = func.inst_raw_operands(inst);
            let mut aux = inst.aux;
            let ops = if raw_ops.len() <= 3 {
                let mut arr = [ValueId::INVALID; 3];
                for (dst, &w) in arr.iter_mut().zip(raw_ops.iter()) {
                    *dst = resolve_val(replacements, ValueId::new(w));
                }
                if raw_ops.len() == 2 {
                    match inst.op {
                        Opcode::Add
                        | Opcode::Mul
                        | Opcode::And
                        | Opcode::Or
                        | Opcode::Xor
                        | Opcode::AddOverflow
                        | Opcode::MulOverflow => {
                            if arr[0].raw() > arr[1].raw() {
                                arr.swap(0, 1);
                            }
                        }
                        Opcode::ICmp => {
                            if let Some(pred) = ICmpPred::from_u16(aux) {
                                match pred {
                                    ICmpPred::Eq | ICmpPred::Ne => {
                                        if arr[0].raw() > arr[1].raw() {
                                            arr.swap(0, 1);
                                        }
                                    }
                                    ICmpPred::Sgt => {
                                        arr.swap(0, 1);
                                        aux = ICmpPred::Slt as u16;
                                    }
                                    ICmpPred::Sge => {
                                        arr.swap(0, 1);
                                        aux = ICmpPred::Sle as u16;
                                    }
                                    ICmpPred::Ugt => {
                                        arr.swap(0, 1);
                                        aux = ICmpPred::Ult as u16;
                                    }
                                    ICmpPred::Uge => {
                                        arr.swap(0, 1);
                                        aux = ICmpPred::Ule as u16;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
                KeyOps::Inline(arr, raw_ops.len() as u8)
            } else {
                let vec: Vec<ValueId> = raw_ops
                    .iter()
                    .map(|&w| resolve_val(replacements, ValueId::new(w)))
                    .collect();
                KeyOps::Heap(vec)
            };

            let shuffle = if inst.op == Opcode::VecShuffle {
                let sm = func.aux_shuffles.get(inst.aux as usize).copied()?;
                aux = 0;
                Some(sm)
            } else {
                None
            };

            Some(ExprKey::PureOp {
                op: inst.op,
                ty: res_ty,
                flags: without_wrap_promises(inst),
                aux,
                ops,
                shuffle,
            })
        }
    }
}

fn operand_pool_range(func: &Function, inst: &Inst) -> (usize, usize) {
    if inst.ops_len == 0 {
        return (0, 0);
    }
    let start = inst.ops_start as usize;
    if inst.ops_len == u16::MAX {
        let count = func.operand_pool.get(start).copied().unwrap_or(0) as usize;
        (start + 1, count)
    } else {
        (start, inst.ops_len as usize)
    }
}

fn apply_replacements(func: &mut Function, replacements: &[Option<ValueId>]) {
    let num_blocks = func.blocks.len();
    for bi in 0..num_blocks {
        let mut cur = func.blocks[bi].first_inst;
        while cur.is_valid() {
            let iid = cur;
            cur = func.inst_links[iid.index()].next;
            let inst = func.insts[iid.index()];
            let (start, len) = operand_pool_range(func, &inst);

        let rewrite_slot = |pool: &mut [u32], idx: usize| {
            let cur = ValueId::new(pool[idx]);
            let rep = resolve_val(replacements, cur);
            if rep != cur {
                pool[idx] = rep.raw();
            }
        };

        match inst.op {
            Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Fence
            | Opcode::Jump
            | Opcode::Unreachable
            | Opcode::Trap
            | Opcode::LandingPad => {}
            Opcode::Phi => {
                let mut i = 1;
                while i < len {
                    rewrite_slot(&mut func.operand_pool, start + i);
                    i += 2;
                }
            }
            Opcode::Branch | Opcode::Switch | Opcode::CatchRet | Opcode::CleanupRet => {
                if len >= 1 {
                    rewrite_slot(&mut func.operand_pool, start);
                }
            }
            Opcode::Load | Opcode::AtomicLoad => {
                if len >= 1 {
                    rewrite_slot(&mut func.operand_pool, start);
                }
            }
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                for i in 0..len.min(2) {
                    rewrite_slot(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicCmpXchg | Opcode::AtomicWait
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => {
                for i in 0..len.min(3) {
                    rewrite_slot(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Invoke => {
                for i in 2..len {
                    rewrite_slot(&mut func.operand_pool, start + i);
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && let Some(tok) = cd.funclet
                {
                    cd.funclet = Some(resolve_val(replacements, tok));
                }
            }
            Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
                for i in 0..len {
                    rewrite_slot(&mut func.operand_pool, start + i);
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && let Some(tok) = cd.funclet
                {
                    cd.funclet = Some(resolve_val(replacements, tok));
                }
            }
            Opcode::CatchSwitch => {
                if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                    func.aux_eh.get_mut(inst.aux as usize)
                    && let Some(p) = *parent_pad
                {
                    *parent_pad = Some(resolve_val(replacements, p));
                }
            }
            Opcode::InlineAsm | Opcode::InlineAsmBr => {
                if let Some(asm) = func.aux_asm.get_mut(inst.aux as usize) {
                    for op in &mut asm.operands {
                        match op {
                            AsmOperandKind::In { value, .. }
                            | AsmOperandKind::InOut {
                                in_value: value, ..
                            }
                            | AsmOperandKind::InLateOut {
                                in_value: value, ..
                            } => {
                                *value = resolve_val(replacements, *value);
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                for i in 0..len {
                    rewrite_slot(&mut func.operand_pool, start + i);
                }
            }
        }
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, TypeId,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;

    #[test]
    fn gvn_deduplicates_commutative_ops_across_dom_tree_and_forwards_loads() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "gvn_test",
            vec![TypeId::I64, TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let c = fb.param(2);
            let slot = fb.create_slot(8, 8);

            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();

            fb.switch_to_block(bb0);
            let ptr = fb.addr_of_slot(slot);
            let s1 = fb.add(a, b);
            fb.store(ptr, s1, 8);
            let ld1 = fb.load(ptr, TypeId::I64, 8);
            fb.branch(c, bb1, bb2);

            fb.switch_to_block(bb1);
            // Commuted duplicate add + redundant load across single-pred dominated block!
            let s2 = fb.add(b, a);
            let ld2 = fb.load(ptr, TypeId::I64, 8);
            let r1 = fb.add(s2, ld2);
            fb.jump(bb3);

            fb.switch_to_block(bb2);
            let r2 = fb.add(ld1, a);
            fb.jump(bb3);

            fb.switch_to_block(bb3);
            let (_, phi) = fb.phi(TypeId::I64, &[(bb1, r1), (bb2, r2)]);
            fb.ret(&[phi]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &GvnPass,
            fid,
            &[
                InterpValue::i64(17),
                InterpValue::i64(25),
                InterpValue::bool_val(true),
            ],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();

        diff_check_pass(
            &module,
            &GvnPass,
            fid,
            &[
                InterpValue::i64(17),
                InterpValue::i64(25),
                InterpValue::bool_val(false),
            ],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let loads_after: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(loads_after, 0, "both store->load reads should be forwarded");
    }

    #[test]
    fn gvn_invalidates_load_on_may_alias_store_and_dedups_icmp_eq() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "gvn_alias",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();

            fb.switch_to_block(bb0);
            let ptr = fb.addr_of_slot(slot);
            fb.store(ptr, a, 8);
            let l1 = fb.load(ptr, TypeId::I64, 8);
            fb.store(ptr, b, 8);
            let l2 = fb.load(ptr, TypeId::I64, 8);
            let c1 = fb.icmp(ICmpPred::Eq, a, b);
            let c2 = fb.icmp(ICmpPred::Eq, b, a);
            let both = fb.binop(Opcode::And, InstFlags::NONE, c1, c2);
            let sum = fb.add(l1, l2);
            let res = fb.select(both, sum, l2);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &GvnPass,
            fid,
            &[InterpValue::i64(10), InterpValue::i64(20)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let icmps: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::ICmp)
            .count();
        assert_eq!(icmps, 1, "commuted icmp eq should be deduplicated");
    }

    #[test]
    fn gvn_folds_dominated_duplicate_and_inverted_bounds_check_and_select() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "gvn_dom_branch",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let idx = fb.param(0);
            let len = fb.param(1);
            let bb0 = fb.create_block();
            let bb_in = fb.create_block();
            let bb_store = fb.create_block();
            let bb_oob = fb.create_block();

            fb.switch_to_block(bb0);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(in_bounds, bb_in, bb_oob);

            fb.switch_to_block(bb_in);
            let one = fb.const_int(TypeId::I64, 1);
            let zero = fb.const_int(TypeId::I64, 0);
            let bonus = fb.select(in_bounds, one, zero);
            let oob_again = fb.icmp(ICmpPred::Uge, idx, len);
            fb.branch(oob_again, bb_oob, bb_store);

            fb.switch_to_block(bb_store);
            let ans = fb.add(idx, bonus);
            fb.ret(&[ans]);

            fb.switch_to_block(bb_oob);
            let neg1 = fb.const_int(TypeId::I64, u64::MAX as u128);
            fb.ret(&[neg1]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &GvnPass,
            fid,
            &[InterpValue::i64(3), InterpValue::i64(10)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        diff_check_pass(
            &module,
            &GvnPass,
            fid,
            &[InterpValue::i64(10), InterpValue::i64(10)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let branches: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Branch)
            .count();
        assert_eq!(branches, 1, "dominated inverted bounds check should fold to Jump");
        let selects: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Select)
            .count();
        assert_eq!(selects, 0, "dominated select on known-true cond should fold");
    }

    #[test]
    fn gvn_does_not_fold_branch_across_merge_block() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "gvn_merge_guard",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let bb0 = fb.create_block();
            let bb_alt = fb.create_block();
            let bb_merge = fb.create_block();
            let bb_t = fb.create_block();
            let bb_f = fb.create_block();

            fb.switch_to_block(bb0);
            let c = fb.icmp(ICmpPred::Ult, a, b);
            // Both true (direct) and false (via bb_alt) reach bb_merge; bb0 dominates bb_merge
            // but bb_merge has two non-backedge predecessors, so `c` is NOT known true there.
            fb.branch(c, bb_merge, bb_alt);

            fb.switch_to_block(bb_alt);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            fb.branch(c, bb_t, bb_f);

            fb.switch_to_block(bb_t);
            let one = fb.const_int(TypeId::I64, 1);
            fb.ret(&[one]);

            fb.switch_to_block(bb_f);
            let two = fb.const_int(TypeId::I64, 2);
            fb.ret(&[two]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &GvnPass,
            fid,
            &[InterpValue::i64(5), InterpValue::i64(2)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        diff_check_pass(
            &module,
            &GvnPass,
            fid,
            &[InterpValue::i64(1), InterpValue::i64(5)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(fid).unwrap();
        let branches: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Branch)
            .count();
        assert_eq!(branches, 2, "merge-block branch must NOT be folded");
    }

    #[test]
    fn gvn_forwards_slot_past_partial_param_write_end_and_folds_path_phi() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // Internal callee that only writes bytes [0..16) of param 0 (never touches offset 16).
        let callee_fid = mb.declare_function(
            "write_prefix_16",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee_fid);
            let p = fb.param(0);
            let v = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            fb.store(p, v, 8);
            let off8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(p, off8);
            fb.store(p8, v, 8);
            fb.ret(&[]);
            fb.finish();
        }
        mb.module_mut().defined_func_mut(callee_fid).unwrap().meta.linkage =
            wz_ir::Linkage::Internal;

        let caller_fid = mb.declare_function(
            "caller_partial_write",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_fid);
            let n = fb.param(0);
            let bb0 = fb.create_block();
            let bb_zero = fb.create_block();
            let bb_nz = fb.create_block();
            let bb_merge = fb.create_block();
            let slot = fb.create_slot(24, 8);

            fb.switch_to_block(bb0);
            let base = fb.addr_of_slot(slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c42 = fb.const_int(TypeId::I64, 42);
            let p16 = fb.ptr_offset(base, c16);
            fb.store(p16, c42, 8);
            fb.call(callee_fid, &[base, n], TypeId::VOID, None, None);
            // Load at offset 16 survives `write_prefix_16` (param_write_end == 16).
            let kept = fb.load(p16, TypeId::I64, 8);
            let is_z = fb.icmp(ICmpPred::Eq, n, c0);
            fb.branch(is_z, bb_zero, bb_nz);

            fb.switch_to_block(bb_zero);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_nz);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            // Path-sensitive phi: `[bb_zero: 0], [bb_nz: n]` simplifies to `n`.
            let (_, p_n) = fb.phi(TypeId::I64, &[(bb_zero, c0), (bb_nz, n)]);
            let sum = fb.add(kept, p_n);
            let res = fb.add(sum, c0);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        let after = crate::fuzz::diff_check_pipeline(
            &module,
            &pipe,
            caller_fid,
            &[InterpValue::i64(0)],
            InterpConfig::default(),
        )
        .unwrap();
        crate::fuzz::diff_check_pipeline(
            &module,
            &pipe,
            caller_fid,
            &[InterpValue::i64(9)],
            InterpConfig::default(),
        )
        .unwrap();

        let f_after = after.defined_func(caller_fid).unwrap();
        let loads: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(loads, 0, "load at offset 16 should forward past [0..16) callee write");
        let phis: usize = (0..f_after.blocks.len())
            .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f_after.insts[iid.index()].op == Opcode::Phi)
            .count();
        assert_eq!(phis, 0, "path-sensitive phi [n==0: 0, else: n] should fold to n");
    }

    #[test]
    fn gvn_shares_udiv_urem_and_hoists_same_block_div_before_rem() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "div_rem_share",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            // Reverse order in same block: URem before UDiv (as in write_mantissa_long)
            let c10000 = fb.const_int(TypeId::I64, 10000);
            let r1 = fb.binop(Opcode::URem, InstFlags::NONE, x, c10000);
            let q1 = fb.binop(Opcode::UDiv, InstFlags::NONE, x, c10000);
            // Forward order: SDiv before SRem
            let c100 = fb.const_int(TypeId::I64, 100);
            let q2 = fb.binop(Opcode::SDiv, InstFlags::NONE, q1, c100);
            let r2 = fb.binop(Opcode::SRem, InstFlags::NONE, q1, c100);
            let s1 = fb.add(r1, q2);
            let s2 = fb.add(s1, r2);
            fb.ret(&[s2]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        for v in [0i64, 1, 9999, 10000, 123456789, -987654321] {
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::i64(v)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let rems = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| matches!(f.insts[iid.index()].op, Opcode::URem | Opcode::SRem))
                .count();
            assert_eq!(rems, 0, "both URem and SRem must rewrite to x - q * C");
        }
    }

    #[test]
    fn gvn_clears_exact_flag_when_sharing_div_with_rem() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "exact_div_rem_share",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let c3 = fb.const_int(TypeId::I64, 3);
            let _q = fb.binop(Opcode::UDiv, InstFlags::EXACT, x, c3);
            let r = fb.binop(Opcode::URem, InstFlags::NONE, x, c3);
            fb.ret(&[r]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        // `x = 10` is not divisible by 3: `q` was dead in the original program, so `r = 10 % 3 = 1`
        // must NOT become poison after rewriting `r` via `q`.
        let after = crate::fuzz::diff_check_pipeline(
            &module,
            &pipe,
            fid,
            &[InterpValue::i64(10)],
            InterpConfig::default(),
        )
        .unwrap();
        let f = after.defined_func(fid).unwrap();
        for iid in f.block_insts(BlockId::new(0)) {
            let inst = f.insts[iid.index()];
            if inst.op == Opcode::UDiv {
                assert!(
                    !inst.flags.contains(InstFlags::EXACT),
                    "EXACT flag must be cleared on UDiv shared with URem"
                );
            }
        }
    }

    #[test]
    fn gvn_noalias_param_preserves_across_disjoint_call_and_invalidates_if_escaped() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive: unescaped NO_ALIAS param preserves stored/loaded value across both a
        // disjoint call and a bounded `param_write_end` call on the same param.
        {
            let mut mb = ModuleBuilder::new(target);
            let write_lo = mb.declare_function(
                "write_first_8",
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(write_lo);
                let p = fb.param(0);
                let v = fb.param(1);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                fb.store(p, v, 8);
                fb.ret(&[]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(write_lo)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let mut_other = mb.declare_extern(
                "ext_mut_other",
                wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
            );

            let fid = mb.declare_function(
                "gvn_noalias_param_disjoint",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let p_state = fb.param(0);
                let p_other = fb.param(1);
                let v = fb.param(2);
                fb.add_value_flags(p_state, ValueFlags::NO_ALIAS);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let p_hi = fb.ptr_offset(p_state, c8);
                let before = fb.load(p_hi, TypeId::I64, 8);
                fb.call(mut_other, &[p_other], TypeId::VOID, None, None);
                fb.call(write_lo, &[p_state, v], TypeId::VOID, None, None);
                let after = fb.load(p_hi, TypeId::I64, 8);
                let sum = fb.add(before, after);
                fb.ret(&[sum]);
                fb.finish();
            }

            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let loads = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            assert_eq!(
                loads, 1,
                "second load from non-captured NO_ALIAS param should forward past disjoint & prefix-write calls"
            );
        }

        // Negative: stored/escaped NO_ALIAS param must NOT forward across a call reading the escape sink.
        {
            let mut mb = ModuleBuilder::new(target);
            let mut_indirect = mb.declare_function(
                "mut_through_sink",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(mut_indirect);
                let sink = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let p = fb.load(sink, TypeId::PTR, 8);
                let c99 = fb.const_int(TypeId::I64, 99);
                fb.store(p, c99, 8);
                fb.ret(&[]);
                fb.finish();
            }

            let fid = mb.declare_function(
                "gvn_noalias_param_escaped",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let p_state = fb.param(0);
                let sink = fb.param(1);
                fb.add_value_flags(p_state, ValueFlags::NO_ALIAS);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c7 = fb.const_int(TypeId::I64, 7);
                fb.store(p_state, c7, 8);
                fb.store(sink, p_state, 8);
                fb.call(mut_indirect, &[sink], TypeId::VOID, None, None);
                let reloaded = fb.load(p_state, TypeId::I64, 8);
                fb.ret(&[reloaded]);
                fb.finish();
            }

            let m = mb.finish();
            let mut after = m.clone();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut after, None).unwrap();
            wz_ir::verify_module(&after).unwrap();

            let mut interp = wz_ir::Interpreter::new(&after, InterpConfig::default());
            let p_buf = interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
            let sink_buf = interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
            let out = interp
                .run(fid, &[InterpValue::Ptr(p_buf), InterpValue::Ptr(sink_buf)])
                .unwrap();
            assert_eq!(
                out.status,
                wz_ir::InterpStatus::Returned(vec![InterpValue::i64(99)]),
                "escaped NO_ALIAS param must reload 99 after indirect mutation, never forward stale 7"
            );
        }
    }

    #[test]
    fn gvn_propagates_unique_switch_case_constant_to_dominated_uses() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro_area = mb.add_data(
            "RO_AREA",
            1,
            wz_ir::DataSection::Rodata,
            b"areaName".to_vec(),
        );
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "switch_case_eq_prop",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (case_8, case_8_dom, shared, def_bb);
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let len = fb.param(1);
            let entry = fb.create_block();
            case_8 = fb.create_block();
            case_8_dom = fb.create_block();
            shared = fb.create_block();
            def_bb = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(
                len,
                def_bb,
                vec![(8, case_8), (4, shared), (12, shared)],
            );

            fb.switch_to_block(case_8);
            let lit = fb.addr_of_data(ro_area);
            let cmp = fb
                .call(memcmp_fn, &[p, lit, len], TypeId::I32, None, None)
                .unwrap();
            let zero = fb.const_zero(TypeId::I32);
            let is_eq = fb.icmp(ICmpPred::Eq, cmp, zero);
            fb.branch(is_eq, case_8_dom, def_bb);

            fb.switch_to_block(case_8_dom);
            let one = fb.const_int(TypeId::I64, 1);
            let plus1 = fb.add(len, one);
            fb.ret(&[plus1]);

            fb.switch_to_block(shared);
            let two = fb.const_int(TypeId::I64, 2);
            let plus2 = fb.add(len, two);
            fb.ret(&[plus2]);

            fb.switch_to_block(def_bb);
            fb.ret(&[len]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let call_iid = f
            .block_insts(case_8)
            .find(|&iid| f.insts[iid.index()].op == Opcode::Call)
            .expect("memcmp call must remain in case_8");
        let len_arg = ValueId::new(f.inst_raw_operands(&f.insts[call_iid.index()])[2]);
        assert_eq!(
            const_int_of(f, len_arg),
            Some((8, 64)),
            "unique switch case_8 must replace memcmp length arg with constant 8"
        );

        let add_dom = f
            .block_insts(case_8_dom)
            .find(|&iid| f.insts[iid.index()].op == Opcode::Add)
            .expect("add in dominated block must exist");
        let lhs_dom = ValueId::new(f.inst_raw_operands(&f.insts[add_dom.index()])[0]);
        assert_eq!(
            const_int_of(f, lhs_dom),
            Some((8, 64)),
            "dominated block must also see len == 8"
        );

        let add_shared = f
            .block_insts(shared)
            .find(|&iid| f.insts[iid.index()].op == Opcode::Add)
            .expect("add in shared block must exist");
        let lhs_shared = ValueId::new(f.inst_raw_operands(&f.insts[add_shared.index()])[0]);
        assert_eq!(
            const_int_of(f, lhs_shared),
            None,
            "shared switch target (4 and 12) must NOT replace len with a constant"
        );

        let def_ret = f.insts[f.blocks[def_bb.index()].last_inst.index()];
        let def_val = ValueId::new(f.inst_raw_operands(&def_ret)[0]);
        assert_eq!(
            const_int_of(f, def_val),
            None,
            "default_bb (also reachable from case_8) must NOT replace len with a constant"
        );
    }

    #[test]
    fn gvn_propagates_branch_eq_ne_constant_to_dominated_memcmp() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro_lit = mb.add_data(
            "RO_KEY",
            1,
            wz_ir::DataSection::Rodata,
            b"username".to_vec(),
        );
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "branch_eq_ne_prop",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (then_bb, ne_eq_bb, else_bb);
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let len = fb.param(1);
            let entry = fb.create_block();
            then_bb = fb.create_block();
            else_bb = fb.create_block();
            ne_eq_bb = fb.create_block();

            fb.switch_to_block(entry);
            let c8 = fb.const_int(TypeId::I64, 8);
            let is_8 = fb.icmp(ICmpPred::Eq, len, c8);
            fb.branch(is_8, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let lit = fb.addr_of_data(ro_lit);
            let _cmp = fb
                .call(memcmp_fn, &[p, lit, len], TypeId::I32, None, None)
                .unwrap();
            fb.ret(&[len]);

            fb.switch_to_block(else_bb);
            let c4 = fb.const_int(TypeId::I64, 4);
            let ne_4 = fb.icmp(ICmpPred::Ne, len, c4);
            fb.branch(ne_4, then_bb, ne_eq_bb);

            fb.switch_to_block(ne_eq_bb);
            let one = fb.const_int(TypeId::I64, 1);
            let plus = fb.add(len, one);
            fb.ret(&[plus]);
            fb.finish();
        }
        // NOTE: `then_bb` has two preds (`entry` and `else_bb`), so let's keep it non-dominated
        // only on the negative case; verify `ne_eq_bb` (single pred `else_bb`, false edge of
        // `len != 4`) DOES propagate constant 4!
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let add_ne = f
            .block_insts(ne_eq_bb)
            .find(|&iid| f.insts[iid.index()].op == Opcode::Add)
            .expect("add in ne_eq_bb must exist");
        let lhs_ne = ValueId::new(f.inst_raw_operands(&f.insts[add_ne.index()])[0]);
        assert_eq!(
            const_int_of(f, lhs_ne),
            Some((4, 64)),
            "false edge of `len != 4` must propagate constant 4 into dominated block"
        );
        let call_iid = f
            .block_insts(then_bb)
            .find(|&iid| f.insts[iid.index()].op == Opcode::Call)
            .expect("memcmp call must remain in then_bb");
        let len_arg = ValueId::new(f.inst_raw_operands(&f.insts[call_iid.index()])[2]);
        assert_eq!(
            const_int_of(f, len_arg),
            None,
            "multi-pred then_bb must NOT propagate constant 8"
        );
    }

    #[test]
    fn gvn_intersects_diamond_merge_mem_state_with_rpo_child_ordering() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive: `merge` is created before branch arms so `dom.children(entry)` lists `merge`
        // first; RPO sorting must visit both arms before `merge`, preserving the `idom` store
        // across a disjoint stack store and a readonly call.
        {
            let mut mb = ModuleBuilder::new(target);
            let ro_fn = mb.declare_function(
                "ro_inspect",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(ro_fn);
                let p = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let v = fb.load(p, TypeId::I64, 8);
                fb.ret(&[v]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(ro_fn)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let fid = mb.declare_function(
                "diamond_preserve",
                vec![TypeId::PTR, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let merge;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let cond = fb.param(1);
                let other_slot = fb.create_slot(8, 8);
                let entry = fb.create_block();
                // Deliberately create `merge` before `then_bb` and `else_bb`.
                merge = fb.create_block();
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();

                fb.switch_to_block(entry);
                let c42 = fb.const_int(TypeId::I64, 42);
                fb.store(p, c42, 8);
                fb.branch(cond, then_bb, else_bb);

                fb.switch_to_block(then_bb);
                let op = fb.addr_of_slot(other_slot);
                let c77 = fb.const_int(TypeId::I64, 77);
                fb.store(op, c77, 8);
                let _ = fb.call(ro_fn, &[p], TypeId::I64, None, None);
                fb.jump(merge);

                fb.switch_to_block(else_bb);
                fb.jump(merge);

                fb.switch_to_block(merge);
                let out = fb.load(p, TypeId::I64, 8);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();

            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(merge)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                0,
                "diamond merge must forward store across disjoint store + readonly call"
            );

            for cond_b in [false, true] {
                let mut interp = wz_ir::Interpreter::new(&m, InterpConfig::default());
                let buf = interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
                let res = interp
                    .run(fid, &[InterpValue::Ptr(buf), InterpValue::bool_val(cond_b)])
                    .unwrap();
                assert_eq!(res.status, wz_ir::InterpStatus::Returned(vec![InterpValue::i64(42)]));
            }
        }

        // Negative: clobbering store or clobbering call in one branch must invalidate merge load.
        for use_call in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let clobber = mb.declare_function(
                "clobber_ptr",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(clobber);
                let p = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c99 = fb.const_int(TypeId::I64, 99);
                fb.store(p, c99, 8);
                fb.ret(&[]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(clobber)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let fid = mb.declare_function(
                "diamond_clobber",
                vec![TypeId::PTR, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let merge;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let cond = fb.param(1);
                let entry = fb.create_block();
                merge = fb.create_block();
                let then_bb = fb.create_block();
                let else_bb = fb.create_block();

                fb.switch_to_block(entry);
                let c42 = fb.const_int(TypeId::I64, 42);
                fb.store(p, c42, 8);
                fb.branch(cond, then_bb, else_bb);

                fb.switch_to_block(then_bb);
                if use_call {
                    fb.call(clobber, &[p], TypeId::VOID, None, None);
                } else {
                    let c99 = fb.const_int(TypeId::I64, 99);
                    fb.store(p, c99, 8);
                }
                fb.jump(merge);

                fb.switch_to_block(else_bb);
                fb.jump(merge);

                fb.switch_to_block(merge);
                let out = fb.load(p, TypeId::I64, 8);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();

            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(merge)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "diamond merge must NOT forward stale value across clobbering branch (use_call={use_call})"
            );

            for (cond_b, expected) in [(false, 42), (true, 99)] {
                let mut interp = wz_ir::Interpreter::new(&m, InterpConfig::default());
                let buf = interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
                let res = interp
                    .run(fid, &[InterpValue::Ptr(buf), InterpValue::bool_val(cond_b)])
                    .unwrap();
                assert_eq!(
                    res.status,
                    wz_ir::InterpStatus::Returned(vec![InterpValue::i64(expected)])
                );
            }
        }
    }

    #[test]
    fn gvn_preserves_only_nonescaping_heap_alloc_across_general_call() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let build = |escape_to_sink: bool| -> (Module, wz_ir::FuncId) {
            let mut mb = ModuleBuilder::new(target);
            let alloc_fn = mb.declare_extern(
                "__rust_alloc",
                wz_ir::Signature::new(
                    vec![TypeId::I64, TypeId::I64],
                    vec![TypeId::PTR],
                    CallingConv::C,
                ),
            );
            let opaque_fn = mb.declare_extern(
                "opaque_general_call",
                wz_ir::Signature::new(vec![], vec![], CallingConv::C),
            );
            let fid = mb.declare_function(
                "heap_alloc_call_gvn",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let sink = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let sz = fb.const_int(TypeId::I64, 16);
                let align = fb.const_int(TypeId::I64, 8);
                let p = fb
                    .call(alloc_fn, &[sz, align], TypeId::PTR, None, None)
                    .unwrap();
                if escape_to_sink {
                    fb.store(sink, p, 8);
                }
                let c42 = fb.const_int(TypeId::I64, 42);
                fb.store(p, c42, 8);
                fb.call(opaque_fn, &[], TypeId::VOID, None, None);
                let v = fb.load(p, TypeId::I64, 8);
                fb.ret(&[v]);
                fb.finish();
            }
            (mb.finish(), fid)
        };

        // Positive: non-escaping fresh allocation survives an opaque general call.
        {
            let (mut m, fid) = build(false);
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(BlockId::new(0))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                0,
                "non-escaping heap alloc must forward store across opaque general call"
            );
        }

        // Negative: escaped fresh allocation must NOT forward across an opaque general call.
        {
            let (mut m, fid) = build(true);
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(BlockId::new(0))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "escaped heap alloc must NOT forward stale store across opaque general call"
            );
        }
    }

    #[test]
    fn gvn_peels_xor_zext_trunc_and_switch_loop_header_for_eq_const() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ro_key = mb.add_data(
            "RO_GEO",
            1,
            wz_ir::DataSection::Rodata,
            b"geometry".to_vec(),
        );
        let memcmp_fn = mb.declare_extern(
            "memcmp",
            wz_ir::Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "peeled_branch_and_switch_loop",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (bb_match, bb_loop, bb_exit);
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let len = fb.param(1);
            let entry = fb.create_block();
            let bb_sw = fb.create_block();
            bb_match = fb.create_block();
            bb_loop = fb.create_block();
            bb_exit = fb.create_block();

            fb.switch_to_block(entry);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c1 = fb.const_int(TypeId::I1, 1);
            let c0_64 = fb.const_zero(TypeId::I64);
            // `!(len != 8)` via `Xor(ICmp(Ne, len, 8), 1)` -> `ZExt` -> `ICmp(Ne, ..., 0)` -> `Trunc(ZExt)`
            let ne8 = fb.icmp(ICmpPred::Ne, len, c8);
            let inv = fb.binop(Opcode::Xor, InstFlags::NONE, ne8, c1);
            let zext = fb.cast(Opcode::ZExt, inv, TypeId::I64);
            let nz = fb.icmp(ICmpPred::Ne, zext, c0_64);
            let zext2 = fb.cast(Opcode::ZExt, nz, TypeId::I64);
            let cond = fb.cast(Opcode::Trunc, zext2, TypeId::I1);
            fb.branch(cond, bb_match, bb_sw);

            fb.switch_to_block(bb_match);
            let lit = fb.addr_of_data(ro_key);
            let _cmp = fb
                .call(memcmp_fn, &[p, lit, len], TypeId::I32, None, None)
                .unwrap();
            fb.ret(&[len]);

            // Switch target `bb_loop` is also a loop header (has backedge dominated by `bb_loop`).
            fb.switch_to_block(bb_sw);
            let c0 = fb.const_zero(TypeId::I64);
            fb.switch(len, bb_exit, vec![(4, bb_loop)]);

            fb.switch_to_block(bb_loop);
            let (phi_id, acc) = fb.phi(TypeId::I64, &[(bb_sw, c0)]);
            let next = fb.add(acc, len);
            fb.add_phi_incoming(phi_id, bb_loop, next);
            let done = fb.icmp(ICmpPred::Eq, next, c8);
            fb.branch(done, bb_exit, bb_loop);

            fb.switch_to_block(bb_exit);
            fb.ret(&[len]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut module, None).unwrap();
        wz_ir::verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let call_iid = f
            .block_insts(bb_match)
            .find(|&iid| f.insts[iid.index()].op == Opcode::Call)
            .unwrap();
        let len_arg = ValueId::new(f.inst_raw_operands(&f.insts[call_iid.index()])[2]);
        assert_eq!(
            const_int_of(f, len_arg),
            Some((8, 64)),
            "peeled Xor/ZExt/ICmp/Trunc branch must replace memcmp length arg with 8"
        );
        let add_loop = f
            .block_insts(bb_loop)
            .find(|&iid| f.insts[iid.index()].op == Opcode::Add)
            .unwrap();
        let rhs_loop = ValueId::new(f.inst_raw_operands(&f.insts[add_loop.index()])[1]);
        assert_eq!(
            const_int_of(f, rhs_loop),
            Some((4, 64)),
            "switch target that is also a loop header must still propagate case constant 4"
        );
    }

    #[test]
    fn gvn_arg_mem_only_preserves_non_noalias_param_across_slot_call_and_evicts_alias_or_global_write()
    {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive: `writer` is a plain (non-NO_ALIAS) Param; `fmt_local` only writes to its
        // argument pointer `local_buf` (a local StackSlot) and reads a global LUT.
        {
            let mut mb = ModuleBuilder::new(target);
            let lut = mb.add_data("DEC_LUT", 1, wz_ir::DataSection::Rodata, b"01234567".to_vec());
            let fmt_local = mb.declare_function(
                "fmt_local",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fmt_local);
                let buf = fb.param(0);
                let val = fb.param(1);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let lp = fb.addr_of_data(lut);
                let b = fb.load(lp, TypeId::I8, 1);
                let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let sum = fb.add(val, b64);
                fb.store(buf, sum, 8);
                fb.ret(&[sum]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(fmt_local)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let fid = mb.declare_function(
                "serialize_like",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let writer = fb.param(0); // deliberately NO `ValueFlags::NO_ALIAS`
                let d0 = fb.param(1);
                let local_buf = fb.create_slot(16, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let lbuf = fb.addr_of_slot(local_buf);
                let len1 = fb.load(writer, TypeId::I64, 8);
                let _ = fb
                    .call(fmt_local, &[lbuf, d0], TypeId::I64, None, None)
                    .unwrap();
                let len2 = fb.load(writer, TypeId::I64, 8);
                let sum = fb.add(len1, len2);
                fb.ret(&[sum]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(BlockId::new(0))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "non-NO_ALIAS Param load must survive arg_mem_only call writing only to local StackSlot"
            );
        }

        // Negative 1: callee writes via a loaded pointer (NOT arg_mem_only) -> must reload!
        {
            let mut mb = ModuleBuilder::new(target);
            let indirect_write = mb.declare_function(
                "indirect_write",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(indirect_write);
                let holder = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let target_p = fb.load(holder, TypeId::PTR, 8);
                let c99 = fb.const_int(TypeId::I64, 99);
                fb.store(target_p, c99, 8);
                fb.ret(&[]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(indirect_write)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let fid = mb.declare_function(
                "must_reload_indirect",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let writer = fb.param(0);
                let holder_slot = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let hp = fb.addr_of_slot(holder_slot);
                fb.store(hp, writer, 8);
                let c7 = fb.const_int(TypeId::I64, 7);
                fb.store(writer, c7, 8);
                fb.call(indirect_write, &[hp], TypeId::VOID, None, None);
                let reloaded = fb.load(writer, TypeId::I64, 8);
                fb.ret(&[reloaded]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let mut interp = wz_ir::Interpreter::new(&m, InterpConfig::default());
            let buf = interp.memory_mut().alloc_external(&[0u8; 8], 8, true);
            let out = interp.run(fid, &[InterpValue::Ptr(buf)]).unwrap();
            assert_eq!(out.status, wz_ir::InterpStatus::Returned(vec![InterpValue::i64(99)]));
        }

        // Negative 2: callee IS arg_mem_only, called with another non-NO_ALIAS Param -> must reload!
        {
            let mut mb = ModuleBuilder::new(target);
            let write_arg = mb.declare_function(
                "write_arg",
                vec![TypeId::PTR],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(write_arg);
                let p = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c55 = fb.const_int(TypeId::I64, 55);
                fb.store(p, c55, 8);
                fb.ret(&[]);
                fb.finish();
            }
            mb.module_mut()
                .defined_func_mut(write_arg)
                .unwrap()
                .meta
                .linkage = wz_ir::Linkage::Internal;

            let fid = mb.declare_function(
                "must_reload_alias_param",
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let writer = fb.param(0);
                let other = fb.param(1);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c7 = fb.const_int(TypeId::I64, 7);
                fb.store(writer, c7, 8);
                fb.call(write_arg, &[other], TypeId::VOID, None, None);
                let reloaded = fb.load(writer, TypeId::I64, 8);
                fb.ret(&[reloaded]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert_eq!(
                f.block_insts(BlockId::new(0))
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "arg_mem_only call with aliasing non-NO_ALIAS Param must evict writer"
            );
        }

        // Negative 3: Invoke @mid -> Call @leaf -> Store(GLOBAL, 999); Call @panic; Unreachable
        // must NOT propagate `allow_skip_noreturn = true` across nested Call below Invoke.
        {
            let mut mb = ModuleBuilder::new(target);
            let pers = mb.declare_extern(
                "__gxx_personality_v0",
                wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
            );
            let panic_fn = mb.declare_extern(
                "panic_unwind_helper",
                wz_ir::Signature::new(vec![], vec![], CallingConv::C),
            );
            let g_flag = mb.add_data(
                "g_unwind_flag",
                8,
                wz_ir::DataSection::Data,
                vec![0u8; 8],
            );
            let leaf_fid = mb.declare_function("leaf_store_and_panic", vec![], vec![], CallingConv::C);
            {
                let mut fb = mb.build_function(leaf_fid);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let gp = fb.addr_of_data(g_flag);
                let c999 = fb.const_int(TypeId::I64, 999);
                fb.store(gp, c999, 8);
                fb.call(panic_fn, &[], TypeId::VOID, None, None);
                fb.unreachable();
                fb.finish();
            }
            let mid_fid = mb.declare_function("mid_calls_leaf", vec![], vec![], CallingConv::C);
            {
                let mut fb = mb.build_function(mid_fid);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                fb.call(leaf_fid, &[], TypeId::VOID, None, None);
                fb.ret(&[]);
                fb.finish();
            }
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let caller_fid = mb.declare_function_with_meta(
                "caller_invokes_mid",
                wz_ir::Signature::new(vec![], vec![TypeId::I64], CallingConv::C),
                meta,
            );
            let bb_unwind;
            {
                let mut fb = mb.build_function(caller_fid);
                let bb0 = fb.create_block();
                let bb_norm = fb.create_block();
                bb_unwind = fb.create_block();
                fb.switch_to_block(bb0);
                let gp = fb.addr_of_data(g_flag);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.store(gp, c1, 8);
                fb.invoke(mid_fid, &[], TypeId::VOID, bb_norm, bb_unwind, None, None);

                fb.switch_to_block(bb_norm);
                fb.ret(&[c1]);

                fb.switch_to_block(bb_unwind);
                let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
                let (_, _) = fb.landingpad(lpad_ty, pers, true, vec![]);
                let observed = fb.load(gp, TypeId::I64, 8);
                fb.ret(&[observed]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(caller_fid).unwrap();
            assert_eq!(
                f.block_insts(bb_unwind)
                    .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                    .count(),
                1,
                "Invoke unwinding through nested Call->Unreachable global store must reload GLOBAL in unwind pad"
            );
        }
    }

    #[test]
    fn gvn_folds_strict_icmp_implies_ne_and_zext_bounds() {
        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // Part 1: Dominating `Ult(a, b)` folds `Ne(a, b)` -> true and `Eq(a, b)` -> false.
        for &(strict_pred, query_pred, expected) in &[
            (ICmpPred::Ult, ICmpPred::Ne, 10i64),
            (ICmpPred::Ult, ICmpPred::Eq, 20i64),
            (ICmpPred::Ugt, ICmpPred::Ne, 10i64),
            (ICmpPred::Slt, ICmpPred::Ne, 10i64),
            (ICmpPred::Sgt, ICmpPred::Eq, 20i64),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "strict_implies_ne",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let bb_then;
            {
                let mut fb = mb.build_function(fid);
                let a = fb.param(0);
                let b = fb.param(1);
                let bb0 = fb.create_block();
                bb_then = fb.create_block();
                let bb_else = fb.create_block();
                fb.switch_to_block(bb0);
                let sc = fb.icmp(strict_pred, a, b);
                fb.branch(sc, bb_then, bb_else);

                fb.switch_to_block(bb_then);
                let qc = fb.icmp(query_pred, a, b);
                let c10 = fb.const_int(TypeId::I64, 10);
                let c20 = fb.const_int(TypeId::I64, 20);
                let sel = fb.select(qc, c10, c20);
                fb.ret(&[sel]);

                fb.switch_to_block(bb_else);
                let c0 = fb.const_int(TypeId::I64, 0);
                fb.ret(&[c0]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            assert!(
                !f.block_insts(bb_then)
                    .any(|iid| f.insts[iid.index()].op == Opcode::Select),
                "GVN must fold Select on {query_pred:?} dominated by {strict_pred:?}"
            );
            let mut interp = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default());
            let (av, bv) = match strict_pred {
                ICmpPred::Ult | ICmpPred::Slt => (3i64, 9i64),
                _ => (9i64, 3i64),
            };
            let out = interp
                .run(fid, &[wz_ir::InterpValue::i64(av), wz_ir::InterpValue::i64(bv)])
                .unwrap();
            assert_eq!(
                out.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(expected)])
            );
        }

        // Part 2: `ZExt(u8 -> u64)` bounds checks against `256` / `255`.
        for &(pred, k, should_fold, expected) in &[
            (ICmpPred::Ult, 256u128, true, 10i64),
            (ICmpPred::Ule, 255u128, true, 10i64),
            (ICmpPred::Uge, 256u128, true, 20i64),
            (ICmpPred::Ugt, 255u128, true, 20i64),
            (ICmpPred::Ult, 255u128, false, 0i64),
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "zext_bound",
                vec![TypeId::I8],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let z = fb.cast(Opcode::ZExt, x, TypeId::I64);
                let ck = fb.const_int(TypeId::I64, k);
                let cmp = fb.icmp(pred, z, ck);
                let c10 = fb.const_int(TypeId::I64, 10);
                let c20 = fb.const_int(TypeId::I64, 20);
                let sel = fb.select(cmp, c10, c20);
                fb.ret(&[sel]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let has_select = f
                .block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::Select);
            assert_eq!(
                !has_select, should_fold,
                "ZExt(u8) {pred:?} {k} fold={should_fold}"
            );
            if should_fold {
                let mut interp = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default());
                let out = interp.run(fid, &[wz_ir::InterpValue::int(255, 8)]).unwrap();
                assert_eq!(
                    out.status,
                    wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(expected)])
                );
            }
        }
    }

    #[test]
    fn gvn_preserves_mem_state_across_pure_readonly_loop_header_only() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Positive: pure read-only loop header inherits preheader Load(p) and eliminates reload.
        let build_loop = |with_store: bool| {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                if with_store {
                    "impure_loop_mem"
                } else {
                    "pure_ro_loop_mem"
                },
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let bb_hdr;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let q = fb.param(1);
                let n = fb.param(2);
                let bb0 = fb.create_block();
                bb_hdr = fb.create_block();
                let bb_exit = fb.create_block();

                fb.switch_to_block(bb0);
                let c0 = fb.const_zero(TypeId::I64);
                let c1 = fb.const_int(TypeId::I64, 1);
                let init_v = fb.load(p, TypeId::I64, 8);
                fb.jump(bb_hdr);

                fb.switch_to_block(bb_hdr);
                let (phi_i, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
                let (phi_acc, acc) = fb.phi(TypeId::I64, &[(bb0, init_v)]);
                let loop_v = fb.load(p, TypeId::I64, 8);
                let next_acc = fb.add(acc, loop_v);
                if with_store {
                    fb.store(q, next_acc, 8);
                }
                let next_i = fb.add(i, c1);
                fb.add_phi_incoming(phi_i, bb_hdr, next_i);
                fb.add_phi_incoming(phi_acc, bb_hdr, next_acc);
                let cont = fb.icmp(ICmpPred::Ult, next_i, n);
                fb.branch(cont, bb_hdr, bb_exit);

                fb.switch_to_block(bb_exit);
                fb.ret(&[next_acc]);
                fb.finish();
            }
            (mb.finish(), fid, bb_hdr)
        };

        // Pure read-only loop: in-loop `Load(p)` must be eliminated.
        let (mut pure_mod, pure_fid, pure_hdr) = build_loop(false);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut pure_mod, None).unwrap();
        wz_ir::verify_module(&pure_mod).unwrap();
        let pf = pure_mod.defined_func(pure_fid).unwrap();
        assert!(
            !pf.block_insts(pure_hdr)
                .any(|iid| pf.insts[iid.index()].op == Opcode::Load),
            "pure read-only loop header must reuse preheader Load(p)"
        );

        // Impure loop (store to possibly-aliasing `q`): in-loop `Load(p)` must remain.
        let (mut impure_mod, impure_fid, impure_hdr) = build_loop(true);
        let mut pipe2 = crate::pipeline::OptPipeline::empty(cfg);
        pipe2.add_function_pass(GvnPass);
        pipe2.run_module(&mut impure_mod, None).unwrap();
        wz_ir::verify_module(&impure_mod).unwrap();
        let imf = impure_mod.defined_func(impure_fid).unwrap();
        assert!(
            imf.block_insts(impure_hdr)
                .any(|iid| imf.insts[iid.index()].op == Opcode::Load),
            "loop containing a possibly-aliasing Store must NOT forward preheader Load(p)"
        );
    }

    #[test]
    fn gvn_pure_nomem_inline_asm_preserves_ro_loop_load_forwarding() {
        use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let build = |is_pure: bool, with_clobber: bool| {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "ro_loop_asm",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let bb_hdr;
            {
                let mut fb = mb.build_function(fid);
                let p = fb.param(0);
                let n = fb.param(1);
                let bb0 = fb.create_block();
                bb_hdr = fb.create_block();
                let bb_exit = fb.create_block();

                fb.switch_to_block(bb0);
                let c0 = fb.const_zero(TypeId::I64);
                let c1 = fb.const_int(TypeId::I64, 1);
                let init_v = fb.load(p, TypeId::I64, 8);
                fb.jump(bb_hdr);

                fb.switch_to_block(bb_hdr);
                let (phi_i, i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
                let (phi_acc, acc) = fb.phi(TypeId::I64, &[(bb0, init_v)]);
                let loop_v = fb.load(p, TypeId::I64, 8);
                let asm = AsmData {
                    template: "nop".to_string(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".to_string(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_string(),
                            value: loop_v,
                        },
                    ],
                    clobbers: if with_clobber {
                        vec!["memory".to_string()]
                    } else {
                        Vec::new()
                    },
                    options: AsmOptions {
                        pure_asm: is_pure,
                        nomem: is_pure,
                        nostack: is_pure,
                        ..AsmOptions::default()
                    },
                };
                let asm_out = fb.inline_asm(asm, TypeId::I64).unwrap();
                let next_acc = fb.add(acc, asm_out);
                let next_i = fb.add(i, c1);
                fb.add_phi_incoming(phi_i, bb_hdr, next_i);
                fb.add_phi_incoming(phi_acc, bb_hdr, next_acc);
                let cont = fb.icmp(ICmpPred::Ult, next_i, n);
                fb.branch(cont, bb_hdr, bb_exit);

                fb.switch_to_block(bb_exit);
                fb.ret(&[next_acc]);
                fb.finish();
            }
            (mb.finish(), fid, bb_hdr)
        };

        // Pure nomem nostack empty-clobber InlineAsm: preheader Load(p) must be reused.
        let (mut pure_mod, pure_fid, pure_hdr) = build(true, false);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut pure_mod, None).unwrap();
        wz_ir::verify_module(&pure_mod).unwrap();
        let pf = pure_mod.defined_func(pure_fid).unwrap();
        assert!(
            !pf.block_insts(pure_hdr)
                .any(|iid| pf.insts[iid.index()].op == Opcode::Load),
            "pure nomem InlineAsm must NOT block GVN preheader Load(p) forwarding"
        );

        // Impure InlineAsm (non-pure): Load(p) must remain.
        let (mut impure_mod, impure_fid, impure_hdr) = build(false, false);
        let mut pipe2 = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe2.add_function_pass(GvnPass);
        pipe2.run_module(&mut impure_mod, None).unwrap();
        wz_ir::verify_module(&impure_mod).unwrap();
        let imf = impure_mod.defined_func(impure_fid).unwrap();
        assert!(
            imf.block_insts(impure_hdr)
                .any(|iid| imf.insts[iid.index()].op == Opcode::Load),
            "impure InlineAsm must block GVN preheader Load(p) forwarding"
        );

        // Pure+nomem InlineAsm with clobbers: Load(p) must remain.
        let (mut clob_mod, clob_fid, clob_hdr) = build(true, true);
        let mut pipe3 = crate::pipeline::OptPipeline::empty(cfg);
        pipe3.add_function_pass(GvnPass);
        pipe3.run_module(&mut clob_mod, None).unwrap();
        wz_ir::verify_module(&clob_mod).unwrap();
        let cf = clob_mod.defined_func(clob_fid).unwrap();
        assert!(
            cf.block_insts(clob_hdr)
                .any(|iid| cf.insts[iid.index()].op == Opcode::Load),
            "InlineAsm with clobbers must block GVN preheader Load(p) forwarding"
        );
    }

    #[test]
    fn gvn_sret_narrow_const_memset_lifetime_and_readonly_asm_forwarding() {
        use wz_ir::{AsmData, AsmOptions, ParamAttrs, Signature};

        let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // 1. Positive: sret zero store -> I64 + narrow I8/I32 loads across unrelated Lifetime
        //    markers and a readonly (non-pure_asm) InlineAsm all forward to 0.
        {
            let mut mb = ModuleBuilder::new(target);
            let sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust)
                .with_param_attrs(vec![ParamAttrs::SRET]);
            let fid = mb.declare_function_with_meta(
                "sret_zero_fwd",
                sig,
                wz_ir::FunctionMeta::new(target.features),
            );
            let caller = mb.declare_function(
                "sret_zero_caller",
                vec![],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let out = fb.param(0);
                let other_slot = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let z64 = fb.const_zero(TypeId::I64);
                let off4 = fb.const_int(TypeId::I64, 4);
                fb.store(out, z64, 8);
                fb.lifetime_start(other_slot);
                fb.lifetime_end(other_slot);
                let ro_asm = AsmData {
                    template: "nop".to_string(),
                    operands: vec![],
                    clobbers: vec!["cc".to_string()],
                    options: AsmOptions {
                        readonly: true,
                        ..AsmOptions::default()
                    },
                };
                let _ = fb.inline_asm(ro_asm, TypeId::VOID);
                let l64 = fb.load(out, TypeId::I64, 8);
                let l8 = fb.load(out, TypeId::I8, 1);
                let p4 = fb.ptr_offset(out, off4);
                let l32 = fb.load(p4, TypeId::I32, 4);
                let l8_64 = fb.cast(Opcode::ZExt, l8, TypeId::I64);
                let l32_64 = fb.cast(Opcode::ZExt, l32, TypeId::I64);
                let s1 = fb.add(l64, l8_64);
                let s2 = fb.add(s1, l32_64);
                fb.ret(&[s2]);
                fb.finish();
            }
            {
                let mut fb = mb.build_function(caller);
                let s = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let p = fb.addr_of_slot(s);
                let r = fb.call(fid, &[p], TypeId::I64, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let loads = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            assert_eq!(loads, 0, "all sret zero/narrow loads must forward across unrelated lifetime + readonly asm");
            // `wz_ir::Interpreter` returns `Err(UnsupportedInlineAsm)` on `InlineAsm`,
            // so soundness is checked via `verify_module` + IR assertions above (non-asm
            // forwarding subtests below run differential checks under `Interpreter`).
            let _ = caller;
        }

        // 2. Positive: little-endian narrow load from ConstInt store & Memset(0xff, 8) & 2-pred merge.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "le_const_and_memset_fwd",
                vec![TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let bb_merge;
            {
                let mut fb = mb.build_function(fid);
                let flag = fb.param(0);
                let slot_a = fb.create_slot(8, 8);
                let slot_b = fb.create_slot(8, 8);
                let slot_c = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                let bb_t = fb.create_block();
                let bb_f = fb.create_block();
                bb_merge = fb.create_block();

                fb.switch_to_block(bb0);
                let pa = fb.addr_of_slot(slot_a);
                let pb = fb.addr_of_slot(slot_b);
                let pc = fb.addr_of_slot(slot_c);
                let off1 = fb.const_int(TypeId::I64, 1);
                let c_magic = fb.const_int(TypeId::I64, 0x0102_0304_0506_0708);
                fb.store(pa, c_magic, 8);
                let pa1 = fb.ptr_offset(pa, off1);
                let b1 = fb.load(pa1, TypeId::I8, 1);
                let b1_64 = fb.cast(Opcode::ZExt, b1, TypeId::I64);
                let cff = fb.const_int(TypeId::I8, 0xff);
                let c8 = fb.const_int(TypeId::I64, 8);
                fb.memset(pb, cff, c8, 8, false);
                let m8 = fb.load(pb, TypeId::I8, 1);
                let m8_64 = fb.cast(Opcode::ZExt, m8, TypeId::I64);
                let sum0 = fb.add(b1_64, m8_64);
                fb.branch(flag, bb_t, bb_f);

                fb.switch_to_block(bb_t);
                let z_t = fb.const_zero(TypeId::I64);
                fb.store(pc, z_t, 8);
                fb.jump(bb_merge);

                fb.switch_to_block(bb_f);
                let zb = fb.const_zero(TypeId::I8);
                fb.memset(pc, zb, c8, 8, false);
                fb.jump(bb_merge);

                fb.switch_to_block(bb_merge);
                let mc = fb.load(pc, TypeId::I64, 8);
                let out = fb.add(sum0, mc);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let total_loads: usize = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            assert_eq!(total_loads, 0, "LE sub-slice, memset(0xff), and merged zero loads must all forward");
            for flag in [true, false] {
                let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
                    .run(fid, &[wz_ir::InterpValue::bool_val(flag)])
                    .unwrap();
                assert_eq!(
                    res.status,
                    wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(0x07 + 0xff)]),
                    "unexpected value for flag={flag}"
                );
            }
        }

        // 3. Negative: aliasing partial Store, matching LifetimeEnd, and writable InlineAsm
        //    must each block forwarding.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_forwarding_blockers",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let out = fb.param(0);
                let slot = fb.create_slot(8, 8);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let z64 = fb.const_zero(TypeId::I64);
                let off2 = fb.const_int(TypeId::I64, 2);
                let c5 = fb.const_int(TypeId::I8, 5);
                fb.store(out, z64, 8);
                let o2 = fb.ptr_offset(out, off2);
                fb.store(o2, c5, 1);
                let l_alias = fb.load(out, TypeId::I64, 8);

                let sp = fb.addr_of_slot(slot);
                fb.store(sp, z64, 8);
                fb.lifetime_end(slot);
                let l_life = fb.load(sp, TypeId::I64, 8);

                fb.store(out, z64, 8);
                let rw_asm = AsmData {
                    template: "nop".to_string(),
                    operands: vec![],
                    clobbers: vec![],
                    options: AsmOptions::default(),
                };
                let _ = fb.inline_asm(rw_asm, TypeId::VOID);
                let l_asm = fb.load(out, TypeId::I64, 8);

                let s1 = fb.add(l_alias, l_life);
                let s2 = fb.add(s1, l_asm);
                fb.ret(&[s2]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let loads = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            assert_eq!(loads, 3, "partial aliasing store, matching LifetimeEnd, and rw InlineAsm must block forwarding");
        }

        // 4. Negative: negative relative offset (d_load.const_off < d_store.const_off) must NOT
        //    underflow/wrap and forward from a store at a higher offset.
        {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "neg_negative_rel_offset",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let out = fb.param(0);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let off8 = fb.const_int(TypeId::I64, 8);
                let p8 = fb.ptr_offset(out, off8);
                let c_magic = fb.const_int(TypeId::I64, 0x1122_3344_5566_7788);
                fb.store(p8, c_magic, 8);
                let b0 = fb.load(out, TypeId::I8, 1);
                let res = fb.cast(Opcode::ZExt, b0, TypeId::I64);
                fb.ret(&[res]);
                fb.finish();
            }
            let mut m = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
            pipe.add_function_pass(GvnPass);
            pipe.run_module(&mut m, None).unwrap();
            wz_ir::verify_module(&m).unwrap();
            let f = m.defined_func(fid).unwrap();
            let loads = f
                .block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count();
            assert_eq!(loads, 1, "load before stored offset must NOT wrap-forward");
        }
    }

    fn text_after_gvn(source: &str, args: &[InterpValue]) -> String {
        let orig = wz_ir::parse_module(&format!("target = \"aarch64-apple-darwin\"\n{source}")).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, orig.target);
        let id = FuncId::new(0);
        let opt = diff_check_pass(&orig, &GvnPass, id, args, cfg, InterpConfig::default()).unwrap();
        wz_ir::print::print_function(&opt, opt.defined_func(id).unwrap())
    }

    #[test]
    fn gvn_merges_operations_that_differ_in_wrap_promises_and_keeps_the_shared_ones() {
        for (op, first, second, merged) in [
            ("shl", ".nuw", ".wrap", ".wrap"),
            ("shl", ".wrap", ".nuw", ".wrap"),
            ("mul", ".nsw.nuw", ".nuw", ".nuw"),
            ("add", ".nsw", ".nuw", ".wrap"),
            ("sub", ".nsw", ".nsw", ".nsw"),
            ("lshr", ".exact", "", ""),
            ("lshr", ".exact", ".exact", ".exact"),
        ] {
            let text = text_after_gvn(
                &format!(
                    "func @twins(%x: i64) -> [i64, i64] {{
bb0:
  %c: i64 = const.i64 3
  %a: i64 = {op}{first} %x, %c
  %b: i64 = {op}{second} %x, %c
  ret %a, %b
}}"
                ),
                &[InterpValue::int(8, 64)],
            );
            assert_eq!(text.matches(&format!(" = {op}")).count(), 1, "{text}");
            assert!(text.contains(&format!(" = {op}{merged} ")), "{first} {second}\n{text}");
        }
    }

    #[test]
    fn gvn_forwards_a_load_across_relaxed_atomics_that_cannot_write_it() {
        for (between, loads) in [
            ("%t: i64 = atomic_load.relaxed %q, align 8", 1),
            ("atomic_store.relaxed %q, %x, align 8", 1),
            ("atomic_store.relaxed %p, %x, align 8", 2),
            ("atomic_store.relaxed %u, %x, align 8", 2),
            ("%t: i64 = atomic_load.acquire %q, align 8", 2),
            ("%t: i64 = atomic_load.seq_cst %q, align 8", 2),
            ("atomic_store.release %q, %x, align 8", 2),
            ("fence.acquire", 2),
        ] {
            let source = format!(
                "func @around(%u: ptr, %v: ptr, %x: i64) -> [i64, i64] {{
bb0:
  %o: i64 = const.i64 64
  %p: ptr = ptr_offset %v, %o
  %n: i64 = const.i64 72
  %q: ptr = ptr_offset %v, %n
  %a: i64 = load %p, align 8
  {between}
  %b: i64 = load %p, align 8
  ret %a, %b
}}"
            );
            let module =
                wz_ir::parse_module(&format!("target = \"aarch64-apple-darwin\"\n{source}")).unwrap();
            let cfg = OptPipelineConfig::for_level(OptLevel::Default, module.target);
            let id = FuncId::new(0);
            let mut func = module.defined_func(id).unwrap().clone();
            GvnPass.run(&mut func, None, &cfg, &mut FunctionAnalysisCache::new()).unwrap();
            let kept = (0..func.blocks.len())
                .flat_map(|b| func.block_insts(BlockId::from_usize(b)))
                .filter(|i| func.insts[i.index()].op == Opcode::Load)
                .count();
            assert_eq!(kept, loads, "{between}");
        }
    }
}
