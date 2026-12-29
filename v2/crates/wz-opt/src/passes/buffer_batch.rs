//! Buffer byte-append batching & capacity-check hoisting pass (`BufferAppendBatchPass`).
//!
//! Optimizes straight-line and unrolled `Vec<u8>::push` / byte-buffer append sequences:
//! 1. **Chained capacity-check hoisting**: transforms `k >= 2` sequential guarded pushes
//!    (`if len == cap { grow() } buf[len] = b_i; len += 1;`) into a single upfront
//!    fast-path check `cap - len >= k` jumping to a straight-line `batch_fast` block
//!    that writes all `k` bytes contiguously (coalescing constant/scalar runs into native
//!    `I16`/`I32`/`I64` stores) and commits `len + k` once, while falling back to the
//!    original step-by-step chain when `cap - len < k` (preserving exact grow timing and
//!    OOM semantics!).
//! 2. **Intra-block contiguous byte-store & length-commit coalescing**: eliminates redundant
//!    intermediate length stores interleaved with contiguous byte writes and merges
//!    2/4/8-byte constant-offset byte stores into native wide stores.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, DataSection, FuncEntry, Function, ICmpPred, Inst, InstFlags, InstId,
    Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::alias::{
    AliasResult, EscapeKind, PtrDecomp, alias_decomposed, compute_escape_map, decompose_ptr,
};
use crate::passes::util::{
    const_int_of, insert_const_int_before, mask_bits, unlink_inst_clean,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Maximum number of byte-append stages batched in one hoisted capacity check.
const MAX_BATCH_STAGES: usize = 16;

/// Hoists `Vec::push` capacity checks and batches contiguous byte writes + single length commit.
#[derive(Clone, Copy, Debug, Default)]
pub struct BufferAppendBatchPass;

impl FunctionPass for BufferAppendBatchPass {
    fn name(&self) -> &'static str {
        "buffer-append-batch"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive) {
            return Ok(PreservedAnalyses::ALL);
        }
        if !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64) {
            return Ok(PreservedAnalyses::ALL);
        }
        if func.blocks.is_empty() || func.insts.len() < 4 {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast pre-scan: require at least 2 non-volatile I8 stores.
        let mut i8_stores = 0usize;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                if inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE) {
                    let ops = func.inst_raw_operands(inst);
                    if ops.len() >= 2
                        && func.value_type(ValueId::new(ops[1])) == Some(TypeId::I8)
                    {
                        i8_stores += 1;
                        if i8_stores >= 2 {
                            break;
                        }
                    }
                }
            }
            if i8_stores >= 2 {
                break;
            }
        }
        if i8_stores < 2 {
            return Ok(PreservedAnalyses::ALL);
        }

        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let effects = analyses.module_effects_arc();
        let escapes = compute_escape_map(func, effects.as_deref());

        let mut cfg_changed = false;
        let mut mem_changed = false;

        // Phase 1: Hoist capacity checks across chained `Vec::push`-style guard blocks.
        if func.blocks.len() >= 3
            && hoist_chained_push_checks(func, module, ptr_bytes, &escapes, analyses)
        {
            cfg_changed = true;
        }

        // Phase 2: Coalesce straight-line contiguous byte writes & redundant intermediate len commits.
        if batch_intra_block_byte_appends(func, module, ptr_bytes, &escapes) {
            mem_changed = true;
        }

        if cfg_changed {
            Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS))
        } else if mem_changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 1: Chained capacity-check hoisting (`cap - len >= k`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BufSource {
    Direct(ValueId),
    Loaded { addr: ValueId, align: u32 },
}

#[derive(Clone, Debug)]
struct PushStage {
    fast_bb: BlockId,
    len_next: ValueId,
    len_store_iid: InstId,
    byte_val: ValueId,
    /// Pure ALU + `.rodata` load instructions inside `fast_bb` (in block order) required to
    /// materialize `byte_val` when `byte_val` does not already dominate `entry_check_bb`.
    byte_setup: Vec<InstId>,
    store_align: u32,
    len_store_align: u32,
    next_bb: BlockId,
    /// True when the stage's block ends in a non-capacity `Branch` (e.g. a loop backedge
    /// after the final `Vec::push`), requiring a post-`len_store_iid` split into `cont_bb`.
    trailing_branch: bool,
}

#[derive(Clone, Debug)]
struct PushChain {
    /// Block containing the first capacity check (`br need_grow, slow_0, fast_0`).
    entry_check_bb: BlockId,
    /// The `ICmp` + `Branch` terminator in `entry_check_bb`.
    entry_branch_iid: InstId,
    buf_source: BufSource,
    len_ptr: ValueId,
    len0: ValueId,
    cap: ValueId,
    len_ty: TypeId,
    stages: Vec<PushStage>,
    /// Final continuation block jumped to by the last stage's `fast_bb` (`INVALID` if
    /// the last stage has `trailing_branch = true` and must be split after `len_store_iid`).
    cont_bb: BlockId,
}

fn load_addr_and_align(func: &Function, v: ValueId) -> Option<(ValueId, u32)> {
    let m = func.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(m.def as usize)?;
    if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    (ops.len() >= 2).then(|| (ValueId::new(ops[0]), ops[1].max(1)))
}

fn is_rodata_ptr(func: &Function, module: Option<&Module>, mut p: ValueId) -> bool {
    let Some(m) = module else {
        return false;
    };
    for _ in 0..6 {
        let Some(meta) = func.value_meta(p) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfGlobal
                if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) && !ops.is_empty() =>
            {
                return m
                    .data_objects
                    .get(ops[0] as usize)
                    .is_some_and(|d| d.section == DataSection::Rodata && !d.writable);
            }
            Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                p = ValueId::new(ops[0]);
            }
            _ => return false,
        }
    }
    false
}

fn matches_add_const(func: &Function, v: ValueId, base: ValueId, delta: u128) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let a0 = ValueId::new(ops[0]);
    let a1 = ValueId::new(ops[1]);
    (a0 == base && const_int_of(func, a1).is_some_and(|(c, _)| c == delta))
        || (a1 == base && const_int_of(func, a0).is_some_and(|(c, _)| c == delta))
}

/// If `bb` is a single-predecessor trampoline whose only instruction is `Jump(target)`,
/// returns `Some(target)`.
fn skip_empty_jump(
    func: &Function,
    cfg_info: &crate::analysis::CfgInfo,
    pred: BlockId,
    bb: BlockId,
) -> Option<BlockId> {
    if cfg_info.preds(bb) != [pred] {
        return None;
    }
    let first = func.blocks[bb.index()].first_inst;
    let last = func.blocks[bb.index()].last_inst;
    if !first.is_valid() || first != last {
        return None;
    }
    let term = func.insts[first.index()];
    if term.op != Opcode::Jump {
        return None;
    }
    let target = BlockId::new(*func.inst_raw_operands(&term).first()?);
    (target != bb && target != pred).then_some(target)
}

/// Returns `Some((vec_ptr, slow_via, slow_tramp))` if `slow_bb` is a single-predecessor `RawVec`
/// grow/reserve block entered from `chk_bb` that reaches `fast_bb` directly or via a single
/// empty `Jump` trampoline `slow_tramp`.
fn match_raw_vec_grow_block(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &crate::analysis::CfgInfo,
    chk_bb: BlockId,
    slow_bb: BlockId,
    fast_bb: BlockId,
) -> Option<(ValueId, BlockId, Option<BlockId>)> {
    let m = module?;
    if cfg_info.preds(slow_bb) != [chk_bb] {
        return None;
    }
    let last = func.blocks[slow_bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term = func.insts[last.index()];
    let mut vec_ptr: Option<ValueId> = None;
    let check_call = |inst: &Inst| -> Option<ValueId> {
        let cd = func.aux_calls.get(inst.aux as usize)?;
        let CallTarget::Direct(cid) = cd.target else {
            return None;
        };
        let name = match *m.func_index.get(cid.index())? {
            FuncEntry::Defined(di) => m.functions.get(di as usize)?.name.as_str(),
            FuncEntry::Extern(ei) => m.extern_funcs.get(ei as usize)?.name.as_str(),
        };
        let is_raw_vec_grow = (name.contains("RawVec") || name.contains("raw_vec"))
            && (name.contains("grow_one")
                || name.contains("do_reserve_and_handle")
                || name.contains("reserve"));
        if !is_raw_vec_grow {
            return None;
        }
        let ops = func.inst_raw_operands(inst);
        let arg0 = if inst.op == Opcode::Invoke {
            *ops.get(2)?
        } else {
            *ops.first()?
        };
        Some(ValueId::new(arg0))
    };
    let (slow_via, slow_tramp) = if term.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&term);
        let norm = BlockId::new(*ops.first()?);
        vec_ptr = check_call(&term);
        if norm == fast_bb {
            (slow_bb, None)
        } else if skip_empty_jump(func, cfg_info, slow_bb, norm) == Some(fast_bb) {
            (norm, Some(norm))
        } else {
            return None;
        }
    } else if term.op == Opcode::Jump {
        let target = BlockId::new(*func.inst_raw_operands(&term).first()?);
        for iid in func.block_insts(slow_bb) {
            if iid == last {
                break;
            }
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Call {
                if vec_ptr.is_some() {
                    return None;
                }
                vec_ptr = check_call(&inst);
                if vec_ptr.is_none() {
                    return None;
                }
            }
        }
        if target == fast_bb {
            (slow_bb, None)
        } else if skip_empty_jump(func, cfg_info, slow_bb, target) == Some(fast_bb) {
            (target, Some(target))
        } else {
            return None;
        }
    } else {
        return None;
    };
    Some((vec_ptr?, slow_via, slow_tramp))
}

/// Checks whether the fast target reached from `chk_bb` (directly or through a single empty
/// `Jump` trampoline) is entered strictly from `chk_bb` (either alone, or alongside a single-pred
/// `RawVec` grow `slow_bb` that rejoins directly or via an empty `Jump` trampoline, with no `Phi`s).
/// Returns `Some((resolved_fast_bb, fast_tramp, opt_raw_vec_ptr, slow_tramp))`.
fn fast_bb_preds_ok(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &crate::analysis::CfgInfo,
    chk_bb: BlockId,
    fast_edge: BlockId,
    slow_bb: BlockId,
) -> Option<(BlockId, Option<BlockId>, Option<ValueId>, Option<BlockId>)> {
    let (fast_bb, fast_via, fast_tramp) =
        if let Some(target) = skip_empty_jump(func, cfg_info, chk_bb, fast_edge) {
            (target, fast_edge, Some(fast_edge))
        } else {
            (fast_edge, chk_bb, None)
        };
    let preds = cfg_info.preds(fast_bb);
    if preds == [fast_via] {
        return Some((fast_bb, fast_tramp, None, None));
    }
    if preds.len() == 2 {
        let first = func.blocks[fast_bb.index()].first_inst;
        if first.is_valid() && func.insts[first.index()].op == Opcode::Phi {
            return None;
        }
        let (vp, slow_via, slow_tramp) =
            match_raw_vec_grow_block(func, module, cfg_info, chk_bb, slow_bb, fast_bb)?;
        if (preds[0] == fast_via && preds[1] == slow_via)
            || (preds[0] == slow_via && preds[1] == fast_via)
        {
            return Some((fast_bb, fast_tramp, Some(vp), slow_tramp));
        }
    }
    None
}

/// Collects the dependency slice of pure ALU + `.rodata` load instructions inside `chain_blocks`
/// (earlier fast blocks in the same push chain and the current `fast_bb`) needed to compute
/// `byte_val` when `byte_val` does not already dominate `start_bb`.
fn collect_byte_setup(
    func: &Function,
    module: Option<&Module>,
    dom: &crate::analysis::DomTree,
    start_bb: BlockId,
    chain_blocks: &[BlockId],
    byte_val: ValueId,
) -> Option<Vec<InstId>> {
    if value_dominates_bb(func, dom, byte_val, start_bb) {
        return Some(Vec::new());
    }
    let mut needed: FxHashSet<InstId> = FxHashSet::default();
    let mut work = vec![byte_val];
    while let Some(v) = work.pop() {
        if value_dominates_bb(func, dom, v, start_bb) {
            continue;
        }
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let iid = InstId::new(meta.def);
        if !chain_blocks.contains(&func.inst_links[iid.index()].block) {
            return None;
        }
        if !needed.insert(iid) {
            continue;
        }
        if needed.len() > 8 {
            return None;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::AddrOfGlobal
            | Opcode::PtrOffset
            | Opcode::Add
            | Opcode::Sub
            | Opcode::LShr
            | Opcode::Shl
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Select
            | Opcode::Bitcast => {
                crate::passes::util::for_each_inst_value_use(func, &inst, |u| work.push(u));
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                let p = ValueId::new(ops[0]);
                if !is_rodata_ptr(func, module, p) {
                    return None;
                }
                work.push(p);
            }
            _ => return None,
        }
    }
    let mut ordered = Vec::with_capacity(needed.len());
    for &cb in chain_blocks {
        for id in func.block_insts(cb) {
            if needed.contains(&id) {
                ordered.push(id);
            }
        }
    }
    Some(ordered)
}

fn match_capacity_branch(
    func: &Function,
    bb: BlockId,
) -> Option<(InstId, ValueId, ValueId, BlockId, BlockId)> {
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let then_bb = BlockId::new(ops[1]);
    let else_bb = BlockId::new(ops[2]);
    if then_bb == else_bb || then_bb == bb || else_bb == bb {
        return None;
    }
    let cm = func.value_meta(cond)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts.get(cm.def as usize)?;
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let cops = func.inst_raw_operands(cmp_inst);
    if cops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(cops[0]);
    let rhs = ValueId::new(cops[1]);
    let ty = func.value_type(lhs)?;
    if ty != TypeId::I64 {
        return None;
    }
    // Normalize to `(branch_iid, len, cap, fast_bb, slow_bb)` where `fast_bb` is entered iff
    // `len < cap` (unsigned) — i.e., `cap - len >= 1`.
    match pred {
        ICmpPred::Eq => Some((last, lhs, rhs, else_bb, then_bb)),
        ICmpPred::Ne => Some((last, lhs, rhs, then_bb, else_bb)),
        ICmpPred::Ult => Some((last, lhs, rhs, then_bb, else_bb)),
        ICmpPred::Uge => Some((last, lhs, rhs, else_bb, then_bb)),
        ICmpPred::Ugt => Some((last, rhs, lhs, then_bb, else_bb)),
        ICmpPred::Ule => Some((last, rhs, lhs, else_bb, then_bb)),
        _ => None,
    }
}

struct MatchedFastPush {
    buf_source: BufSource,
    buf_val: ValueId,
    len_ptr: ValueId,
    byte_val: ValueId,
    len_next: ValueId,
    len_store_iid: InstId,
    store_align: u32,
    len_store_align: u32,
    next_bb: BlockId,
    next_slow_bb: Option<BlockId>,
    fused_next_check: bool,
    trailing_branch: bool,
}

/// Checks whether `fast_bb` is a clean single-byte append block:
/// `p = PtrOffset(buf, len_in); Store(p, byte_val); len_next = Add(len_in, 1); Store(len_ptr, len_next); Jump(next_bb)`
/// (or with `Branch` to the next capacity check directly inside `fast_bb`, optional `.rodata`/ALU
/// byte computation, and optional `buf`/`cap` reloads from the `Vec` header).
#[allow(clippy::too_many_arguments)]
fn match_fast_push_block(
    func: &Function,
    module: Option<&Module>,
    fast_bb: BlockId,
    expected_buf: Option<BufSource>,
    expected_len_ptr: Option<ValueId>,
    len0: ValueId,
    stage_idx: u128,
    expected_len_in: ValueId,
    expected_cap: ValueId,
    expected_cap_addr: Option<ValueId>,
) -> Option<MatchedFastPush> {
    let mut byte_store: Option<(ValueId, ValueId, u32)> = None;
    let mut len_store: Option<(InstId, ValueId, ValueId, u32)> = None;
    let mut len_next: Option<ValueId> = None;
    let mut buf_source_found: Option<BufSource> = None;
    let mut buf_val_found: Option<ValueId> = None;

    let last = func.blocks[fast_bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    for iid in func.block_insts(fast_bb) {
        if iid == last {
            break;
        }
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::AddrOfGlobal
            | Opcode::PtrOffset
            | Opcode::Add
            | Opcode::Sub
            | Opcode::LShr
            | Opcode::Shl
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Select
            | Opcode::Bitcast
            | Opcode::ICmp => {
                // Allowed pure address / byte-compute / increment / next-check ops.
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                let p = ValueId::new(ops[0]);
                let ok_rodata = is_rodata_ptr(func, module, p);
                let ok_cap = expected_cap_addr == Some(p);
                let ok_buf = match expected_buf {
                    Some(BufSource::Loaded { addr, .. }) => p == addr,
                    None => func.value_type(inst.result) == Some(TypeId::PTR),
                    Some(BufSource::Direct(_)) => false,
                };
                if !ok_rodata && !ok_cap && !ok_buf {
                    return None;
                }
            }
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                let align = ops[2].max(1);
                let vty = func.value_type(val)?;
                if vty == TypeId::I8 && byte_store.is_none() {
                    // `dst` must be `PtrOffset(buf, expected_len_in)` (or folded `Add(len0, stage_idx)`).
                    let dm = func.value_meta(dst)?;
                    if dm.flags.contains(ValueFlags::IS_PARAM) {
                        return None;
                    }
                    let po = func.insts.get(dm.def as usize)?;
                    if po.op != Opcode::PtrOffset {
                        return None;
                    }
                    let pops = func.inst_raw_operands(po);
                    if pops.len() < 2 {
                        return None;
                    }
                    let b = ValueId::new(pops[0]);
                    let off = ValueId::new(pops[1]);
                    let off_ok = off == expected_len_in
                        || (stage_idx > 0 && matches_add_const(func, off, len0, stage_idx));
                    if !off_ok {
                        return None;
                    }
                    let b_src = if let Some((baddr, balign)) = load_addr_and_align(func, b)
                        && func
                            .value_meta(b)
                            .is_some_and(|m| !m.flags.contains(ValueFlags::IS_PARAM)
                                && func.inst_links[m.def as usize].block == fast_bb)
                    {
                        BufSource::Loaded {
                            addr: baddr,
                            align: balign,
                        }
                    } else {
                        BufSource::Direct(b)
                    };
                    if let Some(eb) = expected_buf {
                        let matched = match (eb, b_src) {
                            (BufSource::Direct(x), BufSource::Direct(y)) => x == y,
                            (
                                BufSource::Loaded { addr: a1, .. },
                                BufSource::Loaded { addr: a2, .. },
                            ) => a1 == a2,
                            (BufSource::Loaded { addr: a1, .. }, BufSource::Direct(y)) => {
                                load_addr_and_align(func, y).is_some_and(|(a2, _)| a1 == a2)
                            }
                            _ => false,
                        };
                        if !matched {
                            return None;
                        }
                    }
                    buf_source_found = Some(b_src);
                    buf_val_found = Some(b);
                    byte_store = Some((val, dst, align));
                } else if vty == TypeId::I64
                    && byte_store.is_some()
                    && len_store.is_none()
                {
                    // `val` must be `Add(expected_len_in, 1)` or folded `Add(len0, stage_idx + 1)`.
                    let is_plus_one = matches_add_const(func, val, expected_len_in, 1)
                        || matches_add_const(func, val, len0, stage_idx + 1);
                    if !is_plus_one {
                        return None;
                    }
                    if let Some(elp) = expected_len_ptr
                        && dst != elp
                    {
                        return None;
                    }
                    len_next = Some(val);
                    len_store = Some((iid, dst, val, align));
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }

    let (byte_val, _, store_align) = byte_store?;
    let (len_store_iid, len_ptr, _, len_store_align) = len_store?;
    let ln = len_next?;
    let buf_source = buf_source_found?;
    let buf_val = buf_val_found?;

    let term = func.insts[last.index()];
    match term.op {
        Opcode::Jump => {
            let next_bb = BlockId::new(*func.inst_raw_operands(&term).first()?);
            Some(MatchedFastPush {
                buf_source,
                buf_val,
                len_ptr,
                byte_val,
                len_next: ln,
                len_store_iid,
                store_align,
                len_store_align,
                next_bb,
                next_slow_bb: None,
                fused_next_check: false,
                trailing_branch: false,
            })
        }
        Opcode::Branch => {
            // Fused next capacity check at the end of `fast_bb` (`len_next == cap` / `len_next < cap`).
            if let Some((_, cmp_len, cmp_cap, next_fast, next_slow)) =
                match_capacity_branch(func, fast_bb)
                && cmp_len == ln
                && (cmp_cap == expected_cap
                    || (expected_cap_addr.is_some()
                        && load_addr_and_align(func, cmp_cap).map(|(a, _)| a)
                            == expected_cap_addr))
            {
                Some(MatchedFastPush {
                    buf_source,
                    buf_val,
                    len_ptr,
                    byte_val,
                    len_next: ln,
                    len_store_iid,
                    store_align,
                    len_store_align,
                    next_bb: next_fast,
                    next_slow_bb: Some(next_slow),
                    fused_next_check: true,
                    trailing_branch: false,
                })
            } else {
                // Non-capacity branch (e.g. loop backedge after the final push): valid ONLY as
                // the final stage, where we split `fast_bb` right after `len_store_iid`.
                Some(MatchedFastPush {
                    buf_source,
                    buf_val,
                    len_ptr,
                    byte_val,
                    len_next: ln,
                    len_store_iid,
                    store_align,
                    len_store_align,
                    next_bb: BlockId::INVALID,
                    next_slow_bb: None,
                    fused_next_check: false,
                    trailing_branch: true,
                })
            }
        }
        _ => None,
    }
}

fn value_dominates_bb(
    func: &Function,
    dom: &crate::analysis::DomTree,
    v: ValueId,
    target_bb: BlockId,
) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_bb = func.inst_links[meta.def as usize].block;
    def_bb.is_valid() && dom.dominates(def_bb, target_bb)
}

fn hoist_chained_push_checks(
    func: &mut Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    escapes: &[EscapeKind],
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let (cfg_info, dom) = analyses.cfg_and_dom(func);
    let rpo: Vec<BlockId> = cfg_info.rpo().to_vec();

    // Only attempt chains starting from blocks with a capacity branch.
    let mut visited_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut chains: Vec<PushChain> = Vec::new();

    for &start_bb in &rpo {
        if visited_blocks.contains(&start_bb) {
            continue;
        }
        let Some((entry_branch_iid, len0, cap, fast0_edge, slow0)) =
            match_capacity_branch(func, start_bb)
        else {
            continue;
        };
        let Some((fast0, fast_tramp0, raw_vec0, slow_tramp0)) =
            fast_bb_preds_ok(func, module, cfg_info, start_bb, fast0_edge, slow0)
        else {
            continue;
        };
        if visited_blocks.contains(&fast0) {
            continue;
        }

        let Some(len_ty) = func.value_type(len0) else {
            continue;
        };
        let cap_addr = load_addr_and_align(func, cap)
            .map(|(a, _)| a)
            .filter(|&a| value_dominates_bb(func, dom, a, start_bb));

        let Some(MatchedFastPush {
            buf_source,
            buf_val: buf0_val,
            len_ptr,
            byte_val: b0,
            len_next: len1,
            len_store_iid: ls_iid0,
            store_align: sa0,
            len_store_align: lsa0,
            next_bb: next0,
            next_slow_bb: next_slow0,
            fused_next_check: fused0,
            trailing_branch: trailing0,
        }) = match_fast_push_block(
            func, module, fast0, None, None, len0, 0, len0, cap, cap_addr,
        )
        else {
            continue;
        };
        if trailing0 {
            continue;
        }

        // Verify `buf_source`, `len_ptr`, `len0`, `cap` dominate `start_bb`, and collect any
        // pure ALU / `.rodata` setup for `b0`.
        let buf_dom_ok = match buf_source {
            BufSource::Direct(b) => value_dominates_bb(func, dom, b, start_bb),
            BufSource::Loaded { addr, .. } => value_dominates_bb(func, dom, addr, start_bb),
        };
        let mut chain_blocks = vec![fast0];
        let Some(b0_setup) = collect_byte_setup(func, module, dom, start_bb, &chain_blocks, b0) else {
            continue;
        };
        if !buf_dom_ok
            || !value_dominates_bb(func, dom, len_ptr, start_bb)
            || !value_dominates_bb(func, dom, len0, start_bb)
            || !value_dominates_bb(func, dom, cap, start_bb)
        {
            continue;
        }

        // Verify `buf` and `len_ptr` (and `buf_addr`/`cap_addr` when loaded from a `Vec` header)
        // are provably `NoAlias`.
        let d_len = decompose_ptr(func, module, len_ptr);
        let len_sz = u64::from(len_ty.byte_size(ptr_bytes).unwrap_or(8));
        let alias_ok = match buf_source {
            BufSource::Direct(b) => {
                let d_buf = decompose_ptr(func, module, b);
                alias_decomposed(func, escapes, &d_buf, 0, &d_len, len_sz) == AliasResult::NoAlias
            }
            BufSource::Loaded { addr, .. } => {
                let d_baddr = decompose_ptr(func, module, addr);
                let baddr_disjoint = alias_decomposed(func, escapes, &d_baddr, 8, &d_len, len_sz)
                    == AliasResult::NoAlias;
                let d_buf = decompose_ptr(func, module, buf0_val);
                let direct_noalias =
                    alias_decomposed(func, escapes, &d_buf, 0, &d_len, len_sz)
                        == AliasResult::NoAlias;
                // A Rust `Vec<u8>` whose slow path calls `RawVec::{grow_one,do_reserve_and_handle}`
                // on the same header object (`d_baddr.base == d_len.base == d_vec.base`) always
                // stores a heap buffer pointer disjoint from its own header fields (`cap/ptr/len`).
                let same_raw_vec = raw_vec0.is_some_and(|vp| {
                    let d_vp = decompose_ptr(func, module, vp);
                    d_vp.base == d_len.base && d_baddr.base == d_len.base
                });
                baddr_disjoint && (direct_noalias || same_raw_vec)
            }
        };
        if !alias_ok {
            continue;
        }
        if let Some(ca) = cap_addr {
            let d_ca = decompose_ptr(func, module, ca);
            if alias_decomposed(func, escapes, &d_ca, 8, &d_len, len_sz) != AliasResult::NoAlias {
                continue;
            }
        }

        let mut stages = vec![PushStage {
            fast_bb: fast0,
            len_next: len1,
            len_store_iid: ls_iid0,
            byte_val: b0,
            byte_setup: b0_setup,
            store_align: sa0,
            len_store_align: lsa0,
            next_bb: next0,
            trailing_branch: false,
        }];
        let mut chain_set: FxHashSet<BlockId> = FxHashSet::default();
        let mut slow_set: FxHashSet<BlockId> = FxHashSet::default();
        chain_set.insert(start_bb);
        chain_set.insert(fast0);
        if let Some(ft) = fast_tramp0 {
            chain_set.insert(ft);
        }
        slow_set.insert(slow0);
        if let Some(st) = slow_tramp0 {
            slow_set.insert(st);
        }

        let mut cur_len = len1;
        let mut cur_next = next0;
        let mut cur_next_slow = next_slow0;
        let mut cur_fused = fused0;

        while stages.len() < MAX_BATCH_STAGES {
            let (chk_bb, fast_bb_edge, slow_opt) = if cur_fused {
                // `fast_{i-1}` ended in `Branch(len_i < cap, next_fast, next_slow)`.
                let prev_fast = stages.last().unwrap().fast_bb;
                (prev_fast, cur_next, cur_next_slow)
            } else {
                // `fast_{i-1}` jumped to a separate check block `cur_next`.
                if !cur_next.is_valid()
                    || chain_set.contains(&cur_next)
                    || visited_blocks.contains(&cur_next)
                {
                    break;
                }
                let Some((_, chk_l, chk_c, fbb, sbb)) = match_capacity_branch(func, cur_next)
                else {
                    break;
                };
                let cap_ok = chk_c == cap
                    || (cap_addr.is_some()
                        && load_addr_and_align(func, chk_c).map(|(a, _)| a) == cap_addr);
                if chk_l != cur_len || !cap_ok {
                    break;
                }
                let chk_last = func.blocks[cur_next.index()].last_inst;
                let chk_pure = func.block_insts(cur_next).all(|iid| {
                    iid == chk_last
                        || matches!(
                            func.insts[iid.index()].op,
                            Opcode::ICmp | Opcode::ConstInt | Opcode::ConstZero
                        )
                        || (cap_addr.is_some()
                            && func.insts[iid.index()].op == Opcode::Load
                            && !func.insts[iid.index()].flags.contains(InstFlags::VOLATILE)
                            && func
                                .inst_raw_operands(&func.insts[iid.index()])
                                .first()
                                .copied()
                                == cap_addr.map(|v| v.raw()))
                });
                if !chk_pure {
                    break;
                }
                (cur_next, fbb, Some(sbb))
            };

            let (fast_bb, fast_tramp, slow_tramp) = if let Some(sbb) = slow_opt {
                let Some((rf, ft, _, st)) =
                    fast_bb_preds_ok(func, module, cfg_info, chk_bb, fast_bb_edge, sbb)
                else {
                    break;
                };
                (rf, ft, st)
            } else if cfg_info.preds(fast_bb_edge) == [chk_bb] {
                (fast_bb_edge, None, None)
            } else {
                break;
            };
            if chain_set.contains(&fast_bb) || visited_blocks.contains(&fast_bb) {
                break;
            }

            let stage_idx = stages.len() as u128;
            let Some(MatchedFastPush {
                byte_val: bi_val,
                len_next: next_len,
                len_store_iid: ls_iidi,
                store_align: sai,
                len_store_align: lsai,
                next_bb: after_bb,
                next_slow_bb: after_slow,
                fused_next_check: fused_i,
                trailing_branch: trailing_i,
                ..
            }) = match_fast_push_block(
                func,
                module,
                fast_bb,
                Some(buf_source),
                Some(len_ptr),
                len0,
                stage_idx,
                cur_len,
                cap,
                cap_addr,
            )
            else {
                break;
            };
            chain_blocks.push(fast_bb);
            let Some(bi_setup) =
                collect_byte_setup(func, module, dom, start_bb, &chain_blocks, bi_val)
            else {
                chain_blocks.pop();
                break;
            };

            chain_set.insert(chk_bb);
            chain_set.insert(fast_bb);
            if let Some(ft) = fast_tramp {
                chain_set.insert(ft);
            }
            if let Some(sbb) = slow_opt {
                slow_set.insert(sbb);
            }
            if let Some(st) = slow_tramp {
                slow_set.insert(st);
            }
            stages.push(PushStage {
                fast_bb,
                len_next: next_len,
                len_store_iid: ls_iidi,
                byte_val: bi_val,
                byte_setup: bi_setup,
                store_align: sai,
                len_store_align: lsai,
                next_bb: after_bb,
                trailing_branch: trailing_i,
            });
            cur_len = next_len;
            cur_next = after_bb;
            cur_next_slow = after_slow;
            cur_fused = fused_i;
            if trailing_i {
                break;
            }
        }

        if stages.len() < 2 {
            continue;
        }
        let last_stage = stages.last().unwrap();
        let last_fast_bb = last_stage.fast_bb;
        let final_len_val = last_stage.len_next;
        let split_trailing = last_stage.trailing_branch;
        if !split_trailing {
            let last_term = func.blocks[last_fast_bb.index()].last_inst;
            if func.insts[last_term.index()].op != Opcode::Jump {
                continue;
            }
        }
        let cont_bb = last_stage.next_bb;
        if !split_trailing && (!cont_bb.is_valid() || chain_set.contains(&cont_bb)) {
            continue;
        }

        // Collect all SSA values defined inside the skipped fast stages (excluding post-`len_store`
        // trailing instructions in `last_fast_bb` when `split_trailing` is true, since those move
        // into the shared post-batch `cont_bb`).
        let mut internal_vals: FxHashSet<ValueId> = FxHashSet::default();
        let mut tail_insts: Vec<InstId> = Vec::new();
        for (si, st) in stages.iter().enumerate() {
            let is_split_last = split_trailing && si + 1 == stages.len();
            let mut past_len_store = false;
            for iid in func.block_insts(st.fast_bb) {
                if is_split_last && past_len_store {
                    tail_insts.push(iid);
                    continue;
                }
                let r = func.insts[iid.index()].result;
                if r.is_valid() {
                    internal_vals.insert(r);
                }
                if is_split_last && iid == st.len_store_iid {
                    past_len_store = true;
                }
            }
        }
        if split_trailing && tail_insts.is_empty() {
            continue;
        }

        // Verify no value in `internal_vals` escapes outside `(chain_set U slow_set)` — and when
        // `split_trailing` is true, also verify `tail_insts` do not use any `internal_vals`.
        let mut escapes_unsafely = false;
        if split_trailing {
            for &tiid in &tail_insts {
                let inst = &func.insts[tiid.index()];
                crate::passes::util::for_each_inst_value_use(func, inst, |v| {
                    if internal_vals.contains(&v) {
                        escapes_unsafely = true;
                    }
                });
                if escapes_unsafely {
                    break;
                }
            }
        }
        if !escapes_unsafely {
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if chain_set.contains(&bb) || slow_set.contains(&bb) {
                    continue;
                }
                for iid in func.block_insts(bb) {
                    let inst = &func.insts[iid.index()];
                    if !split_trailing && inst.op == Opcode::Phi && bb == cont_bb {
                        func.for_each_phi_incoming(inst, |pred, v| {
                            if internal_vals.contains(&v)
                                && !(pred == last_fast_bb && v == final_len_val)
                            {
                                escapes_unsafely = true;
                            }
                        });
                    } else {
                        crate::passes::util::for_each_inst_value_use(func, inst, |v| {
                            if internal_vals.contains(&v) {
                                escapes_unsafely = true;
                            }
                        });
                    }
                }
                if escapes_unsafely {
                    break;
                }
            }
        }
        if escapes_unsafely {
            continue;
        }

        // Verify `cont_bb` Phis from `last_fast_bb` only reference values dominating `start_bb`
        // or `final_len_val` (for non-split Jump continuations).
        let mut cont_phis_ok = true;
        if !split_trailing {
            for iid in func.block_insts(cont_bb) {
                let inst = &func.insts[iid.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                func.for_each_phi_incoming(inst, |pred, v| {
                    if pred == last_fast_bb
                        && v != final_len_val
                        && !value_dominates_bb(func, dom, v, start_bb)
                    {
                        cont_phis_ok = false;
                    }
                });
            }
        }
        if !cont_phis_ok {
            continue;
        }

        visited_blocks.extend(chain_set);
        chains.push(PushChain {
            entry_check_bb: start_bb,
            entry_branch_iid,
            buf_source,
            len_ptr,
            len0,
            cap,
            len_ty,
            stages,
            cont_bb,
        });
    }

    if chains.is_empty() {
        return false;
    }

    for chain in chains {
        let k = chain.stages.len() as u128;
        let orig_branch_inst = func.insts[chain.entry_branch_iid.index()];
        let orig_br_ops: Vec<u32> = func.inst_raw_operands(&orig_branch_inst).to_vec();
        let orig_then = BlockId::new(orig_br_ops[1]);
        let orig_else = BlockId::new(orig_br_ops[2]);

        // Create `fallback_check_bb` (executes the original `entry_branch_iid` untouched) and
        // `batch_fast_bb` (executes all `k` contiguous byte stores + single `len0 + k` commit).
        let fallback_bb = func.create_block();
        let batch_fast_bb = func.create_block();

        // Populate `fallback_bb` with the original branch instruction and update Phis in
        // `orig_then` / `orig_else` to rename predecessor `entry_check_bb` -> `fallback_bb`.
        {
            let (fb_ops_start, fb_ops_len) = func.push_operands(&orig_br_ops);
            func.append_inst(
                fallback_bb,
                Inst {
                    op: Opcode::Branch,
                    flags: orig_branch_inst.flags,
                    result: ValueId::INVALID,
                    ops_start: fb_ops_start,
                    ops_len: fb_ops_len,
                    aux: 0,
                },
            );
            for target_bb in [orig_then, orig_else] {
                let phi_ids: Vec<InstId> = func
                    .block_insts(target_bb)
                    .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
                    .collect();
                for pid in phi_ids {
                    let p = func.insts[pid.index()];
                    let start = p.ops_start as usize;
                    let len = p.ops_len as usize;
                    for pair in (0..len).step_by(2) {
                        if func.operand_pool[start + pair] == chain.entry_check_bb.raw() {
                            func.operand_pool[start + pair] = fallback_bb.raw();
                        }
                    }
                }
            }
        }

        // Rewrite `entry_check_bb`'s terminator to check `cap >= len0 && (cap - len0) >= k`:
        //   has_room_base = ICmp Ule(len0, cap)
        //   rem           = Sub(cap, len0)
        //   rem_ge_k      = ICmp Uge(rem, k)
        //   enough        = And(has_room_base, rem_ge_k)
        //   Branch(enough, batch_fast_bb, fallback_bb)
        let br_iid = chain.entry_branch_iid;
        let k_const = insert_const_int_before(func, br_iid, chain.len_ty, k);

        let le_est = func.insts.len() as u32;
        let le_val = func.alloc_value(le_est, TypeId::I1, ValueFlags::NONE);
        let (le_s, le_l) = func.push_operands(&[chain.len0.raw(), chain.cap.raw()]);
        let le_iid = func.insert_inst_before(
            br_iid,
            Inst {
                op: Opcode::ICmp,
                flags: InstFlags::NONE,
                result: le_val,
                ops_start: le_s,
                ops_len: le_l,
                aux: ICmpPred::Ule as u16,
            },
        );
        func.values[le_val.index()].def = le_iid.raw();

        let rem_est = func.insts.len() as u32;
        let rem_val = func.alloc_value(rem_est, chain.len_ty, ValueFlags::NONE);
        let (rem_s, rem_l) = func.push_operands(&[chain.cap.raw(), chain.len0.raw()]);
        let rem_iid = func.insert_inst_before(
            br_iid,
            Inst {
                op: Opcode::Sub,
                flags: InstFlags::NONE,
                result: rem_val,
                ops_start: rem_s,
                ops_len: rem_l,
                aux: 0,
            },
        );
        func.values[rem_val.index()].def = rem_iid.raw();

        let ge_est = func.insts.len() as u32;
        let ge_val = func.alloc_value(ge_est, TypeId::I1, ValueFlags::NONE);
        let (ge_s, ge_l) = func.push_operands(&[rem_val.raw(), k_const.raw()]);
        let ge_iid = func.insert_inst_before(
            br_iid,
            Inst {
                op: Opcode::ICmp,
                flags: InstFlags::NONE,
                result: ge_val,
                ops_start: ge_s,
                ops_len: ge_l,
                aux: ICmpPred::Uge as u16,
            },
        );
        func.values[ge_val.index()].def = ge_iid.raw();

        let en_est = func.insts.len() as u32;
        let en_val = func.alloc_value(en_est, TypeId::I1, ValueFlags::NONE);
        let (en_s, en_l) = func.push_operands(&[le_val.raw(), ge_val.raw()]);
        let en_iid = func.insert_inst_before(
            br_iid,
            Inst {
                op: Opcode::And,
                flags: InstFlags::NONE,
                result: en_val,
                ops_start: en_s,
                ops_len: en_l,
                aux: 0,
            },
        );
        func.values[en_val.index()].def = en_iid.raw();

        let (new_br_s, new_br_l) =
            func.push_operands(&[en_val.raw(), batch_fast_bb.raw(), fallback_bb.raw()]);
        func.insts[br_iid.index()] = Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: new_br_s,
            ops_len: new_br_l,
            aux: 0,
        };

        // Populate `batch_fast_bb`:
        //   buf_ptr = (direct or single Load(buf_addr))
        //   base_p = PtrOffset(buf_ptr, len0)
        //   store each byte at base_p + i (cloning any pure ALU/.rodata byte_setup)
        //   len_final = Add(len0, k)
        //   Store(len_ptr, len_final, len_store_align)
        //   Jump(cont_bb)
        let batch_buf_ptr = match chain.buf_source {
            BufSource::Direct(b) => b,
            BufSource::Loaded { addr, align } => {
                let lid = func.insts.len() as u32;
                let bv = func.alloc_value(lid, TypeId::PTR, ValueFlags::NONE);
                let (ls, ll) = func.push_operands(&[addr.raw(), align]);
                let liid = func.append_inst(
                    batch_fast_bb,
                    Inst {
                        op: Opcode::Load,
                        flags: InstFlags::NONE,
                        result: bv,
                        ops_start: ls,
                        ops_len: ll,
                        aux: 0,
                    },
                );
                func.values[bv.index()].def = liid.raw();
                bv
            }
        };
        let base_p_est = func.insts.len() as u32;
        let base_p = func.alloc_value(base_p_est, TypeId::PTR, ValueFlags::NONE);
        let (bp_s, bp_l) = func.push_operands(&[batch_buf_ptr.raw(), chain.len0.raw()]);
        let bp_iid = func.append_inst(
            batch_fast_bb,
            Inst {
                op: Opcode::PtrOffset,
                flags: InstFlags::NONE,
                result: base_p,
                ops_start: bp_s,
                ops_len: bp_l,
                aux: 0,
            },
        );
        func.values[base_p.index()].def = bp_iid.raw();

        for (i, st) in chain.stages.iter().enumerate() {
            let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            for &siid in &st.byte_setup {
                let orig = func.insts[siid.index()];
                let ty = func.value_type(orig.result).unwrap_or(TypeId::I8);
                let new_res = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
                let (new_os, new_ol) = if orig.op == Opcode::ConstInt || orig.op == Opcode::ConstZero {
                    (orig.ops_start, orig.ops_len)
                } else {
                    let mut raw = func.inst_raw_operands(&orig).to_vec();
                    let val_end = match orig.op {
                        Opcode::Load => 1,
                        Opcode::AddrOfGlobal => 0,
                        _ => raw.len(),
                    };
                    for slot in raw.iter_mut().take(val_end) {
                        let uv = ValueId::new(*slot);
                        if let Some(&mapped) = vmap.get(&uv) {
                            *slot = mapped.raw();
                        }
                    }
                    func.push_operands(&raw)
                };
                let ciid = func.append_inst(
                    batch_fast_bb,
                    Inst {
                        op: orig.op,
                        flags: orig.flags,
                        result: new_res,
                        ops_start: new_os,
                        ops_len: new_ol,
                        aux: orig.aux,
                    },
                );
                func.values[new_res.index()].def = ciid.raw();
                vmap.insert(orig.result, new_res);
            }
            let bval = vmap.get(&st.byte_val).copied().unwrap_or(st.byte_val);
            let dst_p = if i == 0 {
                base_p
            } else {
                let c_idx = func.aux_consts.len() as u32;
                func.aux_consts.push(wz_ir::ConstData::Int(i as u128));
                let off_est = func.insts.len() as u32;
                let off_v = func.alloc_value(off_est, TypeId::I64, ValueFlags::NONE);
                let off_iid = func.append_inst(
                    batch_fast_bb,
                    Inst {
                        op: Opcode::ConstInt,
                        flags: InstFlags::NONE,
                        result: off_v,
                        ops_start: c_idx,
                        ops_len: 0,
                        aux: 0,
                    },
                );
                func.values[off_v.index()].def = off_iid.raw();

                let p_est = func.insts.len() as u32;
                let pv = func.alloc_value(p_est, TypeId::PTR, ValueFlags::NONE);
                let (ps, pl) = func.push_operands(&[base_p.raw(), off_v.raw()]);
                let p_iid = func.append_inst(
                    batch_fast_bb,
                    Inst {
                        op: Opcode::PtrOffset,
                        flags: InstFlags::NONE,
                        result: pv,
                        ops_start: ps,
                        ops_len: pl,
                        aux: 0,
                    },
                );
                func.values[pv.index()].def = p_iid.raw();
                pv
            };
            let (st_s, st_l) = func.push_operands(&[dst_p.raw(), bval.raw(), st.store_align]);
            func.append_inst(
                batch_fast_bb,
                Inst {
                    op: Opcode::Store,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: st_s,
                    ops_len: st_l,
                    aux: 0,
                },
            );
        }

        let lf_est = func.insts.len() as u32;
        let len_final = func.alloc_value(lf_est, chain.len_ty, ValueFlags::NONE);
        let (lf_s, lf_l) = func.push_operands(&[chain.len0.raw(), k_const.raw()]);
        let lf_iid = func.append_inst(
            batch_fast_bb,
            Inst {
                op: Opcode::Add,
                flags: InstFlags::NUW,
                result: len_final,
                ops_start: lf_s,
                ops_len: lf_l,
                aux: 0,
            },
        );
        func.values[len_final.index()].def = lf_iid.raw();

        let last_len_align = chain.stages.last().unwrap().len_store_align;
        let (ls_s, ls_l) =
            func.push_operands(&[chain.len_ptr.raw(), len_final.raw(), last_len_align]);
        func.append_inst(
            batch_fast_bb,
            Inst {
                op: Opcode::Store,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: ls_s,
                ops_len: ls_l,
                aux: 0,
            },
        );

        // If the final stage ended in a non-capacity branch (e.g. a loop backedge after the last
        // `Vec::push`), split `last_fast_bb` immediately after `len_store_iid` into `cont_bb` so
        // both the slow/fallback chain and `batch_fast_bb` converge into `cont_bb`.
        let last_fast_bb = chain.stages.last().unwrap().fast_bb;
        let actual_cont_bb = if chain.cont_bb.is_valid() {
            chain.cont_bb
        } else {
            let split_bb = func.create_block();
            func.blocks[split_bb.index()].cold = func.blocks[last_fast_bb.index()].cold;
            func.blocks[split_bb.index()].region = func.blocks[last_fast_bb.index()].region;
            for entry in &mut func.branch_weights {
                if entry.0 == last_fast_bb {
                    entry.0 = split_bb;
                }
            }
            let len_store_iid = chain.stages.last().unwrap().len_store_iid;
            let mut tail = Vec::new();
            let mut cur = func.inst_links[len_store_iid.index()].next;
            while cur.is_valid() {
                tail.push(cur);
                cur = func.inst_links[cur.index()].next;
            }
            for tiid in tail {
                func.unlink_inst(tiid);
                let prev_last = func.blocks[split_bb.index()].last_inst;
                func.inst_links[tiid.index()] = wz_ir::InstLink {
                    block: split_bb,
                    prev: prev_last,
                    next: InstId::INVALID,
                };
                if prev_last.is_valid() {
                    func.inst_links[prev_last.index()].next = tiid;
                } else {
                    func.blocks[split_bb.index()].first_inst = tiid;
                }
                func.blocks[split_bb.index()].last_inst = tiid;
            }
            if let Some(last) = Some(func.blocks[split_bb.index()].last_inst).filter(|i| i.is_valid())
            {
                let term = func.insts[last.index()];
                let mut seen: FxHashSet<BlockId> = FxHashSet::default();
                for succ in func.terminator_succs(&term) {
                    if seen.insert(succ) {
                        crate::passes::util::rename_phi_pred(func, succ, last_fast_bb, split_bb);
                    }
                }
            }
            let (sj_s, sj_l) = func.push_operands(&[split_bb.raw()]);
            func.append_inst(
                last_fast_bb,
                Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: sj_s,
                    ops_len: sj_l,
                    aux: 0,
                },
            );
            split_bb
        };

        let (j_s, j_l) = func.push_operands(&[actual_cont_bb.raw()]);
        func.append_inst(
            batch_fast_bb,
            Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: j_s,
                ops_len: j_l,
                aux: 0,
            },
        );

        // Add `(batch_fast_bb, ...)` incoming edge to every `Phi` in `actual_cont_bb`.
        let orig_final_len = chain.stages.last().unwrap().len_next;
        let cont_phis: Vec<InstId> = func
            .block_insts(actual_cont_bb)
            .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
            .collect();
        for pid in cont_phis {
            let p_inst = func.insts[pid.index()];
            let mut inc_val: Option<ValueId> = None;
            func.for_each_phi_incoming(&p_inst, |pred, v| {
                if pred == last_fast_bb {
                    inc_val = Some(if v == orig_final_len { len_final } else { v });
                }
            });
            if let Some(iv) = inc_val {
                let mut new_ops = func.inst_raw_operands(&p_inst).to_vec();
                new_ops.push(batch_fast_bb.raw());
                new_ops.push(iv.raw());
                let (ns, nl) = func.push_operands(&new_ops);
                func.insts[pid.index()].ops_start = ns;
                func.insts[pid.index()].ops_len = nl;
            }
        }
    }

    true
}

// ---------------------------------------------------------------------------
// Phase 2: Intra-block contiguous byte-store coalescing + redundant len DSE
// ---------------------------------------------------------------------------

struct ByteStoreEntry {
    iid: InstId,
    ptr: ValueId,
    const_byte: Option<u8>,
    align: u32,
    decomp: PtrDecomp,
}

fn batch_intra_block_byte_appends(
    func: &mut Function,
    module: Option<&Module>,
    ptr_bytes: u32,
    escapes: &[EscapeKind],
) -> bool {
    let mut changed = false;
    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        if bb_insts.len() < 2 {
            continue;
        }

        let mut run: Vec<ByteStoreEntry> = Vec::new();
        let mut dead_insts: Vec<InstId> = Vec::new();
        let mut wide_emits: Vec<(InstId, ValueId, TypeId, u128, u32)> = Vec::new();

        let flush_run = |run: &mut Vec<ByteStoreEntry>,
                         dead_insts: &mut Vec<InstId>,
                         wide_emits: &mut Vec<(InstId, ValueId, TypeId, u128, u32)>| {
            if run.len() < 2 {
                run.clear();
                return;
            }
            // Greedily merge maximal contiguous runs of 8, 4, or 2 constant bytes sharing
            // the same `(base, terms)` with strictly sequential `+1` offsets.
            let mut i = 0usize;
            while i + 1 < run.len() {
                if run[i].const_byte.is_none() {
                    i += 1;
                    continue;
                }
                let mut max_contig = 1usize;
                while i + max_contig < run.len() && max_contig < 8 {
                    let prev = &run[i + max_contig - 1];
                    let cur = &run[i + max_contig];
                    if cur.const_byte.is_some()
                        && cur.decomp.exact_terms
                        && prev.decomp.exact_terms
                        && cur.decomp.base == prev.decomp.base
                        && cur.decomp.terms == prev.decomp.terms
                        && cur.decomp.const_off == prev.decomp.const_off + 1
                    {
                        max_contig += 1;
                    } else {
                        break;
                    }
                }
                let width = if max_contig >= 8 {
                    8usize
                } else if max_contig >= 4 {
                    4
                } else if max_contig >= 2 {
                    2
                } else {
                    1
                };
                if width >= 2 {
                    let mut packed = 0u128;
                    let mut min_align = u32::MAX;
                    for j in 0..width {
                        packed |= u128::from(run[i + j].const_byte.unwrap()) << (j * 8);
                        min_align = min_align.min(run[i + j].align.max(1));
                    }
                    let wide_ty = match width {
                        2 => TypeId::I16,
                        4 => TypeId::I32,
                        8 => TypeId::I64,
                        _ => unreachable!(),
                    };
                    let insert_before = run[i + width - 1].iid;
                    wide_emits.push((
                        insert_before,
                        run[i].ptr,
                        wide_ty,
                        mask_bits(packed, (width * 8) as u8),
                        min_align,
                    ));
                    for j in 0..width {
                        dead_insts.push(run[i + j].iid);
                    }
                    i += width;
                } else {
                    i += 1;
                }
            }
            run.clear();
        };

        for &iid in &bb_insts {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::ConstInt | Opcode::ConstZero | Opcode::PtrOffset | Opcode::Add | Opcode::Sub => {}
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 => {
                    let dst = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    let align = ops[2].max(1);
                    if func.value_type(val) == Some(TypeId::I8) {
                        let d = decomp_cache
                            .entry(dst)
                            .or_insert_with(|| decompose_ptr(func, module, dst))
                            .clone();
                        let const_byte = const_int_of(func, val).map(|(c, _)| (c & 0xff) as u8);
                        // If this store aliases any pending store in `run` at a non-next offset,
                        // flush before recording so overwritten bytes are never misordered.
                        let overlaps_prev = run.iter().any(|prev| {
                            alias_decomposed(func, escapes, &d, 1, &prev.decomp, 1)
                                != AliasResult::NoAlias
                        });
                        if overlaps_prev {
                            flush_run(&mut run, &mut dead_insts, &mut wide_emits);
                        }
                        run.push(ByteStoreEntry {
                            iid,
                            ptr: dst,
                            const_byte,
                            align,
                            decomp: d,
                        });
                    } else {
                        // A disjoint store (e.g. length commit to a provably `NoAlias` `len_ptr`)
                        // does not break a contiguous byte-store run!
                        let sz = func
                            .value_type(val)
                            .and_then(|t| t.byte_size(ptr_bytes))
                            .map_or(0, u64::from);
                        let d = decomp_cache
                            .entry(dst)
                            .or_insert_with(|| decompose_ptr(func, module, dst))
                            .clone();
                        let disjoint = run.iter().all(|prev| {
                            alias_decomposed(func, escapes, &d, sz, &prev.decomp, 1)
                                == AliasResult::NoAlias
                        });
                        if !disjoint {
                            flush_run(&mut run, &mut dead_insts, &mut wide_emits);
                        }
                    }
                }
                _ => {
                    flush_run(&mut run, &mut dead_insts, &mut wide_emits);
                }
            }
        }
        flush_run(&mut run, &mut dead_insts, &mut wide_emits);

        if !wide_emits.is_empty() {
            for (before_iid, ptr, wide_ty, packed_val, align) in wide_emits {
                let cv = insert_const_int_before(func, before_iid, wide_ty, packed_val);
                let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), cv.raw(), align]);
                func.insert_inst_before(
                    before_iid,
                    Inst {
                        op: Opcode::Store,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
            }
            for dead in dead_insts {
                unlink_inst_clean(func, dead);
            }
            changed = true;
        }
    }

    changed
}

#[cfg(test)]
#[path = "buffer_batch_tests.rs"]
mod tests;
