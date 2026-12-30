//! Peel-2 + 16-Byte SIMD Constant-Bitset Byte-Skip Loop Vectorization (`byte_skip_simd`).
//!
//! Recognizes rotated byte-skip loops lowered by `SwitchBitTestPass` + `LoopRotatePass`
//! (such as JSON/lexer/tokenizer whitespace skippers):
//! ```text
//! hdr:
//!   idx = phi [(pre, idx0), (latch, idx_next)]
//!   b   = load.i8 (base_ptr + idx)
//!   br (b <= max_v), test_bb, non_match_exit    // max_v <= 63
//! test_bb:
//!   br (((bitmask >> zext(b)) & 1) != 0), latch, non_match_exit
//! latch:
//!   idx_next = idx + 1
//!   [optional: store idx_ptr, idx_next]
//!   br (idx_next < len), hdr, eof_exit
//! ```
//! when `bitmask` matches `1..=4` distinct bytes in `0..=max_v` (e.g. JSON whitespace
//! `{0x09, 0x0a, 0x0d, 0x20}` -> `0x1_0000_2600`).
//!
//! Inserts a Peel-2 SIMD fast-skip detour on the `latch -> hdr` backedge:
//! - 0 matching bytes: exits directly from `hdr` (zero overhead on minified inputs).
//! - 1 matching byte: `b1 = base_ptr[idx_next] <= max_v` fails in 3 instructions and
//!   returns directly to `hdr` (zero SIMD setup overhead on single-space separators).
//! - 2+ matching bytes with `b1` in the bitmask and `len - idx_next > 16`: runs an
//!   out-of-line 9-instruction 16-byte `v128_i8` loop (`VecSplat(b1)` + `ICmp(Eq)` +
//!   `Not` + `VecMovemask.i64` + `Ctz.i64`) with zero vector constants and zero in-loop
//!   stores, writes `idx_ptr` once on exit (guarded by static `NoAlias` or a CSE-friendly
//!   wraparound-safe `[base_ptr, base_ptr+len)` check when `idx_ptr` is present), and
//!   re-enters `hdr` at the first byte `!= b1` (preserving all exit Phis and dominance).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode,
    TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::alias::{
    alias_decomposed_with_param_safe, compute_escape_map, compute_noalias_param_safe,
    decompose_ptr,
};
use crate::analysis::{AliasResult, CfgInfo, FnEffectSummary, LoopInfo, Tier};
use crate::passes::util::{const_int_of, replace_terminator_target};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

#[path = "eq_run_skip_simd.rs"]
mod eq_run_skip_simd;

const MAX_BYTE_SKIP_LOOPS_PER_FN: usize = 16;
const MAX_NON_COLD_INSTS_FOR_INLINE_BYTE_SKIP: usize = 950;

#[derive(Clone, Copy)]
enum ExtraPhiKind {
    IdxNext,
    Invariant(ValueId),
}

struct ByteSkipLoop {
    hdr: BlockId,
    test_bb: BlockId,
    latch: BlockId,
    non_match_exit: BlockId,
    eof_exit: BlockId,
    idx_phi: ValueId,
    idx_phi_iid: InstId,
    load_byte: ValueId,
    extra_phis: Vec<(InstId, ValueId, ExtraPhiKind)>,
    base_ptr: ValueId,
    len_val: ValueId,
    idx_next: ValueId,
    max_v: u8,
    bitmask: u64,
    opt_store: Option<(ValueId, u32)>,
    store_static_noalias: bool,
    is_top_tested: bool,
}

fn is_pure_scalar_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstFloat
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::PtrOffset
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Neg
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Trunc
            | Opcode::Bitcast
            | Opcode::ICmp
            | Opcode::FCmp
            | Opcode::Select
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    )
}

/// Vectorizes hot rotated constant-bitset byte-skip loops in `func`.
/// Returns `true` iff at least one loop was transformed.
pub(crate) fn run_byte_skip_simd(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || func.meta.cold
        || func.blocks.len() < 3
    {
        return false;
    }
    let eq_changed = eq_run_skip_simd::run(func, module, cfg, analyses);
    if func.blocks.len() < 4 {
        return eq_changed;
    }

    // O(|aux_consts|) fast reject: SwitchBitTestPass emits a 64-bit bitmask with >= 1 set bit
    // in 0..=63 (typically > 0xff, e.g. 0x1_0000_2600).
    let has_candidate_mask = func.aux_consts.iter().any(|c| {
        if let ConstData::Int(v) = *c
            && v <= u128::from(u64::MAX)
        {
            let m = v as u64;
            m >= 2 && m != u64::MAX
        } else {
            false
        }
    });
    if !has_candidate_mask {
        return eq_changed;
    }

    // Fast reject if no `LShr` exists in the function.
    if !func.insts.iter().any(|i| i.op == Opcode::LShr) {
        return eq_changed;
    }

    // Single-pass O(L) batching: every matched loop is an innermost disjoint 3-block
    // loop and `apply_byte_skip_simd` only mutates its own `latch -> hdr` backedge and
    // `hdr` Phi incomings.
    let matches: Vec<ByteSkipLoop> = {
        let effects: Option<FxHashMap<FuncId, FnEffectSummary>> = None;
        let escapes = compute_escape_map(func, effects.as_ref());
        let param_safe = compute_noalias_param_safe(func, effects.as_ref());
        let (cfg_info, _dom, loops, cold_tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
        let mut non_cold_insts = 0usize;
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if func.blocks[bi].cold || cold_tiers.tier(bb) == Tier::Cold {
                continue;
            }
            for iid in func.block_insts(bb) {
                if !matches!(
                    func.insts[iid.index()].op,
                    Opcode::Phi
                        | Opcode::ConstInt
                        | Opcode::ConstZero
                        | Opcode::ConstFloat
                        | Opcode::ConstUndef
                        | Opcode::ConstPoison
                        | Opcode::LifetimeStart
                        | Opcode::LifetimeEnd
                ) {
                    non_cold_insts += 1;
                }
            }
            if non_cold_insts > MAX_NON_COLD_INSTS_FOR_INLINE_BYTE_SKIP {
                return eq_changed;
            }
        }
        let mut found: Vec<(u16, ByteSkipLoop)> = Vec::new();
        let mut seen_hdrs: FxHashSet<BlockId> = FxHashSet::default();
        for lp in &loops.loops {
            if !seen_hdrs.insert(lp.header)
                || func.blocks[lp.header.index()].cold
                || cold_tiers.tier(lp.header) == Tier::Cold
            {
                continue;
            }
            if let Some(m) =
                match_byte_skip_loop(func, module, cfg_info, lp, &escapes, &param_safe)
            {
                found.push((lp.depth, m));
            }
        }
        if found.len() > MAX_BYTE_SKIP_LOOPS_PER_FN {
            found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.hdr.index().cmp(&b.1.hdr.index())));
            found.truncate(MAX_BYTE_SKIP_LOOPS_PER_FN);
        }
        found.into_iter().map(|(_, m)| m).collect()
    };

    if matches.is_empty() {
        return eq_changed;
    }

    for m in &matches {
        apply_byte_skip_simd(func, m);
    }
    func.recompute_cfg();
    analyses.invalidate(crate::pipeline::PreservedAnalyses::NONE);
    true
}

fn invert_icmp_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

fn is_loop_invariant(func: &Function, v: ValueId, loop_blocks: &FxHashSet<BlockId>) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_iid = meta.def as usize;
    def_iid < func.inst_links.len() && !loop_blocks.contains(&func.inst_links[def_iid].block)
}

fn match_byte_skip_loop(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    escapes: &[crate::analysis::EscapeKind],
    param_safe: &[bool],
) -> Option<ByteSkipLoop> {
    if !lp.children.is_empty() || !matches!(lp.blocks.len(), 3 | 4) {
        return None;
    }
    let [latch] = *lp.latches.as_slice() else {
        return None;
    };
    let hdr = lp.header;
    if latch == hdr || func.blocks[hdr.index()].cold {
        return None;
    }
    // In large multi-block functions (e.g. multi-field struct deserializers), only expand
    // the inline SIMD fast-skip for loops nested inside an outer loop (`lp.parent.is_some()`),
    // avoiding I-cache bloat on one-shot entry/separator checks; small standalone functions
    // (`blocks.len() <= 24`) always remain eligible.
    if func.blocks.len() > 24 && lp.parent.is_none() {
        return None;
    }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // `hdr` must have >= 1 outside predecessor and `latch` as its sole in-loop predecessor.
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() < 2
        || !hdr_preds.contains(&latch)
        || hdr_preds
            .iter()
            .any(|&p| p != latch && loop_blocks.contains(&p))
    {
        return None;
    }

    if lp.blocks.len() == 4 {
        return match_top_tested_byte_skip_loop(
            func,
            module,
            cfg_info,
            hdr,
            latch,
            &loop_blocks,
            escapes,
            param_safe,
        );
    }

    // Collect all `hdr` Phis (each must include `latch`) and locate the
    // single `i8` Load from `PtrOffset(base_ptr, idx_phi)`.
    let mut hdr_phis: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    let mut idx_phi = ValueId::INVALID;
    let mut idx_phi_iid = InstId::INVALID;
    let mut idx_next_expected = ValueId::INVALID;
    let mut load_byte = ValueId::INVALID;
    let mut base_ptr = ValueId::INVALID;
    let mut hdr_branch = InstId::INVALID;

    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Phi => {
                let incs = func.phi_incomings(&inst);
                if incs.len() < 2 {
                    return None;
                }
                let (_, from_latch) = incs.into_iter().find(|&(p, _)| p == latch)?;
                hdr_phis.push((iid, inst.result, from_latch));
            }
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE)
                    || load_byte.is_valid()
                    || func.value_type(inst.result) != Some(TypeId::I8)
                {
                    return None;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.is_empty() {
                    return None;
                }
                let lptr = ValueId::new(ops[0]);
                let lmeta = func.value_meta(lptr)?;
                if lmeta.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let linst = func.insts[lmeta.def as usize];
                if linst.op != Opcode::PtrOffset {
                    return None;
                }
                let lops = func.inst_raw_operands(&linst);
                if lops.len() < 2 {
                    return None;
                }
                let bp = ValueId::new(lops[0]);
                let idx_v = ValueId::new(lops[1]);
                if !is_loop_invariant(func, bp, &loop_blocks)
                    || func.value_type(idx_v) != Some(TypeId::I64)
                {
                    return None;
                }
                let &(p_iid, p_res, p_next) = hdr_phis.iter().find(|&&(_, r, _)| r == idx_v)?;
                idx_phi = p_res;
                idx_phi_iid = p_iid;
                idx_next_expected = p_next;
                base_ptr = bp;
                load_byte = inst.result;
            }
            Opcode::Branch => {
                hdr_branch = iid;
            }
            op if is_pure_scalar_op(op) => {}
            _ => return None,
        }
    }
    if idx_phi.is_invalid()
        || load_byte.is_invalid()
        || base_ptr.is_invalid()
        || hdr_branch.is_invalid()
    {
        return None;
    }

    // Validate any extra `hdr` Phis (e.g. LICM store-promoted `(did_write, last_idx)`).
    let mut extra_phis: Vec<(InstId, ValueId, ExtraPhiKind)> = Vec::new();
    for &(p_iid, p_res, from_latch) in &hdr_phis {
        if p_res == idx_phi {
            continue;
        }
        if from_latch == idx_next_expected {
            extra_phis.push((p_iid, p_res, ExtraPhiKind::IdxNext));
        } else if from_latch == p_res {
            extra_phis.push((p_iid, p_res, ExtraPhiKind::Invariant(p_res)));
        } else if is_loop_invariant(func, from_latch, &loop_blocks) {
            extra_phis.push((p_iid, p_res, ExtraPhiKind::Invariant(from_latch)));
        } else {
            return None;
        }
    }

    // Check `hdr_branch`: `b <= max_v` (or `b < max_v + 1`) -> `test_bb` vs non-match exit.
    let hterm = func.insts[hdr_branch.index()];
    let hops = func.inst_raw_operands(&hterm);
    if hops.len() < 3 {
        return None;
    }
    let hcond = ValueId::new(hops[0]);
    let hbt = BlockId::new(hops[1]);
    let hbf = BlockId::new(hops[2]);
    let (test_bb, non_match_exit, in_rng_on_true) =
        if loop_blocks.contains(&hbt) && !loop_blocks.contains(&hbf) {
            (hbt, hbf, true)
        } else if loop_blocks.contains(&hbf) && !loop_blocks.contains(&hbt) {
            (hbf, hbt, false)
        } else {
            return None;
        };
    if test_bb == hdr || test_bb == latch {
        return None;
    }

    let hc_meta = func.value_meta(hcond)?;
    if hc_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let hc_inst = func.insts[hc_meta.def as usize];
    if hc_inst.op != Opcode::ICmp {
        return None;
    }
    let mut hpred = ICmpPred::from_u16(hc_inst.aux)?;
    if !in_rng_on_true {
        hpred = invert_icmp_pred(hpred);
    }
    let hcops = func.inst_raw_operands(&hc_inst);
    if hcops.len() < 2 {
        return None;
    }
    let (hl, hr) = (ValueId::new(hcops[0]), ValueId::new(hcops[1]));
    let max_v: u8 = if hl == load_byte {
        let (c, _) = const_int_of(func, hr)?;
        match hpred {
            ICmpPred::Ule if c <= 63 => c as u8,
            ICmpPred::Ult if (1..=64).contains(&c) => (c - 1) as u8,
            _ => return None,
        }
    } else if hr == load_byte {
        let (c, _) = const_int_of(func, hl)?;
        match hpred {
            ICmpPred::Uge if c <= 63 => c as u8,
            ICmpPred::Ugt if (1..=64).contains(&c) => (c - 1) as u8,
            _ => return None,
        }
    } else {
        return None;
    };

    // Check `test_bb`: sole pred `hdr`, no Phis, pure bitmask test `((mask >> zext(b)) & 1) != 0`.
    // Note: jump threading may point `test_bb`'s non-match edge to a different exit block than
    // `hdr`'s `non_match_exit`; that is completely safe because we re-enter `hdr` on SIMD exit.
    let tpreds = cfg_info.preds(test_bb);
    if tpreds.len() != 1 || tpreds[0] != hdr {
        return None;
    }
    let mut test_branch = InstId::INVALID;
    for iid in func.block_insts(test_bb) {
        let op = func.insts[iid.index()].op;
        match op {
            Opcode::Branch => test_branch = iid,
            op if is_pure_scalar_op(op) => {}
            _ => return None,
        }
    }
    if test_branch.is_invalid() {
        return None;
    }
    let tterm = func.insts[test_branch.index()];
    let tops = func.inst_raw_operands(&tterm);
    if tops.len() < 3 {
        return None;
    }
    let tcond = ValueId::new(tops[0]);
    let tbt = BlockId::new(tops[1]);
    let tbf = BlockId::new(tops[2]);
    let (test_non_match_exit, match_on_true) = if tbt == latch && !loop_blocks.contains(&tbf) {
        (tbf, true)
    } else if tbf == latch && !loop_blocks.contains(&tbt) {
        (tbt, false)
    } else {
        return None;
    };
    let raw_bitmask = extract_bitmask_test(func, tcond, load_byte, match_on_true)?;
    let range_mask = if max_v == 63 {
        u64::MAX
    } else {
        (1u64 << (u32::from(max_v) + 1)) - 1
    };
    let bitmask = raw_bitmask & range_mask;
    if bitmask == 0 {
        return None;
    }

    // Check `latch`: sole pred `test_bb`, `idx_next = idx_phi + 1`, optional `Store(idx_ptr, idx_next)`,
    // `Branch(idx_next < len, hdr, eof_exit)`.
    let lpreds = cfg_info.preds(latch);
    if lpreds.len() != 1 || lpreds[0] != test_bb {
        return None;
    }
    let mut opt_store: Option<(ValueId, u32)> = None;
    let mut latch_branch = InstId::INVALID;
    let mut saw_idx_next_add = false;
    for iid in func.block_insts(latch) {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Add => {
                let ops = func.inst_raw_operands(&inst);
                if inst.result == idx_next_expected && ops.len() >= 2 {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if (a == idx_phi && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                        || (b == idx_phi && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
                    {
                        saw_idx_next_add = true;
                    }
                }
            }
            Opcode::Store => {
                if inst.flags.contains(InstFlags::VOLATILE) || opt_store.is_some() {
                    return None;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return None;
                }
                let sptr = ValueId::new(ops[0]);
                let sval = ValueId::new(ops[1]);
                let salign = ops[2].max(1);
                if sval != idx_next_expected || !is_loop_invariant(func, sptr, &loop_blocks) {
                    return None;
                }
                opt_store = Some((sptr, salign));
            }
            Opcode::Branch => latch_branch = iid,
            op if is_pure_scalar_op(op) => {}
            _ => return None,
        }
    }
    if !saw_idx_next_add || latch_branch.is_invalid() {
        return None;
    }

    let lterm = func.insts[latch_branch.index()];
    let lops = func.inst_raw_operands(&lterm);
    if lops.len() < 3 {
        return None;
    }
    let lcond = ValueId::new(lops[0]);
    let lbt = BlockId::new(lops[1]);
    let lbf = BlockId::new(lops[2]);
    let (eof_exit, cont_on_true) = if lbt == hdr && !loop_blocks.contains(&lbf) {
        (lbf, true)
    } else if lbf == hdr && !loop_blocks.contains(&lbt) {
        (lbt, false)
    } else {
        return None;
    };

    let lc_meta = func.value_meta(lcond)?;
    if lc_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let lc_inst = func.insts[lc_meta.def as usize];
    if lc_inst.op != Opcode::ICmp {
        return None;
    }
    let mut lpred = ICmpPred::from_u16(lc_inst.aux)?;
    if !cont_on_true {
        lpred = invert_icmp_pred(lpred);
    }
    let lcops = func.inst_raw_operands(&lc_inst);
    if lcops.len() < 2 {
        return None;
    }
    let (ll, lr) = (ValueId::new(lcops[0]), ValueId::new(lcops[1]));
    let len_val = if ll == idx_next_expected && lpred == ICmpPred::Ult {
        lr
    } else if lr == idx_next_expected && lpred == ICmpPred::Ugt {
        ll
    } else {
        return None;
    };
    if !is_loop_invariant(func, len_val, &loop_blocks)
        || func.value_type(len_val) != Some(TypeId::I64)
    {
        return None;
    }

    let store_static_noalias = if let Some((sptr, _)) = opt_store {
        let d_st = decompose_ptr(func, module, sptr);
        let d_ld = decompose_ptr(func, module, base_ptr);
        alias_decomposed_with_param_safe(func, escapes, param_safe, &d_st, 8, &d_ld, 1)
            == AliasResult::NoAlias
    } else {
        true
    };

    let _ = test_non_match_exit;
    Some(ByteSkipLoop {
        hdr,
        test_bb,
        latch,
        non_match_exit,
        eof_exit,
        idx_phi,
        idx_phi_iid,
        load_byte,
        extra_phis,
        base_ptr,
        len_val,
        idx_next: idx_next_expected,
        max_v,
        bitmask,
        opt_store,
        store_static_noalias,
        is_top_tested: false,
    })
}

fn is_invariant_or_self_phi(
    func: &Function,
    v: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
    hdr_phis: &[(InstId, ValueId, ValueId)],
) -> bool {
    is_loop_invariant(func, v, loop_blocks)
        || hdr_phis.iter().any(|&(_, r, fl)| r == v && fl == v)
}

fn is_ptr_addr_invariant(
    func: &Function,
    v: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
    hdr_phis: &[(InstId, ValueId, ValueId)],
) -> bool {
    if is_invariant_or_self_phi(func, v, loop_blocks, hdr_phis) {
        return true;
    }
    if let Some(meta) = func.value_meta(v)
        && !meta.flags.contains(ValueFlags::IS_PARAM)
        && let Some(inst) = func.insts.get(meta.def as usize)
        && inst.op == Opcode::PtrOffset
        && inst.ops_len >= 2
    {
        let base = ValueId::new(func.operand_pool[inst.ops_start as usize]);
        let off = ValueId::new(func.operand_pool[inst.ops_start as usize + 1]);
        return is_invariant_or_self_phi(func, base, loop_blocks, hdr_phis)
            && is_invariant_or_self_phi(func, off, loop_blocks, hdr_phis);
    }
    false
}

/// Matches a 4-block top-tested constant-bitset byte-skip loop:
/// `hdr(idx < len) -> load_bb([opt base_ptr load]; b = load.i8(base_ptr + idx); b <= max_v)
///  -> test_bb(bitmask(b)) -> latch(idx_next = idx + 1; [opt store idx_ptr, idx_next]; jmp hdr)`.
#[allow(clippy::too_many_arguments)]
fn match_top_tested_byte_skip_loop(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    hdr: BlockId,
    latch: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    escapes: &[crate::analysis::EscapeKind],
    param_safe: &[bool],
) -> Option<ByteSkipLoop> {
    // 1. Inspect `hdr`: Phis + pure scalar ops + `Branch(idx < len, load_bb, eof_exit)`.
    let mut hdr_phis: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    let mut hdr_branch = InstId::INVALID;
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Phi => {
                let incs = func.phi_incomings(&inst);
                if incs.len() < 2 {
                    return None;
                }
                let (_, from_latch) = incs.into_iter().find(|&(p, _)| p == latch)?;
                hdr_phis.push((iid, inst.result, from_latch));
            }
            Opcode::Branch => hdr_branch = iid,
            op if is_pure_scalar_op(op) => {}
            _ => return None,
        }
    }
    if hdr_branch.is_invalid() || hdr_phis.is_empty() {
        return None;
    }
    let hterm = func.insts[hdr_branch.index()];
    let hops = func.inst_raw_operands(&hterm);
    if hops.len() < 3 {
        return None;
    }
    let hcond = ValueId::new(hops[0]);
    let hbt = BlockId::new(hops[1]);
    let hbf = BlockId::new(hops[2]);
    let (load_bb, eof_exit, cont_on_true) =
        if loop_blocks.contains(&hbt) && !loop_blocks.contains(&hbf) {
            (hbt, hbf, true)
        } else if loop_blocks.contains(&hbf) && !loop_blocks.contains(&hbt) {
            (hbf, hbt, false)
        } else {
            return None;
        };
    if load_bb == hdr || load_bb == latch {
        return None;
    }

    let hc_meta = func.value_meta(hcond)?;
    if hc_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let hc_inst = func.insts[hc_meta.def as usize];
    if hc_inst.op != Opcode::ICmp {
        return None;
    }
    let mut hpred = ICmpPred::from_u16(hc_inst.aux)?;
    if !cont_on_true {
        hpred = invert_icmp_pred(hpred);
    }
    let hcops = func.inst_raw_operands(&hc_inst);
    if hcops.len() < 2 {
        return None;
    }
    let (hl, hr) = (ValueId::new(hcops[0]), ValueId::new(hcops[1]));
    let (idx_v, len_val) = match hpred {
        ICmpPred::Ult => (hl, hr),
        ICmpPred::Ugt => (hr, hl),
        _ => return None,
    };
    if func.value_type(idx_v) != Some(TypeId::I64)
        || func.value_type(len_val) != Some(TypeId::I64)
    {
        return None;
    }
    let len_is_inv = is_loop_invariant(func, len_val, loop_blocks)
        || hdr_phis
            .iter()
            .any(|&(_, r, fl)| r == len_val && fl == len_val);
    if !len_is_inv {
        return None;
    }
    let &(idx_phi_iid, idx_phi, idx_next_expected) =
        hdr_phis.iter().find(|&&(_, r, _)| r == idx_v)?;

    let mut extra_phis: Vec<(InstId, ValueId, ExtraPhiKind)> = Vec::new();
    for &(p_iid, p_res, from_latch) in &hdr_phis {
        if p_res == idx_phi {
            continue;
        }
        if from_latch == idx_next_expected {
            extra_phis.push((p_iid, p_res, ExtraPhiKind::IdxNext));
        } else if from_latch == p_res {
            extra_phis.push((p_iid, p_res, ExtraPhiKind::Invariant(p_res)));
        } else if is_loop_invariant(func, from_latch, loop_blocks) {
            extra_phis.push((p_iid, p_res, ExtraPhiKind::Invariant(from_latch)));
        } else {
            return None;
        }
    }

    // 2. Inspect `load_bb`: sole pred `hdr`, optional invariant ptr load `base_ptr = load [bp_addr]`,
    //    `b = load.i8 (base_ptr + idx_phi)`, `Branch(b <= max_v, test_bb, non_match_exit)`.
    let lb_preds = cfg_info.preds(load_bb);
    if lb_preds.len() != 1 || lb_preds[0] != hdr {
        return None;
    }
    let mut load_byte = ValueId::INVALID;
    let mut base_ptr = ValueId::INVALID;
    let mut base_ptr_load_addr: Option<ValueId> = None;
    let mut load_branch = InstId::INVALID;
    for iid in func.block_insts(load_bb) {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.is_empty() {
                    return None;
                }
                let lptr = ValueId::new(ops[0]);
                match func.value_type(inst.result) {
                    Some(TypeId::PTR) if base_ptr_load_addr.is_none() && load_byte.is_invalid() => {
                        if !is_ptr_addr_invariant(func, lptr, loop_blocks, &hdr_phis) {
                            return None;
                        }
                        base_ptr = inst.result;
                        base_ptr_load_addr = Some(lptr);
                    }
                    Some(TypeId::I8) if load_byte.is_invalid() => {
                        let lmeta = func.value_meta(lptr)?;
                        if lmeta.flags.contains(ValueFlags::IS_PARAM) {
                            return None;
                        }
                        let linst = func.insts[lmeta.def as usize];
                        if linst.op != Opcode::PtrOffset {
                            return None;
                        }
                        let lops = func.inst_raw_operands(&linst);
                        if lops.len() < 2 || ValueId::new(lops[1]) != idx_phi {
                            return None;
                        }
                        let bp = ValueId::new(lops[0]);
                        let bp_ok = if base_ptr_load_addr.is_some() {
                            bp == base_ptr
                        } else {
                            is_loop_invariant(func, bp, loop_blocks)
                                || hdr_phis.iter().any(|&(_, r, fl)| r == bp && fl == bp)
                        };
                        if !bp_ok {
                            return None;
                        }
                        base_ptr = bp;
                        load_byte = inst.result;
                    }
                    _ => return None,
                }
            }
            Opcode::Branch => load_branch = iid,
            op if is_pure_scalar_op(op) => {}
            _ => return None,
        }
    }
    if load_byte.is_invalid() || base_ptr.is_invalid() || load_branch.is_invalid() {
        return None;
    }

    let lb_term = func.insts[load_branch.index()];
    let lb_ops = func.inst_raw_operands(&lb_term);
    if lb_ops.len() < 3 {
        return None;
    }
    let lb_cond = ValueId::new(lb_ops[0]);
    let lbt = BlockId::new(lb_ops[1]);
    let lbf = BlockId::new(lb_ops[2]);
    let (test_bb, non_match_exit, in_rng_on_true) =
        if loop_blocks.contains(&lbt) && !loop_blocks.contains(&lbf) {
            (lbt, lbf, true)
        } else if loop_blocks.contains(&lbf) && !loop_blocks.contains(&lbt) {
            (lbf, lbt, false)
        } else {
            return None;
        };
    if test_bb == hdr || test_bb == load_bb || test_bb == latch {
        return None;
    }

    let lbc_meta = func.value_meta(lb_cond)?;
    if lbc_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let lbc_inst = func.insts[lbc_meta.def as usize];
    if lbc_inst.op != Opcode::ICmp {
        return None;
    }
    let mut lb_pred = ICmpPred::from_u16(lbc_inst.aux)?;
    if !in_rng_on_true {
        lb_pred = invert_icmp_pred(lb_pred);
    }
    let lbc_ops = func.inst_raw_operands(&lbc_inst);
    if lbc_ops.len() < 2 {
        return None;
    }
    let (cl, cr) = (ValueId::new(lbc_ops[0]), ValueId::new(lbc_ops[1]));
    let max_v: u8 = if cl == load_byte {
        let (c, _) = const_int_of(func, cr)?;
        match lb_pred {
            ICmpPred::Ule if c <= 63 => c as u8,
            ICmpPred::Ult if (1..=64).contains(&c) => (c - 1) as u8,
            _ => return None,
        }
    } else if cr == load_byte {
        let (c, _) = const_int_of(func, cl)?;
        match lb_pred {
            ICmpPred::Uge if c <= 63 => c as u8,
            ICmpPred::Ugt if (1..=64).contains(&c) => (c - 1) as u8,
            _ => return None,
        }
    } else {
        return None;
    };

    // 3. Inspect `test_bb`: sole pred `load_bb`, pure bitmask test -> `latch` vs non-match exit.
    let tpreds = cfg_info.preds(test_bb);
    if tpreds.len() != 1 || tpreds[0] != load_bb {
        return None;
    }
    let mut test_branch = InstId::INVALID;
    for iid in func.block_insts(test_bb) {
        match func.insts[iid.index()].op {
            Opcode::Branch => test_branch = iid,
            op if is_pure_scalar_op(op) => {}
            _ => return None,
        }
    }
    if test_branch.is_invalid() {
        return None;
    }
    let tterm = func.insts[test_branch.index()];
    let tops = func.inst_raw_operands(&tterm);
    if tops.len() < 3 {
        return None;
    }
    let tcond = ValueId::new(tops[0]);
    let tbt = BlockId::new(tops[1]);
    let tbf = BlockId::new(tops[2]);
    let match_on_true = if tbt == latch && !loop_blocks.contains(&tbf) {
        true
    } else if tbf == latch && !loop_blocks.contains(&tbt) {
        false
    } else {
        return None;
    };
    let raw_bitmask = extract_bitmask_test(func, tcond, load_byte, match_on_true)?;
    let range_mask = if max_v == 63 {
        u64::MAX
    } else {
        (1u64 << (u32::from(max_v) + 1)) - 1
    };
    let bitmask = raw_bitmask & range_mask;
    if bitmask == 0 {
        return None;
    }

    // 4. Inspect `latch`: sole pred `test_bb`, `idx_next = idx_phi + 1`, optional `Store`, `Jump(hdr)`.
    let lpreds = cfg_info.preds(latch);
    if lpreds.len() != 1 || lpreds[0] != test_bb {
        return None;
    }
    let mut opt_store: Option<(ValueId, u32)> = None;
    let mut latch_jump = InstId::INVALID;
    let mut saw_idx_next_add = false;
    for iid in func.block_insts(latch) {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Add => {
                let ops = func.inst_raw_operands(&inst);
                if inst.result == idx_next_expected && ops.len() >= 2 {
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if (a == idx_phi && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                        || (b == idx_phi && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
                    {
                        saw_idx_next_add = true;
                    }
                }
            }
            Opcode::Store => {
                if inst.flags.contains(InstFlags::VOLATILE) || opt_store.is_some() {
                    return None;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return None;
                }
                let sptr = ValueId::new(ops[0]);
                let sval = ValueId::new(ops[1]);
                let salign = ops[2].max(1);
                if sval != idx_next_expected
                    || !is_ptr_addr_invariant(func, sptr, loop_blocks, &hdr_phis)
                {
                    return None;
                }
                opt_store = Some((sptr, salign));
            }
            Opcode::Jump => latch_jump = iid,
            op if is_pure_scalar_op(op) => {}
            _ => return None,
        }
    }
    if !saw_idx_next_add || latch_jump.is_invalid() {
        return None;
    }
    let jterm = func.insts[latch_jump.index()];
    let jops = func.inst_raw_operands(&jterm);
    if jops.first().copied() != Some(hdr.raw()) {
        return None;
    }

    // If `base_ptr` was loaded inside `load_bb` alongside an `opt_store`, prove that
    // `opt_store` cannot overwrite `base_ptr`'s pointer slot (`NoAlias`).
    if let (Some(bp_addr), Some((sptr, _))) = (base_ptr_load_addr, opt_store) {
        let d_st = decompose_ptr(func, module, sptr);
        let d_bp = decompose_ptr(func, module, bp_addr);
        if alias_decomposed_with_param_safe(func, escapes, param_safe, &d_st, 8, &d_bp, 8)
            != AliasResult::NoAlias
        {
            return None;
        }
    }

    let store_static_noalias = if let Some((sptr, _)) = opt_store {
        let d_st = decompose_ptr(func, module, sptr);
        let d_ld = decompose_ptr(func, module, base_ptr);
        alias_decomposed_with_param_safe(func, escapes, param_safe, &d_st, 8, &d_ld, 1)
            == AliasResult::NoAlias
    } else {
        true
    };

    Some(ByteSkipLoop {
        hdr,
        test_bb,
        latch,
        non_match_exit,
        eof_exit,
        idx_phi,
        idx_phi_iid,
        load_byte,
        extra_phis,
        base_ptr,
        len_val,
        idx_next: idx_next_expected,
        max_v,
        bitmask,
        opt_store,
        store_static_noalias,
        is_top_tested: true,
    })
}

/// Extracts `mask: u64` from `((mask >> zext(b)) & 1) != 0` (or `Trunc(mask >> zext(b), i1)`).
fn extract_bitmask_test(
    func: &Function,
    cond: ValueId,
    load_byte: ValueId,
    match_on_true: bool,
) -> Option<u64> {
    let meta = func.value_meta(cond)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let shr_val = match inst.op {
        Opcode::ICmp => {
            let mut pred = ICmpPred::from_u16(inst.aux)?;
            if !match_on_true {
                pred = invert_icmp_pred(pred);
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let bit_val = match pred {
                ICmpPred::Ne if const_int_of(func, b).is_some_and(|(c, _)| c == 0) => a,
                ICmpPred::Ne if const_int_of(func, a).is_some_and(|(c, _)| c == 0) => b,
                ICmpPred::Eq if const_int_of(func, b).is_some_and(|(c, _)| c == 1) => a,
                ICmpPred::Eq if const_int_of(func, a).is_some_and(|(c, _)| c == 1) => b,
                _ => return None,
            };
            let bmeta = func.value_meta(bit_val)?;
            if bmeta.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let binst = func.insts[bmeta.def as usize];
            if binst.op != Opcode::And {
                return None;
            }
            let bops = func.inst_raw_operands(&binst);
            if bops.len() < 2 {
                return None;
            }
            let (ba, bb) = (ValueId::new(bops[0]), ValueId::new(bops[1]));
            if const_int_of(func, bb).is_some_and(|(c, _)| c == 1) {
                ba
            } else if const_int_of(func, ba).is_some_and(|(c, _)| c == 1) {
                bb
            } else {
                return None;
            }
        }
        Opcode::Trunc if match_on_true => {
            let ops = func.inst_raw_operands(&inst);
            ValueId::new(*ops.first()?)
        }
        _ => return None,
    };

    let smeta = func.value_meta(shr_val)?;
    if smeta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let sinst = func.insts[smeta.def as usize];
    if sinst.op != Opcode::LShr {
        return None;
    }
    let sops = func.inst_raw_operands(&sinst);
    if sops.len() < 2 {
        return None;
    }
    let (mask_bits, width) = const_int_of(func, ValueId::new(sops[0]))?;
    if width != 64 {
        return None;
    }
    let shamt = ValueId::new(sops[1]);
    let ameta = func.value_meta(shamt)?;
    if ameta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ainst = func.insts[ameta.def as usize];
    if ainst.op != Opcode::ZExt {
        return None;
    }
    let aops = func.inst_raw_operands(&ainst);
    if aops.first().copied() != Some(load_byte.raw()) {
        return None;
    }
    Some(mask_bits as u64)
}

fn append_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
    flags: ValueFlags,
) -> (InstId, ValueId) {
    let (ops_start, ops_len) = func.push_operands(words);
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, flags);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = iid.raw();
    (iid, vid)
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_void(func: &mut Function, bb: BlockId, op: Opcode, words: &[u32]) {
    let (ops_start, ops_len) = func.push_operands(words);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
}

fn apply_byte_skip_simd(func: &mut Function, m: &ByteSkipLoop) {
    let _ = (m.test_bb, m.non_match_exit, m.eof_exit, m.idx_phi, m.load_byte);
    let region = func.blocks[m.hdr.index()].region;

    let gate_eof = if m.is_top_tested {
        Some(func.create_block())
    } else {
        None
    };
    let gate_b1 = func.create_block();
    let gate_b1_bit = func.create_block();
    let gate_rem = func.create_block();
    let simd_pre = func.create_block();
    let simd_hdr = func.create_block();
    let simd_latch = func.create_block();
    let simd_found = func.create_block();
    let simd_exit = func.create_block();
    let gate_alias = if m.opt_store.is_some() && !m.store_static_noalias {
        Some(func.create_block())
    } else {
        None
    };

    // Keep all detour blocks non-cold so regalloc preserves `loop_depth` and avoids
    // cold-edge spill/reload trampolines, and `GvnPass` shares the hoisted bitmask constant.
    for b in [
        gate_eof,
        Some(gate_b1),
        Some(gate_b1_bit),
        Some(gate_rem),
        gate_alias,
        Some(simd_pre),
        Some(simd_hdr),
        Some(simd_latch),
        Some(simd_found),
        Some(simd_exit),
    ]
    .into_iter()
    .flatten()
    {
        func.blocks[b.index()].region = region;
        func.blocks[b.index()].cold = false;
    }

    // Redirect `latch -> hdr` to `latch -> gate_eof` (top-tested) or `latch -> gate_b1` (rotated).
    if let Some(g_eof) = gate_eof {
        replace_terminator_target(func, m.latch, m.hdr, g_eof);
        let (_, has_next) = append_val(
            func,
            g_eof,
            Opcode::ICmp,
            TypeId::I1,
            &[m.idx_next.raw(), m.len_val.raw()],
            ICmpPred::Ult as u16,
            ValueFlags::NONE,
        );
        append_void(
            func,
            g_eof,
            Opcode::Branch,
            &[has_next.raw(), gate_b1.raw(), m.hdr.raw()],
        );
    } else {
        replace_terminator_target(func, m.latch, m.hdr, gate_b1);
    }

    // `gate_b1`: 3-instruction Peel-2 guard — check `base_ptr[idx_next] <= max_v`.
    // Rejects 1-space runs (e.g. `": 123"`) immediately without touching SIMD registers.
    let (_, p1) = append_val(
        func,
        gate_b1,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.base_ptr.raw(), m.idx_next.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, b1) = append_val(
        func,
        gate_b1,
        Opcode::Load,
        TypeId::I8,
        &[p1.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let c_max = append_const_int(func, gate_b1, TypeId::I8, u128::from(m.max_v));
    let (_, b1_in_rng) = append_val(
        func,
        gate_b1,
        Opcode::ICmp,
        TypeId::I1,
        &[b1.raw(), c_max.raw()],
        ICmpPred::Ule as u16,
        ValueFlags::NONE,
    );
    append_void(
        func,
        gate_b1,
        Opcode::Branch,
        &[b1_in_rng.raw(), gate_b1_bit.raw(), m.hdr.raw()],
    );

    // `gate_b1_bit`: confirm `b1` itself belongs to the bitmask (`{b1} ⊆ S`) before
    // skipping contiguous runs of `b1` in SIMD. Sound for any constant bitmask `S`.
    let (_, b1_64) = append_val(
        func,
        gate_b1_bit,
        Opcode::ZExt,
        TypeId::I64,
        &[b1.raw()],
        0,
        ValueFlags::NONE,
    );
    let c_mask = append_const_int(func, gate_b1_bit, TypeId::I64, u128::from(m.bitmask));
    let c1_i64 = append_const_int(func, gate_b1_bit, TypeId::I64, 1);
    let c0_i64_bit = append_const_int(func, gate_b1_bit, TypeId::I64, 0);
    let (_, b1_shr) = append_val(
        func,
        gate_b1_bit,
        Opcode::LShr,
        TypeId::I64,
        &[c_mask.raw(), b1_64.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, b1_bit) = append_val(
        func,
        gate_b1_bit,
        Opcode::And,
        TypeId::I64,
        &[b1_shr.raw(), c1_i64.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, b1_ok) = append_val(
        func,
        gate_b1_bit,
        Opcode::ICmp,
        TypeId::I1,
        &[b1_bit.raw(), c0_i64_bit.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    );
    append_void(
        func,
        gate_b1_bit,
        Opcode::Branch,
        &[b1_ok.raw(), gate_rem.raw(), m.hdr.raw()],
    );

    // `gate_rem`: require strictly `> 16` remaining bytes (`idx_next + 16 < len`),
    // guaranteeing that after the 16-byte SIMD loop `final_idx < len` always holds so
    // `simd_exit -> hdr` is always in-bounds without touching `eof_exit`.
    let (_, rem) = append_val(
        func,
        gate_rem,
        Opcode::Sub,
        TypeId::I64,
        &[m.len_val.raw(), m.idx_next.raw()],
        0,
        ValueFlags::NONE,
    );
    let c16_rem = append_const_int(func, gate_rem, TypeId::I64, 16);
    let (_, has_vec) = append_val(
        func,
        gate_rem,
        Opcode::ICmp,
        TypeId::I1,
        &[rem.raw(), c16_rem.raw()],
        ICmpPred::Ugt as u16,
        ValueFlags::NONE,
    );
    let after_rem_target = gate_alias.unwrap_or(simd_pre);
    append_void(
        func,
        gate_rem,
        Opcode::Branch,
        &[has_vec.raw(), after_rem_target.raw(), m.hdr.raw()],
    );

    // Optional `gate_alias`: exact 5-instruction wraparound-safe non-overlap check on
    // Z / 2^64 Z anchored on loop-invariant `(base_ptr, len_val, sptr)`:
    // `[ip, ip+8)` is disjoint from `[bp, bp+len)` (for `len >= 1`) iff
    // `u = ip.wrapping_sub(bp)` satisfies `u >= len && u <= u64::MAX - 7`.
    if let (Some(g_alias), Some((sptr, _))) = (gate_alias, m.opt_store) {
        let (_, ip) = append_val(
            func,
            g_alias,
            Opcode::PtrToInt,
            TypeId::I64,
            &[sptr.raw()],
            0,
            ValueFlags::NONE,
        );
        let (_, bp_int) = append_val(
            func,
            g_alias,
            Opcode::PtrToInt,
            TypeId::I64,
            &[m.base_ptr.raw()],
            0,
            ValueFlags::NONE,
        );
        let (_, dist) = append_val(
            func,
            g_alias,
            Opcode::Sub,
            TypeId::I64,
            &[ip.raw(), bp_int.raw()],
            0,
            ValueFlags::NONE,
        );
        let (_, ge_len) = append_val(
            func,
            g_alias,
            Opcode::ICmp,
            TypeId::I1,
            &[dist.raw(), m.len_val.raw()],
            ICmpPred::Uge as u16,
            ValueFlags::NONE,
        );
        let c_max_dist = append_const_int(func, g_alias, TypeId::I64, u128::from(u64::MAX - 7));
        let (_, le_max) = append_val(
            func,
            g_alias,
            Opcode::ICmp,
            TypeId::I1,
            &[dist.raw(), c_max_dist.raw()],
            ICmpPred::Ule as u16,
            ValueFlags::NONE,
        );
        let (_, disjoint) = append_val(
            func,
            g_alias,
            Opcode::And,
            TypeId::I1,
            &[ge_len.raw(), le_max.raw()],
            0,
            ValueFlags::NONE,
        );
        append_void(
            func,
            g_alias,
            Opcode::Branch,
            &[disjoint.raw(), simd_pre.raw(), m.hdr.raw()],
        );
    }

    // `simd_pre`: splat the verified matching byte `b1` (`dup v1.16b, w9` — zero vector
    // constants, zero long-lived V-regs) and compute loop limit `len - 16`.
    let (_, v_b1) = append_val(
        func,
        simd_pre,
        Opcode::VecSplat,
        TypeId::V128_I8,
        &[b1.raw()],
        0,
        ValueFlags::NONE,
    );
    let c0_i16 = append_const_int(func, simd_pre, TypeId::I16, 0);
    let c16 = append_const_int(func, simd_pre, TypeId::I64, 16);
    let (_, end_limit) = append_val(
        func,
        simd_pre,
        Opcode::Sub,
        TypeId::I64,
        &[m.len_val.raw(), c16.raw()],
        0,
        ValueFlags::NONE,
    );
    append_void(func, simd_pre, Opcode::Jump, &[simd_hdr.raw()]);

    // `simd_hdr`: 9-instruction 16-byte SIMD run skipper (`ldr q` + `cmeq` + `mvn` + `shrn` + `fmov` + `cbnz`).
    let (s_idx_iid, s_idx) = append_val(
        func,
        simd_hdr,
        Opcode::Phi,
        TypeId::I64,
        &[simd_pre.raw(), m.idx_next.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, vp) = append_val(
        func,
        simd_hdr,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[m.base_ptr.raw(), s_idx.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, vload) = append_val(
        func,
        simd_hdr,
        Opcode::Load,
        TypeId::V128_I8,
        &[vp.raw(), 1],
        0,
        ValueFlags::NONE,
    );
    let (_, match_vec) = append_val(
        func,
        simd_hdr,
        Opcode::ICmp,
        TypeId::V128_I8,
        &[vload.raw(), v_b1.raw()],
        ICmpPred::Eq as u16,
        ValueFlags::NONE,
    );
    let (_, non_match_vec) = append_val(
        func,
        simd_hdr,
        Opcode::Not,
        TypeId::V128_I8,
        &[match_vec.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, mm) = append_val(
        func,
        simd_hdr,
        Opcode::VecMovemask,
        TypeId::I16,
        &[non_match_vec.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, hit) = append_val(
        func,
        simd_hdr,
        Opcode::ICmp,
        TypeId::I1,
        &[mm.raw(), c0_i16.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    );
    append_void(
        func,
        simd_hdr,
        Opcode::Branch,
        &[hit.raw(), simd_found.raw(), simd_latch.raw()],
    );

    // `simd_latch`: advance by 16 and continue while `s_idx_next < len - 16`.
    let (_, s_idx_next) = append_val(
        func,
        simd_latch,
        Opcode::Add,
        TypeId::I64,
        &[s_idx.raw(), c16.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, more) = append_val(
        func,
        simd_latch,
        Opcode::ICmp,
        TypeId::I1,
        &[s_idx_next.raw(), end_limit.raw()],
        ICmpPred::Ult as u16,
        ValueFlags::NONE,
    );
    append_void(
        func,
        simd_latch,
        Opcode::Branch,
        &[more.raw(), simd_hdr.raw(), simd_exit.raw()],
    );

    // Wire `simd_hdr`'s backedge Phi incoming `(simd_latch, s_idx_next)`.
    let mut phi_ops = func.inst_raw_operands(&func.insts[s_idx_iid.index()]).to_vec();
    phi_ops.push(simd_latch.raw());
    phi_ops.push(s_idx_next.raw());
    let (pos, pol) = func.push_operands(&phi_ops);
    func.insts[s_idx_iid.index()].ops_start = pos;
    func.insts[s_idx_iid.index()].ops_len = pol;

    // `simd_found`: compute exact first byte `!= b1` via `Ctz.i16` (fuses directly with
    // ARM64 `shrn` movemask without needing a 64-bit zero-input `csel` guard).
    let (_, tz16) = append_val(
        func,
        simd_found,
        Opcode::Ctz,
        TypeId::I16,
        &[mm.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, tz64) = append_val(
        func,
        simd_found,
        Opcode::ZExt,
        TypeId::I64,
        &[tz16.raw()],
        0,
        ValueFlags::NONE,
    );
    let (_, found_idx) = append_val(
        func,
        simd_found,
        Opcode::Add,
        TypeId::I64,
        &[s_idx.raw(), tz64.raw()],
        0,
        ValueFlags::NONE,
    );
    append_void(func, simd_found, Opcode::Jump, &[simd_exit.raw()]);

    // `simd_exit`: merge `found_idx` and `s_idx_next`, write back `idx_ptr` once if present, jump to `hdr`.
    let (_, final_idx) = append_val(
        func,
        simd_exit,
        Opcode::Phi,
        TypeId::I64,
        &[
            simd_found.raw(),
            found_idx.raw(),
            simd_latch.raw(),
            s_idx_next.raw(),
        ],
        0,
        ValueFlags::NONE,
    );
    if let Some((sptr, salign)) = m.opt_store {
        append_void(
            func,
            simd_exit,
            Opcode::Store,
            &[sptr.raw(), final_idx.raw(), salign],
        );
    }
    append_void(func, simd_exit, Opcode::Jump, &[m.hdr.raw()]);

    // Update `hdr`'s `idx` Phi and any extra Phis (e.g. LICM store-promoted Phis):
    // replace `(latch, ...)` with gate fallbacks + `(simd_exit, ...)`.
    let rewrite_hdr_phi = |func: &mut Function, phi_iid: InstId, gate_val: ValueId, simd_val: ValueId| {
        let old_ops = func
            .inst_raw_operands(&func.insts[phi_iid.index()])
            .to_vec();
        let mut new_ops = Vec::with_capacity(old_ops.len() + 8);
        let mut i = 0;
        while i + 1 < old_ops.len() {
            if BlockId::new(old_ops[i]) == m.latch {
                if let Some(g_eof) = gate_eof {
                    new_ops.push(g_eof.raw());
                    new_ops.push(gate_val.raw());
                }
                new_ops.push(gate_b1.raw());
                new_ops.push(gate_val.raw());
                new_ops.push(gate_b1_bit.raw());
                new_ops.push(gate_val.raw());
                new_ops.push(gate_rem.raw());
                new_ops.push(gate_val.raw());
                if let Some(g_alias) = gate_alias {
                    new_ops.push(g_alias.raw());
                    new_ops.push(gate_val.raw());
                }
                new_ops.push(simd_exit.raw());
                new_ops.push(simd_val.raw());
            } else {
                new_ops.push(old_ops[i]);
                new_ops.push(old_ops[i + 1]);
            }
            i += 2;
        }
        let (nos, nol) = func.push_operands(&new_ops);
        func.insts[phi_iid.index()].ops_start = nos;
        func.insts[phi_iid.index()].ops_len = nol;
    };
    rewrite_hdr_phi(func, m.idx_phi_iid, m.idx_next, final_idx);
    for &(phi_iid, _, kind) in &m.extra_phis {
        let (gate_val, simd_val) = match kind {
            ExtraPhiKind::IdxNext => (m.idx_next, final_idx),
            ExtraPhiKind::Invariant(v) => (v, v),
        };
        rewrite_hdr_phi(func, phi_iid, gate_val, simd_val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::{CfgSimplifyPass, DseAdcePass};
    use crate::pipeline::OptPipeline;
    use wz_ir::{
        InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    fn build_ws_skip_module(with_store: bool) -> (wz_ir::Module, FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // (base_ptr, len, idx_ptr) -> (final_idx_or_eof_sentinel)
        let fid = mb.declare_function(
            "skip_ws",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let (base, len, idx_ptr) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let test_bb = fb.create_block();
            let latch = fb.create_block();
            let non_match = fb.create_block();
            let eof_bb = fb.create_block();

            fb.switch_to_block(entry);
            let idx0 = fb.load(idx_ptr, TypeId::I64, 8);
            let c_in = fb.icmp(ICmpPred::Ult, idx0, len);
            fb.branch(c_in, hdr, eof_bb);

            fb.switch_to_block(hdr);
            let (idx_phi, idx) = fb.phi(TypeId::I64, &[(entry, idx0)]);
            let bp = fb.ptr_offset(base, idx);
            let b = fb.load(bp, TypeId::I8, 1);
            let c32 = fb.const_int(TypeId::I8, 0x20);
            let in_rng = fb.icmp(ICmpPred::Ule, b, c32);
            fb.branch(in_rng, test_bb, non_match);

            fb.switch_to_block(test_bb);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let mask = fb.const_int(TypeId::I64, 0x1_0000_2600);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mask, b64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c0 = fb.const_int(TypeId::I64, 0);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, c1);
            let is_ws = fb.icmp(ICmpPred::Ne, bit, c0);
            fb.branch(is_ws, latch, non_match);

            fb.switch_to_block(latch);
            let c1_l = fb.const_int(TypeId::I64, 1);
            let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, idx, c1_l);
            if with_store {
                fb.store(idx_ptr, idx_next, 8);
            }
            let cont = fb.icmp(ICmpPred::Ult, idx_next, len);
            fb.branch(cont, hdr, eof_bb);
            fb.add_phi_incoming(idx_phi, latch, idx_next);

            fb.switch_to_block(non_match);
            let bz = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let c8 = fb.const_int(TypeId::I64, 8);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c8);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, sh, bz);
            fb.ret(&[packed]);

            fb.switch_to_block(eof_bb);
            let cneg = fb.const_int(TypeId::I64, u64::MAX as u128);
            fb.ret(&[cneg]);
            fb.finish();
        }
        (mb.finish(), fid)
    }

    #[test]
    fn byte_skip_simd_is_bit_exact_across_whitespace_lengths_and_aliasing() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for with_store in [false, true] {
            let (orig, fid) = build_ws_skip_module(with_store);
            verify_module(&orig).unwrap();

            let mut opt = orig.clone();
            let mut cache = FunctionAnalysisCache::new();
            let mut f = opt.functions[0].clone();
            assert!(run_byte_skip_simd(&mut f, Some(&opt), &cfg, &mut cache));
            assert!(
                f.insts.iter().any(|i| i.op == Opcode::VecMovemask),
                "expected SIMD VecMovemask in vectorized whitespace skip"
            );
            opt.functions[0] = f;
            verify_module(&opt).unwrap();

            let mut clean = OptPipeline::empty(cfg.clone());
            clean.add_function_pass(CfgSimplifyPass);
            clean.add_function_pass(DseAdcePass);
            clean.run_module(&mut opt, None).unwrap();
            verify_module(&opt).unwrap();

            // Test every whitespace length 0..=40, trailing lengths 0..=20, and non-ws bytes <= 0x20 (e.g. 0x00, 0x1f).
            let ws_pat = *b"\n  \t\r ";
            for ws_len in [0, 1, 2, 3, 6, 12, 15, 16, 17, 18, 24, 31, 32, 33, 38] {
                for tail in [b"".as_slice(), b"\"", b"\"areaId\": 205706000, \"blockIds\": []", b"\x00rest_of_input_longer_than_16"] {
                    let mut buf: Vec<u8> = (0..ws_len).map(|i| ws_pat[i % ws_pat.len()]).collect();
                    buf.extend_from_slice(tail);
                    let run_one = |m: &Module| -> (u64, u64) {
                        let mut interp = Interpreter::new(m, InterpConfig::default());
                        let pad = if buf.is_empty() { vec![0u8] } else { buf.clone() };
                        let bp = interp.memory_mut().alloc_external(&pad, 1, false);
                        let ip = interp.memory_mut().alloc_external(&0u64.to_le_bytes(), 8, true);
                        let out = interp
                            .run(
                                fid,
                                &[
                                    InterpValue::Ptr(bp),
                                    InterpValue::i64(buf.len() as i64),
                                    InterpValue::Ptr(ip),
                                ],
                            )
                            .unwrap();
                        let ret = match out.status {
                            InterpStatus::Returned(vs) => match vs[0] {
                                InterpValue::Int { bits, .. } => bits as u64,
                                _ => panic!("expected int"),
                            },
                            other => panic!("unexpected: {other:?}"),
                        };
                        let stored_bytes =
                            interp.memory().read_alloc_bytes(ip.alloc.unwrap()).unwrap();
                        let stored = u64::from_le_bytes(stored_bytes[..8].try_into().unwrap());
                        (ret, stored)
                    };
                    assert_eq!(
                        run_one(&orig),
                        run_one(&opt),
                        "mismatch with_store={with_store} ws_len={ws_len} tail={tail:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn byte_skip_simd_handles_dead_or_chain_threaded_exit_and_promoted_phis() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "ws_skip_promoted",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_id);
            let (bp, len, ip) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            let pre = fb.create_block();
            let hdr = fb.create_block();
            let test_bb = fb.create_block();
            let latch = fb.create_block();
            let exit_hi = fb.create_block();
            let exit_lo = fb.create_block();
            let exit_eof = fb.create_block();
            let exit_merge = fb.create_block();
            let do_store = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c_false = fb.const_int(TypeId::I1, 0);
            let c_true = fb.const_int(TypeId::I1, 1);
            let c_sp = fb.const_int(TypeId::I8, 32);
            let c_nl = fb.const_int(TypeId::I8, 10);
            let c_mask = fb.const_int(TypeId::I64, 0x1_0000_2600);
            let has0 = fb.icmp(ICmpPred::Ult, c0, len);
            fb.branch(has0, pre, done);

            fb.switch_to_block(pre);
            fb.jump(hdr);

            // `hdr`: includes dead `Or` chain (pre-DSE SwitchBitTest shape) and LICM-promoted Phis.
            fb.switch_to_block(hdr);
            let (did_write_iid, did_write) = fb.phi(TypeId::I1, &[(pre, c_false)]);
            let (last_written_iid, last_written) = fb.phi(TypeId::I64, &[(pre, c0)]);
            let (idx_iid, idx) = fb.phi(TypeId::I64, &[(pre, c0)]);
            let p = fb.ptr_offset(bp, idx);
            let b = fb.load(p, TypeId::I8, 1);
            let eq_sp = fb.icmp(ICmpPred::Eq, b, c_sp);
            let eq_nl = fb.icmp(ICmpPred::Eq, b, c_nl);
            let _dead_or = fb.binop(Opcode::Or, InstFlags::NONE, eq_sp, eq_nl);
            let in_rng = fb.icmp(ICmpPred::Ule, b, c_sp);
            fb.branch(in_rng, test_bb, exit_hi);

            // `test_bb`: jump-threaded to a distinct non-match exit `exit_lo != exit_hi`.
            fb.switch_to_block(test_bb);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let sh = fb.binop(Opcode::LShr, InstFlags::NONE, c_mask, b64);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, sh, c1);
            let is_ws = fb.icmp(ICmpPred::Ne, bit, c0);
            fb.branch(is_ws, latch, exit_lo);

            fb.switch_to_block(latch);
            let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, idx, c1);
            let more = fb.icmp(ICmpPred::Ult, idx_next, len);
            fb.branch(more, hdr, exit_eof);

            fb.add_phi_incoming(did_write_iid, latch, c_true);
            fb.add_phi_incoming(last_written_iid, latch, idx_next);
            fb.add_phi_incoming(idx_iid, latch, idx_next);

            fb.switch_to_block(exit_hi);
            fb.jump(exit_merge);

            fb.switch_to_block(exit_lo);
            fb.jump(exit_merge);

            fb.switch_to_block(exit_eof);
            fb.jump(exit_merge);

            fb.switch_to_block(exit_merge);
            let (_, out_dw) = fb.phi(
                TypeId::I1,
                &[(exit_hi, did_write), (exit_lo, did_write), (exit_eof, c_true)],
            );
            let (_, out_lw) = fb.phi(
                TypeId::I64,
                &[(exit_hi, last_written), (exit_lo, last_written), (exit_eof, idx_next)],
            );
            let (_, out_idx) = fb.phi(
                TypeId::I64,
                &[(exit_hi, idx), (exit_lo, idx), (exit_eof, idx_next)],
            );
            fb.branch(out_dw, do_store, done);

            fb.switch_to_block(do_store);
            fb.store(ip, out_lw, 8);
            fb.jump(done);

            fb.switch_to_block(done);
            let (_, ret_idx) = fb.phi(
                TypeId::I64,
                &[(entry, c0), (exit_merge, out_idx), (do_store, out_idx)],
            );
            fb.ret(&[ret_idx]);
            fb.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut opt = orig.clone();
        let mut cache = FunctionAnalysisCache::new();
        let mut f = opt.functions[0].clone();
        assert!(run_byte_skip_simd(&mut f, Some(&opt), &cfg, &mut cache));
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
        opt.functions[0] = f;
        verify_module(&opt).unwrap();

        let ws_pat = *b"\n  \t\r ";
        for ws_len in [0, 1, 2, 7, 16, 17, 25, 33] {
            for tail in [
                b"".as_slice(),
                b"\"",
                b"\"areaId\": 205706000, \"blockIds\": []",
                b"\x00control_byte_after_ws_longer_than_16",
            ] {
                let mut buf: Vec<u8> = (0..ws_len).map(|i| ws_pat[i % ws_pat.len()]).collect();
                buf.extend_from_slice(tail);
                let run_one = |m: &Module| -> (u64, u64) {
                    let mut interp = Interpreter::new(m, InterpConfig::default());
                    let pad = if buf.is_empty() { vec![0u8] } else { buf.clone() };
                    let bp_v = interp.memory_mut().alloc_external(&pad, 1, false);
                    let ip_v = interp.memory_mut().alloc_external(&999u64.to_le_bytes(), 8, true);
                    let out = interp
                        .run(
                            f_id,
                            &[
                                InterpValue::Ptr(bp_v),
                                InterpValue::i64(buf.len() as i64),
                                InterpValue::Ptr(ip_v),
                            ],
                        )
                        .unwrap();
                    let ret = match out.status {
                        InterpStatus::Returned(vs) => match vs[0] {
                            InterpValue::Int { bits, .. } => bits as u64,
                            _ => panic!("expected int"),
                        },
                        other => panic!("{other:?}"),
                    };
                    let stored = u64::from_le_bytes(
                        interp.memory().read_alloc_bytes(ip_v.alloc.unwrap()).unwrap()[..8]
                            .try_into()
                            .unwrap(),
                    );
                    (ret, stored)
                };
                assert_eq!(run_one(&orig), run_one(&opt), "ws_len={ws_len} tail={tail:?}");
            }
        }
    }
}
