//! Frameless fast-path extraction for [`HotFastPathSplitPass`](super::hot_split::HotFastPathSplitPass).
//!
//! Converts a 0-slot function with a call-free looping fast path and rare call-containing
//! slow/error paths into a 0-call, zero-frame leaf function by:
//! 1. Breaking any call-containing self-restarting outer-loop backedge into a sibling self-`TailCall`,
//! 2. Atomically outlining every remaining call-tainted branch target into a sibling `TailCall` helper
//!    with register-only arguments (committing only when 100% of `Opcode::Call`s are eliminated).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, Inst, InstFlags, InstId, Module, Opcode, ParamKind,
    TypeId, ValueFlags, ValueId,
};
use wz_runtime::ContentCache;
use wz_target::{Arch, CallingConv, OptLevel, Os};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::for_each_inst_value_use;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Late-O3 pass converting 0-slot functions with a call-free looping fast path and rare
/// call-containing slow/error paths into 0-call, zero-frame leaf functions via sibling tail calls.
pub struct FramelessFastPathSplitPass;

impl ModulePass for FramelessFastPathSplitPass {
    fn name(&self) -> &'static str {
        "frameless-fast-path-split"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        _analyses: &mut AnalysisCache,
        _cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut candidate_fids: Vec<FuncId> = Vec::new();
        for f in &module.functions {
            if !f.meta.cold
                && !f.meta.no_inline
                && f.meta.personality.is_none()
                && !f.sig.variadic
                && f.blocks.len() >= 4
                && super::hot_split::cold_fragment_parent(&f.name).is_none()
                && live_inst_count(f) <= 550
                && !func_has_forbidden_frameless_ops(f)
                && func_has_direct_call(f)
            {
                candidate_fids.push(f.id);
            }
        }
        if candidate_fids.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let mut used_names: Option<FxHashSet<String>> = None;
        let mut total_splits = 0usize;
        let mut changed = false;
        const MAX_TOTAL_SPLITS: usize = 64;

        for caller_id in candidate_fids {
            if total_splits >= MAX_TOTAL_SPLITS {
                break;
            }
            let names = used_names
                .get_or_insert_with(|| super::hot_split::collect_cold_symbol_names(module));
            try_frameless_fast_path_split(
                module,
                caller_id,
                names,
                &mut total_splits,
                MAX_TOTAL_SPLITS,
                &mut changed,
            );
        }

        if changed {
            debug_assert!(
                super::hot_split::verify_cold_fragment_invariants(module).is_ok(),
                "frameless-fast-path-split violated .cold single-parent invariant: {:?}",
                super::hot_split::verify_cold_fragment_invariants(module)
            );
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn func_has_direct_call(func: &Function) -> bool {
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            if func.insts[iid.index()].op == Opcode::Call {
                return true;
            }
        }
    }
    false
}

/// Traces `v` through `Bitcast` and constant-offset `PtrOffset` chains back to a function
/// parameter `(param_idx, total_byte_offset)`.
fn param_ptr_offset(func: &Function, mut v: ValueId) -> Option<(usize, i64)> {
    let mut off: i64 = 0;
    for _ in 0..8 {
        if !v.is_valid() || v.index() >= func.values.len() {
            return None;
        }
        let meta = func.values[v.index()];
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return func
                .params
                .iter()
                .position(|&p| p == v)
                .map(|idx| (idx, off));
        }
        let inst = func.insts[meta.def as usize];
        match inst.op {
            Opcode::Bitcast => {
                v = ValueId::new(*func.inst_raw_operands(&inst).first()?);
            }
            Opcode::PtrOffset => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    return None;
                }
                let (c, _) = crate::passes::util::const_int_of(func, ValueId::new(ops[1]))?;
                off = off.checked_add(c as i64)?;
                v = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

/// Counts live instructions across all basic blocks (ignoring dead unlinked arena entries).
fn live_inst_count(func: &Function) -> usize {
    let mut n = 0usize;
    for bi in 0..func.blocks.len() {
        for _ in func.block_insts(BlockId::from_usize(bi)) {
            n += 1;
        }
    }
    n
}

fn func_has_forbidden_frameless_ops(func: &Function) -> bool {
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::AddrOfSlot
                    | Opcode::Invoke
                    | Opcode::IndirectCall
                    | Opcode::InlineAsm
                    | Opcode::LandingPad
                    | Opcode::Resume
                    | Opcode::CatchSwitch
                    | Opcode::CatchPad
                    | Opcode::CleanupPad
                    | Opcode::CatchRet
                    | Opcode::CleanupRet
            ) {
                return true;
            }
            if matches!(inst.op, Opcode::Call | Opcode::TailCall)
                && func
                    .aux_calls
                    .get(inst.aux as usize)
                    .is_none_or(|cd| cd.funclet.is_some())
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` iff a direct `TailCall` passing `param_tys` (with optional `has_sret`) fits
/// entirely in argument registers on `target` (zero outgoing stack arguments).
fn fits_in_tail_call_arg_regs(
    target: wz_target::TargetSpec,
    param_tys: impl Iterator<Item = (TypeId, bool)>,
) -> bool {
    let mut gpr = 0usize;
    let mut fpr = 0usize;
    for (ty, is_sret) in param_tys {
        if is_sret {
            // AArch64 passes `SRet` in dedicated `x8`; x86-64 consumes a GPR arg register.
            if target.arch != Arch::AArch64 {
                gpr += 1;
            }
            continue;
        }
        if matches!(ty, TypeId::F32 | TypeId::F64) {
            fpr += 1;
        } else if ty == TypeId::I128 {
            gpr += 2;
        } else {
            gpr += 1;
        }
    }
    match target.arch {
        Arch::AArch64 => gpr <= 8 && fpr <= 8,
        Arch::X86_64 if target.os == Os::Windows => gpr + fpr <= 4,
        Arch::X86_64 => gpr <= 6 && fpr <= 8,
        _ => gpr <= 4 && fpr <= 4,
    }
}

/// Converts a slow, call-containing outer-loop backedge into a sibling self-`TailCall`
/// when `bb0` has no side effects and every header `Phi` receives on the backedge the
/// exact same param/const or param-field `Load` that `bb0` computes before entering `hdr`.
///
/// Breaking the rare slow backedge (e.g., an escape-handling slow path in a string parser)
/// turns the outer loop into a straight-line fast path whose slow branches can then be
/// tail-call outlined so the hot entry becomes a zero-frame, zero-CSR leaf function.
fn peel_self_restart_backedge(target: wz_target::TargetSpec, func: &mut Function) -> bool {
    if func.meta.cold
        || func.meta.no_inline
        || func.meta.personality.is_some()
        || func.sig.variadic
        || !matches!(
            func.meta.calling_conv,
            CallingConv::Rust | CallingConv::C | CallingConv::Fast
        )
        || !func
            .sig
            .param_attrs
            .iter()
            .all(|a| matches!(a.kind, ParamKind::Plain | ParamKind::SRet))
        || !func
            .sig
            .params
            .iter()
            .all(|&ty| super::hot_split::is_abi_safe_type(ty))
        || !func
            .sig
            .returns
            .iter()
            .all(|&ty| super::hot_split::is_abi_safe_type(ty))
        || !fits_in_tail_call_arg_regs(
            target,
            func.sig.params.iter().enumerate().map(|(idx, &ty)| {
                let is_sret = func
                    .sig
                    .param_attrs
                    .get(idx)
                    .is_some_and(|a| a.kind == ParamKind::SRet);
                (ty, is_sret)
            }),
        )
        || func.blocks.len() < 4
        || live_inst_count(func) > 550
        || super::hot_split::cold_fragment_parent(&func.name).is_some()
        || func_has_forbidden_frameless_ops(func)
    {
        return false;
    }

    let bb0 = BlockId::new(0);
    let last0 = func.blocks[0].last_inst;
    if last0.is_invalid() || func.insts[last0.index()].op != Opcode::Jump {
        return false;
    }
    let hdr = BlockId::new(func.inst_raw_operands(&func.insts[last0.index()])[0]);
    if hdr == bb0 {
        return false;
    }

    // Verify `bb0` has zero side effects (only pure ops and non-volatile param-field `Load`s).
    let mut bb0_loads: FxHashSet<ValueId> = FxHashSet::default();
    for iid in func.block_insts(bb0) {
        if iid == last0 {
            break;
        }
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let ptr = ValueId::new(func.inst_raw_operands(&inst)[0]);
                if param_ptr_offset(func, ptr).is_none() || !inst.result.is_valid() {
                    return false;
                }
                bb0_loads.insert(inst.result);
            }
            Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::AddrOfGlobal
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
            | Opcode::LifetimeEnd => {}
            _ => return false,
        }
    }

    let cfg = CfgInfo::compute(func);
    let hdr_preds = cfg.preds(hdr);
    if hdr_preds.len() < 2 || !hdr_preds.contains(&bb0) {
        return false;
    }
    let back_bbs: Vec<BlockId> = hdr_preds.iter().copied().filter(|&p| p != bb0).collect();
    if back_bbs.is_empty()
        || back_bbs.iter().any(|&b| {
            b == hdr
                || func.blocks[b.index()].last_inst.is_invalid()
                || func.insts[func.blocks[b.index()].last_inst.index()].op != Opcode::Jump
        })
    {
        return false;
    }

    // Every `Load` in `bb0` must be consumed ONLY by `hdr`'s `Phi`s so re-running `bb0`
    // on a self-tail-call cannot observe a mutated value for an invariant non-Phi load.
    if !bb0_loads.is_empty() {
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if bb == hdr && inst.op == Opcode::Phi {
                    continue;
                }
                let mut leaked = false;
                for_each_inst_value_use(func, &inst, |u| {
                    if bb0_loads.contains(&u) {
                        leaked = true;
                    }
                });
                if leaked {
                    return false;
                }
            }
        }
    }

    // Ensure there is at least one call-free path from `hdr` to a `Return`, while EVERY
    // `back_bb` is unreachable from `hdr` without passing through a non-tail `Opcode::Call`
    // (guaranteeing we only break slow call-containing backedges, never hot inner loops).
    let n_blocks = func.blocks.len();
    let mut is_call_bb = vec![false; n_blocks];
    let mut any_call = false;
    for (bi, is_call) in is_call_bb.iter_mut().enumerate() {
        if !cfg.is_reachable(BlockId::from_usize(bi)) {
            continue;
        }
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            if func.insts[iid.index()].op == Opcode::Call {
                *is_call = true;
                any_call = true;
                break;
            }
        }
    }
    if !any_call || is_call_bb[hdr.index()] {
        return false;
    }
    let mut call_free_reach = vec![false; n_blocks];
    let mut stack = vec![hdr];
    call_free_reach[hdr.index()] = true;
    let mut has_call_free_ret = false;
    while let Some(b) = stack.pop() {
        let last = func.blocks[b.index()].last_inst;
        if last.is_valid() && func.insts[last.index()].op == Opcode::Return {
            has_call_free_ret = true;
        }
        for &s in cfg.succs(b) {
            if !call_free_reach[s.index()] && !is_call_bb[s.index()] {
                call_free_reach[s.index()] = true;
                stack.push(s);
            }
        }
    }
    if !has_call_free_ret || back_bbs.iter().any(|&b| call_free_reach[b.index()]) {
        return false;
    }

    // Verify every `Phi` in `hdr` matches `bb0`'s preheader value on every `back_bb`.
    let mut hdr_phis: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let mut pre_val = ValueId::INVALID;
        let mut back_vals: Vec<(BlockId, ValueId)> = Vec::new();
        func.for_each_phi_incoming(&inst, |p, v| {
            if p == bb0 {
                pre_val = v;
            } else {
                back_vals.push((p, v));
            }
        });
        if !pre_val.is_valid() || back_vals.len() != back_bbs.len() {
            return false;
        }
        let pre_load_spec = if bb0_loads.contains(&pre_val) {
            let ld = func.insts[func.values[pre_val.index()].def as usize];
            param_ptr_offset(func, ValueId::new(func.inst_raw_operands(&ld)[0]))
                .map(|po| (po, func.values[pre_val.index()].ty))
        } else {
            None
        };
        let pre_const = crate::passes::util::const_int_of(func, pre_val);
        for &(bk_bb, bk_v) in &back_vals {
            if bk_v == pre_val {
                continue;
            }
            if pre_const.is_some()
                && crate::passes::util::const_int_of(func, bk_v) == pre_const
            {
                continue;
            }
            let Some((want_po, want_ty)) = pre_load_spec else {
                return false;
            };
            let bm = func.values[bk_v.index()];
            if bm.flags.contains(ValueFlags::IS_PARAM) || bm.ty != want_ty {
                return false;
            }
            let bk_iid = InstId::new(bm.def);
            if func.inst_links[bk_iid.index()].block != bk_bb {
                return false;
            }
            let bk_ld = func.insts[bk_iid.index()];
            if bk_ld.op != Opcode::Load
                || bk_ld.flags.contains(InstFlags::VOLATILE)
                || param_ptr_offset(func, ValueId::new(func.inst_raw_operands(&bk_ld)[0]))
                    != Some(want_po)
            {
                return false;
            }
            // Ensure no store/call occurs in `bk_bb` after `bk_iid` before `Jump(hdr)`.
            let mut after_ld = false;
            for biid in func.block_insts(bk_bb) {
                if biid == bk_iid {
                    after_ld = true;
                    continue;
                }
                if after_ld {
                    let op = func.insts[biid.index()].op;
                    if matches!(
                        op,
                        Opcode::Store
                            | Opcode::Memcpy
                            | Opcode::Memmove
                            | Opcode::Memset
                            | Opcode::Call
                            | Opcode::AtomicStore
                            | Opcode::AtomicRmw
                            | Opcode::AtomicCmpXchg
                            | Opcode::VecMaskedStore
                    ) {
                        return false;
                    }
                }
            }
        }
        hdr_phis.push((iid, inst.result, pre_val));
    }

    // Rewrite each `back_bb`'s `Jump(hdr)` into a sibling self-`TailCall`, then simplify `hdr` Phis.
    let self_fid = func.id;
    let param_words: Vec<u32> = func.params.iter().map(|v| v.raw()).collect();
    for bk_bb in back_bbs {
        let last = func.blocks[bk_bb.index()].last_inst;
        let aux = func.aux_calls.len() as u16;
        func.aux_calls.push(wz_ir::CallData {
            target: CallTarget::Direct(self_fid),
            fixed_arg_count: None,
            funclet: None,
        });
        let (ops_start, ops_len) = func.push_operands(&param_words);
        func.insts[last.index()] = Inst {
            op: Opcode::TailCall,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux,
        };
    }
    for (phi_iid, phi_res, pre_val) in hdr_phis {
        crate::passes::util::replace_all_uses_with(func, phi_res, pre_val);
        func.unlink_inst(phi_iid);
    }
    func.recompute_cfg();
    true
}

/// Computes Cooper-Harvey-Kennedy immediate dominators on a rooted subgraph `nodes` in RPO
/// (`nodes[0]` is the unique entry).
fn compute_subgraph_idom(nodes: &[BlockId], pos_of: &[usize], cfg: &CfgInfo) -> Vec<usize> {
    let m = nodes.len();
    let mut idom = vec![usize::MAX; m];
    idom[0] = 0;
    let intersect = |idom: &[usize], mut b1: usize, mut b2: usize| -> usize {
        while b1 != b2 {
            while b1 > b2 {
                b1 = idom[b1];
            }
            while b2 > b1 {
                b2 = idom[b2];
            }
        }
        b1
    };
    let mut changed = true;
    while changed {
        changed = false;
        for i in 1..m {
            let mut new_idom = usize::MAX;
            for &p in cfg.preds(nodes[i]) {
                let pi = pos_of[p.index()];
                if pi != usize::MAX && idom[pi] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        pi
                    } else {
                        intersect(&idom, pi, new_idom)
                    };
                }
            }
            if new_idom != usize::MAX && idom[i] != new_idom {
                idom[i] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

#[inline]
fn sub_dom_dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    while b > a {
        let next = idom[b];
        if next == usize::MAX || next == b {
            return false;
        }
        b = next;
    }
    b == a
}

/// Classifies an external value `v` (defined outside `in_reach`) as either rematerializable in
/// `helper_bb0` (constants, globals, and short `PtrOffset(_, const)` / `Bitcast` chains so
/// derived struct-field pointers do not burn argument registers) or a register-passed `live_in`.
#[allow(clippy::too_many_arguments)]
fn classify_external_val(
    func: &Function,
    v: ValueId,
    val_def_block: &[BlockId],
    in_reach: &[bool],
    remat_set: &mut FxHashSet<ValueId>,
    remat_vals: &mut Vec<ValueId>,
    live_in_set: &mut FxHashSet<ValueId>,
    live_in: &mut Vec<ValueId>,
    depth: u8,
) -> bool {
    if !v.is_valid() || v.index() >= func.values.len() {
        return false;
    }
    let db = val_def_block[v.index()];
    if db.is_valid() && in_reach[db.index()] {
        return false;
    }
    if remat_set.contains(&v) || live_in_set.contains(&v) {
        return true;
    }
    let meta = func.values[v.index()];
    if !meta.flags.contains(ValueFlags::IS_PARAM) {
        let def_inst = func.insts[meta.def as usize];
        if super::hot_split::is_remat_const_or_global_op(def_inst.op) {
            remat_set.insert(v);
            remat_vals.push(v);
            return true;
        }
        if depth < 3 && def_inst.op == Opcode::Bitcast {
            let ops = func.inst_raw_operands(&def_inst);
            if let Some(&b_raw) = ops.first() {
                let base = ValueId::new(b_raw);
                let bdb = val_def_block.get(base.index()).copied().unwrap_or(BlockId::INVALID);
                if (!bdb.is_valid() || !in_reach[bdb.index()])
                    && classify_external_val(
                        func,
                        base,
                        val_def_block,
                        in_reach,
                        remat_set,
                        remat_vals,
                        live_in_set,
                        live_in,
                        depth + 1,
                    )
                {
                    remat_set.insert(v);
                    remat_vals.push(v);
                    return true;
                }
            }
        }
        if depth < 3 && def_inst.op == Opcode::PtrOffset {
            let ops = func.inst_raw_operands(&def_inst);
            if ops.len() >= 2 {
                let base = ValueId::new(ops[0]);
                let off = ValueId::new(ops[1]);
                let bdb = val_def_block.get(base.index()).copied().unwrap_or(BlockId::INVALID);
                if (!bdb.is_valid() || !in_reach[bdb.index()])
                    && crate::passes::util::const_int_of(func, off).is_some()
                    && classify_external_val(
                        func,
                        base,
                        val_def_block,
                        in_reach,
                        remat_set,
                        remat_vals,
                        live_in_set,
                        live_in,
                        depth + 1,
                    )
                    && classify_external_val(
                        func,
                        off,
                        val_def_block,
                        in_reach,
                        remat_set,
                        remat_vals,
                        live_in_set,
                        live_in,
                        depth + 1,
                    )
                {
                    remat_set.insert(v);
                    remat_vals.push(v);
                    return true;
                }
            }
        }
    }
    if !super::hot_split::is_abi_safe_type(meta.ty) || meta.ty == TypeId::I128 {
        return false;
    }
    live_in_set.insert(v);
    live_in.push(v);
    true
}

/// Attempts to convert a 0-slot function with a call-free looping fast path and rare
/// call-containing slow/error paths into a 0-call, frameless leaf function by:
/// 1. Breaking any call-containing self-restarting outer loop backedge into a self `TailCall`,
/// 2. Atomically outlining every remaining call-tainted branch target into a `cold`+`no_inline`
///    sibling `TailCall` helper (only committing if 100% of `Opcode::Call`s are eliminated).
///
/// Returns `true` iff the function became a 0-call leaf (caller needs no further splits).
pub(super) fn try_frameless_fast_path_split(
    module: &mut Module,
    caller_id: FuncId,
    used_names: &mut FxHashSet<String>,
    total_splits: &mut usize,
    max_total_splits: usize,
    any_changed: &mut bool,
) -> bool {
    let target = module.target;
    let peeled_backup: Option<Function> = {
        let should_try_peel = module.defined_func(caller_id).is_some_and(|f| {
            let last0 = f.blocks.first().map(|b| b.last_inst).unwrap_or(InstId::INVALID);
            last0.is_valid() && f.insts[last0.index()].op == Opcode::Jump
        });
        if should_try_peel {
            let snap = module.defined_func(caller_id).cloned();
            if module
                .defined_func_mut(caller_id)
                .is_some_and(|f| peel_self_restart_backedge(target, f))
            {
                snap
            } else {
                None
            }
        } else {
            None
        }
    };

    struct CutPlan {
        target: BlockId,
        hot_preds: Vec<BlockId>,
        reach: Vec<BlockId>,
        in_reach: Vec<bool>,
        live_in: Vec<ValueId>,
        remat_vals: Vec<ValueId>,
        entry_phi_subst: Vec<(ValueId, ValueId)>,
        entry_phi_params: FxHashMap<ValueId, FxHashMap<BlockId, ValueId>>,
        is_cold: bool,
        shared_cold_callees: Vec<FuncId>,
    }

    let plans: Vec<CutPlan> = (|| -> Option<Vec<CutPlan>> {
        let func = module.defined_func(caller_id)?;
        if func.meta.cold
            || func.meta.no_inline
            || func.meta.personality.is_some()
            || func.sig.variadic
            || !matches!(
                func.meta.calling_conv,
                CallingConv::Rust | CallingConv::C | CallingConv::Fast
            )
            || !func
                .sig
                .param_attrs
                .iter()
                .all(|a| matches!(a.kind, ParamKind::Plain | ParamKind::SRet))
            || !func
                .sig
                .returns
                .iter()
                .all(|&ty| super::hot_split::is_abi_safe_type(ty))
            || func.blocks.len() < 4
            || live_inst_count(func) > 550
            || super::hot_split::cold_fragment_parent(&func.name).is_some()
            || func_has_forbidden_frameless_ops(func)
        {
            return None;
        }

        let n_blocks = func.blocks.len();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let loops = LoopForest::compute(func, &cfg, &dom);

        let mut is_call_bb = vec![false; n_blocks];
        let mut call_bb_count = 0usize;
        let mut val_def_block = vec![BlockId::INVALID; func.values.len()];
        for (bi, is_call) in is_call_bb.iter_mut().enumerate() {
            let bb = BlockId::from_usize(bi);
            if !cfg.is_reachable(bb) {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.result.is_valid() && inst.result.index() < val_def_block.len() {
                    val_def_block[inst.result.index()] = bb;
                }
                if inst.op == Opcode::Call && !*is_call {
                    *is_call = true;
                    call_bb_count += 1;
                }
            }
        }
        if call_bb_count == 0 || call_bb_count > 16 || is_call_bb[0] {
            return None;
        }

        // Forward reachability from `bb0` in `CFG \ call_bbs`.
        let mut fwd = vec![false; n_blocks];
        fwd[0] = true;
        let mut stack = vec![BlockId::new(0)];
        while let Some(b) = stack.pop() {
            for &s in cfg.succs(b) {
                if !fwd[s.index()] && !is_call_bb[s.index()] {
                    fwd[s.index()] = true;
                    stack.push(s);
                }
            }
        }
        // Backward reachability from `Return`/`TailCall` in `CFG \ call_bbs`.
        let mut bwd = vec![false; n_blocks];
        let mut has_hot_return = false;
        for bi in 0..n_blocks {
            if !fwd[bi] {
                continue;
            }
            let last = func.blocks[bi].last_inst;
            if last.is_valid() {
                let op = func.insts[last.index()].op;
                if op == Opcode::Return || op == Opcode::TailCall {
                    bwd[bi] = true;
                    stack.push(BlockId::from_usize(bi));
                    if op == Opcode::Return {
                        has_hot_return = true;
                    }
                }
            }
        }
        while let Some(b) = stack.pop() {
            for &p in cfg.preds(b) {
                if fwd[p.index()] && !bwd[p.index()] {
                    bwd[p.index()] = true;
                    stack.push(p);
                }
            }
        }
        let hot: Vec<bool> = (0..n_blocks).map(|i| fwd[i] && bwd[i]).collect();
        let has_hot_loop = loops.loops.iter().any(|lp| hot[lp.header.index()]);
        if !hot[0] || !has_hot_return || !has_hot_loop {
            return None;
        }

        // Collect all `!hot` boundary targets entered from `hot`.
        let mut cut_targets: Vec<BlockId> = Vec::new();
        for bi in 0..n_blocks {
            if hot[bi] || !cfg.is_reachable(BlockId::from_usize(bi)) {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            if cfg.preds(bb).iter().any(|&p| hot[p.index()]) {
                cut_targets.push(bb);
            }
        }
        if cut_targets.is_empty()
            || cut_targets.len() > 12
            || *total_splits + cut_targets.len() > max_total_splits
        {
            return None;
        }

        let mut total_cloned_insts = 0usize;
        let mut out_plans = Vec::with_capacity(cut_targets.len());
        let caller_sret_val = func
            .sig
            .param_attrs
            .iter()
            .position(|a| a.kind == ParamKind::SRet)
            .and_then(|idx| func.params.get(idx).copied());

        for t in cut_targets {
            let hot_preds: Vec<BlockId> = cfg
                .preds(t)
                .iter()
                .copied()
                .filter(|&p| hot[p.index()])
                .collect();
            if hot_preds.is_empty() {
                return None;
            }
            // Collect all blocks reachable from `t` in RPO (`t` first).
            let mut in_reach = vec![false; n_blocks];
            let mut post = Vec::new();
            let mut dfs: Vec<(BlockId, usize)> = vec![(t, 0)];
            in_reach[t.index()] = true;
            while let Some((b, si)) = dfs.last_mut() {
                let succs = cfg.succs(*b);
                if *si < succs.len() {
                    let s = succs[*si];
                    *si += 1;
                    if !in_reach[s.index()] {
                        in_reach[s.index()] = true;
                        dfs.push((s, 0));
                    }
                } else {
                    post.push(*b);
                    dfs.pop();
                }
            }
            post.reverse();
            let reach = post;
            if reach.first().copied() != Some(t) || in_reach[0] || reach.len() > 48 {
                return None;
            }
            // Reject if `reach` loops back to `t` itself or contains any non-cold inner loop
            // (e.g. `quick_xml::IterState::next` state-machine loops whose call-bearing arm
            // is hot, not a cold error path).
            if cfg.preds(t).iter().any(|&p| in_reach[p.index()])
                || loops
                    .loops
                    .iter()
                    .any(|lp| in_reach[lp.header.index()] && !func.blocks[lp.header.index()].cold)
            {
                return None;
            }
            let mut reach_insts = 0usize;
            let mut reach_has_return = false;
            let mut shared_cold_callees: Vec<FuncId> = Vec::new();
            for &b in &reach {
                for iid in func.block_insts(b) {
                    reach_insts += 1;
                    let inst = func.insts[iid.index()];
                    if inst.op == Opcode::Return {
                        reach_has_return = true;
                    }
                    if matches!(inst.op, Opcode::Call | Opcode::TailCall)
                        && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(callee_fid) = cd.target
                        && let Some(cf) = module.defined_func(callee_fid)
                        && let Some(parent) = super::hot_split::cold_fragment_parent(&cf.name)
                    {
                        if parent != func.name.as_str() {
                            return None;
                        }
                        if !shared_cold_callees.contains(&callee_fid) {
                            shared_cold_callees.push(callee_fid);
                        }
                    }
                }
            }
            total_cloned_insts += reach_insts;
            if reach_insts > 320 || total_cloned_insts > 800 {
                return None;
            }

            let mut remat_set: FxHashSet<ValueId> = FxHashSet::default();
            let mut remat_vals: Vec<ValueId> = Vec::new();
            let mut live_in_set: FxHashSet<ValueId> = FxHashSet::default();
            let mut live_in: Vec<ValueId> = Vec::new();

            // Handle leading `Phi`s in `t`: substitute directly when all `hot_preds` pass the
            // same value, otherwise promote the Phi result to a `live_in` parameter passed by
            // per-predecessor trampolines.
            let mut entry_phi_subst: Vec<(ValueId, ValueId)> = Vec::new();
            let mut entry_phi_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            let mut entry_phi_params: FxHashMap<ValueId, FxHashMap<BlockId, ValueId>> =
                FxHashMap::default();
            for iid in func.block_insts(t) {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                let mut per_hp: FxHashMap<BlockId, ValueId> = FxHashMap::default();
                let mut conflict = false;
                func.for_each_phi_incoming(&inst, |p, v| {
                    if hot_preds.contains(&p) {
                        if let Some(&prev) = per_hp.get(&p)
                            && prev != v
                        {
                            conflict = true;
                        }
                        per_hp.insert(p, v);
                    }
                });
                if conflict || per_hp.len() != hot_preds.len() {
                    return None;
                }
                let first_v = per_hp[&hot_preds[0]];
                if hot_preds.iter().all(|hp| per_hp[hp] == first_v) {
                    entry_phi_subst.push((inst.result, first_v));
                    entry_phi_map.insert(inst.result, first_v);
                } else {
                    let phi_ty = func.values[inst.result.index()].ty;
                    if !super::hot_split::is_abi_safe_type(phi_ty) || phi_ty == TypeId::I128 {
                        return None;
                    }
                    live_in_set.insert(inst.result);
                    live_in.push(inst.result);
                    entry_phi_params.insert(inst.result, per_hp);
                }
            }

            let mut pos_of = vec![usize::MAX; n_blocks];
            for (idx, &b) in reach.iter().enumerate() {
                pos_of[b.index()] = idx;
            }
            let idom = compute_subgraph_idom(&reach, &pos_of, &cfg);

            let mut classify_val = |v: ValueId, use_pos: usize| -> bool {
                let v = entry_phi_map.get(&v).copied().unwrap_or(v);
                if !v.is_valid() || v.index() >= func.values.len() {
                    return false;
                }
                if remat_set.contains(&v) || live_in_set.contains(&v) {
                    return true;
                }
                let db = val_def_block[v.index()];
                if db.is_valid() && in_reach[db.index()] {
                    let dp = pos_of[db.index()];
                    return dp != usize::MAX && sub_dom_dominates(&idom, dp, use_pos);
                }
                classify_external_val(
                    func,
                    v,
                    &val_def_block,
                    &in_reach,
                    &mut remat_set,
                    &mut remat_vals,
                    &mut live_in_set,
                    &mut live_in,
                    0,
                )
            };

            for (bi_pos, &b) in reach.iter().enumerate() {
                for iid in func.block_insts(b) {
                    let inst = func.insts[iid.index()];
                    if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                        continue;
                    }
                    if inst.op == Opcode::Phi {
                        if b == t {
                            continue;
                        }
                        let mut kept_inc = 0usize;
                        let mut ok = true;
                        func.for_each_phi_incoming(&inst, |p, v| {
                            if in_reach[p.index()] {
                                kept_inc += 1;
                                if ok && !classify_val(v, pos_of[p.index()]) {
                                    ok = false;
                                }
                            }
                        });
                        if !ok || kept_inc == 0 {
                            return None;
                        }
                        continue;
                    }
                    let mut ok = true;
                    for_each_inst_value_use(func, &inst, |v| {
                        if ok && !classify_val(v, bi_pos) {
                            ok = false;
                        }
                    });
                    if !ok {
                        return None;
                    }
                }
            }

            // On x86-64/Windows ABI, an `SRet` function returning normally must return the `sret`
            // pointer in `rax`; ensure `caller_sret_val` is passed through whenever `reach` returns.
            if reach_has_return
                && let Some(sv) = caller_sret_val
                && !live_in_set.contains(&sv)
            {
                live_in_set.insert(sv);
                live_in.push(sv);
            }

            // Ensure all live-in arguments fit in target argument registers (0 stack args ->
            // guaranteed sibling `TailCall` on all targets).
            if !fits_in_tail_call_arg_regs(
                target,
                live_in
                    .iter()
                    .map(|&v| (func.values[v.index()].ty, Some(v) == caller_sret_val)),
            ) {
                return None;
            }
            let reach_has_loop = reach
                .iter()
                .any(|&b| loops.loops.iter().any(|lp| lp.header == b));
            out_plans.push(CutPlan {
                target: t,
                hot_preds,
                reach,
                in_reach,
                live_in,
                remat_vals,
                entry_phi_subst,
                entry_phi_params,
                is_cold: !reach_has_loop,
                shared_cold_callees,
            });
        }
        Some(out_plans)
    })()
    .unwrap_or_default();

    if plans.is_empty() {
        if let Some(backup) = peeled_backup {
            *module.defined_func_mut(caller_id).unwrap() = backup;
        }
        return false;
    }

    // Promote any same-parent `.__wz_cold_*` callees reached by the new helpers to shared
    // internal cold helpers so single-parent `.cold` fragment invariants remain exact.
    {
        let mut to_promote: Vec<FuncId> = Vec::new();
        for p in &plans {
            for &fid in &p.shared_cold_callees {
                if !to_promote.contains(&fid) {
                    to_promote.push(fid);
                }
            }
        }
        if !to_promote.is_empty() {
            let base_name = module.defined_func(caller_id).unwrap().name.clone();
            let mut idx = 0usize;
            for fid in to_promote {
                let mut new_name = format!("{base_name}.__wz_shared_cold_{idx}");
                while module.find_func_by_name(&new_name).is_some() {
                    idx += 1;
                    new_name = format!("{base_name}.__wz_shared_cold_{idx}");
                }
                idx += 1;
                if let Some(cf) = module.defined_func_mut(fid) {
                    cf.name = new_name;
                }
            }
        }
    }

    // Commit all outlined tail-call helpers and redirect hot predecessors to 1-insn TailCalls.
    type TrampRewire = (
        Vec<BlockId>,
        BlockId,
        FuncId,
        Vec<ValueId>,
        FxHashMap<ValueId, FxHashMap<BlockId, ValueId>>,
        bool,
    );
    let mut tramp_rewires: Vec<TrampRewire> = Vec::with_capacity(plans.len());

    for mut plan in plans {
        let (fresh_name, helper_sig, helper_meta) = {
            let caller = module.defined_func(caller_id).unwrap();
            let base_name = caller.name.as_str();
            let mut split_idx = 0usize;
            let mut name = format!("{base_name}.__wz_cold_{split_idx}");
            while !used_names.insert(name.clone()) {
                split_idx += 1;
                name = format!("{base_name}.__wz_cold_{split_idx}");
            }
            let sig = super::hot_split_sig::build_helper_signature_and_order(
                caller,
                true,
                None,
                None,
                &mut plan.live_in,
            );
            let mut meta = wz_ir::FunctionMeta::new(caller.meta.target_features);
            meta.opt_level = caller.meta.opt_level;
            meta.calling_conv = CallingConv::Rust;
            meta.cold = plan.is_cold;
            meta.no_inline = true;
            meta.inline_hint = false;
            meta.always_inline = false;
            meta.personality = None;
            meta.linkage = wz_ir::Linkage::Internal;
            meta.visibility = wz_ir::Visibility::Default;
            meta.address_significant = false;
            meta.pin_identity = false;
            (name, sig, meta)
        };

        let mut helper = {
            let caller = module.defined_func(caller_id).unwrap();
            let mut h = Function::new(
                FuncId::new(0),
                fresh_name.clone(),
                helper_sig.clone(),
                helper_meta.clone(),
            );
            let h_bb0 = h.create_block();
            h.blocks[h_bb0.index()].cold = plan.is_cold;

            let mut block_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
            for &old_bb in &plan.reach {
                let nb = h.create_block();
                h.blocks[nb.index()].cold = plan.is_cold || caller.blocks[old_bb.index()].cold;
                block_map.insert(old_bb, nb);
            }
            let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            for (idx, &old_v) in plan.live_in.iter().enumerate() {
                val_map.insert(old_v, h.params[idx]);
            }
            for &old_v in &plan.remat_vals {
                let old_meta = caller.values[old_v.index()];
                let old_inst = caller.insts[old_meta.def as usize];
                let next_iid = h.insts.len() as u32;
                let new_v = h.alloc_value(
                    next_iid,
                    old_meta.ty,
                    old_meta.flags.without(ValueFlags::IS_PARAM),
                );
                let new_inst = match old_inst.op {
                    Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
                        let cidx = h.aux_consts.len() as u32;
                        h.aux_consts
                            .push(caller.aux_consts[old_inst.ops_start as usize]);
                        Inst {
                            op: old_inst.op,
                            flags: old_inst.flags,
                            result: new_v,
                            ops_start: cidx,
                            ops_len: 0,
                            aux: old_inst.aux,
                        }
                    }
                    Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_v,
                        ops_start: 0,
                        ops_len: 0,
                        aux: old_inst.aux,
                    },
                    Opcode::AddrOfGlobal => {
                        let raw = caller.inst_raw_operands(&old_inst);
                        let (ops_start, ops_len) = h.push_operands(raw);
                        Inst {
                            op: Opcode::AddrOfGlobal,
                            flags: old_inst.flags,
                            result: new_v,
                            ops_start,
                            ops_len,
                            aux: old_inst.aux,
                        }
                    }
                    Opcode::Bitcast => {
                        let raw = caller.inst_raw_operands(&old_inst);
                        let base = val_map[&ValueId::new(raw[0])];
                        let (ops_start, ops_len) = h.push_operands(&[base.raw()]);
                        Inst {
                            op: Opcode::Bitcast,
                            flags: old_inst.flags,
                            result: new_v,
                            ops_start,
                            ops_len,
                            aux: old_inst.aux,
                        }
                    }
                    Opcode::PtrOffset => {
                        let raw = caller.inst_raw_operands(&old_inst);
                        let base = val_map[&ValueId::new(raw[0])];
                        let off = val_map[&ValueId::new(raw[1])];
                        let (ops_start, ops_len) = h.push_operands(&[base.raw(), off.raw()]);
                        Inst {
                            op: Opcode::PtrOffset,
                            flags: old_inst.flags,
                            result: new_v,
                            ops_start,
                            ops_len,
                            aux: old_inst.aux,
                        }
                    }
                    other => unreachable!("unexpected frameless remat op {other}"),
                };
                let actual = h.append_inst(h_bb0, new_inst);
                h.values[new_v.index()].def = actual.raw();
                val_map.insert(old_v, new_v);
            }
            for &(phi_v, subst_v) in &plan.entry_phi_subst {
                val_map.insert(phi_v, val_map[&subst_v]);
            }

            let mapped_t = block_map[&plan.target];
            let (js, jl) = h.push_operands(&[mapped_t.raw()]);
            h.append_inst(
                h_bb0,
                Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: js,
                    ops_len: jl,
                    aux: 0,
                },
            );

            for &old_bb in &plan.reach {
                for iid in caller.block_insts(old_bb) {
                    let inst = caller.insts[iid.index()];
                    if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                        continue;
                    }
                    if old_bb == plan.target && inst.op == Opcode::Phi {
                        continue;
                    }
                    if inst.result.is_valid() {
                        let om = caller.values[inst.result.index()];
                        let nv = h.alloc_value(0, om.ty, om.flags.without(ValueFlags::IS_PARAM));
                        val_map.insert(inst.result, nv);
                    }
                }
            }

            for &old_bb in &plan.reach {
                let new_bb = block_map[&old_bb];
                for iid in caller.block_insts(old_bb) {
                    let old_inst = caller.insts[iid.index()];
                    if matches!(old_inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                        continue;
                    }
                    if old_bb == plan.target && old_inst.op == Opcode::Phi {
                        continue;
                    }
                    let new_res = if old_inst.result.is_valid() {
                        val_map[&old_inst.result]
                    } else {
                        ValueId::INVALID
                    };
                    let ops = caller.inst_raw_operands(&old_inst);
                    let cloned = match old_inst.op {
                        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
                            let cidx = h.aux_consts.len() as u32;
                            h.aux_consts
                                .push(caller.aux_consts[old_inst.ops_start as usize]);
                            Inst {
                                op: old_inst.op,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start: cidx,
                                ops_len: 0,
                                aux: old_inst.aux,
                            }
                        }
                        Opcode::ConstZero
                        | Opcode::ConstUndef
                        | Opcode::ConstPoison
                        | Opcode::Unreachable
                        | Opcode::Trap
                        | Opcode::Fence => Inst {
                            op: old_inst.op,
                            flags: old_inst.flags,
                            result: new_res,
                            ops_start: 0,
                            ops_len: 0,
                            aux: old_inst.aux,
                        },
                        Opcode::AddrOfGlobal => {
                            let (ops_start, ops_len) = h.push_operands(ops);
                            Inst {
                                op: Opcode::AddrOfGlobal,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start,
                                ops_len,
                                aux: old_inst.aux,
                            }
                        }
                        Opcode::Phi => {
                            let mut words = Vec::with_capacity(ops.len());
                            for pair in ops.as_chunks::<2>().0 {
                                let pbb = BlockId::new(pair[0]);
                                if plan.in_reach[pbb.index()] {
                                    words.push(block_map[&pbb].raw());
                                    words.push(val_map[&ValueId::new(pair[1])].raw());
                                }
                            }
                            let (ops_start, ops_len) = h.push_operands(&words);
                            Inst {
                                op: Opcode::Phi,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start,
                                ops_len,
                                aux: 0,
                            }
                        }
                        Opcode::Jump => {
                            let tgt = block_map[&BlockId::new(ops[0])];
                            let (ops_start, ops_len) = h.push_operands(&[tgt.raw()]);
                            Inst {
                                op: Opcode::Jump,
                                flags: old_inst.flags,
                                result: ValueId::INVALID,
                                ops_start,
                                ops_len,
                                aux: 0,
                            }
                        }
                        Opcode::Branch => {
                            let cond = val_map[&ValueId::new(ops[0])];
                            let tbb = block_map[&BlockId::new(ops[1])];
                            let ebb = block_map[&BlockId::new(ops[2])];
                            if let Some((tw, fw)) = caller.branch_weight(old_bb) {
                                h.set_branch_weight(new_bb, tw, fw);
                            }
                            let (ops_start, ops_len) =
                                h.push_operands(&[cond.raw(), tbb.raw(), ebb.raw()]);
                            Inst {
                                op: Opcode::Branch,
                                flags: old_inst.flags,
                                result: ValueId::INVALID,
                                ops_start,
                                ops_len,
                                aux: 0,
                            }
                        }
                        Opcode::Switch => {
                            let scrut = val_map[&ValueId::new(ops[0])];
                            let def_bb = block_map[&BlockId::new(ops[1])];
                            let old_sw = &caller.aux_switches[old_inst.aux as usize];
                            let new_cases: Vec<_> = old_sw
                                .cases
                                .iter()
                                .map(|&(k, tgt)| (k, block_map[&tgt]))
                                .collect();
                            let new_aux = h.aux_switches.len() as u16;
                            h.aux_switches.push(wz_ir::SwitchData { cases: new_cases });
                            let (ops_start, ops_len) =
                                h.push_operands(&[scrut.raw(), def_bb.raw()]);
                            Inst {
                                op: Opcode::Switch,
                                flags: old_inst.flags,
                                result: ValueId::INVALID,
                                ops_start,
                                ops_len,
                                aux: new_aux,
                            }
                        }
                        Opcode::Call | Opcode::IndirectCall | Opcode::TailCall => {
                            let words: Vec<u32> = ops
                                .iter()
                                .map(|&raw| val_map[&ValueId::new(raw)].raw())
                                .collect();
                            let new_aux = h.aux_calls.len() as u16;
                            h.aux_calls
                                .push(caller.aux_calls[old_inst.aux as usize].clone());
                            let (ops_start, ops_len) = h.push_operands(&words);
                            Inst {
                                op: old_inst.op,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start,
                                ops_len,
                                aux: new_aux,
                            }
                        }
                        Opcode::Load | Opcode::AtomicLoad => {
                            let ptr = val_map[&ValueId::new(ops[0])];
                            let (ops_start, ops_len) = h.push_operands(&[ptr.raw(), ops[1]]);
                            Inst {
                                op: old_inst.op,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start,
                                ops_len,
                                aux: old_inst.aux,
                            }
                        }
                        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                            let ptr = val_map[&ValueId::new(ops[0])];
                            let val = val_map[&ValueId::new(ops[1])];
                            let (ops_start, ops_len) =
                                h.push_operands(&[ptr.raw(), val.raw(), ops[2]]);
                            Inst {
                                op: old_inst.op,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start,
                                ops_len,
                                aux: old_inst.aux,
                            }
                        }
                        Opcode::Memcpy
                        | Opcode::Memmove
                        | Opcode::Memset
                        | Opcode::AtomicCmpXchg
                        | Opcode::VecMaskedLoad
                        | Opcode::VecMaskedStore => {
                            let a = val_map[&ValueId::new(ops[0])];
                            let b = val_map[&ValueId::new(ops[1])];
                            let c = val_map[&ValueId::new(ops[2])];
                            let (ops_start, ops_len) =
                                h.push_operands(&[a.raw(), b.raw(), c.raw(), ops[3]]);
                            Inst {
                                op: old_inst.op,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start,
                                ops_len,
                                aux: old_inst.aux,
                            }
                        }
                        Opcode::VecShuffle => {
                            let words: Vec<u32> = ops
                                .iter()
                                .map(|&raw| val_map[&ValueId::new(raw)].raw())
                                .collect();
                            let new_aux = h.aux_shuffles.len() as u16;
                            h.aux_shuffles
                                .push(caller.aux_shuffles[old_inst.aux as usize]);
                            let (ops_start, ops_len) = h.push_operands(&words);
                            Inst {
                                op: Opcode::VecShuffle,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start,
                                ops_len,
                                aux: new_aux,
                            }
                        }
                        _ => {
                            let words: Vec<u32> = ops
                                .iter()
                                .map(|&raw| val_map[&ValueId::new(raw)].raw())
                                .collect();
                            let (ops_start, ops_len) = h.push_operands(&words);
                            Inst {
                                op: old_inst.op,
                                flags: old_inst.flags,
                                result: new_res,
                                ops_start,
                                ops_len,
                                aux: old_inst.aux,
                            }
                        }
                    };
                    let actual = h.append_inst(new_bb, cloned);
                    if new_res.is_valid() {
                        h.values[new_res.index()].def = actual.raw();
                    }
                }
            }
            h.recompute_cfg();
            h
        };

        let new_fid = module.define_function(fresh_name, helper_sig, Some(helper_meta));
        helper.id = new_fid;
        *module.defined_func_mut(new_fid).unwrap() = helper;
        *total_splits += 1;
        tramp_rewires.push((
            plan.hot_preds,
            plan.target,
            new_fid,
            plan.live_in,
            plan.entry_phi_params,
            plan.is_cold,
        ));
    }

    {
        let caller = module.defined_func_mut(caller_id).unwrap();
        for (hot_preds, old_tgt, new_fid, live_in, entry_phi_params, is_cold) in &tramp_rewires {
            if entry_phi_params.is_empty() {
                let tramp = caller.create_block();
                caller.blocks[tramp.index()].cold = *is_cold;
                let aux = caller.aux_calls.len() as u16;
                caller.aux_calls.push(wz_ir::CallData {
                    target: CallTarget::Direct(*new_fid),
                    fixed_arg_count: None,
                    funclet: None,
                });
                let words: Vec<u32> = live_in.iter().map(|v| v.raw()).collect();
                let (ops_start, ops_len) = caller.push_operands(&words);
                caller.append_inst(
                    tramp,
                    Inst {
                        op: Opcode::TailCall,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux,
                    },
                );
                for &hp in hot_preds {
                    crate::passes::util::replace_terminator_target(caller, hp, *old_tgt, tramp);
                }
            } else {
                for &hp in hot_preds {
                    let tramp = caller.create_block();
                    caller.blocks[tramp.index()].cold = *is_cold;
                    let aux = caller.aux_calls.len() as u16;
                    caller.aux_calls.push(wz_ir::CallData {
                        target: CallTarget::Direct(*new_fid),
                        fixed_arg_count: None,
                        funclet: None,
                    });
                    let words: Vec<u32> = live_in
                        .iter()
                        .map(|v| {
                            entry_phi_params
                                .get(v)
                                .and_then(|m| m.get(&hp).copied())
                                .unwrap_or(*v)
                                .raw()
                        })
                        .collect();
                    let (ops_start, ops_len) = caller.push_operands(&words);
                    caller.append_inst(
                        tramp,
                        Inst {
                            op: Opcode::TailCall,
                            flags: InstFlags::NONE,
                            result: ValueId::INVALID,
                            ops_start,
                            ops_len,
                            aux,
                        },
                    );
                    crate::passes::util::replace_terminator_target(caller, hp, *old_tgt, tramp);
                }
            }
        }
        if crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads(caller).is_none() {
            caller.recompute_cfg();
        }
    }

    debug_assert!(
        wz_ir::verify_function(module, caller_id).is_ok(),
        "frameless fast-path split produced invalid caller {}: {:?}",
        caller_id,
        wz_ir::verify_function(module, caller_id)
    );
    for (_, _, new_fid, _, _, _) in &tramp_rewires {
        debug_assert!(
            wz_ir::verify_function(module, *new_fid).is_ok(),
            "frameless fast-path split produced invalid helper {}: {:?}",
            new_fid,
            wz_ir::verify_function(module, *new_fid)
        );
    }

    *any_changed = true;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig};
    use wz_ir::interp::{InterpConfig, InterpValue, Interpreter};
    use wz_ir::{ICmpPred, ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn frameless_split_peels_self_restart_and_eliminates_all_caller_calls_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Cold slow helper: `slow_finish(state: ptr, i: i64) -> i64` returns `*state + i * 3`.
        let slow_finish = mb.declare_function(
            "slow_finish",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(slow_finish);
            let (st, i) = (fb.param(0), fb.param(1));
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let cur = fb.load(st, TypeId::I64, 8);
            let c3 = fb.const_int(TypeId::I64, 3);
            let mul = fb.binop(Opcode::Mul, InstFlags::NONE, i, c3);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, cur, mul);
            fb.ret(&[sum]);
            fb.finish();
        }

        // Cold slow helper: `slow_update(state: ptr, i: i64)` advances `state[0] = i + 2`
        // and clears `state[1] = 0` so restarting `scan_loop` finishes on the hot path.
        let slow_update = mb.declare_function(
            "slow_update",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(slow_update);
            let (st, i) = (fb.param(0), fb.param(1));
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c2 = fb.const_int(TypeId::I64, 2);
            let next_i = fb.binop(Opcode::Add, InstFlags::NONE, i, c2);
            fb.store(st, next_i, 8);
            let c8 = fb.const_int(TypeId::I64, 8);
            let mp = fb.ptr_offset(st, c8);
            let c0 = fb.const_int(TypeId::I64, 0);
            fb.store(mp, c0, 8);
            fb.ret(&[]);
            fb.finish();
        }

        // 0-slot caller `scan_loop(state: ptr, limit: i64) -> i64`:
        // - `bb0` loads `state[0]` (idx) and `state[1]` (mode) and jumps to `outer_hdr`
        // - `inner_hdr` runs a call-free hot loop `p_i += 1` until `p_i >= limit`
        // - `mode == 1`: cold `slow_ret` calls `slow_finish(state, p_i)` and returns
        // - `mode == 2`: cold `slow_restart` calls `slow_update(state, p_i)`, reloads
        //   `state[0]` and `state[1]`, and jumps back to `outer_hdr` (self-restart backedge!)
        let caller = mb.declare_function(
            "scan_loop",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let (st, limit) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            let inner_hdr = fb.create_block();
            let check_m1 = fb.create_block();
            let check_m2 = fb.create_block();
            let step = fb.create_block();
            let slow_ret = fb.create_block();
            let slow_restart = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let c8_e = fb.const_int(TypeId::I64, 8);
            let idx0 = fb.load(st, TypeId::I64, 8);
            let mp0 = fb.ptr_offset(st, c8_e);
            let mode0 = fb.load(mp0, TypeId::I64, 8);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (pi_idx, p_idx) = fb.phi(TypeId::I64, &[]);
            let (pi_mode, p_mode) = fb.phi(TypeId::I64, &[]);
            fb.jump(inner_hdr);

            fb.switch_to_block(inner_hdr);
            let (pi_i, p_i) = fb.phi(TypeId::I64, &[]);
            let at_end = fb.icmp(ICmpPred::Sge, p_i, limit);
            fb.branch(at_end, done, check_m1);

            fb.switch_to_block(check_m1);
            let c1 = fb.const_int(TypeId::I64, 1);
            let is_m1 = fb.icmp(ICmpPred::Eq, p_mode, c1);
            fb.branch(is_m1, slow_ret, check_m2);

            fb.switch_to_block(check_m2);
            let c2 = fb.const_int(TypeId::I64, 2);
            let is_m2 = fb.icmp(ICmpPred::Eq, p_mode, c2);
            fb.branch(is_m2, slow_restart, step);

            fb.switch_to_block(step);
            let one = fb.const_int(TypeId::I64, 1);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, p_i, one);
            fb.jump(inner_hdr);

            fb.switch_to_block(slow_ret);
            fb.set_block_cold(slow_ret, true);
            let sr = fb.call(slow_finish, &[st, p_i], TypeId::I64, None, None).unwrap();
            fb.ret(&[sr]);

            fb.switch_to_block(slow_restart);
            fb.set_block_cold(slow_restart, true);
            fb.call(slow_update, &[st, p_i], TypeId::VOID, None, None);
            let c8_r = fb.const_int(TypeId::I64, 8);
            let idx_r = fb.load(st, TypeId::I64, 8);
            let mp_r = fb.ptr_offset(st, c8_r);
            let mode_r = fb.load(mp_r, TypeId::I64, 8);
            fb.jump(outer_hdr);

            fb.switch_to_block(done);
            fb.ret(&[p_i]);

            for (pred, v) in [(entry, idx0), (slow_restart, idx_r)] {
                fb.add_phi_incoming(pi_idx, pred, v);
            }
            for (pred, v) in [(entry, mode0), (slow_restart, mode_r)] {
                fb.add_phi_incoming(pi_mode, pred, v);
            }
            for (pred, v) in [(outer_hdr, p_idx), (step, i_next)] {
                fb.add_phi_incoming(pi_i, pred, v);
            }
            fb.finish();
        }

        let drv = mb.declare_function(
            "drv_scan",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drv);
            let (init_i, init_m, lim) = (fb.param(0), fb.param(1), fb.param(2));
            let slot = fb.create_slot(16, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let p0 = fb.addr_of_slot(slot);
            fb.store(p0, init_i, 8);
            let c8 = fb.const_int(TypeId::I64, 8);
            let p1 = fb.ptr_offset(p0, c8);
            fb.store(p1, init_m, 8);
            let r = fb.call(caller, &[p0, lim], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        FramelessFastPathSplitPass
            .run(&mut opt, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(caller).unwrap();
        let calls: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Call)
            .count();
        let tail_calls: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::TailCall)
            .count();
        assert_eq!(calls, 0, "caller must have 0 remaining Calls after frameless split");
        assert!(tail_calls >= 2, "caller must tail-call outlined slow helpers: {tail_calls}");

        for (i0, mode, lim) in [(5, 0, 5), (1, 0, 6), (2, 1, 6), (2, 2, 7)] {
            let args = [InterpValue::i64(i0), InterpValue::i64(mode), InterpValue::i64(lim)];
            assert_eq!(
                Interpreter::new(&orig, InterpConfig::default()).run(drv, &args).unwrap().status,
                Interpreter::new(&opt, InterpConfig::default()).run(drv, &args).unwrap().status,
                "mismatch for ({i0}, {mode}, {lim})"
            );
        }
    }
}
