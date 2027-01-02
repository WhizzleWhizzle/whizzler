//! Profitability and field-address handling for LICM in larger loops.

use std::borrow::Cow;

use super::*;
use crate::analysis::alias::{compute_noalias_param_safe_in_blocks, param_is_noalias, ptr_base_readonly_noalias_param};

/// Computes loop-scoped `NO_ALIAS` parameter safety over the predecessor-closed block set
/// reaching `lp`. Excludes post-loop exits and EH `CleanupPad`s that only drop/read saved
/// Win64 SEH slots outside the loop, borrowing `fn_param_safe` at zero cost when every
/// `NO_ALIAS` pointer parameter is already function-wide safe.
pub(super) fn param_safe_for_loop<'a>(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    fn_param_safe: &'a [bool],
) -> Cow<'a, [bool]> {
    let has_unsafe_noalias = func.params.iter().enumerate().any(|(i, &vid)| {
        vid.is_valid()
            && func.value_type(vid) == Some(TypeId::PTR)
            && param_is_noalias(func, i as u32)
            && !fn_param_safe.get(i).copied().unwrap_or(false)
    });
    if !has_unsafe_noalias {
        return Cow::Borrowed(fn_param_safe);
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut reaching: Vec<BlockId> = Vec::with_capacity(lp.blocks.len().saturating_add(8));
    for &bb in &lp.blocks {
        if bb.index() < visited.len() && !visited[bb.index()] {
            visited[bb.index()] = true;
            reaching.push(bb);
        }
    }
    let mut cursor = 0usize;
    while cursor < reaching.len() {
        let bb = reaching[cursor];
        cursor += 1;
        for &pred in cfg_info.preds(bb) {
            if pred.index() < visited.len() && !visited[pred.index()] {
                visited[pred.index()] = true;
                reaching.push(pred);
            }
        }
    }
    if reaching.len() >= func.blocks.len() {
        return Cow::Borrowed(fn_param_safe);
    }
    Cow::Owned(compute_noalias_param_safe_in_blocks(func, &reaching, effects))
}

/// Computes loop-scoped stack-slot [`EscapeKind`] over the predecessor-closed reachable block set
/// reaching `lp` (including `lp.blocks`), excluding sibling branches and post-loop blocks that
/// cannot execute before or during `lp` (e.g., `url::Parser::parse_host` taking `&mut input` only
/// on its non-special fallback branch).
pub(super) fn escapes_for_loop<'a>(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    fn_escapes: &'a [EscapeKind],
) -> Cow<'a, [EscapeKind]> {
    let num_slots = func.slots.len();
    if num_slots == 0 || fn_escapes.iter().all(|&e| e == EscapeKind::NoEscape) {
        return Cow::Borrowed(fn_escapes);
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut reaching: Vec<BlockId> = Vec::with_capacity(lp.blocks.len().saturating_add(8));
    for &bb in &lp.blocks {
        if bb.index() < visited.len() && cfg_info.is_reachable(bb) && !visited[bb.index()] {
            visited[bb.index()] = true;
            reaching.push(bb);
        }
    }
    let mut cursor = 0usize;
    while cursor < reaching.len() {
        let bb = reaching[cursor];
        cursor += 1;
        for &pred in cfg_info.preds(bb) {
            if pred.index() < visited.len() && cfg_info.is_reachable(pred) && !visited[pred.index()] {
                visited[pred.index()] = true;
                reaching.push(pred);
            }
        }
    }
    if reaching.len() >= func.blocks.len() {
        return Cow::Borrowed(fn_escapes);
    }

    let words = num_slots.div_ceil(64);
    let num_vals = func.values.len();
    let mut val_slots = vec![0u64; num_vals * words];
    let mut live_insts: Vec<InstId> = Vec::new();
    let mut prop_insts: Vec<InstId> = Vec::new();
    let mut saw_addr = false;

    for &bb in &reaching {
        for iid in func.block_insts(bb) {
            live_insts.push(iid);
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || inst.result.index() >= num_vals {
                continue;
            }
            let dst = inst.result.index();
            match inst.op {
                Opcode::AddrOfSlot => {
                    if let Some(&sraw) = func.inst_raw_operands(&inst).first()
                        && (sraw as usize) < num_slots
                    {
                        saw_addr = true;
                        val_slots[dst * words + (sraw as usize) / 64] |= 1u64 << ((sraw as usize) % 64);
                    }
                }
                Opcode::PtrOffset => {
                    if !func.inst_raw_operands(&inst).is_empty() {
                        prop_insts.push(iid);
                    }
                }
                Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {
                    if !func.inst_raw_operands(&inst).is_empty() {
                        prop_insts.push(iid);
                    }
                }
                Opcode::Select
                    if inst.ops_len >= 3 && func.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    prop_insts.push(iid);
                }
                Opcode::Phi
                    if inst.ops_len >= 2 && func.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    prop_insts.push(iid);
                }
                _ => {}
            }
        }
    }
    if !saw_addr {
        return Cow::Owned(vec![EscapeKind::NoEscape; num_slots]);
    }

    let union_into = |bits: &mut [u64], dst: usize, src: ValueId| -> bool {
        if !src.is_valid() || src.index() >= num_vals || src.index() == dst {
            return false;
        }
        let sb = src.index() * words;
        let db = dst * words;
        let mut ch = false;
        for w in 0..words {
            let v = bits[sb + w];
            let next = bits[db + w] | v;
            if next != bits[db + w] {
                bits[db + w] = next;
                ch = true;
            }
        }
        ch
    };
    if !prop_insts.is_empty() {
        for _ in 0..8 {
            let mut any = false;
            for &iid in &prop_insts {
                let inst = func.insts[iid.index()];
                let dst = inst.result.index();
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast => {
                        any |= union_into(&mut val_slots, dst, ValueId::new(ops[0]));
                    }
                    Opcode::Select => {
                        any |= union_into(&mut val_slots, dst, ValueId::new(ops[1]));
                        any |= union_into(&mut val_slots, dst, ValueId::new(ops[2]));
                    }
                    Opcode::Phi => {
                        for &(_, iv) in &func.phi_incomings(&inst) {
                            any |= union_into(&mut val_slots, dst, iv);
                        }
                    }
                    _ => {}
                }
            }
            if !any {
                break;
            }
        }
    }

    let mut escapes = vec![EscapeKind::NoEscape; num_slots];
    let mark = |escapes: &mut [EscapeKind], v: ValueId, kind: EscapeKind| {
        if !v.is_valid() || v.index() >= num_vals {
            return;
        }
        let base = v.index() * words;
        for w in 0..words {
            let mut m = val_slots[base + w];
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                let si = w * 64 + tz;
                if si < num_slots && escapes[si] < kind {
                    escapes[si] = kind;
                }
                m &= m - 1;
            }
        }
    };

    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot
            | Opcode::PtrOffset
            | Opcode::Phi
            | Opcode::Select
            | Opcode::Load
            | Opcode::AtomicLoad
            | Opcode::VecMaskedLoad
            | Opcode::ICmp
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
            | Opcode::Memset
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfGlobal
            | Opcode::Fence
            | Opcode::LandingPad
            | Opcode::CatchPad
            | Opcode::CleanupPad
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
                    && let Some(&s) = ops.first()
                {
                    mark(&mut escapes, ValueId::new(s), EscapeKind::GlobalEscape);
                }
            }
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                if let Some(&v) = ops.get(1) {
                    mark(&mut escapes, ValueId::new(v), EscapeKind::GlobalEscape);
                }
            }
            Opcode::VecMaskedStore => {
                if let Some(&v) = ops.get(2) {
                    mark(&mut escapes, ValueId::new(v), EscapeKind::GlobalEscape);
                }
            }
            Opcode::AtomicCmpXchg => {
                if let Some(&e) = ops.get(1) {
                    mark(&mut escapes, ValueId::new(e), EscapeKind::GlobalEscape);
                }
                if let Some(&d) = ops.get(2) {
                    mark(&mut escapes, ValueId::new(d), EscapeKind::GlobalEscape);
                }
            }
            Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall => {
                let cd = func.aux_calls.get(inst.aux as usize);
                match (inst.op, cd.map(|c| &c.target)) {
                    (Opcode::Call | Opcode::TailCall, Some(CallTarget::Direct(callee))) => {
                        let sum = effects.and_then(|m| m.get(callee));
                        for (idx, &a) in ops.iter().enumerate() {
                            let k = if sum.and_then(|s| s.nocapture_params.get(idx)) == Some(&true) {
                                EscapeKind::ArgEscape
                            } else {
                                EscapeKind::GlobalEscape
                            };
                            mark(&mut escapes, ValueId::new(a), k);
                        }
                    }
                    (Opcode::Invoke, Some(CallTarget::Direct(callee))) => {
                        let sum = effects.and_then(|m| m.get(callee));
                        for (idx, &a) in ops.iter().skip(2).enumerate() {
                            let k = if sum.and_then(|s| s.nocapture_params.get(idx)) == Some(&true) {
                                EscapeKind::ArgEscape
                            } else {
                                EscapeKind::GlobalEscape
                            };
                            mark(&mut escapes, ValueId::new(a), k);
                        }
                    }
                    (Opcode::Invoke, _) => {
                        for &a in ops.iter().skip(2) {
                            mark(&mut escapes, ValueId::new(a), EscapeKind::GlobalEscape);
                        }
                    }
                    _ => {
                        for &a in ops {
                            mark(&mut escapes, ValueId::new(a), EscapeKind::GlobalEscape);
                        }
                    }
                }
            }
            Opcode::InlineAsm | Opcode::InlineAsmBr => {
                if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                    for op in &asm.operands {
                        match *op {
                            AsmOperandKind::In { value, .. }
                            | AsmOperandKind::InOut { in_value: value, .. }
                            | AsmOperandKind::InLateOut { in_value: value, .. } => {
                                mark(&mut escapes, value, EscapeKind::GlobalEscape);
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                for &raw in ops {
                    mark(&mut escapes, ValueId::new(raw), EscapeKind::GlobalEscape);
                }
            }
        }
    }
    Cow::Owned(escapes)
}

/// Sinks non-volatile, non-aliased stores to a single loop-invariant field across an
/// innermost DAG-body pure/load-only loop (e.g. `url::Input::next`'s UTF-8 multi-path
/// cursor updates inside a `\t\n\r`-skipping loop) onto the loop's exit edges whenever
/// every path from `lp.header` to every exit edge is guaranteed to store to that field.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_sink_loop_dag_stores(
    func: &mut Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    ptr_bytes: u32,
) -> bool {
    if !lp.children.is_empty() || lp.latches.is_empty() || lp.blocks.len() > 16 {
        return false;
    }
    let backedges: FxHashSet<(BlockId, BlockId)> =
        lp.latches.iter().map(|&l| (l, lp.header)).collect();
    let Some(topo) = loop_dag_topo_order(cfg_info, lp, loop_blocks, &backedges) else {
        return false;
    };
    // Reject irreducible blocks with outside predecessors other than `lp.header`.
    if topo.iter().any(|&bb| {
        bb != lp.header && cfg_info.preds(bb).iter().any(|p| !loop_blocks.contains(p))
    }) {
        return false;
    }

    // Collect exit edges and verify clean terminators / non-EH targets.
    let mut exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
    for &bb in &topo {
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            return false;
        }
        let term = func.insts[last.index()];
        if !matches!(term.op, Opcode::Jump | Opcode::Branch | Opcode::Switch) {
            return false;
        }
        let mut seen_out: FxHashSet<BlockId> = FxHashSet::default();
        for succ in func.terminator_succs(&term) {
            if !loop_blocks.contains(&succ) {
                if !seen_out.insert(succ) {
                    return false;
                }
                let first = func.blocks[succ.index()].first_inst;
                if first.is_valid() {
                    let fop = func.insts[first.index()].op;
                    if fop.is_eh_pad() || fop == Opcode::CatchSwitch {
                        return false;
                    }
                }
                exit_edges.push((bb, succ));
            }
        }
    }
    if exit_edges.is_empty() {
        return false;
    }

    // Verify loop is pure/load-only except non-volatile stores, and group stores by `FieldAddrKey`.
    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
    let mut loads: Vec<(ValueId, u64)> = Vec::new();
    let mut all_stores: Vec<(FieldAddrKey, InstId, ValueId, u64, u32)> = Vec::new();
    let mut key_rep: FxHashMap<FieldAddrKey, ValueId> = FxHashMap::default();
    let mut key_ty: FxHashMap<FieldAddrKey, TypeId> = FxHashMap::default();
    let mut bad_keys: FxHashSet<FieldAddrKey> = FxHashSet::default();
    let mut key_order: Vec<FieldAddrKey> = Vec::new();

    for &bb in &topo {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op.is_eh_pad() {
                return false;
            }
            match inst.op {
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) || all_stores.len() >= 12 {
                        return false;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 3 {
                        return false;
                    }
                    let p = ValueId::new(ops[0]);
                    let v = ValueId::new(ops[1]);
                    let align = ops[2].max(1);
                    let Some(ty) = func.value_type(v) else { return false; };
                    if ty.is_token() || ty.is_pair() {
                        return false;
                    }
                    let Some(sz) = ty.byte_size(ptr_bytes) else { return false; };
                    let key = field_addr_key(func, module, &mut decomp_cache, p);
                    if is_ptr_loop_invariant(func, p, loop_blocks) {
                        key_rep.entry(key).or_insert(p);
                    }
                    if let Some(&prev_ty) = key_ty.get(&key) {
                        if prev_ty != ty {
                            bad_keys.insert(key);
                        }
                    } else {
                        key_ty.insert(key, ty);
                        key_order.push(key);
                    }
                    all_stores.push((key, iid, p, u64::from(sz), align));
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        return false;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.is_empty() || !inst.result.is_valid() {
                        return false;
                    }
                    let Some(ty) = func.value_type(inst.result) else { return false; };
                    let Some(sz) = ty.byte_size(ptr_bytes) else { return false; };
                    loads.push((ValueId::new(ops[0]), u64::from(sz)));
                }
                Opcode::Call
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::Invoke
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore
                | Opcode::UDiv
                | Opcode::SDiv
                | Opcode::URem
                | Opcode::SRem
                | Opcode::FPToSI
                | Opcode::FPToUI
                | Opcode::Trap
                | Opcode::Unreachable
                | Opcode::Resume
                | Opcode::CatchSwitch
                | Opcode::CatchRet
                | Opcode::CleanupRet
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => return false,
                _ => {}
            }
        }
    }

    for key in key_order {
        if bad_keys.contains(&key) {
            continue;
        }
        let Some(&rep_ptr) = key_rep.get(&key) else {
            continue;
        };
        if ptr_base_noescape_slot(func, escapes, rep_ptr).is_none()
            && ptr_base_safe_noalias_param(func, param_safe, rep_ptr).is_none()
        {
            continue;
        }
        let ty = key_ty[&key];
        let sz = u64::from(ty.byte_size(ptr_bytes).unwrap());
        let d_st = decomp_cache
            .entry(rep_ptr)
            .or_insert_with(|| decompose_ptr(func, module, rep_ptr))
            .clone();

        // Must not alias any load or any non-matching store in the loop.
        let disjoint_loads = loads.iter().all(|&(lp_v, lsz)| {
            let d_l = decomp_cache
                .entry(lp_v)
                .or_insert_with(|| decompose_ptr(func, module, lp_v));
            alias_decomposed_with_param_safe(func, escapes, param_safe, &d_st, sz, d_l, lsz)
                == AliasResult::NoAlias
        });
        if !disjoint_loads {
            continue;
        }
        let mut min_align = u32::MAX;
        let mut match_iids: FxHashSet<InstId> = FxHashSet::default();
        let mut alias_conflict = false;
        for &(sk, siid, sp, ssz, salign) in &all_stores {
            if sk == key {
                match_iids.insert(siid);
                min_align = min_align.min(salign);
            } else {
                let d_o = decomp_cache
                    .entry(sp)
                    .or_insert_with(|| decompose_ptr(func, module, sp));
                if alias_decomposed_with_param_safe(func, escapes, param_safe, &d_st, sz, d_o, ssz)
                    != AliasResult::NoAlias
                {
                    alias_conflict = true;
                    break;
                }
            }
        }
        if alias_conflict || match_iids.is_empty() {
            continue;
        }

        // Dry-run definite-store dataflow across the loop DAG: require every exiting block
        // to be definitely written on every path from `lp.header` (so exit writeback needs
        // no preheader load, no dirty flag, and introduces zero speculative writes).
        let mut def_out: FxHashMap<BlockId, bool> = FxHashMap::default();
        for &bb in &topo {
            let mut written = if bb == lp.header {
                false
            } else {
                let mut preds = cfg_info
                    .preds(bb)
                    .iter()
                    .copied()
                    .filter(|p| loop_blocks.contains(p) && !backedges.contains(&(*p, bb)));
                preds.all(|p| def_out.get(&p).copied().unwrap_or(false))
            };
            for iid in func.block_insts(bb) {
                if match_iids.contains(&iid) {
                    written = true;
                }
            }
            def_out.insert(bb, written);
        }
        if !exit_edges
            .iter()
            .all(|&(ex_src, _)| def_out.get(&ex_src).copied().unwrap_or(false))
        {
            continue;
        }

        // Commit: walk DAG in topo order building merge Phis as needed, unlink in-loop stores,
        // and write back the final stored value once on each exiting edge.
        let mut block_out_val: FxHashMap<BlockId, Option<ValueId>> = FxHashMap::default();
        let mut to_unlink: Vec<InstId> = Vec::new();
        for &bb in &topo {
            let mut cur_val: Option<ValueId> = if bb == lp.header {
                None
            } else {
                let incomings: Vec<(BlockId, Option<ValueId>)> = cfg_info
                    .preds(bb)
                    .iter()
                    .copied()
                    .filter(|p| loop_blocks.contains(p) && !backedges.contains(&(*p, bb)))
                    .map(|p| (p, block_out_val.get(&p).copied().flatten()))
                    .collect();
                if incomings.is_empty() || incomings.iter().any(|&(_, v)| v.is_none()) {
                    None
                } else {
                    let vals: Vec<(BlockId, ValueId)> =
                        incomings.into_iter().map(|(p, v)| (p, v.unwrap())).collect();
                    let first = vals[0].1;
                    if vals.iter().all(|&(_, v)| v == first) {
                        Some(first)
                    } else {
                        Some(emit_loop_merge_phi(
                            func, cfg_info, loop_blocks, &backedges, bb, ty, &vals,
                        ))
                    }
                }
            };
            let insts: Vec<InstId> = func.block_insts(bb).collect();
            for iid in insts {
                if match_iids.contains(&iid) {
                    let ops = func.inst_raw_operands(&func.insts[iid.index()]);
                    cur_val = Some(ValueId::new(ops[1]));
                    to_unlink.push(iid);
                }
            }
            block_out_val.insert(bb, cur_val);
        }

        for iid in to_unlink {
            unlink_inst_clean(func, iid);
        }
        let align = min_align.max(1);
        for (ex_src, ex_dst) in exit_edges {
            let wb_val = block_out_val[&ex_src].expect("guaranteed written on exit");
            let wb_bb = func.create_block();
            func.blocks[wb_bb.index()].region = func.blocks[ex_dst.index()].region;
            func.blocks[wb_bb.index()].cold = func.blocks[ex_dst.index()].cold;
            let (s_start, s_len) = func.push_operands(&[rep_ptr.raw(), wb_val.raw(), align]);
            func.append_inst(
                wb_bb,
                Inst {
                    op: Opcode::Store,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: s_start,
                    ops_len: s_len,
                    aux: 0,
                },
            );
            let (j_start, j_len) = func.push_operands(&[ex_dst.raw()]);
            func.append_inst(
                wb_bb,
                Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: j_start,
                    ops_len: j_len,
                    aux: 0,
                },
            );
            replace_terminator_target(func, ex_src, ex_dst, wb_bb);
            rename_phi_pred(func, ex_dst, ex_src, wb_bb);
        }
        return true;
    }
    false
}

/// Profitability only. The caller still proves dereferenceability at the
/// original entry edge and checks for loop clobbers before moving the load.
pub(in crate::passes) fn allow_large_loop_load(
    func: &Function,
    inst: &Inst,
    used: usize,
    ptr_bytes: u32,
) -> bool {
    if used >= 12 || inst.flags.contains(InstFlags::VOLATILE) {
        return false;
    }
    let Some(ty) = func.value_type(inst.result) else {
        return false;
    };
    if ty.is_vec() {
        return used < 8;
    }
    !ty.is_pair()
        && !ty.is_token()
        && matches!(ty.byte_size(ptr_bytes), Some(1 | 2 | 4 | 8))
        && func.inst_raw_operands(inst).first().is_some_and(|&p| {
            ptr_base_readonly_noalias_param(func, ValueId::new(p)).is_some()
        })
}

/// Called only when an ordinary hoist or a field promotion has committed.
pub(super) fn ensure_preheader(
    func: &mut Function,
    header: BlockId,
    active: &mut Option<(BlockId, InstId)>,
    branch: Option<(BlockId, InstId)>,
    cfg_changed: &mut bool,
) -> (BlockId, InstId) {
    *active.get_or_insert_with(|| {
        let (pred, term) = branch.expect("missing LICM entry edge");
        let ph = materialize_split_preheader(func, pred, term, header);
        *cfg_changed = true;
        (ph, func.blocks[ph.index()].last_inst)
    })
}

fn pure_offset(func: &Function, inst: &Inst) -> bool {
    inst.op == Opcode::PtrOffset
        && func.value_type(inst.result) == Some(TypeId::PTR)
        && func.inst_raw_operands(inst).len() == 2
        && !inst.flags.contains(InstFlags::VOLATILE)
        && classify_inst_effect(func, inst, None) == EffectKind::Pure
}

/// Cache the offsets with a non-address use, including uses outside the
/// loop. Follow offset chains backwards so a child cannot hide an escape.
/// Build this lazily at most once per CFG round, never once per field.
#[derive(Default)]
pub(super) struct OffsetUses {
    escaping: Option<FxHashSet<ValueId>>,
}

impl OffsetUses {
    fn collect(func: &Function) -> FxHashSet<ValueId> {
        let mut bad = FxHashSet::default();
        let mut mark = |mut v: ValueId| {
            while let Some(def) = def_inst_of(func, v) {
                let src = &func.insts[def.index()];
                if src.op != Opcode::PtrOffset || !bad.insert(v) {
                    break;
                }
                let Some(&base) = func.inst_raw_operands(src).first() else {
                    break;
                };
                v = ValueId::new(base);
            }
        };
        for b in 0..func.blocks.len() {
            for id in func.block_insts(BlockId::from_usize(b)) {
                let inst = &func.insts[id.index()];
                // The field validator checks the memory addresses with
                // matching_ptrs or alias_at. Inspect all other value operands.
                let non_address = match inst.op {
                    Opcode::Load => continue,
                    Opcode::Store => 1..2,
                    Opcode::Memset => 1..3,
                    Opcode::Memcpy | Opcode::Memmove => 2..3,
                    Opcode::PtrOffset if pure_offset(func, inst) => 1..2,
                    _ => {
                        crate::passes::util::for_each_inst_value_use(func, inst, &mut mark);
                        continue;
                    }
                };
                if let Some(words) = func.inst_raw_operands(inst).get(non_address) {
                    for &w in words {
                        mark(ValueId::new(w));
                    }
                }
            }
        }
        bad
    }

    fn escapes(&mut self, func: &Function, ptr: ValueId) -> bool {
        self.escaping
            .get_or_insert_with(|| Self::collect(func))
            .contains(&ptr)
    }

    pub(super) fn allowed(
        &mut self,
        func: &Function,
        inst: &Inst,
        fields: &FxHashSet<ValueId>,
    ) -> bool {
        let [base, delta] = *func.inst_raw_operands(inst) else {
            return false;
        };
        !fields.contains(&ValueId::new(delta))
            && (!fields.contains(&ValueId::new(base))
                || (pure_offset(func, inst) && !self.escapes(func, inst.result)))
    }

    // The ordinary hoist sweep can already have moved the derivation
    // while leaving a capturing use (such as a store of the pointer) behind.
    pub(super) fn preheader_safe(
        &mut self,
        func: &Function,
        active: Option<(BlockId, InstId)>,
        fields: &FxHashSet<ValueId>,
    ) -> bool {
        active.is_none_or(|(ph, _)| {
            func.block_insts(ph).all(|id| {
                let inst = &func.insts[id.index()];
                inst.op != Opcode::PtrOffset || self.allowed(func, inst, fields)
            })
        })
    }

    /// Choose a real SSA definition for alias/deref analysis without editing IR.
    pub(super) fn representative(
        &mut self,
        func: &Function,
        blocks: &FxHashSet<BlockId>,
        fields: &FxHashSet<ValueId>,
    ) -> Option<ValueId> {
        fields.iter().copied().find(|&p| {
            let Some(id) = def_inst_of(func, p) else {
                return false;
            };
            let inst = &func.insts[id.index()];
            if !pure_offset(func, inst) {
                return false;
            }
            let ops = func.inst_raw_operands(inst);
            let delta = ValueId::new(ops[1]);
            is_ptr_loop_invariant(func, ValueId::new(ops[0]), blocks)
                && def_inst_of(func, delta).is_some_and(|d| {
                    matches!(func.insts[d.index()].op, Opcode::ConstInt | Opcode::ConstZero)
                })
                && const_int_of(func, delta).is_some()
                && !self.escapes(func, p)
        })
    }
}

/// Move the chosen definition, preserving its identity in matching_ptrs.
/// A loop-local literal must dominate the offset in its new home too.
pub(super) fn materialize_offset(
    func: &mut Function,
    blocks: &FxHashSet<BlockId>,
    ptr: ValueId,
    term: InstId,
) {
    if is_ptr_loop_invariant(func, ptr, blocks) {
        return;
    }
    let id = def_inst_of(func, ptr).expect("validated field offset");
    let delta = ValueId::new(func.inst_raw_operands(&func.insts[id.index()])[1]);
    if !is_ptr_loop_invariant(func, delta, blocks) {
        let literal = def_inst_of(func, delta).expect("validated offset literal");
        move_inst_before(func, literal, term);
    }
    move_inst_before(func, id, term);
}

/// Emits a loop-interior merge `Phi` at the top of `bb` for `incomings` (non-backedge
/// predecessors) and appends self-referential `(p, phi_val)` entries for any inner-loop
/// backedge predecessors `(p, bb)` in `all_backedges`. Because `check_field_promotable`
/// rejects stores and barriers inside descendant loops, the promoted field and its dirty
/// flag are invariant across every inner-loop iteration.
pub(super) fn emit_loop_merge_phi(
    func: &mut Function,
    cur_cfg: &CfgInfo,
    loop_blocks: &FxHashSet<BlockId>,
    all_backedges: &FxHashSet<(BlockId, BlockId)>,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> ValueId {
    let phi_iid = emit_phi_at_top(func, bb, ty, incomings);
    let phi_val = func.insts[phi_iid.index()].result;
    let mut extra: Vec<(BlockId, ValueId)> = Vec::new();
    for &p in cur_cfg.preds(bb) {
        if loop_blocks.contains(&p)
            && all_backedges.contains(&(p, bb))
            && !extra.iter().any(|&(ep, _)| ep == p)
        {
            extra.push((p, phi_val));
        }
    }
    append_phi_incomings(func, phi_iid, &extra);
    phi_val
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        CallingConv, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, TargetSpec,
    };
    use wz_target::OptLevel;

    fn target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    fn optimize(before: &Module, fid: FuncId) -> Module {
        wz_ir::verify_module(before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target());
        LicmPass
            .run(
                after.defined_func_mut(fid).unwrap(),
                Some(before),
                &cfg,
                &mut FunctionAnalysisCache::new(),
            )
            .unwrap();
        wz_ir::verify_module(&after).unwrap();
        after
    }

    fn run(m: &Module, fid: FuncId, data: &[u8], n: i64) -> InterpStatus {
        let mut vm = Interpreter::new(m, InterpConfig::default());
        let p = vm.memory_mut().alloc_external(data, 8, true);
        vm.run(fid, &[InterpValue::Ptr(p), InterpValue::i64(n)])
            .unwrap()
            .status
    }

    fn count(f: &Function, bb: BlockId, op: Opcode) -> usize {
        f.block_insts(bb)
            .filter(|id| f.insts[id.index()].op == op)
            .count()
    }

    #[test]
    fn config_byte_in_large_optional_arm() {
        let both = ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY);
        for (flags, bytes, hoist) in [
            (both, 4, true),
            (both, 3, false),
            (ValueFlags::NO_ALIAS, 4, false),
            (ValueFlags::READ_ONLY, 4, false),
        ] {
            let mut mb = ModuleBuilder::new(target());
            let fid = mb.declare_function(
                "config_byte",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I8],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let config = fb.param(0);
            let n = fb.param(1);
            fb.add_value_flags(config, flags);
            fb.set_param_deref(0, bytes, 1);
            let [ph, hdr, read, latch, exit] = [(); 5].map(|_| fb.create_block());
            let path = [(); 15].map(|_| fb.create_block());

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let init = fb.const_zero(TypeId::I8);
            let off = fb.const_int(TypeId::I64, 3);
            let p = fb.ptr_offset(config, off);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (sum, acc) = fb.phi(TypeId::I8, &[(ph, init)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, path[0], exit);
            for pair in path.windows(2) {
                fb.switch_to_block(pair[0]);
                fb.jump(pair[1]);
            }
            fb.switch_to_block(path[14]);
            let first = fb.icmp(ICmpPred::Eq, i, zero);
            fb.branch(first, latch, read);

            fb.switch_to_block(read);
            let byte = fb.load(p, TypeId::I8, 1);
            let plus = fb.add(acc, byte);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, value) = fb.phi(TypeId::I8, &[(path[14], acc), (read, plus)]);
            let next = fb.add(i, one);
            fb.add_phi_incoming(iv, latch, next);
            fb.add_phi_incoming(sum, latch, value);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();

            let before = mb.finish();
            let after = optimize(&before, fid);
            let f = after.defined_func(fid).unwrap();
            assert_eq!(count(f, ph, Opcode::Load), usize::from(hoist));
            assert_eq!(count(f, read, Opcode::Load), usize::from(!hoist));
            for n in [0, 1, 2, 7] {
                let data = [0, 1, 2, 19];
                let expected = run(&before, fid, &data, n);
                assert!(matches!(&expected, InterpStatus::Returned(_)));
                assert_eq!(run(&after, fid, &data, n), expected);
            }
        }
    }

    enum Cursor {
        Base,
        Offset,
        EscapingEnd,
    }

    fn check_cursor(case: Cursor, cold: bool) {
        let offset = matches!(case, Cursor::Offset);
        let escape = matches!(case, Cursor::EscapingEnd);
        let mut mb = ModuleBuilder::new(target());
        let fid = mb.declare_function(
            "bytes_cursor",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let base = fb.param(0);
        let n = fb.param(1);
        fb.add_value_flags(base, ValueFlags::NO_ALIAS);
        fb.set_param_deref(0, 24, 8);
        let [entry, hdr, step, latch, done] = [(); 5].map(|_| fb.create_block());
        fb.switch_to_block(entry);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let sink = escape.then(|| {
            let slot = fb.create_slot(8, 8);
            fb.addr_of_slot(slot)
        });
        let enter = fb.icmp(ICmpPred::Ne, n, zero);
        fb.branch(enter, hdr, done);

        fb.switch_to_block(hdr);
        let (iv, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        // The base load is guaranteed even when the derived address escapes.
        let initial = (!offset).then(|| fb.load(base, TypeId::I64, 8));
        let more = fb.icmp(ICmpPred::Ult, i, n);
        fb.branch(more, step, done);

        fb.switch_to_block(step);
        let field = if offset {
            let k = fb.const_int(TypeId::I64, 16);
            fb.ptr_offset(base, k)
        } else {
            base
        };
        let pos = initial.unwrap_or_else(|| fb.load(field, TypeId::I64, 8));
        let eight = fb.const_int(TypeId::I64, 8);
        let end_ptr = fb.ptr_offset(base, eight);
        let end = fb.load(end_ptr, TypeId::I64, 8);
        if let Some(slot) = sink {
            fb.store(slot, end_ptr, 8);
        }
        let next = fb.add(pos, one);
        fb.store(field, next, 8);
        fb.jump(latch);

        fb.switch_to_block(latch);
        let inc = fb.add(i, one);
        fb.add_phi_incoming(iv, latch, inc);
        let cont = fb.icmp(ICmpPred::Ult, next, end);
        fb.branch(cont, hdr, done);

        fb.switch_to_block(done);
        let result_ptr = if offset {
            let k = fb.const_int(TypeId::I64, 16);
            fb.ptr_offset(base, k)
        } else {
            base
        };
        let result = fb.load(result_ptr, TypeId::I64, 8);
        fb.ret(&[result]);
        fb.finish();

        // A cold optional arm prevents the generic profitability filter from
        // moving either offset first. A hot arm exercises preheader reuse.
        let mut before = mb.finish();
        before.defined_func_mut(fid).unwrap().blocks[step.index()].cold = cold;
        let after = optimize(&before, fid);
        let f = after.defined_func(fid).unwrap();
        let branch = &f.insts[f.blocks[entry.index()].last_inst.index()];
        assert_eq!(branch.op, Opcode::Branch);
        let edges = f.inst_raw_operands(branch);
        assert_eq!(BlockId::new(edges[2]), done);
        let ph = BlockId::new(edges[1]);
        if escape {
            assert_eq!(count(f, hdr, Opcode::Phi), 1);
            assert_eq!(count(f, hdr, Opcode::Load), 1);
            assert_eq!(count(f, step, Opcode::Store), 2);
            if cold {
                assert_eq!(ph, hdr);
            }
        } else {
            assert_ne!(ph, hdr);
            assert!(preheader_jump_terminator(f, ph, hdr).is_some());
            assert!(count(f, ph, Opcode::Load) >= 1);
            assert!(count(f, hdr, Opcode::Phi) >= 2);
            assert_eq!(count(f, hdr, Opcode::Load), 0);
            assert_eq!(count(f, step, Opcode::Store), 0);
            if cold {
                assert_eq!(count(f, ph, Opcode::PtrOffset), usize::from(offset));
                assert_eq!(count(f, step, Opcode::Load), 1);
                assert_eq!(count(f, step, Opcode::PtrOffset), 1);
            }
        }
        let data = [2i64.to_le_bytes(), 6i64.to_le_bytes(), 3i64.to_le_bytes()].concat();
        for n in [0, 1, 2, 9] {
            let start = if offset { 3 } else { 2 };
            let expected = run(&before, fid, &data, n);
            assert_eq!(
                expected,
                InterpStatus::Returned(vec![InterpValue::i64((start + n).min(6))])
            );
            assert_eq!(run(&after, fid, &data, n), expected);
        }
    }

    #[test]
    fn promote_bytes_cursor_on_branch_entry() {
        check_cursor(Cursor::Base, true);
        check_cursor(Cursor::Offset, true);
        check_cursor(Cursor::Base, false);
    }

    #[test]
    fn stored_end_pointer_blocks_cursor_promotion() {
        check_cursor(Cursor::EscapingEnd, true);
        check_cursor(Cursor::EscapingEnd, false);
    }

    #[test]
    fn outer_loop_field_promotion_preserves_inner_loop_backedge_phi() {
        // Outer loop updates `*ptr` on one branch arm before entering an inner loop header
        // with two outer-loop predecessors and an inner backedge; `LicmPass` must include the
        // inner backedge incoming on any merge Phi inserted at the inner loop header.
        let mut mb = ModuleBuilder::new(target());
        let fid = mb.declare_function(
            "outer_inner_merge",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let ptr = fb.param(0);
        let n = fb.param(1);
        fb.add_value_flags(ptr, ValueFlags::NO_ALIAS);
        fb.set_param_deref(0, 8, 8);

        let [ph, outer_hdr, arm_store, inner_hdr, inner_latch, outer_latch, exit] =
            [(); 7].map(|_| fb.create_block());

        fb.switch_to_block(ph);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let two = fb.const_int(TypeId::I64, 2);
        fb.jump(outer_hdr);

        fb.switch_to_block(outer_hdr);
        let (oi_phi, oi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let outer_more = fb.icmp(ICmpPred::Ult, oi, n);
        fb.branch(outer_more, arm_store, exit);

        // Two paths into `inner_hdr` with different stored values in `*ptr`:
        // `arm_store` writes `cur + 1` on even iterations, or skips store via `outer_hdr`?
        // Split `arm_store` into a check + store block so `inner_hdr` has 2 outer predecessors.
        let [branch_bb, store_bb] = [(); 2].map(|_| fb.create_block());
        fb.switch_to_block(arm_store);
        let cur = fb.load(ptr, TypeId::I64, 8);
        let is_zero = fb.icmp(ICmpPred::Eq, oi, zero);
        fb.branch(is_zero, store_bb, branch_bb);

        fb.switch_to_block(store_bb);
        let next_cur = fb.add(cur, one);
        fb.store(ptr, next_cur, 8);
        fb.jump(inner_hdr);

        fb.switch_to_block(branch_bb);
        fb.jump(inner_hdr);

        fb.switch_to_block(inner_hdr);
        let (ii_phi, ii) = fb.phi(TypeId::I64, &[(store_bb, zero), (branch_bb, zero)]);
        let (isum_phi, isum) = fb.phi(TypeId::I64, &[(store_bb, acc), (branch_bb, acc)]);
        let v = fb.load(ptr, TypeId::I64, 8);
        let isum2 = fb.add(isum, v);
        let ii2 = fb.add(ii, one);
        let inner_more = fb.icmp(ICmpPred::Ult, ii2, two);
        fb.branch(inner_more, inner_latch, outer_latch);

        fb.switch_to_block(inner_latch);
        fb.add_phi_incoming(ii_phi, inner_latch, ii2);
        fb.add_phi_incoming(isum_phi, inner_latch, isum2);
        fb.jump(inner_hdr);

        fb.switch_to_block(outer_latch);
        let oi2 = fb.add(oi, one);
        fb.add_phi_incoming(oi_phi, outer_latch, oi2);
        fb.add_phi_incoming(acc_phi, outer_latch, isum2);
        fb.jump(outer_hdr);

        fb.switch_to_block(exit);
        let final_v = fb.load(ptr, TypeId::I64, 8);
        let out = fb.add(acc, final_v);
        fb.ret(&[out]);
        fb.finish();

        let before = mb.finish();
        let after = optimize(&before, fid);
        let f = after.defined_func(fid).unwrap();
        assert_eq!(count(f, inner_hdr, Opcode::Load), 0, "inner load should be promoted");
        assert!(count(f, inner_hdr, Opcode::Phi) >= 3, "inner_hdr should hold promoted value Phi");
        let data = 5i64.to_le_bytes();
        for n in [0, 1, 2, 5] {
            let expected = run(&before, fid, &data, n);
            assert!(matches!(&expected, InterpStatus::Returned(_)));
            assert_eq!(run(&after, fid, &data, n), expected);
        }
    }

    #[test]
    fn hoists_noalias_param_load_when_saved_only_to_exit_read_seh_slot() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let drop_fid = mb.declare_extern(
            "drop_elem",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "extend_like",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let dst_holder = fb.param(0);
        let elem = fb.param(1);
        let n = fb.param(2);
        fb.add_value_flags(dst_holder, ValueFlags::NO_ALIAS);
        fb.add_value_flags(elem, ValueFlags::NO_ALIAS);
        fb.set_param_deref(1, 8, 8);
        let seh_slot = fb.create_slot(8, 8);

        let [entry, hdr, exit] = [(); 3].map(|_| fb.create_block());
        fb.switch_to_block(entry);
        let slot_ptr = fb.addr_of_slot(seh_slot);
        // Mirrors Win64 SEH drop-slot capture: `elem` is saved into a local slot only read on exit.
        fb.store(slot_ptr, elem, 8);
        let dst_buf = fb.load(dst_holder, TypeId::PTR, 8);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let eight = fb.const_int(TypeId::I64, 8);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let v = fb.load(elem, TypeId::I64, 8);
        let off = fb.mul(i, eight);
        let p = fb.ptr_offset(dst_buf, off);
        fb.store(p, v, 8);
        let acc2 = fb.add(acc, v);
        let i2 = fb.add(i, one);
        fb.add_phi_incoming(i_phi, hdr, i2);
        fb.add_phi_incoming(acc_phi, hdr, acc2);
        let more = fb.icmp(ICmpPred::Ult, i2, n);
        fb.branch(more, hdr, exit);

        fb.switch_to_block(exit);
        let saved = fb.load(slot_ptr, TypeId::PTR, 8);
        fb.call(drop_fid, &[saved], TypeId::VOID, None, None);
        fb.ret(&[acc2]);
        fb.finish();

        let before = mb.finish();
        let after = optimize(&before, fid);
        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            count(f, hdr, Opcode::Load),
            0,
            "load from NO_ALIAS param saved only to exit-read slot should hoist out of loop"
        );
        assert!(count(f, entry, Opcode::Load) >= 2);
    }

    #[test]
    fn promotes_nested_cursor_slot_when_sibling_branch_escapes_slot() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let escape_fn = mb.declare_extern(
            "consume_cursor_ref",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "parse_host_like",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let start = fb.param(0);
        let end = fb.param(1);
        let count_n = fb.param(2);
        let take_slow = fb.param(3);
        let cur_slot = fb.create_slot(8, 8);
        let holder_slot = fb.create_slot(8, 8);

        let [entry, slow, pre, outer_hdr, inner_hdr, b1, b2, inner_join, outer_latch, exit] =
            [(); 10].map(|_| fb.create_block());

        fb.switch_to_block(entry);
        let cur_p = fb.addr_of_slot(cur_slot);
        let hold_p = fb.addr_of_slot(holder_slot);
        fb.store(cur_p, start, 8);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c128 = fb.const_int(TypeId::I8, 128);
        let c_tab = fb.const_int(TypeId::I8, 9);
        fb.branch(take_slow, slow, pre);

        // Disjoint sibling branch escapes `cur_slot` by storing its address into `holder_slot`.
        fb.switch_to_block(slow);
        fb.store(hold_p, cur_p, 8);
        fb.call(escape_fn, &[hold_p], TypeId::VOID, None, None);
        fb.jump(exit);

        fb.switch_to_block(pre);
        let nonzero = fb.icmp(ICmpPred::Ne, count_n, c0);
        fb.branch(nonzero, outer_hdr, exit);

        fb.switch_to_block(outer_hdr);
        let (rem_phi, rem) = fb.phi(TypeId::I64, &[(pre, count_n)]);
        let cur0 = fb.load(cur_p, TypeId::PTR, 8);
        let at_eof0 = fb.icmp(ICmpPred::Eq, cur0, end);
        fb.branch(at_eof0, exit, inner_hdr);

        fb.switch_to_block(inner_hdr);
        let (in_cur_phi, in_cur) = fb.phi(TypeId::PTR, &[(outer_hdr, cur0)]);
        let next1 = fb.ptr_offset(in_cur, c1);
        fb.store(cur_p, next1, 8);
        let ch = fb.load(in_cur, TypeId::I8, 1);
        let is_ascii = fb.icmp(ICmpPred::Ult, ch, c128);
        fb.branch(is_ascii, b1, b2);

        fb.switch_to_block(b1);
        fb.jump(inner_join);

        fb.switch_to_block(b2);
        let next2 = fb.ptr_offset(next1, c1);
        fb.store(cur_p, next2, 8);
        fb.jump(inner_join);

        fb.switch_to_block(inner_join);
        let (_, adv) = fb.phi(TypeId::PTR, &[(b1, next1), (b2, next2)]);
        let is_tab = fb.icmp(ICmpPred::Eq, ch, c_tab);
        let more_in = fb.icmp(ICmpPred::Ne, adv, end);
        let skip_again = fb.binop(Opcode::And, wz_ir::InstFlags::NONE, is_tab, more_in);
        fb.add_phi_incoming(in_cur_phi, inner_join, adv);
        fb.branch(skip_again, inner_hdr, outer_latch);

        fb.switch_to_block(outer_latch);
        let rem_next = fb.sub(rem, c1);
        fb.add_phi_incoming(rem_phi, outer_latch, rem_next);
        let more_out = fb.icmp(ICmpPred::Ne, rem_next, c0);
        fb.branch(more_out, outer_hdr, exit);

        fb.switch_to_block(exit);
        let fin = fb.load(cur_p, TypeId::PTR, 8);
        let fin_i = fb.cast(Opcode::PtrToInt, fin, TypeId::I64);
        let st_i = fb.cast(Opcode::PtrToInt, start, TypeId::I64);
        let diff = fb.sub(fin_i, st_i);
        let _ = c2;
        fb.ret(&[diff]);
        fb.finish();

        let before = mb.finish();
        let after = optimize(&before, fid);
        let f = after.defined_func(fid).unwrap();
        assert_eq!(count(f, inner_hdr, Opcode::Store), 0, "inner_hdr cursor store should sink");
        assert_eq!(count(f, b2, Opcode::Store), 0, "b2 cursor store should sink");
        assert_eq!(count(f, outer_hdr, Opcode::Load), 0, "outer_hdr cursor load should promote");

        // Verify interpreter parity on fast path with tabs + ASCII + multi-byte bytes.
        let bytes = b"a\t\tb\x80xc\td";
        let eval = |m: &Module, n: i64| {
            let mut interp = Interpreter::new(m, InterpConfig::default());
            let base = interp.memory_mut().alloc_external(bytes, 1, false);
            let end_p = wz_ir::Pointer {
                alloc: base.alloc,
                offset: base.offset + bytes.len() as i64,
            };
            interp
                .run(
                    fid,
                    &[
                        InterpValue::Ptr(base),
                        InterpValue::Ptr(end_p),
                        InterpValue::i64(n),
                        InterpValue::bool_val(false),
                    ],
                )
                .unwrap()
                .status
        };
        for n in [0i64, 1, 2, 3, 4, 10] {
            let exp = eval(&before, n);
            assert!(matches!(&exp, InterpStatus::Returned(_)));
            assert_eq!(eval(&after, n), exp);
        }
    }
}
