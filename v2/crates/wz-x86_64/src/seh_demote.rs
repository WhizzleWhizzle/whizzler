use super::*;

/// Computes `(reachable_from_catchret, common_resume_dom)` over blocks of `scope_color`
/// (`None` = root parent function, `Some(pad)` = enclosing funclet).
///
/// `common_resume_dom[b] == Some(R)` guarantees that `R` is a `CatchRet` target dominating
/// `b` in `scope_color`'s CFG with no other `CatchRet` target on any path from `R` to `b`, so
/// a single reload at `R`'s entry serves every use and internal Phi edge in `R`'s region.
pub(super) fn compute_catchret_common_regions_for_scope(
    num_blocks: usize,
    scope_color: Color,
    entry_bb: BlockId,
    analysis: &SehAnalysis,
    scope_succs: &FxHashMap<BlockId, Vec<BlockId>>,
    reachable_from_catchret: &mut [bool],
    common_resume_dom: &mut [Option<BlockId>],
) {
    if num_blocks == 0 || entry_bb.index() >= num_blocks {
        return;
    }
    let scope_targets: FxHashSet<BlockId> = analysis
        .catch_ret_targets
        .iter()
        .copied()
        .filter(|&t| {
            t.index() < num_blocks
                && analysis.block_color.get(t.index()).copied().flatten() == Some(scope_color)
        })
        .collect();
    if scope_targets.is_empty() {
        return;
    }

    let mut work: Vec<BlockId> = scope_targets.iter().copied().collect();
    for &t in &work {
        reachable_from_catchret[t.index()] = true;
    }
    while let Some(bb) = work.pop() {
        if let Some(succs) = scope_succs.get(&bb) {
            for &s in succs {
                if s.index() < num_blocks && !reachable_from_catchret[s.index()] {
                    reachable_from_catchret[s.index()] = true;
                    work.push(s);
                }
            }
        }
    }

    let mut reachable_scope = vec![false; num_blocks];
    let mut p_work = vec![entry_bb];
    reachable_scope[entry_bb.index()] = true;
    while let Some(bb) = p_work.pop() {
        if let Some(succs) = scope_succs.get(&bb) {
            for &s in succs {
                if s.index() < num_blocks && !reachable_scope[s.index()] {
                    reachable_scope[s.index()] = true;
                    p_work.push(s);
                }
            }
        }
    }
    let mut scope_preds: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    for (&u, succs) in scope_succs {
        if u.index() < num_blocks && reachable_scope[u.index()] {
            for &v in succs {
                if v.index() < num_blocks && reachable_scope[v.index()] {
                    scope_preds[v.index()].push(u);
                }
            }
        }
    }

    #[derive(Copy, Clone, Eq, PartialEq)]
    enum DomState {
        Uninit,
        Single(BlockId),
        Mixed,
    }
    let mut state = vec![DomState::Uninit; num_blocks];
    state[entry_bb.index()] = if scope_targets.contains(&entry_bb) {
        DomState::Single(entry_bb)
    } else {
        DomState::Mixed
    };
    for &t in &scope_targets {
        if reachable_scope[t.index()] {
            state[t.index()] = DomState::Single(t);
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..num_blocks {
            if bi == entry_bb.index() || !reachable_scope[bi] {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            if scope_targets.contains(&bb) {
                continue;
            }
            let mut next = DomState::Uninit;
            for &p in &scope_preds[bi] {
                next = match (next, state[p.index()]) {
                    (DomState::Uninit, s) | (s, DomState::Uninit) => s,
                    (DomState::Single(a), DomState::Single(b)) if a == b => DomState::Single(a),
                    _ => DomState::Mixed,
                };
                if next == DomState::Mixed {
                    break;
                }
            }
            if next != state[bi] {
                state[bi] = next;
                changed = true;
            }
        }
    }

    for (slot, &st) in common_resume_dom.iter_mut().zip(&state) {
        if let DomState::Single(r) = st {
            *slot = Some(r);
        }
    }
}

pub(super) fn compute_catchret_live_ins_for_scope(
    func: &Function,
    scope_color: Color,
    analysis: &SehAnalysis,
    scope_succs: &FxHashMap<BlockId, Vec<BlockId>>,
) -> FxHashSet<ValueId> {
    let scope_targets: Vec<BlockId> = analysis
        .catch_ret_targets
        .iter()
        .copied()
        .filter(|&t| {
            t.index() < func.blocks.len()
                && analysis.block_color.get(t.index()).copied().flatten() == Some(scope_color)
        })
        .collect();
    if scope_targets.is_empty() {
        return FxHashSet::default();
    }

    let scope_blocks: Vec<BlockId> = (0..func.blocks.len())
        .map(BlockId::from_usize)
        .filter(|&bb| {
            analysis.block_color[bb.index()] == Some(scope_color)
                && !analysis.catch_switches.contains_key(&bb)
        })
        .collect();

    let mut defs: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut phi_defs: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut uses: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    let mut phi_edge_uses: FxHashMap<(BlockId, BlockId), Vec<ValueId>> = FxHashMap::default();

    for &bb in &scope_blocks {
        let mut b_defs = FxHashSet::default();
        let mut b_pdefs = FxHashSet::default();
        let mut b_uses = FxHashSet::default();
        if scope_color.is_none() && bb == BlockId::new(0) {
            for &p in &func.params {
                b_defs.insert(p);
            }
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                for (pred, v) in func.phi_incomings(&inst) {
                    phi_edge_uses.entry((pred, bb)).or_default().push(v);
                }
                if inst.result.is_valid() {
                    b_pdefs.insert(inst.result);
                    b_defs.insert(inst.result);
                }
            } else {
                for (_, v, _) in iter_value_uses(func, &inst) {
                    if !b_defs.contains(&v) {
                        b_uses.insert(v);
                    }
                }
                if inst.result.is_valid() {
                    b_defs.insert(inst.result);
                }
            }
        }
        defs.insert(bb, b_defs);
        phi_defs.insert(bb, b_pdefs);
        uses.insert(bb, b_uses);
    }

    let mut live_in: FxHashMap<BlockId, FxHashSet<ValueId>> = FxHashMap::default();
    for &bb in &scope_blocks {
        live_in.insert(bb, uses[&bb].clone());
    }

    let mut changed = true;
    while changed {
        changed = false;
        for &bb in scope_blocks.iter().rev() {
            let mut new_in = uses[&bb].clone();
            let b_defs = &defs[&bb];
            if let Some(succs) = scope_succs.get(&bb) {
                for &s in succs {
                    if let Some(s_in) = live_in.get(&s) {
                        let s_pdefs = &phi_defs[&s];
                        for &v in s_in {
                            if !s_pdefs.contains(&v) && !b_defs.contains(&v) {
                                new_in.insert(v);
                            }
                        }
                    }
                    if let Some(p_uses) = phi_edge_uses.get(&(bb, s)) {
                        for &v in p_uses {
                            if !b_defs.contains(&v) {
                                new_in.insert(v);
                            }
                        }
                    }
                }
            }
            let cur = live_in.get_mut(&bb).unwrap();
            if new_in.len() != cur.len() || new_in.iter().any(|v| !cur.contains(v)) {
                *cur = new_in;
                changed = true;
            }
        }
    }

    let mut result = FxHashSet::default();
    for &t in &scope_targets {
        if let Some(li) = live_in.get(&t) {
            result.extend(li.iter().copied());
        }
    }
    result
}

/// Computes `(scope_catchret_live_in, reachable_from_catchret, common_resume_dom)` across
/// root (`Color = None`) and every funclet scope that owns `CatchRet` target blocks.
#[allow(clippy::type_complexity)]
pub(super) fn compute_all_scope_catchret_info(
    func: &Function,
    analysis: &SehAnalysis,
    scope_succs_map: &FxHashMap<Color, FxHashMap<BlockId, Vec<BlockId>>>,
) -> (
    FxHashMap<Color, FxHashSet<ValueId>>,
    Vec<bool>,
    Vec<Option<BlockId>>,
) {
    let num_blocks = func.blocks.len();
    let mut scope_live_in: FxHashMap<Color, FxHashSet<ValueId>> = FxHashMap::default();
    let mut reachable_from_catchret = vec![false; num_blocks];
    let mut common_resume_dom = vec![None; num_blocks];

    if let Some(root_succs) = scope_succs_map.get(&None) {
        let li = compute_catchret_live_ins_for_scope(func, None, analysis, root_succs);
        if !li.is_empty() {
            scope_live_in.insert(None, li);
        }
        compute_catchret_common_regions_for_scope(
            num_blocks,
            None,
            BlockId::new(0),
            analysis,
            root_succs,
            &mut reachable_from_catchret,
            &mut common_resume_dom,
        );
    }

    for fi in &analysis.funclets {
        let col = Some(fi.pad_val);
        if let Some(f_succs) = scope_succs_map.get(&col) {
            let li = compute_catchret_live_ins_for_scope(func, col, analysis, f_succs);
            if !li.is_empty() {
                scope_live_in.insert(col, li);
            }
            compute_catchret_common_regions_for_scope(
                num_blocks,
                col,
                fi.entry_bb,
                analysis,
                f_succs,
                &mut reachable_from_catchret,
                &mut common_resume_dom,
            );
        }
    }

    (scope_live_in, reachable_from_catchret, common_resume_dom)
}

/// Definition metadata for one SSA `ValueId` during SEH analysis and demotion.
#[derive(Copy, Clone, Debug)]
pub(super) struct ValueDefInfo {
    pub(super) def_color: Color,
    pub(super) raw_def_block: BlockId,
    pub(super) effective_def_block: BlockId,
    pub(super) def_inst: Option<InstId>,
}

/// Maps every `ValueId` -> [`ValueDefInfo`].
/// For `Opcode::Invoke`, the result becomes live at `normal_bb`, so `effective_def_block` is
/// `normal_bb` while `raw_def_block` is the block containing `Invoke`.
pub(super) fn build_value_def_info(
    func: &Function,
    analysis: &SehAnalysis,
) -> Vec<ValueDefInfo> {
    let default_info = ValueDefInfo {
        def_color: None,
        raw_def_block: BlockId::new(0),
        effective_def_block: BlockId::new(0),
        def_inst: None,
    };
    let mut def_info = vec![default_info; func.values.len()];
    for (vi, vm) in func.values.iter().enumerate() {
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            def_info[vi] = default_info;
        } else {
            let iid = InstId::new(vm.def);
            if let Some(link) = func.inst_links.get(iid.index())
                && link.block.is_valid()
            {
                let bb = link.block;
                let inst = func.insts[iid.index()];
                let effective_bb = if inst.op == Opcode::Invoke {
                    func.inst_raw_operands(&inst)
                        .first()
                        .copied()
                        .map(BlockId::new)
                        .unwrap_or(bb)
                } else {
                    bb
                };
                let col = analysis.block_color[effective_bb.index()].flatten();
                def_info[vi] = ValueDefInfo {
                    def_color: col,
                    raw_def_block: bb,
                    effective_def_block: effective_bb,
                    def_inst: Some(iid),
                };
            }
        }
    }
    def_info
}

fn is_cross_scope_or_catchret_use(
    val: ValueId,
    use_bb: BlockId,
    use_color: Color,
    phi_pred: Option<BlockId>,
    def_info: &[ValueDefInfo],
    reachable_from_catchret: &[bool],
    scope_catchret_live_in: &FxHashMap<Color, FxHashSet<ValueId>>,
) -> bool {
    let info = def_info[val.index()];
    let cross_color = info.def_color != use_color;
    let same_def_block = match phi_pred {
        Some(pbb) => pbb == info.raw_def_block || pbb == info.effective_def_block,
        None => use_bb == info.effective_def_block,
    };
    let check_bb = phi_pred.unwrap_or(use_bb);
    let in_resume_region = reachable_from_catchret
        .get(use_bb.index())
        .copied()
        .unwrap_or(false)
        || reachable_from_catchret
            .get(check_bb.index())
            .copied()
            .unwrap_or(false);
    let catchret_boundary = in_resume_region
        && scope_catchret_live_in
            .get(&use_color)
            .is_some_and(|li| li.contains(&val))
        && !same_def_block;
    cross_color || catchret_boundary
}

fn is_pure_aggregate_const(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison
    )
}

fn emit_scalar_const_in_bb0(
    func: &mut Function,
    op: Opcode,
    ty: TypeId,
    cache: &mut FxHashMap<(Opcode, TypeId), ValueId>,
) -> ValueId {
    if let Some(&v) = cache.get(&(op, ty)) {
        return v;
    }
    let insert_pt = first_body_inst_of(func, BlockId::new(0));
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), ty, ValueFlags::NONE);
    func.insert_inst_before(
        insert_pt,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    cache.insert((op, ty), vid);
    vid
}

fn emit_extract_result_before(
    func: &mut Function,
    before: InstId,
    src_val: ValueId,
    idx: u16,
    elem_ty: TypeId,
) -> ValueId {
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), elem_ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[src_val.raw()]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ExtractResult,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux: idx,
        },
    );
    vid
}

fn hoist_extract_after_def(
    func: &mut Function,
    def_info: &[ValueDefInfo],
    src_val: ValueId,
    idx: u16,
    elem_ty: TypeId,
    hoisted: &mut FxHashMap<(ValueId, u16), ValueId>,
    pure_const_cache: &mut FxHashMap<(Opcode, TypeId), ValueId>,
) -> ValueId {
    if let Some(&cached) = hoisted.get(&(src_val, idx)) {
        return cached;
    }
    let info = def_info[src_val.index()];
    if let Some(di) = info.def_inst {
        let d_op = func.insts[di.index()].op;
        if is_pure_aggregate_const(d_op) {
            let v = emit_scalar_const_in_bb0(func, d_op, elem_ty, pure_const_cache);
            hoisted.insert((src_val, idx), v);
            return v;
        }
    }
    let insert_pt = match info.def_inst {
        None => first_body_inst_of(func, BlockId::new(0)),
        Some(di) => {
            let d_op = func.insts[di.index()].op;
            if d_op == Opcode::Phi {
                first_body_inst_of(func, info.raw_def_block)
            } else if d_op == Opcode::Invoke {
                first_body_inst_of(func, info.effective_def_block)
            } else {
                let next = func.inst_links[di.index()].next;
                if next.is_valid() {
                    next
                } else {
                    func.blocks[info.raw_def_block.index()].last_inst
                }
            }
        }
    };
    let vid = emit_extract_result_before(func, insert_pt, src_val, idx, elem_ty);
    hoisted.insert((src_val, idx), vid);
    vid
}

fn rewrite_phi_pred_block(func: &mut Function, phi_bb: BlockId, old_pred: BlockId, new_pred: BlockId) {
    let phis: Vec<InstId> = func
        .block_insts(phi_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in phis {
        let mut words = func.inst_raw_operands(&func.insts[phi_id.index()]).to_vec();
        let mut changed = false;
        let mut i = 0;
        while i + 1 < words.len() {
            if words[i] == old_pred.raw() {
                words[i] = new_pred.raw();
                changed = true;
            }
            i += 2;
        }
        if changed {
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[phi_id.index()].ops_start = ops_start;
            func.insts[phi_id.index()].ops_len = ops_len;
        }
    }
}

/// Scalarizes cross-scope / EH-boundary pair `Phi` and `Select` instructions and hoists
/// cross-scope / `CatchRet`-boundary `ExtractResult` instructions on pair types (`(ptr, i64)`,
/// `(i64, i1)`, `(i128, i1)`, etc.), 3/4-element multi-return types, and multi-output
/// `InlineAsm` (`TypeId::TOKEN`) results into plain scalar/vector SSA values at their def site.
///
/// Intra-scope pair values (such as hot-loop `AddCarry` chains) are never touched, preserving
/// all release-mode codegen optimizations.
pub(super) fn scalarize_seh_pairs_and_multi(
    func: &mut Function,
    analysis: &mut SehAnalysis,
) -> Result<(), CodegenError> {
    let build_scope_map = |f: &Function, a: &SehAnalysis| {
        let mut map: FxHashMap<Color, FxHashMap<BlockId, Vec<BlockId>>> = FxHashMap::default();
        map.insert(None, compute_scope_succs(f, a, None));
        for fi in &a.funclets {
            let col = Some(fi.pad_val);
            map.insert(col, compute_scope_succs(f, a, col));
        }
        map
    };

    let scope_succs_map = build_scope_map(func, analysis);
    let (scope_catchret_live_in, reachable_from_catchret, _) =
        compute_all_scope_catchret_info(func, analysis, &scope_succs_map);
    let def_info = build_value_def_info(func, analysis);

    // Phase A: Find pair-typed `Phi` / `Select` instructions that must be scalarized.
    let mut eh_phi_blocks: FxHashSet<BlockId> = analysis.catch_ret_targets.clone();
    for &cs_bb in analysis.catch_switches.keys() {
        eh_phi_blocks.insert(cs_bb);
    }
    for fi in &analysis.funclets {
        eh_phi_blocks.insert(fi.entry_bb);
    }

    let mut to_scalarize: FxHashSet<InstId> = FxHashSet::default();
    let mut pair_phi_or_select: Vec<(BlockId, Color, InstId)> = Vec::new();
    for (bi, color_slot) in analysis
        .block_color
        .iter()
        .enumerate()
        .take(func.blocks.len())
    {
        let Some(use_color) = *color_slot else {
            continue;
        };
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Phi | Opcode::Select) || !inst.result.is_valid() {
                continue;
            }
            if func
                .value_type(inst.result)
                .is_none_or(|t| t.pair_elements().is_none())
            {
                continue;
            }
            pair_phi_or_select.push((bb, use_color, iid));
            let must_seed = (inst.op == Opcode::Phi && eh_phi_blocks.contains(&bb))
                || iter_value_uses(func, &inst).into_iter().any(|(_, val, phi_pred)| {
                    func.value_type(val)
                        .is_some_and(|t| t.pair_elements().is_some())
                        && is_cross_scope_or_catchret_use(
                            val,
                            bb,
                            use_color,
                            phi_pred,
                            &def_info,
                            &reachable_from_catchret,
                            &scope_catchret_live_in,
                        )
                });
            if must_seed {
                to_scalarize.insert(iid);
            }
        }
    }

    // Forward closure: any pair `Phi`/`Select` consuming a scalarized pair must also scalarize.
    let mut changed = !to_scalarize.is_empty();
    while changed {
        changed = false;
        for &(_, _, iid) in &pair_phi_or_select {
            if to_scalarize.contains(&iid) {
                continue;
            }
            let inst = func.insts[iid.index()];
            let consumes_scalarized = iter_value_uses(func, &inst).into_iter().any(|(_, val, _)| {
                def_info
                    .get(val.index())
                    .and_then(|d| d.def_inst)
                    .is_some_and(|di| to_scalarize.contains(&di))
            });
            if consumes_scalarized {
                to_scalarize.insert(iid);
                changed = true;
            }
        }
    }

    let mut hoisted_extracts: FxHashMap<(ValueId, u16), ValueId> = FxHashMap::default();
    let mut pure_const_cache: FxHashMap<(Opcode, TypeId), ValueId> = FxHashMap::default();

    let did_phase_a = !to_scalarize.is_empty();
    if did_phase_a {
        // Verify every reachable consumer of a scalarized pair value is `ExtractResult` or
        // another scalarized `Phi`/`Select`.
        let scalarized_vals: FxHashSet<ValueId> = to_scalarize
            .iter()
            .map(|&iid| func.insts[iid.index()].result)
            .collect();
        for (bi, color_slot) in analysis
            .block_color
            .iter()
            .enumerate()
            .take(func.blocks.len())
        {
            if color_slot.is_none() {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                if to_scalarize.contains(&iid) {
                    continue;
                }
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::ExtractResult {
                    continue;
                }
                for (_, val, _) in iter_value_uses(func, &inst) {
                    if scalarized_vals.contains(&val) {
                        let ty = func.value_type(val).unwrap_or(TypeId::VOID);
                        return Err(CodegenError::unsupported(&format!(
                            "cross-scope SEH demotion of pair type {ty} used by {}",
                            inst.op.as_str()
                        )));
                    }
                }
            }
        }

        let mut sorted_scalarize: Vec<InstId> = to_scalarize.into_iter().collect();
        sorted_scalarize.sort_unstable_by_key(|id| id.raw());

        // Pre-allocate scalar instruction shells `(iid0, iid1)` and values `(v0, v1)` so cycles
        // among pair `Phi`s resolve cleanly in one pass.
        let mut scalarized: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default();
        let mut scalar_insts: FxHashMap<InstId, (InstId, InstId)> = FxHashMap::default();
        for &iid in &sorted_scalarize {
            let orig = func.insts[iid.index()];
            let (t0, t1) = func
                .value_type(orig.result)
                .and_then(|t| t.pair_elements())
                .ok_or_else(|| {
                    CodegenError::new("wz-x86_64: expected pair type during SEH scalarization".into())
                })?;
            let iid0 = InstId::from_usize(func.insts.len());
            let v0 = func.alloc_value(iid0.raw(), t0, ValueFlags::NONE);
            func.insert_inst_before(
                iid,
                Inst {
                    op: orig.op,
                    flags: InstFlags::NONE,
                    result: v0,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
            );
            let iid1 = InstId::from_usize(func.insts.len());
            let v1 = func.alloc_value(iid1.raw(), t1, ValueFlags::NONE);
            func.insert_inst_before(
                iid,
                Inst {
                    op: orig.op,
                    flags: InstFlags::NONE,
                    result: v1,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
            );
            scalarized.insert(orig.result, (v0, v1));
            scalar_insts.insert(iid, (iid0, iid1));
        }

        let mut invoke_splits: FxHashMap<(BlockId, BlockId), BlockId> = FxHashMap::default();

        for &iid in &sorted_scalarize {
            let orig = func.insts[iid.index()];
            let (iid0, iid1) = scalar_insts[&iid];
            let orig_bb = func.inst_links[iid.index()].block;
            let (t0, t1) = func
                .value_type(orig.result)
                .and_then(|t| t.pair_elements())
                .unwrap();

            if orig.op == Opcode::Phi {
                let incomings = func.phi_incomings(&orig);
                let mut words0: Vec<u32> = Vec::with_capacity(incomings.len() * 2);
                let mut words1: Vec<u32> = Vec::with_capacity(incomings.len() * 2);

                for (pred_bb, in_val) in incomings {
                    let mut actual_pred = invoke_splits
                        .get(&(pred_bb, orig_bb))
                        .copied()
                        .unwrap_or(pred_bb);

                    let (e0, e1) = if let Some(&pair) = scalarized.get(&in_val) {
                        pair
                    } else {
                        let info = def_info[in_val.index()];
                        let is_direct_invoke_edge = info.def_inst.is_some_and(|di| {
                            func.insts[di.index()].op == Opcode::Invoke
                                && info.raw_def_block == pred_bb
                                && info.effective_def_block == orig_bb
                        });
                        if is_direct_invoke_edge {
                            let split_bb = if let Some(&sb) = invoke_splits.get(&(pred_bb, orig_bb)) {
                                sb
                            } else {
                                let sb = func.create_block();
                                let pred_color = analysis.block_color[pred_bb.index()];
                                analysis.block_color.push(pred_color);
                                let (j_start, j_len) = func.push_operands(&[orig_bb.raw()]);
                                func.append_inst(
                                    sb,
                                    Inst {
                                        op: Opcode::Jump,
                                        flags: InstFlags::NONE,
                                        result: ValueId::INVALID,
                                        ops_start: j_start,
                                        ops_len: j_len,
                                        aux: 0,
                                    },
                                );
                                let term = func.blocks[pred_bb.index()].last_inst;
                                let mut ops =
                                    func.inst_raw_operands(&func.insts[term.index()]).to_vec();
                                ops[0] = sb.raw();
                                let (new_start, new_len) = func.push_operands(&ops);
                                func.insts[term.index()].ops_start = new_start;
                                func.insts[term.index()].ops_len = new_len;
                                invoke_splits.insert((pred_bb, orig_bb), sb);
                                sb
                            };
                            actual_pred = split_bb;
                            let jmp_term = func.blocks[split_bb.index()].last_inst;
                            let e0 = if let Some(&c) = hoisted_extracts.get(&(in_val, 0)) {
                                c
                            } else {
                                let v = emit_extract_result_before(func, jmp_term, in_val, 0, t0);
                                hoisted_extracts.insert((in_val, 0), v);
                                v
                            };
                            let e1 = if let Some(&c) = hoisted_extracts.get(&(in_val, 1)) {
                                c
                            } else {
                                let v = emit_extract_result_before(func, jmp_term, in_val, 1, t1);
                                hoisted_extracts.insert((in_val, 1), v);
                                v
                            };
                            (e0, e1)
                        } else {
                            let e0 = hoist_extract_after_def(
                                func,
                                &def_info,
                                in_val,
                                0,
                                t0,
                                &mut hoisted_extracts,
                                &mut pure_const_cache,
                            );
                            let e1 = hoist_extract_after_def(
                                func,
                                &def_info,
                                in_val,
                                1,
                                t1,
                                &mut hoisted_extracts,
                                &mut pure_const_cache,
                            );
                            (e0, e1)
                        }
                    };
                    words0.push(actual_pred.raw());
                    words0.push(e0.raw());
                    words1.push(actual_pred.raw());
                    words1.push(e1.raw());
                }

                let (s0, l0) = func.push_operands(&words0);
                func.insts[iid0.index()].ops_start = s0;
                func.insts[iid0.index()].ops_len = l0;
                let (s1, l1) = func.push_operands(&words1);
                func.insts[iid1.index()].ops_start = s1;
                func.insts[iid1.index()].ops_len = l1;
            } else {
                // `Opcode::Select(cond, t_val, f_val)`
                let raw_ops = func.inst_raw_operands(&orig).to_vec();
                let cond_raw = raw_ops[0];
                let t_val = ValueId::new(raw_ops[1]);
                let f_val = ValueId::new(raw_ops[2]);

                let (tv0, tv1) = if let Some(&p) = scalarized.get(&t_val) {
                    p
                } else {
                    (
                        hoist_extract_after_def(
                            func,
                            &def_info,
                            t_val,
                            0,
                            t0,
                            &mut hoisted_extracts,
                            &mut pure_const_cache,
                        ),
                        hoist_extract_after_def(
                            func,
                            &def_info,
                            t_val,
                            1,
                            t1,
                            &mut hoisted_extracts,
                            &mut pure_const_cache,
                        ),
                    )
                };
                let (fv0, fv1) = if let Some(&p) = scalarized.get(&f_val) {
                    p
                } else {
                    (
                        hoist_extract_after_def(
                            func,
                            &def_info,
                            f_val,
                            0,
                            t0,
                            &mut hoisted_extracts,
                            &mut pure_const_cache,
                        ),
                        hoist_extract_after_def(
                            func,
                            &def_info,
                            f_val,
                            1,
                            t1,
                            &mut hoisted_extracts,
                            &mut pure_const_cache,
                        ),
                    )
                };

                let (s0, l0) = func.push_operands(&[cond_raw, tv0.raw(), fv0.raw()]);
                func.insts[iid0.index()].ops_start = s0;
                func.insts[iid0.index()].ops_len = l0;
                let (s1, l1) = func.push_operands(&[cond_raw, tv1.raw(), fv1.raw()]);
                func.insts[iid1.index()].ops_start = s1;
                func.insts[iid1.index()].ops_len = l1;
            }
        }

        // Update any sibling Phis in blocks whose `Invoke -> Phi` normal edge was split.
        for ((old_pred, phi_bb), split_bb) in invoke_splits {
            rewrite_phi_pred_block(func, phi_bb, old_pred, split_bb);
        }

        // Replace every `ExtractResult` on a scalarized pair value and unlink both instructions.
        let mut extracts_to_replace: Vec<(InstId, ValueId, ValueId)> = Vec::new();
        for (bi, color_slot) in analysis
            .block_color
            .iter()
            .enumerate()
            .take(func.blocks.len())
        {
            if color_slot.is_none() {
                continue;
            }
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::ExtractResult
                    && let Some(&src_raw) = func.inst_raw_operands(&inst).first()
                    && let Some(&(v0, v1)) = scalarized.get(&ValueId::new(src_raw))
                {
                    let repl = if inst.aux == 0 { v0 } else { v1 };
                    extracts_to_replace.push((iid, inst.result, repl));
                }
            }
        }
        for (ex_iid, old_res, repl) in extracts_to_replace {
            replace_all_uses(func, old_res, repl);
            func.unlink_inst(ex_iid);
        }
        for iid in sorted_scalarize {
            func.unlink_inst(iid);
        }
    }

    // Phase B: Hoist any remaining cross-scope / CatchRet-boundary `ExtractResult` on a pair,
    // 3/4-element multi-return, or multi-output `InlineAsm` (`TypeId::TOKEN`) to its def site.
    let (scope_catchret_live_in, reachable_from_catchret, def_info) = if did_phase_a {
        let sm = build_scope_map(func, analysis);
        let (li, reach, _) = compute_all_scope_catchret_info(func, analysis, &sm);
        let di = build_value_def_info(func, analysis);
        (li, reach, di)
    } else {
        (scope_catchret_live_in, reachable_from_catchret, def_info)
    };

    let mut extracts_to_hoist: Vec<(InstId, ValueId, ValueId, u16, TypeId)> = Vec::new();
    for (bi, color_slot) in analysis
        .block_color
        .iter()
        .enumerate()
        .take(func.blocks.len())
    {
        let Some(use_color) = *color_slot else {
            continue;
        };
        let use_bb = BlockId::from_usize(bi);
        if analysis.catch_switches.contains_key(&use_bb) {
            continue;
        }
        for iid in func.block_insts(use_bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ExtractResult || !inst.result.is_valid() {
                continue;
            }
            let Some(&src_raw) = func.inst_raw_operands(&inst).first() else {
                continue;
            };
            let src_val = ValueId::new(src_raw);
            let Some(src_ty) = func.value_type(src_val) else {
                continue;
            };
            let is_asm_token = src_ty.is_token()
                && def_info
                    .get(src_val.index())
                    .and_then(|d| d.def_inst)
                    .is_some_and(|di| func.insts[di.index()].op == Opcode::InlineAsm);
            if src_ty.pair_elements().is_none()
                && src_ty.multi_elements().is_none()
                && !is_asm_token
            {
                continue;
            }
            if !is_cross_scope_or_catchret_use(
                src_val,
                use_bb,
                use_color,
                None,
                &def_info,
                &reachable_from_catchret,
                &scope_catchret_live_in,
            ) {
                continue;
            }
            let res_ty = func.value_type(inst.result).unwrap_or(TypeId::VOID);
            extracts_to_hoist.push((iid, inst.result, src_val, inst.aux, res_ty));
        }
    }

    for (ex_iid, old_res, src_val, idx, res_ty) in extracts_to_hoist {
        let hoisted = hoist_extract_after_def(
            func,
            &def_info,
            src_val,
            idx,
            res_ty,
            &mut hoisted_extracts,
            &mut pure_const_cache,
        );
        replace_all_uses(func, old_res, hoisted);
        func.unlink_inst(ex_iid);
    }

    Ok(())
}

/// Computes root-parent block dominators over `root_succs` rooted at `BlockId(0)`.
fn compute_root_doms(
    num_blocks: usize,
    root_succs: &FxHashMap<BlockId, Vec<BlockId>>,
) -> (Vec<bool>, Vec<Vec<usize>>) {
    let mut reach = vec![false; num_blocks];
    let mut order = Vec::new();
    let mut stack = vec![BlockId::new(0)];
    if num_blocks > 0 {
        reach[0] = true;
    }
    while let Some(b) = stack.pop() {
        order.push(b.index());
        if let Some(succs) = root_succs.get(&b) {
            for &s in succs {
                if s.index() < num_blocks && !reach[s.index()] {
                    reach[s.index()] = true;
                    stack.push(s);
                }
            }
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); num_blocks];
    for (&u, succs) in root_succs {
        if u.index() < num_blocks && reach[u.index()] {
            for &v in succs {
                if v.index() < num_blocks && reach[v.index()] {
                    preds[v.index()].push(u.index());
                }
            }
        }
    }
    let words = num_blocks.div_ceil(64).max(1);
    let all_ones = vec![u64::MAX; words];
    let mut dom: Vec<Vec<u64>> = vec![all_ones; num_blocks];
    if num_blocks > 0 {
        dom[0] = vec![0u64; words];
        dom[0][0] = 1;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &bi in &order {
            if bi == 0 {
                continue;
            }
            let mut next = vec![u64::MAX; words];
            let mut any_pred = false;
            for &p in &preds[bi] {
                any_pred = true;
                for (w, &pw) in next.iter_mut().zip(&dom[p]) {
                    *w &= pw;
                }
            }
            if !any_pred {
                next.fill(0);
            }
            next[bi / 64] |= 1u64 << (bi % 64);
            if next != dom[bi] {
                dom[bi] = next;
                changed = true;
            }
        }
    }
    // Store predecessors alongside reachability? Return dom bitsets via compact helper closure.
    let mut dom_lists = vec![Vec::new(); num_blocks];
    for bi in 0..num_blocks {
        if !reach[bi] {
            continue;
        }
        for (wi, &word) in dom[bi].iter().enumerate() {
            let mut m = word;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                let d = wi * 64 + tz;
                if d < num_blocks {
                    dom_lists[bi].push(d);
                }
                m &= m - 1;
            }
        }
    }
    (reach, dom_lists)
}

/// For values demoted solely for child-funclet unwind uses, finds cold root-parent `Invoke`
/// blocks where the demotion store can be sunk right before `Invoke` instead of executing on
/// the hot defining path.
pub(super) fn plan_cold_invoke_demote_sinks(
    func: &Function,
    analysis: &SehAnalysis,
    scope_succs_map: &FxHashMap<Color, FxHashMap<BlockId, Vec<BlockId>>>,
    def_info: &[ValueDefInfo],
    sorted_demote: &[ValueId],
    val_use_colors: &FxHashMap<ValueId, FxHashSet<Color>>,
) -> FxHashMap<ValueId, Vec<BlockId>> {
    const MAX_SINK_INVOKES: usize = 4;
    const MAX_INTERMEDIATE_BLOCKS: usize = 3;

    let mut out: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    let Some(root_succs) = scope_succs_map.get(&None) else {
        return out;
    };
    let num_blocks = func.blocks.len();
    let (root_reach, dom_lists) = compute_root_doms(num_blocks, root_succs);
    let root_doms = |a: BlockId, b: BlockId| -> bool {
        b.index() < num_blocks && root_reach[b.index()] && dom_lists[b.index()].binary_search(&a.index()).is_ok()
    };

    // Precompute all blocks owned by each funclet color so unwind reachability follows nested
    // invokes and `CleanupRet` unwind chains.
    let mut funclet_blocks: FxHashMap<ValueId, Vec<BlockId>> = FxHashMap::default();
    for (bi, col_slot) in analysis.block_color.iter().enumerate().take(num_blocks) {
        if let Some(Some(pad)) = *col_slot {
            funclet_blocks.entry(pad).or_default().push(BlockId::from_usize(bi));
        }
    }

    // For every reachable root-parent `Invoke` block, compute all funclet pads reachable via
    // unwind edges.
    let mut root_invoke_pads: Vec<(BlockId, FxHashSet<ValueId>)> = Vec::new();
    for bi in 0..num_blocks {
        if !root_reach[bi] || analysis.block_color[bi] != Some(None) {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        if analysis.catch_switches.contains_key(&bb) {
            continue;
        }
        let last = func.blocks[bi].last_inst;
        if !last.is_valid() || func.insts[last.index()].op != Opcode::Invoke {
            continue;
        }
        let Some(&unwind_raw) = func.inst_raw_operands(&func.insts[last.index()]).get(1) else {
            continue;
        };
        let mut pads = FxHashSet::default();
        let mut visited_eh = FxHashSet::default();
        let mut work = vec![BlockId::new(unwind_raw)];
        while let Some(eb) = work.pop() {
            if !visited_eh.insert(eb) {
                continue;
            }
            if let Some(cs) = analysis.catch_switches.get(&eb) {
                for &h in &cs.handlers {
                    work.push(h);
                }
                if let Some(u) = cs.unwind_dest {
                    work.push(u);
                }
            }
            if let Some(&fi_idx) = analysis.funclet_by_entry.get(&eb) {
                let fi = &analysis.funclets[fi_idx];
                if pads.insert(fi.pad_val) {
                    if let Some(u) = fi.cleanup_unwind_dest {
                        work.push(u);
                    }
                    if let Some(fbbs) = funclet_blocks.get(&fi.pad_val) {
                        for &fb in fbbs {
                            let flast = func.blocks[fb.index()].last_inst;
                            if flast.is_valid() {
                                let inst = &func.insts[flast.index()];
                                if inst.op == Opcode::Invoke
                                    && let Some(&u) = func.inst_raw_operands(inst).get(1)
                                {
                                    work.push(BlockId::new(u));
                                } else if inst.op == Opcode::CatchSwitch {
                                    work.push(fb);
                                }
                            }
                        }
                    }
                }
            }
        }
        if !pads.is_empty() {
            root_invoke_pads.push((bb, pads));
        }
    }
    if root_invoke_pads.is_empty() {
        return out;
    }

    // Build root predecessors for cheap path-between and cycle checks.
    let mut root_preds: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    for (&u, succs) in root_succs {
        if u.index() < num_blocks && root_reach[u.index()] {
            for &v in succs {
                if v.index() < num_blocks && root_reach[v.index()] {
                    root_preds[v.index()].push(u);
                }
            }
        }
    }
    let block_has_call = |bb: BlockId| -> bool {
        func.block_insts(bb).any(|iid| {
            matches!(
                func.insts[iid.index()].op,
                Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall
            )
        })
    };

    for &val in sorted_demote {
        let info = def_info[val.index()];
        if info.def_color.is_some() {
            continue;
        }
        let Some(use_cols) = val_use_colors.get(&val) else {
            continue;
        };
        if use_cols.is_empty() || use_cols.contains(&None) {
            continue;
        }
        let def_bb = info.effective_def_block;
        if def_bb.index() >= num_blocks || !root_reach[def_bb.index()] || func.blocks[def_bb.index()].cold {
            continue;
        }

        let target_pads: FxHashSet<ValueId> = use_cols.iter().filter_map(|&c| c).collect();
        let mut inv_bbs: Vec<BlockId> = Vec::new();
        for (ib, pads) in &root_invoke_pads {
            if pads.iter().any(|p| target_pads.contains(p)) {
                inv_bbs.push(*ib);
            }
        }
        if inv_bbs.is_empty() || inv_bbs.len() > MAX_SINK_INVOKES {
            continue;
        }

        let all_ok = inv_bbs.iter().all(|&ib| {
            if ib == def_bb || !func.blocks[ib.index()].cold || !root_doms(def_bb, ib) {
                return false;
            }
            // Reject if `ib` lies in a loop not containing `def_bb` (never sink into a loop).
            let mut cyc_vis = vec![false; num_blocks];
            let mut cyc_q = Vec::new();
            if let Some(succs) = root_succs.get(&ib) {
                for &s in succs {
                    if s != def_bb && !cyc_vis[s.index()] {
                        cyc_vis[s.index()] = true;
                        cyc_q.push(s);
                    }
                }
            }
            while let Some(cur) = cyc_q.pop() {
                if cur == ib {
                    return false;
                }
                if let Some(succs) = root_succs.get(&cur) {
                    for &s in succs {
                        if s != def_bb && !cyc_vis[s.index()] {
                            cyc_vis[s.index()] = true;
                            cyc_q.push(s);
                        }
                    }
                }
            }
            // Direct successor of `def_bb` always has zero intervening live-range extension.
            if root_succs.get(&def_bb).is_some_and(|s| s.contains(&ib)) {
                return true;
            }
            // Otherwise allow only tiny call-free intermediate regions (`<= 3` blocks) so hot
            // register pressure across calls cannot grow.
            let mut between = FxHashSet::default();
            let mut bw = Vec::new();
            for &p in &root_preds[ib.index()] {
                if p != def_bb && between.insert(p) {
                    bw.push(p);
                }
            }
            while let Some(cur) = bw.pop() {
                if between.len() > MAX_INTERMEDIATE_BLOCKS || block_has_call(cur) {
                    return false;
                }
                for &p in &root_preds[cur.index()] {
                    if p != def_bb && between.insert(p) {
                        bw.push(p);
                    }
                }
            }
            true
        });
        if all_ok {
            out.insert(val, inv_bbs);
        }
    }

    out
}

#[derive(Clone, Debug)]
pub(super) struct DemoteStorage {
    pub(super) slot: u32,
    pub(super) ty: TypeId,
    pub(super) align: u32,
}

fn scalar_size_align(ty: TypeId) -> Result<(u32, u32), CodegenError> {
    match ty {
        TypeId::I1 | TypeId::I8 => Ok((1, 1)),
        TypeId::I16 | TypeId::F16 => Ok((2, 2)),
        TypeId::I32 | TypeId::F32 => Ok((4, 4)),
        TypeId::I64 | TypeId::F64 | TypeId::PTR => Ok((8, 8)),
        TypeId::I128 | TypeId::F128 => Ok((16, 16)),
        other => {
            if let Some((w, _, _)) = other.vec_info() {
                match w {
                    wz_ir::VecWidth::V128 => Ok((16, 16)),
                    wz_ir::VecWidth::V256 => Ok((32, 32)),
                    wz_ir::VecWidth::V512 => Ok((64, 64)),
                }
            } else {
                Err(CodegenError::unsupported(&format!(
                    "cross-scope SEH demotion of type {other}"
                )))
            }
        }
    }
}

pub(super) fn alloc_demote_storage(
    func: &mut Function,
    ty: TypeId,
) -> Result<DemoteStorage, CodegenError> {
    if ty.pair_elements().is_some() {
        return Err(CodegenError::unsupported(&format!(
            "cross-scope SEH demotion of pair type {ty}"
        )));
    }
    let (sz, al) = scalar_size_align(ty)?;
    let slot = func.slots.len() as u32;
    func.slots.push(StackSlot::new(sz, al));
    Ok(DemoteStorage {
        slot,
        ty,
        align: al,
    })
}

pub(super) fn emit_demote_store_before(
    func: &mut Function,
    before: InstId,
    storage: &DemoteStorage,
    val: ValueId,
) -> Result<(), CodegenError> {
    let ptr = insert_addr_of_slot_before(func, before, storage.slot);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), val.raw(), storage.align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    Ok(())
}

pub(super) fn emit_demote_load_before(
    func: &mut Function,
    before: InstId,
    storage: &DemoteStorage,
) -> Result<ValueId, CodegenError> {
    let ptr = insert_addr_of_slot_before(func, before, storage.slot);
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), storage.ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&[ptr.raw(), storage.align]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    Ok(vid)
}

fn insert_addr_of_slot_before(func: &mut Function, before: InstId, slot: u32) -> ValueId {
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), TypeId::PTR, ValueFlags::NON_NULL);
    let (ops_start, ops_len) = func.push_operands(&[slot]);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::AddrOfSlot,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    vid
}

pub(super) fn clone_pure_inst_before(
    func: &mut Function,
    orig_iid: InstId,
    before: InstId,
) -> ValueId {
    let orig = func.insts[orig_iid.index()];
    let orig_meta = func.values[orig.result.index()];
    let iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(iid.raw(), orig_meta.ty, orig_meta.flags);
    let (ops_start, ops_len) = if matches!(
        orig.op,
        Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec
    ) {
        // `ops_start` indexes `func.aux_consts` directly; `ops_len == 0`.
        (orig.ops_start, orig.ops_len)
    } else {
        let words = func.inst_raw_operands(&orig).to_vec();
        func.push_operands(&words)
    };
    func.insert_inst_before(
        before,
        Inst {
            op: orig.op,
            flags: orig.flags,
            result: vid,
            ops_start,
            ops_len,
            aux: orig.aux,
        },
    );
    vid
}

pub(super) fn first_body_inst_of(func: &Function, bb: BlockId) -> InstId {
    for iid in func.block_insts(bb) {
        let op = func.insts[iid.index()].op;
        if !matches!(op, Opcode::Phi | Opcode::CleanupPad | Opcode::CatchPad) {
            return iid;
        }
    }
    func.blocks[bb.index()].last_inst
}

pub(super) fn is_pure_cloneable(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
    )
}

#[derive(Copy, Clone, Debug)]
pub(super) enum UseSite {
    RawOp(usize),
    InlineAsmOp(usize),
}

/// Yields `(use_site, ValueId, optional_phi_pred_block)` for every SSA value use in `inst`.
pub(super) fn iter_value_uses(
    func: &Function,
    inst: &Inst,
) -> Vec<(UseSite, ValueId, Option<BlockId>)> {
    let ops = func.inst_raw_operands(inst);
    let mut out = Vec::new();
    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Jump
        | Opcode::Unreachable
        | Opcode::Trap
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Fence
        | Opcode::LandingPad
        | Opcode::CatchSwitch
        | Opcode::CleanupPad
        | Opcode::CatchPad
        | Opcode::CatchRet
        | Opcode::CleanupRet => {}
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                for (idx, op) in asm.operands.iter().enumerate() {
                    match *op {
                        AsmOperandKind::In { value, .. } => {
                            out.push((UseSite::InlineAsmOp(idx), value, None));
                        }
                        AsmOperandKind::InOut { in_value, .. }
                        | AsmOperandKind::InLateOut { in_value, .. } => {
                            out.push((UseSite::InlineAsmOp(idx), in_value, None));
                        }
                        _ => {}
                    }
                }
            }
        }
        Opcode::Phi => {
            let mut i = 0;
            while i + 1 < ops.len() {
                out.push((
                    UseSite::RawOp(i + 1),
                    ValueId::new(ops[i + 1]),
                    Some(BlockId::new(ops[i])),
                ));
                i += 2;
            }
        }
        Opcode::Branch | Opcode::Switch | Opcode::Load | Opcode::AtomicLoad => {
            if let Some(&w) = ops.first() {
                out.push((UseSite::RawOp(0), ValueId::new(w), None));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            if let Some(&w) = ops.first() {
                out.push((UseSite::RawOp(0), ValueId::new(w), None));
            }
            if let Some(&w) = ops.get(1) {
                out.push((UseSite::RawOp(1), ValueId::new(w), None));
            }
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for (idx, &w) in ops.iter().enumerate().take(3) {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
        Opcode::Invoke => {
            for (idx, &w) in ops.iter().enumerate().skip(2) {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
        _ => {
            for (idx, &w) in ops.iter().enumerate() {
                out.push((UseSite::RawOp(idx), ValueId::new(w), None));
            }
        }
    }
    out
}

pub(super) fn rewrite_inst_operand(
    func: &mut Function,
    iid: InstId,
    site: UseSite,
    new_val: ValueId,
) {
    match site {
        UseSite::RawOp(op_index) => {
            let mut words = func.inst_raw_operands(&func.insts[iid.index()]).to_vec();
            if op_index < words.len() {
                words[op_index] = new_val.raw();
                let (ops_start, ops_len) = func.push_operands(&words);
                func.insts[iid.index()].ops_start = ops_start;
                func.insts[iid.index()].ops_len = ops_len;
            }
        }
        UseSite::InlineAsmOp(asm_op_idx) => {
            let aux = func.insts[iid.index()].aux as usize;
            if let Some(asm) = func.aux_asm.get_mut(aux)
                && let Some(op) = asm.operands.get_mut(asm_op_idx)
            {
                match op {
                    AsmOperandKind::In { value, .. } => *value = new_val,
                    AsmOperandKind::InOut { in_value, .. }
                    | AsmOperandKind::InLateOut { in_value, .. } => *in_value = new_val,
                    _ => {}
                }
            }
        }
    }
}

pub(super) fn replace_all_uses(func: &mut Function, old: ValueId, new_val: ValueId) {
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        let inst_ids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in inst_ids {
            let inst = func.insts[iid.index()];
            let matches: Vec<UseSite> = iter_value_uses(func, &inst)
                .into_iter()
                .filter_map(|(site, v, _)| if v == old { Some(site) } else { None })
                .collect();
            for site in matches {
                rewrite_inst_operand(func, iid, site, new_val);
            }
        }
    }
}
