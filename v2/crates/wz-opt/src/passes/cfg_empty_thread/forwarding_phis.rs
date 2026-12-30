use super::*;

/// Folds a block `b` that holds only `Phi`s and a `Jump(s)` into its successor's `Phi`s, sending
/// every predecessor of `b` straight to `s`. Nested `match` lowering leaves such chains behind,
/// and they hide the constants that the phi-merge threading below needs to see on each edge.
pub(in crate::passes) fn fold_forwarding_phi_blocks(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let num_blocks = func.blocks.len();
    let mut candidates: Vec<(BlockId, BlockId)> = Vec::new();
    for bi in 1..num_blocks {
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() || func.insts[last.index()].op != Opcode::Jump {
            continue;
        }
        let first = func.blocks[bi].first_inst;
        if first == last {
            continue;
        }
        let b = BlockId::from_usize(bi);
        let s = BlockId::new(func.inst_raw_operands(&func.insts[last.index()])[0]);
        if s == b || s.index() == 0 || s.index() >= num_blocks {
            continue;
        }
        let s_first = func.blocks[s.index()].first_inst;
        if s_first.is_invalid() || func.insts[s_first.index()].op != Opcode::Phi {
            continue;
        }
        let only_phis = func
            .block_insts(b)
            .all(|iid| iid == last || func.insts[iid.index()].op == Opcode::Phi);
        if only_phis {
            candidates.push((b, s));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let val_uses = shared_val_uses.get_or_build(func);
    let mut touched = vec![false; num_blocks];
    let mut changed = false;

    for (b, s) in candidates {
        if !cfg.is_reachable(b) || touched[b.index()] || touched[s.index()] {
            continue;
        }
        let b_preds = cfg.preds(b);
        let s_preds = cfg.preds(s);
        if b_preds.len() < 2
            || b_preds.len() + s_preds.len() > 64
            || s_preds.iter().any(|&p| dom.dominates(s, p))
            || b_preds.iter().any(|&p| {
                !cfg.is_reachable(p)
                    || touched[p.index()]
                    || dom.dominates(b, p)
                    || s_preds.contains(&p)
                    || !has_single_plain_edge(func, p, b)
            })
        {
            continue;
        }
        let b_phis: Vec<InstId> = func
            .block_insts(b)
            .filter(|iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        let s_phis: Vec<InstId> = func
            .block_insts(s)
            .take_while(|iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        let mut incoming: FxHashMap<ValueId, Vec<(BlockId, ValueId)>> = FxHashMap::default();
        let mut is_foldable = true;
        for &iid in &b_phis {
            let inst = func.insts[iid.index()];
            let mut incs = Vec::with_capacity(b_preds.len());
            func.for_each_phi_incoming(&inst, |p, v| incs.push((p, v)));
            let used_only_by_successor_phis = val_uses
                .get(inst.result.index())
                .is_none_or(|uses| uses.iter().all(|&(_, user)| s_phis.contains(&user)));
            is_foldable &= used_only_by_successor_phis
                && incs.len() == b_preds.len()
                && b_preds.iter().all(|p| incs.iter().any(|(from, _)| from == p));
            incoming.insert(inst.result, incs);
        }
        for &iid in &s_phis {
            let inst = func.insts[iid.index()];
            let mut from_b = 0usize;
            func.for_each_phi_incoming(&inst, |p, v| {
                if p == b {
                    from_b += 1;
                } else if incoming.contains_key(&v) {
                    is_foldable = false;
                }
            });
            is_foldable &= from_b == 1;
        }
        if !is_foldable {
            continue;
        }

        for &iid in &s_phis {
            let inst = func.insts[iid.index()];
            let mut words: Vec<u32> = Vec::new();
            func.for_each_phi_incoming(&inst, |p, v| {
                if p != b {
                    words.extend([p.raw(), v.raw()]);
                } else if let Some(incs) = incoming.get(&v) {
                    words.extend(incs.iter().flat_map(|&(from, value)| [from.raw(), value.raw()]));
                } else {
                    words.extend(b_preds.iter().flat_map(|from| [from.raw(), v.raw()]));
                }
            });
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[iid.index()].ops_start = ops_start;
            func.insts[iid.index()].ops_len = ops_len;
        }
        for &p in b_preds {
            let term = func.insts[func.blocks[p.index()].last_inst.index()];
            let start = term.ops_start as usize;
            let targets = if term.op == Opcode::Jump { 0..1 } else { 1..3 };
            for slot in targets {
                if func.operand_pool[start + slot] == b.raw() {
                    func.operand_pool[start + slot] = s.raw();
                }
            }
            touched[p.index()] = true;
        }
        touched[b.index()] = true;
        touched[s.index()] = true;
        changed = true;
    }
    changed
}

fn has_single_plain_edge(func: &Function, from: BlockId, to: BlockId) -> bool {
    let last = func.blocks[from.index()].last_inst;
    if last.is_invalid() {
        return false;
    }
    let term = func.insts[last.index()];
    let ops = func.inst_raw_operands(&term);
    match term.op {
        Opcode::Jump => ops.first() == Some(&to.raw()),
        Opcode::Branch => ops.len() >= 3 && (ops[1] == to.raw()) != (ops[2] == to.raw()),
        _ => false,
    }
}
