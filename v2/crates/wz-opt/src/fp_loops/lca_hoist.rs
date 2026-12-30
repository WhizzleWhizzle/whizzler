//! Hoists duplicated pure, non-trapping integer expressions that appear across multiple
//! sibling branches up to their nearest common dominator (`DomTree::lca`).
//!
//! Particularly effective after unrolling small dispatch loops (e.g. `step4` in `carve`),
//! where invariant expressions such as `i % 32`, `i + 1`, `i - 1`, `i + 32`, `i - 32`, and
//! boundary `ICmp`s appear identically inside 4–8 sibling branches that do not dominate each
//! other, preventing ordinary dominator-scoped GVN from deduplicating them.

use super::*;
use crate::analysis::DomTree;
use crate::passes::util::{batch_unlink_insts_clean, const_int_of};
use Opcode::*;

#[derive(Hash, Eq, PartialEq, Clone, Copy)]
struct ExprKey {
    op: Opcode,
    flags: u16,
    ty: TypeId,
    aux: u16,
    a: u32,
    b: u32,
}

fn is_safe_hoist_expr(f: &Function, inst: &Inst) -> Option<ExprKey> {
    if !inst.result.is_valid() {
        return None;
    }
    let ty = f.value_type(inst.result)?;
    if !matches!(ty, TypeId::I1 | TypeId::I32 | TypeId::I64) {
        return None;
    }
    let ops = f.inst_raw_operands(inst);
    if ops.len() != 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let safe = match inst.op {
        SRem | SDiv => {
            // Non-trapping iff RHS is a constant neither 0 nor -1.
            const_int_of(f, b).is_some_and(|(c, w)| {
                let mask = if w >= 64 { u128::from(u64::MAX) } else { (1u128 << w) - 1 };
                let v = c & mask;
                v != 0 && v != mask
            })
        }
        URem | UDiv => const_int_of(f, b).is_some_and(|(c, _)| c != 0),
        Add | Sub | Mul | And | Or | Xor | Shl | LShr | AShr => inst.flags == InstFlags::NONE,
        ICmp => inst.flags == InstFlags::NONE,
        _ => false,
    };
    if !safe {
        return None;
    }
    let (mut a_raw, mut b_raw) = (a.raw(), b.raw());
    if matches!(inst.op, Add | Mul | And | Or | Xor) && a_raw > b_raw {
        std::mem::swap(&mut a_raw, &mut b_raw);
    }
    Some(ExprKey {
        op: inst.op,
        flags: inst.flags.raw(),
        ty,
        aux: inst.aux,
        a: a_raw,
        b: b_raw,
    })
}

fn def_block(f: &Function, v: ValueId) -> Option<BlockId> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        Some(BlockId::from_usize(0))
    } else {
        let bb = f.inst_links[m.def as usize].block;
        bb.is_valid().then_some(bb)
    }
}

fn dom_lca(dom: &DomTree, a: BlockId, mut b: BlockId) -> Option<BlockId> {
    if a == b {
        return Some(a);
    }
    let mut ancestors = FxHashSet::default();
    let mut cur = Some(a);
    let mut guard = 0;
    while let Some(x) = cur {
        ancestors.insert(x);
        if x.index() == 0 || guard > 512 {
            break;
        }
        guard += 1;
        cur = dom.idom(x).filter(|&p| p != x);
    }
    guard = 0;
    loop {
        if ancestors.contains(&b) {
            return Some(b);
        }
        if b.index() == 0 || guard > 512 {
            return None;
        }
        guard += 1;
        let next = dom.idom(b)?;
        if next == b {
            return None;
        }
        b = next;
    }
}

/// Runs up to 2 fixed-point rounds of sibling-branch LCA hoisting for duplicated pure
/// non-trapping integer expressions (e.g. `srem %i, 32` followed by `icmp.slt %rem, 31`).
pub(crate) fn run(f: &mut Function, analyses: &mut FunctionAnalysisCache) -> bool {
    if f.blocks.len() < 4 || f.blocks.len() > 256 {
        return false;
    }
    let mut any_changed = false;
    for _round in 0..2 {
        let dom = analyses.dom_tree(f).clone();
        let mut groups: FxHashMap<ExprKey, Vec<(BlockId, InstId, ValueId)>> = FxHashMap::default();
        for bi in 0..f.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if f.blocks[bi].cold
                || f.blocks[bi].region.is_valid()
                || !dom.dominates(BlockId::from_usize(0), bb)
            {
                continue;
            }
            for iid in f.block_insts(bb) {
                let inst = f.insts[iid.index()];
                if let Some(key) = is_safe_hoist_expr(f, &inst) {
                    groups.entry(key).or_default().push((bb, iid, inst.result));
                }
            }
        }
        let mut replace: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dead: Vec<InstId> = Vec::new();
        let mut round_changed = false;
        // Sort deterministically by first instruction id.
        type ExprGroup = (ExprKey, Vec<(BlockId, InstId, ValueId)>);
        let mut cand_list: Vec<ExprGroup> = groups
            .into_iter()
            .filter(|(_, occs)| occs.len() >= 2)
            .collect();
        cand_list.sort_by_key(|(_, occs)| occs[0].1.raw());

        for (key, occs) in cand_list {
            // Only hoist expensive ops (`SRem`/`SDiv`/`URem`/`UDiv`) at >= 2 occurrences,
            // and cheap ALU/ICmp ops at >= 3 occurrences so we never bloat register pressure.
            let is_div = matches!(key.op, SRem | SDiv | URem | UDiv);
            if !is_div && occs.len() < 3 {
                continue;
            }
            // Compute nearest common dominator across all occurrences.
            let mut lca = occs[0].0;
            let mut ok = true;
            for &(bb, _, _) in &occs[1..] {
                if let Some(next) = dom_lca(&dom, lca, bb) {
                    lca = next;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok || f.blocks[lca.index()].cold || f.blocks[lca.index()].region.is_valid() {
                continue;
            }
            // Verify operands are defined in blocks strictly dominating (or equal to) `lca`,
            // and if already in `lca`, skip (ordinary GVN handles in-block duplicates).
            if occs.iter().any(|&(bb, _, _)| bb == lca) {
                continue;
            }
            let (Some(ba), Some(bb_op)) = (
                def_block(f, ValueId::new(key.a)),
                def_block(f, ValueId::new(key.b)),
            ) else {
                continue;
            };
            if !dom.dominates(ba, lca) || !dom.dominates(bb_op, lca) {
                continue;
            }
            let term_id = f.blocks[lca.index()].last_inst;
            if !term_id.is_valid() {
                continue;
            }
            // Emit one hoisted copy right before `lca`'s terminator and replace all occurrences.
            let hoisted = before(f, term_id, key.op, key.ty, &[key.a, key.b], key.aux);
            for &(_, iid, res) in &occs {
                replace.insert(res, hoisted);
                dead.push(iid);
            }
            round_changed = true;
        }
        if !round_changed {
            break;
        }
        batch_replace_uses(f, &replace);
        batch_unlink_insts_clean(f, &dead);
        any_changed = true;
    }
    any_changed
}
