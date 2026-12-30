//! Interleave independent counted floating-point recurrences with a common
//! iteration range. Each series still accumulates from left to right.
//! A setup expression that uses an earlier result stays after the loop.
//! If a later recurrence needs such an expression, stop before it.
use super::*;
use crate::analysis::{CfgInfo, ColdTierMap, DomTree, LoopForest};
use crate::passes::util::{batch_unlink_insts_clean, const_int_of, rename_phi_pred};

#[path = "series_pair.rs"]
mod pair;

const I: TypeId = TypeId::I64;

pub(super) struct Series {
    pub(super) pre: BlockId,
    pub(super) head: BlockId,
    out: BlockId,
    phi: InstId,
    pub(super) iv: ValueId,
    pub(super) begin: u128,
    pub(super) end: u128,
}

// No effects or loads may cross the loop boundary. No operation is
// speculated: both loops execute at least once, and both must terminate.
fn pure(i: Inst) -> bool {
    i.flags == InstFlags::NONE
        && matches!(
            i.op,
            Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ConstFloat
                | Opcode::FAdd
                | Opcode::FSub
                | Opcode::FMul
                | Opcode::FDiv
                | Opcode::FNeg
                | Opcode::FAbs
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Shl
                | Opcode::Mul
                | Opcode::ICmp
                | Opcode::FCmp
                | Opcode::Select
                | Opcode::SIToFP
                | Opcode::FPToSISat
        )
}

pub(super) fn counted(f: &Function, lp: &LoopInfo, tiers: &ColdTierMap) -> Option<Series> {
    let head = lp.header;
    let pre = lp.preheader?;
    if lp.blocks.len() != 1
        || lp.latches.as_slice() != [head]
        || f.blocks[head.index()].cold
        || tiers.tier(head) != crate::Tier::Hot
        || f.blocks[head.index()].region.is_valid()
        || f.blocks[pre.index()].region.is_valid()
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
    {
        return None;
    }
    let term = f.blocks[head.index()].last_inst;
    let br = &f.insts[term.index()];
    let &[c, back, out] = f.inst_raw_operands(br) else {
        return None;
    };
    if br.op != Opcode::Branch || back != head.raw() {
        return None;
    }
    let cmp = def(f, ValueId::new(c))?;
    let &[next, limit] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    if cmp.op != Opcode::ICmp || cmp.aux != ICmpPred::Slt as u16 {
        return None;
    }
    let next = ValueId::new(next);
    let inc = def(f, next)?;
    let &[v, one] = f.inst_raw_operands(&inc) else {
        return None;
    };
    let iv = ValueId::new(v);
    if inc.op != Opcode::Add
        || const_int_of(f, ValueId::new(one))? != (1, 64)
        || f.value_type(iv)? != I
    {
        return None;
    }
    let meta = f.value_meta(iv)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let phi = InstId::new(meta.def);
    if f.inst_links[phi.index()].block != head {
        return None;
    }
    let counter = f.insts[phi.index()];
    if counter.op != Opcode::Phi || incoming(f, counter, head)? != next {
        return None;
    }
    let (begin, 64) = const_int_of(f, incoming(f, counter, pre)?)? else {
        return None;
    };
    let (end, 64) = const_int_of(f, ValueId::new(limit))? else {
        return None;
    };
    if begin >= end
        || end > i64::MAX as u128
        || counter.ops_len != 4
        || inc.flags != InstFlags::NONE
        || cmp.flags != InstFlags::NONE
        || out == head.raw()
    {
        return None;
    }
    Some(Series {
        pre,
        head,
        out: BlockId::new(out),
        phi,
        iv,
        begin,
        end,
    })
}

fn series(f: &Function, lp: &LoopInfo, tiers: &ColdTierMap) -> Option<Series> {
    let root = counted(f, lp, tiers)?;
    let Series {
        head,
        phi,
        begin,
        end,
        ..
    } = root;
    let term = f.blocks[head.index()].last_inst;
    if end > 1024 || begin >= end || !(4..=64).contains(&(end - begin)) {
        return None;
    }
    let mut divisions = 0;
    for (n, id) in f.block_insts(head).enumerate() {
        if n > 24 {
            return None;
        }
        let i = f.insts[id.index()];
        if id == term {
            break;
        }
        if i.op == Opcode::Phi {
            if i.flags != InstFlags::NONE
                || i.ops_len != 4
                || (id != phi && f.value_type(i.result) != Some(TypeId::F64))
            {
                return None;
            }
        } else if !pure(i) {
            return None;
        }
        if i.op == Opcode::FDiv && f.value_type(i.result) == Some(TypeId::F64) {
            divisions += 1;
        }
    }
    (divisions == 1).then_some(root)
}

fn available(
    f: &Function,
    dom: &DomTree,
    pre: BlockId,
    movable: &FxHashSet<ValueId>,
    v: ValueId,
) -> bool {
    if movable.contains(&v) {
        return true;
    }
    f.value_meta(v).is_some_and(|m| {
        m.flags.contains(ValueFlags::IS_PARAM)
            || dom.dominates(f.inst_links[m.def as usize].block, pre)
    })
}

fn companion(
    f: &Function,
    dom: &DomTree,
    root: &Series,
    s: &Series,
    movable: &mut FxHashSet<ValueId>,
) -> Option<Vec<InstId>> {
    // Only move the closure of definitions already available before the
    // first loop. In particular, do not feed a final value from one series
    // into the next series as if it were a value from the current iteration.
    let mut setup = Vec::new();
    for (n, id) in f.block_insts(s.pre).enumerate() {
        if n > 40 {
            return None;
        }
        let i = f.insts[id.index()];
        if i.op == Opcode::Jump {
            break;
        }
        if !pure(i) {
            return None;
        }
        let mut ready = true;
        for_each_inst_value_use(f, &i, |v| ready &= available(f, dom, root.pre, movable, v));
        if ready {
            movable.insert(i.result);
            setup.push(id);
        }
    }
    for id in f.block_insts(s.head) {
        let i = f.insts[id.index()];
        let mut ready = true;
        for_each_inst_value_use(f, &i, |v| {
            ready &= available(f, dom, root.pre, movable, v)
                || f.value_meta(v).is_some_and(|m| {
                    !m.flags.contains(ValueFlags::IS_PARAM)
                        && f.inst_links[m.def as usize].block == s.head
                })
        });
        if !ready {
            return None;
        }
    }
    Some(setup)
}

fn combine(f: &mut Function, root: Series, others: Vec<(Series, Vec<InstId>)>, arch: wz_target::Arch) {
    // Leave the old exit edges in place for live-outs and PHIs. Reusing
    // the first IV lets ordinary CSE share divisor computations without
    // changing rounding or reassociating any of the floating-point sums.
    let packed = {
        let mut group = Vec::with_capacity(1 + others.len());
        group.push(&root);
        for (s, _) in &others {
            group.push(s);
        }
        pair::analyze_many(f, &group)
    };
    let pre_end = f.blocks[root.pre.index()].last_inst;
    let body_end = f.blocks[root.head.index()].last_inst;
    let non_phi = first_non_phi_inst(f, root.head).unwrap();
    let mut replace = FxHashMap::default();
    let mut dead = Vec::new();
    for (s, setup) in others {
        for id in setup {
            latch_iv::move_inst_before(f, id, pre_end);
        }
        rename_phi_pred(f, s.head, s.pre, root.pre);
        rename_phi_pred(f, s.head, s.head, root.head);
        replace.insert(s.iv, root.iv);
        dead.push(s.phi);
        let term = f.blocks[s.head.index()].last_inst;
        let ids = f.block_insts(s.head).collect::<Vec<_>>();
        for id in ids {
            if id == s.phi || id == term {
                continue;
            }
            let pos = if f.insts[id.index()].op == Opcode::Phi {
                non_phi
            } else {
                body_end
            };
            latch_iv::move_inst_before(f, id, pos);
        }
        let (ops_start, ops_len) = f.push_operands(&[s.out.raw()]);
        f.insts[term.index()] = Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        };
        f.branch_weights.retain(|&(b, _, _)| b != s.head);
    }
    batch_replace_uses(f, &replace);
    batch_unlink_insts_clean(f, &dead);
    if let Some(lanes) = packed {
        pair::emit_many(f, &root, lanes, arch);
    }
}

pub(super) fn run(
    f: &mut Function,
    g: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> bool {
    if !f.insts.iter().any(|i| i.op == Opcode::FDiv) {
        return false;
    }
    let mut counts = None;
    for lp in &loops.loops {
        if lp.blocks.len() != 1 || !allow_loop_expansion(cfg.level, tiers.tier(lp.header), 96, 416)
        {
            continue;
        }
        let Some(root) = series(f, lp, tiers) else {
            continue;
        };
        let mut others = Vec::new();
        let mut movable = FxHashSet::default();
        let (mut prev, mut bridge) = (root.head, root.out);
        while others.len() < 3 && g.preds(bridge) == [prev] {
            let &[head] = g.succs(bridge) else { break };
            let Some(id) = loops.block_loop[head.index()] else {
                break;
            };
            let q = &loops.loops[id.index()];
            if q.parent != lp.parent
                || q.header != head
                || q.preheader != Some(bridge)
                || head == root.head
                || others
                    .iter()
                    .any(|(s, _): &(Series, Vec<InstId>)| s.head == head)
            {
                break;
            }
            let Some(other) = series(f, q, tiers) else {
                break;
            };
            if (root.begin, root.end) != (other.begin, other.end) {
                break;
            }
            let Some(setup) = companion(f, dom, &root, &other, &mut movable) else {
                break;
            };
            (prev, bridge) = (other.head, other.out);
            others.push((other, setup));
        }
        if !others.is_empty() {
            combine(f, root, others, cfg.target.target.arch);
            return true;
        }
        if pair::single(f, &root, &mut counts, cfg.target.target.arch).is_some() {
            return true;
        }
    }
    false
}

#[cfg(test)]
#[path = "series_tests.rs"]
mod tests;
