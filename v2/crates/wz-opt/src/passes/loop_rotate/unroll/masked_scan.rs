//! Unroll a read-only scan with an unconditional mask load and a checked,
//! conditional data load. Each lane still tests its own mask before reading
//! the data. The scalar loop handles short slices and the final 1..=4 lanes,
//! so all error edges and all live-outs keep their original definitions.
use super::*;

const I: TypeId = TypeId::I64;

fn branch(f: &Function, bb: BlockId) -> Option<(ValueId, BlockId, BlockId)> {
    let t = f.insts[f.blocks[bb.index()].last_inst.index()];
    let &[c, a, b] = f.inst_raw_operands(&t) else {
        return None;
    };
    (t.op == Opcode::Branch && t.flags == InstFlags::NONE).then_some((
        ValueId::new(c),
        BlockId::new(a),
        BlockId::new(b),
    ))
}

fn cmp(f: &Function, v: ValueId) -> Option<(ICmpPred, ValueId, ValueId)> {
    let (_, i) = def(f, v)?;
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    if i.op != Opcode::ICmp {
        return None;
    }
    Some((ICmpPred::from_u16(i.aux)?, ValueId::new(a), ValueId::new(b)))
}

// The original scan may skip every check. Don't introduce a branch on
// a possibly undefined length. Require an earlier mandatory use in control.
fn tested(f: &Function, dom: &DomTree, pre: BlockId, len: ValueId) -> bool {
    // Ignore computed lengths that could depend on a different choice of
    // an undef input. Loads and parameters used in control are sufficient.
    if !f
        .value_meta(len)
        .is_some_and(|m| m.flags.contains(ValueFlags::IS_PARAM))
        && !def(f, len).is_some_and(|(id, i)| {
            i.op == Opcode::Load && dom.dominates(f.inst_links[id.index()].block, pre)
        })
    {
        return false;
    }
    let mut at = pre;
    for _ in 0..10 {
        let Some(p) = dom.idom(at) else { break };
        if p == at {
            break;
        }
        at = p;
        if let Some((c, _, _)) = branch(f, p)
            && let Some((_, a, b)) = cmp(f, c)
            && (a == len || b == len)
        {
            return true;
        }
    }
    false
}

fn phi(f: &Function, i: Inst, from: BlockId) -> Option<ValueId> {
    if i.op != Opcode::Phi
        || i.ops_len != 4
        || i.flags != InstFlags::NONE
        || f.value_type(i.result) != Some(I)
    {
        return None;
    }
    f.phi_incomings(&i)
        .iter()
        .find(|x| x.0 == from)
        .map(|x| x.1)
}

struct Scan {
    pre: BlockId,
    head: BlockId,
    back: BlockId,
    index: ValueId,
    len: Option<ValueId>,
    invert_cond: bool,
    limit: u128,
    states: Vec<State>,
    mask: Vec<Inst>,
    condition: ValueId,
    take: Vec<Inst>,
    merge: Vec<(ValueId, ValueId, ValueId)>,
}

fn analyze(f: &Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<Scan> {
    let head = lp.header;
    let pre = lp.preheader?;
    let &[back] = lp.latches.as_slice() else {
        return None;
    };
    if !(3..=5).contains(&lp.blocks.len())
        || cfg.preds(head).len() != 2
        || f.blocks[pre.index()].region.is_valid()
        || lp
            .blocks
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
        || f.insts[f.blocks[pre.index()].last_inst.index()].op != Opcode::Jump
    {
        return None;
    }
    let (test, again, exit) = branch(f, back)?;
    let (ICmpPred::Ult | ICmpPred::Slt, next, end) = cmp(f, test)? else {
        return None;
    };
    let (n, 64) = const_int_of(f, end)? else {
        return None;
    };
    if again != head || lp.blocks.contains(&exit) || !(64..=i64::MAX as u128).contains(&n) {
        return None;
    }
    let (_, inc) = def(f, next)?;
    let &[a, one] = f.inst_raw_operands(&inc) else {
        return None;
    };
    if inc.op != Opcode::Add || const_int_of(f, ValueId::new(one))? != (1, 64) {
        return None;
    }
    let iv = ValueId::new(a);
    if f.value_type(iv) != Some(I) {
        return None;
    }
    let ops = |bb| {
        f.block_insts(bb)
            .take(13)
            .map(|id| f.insts[id.index()])
            .collect::<Vec<_>>()
    };
    let is_skip_jump = |bb: BlockId| {
        bb != head
            && bb != back
            && lp.blocks.contains(&bb)
            && cfg.preds(bb) == [head]
            && cfg.succs(bb) == [back]
            && {
                let s = ops(bb);
                s.len() == 1 && s[0].op == Opcode::Jump
            }
    };
    let (condition, s1, s2) = branch(f, head)?;
    let (take, skip_pred, guard_inst, len, invert_cond) = if lp.blocks.len() == 5 {
        let (guard, skip) = (s1, s2);
        let (checked, take, fail) = branch(f, guard)?;
        let (ICmpPred::Ult, checked_iv, len) = cmp(f, checked)? else {
            return None;
        };
        let guard_ops = ops(guard);
        if checked_iv != iv
            || [guard, skip, take].iter().any(|b| !lp.blocks.contains(b))
            || lp.blocks.contains(&fail)
            || cfg.preds(guard) != [head]
            || !is_skip_jump(skip)
            || cfg.preds(take) != [guard]
            || cfg.succs(take) != [back]
            || cfg.preds(back).len() != 2
            || !tested(f, dom, pre, len)
            || guard_ops.len() != 2
            || guard_ops[0].result != checked
        {
            return None;
        }
        (take, skip, Some(guard_ops[0]), Some(len), false)
    } else if lp.blocks.len() == 4 {
        let (take, skip, invert) = if is_skip_jump(s2) {
            (s1, s2, false)
        } else if is_skip_jump(s1) {
            (s2, s1, true)
        } else {
            return None;
        };
        if take == head
            || take == back
            || take == skip
            || !lp.blocks.contains(&take)
            || cfg.preds(take) != [head]
            || cfg.succs(take) != [back]
            || cfg.preds(back).len() != 2
        {
            return None;
        }
        (take, skip, None, None, invert)
    } else {
        // 3-block unchecked shape: `head -> (take, back)` or `head -> (back, take)`.
        let (take, invert) = if s2 == back {
            (s1, false)
        } else if s1 == back {
            (s2, true)
        } else {
            return None;
        };
        if take == head
            || take == back
            || !lp.blocks.contains(&take)
            || cfg.preds(take) != [head]
            || cfg.succs(take) != [back]
            || cfg.preds(back).len() != 2
        {
            return None;
        }
        (take, head, None, None, invert)
    };
    // The only side exit in the group (if any) must be the length check.
    // Every skipped lane jumps directly to the merge. On a taken lane
    // clone the checked comparison as well, so uses of it survive.
    let mask_ops = ops(head);
    let take_ops = ops(take);
    let latch = ops(back);
    if mask_ops.len() > 12 || take_ops.len() > 10 || take_ops.last()?.op != Opcode::Jump {
        return None;
    }
    let mut states = Vec::new();
    for id in f
        .block_insts(head)
        .take_while(|id| f.insts[id.index()].op == Opcode::Phi)
    {
        let i = f.insts[id.index()];
        states.push(State {
            id,
            value: i.result,
            initial: phi(f, i, pre)?,
            next: phi(f, i, back)?,
        });
    }
    if !(2..=3).contains(&states.len()) {
        return None;
    }
    let induction = states.iter().find(|s| s.value == iv)?;
    if induction.next != next || const_int_of(f, induction.initial)? != (0, 64) {
        return None;
    }
    let mask = &mask_ops[states.len()..mask_ops.len() - 1];
    let body = &take_ops[..take_ops.len() - 1];
    let valid = |i: &Inst| {
        i.flags == InstFlags::NONE
            && match i.op {
                Opcode::ICmp => ICmpPred::from_u16(i.aux).is_some(),
                Opcode::Load => i.aux == 0 && f.value_type(i.result) == Some(I),
                Opcode::Shl | Opcode::Add | Opcode::PtrOffset | Opcode::Select => true,
                _ => false,
            }
    };
    if !mask.iter().chain(body).all(valid)
        || !mask.iter().any(|i| i.op == Opcode::Load)
        || !body.iter().any(|i| i.op == Opcode::Load)
        || !body.iter().any(|i| i.op == Opcode::Select)
    {
        return None;
    }
    let mut merge = Vec::new();
    for &p in latch.iter().take_while(|i| i.op == Opcode::Phi) {
        merge.push((p.result, phi(f, p, skip_pred)?, phi(f, p, take)?));
    }
    let rest = &latch[merge.len()..];
    if merge.len() != states.len() - 1
        || (rest.len() != 2 && rest.len() != 3)
        || rest[rest.len() - 2].result != test
        || (rest.len() == 3 && rest[0].result != next)
        || !states.iter().all(|s| {
            s.value == iv
                || merge
                    .iter()
                    .any(|&(r, old, _)| s.next == r && s.value == old)
        })
    {
        return None;
    }
    let mut mask = mask.to_vec();
    if rest.len() == 3 {
        mask.push(inc);
    }
    // The induction update is the only non-PHI operation moved across
    // the conditional. It is a wrapping add of the current index and one.
    if !mask.iter().any(|i| i.result == next) {
        return None;
    }
    let mut work = Vec::with_capacity(body.len() + usize::from(guard_inst.is_some()));
    if let Some(gi) = guard_inst {
        work.push(gi);
    }
    work.extend_from_slice(body);
    Some(Scan {
        pre,
        head,
        back,
        index: iv,
        len,
        invert_cond,
        limit: (n - 1) / WIDTH * WIDTH,
        states,
        mask,
        condition,
        take: work,
        merge,
    })
}

pub(super) fn run(f: &mut Function, cfg: &CfgInfo, dom: &DomTree, lp: &LoopInfo) -> Option<()> {
    let s = analyze(f, cfg, dom, lp)?;
    unlink_inst_clean(f, f.blocks[s.pre.index()].last_inst);
    let mut b = FunctionBuilder::new(f);
    let first = b.create_block();
    b.switch_to_block(s.pre);
    // For every lane in the prefix, index < limit <= len (or bounds were already
    // proven statically when `s.len` is `None`). A short slice goes straight to
    // the original loop with unchanged state.
    let limit = b.const_int(I, s.limit);
    if let Some(len) = s.len {
        let ok = b.icmp(ICmpPred::Uge, len, limit);
        b.branch(ok, first, s.head);
    } else {
        b.jump(first);
    }
    b.switch_to_block(first);
    let mut headers = Vec::new();
    let mut values = Values::default();
    for state in &s.states {
        let (id, x) = b.phi(I, &[(s.pre, state.initial)]);
        headers.push(id);
        values.insert(state.value, x);
    }
    for _ in 0..WIDTH {
        for &i in &s.mask {
            copy_op(&mut b, &mut values, i);
        }
        let from = b.current_block();
        let take = b.create_block();
        let join = b.create_block();
        if s.invert_cond {
            b.branch(mapped(&values, s.condition), join, take);
        } else {
            b.branch(mapped(&values, s.condition), take, join);
        }
        b.switch_to_block(take);
        for &i in &s.take {
            copy_op(&mut b, &mut values, i);
        }
        b.jump(join);
        b.switch_to_block(join);
        for &(r, skip, use_it) in &s.merge {
            let (_, val) = b.phi(
                I,
                &[
                    (from, mapped(&values, skip)),
                    (take, mapped(&values, use_it)),
                ],
            );
            values.insert(r, val);
        }
        for state in &s.states {
            values.insert(state.value, values[&state.next]);
        }
    }
    let last = b.current_block();
    let again = b.icmp(ICmpPred::Ult, values[&s.index], limit);
    b.branch(again, first, s.head);
    for (state, ph) in s.states.iter().zip(headers) {
        let x = values[&state.value];
        b.add_phi_incoming(ph, last, x);
        if s.len.is_some() {
            b.add_phi_incoming(state.id, last, x);
        }
    }
    if s.len.is_none() {
        for state in &s.states {
            let x = values[&state.value];
            set_inputs(f, state, last, x, s.back, state.next);
        }
    }
    Some(())
}

#[cfg(test)]
#[path = "masked_scan_tests.rs"]
mod tests;
