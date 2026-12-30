//! Eliminate the back edge of a counted loop proven to execute exactly once.
use super::*;
use crate::passes::util::replace_use_in_inst;

mod edge;

pub(super) fn fold(
    f: &mut Function,
    cached: &mut Option<CfgInfo>,
    dirty: &mut FxHashSet<BlockId>,
    level: OptLevel,
    users: &mut LazyValUses,
) -> bool {
    for bi in 1..f.blocks.len() {
        let first = f.blocks[bi].first_inst;
        let last = f.blocks[bi].last_inst;
        if first.is_invalid()
            || f.insts[first.index()].op != Opcode::Phi
            || f.insts[last.index()].op != Opcode::Branch
        {
            continue;
        }
        let head = BlockId::from_usize(bi);
        let Some((entry, body, exit, inputs)) = analyze(f, head, cached) else {
            if matches!(level, OptLevel::Default | OptLevel::Aggressive)
                && edge::specialize(f, head, cached, users)
            {
                return true;
            }
            continue;
        };
        // Entry now reaches the body with the initial values. Keep the header
        // on the exit edge so all uses outside the loop see the final values.
        let mut cur = f.blocks[body.index()].first_inst;
        while cur.is_valid() {
            for &(phi, init) in &inputs {
                replace_use_in_inst(f, cur, phi, init);
            }
            cur = f.inst_links[cur.index()].next;
        }
        rewrite_to_jump(f, entry, f.blocks[entry.index()].last_inst, body, dirty);
        rewrite_to_jump(f, head, last, exit, dirty);
        remove_phi_incoming(f, head, entry);
        return true;
    }
    false
}

type LoopInputs = (BlockId, BlockId, BlockId, Vec<(ValueId, ValueId)>);

fn analyze(f: &Function, head: BlockId, cached: &mut Option<CfgInfo>) -> Option<LoopInputs> {
    let term = f.blocks[head.index()].last_inst;
    let &[cond, body, exit] = f.inst_raw_operands(&f.insts[term.index()]) else {
        return None;
    };
    let (body, exit) = (BlockId::new(body), BlockId::new(exit));
    if body.index() == 0 || body == head || body == exit || exit == head {
        return None;
    }
    let latch = f.blocks[body.index()].last_inst;
    if latch.is_invalid()
        || f.insts[latch.index()].op != Opcode::Jump
        || f.inst_raw_operands(&f.insts[latch.index()]) != [head.raw()]
    {
        return None;
    }
    let cmp_id = f.inst_links[term.index()].prev;
    let cmp = f.insts.get(cmp_id.index())?;
    if cmp.op != Opcode::ICmp
        || cmp.result.raw() != cond
        || ICmpPred::from_u16(cmp.aux)? != ICmpPred::Ult
    {
        return None;
    }
    let &[iv, limit] = f.inst_raw_operands(cmp) else {
        return None;
    };
    let (limit, width) = const_int_of(f, ValueId::new(limit))?;
    let cfg = cached.get_or_insert_with(|| CfgInfo::compute(f));
    if !cfg.is_reachable(head)
        || cfg.preds[body.index()] != [head]
        || cfg.preds[head.index()].len() != 2
    {
        return None;
    }
    let entry = *cfg.preds[head.index()].iter().find(|&&b| b != body)?;
    let entry_end = f.blocks[entry.index()].last_inst;
    if entry == head || entry == exit || f.insts.get(entry_end.index())?.op != Opcode::Jump {
        return None;
    }
    let mut inputs = Vec::new();
    let mut proven = false;
    for iid in f.block_insts(head) {
        if iid == cmp_id {
            break;
        }
        let phi = &f.insts[iid.index()];
        if matches!(phi.op, Opcode::ConstInt | Opcode::ConstZero) {
            continue;
        }
        if phi.op != Opcode::Phi || inputs.len() >= 16 {
            return None;
        }
        let &[a, x, b, y] = f.inst_raw_operands(phi) else {
            return None;
        };
        let (init, next) = if a == entry.raw() && b == body.raw() {
            (x, y)
        } else if b == entry.raw() && a == body.raw() {
            (y, x)
        } else {
            return None;
        };
        let (init, next) = (ValueId::new(init), ValueId::new(next));
        let meta = f.value_meta(next)?;
        if meta.flags.contains(ValueFlags::IS_PARAM)
            || f.inst_links[meta.def as usize].block != body
        {
            return None;
        }
        if phi.result.raw() == iv {
            let (start, _) = const_int_of(f, init)?;
            let step = &f.insts[meta.def as usize];
            let &[lhs, rhs] = f.inst_raw_operands(step) else {
                return None;
            };
            if step.op != Opcode::Add || lhs != iv {
                return None;
            }
            let (delta, _) = const_int_of(f, ValueId::new(rhs))?;
            proven = start < limit && mask_bits(start.wrapping_add(delta), width) >= limit;
        }
        inputs.push((phi.result, init));
    }
    if !proven {
        return None;
    }
    // Skipping the first header visit must preserve dominance for every body input.
    for iid in f.block_insts(body) {
        let mut used = false;
        let inst = &f.insts[iid.index()];
        for_each_inst_value_use(f, inst, |v| {
            if let Some(m) = f.value_meta(v)
                && !m.flags.contains(ValueFlags::IS_PARAM)
                && f.inst_links[m.def as usize].block == head
                && f.insts[m.def as usize].op != Opcode::Phi
            {
                used = true;
            }
        });
        if used || inst.op == Opcode::Phi {
            return None;
        }
    }
    Some((entry, body, exit, inputs))
}

#[test]
fn fold_only_proven_one_trip() {
    use wz_ir::{CallingConv, ModuleBuilder, TargetSpec, verify_module};
    for (start, end, step, expected) in [
        (0, 8, 8, true),
        (8, 8, 8, false),
        (0, 9, 8, false),
        (1, u64::MAX, u64::MAX, false),
    ] {
        let mut m = ModuleBuilder::new(TargetSpec::host());
        let id = m.declare_function("count", vec![], vec![TypeId::I64], CallingConv::Rust);
        let mut b = m.build_function(id);
        let entry = b.create_block();
        let head = b.create_block();
        let body = b.create_block();
        let exit = b.create_block();
        b.switch_to_block(entry);
        let initial = b.const_int(TypeId::I64, start as u128);
        let bound = b.const_int(TypeId::I64, end as u128);
        let inc = b.const_int(TypeId::I64, step as u128);
        b.jump(head);
        b.switch_to_block(head);
        let (phi, iv) = b.phi(TypeId::I64, &[(entry, initial)]);
        let test = b.icmp(ICmpPred::Ult, iv, bound);
        b.branch(test, body, exit);
        b.switch_to_block(body);
        let next = b.add(iv, inc);
        b.add_phi_incoming(phi, body, next);
        b.jump(head);
        b.switch_to_block(exit);
        b.ret(&[iv]);
        b.finish();
        let mut m = m.finish();
        verify_module(&m).unwrap();
        let f = m.defined_func_mut(id).unwrap();
        let folded = fold(
            f, &mut None, &mut FxHashSet::default(),
            OptLevel::Aggressive, &mut LazyValUses::default(),
        );
        assert_eq!(folded, expected);
        f.recompute_cfg();
        verify_module(&m).unwrap();
    }
}
