//! A flag can stabilize even when one path keeps its old, tested value.
use super::*;
use crate::passes::util::const_int_of;
use wz_ir::TypeId;

pub(super) fn back(f: &Function, phi: &Inst, latch: BlockId) -> Option<ValueId> {
    f.inst_raw_operands(phi)
        .as_chunks::<2>()
        .0
        .iter()
        .find(|p| p[0] == latch.raw())
        .map(|p| ValueId::new(p[1]))
}

fn def(f: &Function, v: ValueId) -> Option<usize> {
    let m = f.value_meta(v)?;
    let i = m.def as usize;
    (!m.flags.contains(ValueFlags::IS_PARAM) && f.insts.get(i)?.result == v).then_some(i)
}

// A low-bit test proves the entire byte only if every path into the
// phi web originates at zero or one. Bound the walk, including cycles.
fn boolean(f: &Function, v: ValueId) -> bool {
    let mut todo = vec![v];
    let mut seen = Vec::new();
    while let Some(x) = todo.pop() {
        if seen.contains(&x) || matches!(const_int_of(f, x), Some((0 | 1, _))) {
            continue;
        }
        let Some(i) = def(f, x) else { return false };
        let phi = &f.insts[i];
        if phi.op != Opcode::Phi || seen.len() >= 16 || phi.ops_len > 12 {
            return false;
        }
        seen.push(x);
        f.for_each_phi_incoming(phi, |_, y| todo.push(y));
    }
    true
}

// The old flag can reach the latch via the comparison block only
// when that block's unique incoming edge tested it successfully.
fn guarded(f: &Function, cfg: &CfgInfo, pred: BlockId, flag: ValueId) -> bool {
    let [guard] = *cfg.preds(pred) else {
        return false;
    };
    let term = &f.insts[f.blocks[guard.index()].last_inst.index()];
    let [cond, yes, no] = *f.inst_raw_operands(term) else {
        return false;
    };
    if term.op != Opcode::Branch || yes != pred.raw() || no == yes {
        return false;
    }
    let c = ValueId::new(cond);
    if c == flag {
        return true;
    }
    let Some(i) = def(f, c) else { return false };
    let test = &f.insts[i];
    test.op == Opcode::Trunc && f.inst_raw_operands(test) == [flag.raw()] && boolean(f, flag)
}

pub(super) fn steady(f: &Function, cfg: &CfgInfo, phi: &Inst, latch: BlockId) -> Option<u128> {
    let v = back(f, phi, latch)?;
    let (bits, width) = if let Some(c) = const_int_of(f, v) {
        c
    } else {
        if !matches!(f.value_type(v)?, TypeId::I1 | TypeId::I8) {
            return None;
        }
        let i = def(f, v)?;
        let join = &f.insts[i];
        if f.inst_links[i].block != latch || join.op != Opcode::Phi || join.ops_len != 4 {
            return None;
        }
        let mut one = None;
        for (p, x) in f.phi_incomings(join) {
            if x == phi.result && guarded(f, cfg, p, x) {
                continue;
            }
            let c = const_int_of(f, x)?;
            if c.0 != 1 {
                return None;
            }
            one = Some(c);
        }
        one?
    };
    f.inst_raw_operands(phi)
        .as_chunks::<2>()
        .0
        .iter()
        .any(|&[p, x]| p != latch.raw() && const_int_of(f, ValueId::new(x)) != Some((bits, width)))
        .then_some(bits)
}

// All original non-backedge predecessors now enter the peeled header.
// Keep their values distinct, including the index and payload.
pub(super) fn initial(f: &mut Function, id: InstId, latch: BlockId, peeled: BlockId) -> ValueId {
    let phi = f.insts[id.index()];
    let pairs = f.inst_raw_operands(&phi).as_chunks::<2>().0;
    if let [a, b] = pairs {
        return ValueId::new(if a[0] == latch.raw() { b[1] } else { a[1] });
    }
    let mut ops = Vec::new();
    for pair in pairs {
        if pair[0] != latch.raw() {
            ops.extend_from_slice(pair);
        }
    }
    let ty = f.value_type(phi.result).unwrap();
    let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = f.push_operands(&ops);
    f.append_inst(
        peeled,
        Inst {
            result,
            ops_start,
            ops_len,
            ..phi
        },
    );
    result
}

#[cfg(test)]
#[test]
fn guarded_latch_two_entries() {
    use super::tests::eval_i64;
    use wz_ir::{ICmpPred, ModuleBuilder, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    for (seed, invert, peel) in [(1, false, true), (1, true, false), (3, false, false)] {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function(
            "scan",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(id);
        let [entry, alt, head, check, set, latch, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let n = b.param(0);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let absent = b.const_int(TypeId::I8, 0);
        let present = b.const_int(TypeId::I8, 1);
        let initial = b.const_int(TypeId::I8, seed);
        let empty = b.icmp(ICmpPred::Eq, n, zero);
        b.branch(empty, head, alt);
        b.switch_to_block(alt);
        b.jump(head);
        b.switch_to_block(head);
        let (idx, i) = b.phi(TypeId::I64, &[(entry, zero), (alt, one)]);
        let (tag, flag) = b.phi(TypeId::I8, &[(entry, absent), (alt, initial)]);
        let seen = b.cast(Opcode::Trunc, flag, TypeId::I1);
        if invert {
            b.branch(seen, set, check);
        } else {
            b.branch(seen, check, set);
        }
        b.switch_to_block(check);
        let skip = b.icmp(ICmpPred::Ult, i, n);
        b.branch(skip, latch, set);
        b.switch_to_block(set);
        b.jump(latch);
        b.switch_to_block(latch);
        let (_, carried) = b.phi(TypeId::I8, &[(check, flag), (set, present)]);
        let next = b.add(i, one);
        b.add_phi_incoming(idx, latch, next);
        b.add_phi_incoming(tag, latch, carried);
        let again = b.icmp(ICmpPred::Ult, next, n);
        b.branch(again, head, exit);
        b.switch_to_block(exit);
        let out = b.cast(Opcode::ZExt, flag, TypeId::I64);
        let result = b.add(out, i);
        b.ret(&[result]);
        b.finish();
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let run = |m: &Module| [0, 1, 2, 7].map(|n| eval_i64(m, id, &[n]));
        let before = run(&m);
        let f = m.defined_func_mut(id).unwrap();
        let mut a = FunctionAnalysisCache::default();
        let (cfg, dom, loops) = a.cfg_dom_loops(f);
        let lp = &loops.loops[0];
        assert_eq!(loop_has_first_flag_phi_shape(f, cfg, lp), peel);
        assert_eq!(peel_first_iteration_flag_loop(f, cfg, dom, lp), peel);
        verify_module(&m).unwrap();
        assert_eq!(run(&m), before);
    }
}
