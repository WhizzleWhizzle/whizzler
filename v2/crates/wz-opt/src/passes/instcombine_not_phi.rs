//! Distribute an i1 inversion over a two-way join with one constant arm.
use super::{
    BlockId, Function, Inst, InstId, Opcode, TypeId, ValueId, batch_unlink_insts_clean,
    const_int_of, def_inst_id, insert_const_int_before, insert_unary_before, value_use_counts,
};

fn jump_to(f: &Function, pred: BlockId, join: BlockId) -> Option<InstId> {
    let id = f.blocks.get(pred.index())?.last_inst;
    let term = f.insts.get(id.index())?;
    (term.op == Opcode::Jump && f.inst_raw_operands(term) == [join.raw()]).then_some(id)
}

pub(super) fn fold(f: &mut Function, pairs: &[(InstId, InstId)]) -> bool {
    let mut uses = None;
    let mut branch_conds = None;
    let mut dead = Vec::new();
    for &(not, phi) in pairs {
        let join = f.inst_links[phi.index()].block;
        let p = f.insts[phi.index()];
        let result = f.insts[not.index()].result;
        let &[a, x, b, y] = f.inst_raw_operands(&p) else {
            continue;
        };
        if a == b || a == join.raw() || b == join.raw() || f.inst_links[not.index()].block != join {
            continue;
        }
        let (x, y) = (ValueId::new(x), ValueId::new(y));
        let (k, v, bit) = match (const_int_of(f, x), const_int_of(f, y)) {
            (Some((c, 1)), None) => (x, y, c),
            (None, Some((c, 1))) => (y, x, c),
            _ => continue,
        };
        // Avoid pushing inversions around loop-carried chains of PHIs and NOTs.
        if v == result
            || def_inst_id(f, v).is_some_and(|(_, i)| matches!(i.op, Opcode::Phi | Opcode::Not))
        {
            continue;
        }
        let (kp, vp) = if k == x { (a, b) } else { (b, a) };
        let Some(vt) = jump_to(f, BlockId::new(vp), join) else {
            continue;
        };
        // A branch can invert its successors without materializing either NOT.
        let term = &f.insts[f.blocks[join.index()].last_inst.index()];
        if term.op == Opcode::Branch && f.inst_raw_operands(term).first() == Some(&result.raw()) {
            continue;
        }
        // CFG simplification can also flip a branch in a later block.
        let conditions = branch_conds.get_or_insert_with(|| {
            f.blocks
                .iter()
                .filter_map(|b| f.insts.get(b.last_inst.index()))
                .filter(|t| t.op == Opcode::Branch)
                .filter_map(|t| f.inst_raw_operands(t).first().copied())
                .collect::<super::FxHashSet<_>>()
        });
        if conditions.contains(&result.raw()) {
            continue;
        }
        let counts = uses.get_or_insert_with(|| value_use_counts(f));
        if counts[p.result.index()] != 1 {
            continue;
        }
        let kid = InstId::new(f.values[k.index()].def);
        // A private constant can be replaced at its definition even on a critical edge.
        let kt = if counts[k.index()] == 1 {
            dead.push(kid);
            kid
        } else if let Some(term) = jump_to(f, BlockId::new(kp), join) {
            term
        } else {
            continue;
        };
        let inv_k = insert_const_int_before(f, kt, TypeId::I1, bit ^ 1);
        let inv_v = insert_unary_before(f, vt, Opcode::Not, TypeId::I1, v);
        let (lhs, rhs) = if k == x {
            (inv_k, inv_v)
        } else {
            (inv_v, inv_k)
        };
        let (ops_start, ops_len) = f.push_operands(&[a, lhs.raw(), b, rhs.raw()]);

        // Keep the NOT's value and range. Batch removal scrubs the obsolete PHI range.
        let id = f.insert_inst_before(
            phi,
            Inst {
                result,
                ops_start,
                ops_len,
                ..p
            },
        );
        f.values[result.index()].def = id.raw();
        f.insts[not.index()].result = ValueId::INVALID;
        dead.extend([phi, not]);
    }
    batch_unlink_insts_clean(f, &dead);
    !dead.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::FunctionAnalysisCache;
    use wz_ir::{CallingConv, InstFlags, ModuleBuilder, ValueRange, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn invert_only_the_dynamic_edge() {
        for bit in [0, 1] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let slow = mb.declare_extern(
                "slow",
                wz_ir::Signature::new(vec![], vec![TypeId::I1], CallingConv::Rust),
            );
            let id = mb.declare_function(
                "test",
                vec![TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(id);
            let [entry, fast, cold, join] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            b.branch(b.param(0), fast, cold);
            b.switch_to_block(fast);
            let k = b.const_int(TypeId::I1, bit);
            b.jump(join);
            b.switch_to_block(cold);
            let call = b.call(slow, &[], TypeId::I1, None, None).unwrap();
            b.jump(join);
            b.switch_to_block(join);
            let mut edges = [(fast, k), (cold, call)];
            if bit == 0 {
                edges.reverse();
            }
            let (_, p) = b.phi(TypeId::I1, &edges);
            let c = b.param(0);
            let other = [(fast, if bit == 0 { k } else { c }), (cold, c)];
            let (sibling, q) = b.phi(TypeId::I1, &other);
            b.set_value_range(p, ValueRange { lo: 0, hi: 1 });
            let r = b.unop(Opcode::Not, InstFlags::NONE, p);
            b.set_value_range(r, ValueRange { lo: 0, hi: 1 });
            let out = b.binop(Opcode::Xor, InstFlags::NONE, r, q);
            b.ret(&[out]);
            b.finish();
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let f = m.defined_func_mut(id).unwrap();
            assert!(super::super::run(f, &mut FunctionAnalysisCache::new()).0);
            assert!(f.value_range(p).is_none());
            assert!(f.value_range(r).is_some());
            assert_eq!(f.phi_incomings(&f.insts[sibling.index()]), other);
            let (_, phi) = def_inst_id(f, r).unwrap();
            let incoming = f.phi_incomings(&phi);
            assert_eq!(incoming.len(), 2);
            for ((pred, v), (expected, _)) in incoming.into_iter().zip(edges) {
                assert_eq!(pred, expected);
                if pred == fast {
                    assert_eq!(const_int_of(f, v), Some((bit ^ 1, 1)));
                } else {
                    let (iid, inv) = def_inst_id(f, v).unwrap();
                    assert_eq!(f.inst_links[iid.index()].block, cold);
                    assert_eq!(inv.op, Opcode::Not);
                    assert_eq!(f.inst_raw_operands(&inv), &[call.raw()]);
                }
            }
            let ops = |bb| {
                f.block_insts(bb)
                    .map(|i| f.insts[i.index()].op)
                    .collect::<Vec<_>>()
            };
            assert_eq!(ops(cold), [Opcode::Call, Opcode::Not, Opcode::Jump]);
            assert_eq!(
                ops(join),
                [Opcode::Phi, Opcode::Phi, Opcode::Xor, Opcode::Return]
            );
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn preserve_not_for_later_branch() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let opaque = mb.declare_extern(
            "opaque",
            wz_ir::Signature::new(vec![], vec![TypeId::I1], CallingConv::Rust),
        );
        let id = mb.declare_function(
            "test",
            vec![TypeId::I1],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(id);
        let [entry, hot, cold, join, check, yes, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        b.branch(b.param(0), hot, cold);
        b.switch_to_block(hot);
        let k = b.const_int(TypeId::I1, 0);
        b.jump(join);
        b.switch_to_block(cold);
        let v = b.call(opaque, &[], TypeId::I1, None, None).unwrap();
        b.jump(join);
        b.switch_to_block(join);
        let (_, p) = b.phi(TypeId::I1, &[(hot, k), (cold, v)]);
        let r = b.unop(Opcode::Not, InstFlags::NONE, p);
        let other = b.call(opaque, &[], TypeId::I1, None, None).unwrap();
        b.branch(other, check, exit);
        b.switch_to_block(check);
        let out = b.call(opaque, &[], TypeId::I1, None, None).unwrap();
        b.branch(r, yes, exit);
        b.switch_to_block(yes);
        b.ret(&[out]);
        b.switch_to_block(exit);
        b.ret(&[other]);
        b.finish();
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let f = m.defined_func_mut(id).unwrap();
        assert!(!super::super::run(f, &mut FunctionAnalysisCache::new()).0);
        assert_eq!(def_inst_id(f, r).unwrap().1.op, Opcode::Not);
        verify_module(&m).unwrap();
    }

    #[test]
    fn skip_shared_phi_critical_edge_and_feedback() {
        for (shared, critical, feedback) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let id = mb.declare_function(
                "test",
                vec![TypeId::I1],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(id);
            let [entry, fast, slow, join] = std::array::from_fn(|_| b.create_block());
            let c = b.param(0);
            b.switch_to_block(entry);
            if feedback {
                b.jump(fast);
            } else {
                b.branch(c, fast, slow);
            }
            b.switch_to_block(fast);
            let k = b.const_int(TypeId::I1, 1);
            b.jump(join);
            b.switch_to_block(slow);
            if critical {
                b.branch(c, join, fast);
            } else {
                b.jump(join);
            }
            b.switch_to_block(join);
            let (phi, p) = b.phi(TypeId::I1, &[(fast, k)]);
            let r = b.unop(Opcode::Not, InstFlags::NONE, p);
            b.add_phi_incoming(phi, slow, if feedback { r } else { c });
            if feedback {
                let exit = b.create_block();
                b.branch(c, slow, exit);
                b.switch_to_block(exit);
                b.ret(&[c]);
            } else {
                let out = if shared {
                    b.binop(Opcode::Or, InstFlags::NONE, p, r)
                } else {
                    r
                };
                b.ret(&[out]);
            }
            b.finish();
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let f = m.defined_func_mut(id).unwrap();
            assert!(!super::super::run(f, &mut FunctionAnalysisCache::new()).0);
            verify_module(&m).unwrap();
        }
    }
}
