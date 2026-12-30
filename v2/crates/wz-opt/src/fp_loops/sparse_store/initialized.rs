//! Prove that overwriting an unchanged lane is legal. Only a private,
//! initialized, writable allocation permits the full-width store. Check
//! its extent, the null and empty paths, and every intervening effect.
use super::*;
use crate::analysis::{AllocatorKind, classify_callee_allocator};
use wz_ir::CallTarget;

fn size(f: &Function, bytes: ValueId) -> Option<u128> {
    if let Some((n, 64)) = const_int_of(f, bytes) {
        return Some(n);
    }
    let inst = def(f, bytes)?;
    if inst.op != Opcode::ExtractResult || inst.aux != 0 || f.value_type(bytes)? != I {
        return None;
    }
    let agg = def(f, ValueId::new(*f.inst_raw_operands(&inst).first()?))?;
    if agg.op != Opcode::MulOverflow {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&agg) else {
        return None;
    };
    let (a, 64) = const_int_of(f, ValueId::new(a))? else {
        return None;
    };
    let (b, 64) = const_int_of(f, ValueId::new(b))? else {
        return None;
    };
    a.checked_mul(b).filter(|p| *p <= i64::MAX as u128)
}

fn private(f: &Function, base: ValueId, i: Inst) -> bool {
    use Opcode::*;
    if i.flags != InstFlags::NONE {
        return false;
    }
    match i.op {
        Store => {
            let &[p, x, 8] = f.inst_raw_operands(&i) else {
                return false;
            };
            let (p, x) = (ValueId::new(p), ValueId::new(x));
            let mut root = p;
            for _ in 0..3 {
                let Some((parent, _)) = binary_args(f, root, PtrOffset) else {
                    break;
                };
                root = parent;
            }
            if root != base || f.value_type(x) != Some(I) {
                return false;
            }
            const_int_of(f, x).is_some()
                || binary_args(f, x, Add).is_some_and(|(old, c)| {
                    const_int_of(f, c).is_some()
                        && def(f, old).is_some_and(|v| {
                            v.op == Load && f.inst_raw_operands(&v) == [p.raw(), 8]
                        })
                })
        }
        Phi | ConstZero | ConstInt | Branch | Jump | ICmp | Load | PtrOffset | Add | Sub | Mul
        | And | Or | Xor | LShr | AShr | Shl | SRem | URem | Select | Bitcast | VecSplat
        | VecExtractLane | VecShuffle | Ctz => true,
        _ => false,
    }
}

pub(in crate::pipeline::fp_loops) fn available(
    f: &Function,
    g: &CfgInfo,
    module: &Module,
    h: BlockId,
    base: ValueId,
    n: u128,
) -> Option<()> {
    use Opcode::*;
    // The vector may be dangling only on the size-zero edge. Prove
    // that edge impossible using the same SSA value passed to alloc.
    let ptr = def(f, base)?;
    let root = if ptr.op == Call {
        // Direct non-zero `alloc_zeroed` call after constant size folding:
        // verify the allocator kind, byte size, null-check branch, and that
        // no instruction after the call in `create` escapes `base`.
        let CallTarget::Direct(fid) = f.aux_calls.get(ptr.aux as usize)?.target else {
            return None;
        };
        if classify_callee_allocator(module, fid)? != AllocatorKind::AllocZeroed {
            return None;
        }
        let &[size_arg, _] = f.inst_raw_operands(&ptr) else {
            return None;
        };
        if size(f, ValueId::new(size_arg))? < 8 * n {
            return None;
        }
        let def_id = InstId::new(f.value_meta(base)?.def);
        let create = f.inst_links[def_id.index()].block;
        let (a, null, _, success) = branch(f, create, ICmpPred::Eq)?;
        if a != base || def(f, null)?.op != ConstZero {
            return None;
        }
        let mut after_call = false;
        for id in f.block_insts(create) {
            if id == def_id {
                after_call = true;
                continue;
            }
            if after_call {
                let i = f.insts[id.index()];
                if !matches!(i.op, ConstZero | ICmp | Branch) {
                    return None;
                }
            }
        }
        success
    } else if ptr.op == IntToPtr {
        let &[word] = f.inst_raw_operands(&ptr) else {
            return None;
        };
        let phi = def(f, ValueId::new(word))?;
        if phi.op != Phi || phi.ops_len != 4 {
            return None;
        }
        let root = f.inst_links[f.value_meta(base)?.def as usize].block;
        if f.inst_links[f.value_meta(phi.result)?.def as usize].block != root {
            return None;
        }
        if g.preds(root).len() != 2 {
            return None;
        }
        let mut arms = f.phi_incomings(&phi);
        if const_int_of(f, arms[1].1).is_some() {
            arms.swap(0, 1);
        }
        let [(empty, dangling), (full, word)] = arms[..] else {
            return None;
        };
        const_int_of(f, dangling)?;
        if g.succs(empty) != [root] || g.succs(full) != [root] {
            return None;
        }
        let back = def(f, word)?;
        if back.op != PtrToInt {
            return None;
        }
        let &[p] = f.inst_raw_operands(&back) else {
            return None;
        };
        let alloc = ValueId::new(p);
        let call = def(f, alloc)?;
        if call.op != Call {
            return None;
        }
        let CallTarget::Direct(fid) = f.aux_calls.get(call.aux as usize)?.target else {
            return None;
        };
        if classify_callee_allocator(module, fid)? != AllocatorKind::AllocZeroed {
            return None;
        }
        let &[size_arg, _] = f.inst_raw_operands(&call) else {
            return None;
        };
        let bytes = ValueId::new(size_arg);
        if size(f, bytes)? < 8 * n {
            return None;
        }
        let &[check] = g.preds(empty) else {
            return None;
        };
        let &[create] = g.preds(full) else {
            return None;
        };
        let (x, y, zero, nonzero) = branch(f, check, ICmpPred::Eq)?;
        if (x, zero, nonzero) != (bytes, empty, create) || const_int_of(f, y)? != (0, 64) {
            return None;
        }
        let (a, null, _, success) = branch(f, create, ICmpPred::Eq)?;
        if success != full
            || a != alloc
            || def(f, null)?.op != ConstZero
            || f.inst_links[f.value_meta(alloc)?.def as usize].block != create
            || !f.block_insts(create).all(|id| {
                let i = f.insts[id.index()];
                i.result == alloc || matches!(i.op, ConstZero | ICmp | Branch)
            })
            || !f
                .block_insts(full)
                .all(|id| matches!(f.insts[id.index()].op, PtrToInt | Jump))
        {
            return None;
        }
        root
    } else {
        return None;
    };
    // Walk every path back to the allocation, including the enclosing
    // loop. Nonlocal calls and even partially initialized stores fail.
    let mut seen = FxHashSet::default();
    let mut work = vec![h];
    while let Some(bb) = work.pop() {
        if !seen.insert(bb) {
            continue;
        }
        if seen.len() > 64 || (bb.index() == 0 && bb != root) {
            return None;
        }
        for id in f.block_insts(bb) {
            let i = f.insts[id.index()];
            if i.result != base && !private(f, base, i) {
                return None;
            }
        }
        if bb != root {
            work.extend_from_slice(g.preds(bb));
        }
    }
    seen.contains(&root).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, ModuleBuilder, Signature, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn full_width_stores_require_private_initialized_space() {
        const P: TypeId = TypeId::PTR;
        for (symbol, capacity, escape, expected) in [
            ("__rust_alloc_zeroed", 512, false, true),
            ("__rust_alloc", 512, false, false),
            ("__rust_alloc_zeroed", 504, false, false),
            ("__rust_alloc_zeroed", 512, true, false),
            ("__rust_alloc_zeroed", 0, false, false),
        ] {
            let mut m = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let alloc = m.declare_extern(
                symbol,
                Signature::new(vec![I, I], vec![P], CallingConv::Rust),
            );
            let observe =
                m.declare_extern("observe", Signature::new(vec![P], vec![I], CallingConv::C));
            let fid = m.declare_function("check_private", vec![], vec![I], CallingConv::Rust);
            let mut b = m.build_function(fid);
            let [check, empty, create, fail, success, root, scan] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(check);
            let size = b.const_int(I, capacity);
            let align = b.const_int(I, 8);
            let z = b.const_int(I, 0);
            let skip = b.icmp(ICmpPred::Eq, size, z);
            b.branch(skip, empty, create);
            b.switch_to_block(empty);
            b.jump(root);
            b.switch_to_block(create);
            let ptr = b.call(alloc, &[size, align], P, None, None).unwrap();
            let null = b.const_zero(P);
            let bad = b.icmp(ICmpPred::Eq, ptr, null);
            b.branch(bad, fail, success);
            b.switch_to_block(fail);
            b.ret(&[z]);
            b.switch_to_block(success);
            let raw = b.cast(Opcode::PtrToInt, ptr, I);
            b.jump(root);
            b.switch_to_block(root);
            let (_, v) = b.phi(I, &[(empty, align), (success, raw)]);
            let base = b.cast(Opcode::IntToPtr, v, P);
            if escape {
                b.call(observe, &[base], I, None, None);
            }
            b.jump(scan);
            b.switch_to_block(scan);
            b.jump(scan);
            b.finish();
            let module = m.finish();
            verify_module(&module).unwrap();
            let f = module.defined_func(fid).unwrap();
            assert_eq!(
                available(f, &CfgInfo::compute(f), &module, scan, base, 64).is_some(),
                expected
            );
        }
    }
}
