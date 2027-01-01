//! Shrink-wrap a full-slot snapshot around a conditional call. The original
//! slot may have escaped. Save and restore it even for calls without explicit
//! pointer arguments, and update its fields only in the copy-back block.
use super::*;

pub(super) fn try_forward(
    f: &mut Function,
    analyses: &mut FunctionAnalysisCache,
    writes: &[Vec<(InstId, ValueId)>],
    uses: &[Vec<InstId>],
    roots: &[Option<SlotId>],
    ptrs: &FxHashMap<ValueId, SlotPtrInfo>,
) -> bool {
    // Reuse the full-size, nonvolatile AddrOfSlot writes and exact
    // NoEscape use lists already collected by the byval forwarder.
    let mut attempts = 0;
    for (i, list) in writes.iter().enumerate() {
        let &[(save, src)] = list.as_slice() else {
            continue;
        };
        let Some(a) = roots.get(src.index()).copied().flatten() else {
            continue;
        };
        let ops = f.inst_raw_operands(&f.insts[save.index()]);
        let tmp = ValueId::new(ops[0]);
        let len = ValueId::new(ops[2]);
        let align = ops[3];
        let orig = &f.slots[a.index()];
        let buf = &f.slots[i];
        if i == a.index()
            || !ptrs.contains_key(&tmp)
            || orig.scalable
            || orig.size != buf.size
            || orig.align < buf.align
            || buf.size == 0
        {
            continue;
        }
        let Some(&back) = uses[i].iter().find(|&&id| {
            let inst = &f.insts[id.index()];
            inst.op == Opcode::Memcpy
                && !inst.flags.contains(InstFlags::VOLATILE)
                && f.inst_raw_operands(inst)
                    .starts_with(&[src.raw(), tmp.raw(), len.raw()])
        }) else {
            continue;
        };
        attempts += 1;
        if attempts > 4 {
            break;
        }
        let Some(Plan(call)) = check(f, analyses.cfg(f), &uses[i], ptrs, tmp, save, back) else {
            continue;
        };
        if let Some(id) = call
            && analyses.dom_tree(f).dominates(
                f.inst_links[id.index()].block,
                f.inst_links[back.index()].block,
            )
        {
            continue;
        }

        forget_alias_scopes_through(f, [tmp]);
        batch_unlink_insts_clean(f, &[save, back]);
        let mut replacements = FxHashMap::default();
        replacements.insert(tmp, src);
        batch_replace_uses(f, &replacements);
        if let Some(id) = call {
            let next = f.inst_links[id.index()].next;
            insert_memcpy_before(f, id, tmp, src, len, align);
            insert_memcpy_before(f, next, src, tmp, len, align);
        }
        return true;
    }
    false
}

struct Plan(Option<InstId>);

fn check(
    f: &Function,
    cfg: &CfgInfo,
    uses: &[InstId],
    ptrs: &FxHashMap<ValueId, SlotPtrInfo>,
    tmp: ValueId,
    save: InstId,
    back: InstId,
) -> Option<Plan> {
    let start = f.inst_links[save.index()].block;
    let end = f.inst_links[back.index()].block;
    if start == end {
        return None;
    }
    let slot = ptrs.get(&tmp)?.slot;
    let buf = &f.slots[slot.index()];
    let is_tmp = |v| ptrs.get(&v).is_some_and(|p| p.slot == slot);
    let mut call = None;
    let mut accesses = FxHashSet::default();

    // Queue a block only after all its incoming edges were traversed.
    // A cycle, extra entry or missing path to the copy-back leaves an
    // unprocessed edge. The copy-back terminates the walk.
    let mut queue = vec![start];
    let mut pos = 0;
    let mut pending = 0usize;
    while pos < queue.len() {
        if queue.len() > 16 {
            return None;
        }
        let bb = queue[pos];
        pos += 1;
        let mut active = bb != start;
        for id in f.block_insts(bb) {
            if !active {
                active = id == save;
                continue;
            }
            if id == back {
                break;
            }
            let inst = &f.insts[id.index()];
            let ops = f.inst_raw_operands(inst);
            match inst.op {
                Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::ICmp
                | Opcode::ZExt
                | Opcode::Trunc
                | Opcode::Select
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::LShr
                | Opcode::Shl
                | Opcode::Branch
                | Opcode::Jump => {}
                Opcode::PtrOffset if is_tmp(inst.result) => {
                    accesses.insert(id);
                }
                Opcode::Call if bb != end && call.is_none() => call = Some(id),
                Opcode::Load | Opcode::Store => {
                    let store = inst.op == Opcode::Store;
                    let ptr = ptrs.get(&ValueId::new(ops[0]))?;
                    let val = if store {
                        ValueId::new(ops[1])
                    } else {
                        inst.result
                    };
                    // Eight bytes is an upper bound for pointer width on all targets.
                    let width = f.value_type(val)?.byte_size(8)?;
                    let align = ops[if store { 2 } else { 1 }].max(1);
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || ptr.slot != slot
                        || (store && (bb != end || is_tmp(val)))
                        || ptr.offset < 0
                        || ptr.offset.checked_add(i128::from(width))? > i128::from(buf.size)
                        || align > buf.align
                        || ptr.offset % i128::from(align) != 0
                    {
                        return None;
                    }
                    accesses.insert(id);
                }
                _ => return None,
            }
        }
        if bb == end {
            continue;
        }
        let succs = cfg.succs(bb);
        if succs.is_empty() {
            return None;
        }
        for &succ in succs {
            if queue.contains(&succ) || succ.index() == 0 {
                return None;
            }
            pending += 1;
            let preds = cfg.preds(succ);
            if preds.iter().all(|p| queue[..pos].contains(p)) {
                pending = pending.checked_sub(preds.len())?;
                queue.push(succ);
            }
        }
    }
    if pending != 0 || !queue.contains(&end) || accesses.is_empty() {
        return None;
    }

    // No other observations, even through a second address of this slot.
    // Every derived pointer must be computed inside the checked region,
    // where the original source is known to dominate its new uses.
    for &id in uses {
        if id == save || id == back {
            continue;
        }
        let inst = &f.insts[id.index()];
        if !accesses.contains(&id) {
            return None;
        }
        let base = ValueId::new(f.inst_raw_operands(inst)[0]);
        if base != tmp && f.insts[f.value_meta(base)?.def as usize].op != Opcode::PtrOffset {
            return None;
        }
    }
    Some(Plan(call))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{CallingConv, ModuleBuilder, Signature, TargetSpec};

    #[test]
    fn snapshot_only_on_call_path() {
        for case in [
            "call", "pure", "early", "write", "volatile", "escape", "lifetime", "cycle", "later",
            "short",
        ] {
            let mut m = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let ext = m.declare_extern(
                "opaque",
                Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            );
            let id = m.declare_function("update", vec![], vec![TypeId::I64], CallingConv::Rust);
            let mut b = m.build_function(id);
            let start = b.create_block();
            let side = b.create_block();
            let end = b.create_block();
            b.switch_to_block(start);
            let a = b.create_slot(64, 8);
            let t = b.create_slot(64, 8);
            let tmp = b.addr_of_slot(t);
            let off = b.const_int(TypeId::I64, 8);
            let early = (case == "early").then(|| b.ptr_offset(tmp, off));
            let src = b.addr_of_slot(a);
            b.call(ext, &[src], TypeId::VOID, None, None);
            let n = b.const_int(TypeId::I64, 64);
            b.memcpy(tmp, src, n, 8, false);
            let field = early.unwrap_or_else(|| b.ptr_offset(tmp, off));
            let tag = b.load(field, TypeId::I64, 8);
            let cond = b.icmp(ICmpPred::Eq, tag, off);
            b.branch(cond, side, end);

            b.switch_to_block(side);
            if case == "write" {
                b.store(src, off, 8);
            }
            if case == "lifetime" {
                b.lifetime_end(t);
                b.lifetime_start(t);
            }
            if case != "pure" {
                let arg = if case == "escape" { field } else { src };
                b.call(ext, &[arg], TypeId::VOID, None, None);
            }
            if case == "cycle" {
                b.branch(cond, side, end);
            } else {
                b.jump(end);
            }
            b.switch_to_block(end);
            b.store(field, n, 8);
            b.memcpy(
                src,
                tmp,
                if case == "short" { off } else { n },
                8,
                case == "volatile",
            );
            let result = b.load(if case == "later" { tmp } else { src }, TypeId::I64, 8);
            b.ret(&[result]);
            b.finish();

            let mut m = m.finish();
            let f = m.defined_func_mut(id).unwrap();
            let (escapes, live, _) = compute_escape_map_with_live(f, None);
            let (map, dq) = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
            let changed = forward_byval_moved_arg_slots(
                f,
                None,
                &mut FunctionAnalysisCache::default(),
                &live,
                &escapes,
                &map,
                &dq,
            );
            assert_eq!(changed, matches!(case, "call" | "pure"), "{case}");
            if !changed {
                continue;
            }
            let projection = &f.insts[f.value_meta(field).unwrap().def as usize];
            assert_eq!(f.inst_raw_operands(projection)[0], src.raw());
            for bb in [start, end] {
                assert!(
                    f.block_insts(bb)
                        .all(|i| f.insts[i.index()].op != Opcode::Memcpy)
                );
            }
            let ops: Vec<_> = f.block_insts(side).map(|i| &f.insts[i.index()]).collect();
            if case == "pure" {
                assert_eq!(ops.len(), 1);
            } else {
                assert_eq!(
                    ops.iter().map(|i| i.op).collect::<Vec<_>>(),
                    [Opcode::Memcpy, Opcode::Call, Opcode::Memcpy, Opcode::Jump]
                );
                assert_eq!(
                    f.inst_raw_operands(ops[0]),
                    &[tmp.raw(), src.raw(), n.raw(), 8]
                );
                assert_eq!(
                    f.inst_raw_operands(ops[2]),
                    &[src.raw(), tmp.raw(), n.raw(), 8]
                );
            }
        }
    }
}
