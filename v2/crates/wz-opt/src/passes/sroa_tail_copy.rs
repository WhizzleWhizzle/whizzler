//! Bypass the last field of a staging slot even if its header is still live.

use super::*;

type Access = (InstId, Option<(i128, u64)>);

/// Find a suffix read preceded by either an exact suffix write or a full
/// initialization. Return the prefix length to keep in the latter case.
/// All other accesses must be confined to the prefix.
fn tail_pair(accesses: &[Access], size: u32) -> Option<(InstId, InstId, u32)> {
    let tail = accesses.iter().find_map(|&(_, span)| {
        let (off, len) = span?;
        (off > 0 && len > 0 && off.checked_add(i128::from(len))? == i128::from(size))
            .then_some((off, len))
    })?;
    let mut pair = [InstId::INVALID; 2];
    let mut next = pair.iter_mut();
    let mut prefix = 0;
    for &(iid, span) in accesses {
        let (off, len) = span?;
        if next.len() == 2 && off == 0 && len == u64::from(size) {
            prefix = u32::try_from(tail.0).ok()?;
            *next.next()? = iid;
        } else if (off, len) == tail {
            *next.next()? = iid;
        } else if off < 0 || off.checked_add(i128::from(len))? > tail.0 {
            return None;
        }
    }
    next.next().is_none().then_some((pair[0], pair[1], prefix))
}

/// Only address setup and starting the *destination* lifetime may separate
/// the copies. In particular the original source can escape on another path.
fn adjacent(f: &Function, write: InstId, read: InstId, dst: SlotId) -> bool {
    if f.inst_links[write.index()].block != f.inst_links[read.index()].block {
        return false;
    }
    let mut cur = f.inst_links[write.index()].next;
    while cur.is_valid() && cur != read {
        let inst = &f.insts[cur.index()];
        match inst.op {
            Opcode::ConstInt | Opcode::AddrOfSlot | Opcode::PtrOffset => {}
            Opcode::LifetimeStart if f.inst_raw_operands(inst).first() == Some(&dst.raw()) => {}
            _ => return false,
        }
        cur = f.inst_links[cur.index()].next;
    }
    cur == read
}

pub(super) fn forward(
    f: &mut Function,
    accesses: &[Vec<Access>],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    for (si, uses) in accesses.iter().enumerate() {
        // trace_slot_pointers excludes escaping, scalable and inexact slots.
        if base_dq[si] || uses.len() < 2 {
            continue;
        }
        let Some((write, read, prefix)) = tail_pair(uses, f.slots[si].size) else {
            continue;
        };
        let w = &f.insts[write.index()];
        let r = &f.insts[read.index()];
        if [w, r]
            .iter()
            .any(|i| i.op != Opcode::Memcpy || i.flags.contains(InstFlags::VOLATILE))
        {
            continue;
        }
        let wo = f.inst_raw_operands(w);
        let ro = f.inst_raw_operands(r);
        let tmp = SlotId::from_usize(si);
        if ptr_map.get(&ValueId::new(wo[0])).map(|p| p.slot) != Some(tmp)
            || ptr_map.get(&ValueId::new(ro[1])).map(|p| p.slot) != Some(tmp)
        {
            continue;
        }
        let Some(PtrRoot::Slot(src)) = trace_ptr_root(f, ValueId::new(wo[1])) else {
            continue;
        };
        let Some(&dst) = ptr_map.get(&ValueId::new(ro[0])) else {
            continue;
        };
        if src == tmp || dst.slot == tmp || dst.slot == src || !adjacent(f, write, read, dst.slot) {
            continue;
        }
        let mut new_ops = [ro[0], wo[1], ro[2], wo[3].min(ro[3]).max(1)];
        if prefix == 0 {
            batch_unlink_insts_clean(f, &[write]);
        } else {
            // NarrowCopies can subsequently trim unread padding in this prefix.
            let [dst, src, _, align] = [wo[0], wo[1], wo[2], wo[3]];
            let offset = insert_const_int_before(f, write, TypeId::I64, u128::from(prefix));
            let (start, count) = f.push_operands(&[dst, src, offset.raw(), align]);
            f.insts[write.index()].ops_start = start;
            f.insts[write.index()].ops_len = count;
            f.clear_inst_alias_scope(write);
            let src = ValueId::new(src);
            let tail = crate::passes::narrow_copies::insert_ptr_offset_before(f, read, src, offset);
            new_ops[1] = tail.raw();
            new_ops[3] = new_ops[3].min(wz_ir::Align::from_offset(u64::from(prefix)).bytes());
        }
        let (start, count) = f.push_operands(&new_ops);
        f.insts[read.index()].ops_start = start;
        f.insts[read.index()].ops_len = count;
        f.clear_inst_alias_scope(read);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{AtomicOrder, CallingConv, ModuleBuilder, Signature, TargetSpec, verify_module};

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Case {
        Direct,
        Overlap,
        Fence,
        Mutate,
        Volatile,
        Restart,
        Alias,
        Call,
    }

    fn check(case: Case) {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let touch = mb.declare_extern(
            "touch",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let id = mb.declare_function("tail", vec![], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let src = b.create_slot(112, 8);
        let tmp = b.create_slot(112, 8);
        let dst = b.create_slot(96, 8);
        let sp = b.addr_of_slot(src);
        let tp = b.addr_of_slot(tmp);
        let header = b.const_int(TypeId::I64, 8);
        let off = b.const_int(TypeId::I64, 16);
        let len = b.const_int(TypeId::I64, 96);
        if case != Case::Alias {
            b.call(touch, &[sp], TypeId::VOID, None, None);
        }
        let prefix = b.memcpy(tp, sp, header, 8, false);
        let from = b.ptr_offset(sp, off);
        let field = b.ptr_offset(tp, off);
        let write = b.memcpy(field, from, len, 4, case == Case::Volatile);
        let out = b.addr_of_slot(dst);
        if case != Case::Alias {
            b.lifetime_start(dst);
        }
        match case {
            Case::Fence => {
                b.fence(AtomicOrder::SeqCst, false);
            }
            Case::Mutate => {
                b.store(from, header, 8);
            }
            Case::Restart => {
                b.lifetime_start(tmp);
            }
            Case::Call => {
                b.call(touch, &[sp], TypeId::VOID, None, None);
            }
            _ => {}
        }
        let second = b.ptr_offset(tp, off);
        let target = if case == Case::Alias { from } else { out };
        let read = b.memcpy(target, second, len, 8, false);
        let observed = if case == Case::Overlap { field } else { tp };
        let tag = b.load(observed, TypeId::I64, 8);
        b.ret(&[tag]);
        b.finish();
        let mut m = mb.finish();
        let f = m.defined_func_mut(id).unwrap();
        f.set_inst_alias_scope(read, 1, 0);
        let (escapes, live, _) = compute_escape_map_with_live(f, None);
        let (map, dq) = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
        let changed = forward_into_staging_subslice(f, &live, &escapes, &map, &dq);
        assert_eq!(changed, case == Case::Direct, "{case:?}");
        assert!(f.inst_links[prefix.index()].block.is_valid());
        assert_eq!(f.inst_links[write.index()].block.is_invalid(), changed);
        let ops = f.inst_raw_operands(&f.insts[read.index()]);
        assert_eq!(ops[0], target.raw());
        assert_eq!(ops[1], if changed { from.raw() } else { second.raw() });
        assert_eq!(ops[3], if changed { 4 } else { 8 });
        assert_eq!(
            f.inst_alias_scope(read),
            if changed { (0, 0) } else { (1, 0) }
        );
        verify_module(&m).unwrap();
    }

    #[test]
    fn forwards_tail_with_live_header() {
        check(Case::Direct);
    }

    #[test]
    fn forwards_before_padding_is_narrowed() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let touch = mb.declare_extern(
            "touch",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let id = mb.declare_function("whole", vec![], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let src = b.create_slot(112, 8);
        let tmp = b.create_slot(112, 8);
        let dst = b.create_slot(96, 8);
        let sp = b.addr_of_slot(src);
        let tp = b.addr_of_slot(tmp);
        let full = b.const_int(TypeId::I64, 112);
        let off = b.const_int(TypeId::I64, 16);
        let len = b.const_int(TypeId::I64, 96);
        b.call(touch, &[sp], TypeId::VOID, None, None);
        let write = b.memcpy(tp, sp, full, 8, false);
        let out = b.addr_of_slot(dst);
        b.lifetime_start(dst);
        let field = b.ptr_offset(tp, off);
        let read = b.memcpy(out, field, len, 8, false);
        let tag = b.load(tp, TypeId::I64, 8);
        b.ret(&[tag]);
        b.finish();
        let mut m = mb.finish();
        let f = m.defined_func_mut(id).unwrap();
        let (escapes, live, _) = compute_escape_map_with_live(f, None);
        let (map, dq) = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
        assert!(forward_into_staging_subslice(f, &live, &escapes, &map, &dq));
        let head = f.inst_raw_operands(&f.insts[write.index()]);
        assert_eq!(const_int_of(f, ValueId::new(head[2])), Some((16, 64)));
        let ops = f.inst_raw_operands(&f.insts[read.index()]);
        let ptr = &f.insts[f.value_meta(ValueId::new(ops[1])).unwrap().def as usize];
        assert_eq!(ptr.op, Opcode::PtrOffset);
        assert_eq!(f.inst_raw_operands(ptr), &[sp.raw(), head[2]]);
        assert_eq!(ops, &[out.raw(), ptr.result.raw(), len.raw(), 8]);
        verify_module(&m).unwrap();
    }

    #[test]
    fn preserves_observable_or_unsafe_staging() {
        for case in [
            Case::Overlap,
            Case::Fence,
            Case::Mutate,
            Case::Volatile,
            Case::Restart,
            Case::Alias,
            Case::Call,
        ] {
            check(case);
        }
    }
}
