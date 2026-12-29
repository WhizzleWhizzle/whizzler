//! Commit a checked promotion. No allocation path receives the live inline header.
use super::*;

struct Split {
    head: BlockId,
    heap: BlockId,
    after: BlockId,
    unwind: Option<BlockId>,
}

fn split(f: &mut Function, id: InstId) -> Split {
    let head = block(f, id);
    let heap = f.create_block();
    let after = f.create_block();
    let region = f.blocks[head.index()].region;
    f.blocks[heap.index()].region = region;
    f.blocks[after.index()].region = region;
    let i = f.insts[id.index()];
    let unwind = if i.op == Opcode::Invoke {
        let mut ops = f.inst_raw_operands(&i).to_vec();
        let normal = BlockId::new(ops[0]);
        let pad = BlockId::new(ops[1]);
        rename_phi_pred(f, normal, head, after);
        rename_phi_pred(f, pad, head, heap);
        ops[0] = after.raw();
        let (start, len) = f.push_operands(&ops);
        f.insts[id.index()].ops_start = start;
        f.insts[id.index()].ops_len = len;
        append_jump(f, after, normal);
        Some(pad)
    } else {
        for entry in &mut f.branch_weights {
            if entry.0 == head {
                entry.0 = after;
            }
        }
        let mut cur = f.inst_links[id.index()].next;
        while cur.is_valid() {
            let next = f.inst_links[cur.index()].next;
            f.unlink_inst(cur);
            append_existing_inst(f, after, cur);
            cur = next;
        }
        let last = f.blocks[after.index()].last_inst;
        for succ in f.terminator_succs(&f.insts[last.index()]) {
            rename_phi_pred(f, succ, head, after);
        }
        None
    };
    f.unlink_inst(id);
    append_existing_inst(f, heap, id);
    if unwind.is_none() {
        append_jump(f, heap, after);
    }
    Split { head, heap, after, unwind }
}

fn field(b: &mut FunctionBuilder<'_>, base: ValueId, offset: u128) -> ValueId {
    let c = b.const_int(I, offset);
    b.ptr_offset(base, c)
}

fn invoke_or_call(
    b: &mut FunctionBuilder<'_>, split: &Split, cid: FuncId, args: &[ValueId], ok: BlockId,
) {
    if let Some(pad) = split.unwind {
        let pred = b.current_block();
        duplicate_phi_incoming(b.func_mut(), pad, split.heap, pred);
        b.invoke(cid, args, V, ok, pad, None, None);
    } else {
        b.call(cid, args, V, None, None);
        b.jump(ok);
    }
    b.switch_to_block(ok);
}

fn allocate(
    b: &mut FunctionBuilder<'_>, split: &Split, direct: Direct, layout: Layout,
) -> (ValueId, ValueId) {
    // This site is the sole len == cap arm. Inline implies cap == C, so
    // max(len + 1, 2*C) == 2*C and the byte count is statically <= 512.
    let target = 2 * layout.capacity();
    let bytes = b.const_int(I, target * layout.size);
    let align = b.const_int(I, layout.align);
    let ptr = b.call(direct.alloc, &[bytes, align], P, None, None).unwrap();
    let null = b.const_zero(P);
    let failed = b.icmp(ICmpPred::Eq, ptr, null);
    let oom = b.create_block();
    let ok = b.create_block();
    b.branch(failed, oom, ok);
    b.switch_to_block(oom);
    let args = if direct.size_first { [bytes, align] } else { [align, bytes] };
    let unreachable = b.create_block();
    invoke_or_call(b, split, direct.oom, &args, unreachable);
    b.unreachable();
    b.switch_to_block(ok);
    (ptr, b.const_int(I, target))
}

fn reserve(
    b: &mut FunctionBuilder<'_>, split: &Split, id: InstId, temp: SlotId,
    layout: Layout, len: ValueId,
) -> (ValueId, ValueId) {
    let i = b.func().insts[id.index()];
    let cid = callee(b.func(), i).unwrap();
    let mut args: Vec<_> = call_arg_slice(b.func(), &i).iter().copied().map(ValueId::new).collect();
    let additional = args[2];
    let cap = b.const_int(I, layout.capacity());
    let spare = b.sub(cap, len);
    let fits = b.icmp(ICmpPred::Ule, additional, spare);
    let spill = b.create_block();
    b.branch(fits, split.after, spill);
    b.switch_to_block(spill);

    let sum = b.add(len, additional);
    let wrapped = b.icmp(ICmpPred::Ult, sum, len);
    let max = b.const_int(I, u128::from(u64::MAX));
    // A request of usize::MAX elements always triggers capacity overflow for
    // non-ZSTs. Let the original helper report it through its original pad.
    let req = b.select(wrapped, max, sum);
    let doubled = b.const_int(I, 2 * layout.capacity());
    let larger = b.icmp(ICmpPred::Ugt, req, doubled);
    let target = b.select(larger, req, doubled);
    let raw = b.addr_of_slot(temp);
    let ptr = field(b, raw, 8);
    let zero = b.const_int(I, 0);
    let align = b.const_int(I, layout.align);
    let dangling = b.cast(Opcode::IntToPtr, align, P);
    b.store(raw, zero, 8);
    b.store(ptr, dangling, 8);
    args[..3].copy_from_slice(&[raw, zero, target]);
    let ok = b.create_block();
    invoke_or_call(b, split, cid, &args, ok);
    (b.load(ptr, P, 8), b.load(raw, I, 8))
}

fn replace_store(f: &mut Function, id: InstId, value: ValueId) {
    let i = f.insts[id.index()];
    let mut ops = f.inst_raw_operands(&i).to_vec();
    ops[1] = value.raw();
    let (start, len) = f.push_operands(&ops);
    f.insts[id.index()].ops_start = start;
    f.insts[id.index()].ops_len = len;
}

pub(super) fn apply(f: &mut Function, plan: Plan) {
    let layout = plan.layout;
    let bytes = (layout.capacity() * layout.size) as u32;
    let mut slot = StackSlot::new(bytes, layout.align as u32);
    slot.name = Some(MARKER.into());
    slot.addr_taken = true;
    let buffer = f.create_slot(slot);
    let cap = insert_const_int_before(f, plan.cap_store, I, layout.capacity());
    replace_store(f, plan.cap_store, cap);
    if let Some(id) = plan.alloc {
        let p = insert_slot_addr_before(f, id, buffer);
        let old = f.insts[id.index()].result;
        replace_all_uses_with(f, old, p);
        unlink_inst_clean(f, id);
    } else {
        let p = insert_slot_addr_before(f, plan.ptr_store, buffer);
        replace_store(f, plan.ptr_store, p);
    }

    let mut temp = None;
    for (id, action) in plan.sites {
        let split = split(f, id);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(split.head);
        let base = b.addr_of_slot(plan.slot);
        let ptr = field(&mut b, base, 8);
        let current = match action {
            Action::Free(p) => p,
            _ => b.load(ptr, P, 8),
        };
        let stack = b.addr_of_slot(buffer);
        let inline = b.icmp(ICmpPred::Eq, current, stack);
        if matches!(action, Action::Drop | Action::Free(_)) {
            b.branch(inline, split.after, split.heap);
            continue;
        }
        let small = b.create_block();
        b.branch(inline, small, split.heap);
        b.switch_to_block(small);
        let len_ptr = field(&mut b, base, 16);
        let len = b.load(len_ptr, I, 8);
        let (new_ptr, new_cap) = if let Action::Reserve = action {
            let tmp = *temp.get_or_insert_with(|| b.create_slot(16, 8));
            reserve(&mut b, &split, id, tmp, layout, len)
        } else {
            allocate(&mut b, &split, plan.direct.unwrap(), layout)
        };
        let stride = b.const_int(I, layout.size);
        let used = b.mul(len, stride);
        b.memcpy(new_ptr, stack, used, layout.align as u32, false);
        b.store(ptr, new_ptr, 8);
        b.store(base, new_cap, 8);
        b.jump(split.after);
    }
}
