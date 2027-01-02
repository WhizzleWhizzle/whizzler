//! Commit a checked promotion. No allocation path receives the live inline header.
use super::*;

pub(super) fn pure_jump_trampoline_target(f: &Function, bb: BlockId) -> Option<BlockId> {
    let mut tgt = None;
    for id in f.block_insts(bb) {
        let i = &f.insts[id.index()];
        match i.op {
            Opcode::ConstZero | Opcode::ConstInt | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Jump => {
                let ops = f.inst_raw_operands(i);
                if ops.len() != 1 || tgt.replace(BlockId::new(ops[0])).is_some() {
                    return None;
                }
            }
            _ => return None,
        }
    }
    tgt
}

fn new_block_in(b: &mut FunctionBuilder<'_>, like: BlockId) -> BlockId {
    let bb = b.create_block();
    b.func_mut().blocks[bb.index()].region = b.func().blocks[like.index()].region;
    bb
}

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
    let oom = new_block_in(b, split.head);
    let ok = new_block_in(b, split.head);
    b.branch(failed, oom, ok);
    b.switch_to_block(oom);
    let args = if direct.size_first { [bytes, align] } else { [align, bytes] };
    let unreachable = new_block_in(b, split.head);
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
    let spill = new_block_in(b, split.head);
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
    let ok = new_block_in(b, split.head);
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

fn insert_store_before(f: &mut Function, before: InstId, ptr: ValueId, val: ValueId, align: u32) {
    let (os, ol) = f.push_operands(&[ptr.raw(), val.raw(), align]);
    f.insert_inst_before(
        before,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: ValueId::INVALID,
        },
    );
}

pub(super) fn apply(f: &mut Function, plan: Plan) {
    let layout = plan.layout;
    let bytes = plan.buffer_bytes();
    let mut slot = StackSlot::new(bytes, layout.align as u32);
    slot.name = Some(MARKER.into());
    slot.addr_taken = true;
    let buffer = f.create_slot(slot);
    if plan.has_growth {
        if let Some(cap_store) = plan.cap_store {
            let cap = insert_const_int_before(f, cap_store, I, layout.capacity());
            replace_store(f, cap_store, cap);
        } else {
            let base = insert_slot_addr_before(f, plan.ptr_store, plan.slot);
            let cap = insert_const_int_before(f, plan.ptr_store, I, layout.capacity());
            insert_store_before(f, plan.ptr_store, base, cap, 8);
        }
    }
    if let Some((id, zbytes, is_zeroed)) = plan.alloc {
        let p = insert_slot_addr_before(f, id, buffer);
        if is_zeroed {
            let z8 = insert_const_int_before(f, id, TypeId::I8, 0);
            let sz = insert_const_int_before(f, id, I, u128::from(zbytes));
            let (os, ol) = f.push_operands(&[p.raw(), z8.raw(), sz.raw(), layout.align as u32]);
            f.insert_inst_before(
                id,
                Inst {
                    op: Opcode::Memset,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: os,
                    ops_len: ol,
                    result: ValueId::INVALID,
                },
            );
        }
        let old = f.insts[id.index()].result;
        replace_all_uses_with(f, old, p);
        unlink_inst_clean(f, id);
        heap_opt_ext::fold_nonnull_slot_checks(f, p);
    } else {
        let p = insert_slot_addr_before(f, plan.ptr_store, buffer);
        replace_store(f, plan.ptr_store, p);
    }
    if !plan.has_growth {
        for (id, _) in plan.sites {
            neutralize_void_call_or_invoke(f, id);
        }
        return;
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
        let small = new_block_in(&mut b, split.head);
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

#[cfg(test)]
mod tests {
    use super::super::tests::{HEAP, Heap, allocate, ext, field, maybe_raise, promote, raise, release};
    use super::*;
    use wz_ir::{
        CallingConv, InterpConfig, InterpStatus, InterpValue as Val, Interpreter, ModuleBuilder,
        TargetSpec, verify_module,
    };

    #[test]
    fn promotes_vec_from_elem_alloc_zeroed_with_invoke_oom() {
        for (growing, escape) in [(false, false), (true, false), (false, true)] {
            let mut m = ModuleBuilder::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
            let alloc_z = ext(&mut m, "___rust_alloc_zeroed", &[I, I], &[P]);
            let _alloc = ext(&mut m, "___rust_alloc", &[I, I], &[P]);
            let free = ext(&mut m, "___rust_dealloc", &[P, I, I], &[]);
            let oom = ext(&mut m, "handle_alloc_error", &[I, I], &[]);
            let grow = ext(&mut m, "alloc::raw_vec::RawVec::grow_one", &[P], &[]);
            let hook = ext(&mut m, "hook", &[I], &[]);
            let pers = ext(&mut m, "personality", &[], &[]);
            let drop_fn = m.declare_function("drop_zvec", vec![P], vec![], CallingConv::Rust);
            {
                let mut b = m.build_function(drop_fn);
                let [e, r, d] = std::array::from_fn(|_| b.create_block());
                b.switch_to_block(e);
                let (h, c0, c8) = (b.param(0), b.const_int(I, 0), b.const_int(I, 8));
                let cap = b.load(h, I, 8);
                let eq0 = b.icmp(ICmpPred::Eq, cap, c0);
                b.branch(eq0, d, r);
                b.switch_to_block(r);
                let p_off = field(&mut b, h, 8);
                let p = b.load(p_off, P, 8);
                let bytes = b.mul(cap, c8);
                b.call(free, &[p, bytes, c8], V, None, None);
                b.jump(d);
                b.switch_to_block(d);
                b.ret(&[]);
                b.finish();
            }
            let id = m.declare_function("zeroed_vec", vec![I, I], vec![I], CallingConv::Rust);
            {
                let mut b = m.build_function(id);
                b.func_mut().meta.personality = Some(pers);
                let [entry, oom_bb, unreach, oom_pad, ok, after, fin, pad] =
                    std::array::from_fn(|_| b.create_block());
                b.switch_to_block(entry);
                let (extra, unw) = (b.param(0), b.param(1));
                let (c1, c8, c16, c128) = (
                    b.const_int(I, 1),
                    b.const_int(I, 8),
                    b.const_int(I, 16),
                    b.const_int(I, 128),
                );
                let slot = b.create_slot(24, 8);
                let base = b.addr_of_slot(slot);
                let (pf, lf) = (field(&mut b, base, 8), field(&mut b, base, 16));
                let p = b.call(alloc_z, &[c128, c8], P, None, None).unwrap();
                let nullp = b.const_zero(P);
                let is_null = b.icmp(ICmpPred::Eq, p, nullp);
                b.branch(is_null, oom_bb, ok);
                b.switch_to_block(oom_bb);
                b.invoke(oom, &[c8, c128], V, unreach, oom_pad, None, None);
                b.switch_to_block(unreach);
                b.unreachable();
                b.switch_to_block(oom_pad);
                let (_, e0) = b.landingpad(P, pers, true, vec![]);
                b.resume(e0);
                b.switch_to_block(ok);
                b.store(base, c16, 8);
                b.store(pf, p, 8);
                b.store(lf, c16, 8);
                if escape {
                    let lk_slot = b.create_slot(8, 8);
                    let lk = b.addr_of_slot(lk_slot);
                    let lp0 = b.load(pf, P, 8);
                    b.store(lk, lp0, 8);
                }
                let bp0 = b.load(pf, P, 8);
                b.store(bp0, c16, 8);
                if growing {
                    let [lp, slow, gbb, push] = std::array::from_fn(|_| b.create_block());
                    b.jump(lp);
                    b.switch_to_block(lp);
                    let cur = b.load(lf, I, 8);
                    let lim = b.add(c16, extra);
                    let more = b.icmp(ICmpPred::Ult, cur, lim);
                    b.branch(more, slow, after);
                    b.switch_to_block(slow);
                    let cap_cur = b.load(base, I, 8);
                    let full = b.icmp(ICmpPred::Eq, cur, cap_cur);
                    b.branch(full, gbb, push);
                    b.switch_to_block(gbb);
                    b.invoke(grow, &[base], V, push, pad, None, None);
                    b.switch_to_block(push);
                    let bp_w = b.load(pf, P, 8);
                    let off_w = b.mul(cur, c8);
                    let dst_w = b.ptr_offset(bp_w, off_w);
                    b.store(dst_w, cur, 8);
                    let ncur = b.add(cur, c1);
                    b.store(lf, ncur, 8);
                    b.jump(lp);
                } else {
                    b.jump(after);
                }
                b.switch_to_block(after);
                b.invoke(hook, &[unw], V, fin, pad, None, None);
                b.switch_to_block(fin);
                let (clen, bp) = (b.load(lf, I, 8), b.load(pf, P, 8));
                let v0 = b.load(bp, I, 8);
                let c120 = b.const_int(I, 120);
                let p15 = b.ptr_offset(bp, c120);
                let v15 = b.load(p15, I, 8);
                let last_i = b.sub(clen, c1);
                let last_off = b.mul(last_i, c8);
                let plast = b.ptr_offset(bp, last_off);
                let vlast = b.load(plast, I, 8);
                let sum0 = b.add(v0, v15);
                let out = b.add(sum0, vlast);
                if growing {
                    let cap = b.load(base, I, 8);
                    let [rel, done] = [b.create_block(), b.create_block()];
                    let c0 = b.const_int(I, 0);
                    let eq0 = b.icmp(ICmpPred::Eq, cap, c0);
                    b.branch(eq0, done, rel);
                    b.switch_to_block(rel);
                    let fp = b.load(pf, P, 8);
                    let fbytes = b.mul(cap, c8);
                    b.call(free, &[fp, fbytes, c8], V, None, None);
                    b.jump(done);
                    b.switch_to_block(done);
                } else {
                    b.call(free, &[bp, c128, c8], V, None, None);
                }
                b.ret(&[out]);
                b.switch_to_block(pad);
                let (_, exn) = b.landingpad(P, pers, true, vec![]);
                b.call(drop_fn, &[base], V, None, None);
                b.resume(exn);
                b.finish();
            }
            let mut module = m.finish();
            module.defined_func_mut(drop_fn).unwrap().meta.linkage = Linkage::Internal;
            verify_module(&module).unwrap();
            let run_z = |md: &Module, extra: i64, unw: bool| {
                HEAP.set(Heap::default());
                let mut vm = Interpreter::new(md, InterpConfig::default());
                for s in ["___rust_alloc_zeroed", "___rust_alloc"] {
                    vm.register_extern(s, allocate);
                }
                vm.register_extern("___rust_dealloc", release);
                vm.register_extern("handle_alloc_error", raise);
                vm.register_extern("hook", maybe_raise);
                let out = vm.run(id, &[Val::i64(extra), Val::i64(i64::from(unw))]).unwrap();
                let v = match out.status {
                    InterpStatus::Returned(vs) => {
                        assert!(!unw);
                        Some(vs[0].as_i64().unwrap())
                    }
                    InterpStatus::Unwound { .. } => {
                        assert!(unw);
                        None
                    }
                    other => panic!("unexpected {other:?}"),
                };
                (v, HEAP.with_borrow(|h| { assert!(h.live.is_empty()); (h.allocs, h.frees, h.reallocs) }))
            };
            if !growing && !escape {
                assert_eq!(run_z(&module, 0, false), (Some(16), (1, 1, 0)));
                assert_eq!(run_z(&module, 0, true), (None, (1, 1, 0)));
            }
            assert_eq!(promote(&mut module, id), !escape);
            if escape {
                continue;
            }
            let f = module.defined_func(id).unwrap();
            assert!(collect_live_insts(f).iter().any(|&i| f.insts[i.index()].op == Opcode::Memset));
            if !growing {
                assert!(f.slots.iter().any(|s| s.size == 128 && s.align == 8));
                assert_eq!(
                    collect_live_insts(f)
                        .iter()
                        .filter(|&&i| matches!(f.insts[i.index()].op, Opcode::Call | Opcode::Invoke))
                        .count(),
                    1
                );
                assert_eq!(run_z(&module, 0, false), (Some(16), (0, 0, 0)));
                assert_eq!(run_z(&module, 0, true), (None, (0, 0, 0)));
            } else {
                assert_eq!(run_z(&module, 16, false), (Some(47), (0, 0, 0)));
                assert_eq!(run_z(&module, 16, true), (None, (0, 0, 0)));
                assert_eq!(run_z(&module, 17, false), (Some(48), (1, 1, 0)));
                assert_eq!(run_z(&module, 17, true), (None, (1, 1, 0)));
            }
        }
    }

    #[test]
    fn promotes_vec_sbo_with_win64_seh_cleanup_pad_drop() {
        for growing in [false, true] {
            let mut m = ModuleBuilder::new(TargetSpec::parse("x86_64-pc-windows-msvc").unwrap());
            let alloc_z = ext(&mut m, "___rust_alloc_zeroed", &[I, I], &[P]);
            let _alloc = ext(&mut m, "___rust_alloc", &[I, I], &[P]);
            let free = ext(&mut m, "___rust_dealloc", &[P, I, I], &[]);
            let oom = ext(&mut m, "handle_alloc_error", &[I, I], &[]);
            let grow = ext(&mut m, "alloc::raw_vec::RawVec::grow_one", &[P], &[]);
            let hook = ext(&mut m, "hook", &[I], &[]);
            let pers = ext(&mut m, "__CxxFrameHandler3", &[], &[]);
            let drop_fn = m.declare_function("drop_zvec_seh", vec![P], vec![], CallingConv::Rust);
            {
                let mut b = m.build_function(drop_fn);
                let [e, r, d] = std::array::from_fn(|_| b.create_block());
                b.switch_to_block(e);
                let (h, c0, c8) = (b.param(0), b.const_int(I, 0), b.const_int(I, 8));
                let cap = b.load(h, I, 8);
                let eq0 = b.icmp(ICmpPred::Eq, cap, c0);
                b.branch(eq0, d, r);
                b.switch_to_block(r);
                let p_off = field(&mut b, h, 8);
                let p = b.load(p_off, P, 8);
                let bytes = b.mul(cap, c8);
                b.call(free, &[p, bytes, c8], V, None, None);
                b.jump(d);
                b.switch_to_block(d);
                b.ret(&[]);
                b.finish();
            }
            let id = m.declare_function("zeroed_vec_seh", vec![I, I], vec![I], CallingConv::Rust);
            {
                let mut b = m.build_function(id);
                b.func_mut().meta.personality = Some(pers);
                let [entry, oom_bb, unreach, oom_pad, ok, after, fin, pad] =
                    std::array::from_fn(|_| b.create_block());
                b.switch_to_block(entry);
                let (extra, unw) = (b.param(0), b.param(1));
                let (c1, c8, c16, c128) = (
                    b.const_int(I, 1),
                    b.const_int(I, 8),
                    b.const_int(I, 16),
                    b.const_int(I, 128),
                );
                let slot = b.create_slot(24, 8);
                let base = b.addr_of_slot(slot);
                let (pf, lf) = (field(&mut b, base, 8), field(&mut b, base, 16));
                let p = b.call(alloc_z, &[c128, c8], P, None, None).unwrap();
                let nullp = b.const_zero(P);
                let is_null = b.icmp(ICmpPred::Eq, p, nullp);
                b.branch(is_null, oom_bb, ok);
                b.switch_to_block(oom_bb);
                b.invoke(oom, &[c8, c128], V, unreach, oom_pad, None, None);
                b.switch_to_block(unreach);
                b.unreachable();
                b.switch_to_block(oom_pad);
                let (_, cp0) = b.cleanup_pad(None, &[]);
                b.cleanup_ret(cp0, None);
                b.switch_to_block(ok);
                b.store(base, c16, 8);
                b.store(pf, p, 8);
                b.store(lf, c16, 8);
                let bp0 = b.load(pf, P, 8);
                b.store(bp0, c16, 8);
                if growing {
                    let [lp, slow, gbb, push] = std::array::from_fn(|_| b.create_block());
                    b.jump(lp);
                    b.switch_to_block(lp);
                    let cur = b.load(lf, I, 8);
                    let lim = b.add(c16, extra);
                    let more = b.icmp(ICmpPred::Ult, cur, lim);
                    b.branch(more, slow, after);
                    b.switch_to_block(slow);
                    let cap_cur = b.load(base, I, 8);
                    let full = b.icmp(ICmpPred::Eq, cur, cap_cur);
                    b.branch(full, gbb, push);
                    b.switch_to_block(gbb);
                    b.invoke(grow, &[base], V, push, pad, None, None);
                    b.switch_to_block(push);
                    let bp_w = b.load(pf, P, 8);
                    let off_w = b.mul(cur, c8);
                    let dst_w = b.ptr_offset(bp_w, off_w);
                    b.store(dst_w, cur, 8);
                    let ncur = b.add(cur, c1);
                    b.store(lf, ncur, 8);
                    b.jump(lp);
                } else {
                    b.jump(after);
                }
                b.switch_to_block(after);
                b.invoke(hook, &[unw], V, fin, pad, None, None);
                b.switch_to_block(fin);
                let (clen, bp) = (b.load(lf, I, 8), b.load(pf, P, 8));
                let v0 = b.load(bp, I, 8);
                let c120 = b.const_int(I, 120);
                let p15 = b.ptr_offset(bp, c120);
                let v15 = b.load(p15, I, 8);
                let last_i = b.sub(clen, c1);
                let last_off = b.mul(last_i, c8);
                let plast = b.ptr_offset(bp, last_off);
                let vlast = b.load(plast, I, 8);
                let sum0 = b.add(v0, v15);
                let out = b.add(sum0, vlast);
                if growing {
                    let cap = b.load(base, I, 8);
                    let [rel, emp, done] = std::array::from_fn(|_| b.create_block());
                    let c0 = b.const_int(I, 0);
                    let eq0 = b.icmp(ICmpPred::Eq, cap, c0);
                    b.branch(eq0, emp, rel);
                    b.switch_to_block(emp);
                    b.jump(done);
                    b.switch_to_block(rel);
                    let fp = b.load(pf, P, 8);
                    let fbytes = b.mul(cap, c8);
                    b.call(free, &[fp, fbytes, c8], V, None, None);
                    b.jump(done);
                    b.switch_to_block(done);
                } else {
                    b.call(free, &[bp, c128, c8], V, None, None);
                }
                b.ret(&[out]);
                b.switch_to_block(pad);
                let (_, cp1) = b.cleanup_pad(None, &[]);
                b.call(drop_fn, &[base], V, None, Some(cp1));
                b.cleanup_ret(cp1, None);
                b.finish();
            }
            let mut module = m.finish();
            module.defined_func_mut(drop_fn).unwrap().meta.linkage = Linkage::Internal;
            verify_module(&module).unwrap();
            let run_z = |md: &Module, extra: i64, unw: bool| {
                HEAP.set(Heap::default());
                let mut vm = Interpreter::new(md, InterpConfig::default());
                for s in ["___rust_alloc_zeroed", "___rust_alloc"] {
                    vm.register_extern(s, allocate);
                }
                vm.register_extern("___rust_dealloc", release);
                vm.register_extern("handle_alloc_error", raise);
                vm.register_extern("hook", maybe_raise);
                let out = vm.run(id, &[Val::i64(extra), Val::i64(i64::from(unw))]).unwrap();
                let v = match out.status {
                    InterpStatus::Returned(vs) => {
                        assert!(!unw);
                        Some(vs[0].as_i64().unwrap())
                    }
                    InterpStatus::Unwound { .. } => {
                        assert!(unw);
                        None
                    }
                    other => panic!("unexpected {other:?}"),
                };
                (v, HEAP.with_borrow(|h| { assert!(h.live.is_empty()); (h.allocs, h.frees, h.reallocs) }))
            };
            assert!(promote(&mut module, id), "SBO must promote Win64 SEH Vec (growing={growing})");
            verify_module(&module).unwrap();
            if !growing {
                assert_eq!(run_z(&module, 0, false), (Some(16), (0, 0, 0)));
                assert_eq!(run_z(&module, 0, true), (None, (0, 0, 0)));
            } else {
                assert_eq!(run_z(&module, 16, false), (Some(47), (0, 0, 0)));
                assert_eq!(run_z(&module, 16, true), (None, (0, 0, 0)));
                assert_eq!(run_z(&module, 17, false), (Some(48), (1, 1, 0)));
                assert_eq!(run_z(&module, 17, true), (None, (1, 1, 0)));
            }
        }
    }
}
