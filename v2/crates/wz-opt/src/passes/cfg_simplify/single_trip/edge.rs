//! Thread one proven single-trip edge through a small counted loop.
//! Keep the generic path intact. Loads execute on the same path and in the
//! same order as before, including those in the merge before the first test.
use super::*;

struct Path {
    pred: BlockId,
    arm: usize,
    merge: BlockId,
    head: BlockId,
    body: BlockId,
    out: BlockId,    // destination of the fast edge
    bypass: BlockId, // zero-trip predecessor of the common exit
    exit: BlockId,
    checked: Option<ValueId>,
}

fn local(f: &Function, v: ValueId, bb: BlockId) -> Option<Inst> {
    let meta = f.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || f.inst_links[meta.def as usize].block != bb {
        return None;
    }
    Some(f.insts[meta.def as usize])
}

fn incoming(f: &Function, phi: &Inst, from: BlockId) -> Option<ValueId> {
    if phi.op != Opcode::Phi {
        return None;
    }
    let mut input = None;
    f.for_each_phi_incoming(phi, |p, v| {
        if from == p {
            input = Some(v);
        }
    });
    input
}

fn guard(f: &Function, bb: BlockId) -> Option<(ValueId, ValueId, BlockId, BlockId)> {
    let term = f.insts.get(f.blocks[bb.index()].last_inst.index())?;
    let (Opcode::Branch, &[cond, t, e]) = (term.op, f.inst_raw_operands(term)) else {
        return None;
    };
    let cmp = local(f, ValueId::new(cond), bb)?;
    if cmp.op != Opcode::ICmp || ICmpPred::from_u16(cmp.aux)? != ICmpPred::Ult {
        return None;
    }
    let &[iv, end] = f.inst_raw_operands(&cmp) else {
        return None;
    };
    Some((
        ValueId::new(iv), ValueId::new(end), BlockId::new(t), BlockId::new(e),
    ))
}

// Return the last predecessor on this arm and the first shared block.
// A private arm may do writeback, but it must transfer directly to the join.
fn exit_arm(f: &Function, cfg: &CfgInfo, from: BlockId, to: BlockId) -> Option<(BlockId, BlockId)> {
    if cfg.preds(to) != [from] {
        return Some((from, to));
    }
    let term = f.insts.get(f.blocks[to.index()].last_inst.index())?;
    let (Opcode::Jump, &[dest]) = (term.op, f.inst_raw_operands(term)) else {
        return None;
    };
    Some((to, BlockId::new(dest)))
}

fn analyze_path(f: &Function, head: BlockId, cached: &mut Option<CfgInfo>) -> Option<Path> {
    let (iv, end, body, zero) = guard(f, head)?;
    if body == head || zero == head || body == zero || body.index() == 0 || zero.index() == 0 {
        return None;
    }
    let latch = f.insts.get(f.blocks[body.index()].last_inst.index())?;
    let rotated = latch.op == Opcode::Branch;
    if !rotated && (latch.op != Opcode::Jump || f.inst_raw_operands(latch) != [head.raw()]) {
        return None;
    }
    if rotated && f.inst_raw_operands(latch).get(1) != Some(&body.raw()) {
        return None;
    }
    let cfg = cached.get_or_insert_with(|| CfgInfo::compute(f));
    if !cfg.is_reachable(head) || cfg.preds(head).len() != 2 {
        return None;
    }
    let (merge, start, next, out) = if rotated {
        let (next, bound, again, out) = guard(f, body)?;
        if again != body || bound != end || cfg.preds(body).len() != 2
            || out.index() == 0 || out == head || out == body
        {
            return None;
        }
        (head, iv, next, out)
    } else {
        if cfg.preds(body) != [head] || cfg.preds(zero) != [head] {
            return None;
        }
        let m = *cfg.preds(head).iter().find(|&&p| p != body)?;
        let phi = local(f, iv, head)?;
        (m, incoming(f, &phi, m)?, incoming(f, &phi, body)?, zero)
    };
    // The two arms must be closed up to their first common block. This
    // proves that all later uses reached from either arm pass through exit.
    let (bypass, exit) = if rotated {
        let (skip, a) = exit_arm(f, cfg, head, zero)?;
        let (taken, b) = exit_arm(f, cfg, body, out)?;
        if a != b || a.index() == 0 || [head, body, skip, taken].contains(&a)
            || cfg.preds(a).len() != 2 || skip == taken
        {
            return None;
        }
        (skip, a)
    } else {
        (head, zero)
    };
    if merge.index() == 0 || merge == exit || cfg.preds(merge).len() != 2
        || (!rotated && f.insts[f.blocks[merge.index()].last_inst.index()].op != Opcode::Jump)
        || [head, body].iter().any(|b| f.blocks[b.index()].region != f.blocks[merge.index()].region)
    {
        return None;
    }
    let mut add = local(f, next, body)?;
    let checked = if add.op == Opcode::ExtractResult && add.aux == 0 {
        let pair = ValueId::new(*f.inst_raw_operands(&add).first()?);
        add = local(f, pair, body)?;
        if add.op != Opcode::AddOverflow {
            return None;
        }
        Some(pair)
    } else if add.op == Opcode::Add {
        None
    } else {
        return None;
    };
    let &[base, step] = f.inst_raw_operands(&add) else {
        return None;
    };
    let base = ValueId::new(base);
    // Adding zero cannot overflow, even for a flagged increment.
    if (!rotated && base != iv)
        || (rotated && incoming(f, &local(f, base, body)?, merge)? != start)
    {
        return None;
    }
    let (delta, width) = const_int_of(f, ValueId::new(step))?;
    let initial = local(f, start, merge)?;
    if mask_bits(delta, width) == 0 || initial.op != Opcode::Phi
        || !small(f, merge, if rotated { 32 } else { 24 }, None)
        || !small(f, body, if rotated { 72 } else { 48 }, checked)
        || (!rotated && !small(f, head, 16, None))
        || block_has_eh_pad(f, exit)
        || (out != exit && block_has_eh_pad(f, out))
        || (zero != exit && block_has_eh_pad(f, zero))
    {
        return None;
    }
    // No loop-carried inputs from the region itself may escape via a merge phi.
    for id in f.block_insts(merge).take_while(|i| f.insts[i.index()].op == Opcode::Phi) {
        for &p in cfg.preds(merge) {
            let v = incoming(f, &f.insts[id.index()], p)?;
            if [merge, head, body].iter().any(|&bb| local(f, v, bb).is_some()) {
                return None;
            }
        }
    }
    for &pred in cfg.preds(merge) {
        let term = f.insts.get(f.blocks[pred.index()].last_inst.index())?;
        let (Opcode::Branch, &[_, t, e]) = (term.op, f.inst_raw_operands(term)) else {
            continue;
        };
        // On this edge both tests are decided: 0 < delta and !(0 + delta < delta).
        if t != e && (t == merge.raw() || e == merge.raw())
            && ![merge, head, body, zero, out, exit].contains(&pred)
            && const_int_of(f, incoming(f, &initial, pred)?) == Some((0, width))
            && const_along_pred(f, merge, pred, end, 0) == Some((delta, width))
        {
            let arm = if t == merge.raw() { 1 } else { 2 };
            return Some(Path { pred, arm, merge, head, body, out, bypass, exit, checked });
        }
    }
    None
}

fn small(f: &Function, bb: BlockId, budget: usize, checked: Option<ValueId>) -> bool {
    use Opcode::*;
    f.block_insts(bb).enumerate().all(|(n, id)| {
        let i = f.insts[id.index()];
        n < budget && match i.op {
            Phi | ConstInt | ConstZero | PtrOffset | Add | Sub | And | Or | Xor | Shl | LShr
            | Rotl | Rotr | Trunc | ZExt | Bitcast | ICmp | Select | Branch | Jump => true,
            Load | Store => !i.flags.contains(InstFlags::VOLATILE),
            AddOverflow => checked == Some(i.result),
            ExtractResult => i.aux == 0 && checked.is_some_and(|pair| {
                f.inst_raw_operands(&i) == [pair.raw()]
            }),
            _ => false,
        }
    })
}

type Values = FxHashMap<ValueId, ValueId>;

fn mapped(map: &Values, v: ValueId) -> ValueId {
    map.get(&v).copied().unwrap_or(v)
}

fn copy_block(f: &mut Function, bb: BlockId, from: BlockId, before: InstId, map: &mut Values) {
    // Phi transfers are simultaneous, including on the second header visit.
    let inputs: Vec<_> = f.block_insts(bb)
        .map(|id| &f.insts[id.index()])
        .take_while(|i| i.op == Opcode::Phi)
        .map(|i| (i.result, mapped(map, incoming(f, i, from).unwrap())))
        .collect();
    map.extend(inputs);
    let mut cur = f.blocks[bb.index()].first_inst;
    while cur != f.blocks[bb.index()].last_inst {
        let mut i = f.insts[cur.index()];
        cur = f.inst_links[cur.index()].next;
        if i.op == Opcode::Phi {
            continue;
        }
        // The only checked add admitted here is the increment. Its only
        // users extract the sum, which is exactly the step on this edge.
        if i.op == Opcode::AddOverflow || i.op == Opcode::ExtractResult {
            let index = usize::from(i.op == Opcode::AddOverflow);
            let src = ValueId::new(f.inst_raw_operands(&i)[index]);
            map.insert(i.result, mapped(map, src));
            continue;
        }
        // Constants reference the auxiliary constant table. All other allowed
        // instructions need private operand storage before renaming their uses.
        if !matches!(i.op, Opcode::ConstInt | Opcode::ConstZero) {
            let mut ops = f.inst_raw_operands(&i).to_vec();
            let count = match i.op {
                Opcode::Load => 1,
                Opcode::Store => 2,
                _ => ops.len(),
            };
            for raw in &mut ops[..count] {
                *raw = mapped(map, ValueId::new(*raw)).raw();
            }
            (i.ops_start, i.ops_len) = f.push_operands(&ops);
        }
        if i.op == Opcode::Store {
            f.insert_inst_before(before, i);
            continue;
        }
        let old = i.result;
        let ty = f.value_type(old).unwrap();
        i.result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
        f.insert_inst_before(before, i);
        map.insert(old, i.result);
    }
}

fn live_phi(f: &mut Function, bb: BlockId, old: ValueId, words: &[u32]) -> ValueId {
    let (ops_start, ops_len) = f.push_operands(words);
    let ty = f.value_type(old).unwrap();
    let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    let anchor = f.blocks[bb.index()].first_inst;
    f.insert_inst_before(anchor, Inst {
        op: Opcode::Phi, flags: InstFlags::NONE, result, ops_start, ops_len, aux: 0,
    });
    result
}

fn join(f: &mut Function, path: &Path, fast: BlockId, map: &Values, uses: &ValUses) {
    let Path { merge, head, body, out, bypass, exit, .. } = *path;
    let rotated = merge == head;
    let last = if rotated { body } else { head };
    // Existing phis take the values on the loop's taken exit edge.
    let mut cur = f.blocks[out.index()].first_inst;
    while cur.is_valid() && f.insts[cur.index()].op == Opcode::Phi {
        let i = f.insts[cur.index()];
        let v = mapped(map, incoming(f, &i, last).unwrap());
        let mut words = f.inst_raw_operands(&i).to_vec();
        words.extend([fast.raw(), v.raw()]);
        let (start, len) = f.push_operands(&words);
        f.insts[cur.index()].ops_start = start;
        f.insts[cur.index()].ops_len = len;
        cur = f.inst_links[cur.index()].next;
    }
    // A body definition can only escape through an existing phi or a
    // private body exit. In the latter case it can feed writeback directly.
    for bb in [merge, if rotated { body } else { head }] {
        if bb == body && out == exit {
            break;
        }
        let mut cur = f.blocks[bb.index()].first_inst;
        while cur != f.blocks[bb.index()].last_inst {
            let old = f.insts[cur.index()].result;
            cur = f.inst_links[cur.index()].next;
            if old.is_invalid() {
                continue;
            }
            let mut at_out = None;
            let mut joined = None;
            for &(user, id) in &uses[old.index()] {
                let inst = f.insts[id.index()];
                if [merge, head, body, bypass].contains(&user)
                    || (user == out && inst.op == Opcode::Phi)
                {
                    continue;
                }
                if out != exit {
                    // A phi uses its input on the incoming edge. In particular,
                    // the same old value can occur on both arms of a tail phi.
                    let edge = if user == exit && inst.op == Opcode::Phi {
                        let Some(n) = f.inst_raw_operands(&inst).as_chunks::<2>().0.iter()
                            .position(|&pair| pair == [out.raw(), old.raw()])
                        else {
                            continue;
                        };
                        Some(inst.ops_start as usize + 2 * n + 1)
                    } else {
                        None
                    };
                    let v = *at_out.get_or_insert_with(|| live_phi(
                        f, out, old, &[body.raw(), old.raw(), fast.raw(), map[&old].raw()],
                    ));
                    if let Some(word) = edge {
                        f.operand_pool[word] = v.raw();
                        continue;
                    }
                    if user == out || bb == body {
                        replace_use_in_inst(f, id, old, v);
                        continue;
                    }
                }
                // Only header/merge values dominate the zero-trip arm.
                let v = *joined.get_or_insert_with(|| {
                    let mut words = vec![bypass.raw(), old.raw()];
                    if let Some(v) = at_out {
                        words.extend([out.raw(), v.raw()]);
                    } else {
                        words.extend([fast.raw(), map[&old].raw()]);
                        if rotated {
                            words.extend([body.raw(), old.raw()]);
                        }
                    }
                    live_phi(f, exit, old, &words)
                });
                replace_use_in_inst(f, id, old, v);
            }
        }
    }
}

pub(super) fn specialize(
    f: &mut Function,
    head: BlockId,
    cached: &mut Option<CfgInfo>,
    users: &mut LazyValUses,
) -> bool {
    let Some(path) = analyze_path(f, head, cached) else {
        return false;
    };
    let Path { pred, arm, merge, body, out, .. } = path;
    let uses = users.get_or_build(f);
    if let Some(pair) = path.checked
        && uses[pair.index()].iter().any(|&(bb, id)| {
            bb != body || f.insts[id.index()].op != Opcode::ExtractResult
        })
    {
        return false;
    }
    let fast = f.create_block();
    f.blocks[fast.index()].region = f.blocks[merge.index()].region;
    let (ops_start, ops_len) = f.push_operands(&[out.raw()]);
    f.append_inst(fast, Inst {
        op: Opcode::Jump, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start, ops_len, aux: 0,
    });
    let jump = f.blocks[fast.index()].last_inst;
    let mut values = Values::default();
    copy_block(f, merge, pred, jump, &mut values);
    if merge != head {
        copy_block(f, head, merge, jump, &mut values);
    }
    copy_block(f, body, head, jump, &mut values);
    if merge != head {
        copy_block(f, head, body, jump, &mut values);
    }
    join(f, &path, fast, &values, uses);
    let term = f.blocks[pred.index()].last_inst;
    f.operand_pool[f.insts[term.index()].ops_start as usize + arm] = fast.raw();
    remove_phi_incoming(f, merge, pred);
    crate::passes::pgo_util::propagate_pgo_on_thread_edge(f, pred, merge, fast);
    true
}

#[test]
fn threads_only_a_proven_single_trip_edge() {
    use wz_ir::{CallingConv, InterpConfig, InterpValue, Interpreter, ModuleBuilder, TargetSpec, verify_module};

    for (rotated, len, expected) in [(false, 8, true), (true, 8, true), (false, 16, false), (true, 16, false)] {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let ty = TypeId::I64;
        let id = mb.declare_function("edge", vec![ty, ty], vec![ty, ty], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let entry = b.create_block();
        let other = b.create_block();
        let merge = b.create_block();
        let head = b.create_block();
        let body = if rotated { head } else { b.create_block() };
        let exit = b.create_block();
        b.switch_to_block(entry);
        let (n, seed) = (b.param(0), b.param(1));
        let slot = b.create_slot(8, 8);
        let ptr = b.addr_of_slot(slot);
        b.store(ptr, seed, 8);
        let zero = b.const_int(ty, 0);
        let step = b.const_int(ty, 8);
        let length = b.const_int(ty, len);
        let seven = b.const_int(ty, 7);
        let mask = b.const_int(ty, u128::from(!7u64));
        let empty = b.icmp(ICmpPred::Eq, n, zero);
        b.branch(empty, merge, other);
        b.switch_to_block(other);
        let needed = b.binop(Opcode::Sub, InstFlags::NONE, step, n);
        b.store(ptr, n, 8);
        b.jump(merge);
        b.switch_to_block(merge);
        let (_, start) = b.phi(ty, &[(entry, zero), (other, needed)]);
        let left = b.binop(Opcode::Sub, InstFlags::NONE, length, start);
        let tail = b.binop(Opcode::And, InstFlags::NONE, left, seven);
        let end = b.binop(Opcode::And, InstFlags::NONE, left, mask);
        let state = b.load(ptr, ty, 8);
        if rotated {
            let take = b.icmp(ICmpPred::Ult, start, end);
            b.branch(take, body, exit);
        } else {
            b.jump(head);
        }
        b.switch_to_block(head);
        let (i_phi, iv) = b.phi(ty, &[(merge, start)]);
        let (a_phi, acc) = b.phi(ty, &[(merge, state)]);
        if !rotated {
            let take = b.icmp(ICmpPred::Ult, iv, end);
            b.branch(take, body, exit);
            b.switch_to_block(body);
        }
        let next = b.add(iv, step);
        let mixed = b.add(acc, step);
        b.add_phi_incoming(i_phi, body, next);
        b.add_phi_incoming(a_phi, body, mixed);
        if rotated {
            let more = b.icmp(ICmpPred::Ult, next, end);
            b.branch(more, body, exit);
        } else {
            b.jump(head);
        }
        b.switch_to_block(exit);
        let (result, index) = if rotated {
            let (_, out) = b.phi(ty, &[(merge, state), (body, mixed)]);
            let (_, idx) = b.phi(ty, &[(merge, start), (body, next)]);
            (out, idx)
        } else {
            (acc, iv)
        };
        let position = b.add(index, tail);
        b.ret(&[result, position]);
        b.finish();
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let f = opt.defined_func_mut(id).unwrap();
        let changed = fold(
            f, &mut None, &mut FxHashSet::default(),
            OptLevel::Aggressive, &mut LazyValUses::default(),
        );
        assert_eq!(changed, expected);
        f.recompute_cfg();
        if expected {
            let branch = &f.insts[f.blocks[entry.index()].last_inst.index()];
            let fast = BlockId::new(f.inst_raw_operands(branch)[1]);
            let term = &f.insts[f.blocks[fast.index()].last_inst.index()];
            assert_ne!(fast, merge);
            assert_eq!(term.op, Opcode::Jump);
            assert_eq!(f.inst_raw_operands(term), [exit.raw()]);
            assert_eq!(f.block_insts(fast).filter(|i| f.insts[i.index()].op == Opcode::Load).count(), 1);
        }
        verify_module(&opt).unwrap();
        for n in 0..=8 {
            let args = [InterpValue::int(n, 64), InterpValue::int(123, 64)];
            let run = |m| Interpreter::new(m, InterpConfig::default()).run(id, &args).unwrap().status;
            assert_eq!(run(&orig), run(&opt), "rotated={rotated}, len={len}, n={n}");
        }
    }
}

#[test]
fn threads_sip13_split_exits() {
    use wz_ir::{
        CallingConv, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        TargetSpec, verify_module,
    };

    // Also cover folding either private arm into the tail join.
    for (private_zero, private_one, checked) in [
        (true, true, false),
        (true, false, false),
        (false, true, true),
    ] {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let ty = TypeId::I64;
        let id = mb.declare_function("sip13", vec![ty, ty], vec![ty; 4], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let entry = b.create_block();
        let other = b.create_block();
        let merge = b.create_block();
        let body = b.create_block();
        let join = b.create_block();
        let zero_exit = if private_zero { b.create_block() } else { join };
        let out = if private_one { b.create_block() } else { join };

        b.switch_to_block(entry);
        let (n, msg) = (b.param(0), b.param(1));
        let zero = b.const_int(ty, 0);
        let one = b.const_int(ty, 1);
        let step = b.const_int(ty, 8);
        let data = b.create_slot(8, 8);
        let ptr = b.addr_of_slot(data);
        b.store(ptr, msg, 8);
        let slots = [11, 23, 37, 47].map(|seed| {
            let slot = b.create_slot(8, 8);
            let p = b.addr_of_slot(slot);
            let init = b.const_int(ty, seed);
            b.store(p, init, 8);
            p
        });
        let empty = b.icmp(ICmpPred::Eq, n, zero);
        b.branch(empty, merge, other);
        b.switch_to_block(other);
        let needed = b.binop(Opcode::Sub, InstFlags::NONE, step, n);
        b.store(slots[0], needed, 8);
        b.jump(merge);

        b.switch_to_block(merge);
        let (_, start) = b.phi(ty, &[(entry, zero), (other, needed)]);
        let mask = b.const_int(ty, u128::from(!7u64));
        let seven = b.const_int(ty, 7);
        let left = b.binop(Opcode::Sub, InstFlags::NUW, step, start);
        let tail = b.binop(Opcode::And, InstFlags::NONE, left, seven);
        let end = b.binop(Opcode::And, InstFlags::NONE, left, mask);
        let initial = slots.map(|p| b.load(p, ty, 8));
        let take = b.icmp(ICmpPred::Ult, start, end);
        if checked {
            let selected = b.select(take, left, msg);
            b.store(ptr, selected, 8);
        }
        b.branch(take, body, zero_exit);

        b.switch_to_block(body);
        let (iv_phi, iv) = b.phi(ty, &[(merge, start)]);
        let carried = initial.map(|x| b.phi(ty, &[(merge, x)]));
        let mut v = carried.map(|(_, x)| x);
        let addr = b.ptr_offset(ptr, iv);
        let word = b.load(addr, ty, 8);
        v[3] = b.binop(Opcode::Xor, InstFlags::NONE, v[3], word);
        // One SipRound, with expanded rotates to exercise the body budget.
        for (a, r, bits) in [
            (0, 1, 13), (0, 0, 32), (2, 3, 16),
            (0, 3, 21), (2, 1, 17), (2, 2, 32),
        ] {
            if a != r {
                v[a] = b.add(v[a], v[r]);
            }
            let l = b.const_int(ty, bits);
            let h = b.const_int(ty, 64 - bits);
            let lo = b.binop(Opcode::Shl, InstFlags::NONE, v[r], l);
            let hi = b.binop(Opcode::LShr, InstFlags::NONE, v[r], h);
            v[r] = b.binop(Opcode::Or, InstFlags::NONE, lo, hi);
            if a != r {
                v[r] = b.binop(Opcode::Xor, InstFlags::NONE, v[r], v[a]);
            }
        }
        v[0] = b.binop(Opcode::Xor, InstFlags::NONE, v[0], word);
        let next = if checked {
            let pair = b.int_overflow(Opcode::AddOverflow, false, iv, step);
            b.extract_result(pair, 0)
        } else {
            b.binop(Opcode::Add, InstFlags::NUW, iv, step)
        };
        b.add_phi_incoming(iv_phi, body, next);
        for ((phi, _), value) in carried.into_iter().zip(v) {
            b.add_phi_incoming(phi, body, value);
        }
        let more = b.icmp(ICmpPred::Ult, next, end);
        b.branch(more, body, out);

        let (skip, skipped) = if private_zero {
            b.switch_to_block(zero_exit);
            let x = b.add(start, tail);
            b.jump(join);
            (zero_exit, x)
        } else {
            (merge, start)
        };
        let (taken, pos) = if private_one {
            b.switch_to_block(out);
            let (_, index) = b.phi(ty, &[(body, next)]);
            for (p, value) in slots.into_iter().zip(v) {
                b.store(p, value, 8);
            }
            let x = b.add(index, tail);
            b.jump(join);
            (out, x)
        } else {
            (body, next)
        };
        b.switch_to_block(join);
        let (_, did) = b.phi(ty, &[(skip, zero), (taken, one)]);
        let (_, index) = b.phi(ty, &[(skip, skipped), (taken, pos)]);
        let (_, same) = b.phi(ty, &[(skip, tail), (taken, tail)]);
        let mut result = if private_one {
            slots.map(|p| b.load(p, ty, 8))
        } else {
            std::array::from_fn(|i| b.phi(ty, &[(skip, initial[i]), (taken, v[i])]).1)
        };
        result[0] = b.add(result[0], tail);
        result[1] = b.add(result[1], did);
        result[2] = b.add(result[2], index);
        result[3] = b.add(result[3], same);
        b.ret(&result);
        b.finish();

        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let f = opt.defined_func_mut(id).unwrap();
        assert_eq!(const_along_pred(f, merge, entry, end, 0), Some((8, 64)));
        assert!(fold(
            f, &mut None, &mut FxHashSet::default(),
            OptLevel::Aggressive, &mut LazyValUses::default(),
        ));
        f.recompute_cfg();
        let branch = &f.insts[f.blocks[entry.index()].last_inst.index()];
        let fast = BlockId::new(f.inst_raw_operands(branch)[1]);
        assert_ne!(fast, merge);
        let jump = &f.insts[f.blocks[fast.index()].last_inst.index()];
        assert_eq!(jump.op, Opcode::Jump);
        assert_eq!(f.inst_raw_operands(jump), [out.raw()]);
        assert_eq!(f.block_insts(fast).filter(|i| f.insts[i.index()].op == Opcode::Load).count(), 5);
        verify_module(&opt).unwrap();
        for n in [0, 1, 4, 7] {
            let args = [InterpValue::int(n, 64), InterpValue::int(0xfedc_ba98_7654_3210, 64)];
            let run = |m| Interpreter::new(m, InterpConfig::default()).run(id, &args).unwrap().status;
            let expected = run(&orig);
            assert!(matches!(expected, InterpStatus::Returned(_)));
            assert_eq!(run(&opt), expected, "ntail={n}, zero={private_zero}, one={private_one}");
        }
    }
}
