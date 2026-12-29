//! Partial redundancy elimination for a repeated read-only lookup. An immediate
//! retry with a copied scalar key can reuse a null result on the unchanged edge.
//! Other incoming edges still evaluate the second call, even after a write.
mod packed;
mod share;
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{insert_const_int_before, value_use_counts};
use wz_ir::ICmpPred;

pub(super) fn prepare(
    m: &mut Module,
    cfg: &OptPipelineConfig,
    analyses: &mut AnalysisCache,
) -> bool {
    if cfg.level != OptLevel::Aggressive
        || !matches!(
            m.target.arch,
            wz_target::Arch::AArch64 | wz_target::Arch::X86_64
        )
    {
        return false;
    }
    let mut changed = share::prepare(m);
    for f in &mut m.functions {
        changed |= packed::run(f);
    }
    if changed {
        analyses.invalidate_module(PreservedAnalyses::NONE);
    }
    changed
}

fn value(f: &mut Function, at: InstId, op: Opcode, ty: TypeId, args: &[u32]) -> ValueId {
    let (ops_start, ops_len) = f.push_operands(args);
    let result = if matches!(op, Opcode::Store | Opcode::Branch) {
        ValueId::INVALID
    } else {
        f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE)
    };
    f.insert_inst_before(
        at,
        Inst {
            op,
            flags: InstFlags::NONE,
            result,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    result
}

fn uses(f: &Function, i: &Inst, v: ValueId) -> bool {
    let mut used = false;
    for_each_inst_value_use(f, i, |x| used |= x == v);
    used
}

fn definition(f: &Function, v: ValueId) -> Option<&Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize)
}

// Only a load of exactly the copied scalar may observe the key. In particular,
// reject address comparisons, escaping references, calls and atomic operations.
fn repeatable(c: &Function, ty: TypeId) -> bool {
    use Opcode::*;
    let key = c.params[1];
    if !matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64) {
        return false;
    }
    let mut temp = None;
    for bi in 0..c.blocks.len() {
        for j in c.block_insts(BlockId::from_usize(bi)) {
            let i = &c.insts[j.index()];
            if uses(c, i, key) && (i.op != Load || c.value_type(i.result) != Some(ty)) {
                return false;
            }
            match i.op {
                Load if !i.flags.contains(InstFlags::VOLATILE) => (),
                AddrOfSlot if temp.is_none() => temp = Some(j),
                Store
                    if !i.flags.contains(InstFlags::VOLATILE)
                        && temp.is_some_and(|id| fwd_store(c, j, id)) => {}
                LifetimeStart | LifetimeEnd | ConstInt | ConstZero | Add | Sub | Mul | Shl
                | LShr | Rotl | Rotr | Xor | And | Or | Ctz | Trunc | ZExt | ICmp | PtrOffset
                | Phi | Branch | Jump | Return | Bitcast | VecSplat | VecInsertLane
                | VecExtractLane => (),
                _ => return false,
            }
        }
    }
    // A local address is otherwise observable (e.g. returning a stack address).
    temp.is_none_or(|id| private_roundtrip(c, id))
}

fn fwd_store(f: &Function, i: InstId, slot: InstId) -> bool {
    f.inst_raw_operands(&f.insts[i.index()])[0] == f.insts[slot.index()].result.raw()
}

// Rust may copy an integer through a temporary byte array before mixing it.
// Require a single initialized store/load pair with no escaping addresses.
fn private_roundtrip(f: &Function, id: InstId) -> bool {
    let slot = f.insts[id.index()].result;
    let counts = value_use_counts(f);
    if counts[slot.index()] != 2 {
        return false;
    }
    let mut store = f.inst_links[id.index()].next;
    if !store.is_valid() {
        return false;
    }
    if f.insts[store.index()].op == Opcode::LifetimeStart {
        store = f.inst_links[store.index()].next;
    }
    let Some(s) = f.insts.get(store.index()) else {
        return false;
    };
    if s.op != Opcode::Store || !fwd_store(f, store, id) {
        return false;
    }
    let ty = f.value_type(ValueId::new(f.inst_raw_operands(s)[1]));
    let off = f.inst_links[store.index()].next;
    let Some(p) = f.insts.get(off.index()) else {
        return false;
    };
    if p.op != Opcode::PtrOffset || counts[p.result.index()] != 1 {
        return false;
    }
    let args = f.inst_raw_operands(p);
    if args[0] != slot.raw() || !matches!(const_int_of(f, ValueId::new(args[1])), Some((0, _))) {
        return false;
    }
    let Some(l) = f.insts.get(f.inst_links[off.index()].next.index()) else {
        return false;
    };
    l.op == Opcode::Load
        && f.inst_raw_operands(l)[0] == p.result.raw()
        && ty == f.value_type(l.result)
        && ty.is_some_and(TypeId::is_int)
}

fn candidate(c: &Function) -> bool {
    c.sig.params == [TypeId::PTR, TypeId::PTR]
        && c.sig.returns == [TypeId::PTR]
        && !c.sig.variadic
        && c.sig.param_attrs.iter().all(|a| a.kind == ParamKind::Plain)
        && matches!(c.meta.linkage, Linkage::Private | Linkage::Internal)
        && c.params
            .iter()
            .all(|&p| c.values[p.index()].flags.contains(ValueFlags::READ_ONLY))
        && !c.meta.always_inline
        && !c.meta.no_inline
}

// A repeated invoke can become two ordinary calls after the nounwind and
// scalar-promotion passes. Keep the pair intact until that cleanup runs.
fn defer_pairs(m: &Module, f: &Function, calls: &mut Vec<InstId>) {
    let mut first = FxHashMap::default();
    let mut delay = FxHashSet::default();
    for &id in calls.iter() {
        let call = &f.insts[id.index()];
        if call.op != Opcode::Invoke
            || call.result.is_invalid()
            || f.value_type(call.result) != Some(TypeId::PTR)
        {
            continue;
        }
        let CallTarget::Direct(fid) = f.aux_calls[call.aux as usize].target else {
            continue;
        };
        let [obj, key] = call_arg_operands(f, call) else {
            continue;
        };
        if definition(f, ValueId::new(*key)).is_none_or(|i| i.op != Opcode::AddrOfSlot) {
            continue;
        }
        let Some(c) = m.defined_func(fid) else {
            continue;
        };
        if !candidate(c) || c.aux_calls.is_empty() {
            continue;
        }
        if let Some((prior, other)) = first.insert((fid, *obj), (id, *key))
            && other != *key
        {
            delay.insert(prior);
            delay.insert(id);
        }
    }
    if !delay.is_empty() {
        calls.retain(|id| !delay.contains(id));
    }
}

// Inlining short, branch-free integer mixers exposes the scalar loads of an
// otherwise opaque reference argument. Keep the normal legality and growth caps.
pub(super) fn mixer(c: &Function, live: usize) -> bool {
    c.blocks.len() == 1
        && live <= 128
        && c.aux_calls.is_empty()
        && c.sig.returns.len() == 1
        && c.sig.returns[0].is_int()
        && c.params
            .iter()
            .any(|&v| c.values[v.index()].flags.contains(ValueFlags::READ_ONLY))
        && c.block_insts(BlockId::new(0))
            .filter(|j| matches!(c.insts[j.index()].op, Opcode::Rotl | Opcode::Rotr))
            .nth(3)
            .is_some()
}

struct Retry {
    call: InstId,
    edge: BlockId,
    other: BlockId,
    passed: ValueId,
}

fn inspect(
    c: &Function,
    f: &Function,
    cfg: &CfgInfo,
    iid: InstId,
    required: Option<TypeId>,
) -> Option<Retry> {
    let i = &f.insts[iid.index()];
    let block = f.inst_links[iid.index()].block;
    if block.raw() == 0 || cfg.preds[block.index()].len() != 2 {
        return None;
    }
    let &[obj, other] = f.inst_raw_operands(i) else {
        return None;
    };
    let args = &f.aux_calls[i.aux as usize];
    if args.funclet.is_some() || args.fixed_arg_count.is_some() {
        return None;
    }
    let key = ValueId::new(other);
    let slot = definition(f, key)?;
    if slot.op != Opcode::AddrOfSlot {
        return None;
    }
    // Require the only memory change before the retry to be a direct copy
    // from the first key into a distinct, private temporary.
    let mut src = None;
    let mut copied = false;
    for j in f.block_insts(block) {
        if j == iid {
            break;
        }
        let a = &f.insts[j.index()];
        let op = f.inst_raw_operands(a);
        match a.op {
            Opcode::Add
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::AddrOfGlobal
            | Opcode::AddrOfSlot => (),
            Opcode::Store
                if !copied
                    && !a.flags.contains(InstFlags::VOLATILE)
                    && op[0] == other
                    && src == Some(ValueId::new(op[1])) =>
            {
                copied = true
            }
            Opcode::Load if src.is_none() && !a.flags.contains(InstFlags::VOLATILE) => {
                src = Some(a.result)
            }
            _ => return None,
        }
    }
    if !copied {
        return None;
    }
    let ty = f.value_type(src?)?;
    if !ty.is_int() || required.is_some_and(|t| t != ty) {
        return None;
    }
    let original = f.inst_raw_operands(definition(f, src?)?)[0];
    let (edge, passed) = cfg.preds[block.index()].iter().find_map(|&pred| {
        let b = &f.blocks[pred.index()];
        if pred.raw() == 0
            || b.first_inst != b.last_inst
            || f.insts[b.last_inst.index()].op != Opcode::Jump
            || cfg.preds[pred.index()].len() != 1
        {
            return None;
        }
        let first = cfg.preds[pred.index()][0];
        let term = f.blocks[first.index()].last_inst;
        let t = &f.insts[term.index()];
        let &[cond, yes, no] = f.inst_raw_operands(t) else {
            return None;
        };
        if t.op != Opcode::Branch || yes != pred.raw() || no == yes {
            return None;
        }
        let cmp = f.inst_links[term.index()].prev;
        let test = f.insts.get(cmp.index())?;
        if test.op != Opcode::ICmp || test.aux != ICmpPred::Eq as u16 || cond != test.result.raw() {
            return None;
        }
        let a = f.insts.get(f.inst_links[cmp.index()].prev.index())?;
        let &[val, zero] = f.inst_raw_operands(test) else {
            return None;
        };
        if a.op != Opcode::Call
            || a.result.raw() != val
            || &f.aux_calls[a.aux as usize] != args
            || f.inst_raw_operands(a) != [obj, original]
        {
            return None;
        }
        if definition(f, ValueId::new(zero))?.op != Opcode::ConstZero {
            return None;
        }
        Some((pred, test.result))
    })?;
    if !repeatable(c, ty) {
        return None;
    }
    for (idx, a) in f.insts.iter().enumerate() {
        if f.inst_links[idx].block.is_invalid() || idx == iid.index() {
            continue;
        }
        if a.op == Opcode::AddrOfSlot
            && a.result != key
            && f.inst_raw_operands(a) == f.inst_raw_operands(slot)
        {
            return None;
        }
        if uses(f, a, key)
            && !(matches!(a.op, Opcode::Load | Opcode::Store)
                && f.inst_raw_operands(a)[0] == other
                && (a.op != Opcode::Store || f.inst_raw_operands(a)[1] != other))
        {
            return None;
        }
    }
    let alt = *cfg.preds[block.index()].iter().find(|&&b| b != edge)?;
    if alt == block
        || !matches!(
            f.insts[f.blocks[alt.index()].last_inst.index()].op,
            Opcode::Branch | Opcode::Jump
        )
    {
        return None;
    }
    Some(Retry {
        call: iid,
        edge,
        other: alt,
        passed,
    })
}

pub(super) fn run(
    m: &mut Module,
    id: FuncId,
    calls: &mut Vec<InstId>,
    tiers: &mut Vec<Tier>,
) -> bool {
    let f = m.defined_func(id).unwrap();
    if calls.len() < 2 || calls.len() > 512 || f.insts.len() > 10000 {
        return false;
    }
    defer_pairs(m, f, calls);
    let mut cfg = None;
    let mut actions = Vec::new();
    let mut touched = FxHashSet::default();
    // Bound the number of whole-function escape checks per caller.
    let mut budget = 8;
    for &iid in calls.iter() {
        let i = &f.insts[iid.index()];
        if i.op != Opcode::Call || f.value_type(i.result) != Some(TypeId::PTR) {
            continue;
        }
        let CallTarget::Direct(cid) = f.aux_calls[i.aux as usize].target else {
            continue;
        };
        let Some(c) = m.defined_func(cid) else {
            continue;
        };
        if cid == id || !candidate(c) || c.insts.len() > 1500 {
            continue;
        }
        let cfg = cfg.get_or_insert_with(|| CfgInfo::compute(f));
        if let Some(retry) = inspect(c, f, cfg, iid, None) {
            // Never split a predecessor of an already planned guard.
            let group = [f.inst_links[iid.index()].block, retry.edge, retry.other];
            if group.iter().all(|b| !touched.contains(b)) {
                touched.extend(group);
                actions.push(retry);
            }
        }
        budget -= 1;
        if budget == 0 {
            break;
        }
    }
    if actions.is_empty() {
        return false;
    }
    let f = m.defined_func_mut(id).unwrap();
    rewrite(f, actions, Some(tiers));
    true
}

fn rewrite(
    f: &mut Function,
    actions: impl IntoIterator<Item = Retry>,
    mut tiers: Option<&mut Vec<Tier>>,
) {
    for Retry {
        call: iid,
        edge: prev,
        other: alt,
        passed,
    } in actions
    {
        let bb = f.inst_links[iid.index()].block;
        let slow = f.create_block();
        let done = f.create_block();
        if let Some(tiers) = &mut tiers {
            let t = tiers[bb.index()];
            tiers.extend([t, t]);
        }
        // Keep the scalar copy on both paths. Only the call moves into the
        // slow block, with a result phi for its existing users.
        let false_val = insert_const_int_before(f, f.blocks[alt.index()].last_inst, TypeId::I1, 0);
        let guard = f.alloc_value(f.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
        let (ops_start, ops_len) =
            f.push_operands(&[prev.raw(), passed.raw(), alt.raw(), false_val.raw()]);
        insert_at_block_top(
            f,
            bb,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: guard,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        let mut next = f.inst_links[iid.index()].next;
        move_inst_to_block_end(f, iid, slow);
        while next.is_valid() {
            let cur = next;
            next = f.inst_links[cur.index()].next;
            move_inst_to_block_end(f, cur, done);
        }
        for succ in f.terminator_succs(&f.insts[f.blocks[done.index()].last_inst.index()]) {
            rename_phi_pred(f, succ, bb, done);
        }
        for (wt, _, _) in &mut f.branch_weights {
            if *wt == bb {
                *wt = done;
            }
        }
        let null = f.alloc_value(f.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
        f.append_inst(
            bb,
            Inst {
                op: Opcode::ConstZero,
                flags: InstFlags::NONE,
                result: null,
                ops_start: 0,
                ops_len: 0,
                aux: 0,
            },
        );
        let (ops_start, ops_len) = f.push_operands(&[guard.raw(), done.raw(), slow.raw()]);
        f.append_inst(
            bb,
            Inst {
                op: Opcode::Branch,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
        append_jump(f, slow, done);
        let res = f.insts[iid.index()].result;
        let fresh = f.alloc_value(iid.raw(), TypeId::PTR, ValueFlags::NONE);
        f.insts[iid.index()].result = fresh;
        f.values[res.index()].def = f.insts.len() as u32;
        let (ops_start, ops_len) =
            f.push_operands(&[bb.raw(), null.raw(), slow.raw(), fresh.raw()]);
        insert_at_block_top(
            f,
            done,
            Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: res,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
    }
    f.recompute_cfg();
}

#[test]
fn reuse_only_on_unchanged_edge() {
    use crate::fuzz::diff_check_module;
    use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module};
    let mut m = ModuleBuilder::new(TargetSpec::host());
    let id = m.declare_function(
        "lookup",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::PTR],
        CallingConv::Rust,
    );
    let main = m.declare_function(
        "try_twice",
        vec![TypeId::I64],
        vec![TypeId::I1],
        CallingConv::Rust,
    );
    let mut b = m.build_function(id);
    let entry = b.create_block();
    let found = b.create_block();
    let absent = b.create_block();
    b.switch_to_block(entry);
    let obj = b.param(0);
    let key = b.param(1);
    b.add_value_flags(obj, ValueFlags::READ_ONLY);
    b.add_value_flags(key, ValueFlags::READ_ONLY);
    let x = b.load(obj, TypeId::I64, 8);
    let y = b.load(key, TypeId::I64, 8);
    let eq = b.icmp(ICmpPred::Eq, x, y);
    b.branch(eq, found, absent);
    b.switch_to_block(found);
    b.ret(&[obj]);
    b.switch_to_block(absent);
    let null = b.const_zero(TypeId::PTR);
    b.ret(&[null]);
    b.finish();
    let mut b = m.build_function(main);
    let entry = b.create_block();
    let miss = b.create_block();
    let write = b.create_block();
    let retry = b.create_block();
    let val = b.create_slot(8, 8);
    let original = b.create_slot(8, 8);
    let copy = b.create_slot(8, 8);
    b.switch_to_block(entry);
    let obj = b.addr_of_slot(val);
    let key = b.addr_of_slot(original);
    let needle = b.param(0);
    let one = b.const_int(TypeId::I64, 1);
    let two = b.const_int(TypeId::I64, 2);
    let null = b.const_zero(TypeId::PTR);
    b.store(obj, one, 8);
    b.store(key, needle, 8);
    let a = b.call(id, &[obj, key], TypeId::PTR, None, None).unwrap();
    let empty = b.icmp(ICmpPred::Eq, a, null);
    b.branch(empty, miss, write);
    b.switch_to_block(miss);
    b.jump(retry);
    b.switch_to_block(write);
    b.store(obj, two, 8);
    b.jump(retry);
    b.switch_to_block(retry);
    let dup = b.addr_of_slot(copy);
    let v = b.load(key, TypeId::I64, 8);
    b.store(dup, v, 8);
    let z = b.call(id, &[obj, dup], TypeId::PTR, None, None).unwrap();
    let result = b.icmp(ICmpPred::Eq, z, null);
    b.ret(&[result]);
    b.finish();
    let mut m = m.finish();
    m.defined_func_mut(id).unwrap().meta.linkage = Linkage::Internal;
    let before = m.clone();
    verify_module(&m).unwrap();
    let f = m.defined_func(main).unwrap();
    let mut calls = [a, z]
        .map(|v| InstId::new(f.values[v.index()].def))
        .to_vec();
    let mut tiers = vec![Tier::Hot; 4];
    let c = m.defined_func_mut(id).unwrap();
    let def = c.values[y.index()].def as usize;
    c.insts[def].flags = InstFlags::VOLATILE;
    assert!(!run(&mut m, main, &mut calls, &mut tiers));
    m.defined_func_mut(id).unwrap().insts[def].flags = InstFlags::NONE;
    let mut alias = m.clone();
    let callee = alias.defined_func_mut(id).unwrap();
    let return_inst = callee.blocks[found.index()].last_inst;
    let op = callee.insts[return_inst.index()].ops_start;
    callee.operand_pool[op as usize] = callee.params[1].raw();
    verify_module(&alias).unwrap();
    assert!(!run(&mut alias, main, &mut calls, &mut tiers));
    assert!(run(&mut m, main, &mut calls, &mut tiers));
    verify_module(&m).unwrap();
    for k in [1, 2, 3] {
        diff_check_module(
            &before,
            &m,
            main,
            &[InterpValue::i64(k)],
            InterpConfig::default(),
        )
        .unwrap();
    }
}
