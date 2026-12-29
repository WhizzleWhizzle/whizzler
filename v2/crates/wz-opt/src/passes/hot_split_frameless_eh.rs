//! Eligibility and frame ownership for frameless fast-path extraction.

use super::*;
use wz_ir::{EhAux, SlotId};

pub(super) struct Candidate {
    pub(super) can_peel: bool,
}

fn slot_op(op: Opcode) -> bool {
    matches!(op, Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd)
}

fn removes_frame(op: Opcode) -> bool {
    matches!(op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke | Opcode::AddrOfSlot)
}

pub(super) fn is_slow_boundary(op: Opcode) -> bool {
    removes_frame(op) || matches!(op, Opcode::LandingPad | Opcode::Resume)
}

pub(super) fn scan_candidate(f: &Function) -> Option<Candidate> {
    if crate::analysis::callgraph::has_cold_body(f)
        || f.meta.no_inline
        || f.sig.variadic
        || f.blocks.len() < 3
        || super::super::hot_split::cold_fragment_parent(&f.name).is_some()
        || !matches!(f.meta.calling_conv, CallingConv::Rust | CallingConv::C | CallingConv::Fast)
        || !f.sig.param_attrs.iter().all(|a| matches!(a.kind, ParamKind::Plain | ParamKind::SRet))
        || !f.sig.returns.iter().copied().all(super::super::hot_split::is_abi_safe_type)
        || f.slots.iter().any(|s| s.scalable)
    {
        return None;
    }

    let mut can_peel = f.meta.personality.is_none() && f.blocks.len() >= 4;
    let mut work = false;
    let mut count = 0;
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            count += 1;
            if count > 550 {
                return None;
            }
            let inst = f.insts[iid.index()];
            match inst.op {
                Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::CatchRet
                | Opcode::CleanupRet
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr
                | Opcode::SveOp => return None,
                Opcode::Call | Opcode::TailCall | Opcode::Invoke | Opcode::IndirectCall => {
                    if f.aux_calls.get(inst.aux as usize)?.funclet.is_some() {
                        return None;
                    }
                }
                _ => {}
            }
            if bi == 0 && (is_slow_boundary(inst.op) || slot_op(inst.op)) {
                return None;
            }
            work |= removes_frame(inst.op);
            if is_slow_boundary(inst.op) && inst.op != Opcode::Call {
                can_peel = false;
            }
        }
    }
    work.then_some(Candidate { can_peel })
}

/// Lifetime markers alone must not move the cut or leave a slot in the caller.
pub(super) fn validate_hot(f: &Function, hot: &[bool]) -> Option<bool> {
    let mut atomic = false;
    for (bi, &keep) in hot.iter().enumerate() {
        if !keep {
            continue;
        }
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let op = f.insts[iid.index()].op;
            if slot_op(op) || is_slow_boundary(op) {
                return None;
            }
            atomic |= matches!(
                op,
                Opcode::AtomicLoad | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicCmpXchg
            );
        }
    }
    (atomic || hot.len() >= 4).then_some(atomic)
}

pub(super) fn profitable_non_loop(
    f: &Function,
    cfg: &CfgInfo,
    hot: &[bool],
    atomic: bool,
    cuts: usize,
    cloned: usize,
) -> bool {
    if cuts > 3 || cloned > 384 {
        return false;
    }
    let mut eliminated = false;
    let mut hot_cost = 0;
    let mut slow_cost = 0;
    let mut removed = 0;
    for (bi, &keep) in hot.iter().enumerate() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        for iid in f.block_insts(bb) {
            let op = f.insts[iid.index()].op;
            if !keep {
                removed += 1;
                eliminated |= removes_frame(op);
            }
            if matches!(
                op,
                Opcode::ConstInt
                    | Opcode::ConstFloat
                    | Opcode::ConstVec
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if keep {
                hot_cost += 1;
            } else {
                slow_cost += 1;
            }
        }
    }
    // Shared suffixes are removed only once. Cloned hot joins remain in the caller.
    let duplicate_cost = cloned.saturating_sub(removed);
    let (max_hot, min_slow) = if atomic { (64, 3) } else { (32, 4) };
    eliminated && duplicate_cost <= 24 && hot_cost <= max_hot && slow_cost >= min_slow
}

pub(super) struct RegionResources {
    slots: Vec<SlotId>,
    pub(super) needs_personality: bool,
}

/// A sibling call destroys the helper frame. Walk backwards through SSA, including
/// integer casts and cyclic phis. Opaque results can hide a stored or returned alias.
fn tail_may_borrow_frame(f: &Function, mut pending: Vec<ValueId>) -> bool {
    let mut visited = FxHashSet::default();
    while let Some(v) = pending.pop() {
        if !visited.insert(v) {
            continue;
        }
        let meta = f.values[v.index()];
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let def = f.insts[meta.def as usize];
        match def.op {
            Opcode::AddrOfSlot
            | Opcode::Load
            | Opcode::AtomicLoad
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::VecMaskedLoad
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke => return true,
            _ => for_each_inst_value_use(f, &def, |arg| pending.push(arg)),
        }
    }
    false
}

pub(super) fn analyze_region(
    f: &Function,
    reach: &[BlockId],
    live_in: &[ValueId],
    phi_args: &FxHashMap<ValueId, FxHashMap<BlockId, ValueId>>,
) -> Option<RegionResources> {
    // Only original parameters may cross the cut as pointers. Check the actual
    // arguments on each edge for a phi lowered to per-predecessor trampolines.
    let derived = |v: ValueId| {
        let meta = f.values[v.index()];
        meta.ty == TypeId::PTR && !meta.flags.contains(ValueFlags::IS_PARAM)
    };
    for &v in live_in {
        if let Some(args) = phi_args.get(&v) {
            if args.values().copied().any(derived) {
                return None;
            }
        } else if derived(v) {
            return None;
        }
    }

    let mut slots = Vec::new();
    let mut needs_personality = false;
    let mut tail_args = Vec::new();
    for &bb in reach {
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            let ops = f.inst_raw_operands(&inst);
            match inst.op {
                op if slot_op(op) => {
                    let slot = SlotId::new(*ops.first()?);
                    f.slots.get(slot.index())?;
                    slots.push(slot);
                }
                Opcode::Invoke => {
                    if ops.len() < 2 {
                        return None;
                    }
                    needs_personality = true;
                }
                Opcode::LandingPad => {
                    let EhAux::LandingPad { personality, .. } = f.aux_eh.get(inst.aux as usize)?
                    else {
                        return None;
                    };
                    if Some(*personality) != f.meta.personality {
                        return None;
                    }
                    needs_personality = true;
                }
                Opcode::Resume => needs_personality = true,
                Opcode::TailCall => tail_args.extend(ops.iter().copied().map(ValueId::new)),
                _ => {}
            }
        }
    }
    if needs_personality && f.meta.personality.is_none() {
        return None;
    }
    if !slots.is_empty() && tail_may_borrow_frame(f, tail_args) {
        return None;
    }
    slots.sort_unstable();
    slots.dedup();
    Some(RegionResources { slots, needs_personality })
}

pub(super) fn allocate_slots(
    caller: &Function,
    helper: &mut Function,
    resources: &RegionResources,
) -> FxHashMap<SlotId, SlotId> {
    resources.slots.iter().map(|&old| {
        let new = helper.create_slot(caller.slots[old.index()].clone());
        (old, new)
    }).collect()
}

pub(super) fn clone_special(
    caller: &Function,
    h: &mut Function,
    old: Inst,
    result: ValueId,
    values: &FxHashMap<ValueId, ValueId>,
    blocks: &FxHashMap<BlockId, BlockId>,
    slots: &FxHashMap<SlotId, SlotId>,
) -> Inst {
    let ops = caller.inst_raw_operands(&old);
    let value = |raw| values[&ValueId::new(raw)].raw();
    let mut aux = old.aux;
    let (ops_start, ops_len) = match old.op {
        Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            h.push_operands(&[slots[&SlotId::new(ops[0])].raw()])
        }
        Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
            let mut words = Vec::with_capacity(ops.len());
            let args = if old.op == Opcode::Invoke {
                words.push(blocks[&BlockId::new(ops[0])].raw());
                words.push(blocks[&BlockId::new(ops[1])].raw());
                &ops[2..]
            } else {
                ops
            };
            // For indirect calls the callee pointer is the first SSA operand.
            words.extend(args.iter().copied().map(value));
            aux = h.aux_calls.len() as u16;
            h.aux_calls.push(caller.aux_calls[old.aux as usize].clone());
            h.push_operands(&words)
        }
        Opcode::LandingPad => {
            aux = h.aux_eh.len() as u16;
            h.aux_eh.push(caller.aux_eh[old.aux as usize].clone());
            (0, 0)
        }
        Opcode::Resume => h.push_operands(&[value(ops[0])]),
        Opcode::AtomicNotify => h.push_operands(&[value(ops[0]), value(ops[1]), ops[2]]),
        Opcode::AtomicWait => {
            h.push_operands(&[value(ops[0]), value(ops[1]), value(ops[2]), ops[3]])
        }
        _ => unreachable!("unexpected special opcode {}", old.op),
    };
    Inst { result, ops_start, ops_len, aux, ..old }
}

pub(super) fn cleanup_caller(caller: &mut Function) {
    if crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads(caller).is_none() {
        caller.recompute_cfg();
    }
    let has_slots = (0..caller.blocks.len()).any(|bi| {
        caller.block_insts(BlockId::from_usize(bi)).any(|iid| slot_op(caller.insts[iid.index()].op))
    });
    if !has_slots {
        caller.scrub_unlinked_insts(slot_op);
        caller.slots.clear();
    }
    caller.compact_aux_tables();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::hot_split::verify_cold_fragment_invariants;
    use wz_ir::{
        AtomicOrder, ExternAction, ExternHandler, ICmpPred, InterpConfig, InterpStatus,
        InterpValue, Interpreter, ModuleBuilder, Pointer, Signature, TargetSpec, decode_module,
        encode_module, verify_module,
    };

    fn builder() -> ModuleBuilder {
        ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap())
    }

    fn optimize(m: &Module) -> Module {
        verify_module(m).unwrap();
        verify_cold_fragment_invariants(m).unwrap();
        let mut opt = m.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, opt.target);
        FramelessFastPathSplitPass
            .run(&mut opt, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&opt).unwrap();
        verify_cold_fragment_invariants(&opt).unwrap();
        let decoded = decode_module(&encode_module(&opt)).unwrap();
        verify_module(&decoded).unwrap();
        verify_cold_fragment_invariants(&decoded).unwrap();
        decoded
    }

    fn count(f: &Function, op: Opcode) -> usize {
        (0..f.blocks.len())
            .flat_map(|i| f.block_insts(BlockId::from_usize(i)))
            .filter(|iid| f.insts[iid.index()].op == op)
            .count()
    }

    fn assert_frameless(f: &Function, tails: usize) {
        for op in [Opcode::Call, Opcode::IndirectCall, Opcode::Invoke, Opcode::AddrOfSlot,
                   Opcode::LifetimeStart, Opcode::LifetimeEnd, Opcode::LandingPad, Opcode::Resume] {
            assert_eq!(count(f, op), 0, "{op}");
        }
        assert_eq!(count(f, Opcode::TailCall), tails);
        assert!(f.slots.is_empty());
        assert!(f.meta.personality.is_none());
        assert!(f.aux_eh.is_empty());
        assert_eq!(f.aux_calls.len(), tails);
    }

    fn park(fragment: bool, seh: bool) -> (Module, FuncId, FuncId) {
        let mut mb = builder();
        let pers = mb.declare_extern(
            "personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let wait = if fragment {
            let id = mb.declare_function_sig("park_timeout.__wz_cold_0", sig);
            let mut fb = mb.build_function(id);
            let meta = &mut fb.func_mut().meta;
            meta.no_inline = true;
            meta.cold = true;
            meta.linkage = wz_ir::Linkage::Internal;
            meta.address_significant = false;
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let arg = fb.param(0);
            fb.ret(&[arg]);
            fb.finish();
            id
        } else {
            mb.declare_extern("wait", sig)
        };
        let id = mb.declare_function(
            "park_timeout", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        fb.func_mut().meta.personality = Some(pers);
        let entry = fb.create_block();
        let fast = fb.create_block();
        let slow = fb.create_block();
        let normal = fb.create_block();
        let cleanup = fb.create_block();
        let _unused = fb.create_slot(1, 1);
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let state = fb.atomic_load(ptr, TypeId::I64, 8, AtomicOrder::Acquire);
        let zero = fb.const_int(TypeId::I64, 0);
        let ready = fb.icmp(ICmpPred::Eq, state, zero);
        fb.branch(ready, fast, slow);
        fb.switch_to_block(fast);
        fb.ret(&[zero]);
        fb.switch_to_block(slow);
        fb.lifetime_start(slot);
        let addr = fb.addr_of_slot(slot);
        fb.store(addr, state, 8);
        let (_, result) = fb.invoke(wait, &[state], TypeId::I64, normal, cleanup, None, None);
        fb.switch_to_block(normal);
        let saved = fb.load(addr, TypeId::I64, 8);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, saved, result.unwrap());
        fb.lifetime_end(slot);
        fb.ret(&[sum]);
        fb.switch_to_block(cleanup);
        if seh {
            let (_, token) = fb.cleanup_pad(None, &[]);
            fb.lifetime_end(slot);
            fb.cleanup_ret(token, None);
        } else {
            let ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, exn) = fb.landingpad(ty, pers, true, vec![]);
            fb.lifetime_end(slot);
            fb.resume(exn);
        }
        fb.finish();
        (mb.finish(), id, wait)
    }

    fn run_park(m: &Module, id: FuncId, state: i64) -> InterpStatus {
        let mut interp = Interpreter::new(m, InterpConfig::default());
        let handler: ExternHandler = |_, args| {
            if args[0].as_i64() == Some(2) {
                Ok(ExternAction::Unwind { exn_ptr: Pointer::NULL, selector: 17 })
            } else {
                Ok(ExternAction::Return(vec![InterpValue::i64(40)]))
            }
        };
        interp.register_extern("wait", handler);
        let ptr = interp.memory_mut().alloc_external(&state.to_le_bytes(), 8, true);
        interp.run(id, &[InterpValue::Ptr(ptr)]).unwrap().status
    }

    #[test]
    fn park_timeout_atomic_fast_path_slots_invoke_resume() {
        let (m, id, _) = park(false, false);
        let opt = optimize(&m);
        let caller = opt.defined_func(id).unwrap();
        assert_frameless(caller, 1);
        assert_eq!(count(caller, Opcode::AtomicLoad), 1);
        let helper = opt.defined_func(opt.find_func_by_name("park_timeout.__wz_cold_0").unwrap()).unwrap();
        assert_eq!(helper.meta.personality, m.defined_func(id).unwrap().meta.personality);
        assert_eq!(helper.slots.len(), 1);
        assert_eq!(helper.slots[0].size, 8);
        for op in [Opcode::AddrOfSlot, Opcode::LifetimeStart, Opcode::Invoke,
                   Opcode::LandingPad, Opcode::Resume] {
            assert_eq!(count(helper, op), 1);
        }
        assert_eq!(count(helper, Opcode::LifetimeEnd), 2);
        for (state, expected) in [
            (0, InterpStatus::Returned(vec![InterpValue::i64(0)])),
            (1, InterpStatus::Returned(vec![InterpValue::i64(41)])),
            (2, InterpStatus::Unwound { exn_ptr: Pointer::NULL, selector: 17 }),
        ] {
            assert_eq!(run_park(&m, id, state), expected);
            assert_eq!(run_park(&opt, id, state), expected);
        }
    }

    #[test]
    fn three_block_atomic_indirect_call() {
        let mut mb = builder();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let wait = mb.declare_extern("wait", sig.clone());
        let id = mb.declare_function(
            "three", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        let fast = fb.create_block();
        let slow = fb.create_block();
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let state = fb.atomic_load(ptr, TypeId::I64, 8, AtomicOrder::Acquire);
        let zero = fb.const_int(TypeId::I64, 0);
        let ready = fb.icmp(ICmpPred::Eq, state, zero);
        let callee = fb.addr_of_func(wait);
        fb.branch(ready, fast, slow);
        fb.switch_to_block(fast);
        fb.ret(&[zero]);
        fb.switch_to_block(slow);
        let result = fb.indirect_call(callee, sig, &[state], None, None).unwrap();
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, state, result);
        fb.ret(&[sum]);
        fb.finish();
        let opt = optimize(&mb.finish());
        assert_frameless(opt.defined_func(id).unwrap(), 1);
        assert_eq!(run_park(&opt, id, 1), InterpStatus::Returned(vec![InterpValue::i64(41)]));
    }

    #[test]
    fn invoke_existing_cold_fragment_promoted() {
        let (m, id, wait) = park(true, false);
        let opt = optimize(&m);
        assert_frameless(opt.defined_func(id).unwrap(), 1);
        assert_eq!(opt.defined_func(wait).unwrap().name, "park_timeout.__wz_shared_cold_0");
        assert_eq!(run_park(&opt, id, 1), InterpStatus::Returned(vec![InterpValue::i64(2)]));
    }

    fn small(hot_slot: bool) -> (Module, FuncId) {
        let mut mb = builder();
        let fallback = mb.declare_extern(
            "fallback", Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let id = mb.declare_function(
            "small", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        let fast = fb.create_block();
        let slow = fb.create_block();
        let done = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        if hot_slot {
            let slot = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(slot);
            fb.store(p, x, 8);
        }
        let zero = fb.const_int(TypeId::I64, 0);
        let ok = fb.icmp(ICmpPred::Eq, x, zero);
        fb.branch(ok, fast, slow);
        fb.switch_to_block(fast);
        fb.ret(&[x]);
        fb.switch_to_block(slow);
        let y = fb.call(fallback, &[x], TypeId::I64, None, None).unwrap();
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, x, y);
        fb.jump(done);
        fb.switch_to_block(done);
        fb.ret(&[sum]);
        fb.finish();
        (mb.finish(), id)
    }

    #[test]
    fn non_loop_small_fast_return() {
        let (m, id) = small(false);
        let opt = optimize(&m);
        assert_frameless(opt.defined_func(id).unwrap(), 1);
        assert_eq!(opt.functions.len(), m.functions.len() + 1);
    }

    #[test]
    fn hot_slot_and_seh_rejected() {
        let (hot, _) = small(true);
        let (seh, _, _) = park(false, true);
        for m in [hot, seh] {
            assert_eq!(optimize(&m), m);
        }
    }

    fn shared(unsafe_tail: bool) -> (Module, FuncId) {
        let mut mb = builder();
        let consume = mb.declare_extern(
            "consume", Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust),
        );
        let id = mb.declare_function(
            "shared", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        let check = fb.create_block();
        let fast = fb.create_block();
        let left = fb.create_block();
        let right = fb.create_block();
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let zero = fb.const_int(TypeId::I64, 0);
        let neg = fb.icmp(ICmpPred::Slt, x, zero);
        fb.branch(neg, left, check);
        fb.switch_to_block(check);
        let pos = fb.icmp(ICmpPred::Sgt, x, zero);
        fb.branch(pos, right, fast);
        fb.switch_to_block(fast);
        fb.ret(&[zero]);
        for (bb, n) in [(left, 1), (right, 2)] {
            fb.switch_to_block(bb);
            let p = fb.addr_of_slot(slot);
            let c = fb.const_int(TypeId::I64, n);
            fb.store(p, c, 8);
            if unsafe_tail && bb == right {
                let alias = fb.ptr_offset(p, zero);
                fb.tail_call(consume, &[alias], None);
                continue;
            }
            let val = fb.load(p, TypeId::I64, 8);
            fb.ret(&[val]);
        }
        fb.finish();
        (mb.finish(), id)
    }

    #[test]
    fn slot_address_in_second_tail_rejects_all_cuts() {
        let (m, _) = shared(true);
        assert_eq!(optimize(&m), m);
    }

    #[test]
    fn shared_slot_distinct_cut_targets() {
        let (m, id) = shared(false);
        let opt = optimize(&m);
        assert_frameless(opt.defined_func(id).unwrap(), 2);
        assert_eq!(opt.functions.len(), 3);
        for helper in opt.functions.iter().filter(|f| f.id != id) {
            assert_eq!(helper.slots.len(), 1);
            assert_eq!(count(helper, Opcode::AddrOfSlot), 1);
        }
        for (x, result) in [(-1, 1), (0, 0), (1, 2)] {
            let mut interp = Interpreter::new(&opt, InterpConfig::default());
            let status = interp.run(id, &[InterpValue::i64(x)]).unwrap().status;
            assert_eq!(status, InterpStatus::Returned(vec![InterpValue::i64(result)]));
        }
    }
}
