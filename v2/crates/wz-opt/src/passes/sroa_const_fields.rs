//! Forward immutable integer fields even when a read prevents whole-slot promotion.

use super::*;
use crate::analysis::DomTree;

pub(super) fn word_int_ty(bytes: u32) -> Option<TypeId> {
    match bytes {
        1 => Some(TypeId::I8),
        2 => Some(TypeId::I16),
        4 => Some(TypeId::I32),
        8 => Some(TypeId::I64),
        _ => None,
    }
}

pub(super) fn try_forward(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    live: &mut Vec<InstId>,
) -> bool {
    // Avoid building dominators for functions without a possible initializer.
    let mut load = false;
    let mut init = false;
    for &iid in live.iter() {
        let inst = &func.insts[iid.index()];
        match inst.op {
            Opcode::Load => load = true,
            Opcode::Store if !init => {
                let val = ValueId::new(func.inst_raw_operands(inst)[1]);
                init = const_int_of(func, val).is_some();
            }
            _ => {}
        }
        if load && init {
            break;
        }
    }
    if !load || !init {
        return false;
    }
    let dom = analyses.dom_tree(func);
    if !forward_const_scalar_fields(func, module, dom) {
        return false;
    }
    // Integer substitutions preserve pointer escapes but change the live instruction list.
    collect_live_insts_into(func, live);
    true
}

#[derive(Clone, Copy)]
struct Address {
    slot: usize,
    offset: Option<i128>,
}

#[derive(Clone, Copy)]
struct Point {
    bb: BlockId,
    pos: usize,
}

impl Point {
    fn precedes(self, other: Self, dom: &DomTree) -> bool {
        if self.bb == other.bb {
            self.pos < other.pos
        } else {
            dom.strictly_dominates(self.bb, other.bb)
        }
    }
}

#[derive(Default)]
struct Fields {
    rejected: bool,
    start: Option<Point>,
    ended_in: Option<BlockId>,
    // 0 = unwritten, MAX = conflicting or nonconstant, otherwise 1-based initializer.
    owners: Vec<u32>,
}

struct Init {
    at: Point,
    offset: usize,
    bits: u128,
}

struct Read {
    at: Point,
    iid: InstId,
    slot: usize,
    offset: usize,
    size: usize,
    ty: TypeId,
}

// Every cycle lies in the union of the intervals spanned by backward edges,
// including self edges and irreducible loops. Block layout may widen the union.
fn possible_loop_blocks(func: &Function) -> Vec<bool> {
    let mut ends = vec![0; func.blocks.len()];
    for (i, block) in func.blocks.iter().enumerate() {
        if !block.last_inst.is_invalid() {
            func.for_each_terminator_succ(&func.insts[block.last_inst.index()], |to| {
                if to.index() <= i {
                    ends[to.index()] = i + 1;
                }
            });
        }
    }
    let mut end = 0;
    ends.into_iter()
        .enumerate()
        .map(|(i, stop)| {
            end = end.max(stop);
            i < end
        })
        .collect()
}

// Number of leading readonly buffer arguments. Invoke successors are not arguments.
fn readonly_buffers(func: &Function, module: Option<&Module>, inst: &Inst) -> Option<usize> {
    let cd = func.aux_calls.get(inst.aux as usize)?;
    let CallTarget::Direct(id) = cd.target else {
        return None;
    };
    let ext = module?.extern_func(id)?;
    let sig = &ext.sig;
    let skip = if inst.op == Opcode::Invoke { 2 } else { 0 };
    let args = func.inst_raw_operands(inst).get(skip..)?;
    if sig.variadic
        || sig.sret_index().is_some()
        || (!inst.result.is_invalid() && func.value_type(inst.result) != sig.call_result_type())
        || args.len() != sig.params.len()
        || args.iter().zip(&sig.params).any(|(&v, &ty)| {
            func.value_type(ValueId::new(v)) != Some(ty)
        })
    {
        return None;
    }
    let name = ext.name.strip_prefix('_').unwrap_or(&ext.name);
    let word = |t| matches!(t, TypeId::I32 | TypeId::I64);
    match (name, sig.params.as_slice(), sig.returns.as_slice()) {
        ("memcmp" | "bcmp", [TypeId::PTR, TypeId::PTR, n], [r]) if word(*n) && word(*r) => Some(2),
        ("strlen", [TypeId::PTR], [r]) if word(*r) => Some(1),
        ("memchr", [TypeId::PTR, TypeId::I32, n], [TypeId::PTR]) if word(*n) => Some(1),
        _ => None,
    }
}

fn trace(
    func: &Function,
    module: Option<&Module>,
    dom: &DomTree,
    slots: &mut [Fields],
) -> FxHashMap<ValueId, Address> {
    let mut ptrs = FxHashMap::default();
    let mut loops = None;
    // Follow definitions before their users even when block indices are out of order.
    // Phi and select operands are checked as escapes after all addresses are known.
    let mut work = vec![BlockId::new(0)];
    while let Some(bb) = work.pop() {
        work.extend_from_slice(dom.children(bb));
        for (pos, iid) in func.block_insts(bb).enumerate() {
            let inst = &func.insts[iid.index()];
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::LifetimeStart => {
                    let fields = &mut slots[ops[0] as usize];
                    if fields.start.replace(Point { bb, pos }).is_some()
                        || loops.get_or_insert_with(|| possible_loop_blocks(func))[bb.index()]
                    {
                        fields.rejected = true;
                    }
                }
                Opcode::AddrOfSlot => {
                    let slot = ops[0] as usize;
                    let s = &func.slots[slot];
                    if !s.scalable && (1..=512).contains(&s.size) {
                        ptrs.insert(inst.result, Address { slot, offset: Some(0) });
                    }
                }
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if let Some(mut a) = ptrs.get(&ValueId::new(ops[0])).copied() {
                        if inst.op == Opcode::PtrOffset {
                            a.offset = a.offset.and_then(|off| {
                                let (bits, width) = const_int_of(func, ValueId::new(ops[1]))?;
                                off.checked_add(sign_extend_bits(bits, width))
                            });
                        }
                        ptrs.insert(inst.result, a);
                    }
                }
                Opcode::Call | Opcode::Invoke if !inst.result.is_invalid() => {
                    // memchr can return an interior pointer. Validate all of its uses too.
                    let first = if inst.op == Opcode::Invoke { 2 } else { 0 };
                    if let Some(&raw) = ops.get(first)
                        && let Some(mut a) = ptrs.get(&ValueId::new(raw)).copied()
                        && func.value_type(inst.result) == Some(TypeId::PTR)
                        && readonly_buffers(func, module, inst) == Some(1)
                    {
                        a.offset = None;
                        ptrs.insert(inst.result, a);
                    }
                }
                _ => {}
            }
        }
    }
    ptrs
}

fn record_store(
    func: &Function,
    fields: &mut Fields,
    inits: &mut Vec<Init>,
    addr: Address,
    at: Point,
    val: ValueId,
    ptr_bytes: u32,
) -> Option<()> {
    let offset = usize::try_from(addr.offset?).ok()?;
    let ty = func.value_type(val)?;
    if ty.is_scalable() {
        return None;
    }
    let size = ty.byte_size(ptr_bytes)?;
    let end = offset.checked_add(size as usize)?;
    let limit = func.slots[addr.slot].size as usize;
    if end > limit {
        return None;
    }
    let owner = if word_int_ty(size) == Some(ty)
        && let Some((bits, _)) = const_int_of(func, val)
    {
        inits.push(Init { at, offset, bits });
        inits.len() as u32
    } else {
        u32::MAX
    };
    if fields.owners.is_empty() {
        fields.owners.resize(limit, 0);
    }
    for byte in &mut fields.owners[offset..end] {
        *byte = if *byte == 0 { owner } else { u32::MAX };
    }
    Some(())
}

impl Read {
    fn value(&self, fields: &Fields, inits: &[Init], dom: &DomTree) -> Option<u128> {
        if fields.rejected {
            return None;
        }
        let bytes = fields.owners.get(self.offset..self.offset.checked_add(self.size)?)?;
        let owner = bytes[0];
        if owner == 0 || owner == u32::MAX || bytes.iter().any(|&b| b != owner) {
            return None;
        }
        let init = &inits[owner as usize - 1];
        if !init.at.precedes(self.at, dom) {
            return None;
        }
        let shift = (self.offset - init.offset) * 8;
        Some((init.bits >> shift) & ((1u128 << (self.size * 8)) - 1))
    }
}

// Mark blocks reachable by at least one edge from an end. A return to the
// end's own block also invalidates loads earlier in that block on the next trip.
fn mark_after_end(
    func: &Function,
    slot: usize,
    bb: BlockId,
    reached: &mut FxHashSet<(usize, BlockId)>,
    budget: &mut usize,
) -> bool {
    let mut work = vec![bb];
    while let Some(block) = work.pop() {
        let last = func.blocks[block.index()].last_inst;
        if last.is_invalid() {
            continue;
        }
        func.for_each_terminator_succ(&func.insts[last.index()], |to| {
            *budget = budget.saturating_sub(1);
            if *budget != 0 && reached.insert((slot, to)) {
                work.push(to);
            }
        });
        if *budget == 0 {
            return false;
        }
    }
    true
}

fn forward_const_scalar_fields(
    func: &mut Function,
    module: Option<&Module>,
    dom: &DomTree,
) -> bool {
    let mut slots: Vec<_> = (0..func.slots.len()).map(|_| Fields::default()).collect();
    let ptrs = trace(func, module, dom, &mut slots);
    if ptrs.is_empty() {
        return false;
    }
    // Without a module, conservatively cover the widest supported pointer store.
    let ptr_bytes = module.map_or(8, |m| m.target.pointer_bytes() as u32);
    let mut inits = Vec::new();
    let mut reads = Vec::new();
    let mut after_end = FxHashSet::default();
    // Limit total graph work across slots. Reject the slot on exhaustion.
    let mut budget = func.blocks.len().saturating_mul(8).max(256);
    for (i, block) in func.blocks.iter().enumerate() {
        let bb = BlockId::from_usize(i);
        for (pos, iid) in func.block_insts(bb).enumerate() {
            let inst = &func.insts[iid.index()];
            let ops = func.inst_raw_operands(inst);
            let at = Point { bb, pos };
            if inst.op == Opcode::LifetimeEnd {
                let slot = ops[0] as usize;
                let fields = &mut slots[slot];
                fields.ended_in = Some(bb);
                if !fields.rejected
                    && func.insts[block.last_inst.index()].op != Opcode::Return
                    && !mark_after_end(func, slot, bb, &mut after_end, &mut budget)
                {
                    fields.rejected = true;
                }
                continue;
            }
            let mut arg = 0;
            for_each_inst_value_use(func, inst, |v| {
                let idx = arg;
                arg += 1;
                let Some(&addr) = ptrs.get(&v) else { return };
                let fields = &mut slots[addr.slot];
                if fields.rejected {
                    return;
                }
                let plain = !inst.flags.contains(InstFlags::VOLATILE);
                match inst.op {
                    Opcode::PtrOffset if idx == 0 => return,
                    Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => return,
                    Opcode::ICmp => return,
                    _ => {}
                }
                if fields.ended_in == Some(bb)
                    || fields.start.is_some_and(|start| !start.precedes(at, dom))
                {
                    fields.rejected = true;
                    return;
                }
                match inst.op {
                    Opcode::Load if plain => {
                        // Dynamic reads are harmless, but only fold fixed, whole-byte integers.
                        if let Some(offset) = addr.offset.and_then(|off| usize::try_from(off).ok())
                            && let Some(ty) = func.value_type(inst.result)
                            && let Some(size) = ty.byte_size(ptr_bytes)
                            && word_int_ty(size) == Some(ty)
                        {
                            reads.push(Read {
                                at,
                                iid,
                                slot: addr.slot,
                                offset,
                                size: size as usize,
                                ty,
                            });
                        }
                    }
                    Opcode::Store if plain && idx == 0 => {
                        let val = ValueId::new(ops[1]);
                        if record_store(func, fields, &mut inits, addr, at, val, ptr_bytes)
                            .is_none()
                        {
                            fields.rejected = true;
                        }
                    }
                    Opcode::Memcpy | Opcode::Memmove if plain && idx == 1 => {}
                    Opcode::Call | Opcode::Invoke
                        if idx < readonly_buffers(func, module, inst).unwrap_or(0) => {}
                    // Includes atomic operations, ptrtoint, and storing the pointer as data.
                    _ => fields.rejected = true,
                }
            });
        }
    }

    let mut replacements = FxHashMap::default();
    let mut dead = Vec::new();
    for read in reads {
        if !after_end.contains(&(read.slot, read.at.bb))
            && let Some(bits) = read.value(&slots[read.slot], &inits, dom)
        {
            let old = func.insts[read.iid.index()].result;
            let new = insert_const_int_before(func, read.iid, read.ty, bits);
            replacements.insert(old, new);
            dead.push(read.iid);
        }
    }
    if dead.is_empty() {
        return false;
    }
    batch_replace_uses(func, &replacements);
    batch_unlink_insts_clean(func, &dead);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::{CfgSimplifyPass, InstCombinePass, SccpPass};
    use crate::pipeline::OptPipeline;
    use wz_ir::{CallingConv, ModuleBuilder, Signature, TargetSpec};
    use wz_target::OptLevel;

    fn live(f: &Function) -> impl Iterator<Item = &Inst> {
        (0..f.blocks.len())
            .flat_map(move |i| f.block_insts(BlockId::from_usize(i)))
            .map(move |iid| &f.insts[iid.index()])
    }

    #[test]
    fn char_searcher_promotes_cursor_after_cleanup() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let cmp = mb.declare_extern(
            "memcmp",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::C,
            ),
        );
        let fid = mb.declare_function(
            "search",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let hay = fb.param(0);
        let limit = fb.param(1);
        let entry = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        let slot = fb.create_slot(72, 8);
        fb.switch_to_block(entry);
        fb.lifetime_start(slot);
        let base = fb.addr_of_slot(slot);
        let c32 = fb.const_int(TypeId::I64, 32);
        let c48 = fb.const_int(TypeId::I64, 48);
        let c56 = fb.const_int(TypeId::I64, 56);
        let cursor = fb.ptr_offset(base, c32);
        let needle = fb.ptr_offset(base, c48);
        let len_ptr = fb.ptr_offset(base, c56);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let dash = fb.const_int(TypeId::I32, 45);
        let one8 = fb.const_int(TypeId::I8, 1);
        fb.store(cursor, zero, 8);
        fb.store(needle, dash, 4);
        fb.store(len_ptr, one8, 1);
        fb.jump(body);

        fb.switch_to_block(body);
        let cur = fb.load(cursor, TypeId::I64, 8);
        let len = fb.load(len_ptr, TypeId::I8, 1);
        let last = fb.sub(len, one8);
        let index = fb.cast(Opcode::ZExt, last, TypeId::I64);
        let p = fb.ptr_offset(needle, index);
        let byte = fb.load(p, TypeId::I8, 1);
        let n = fb.cast(Opcode::ZExt, len, TypeId::I64);
        let order = fb
            .call(cmp, &[needle, hay, n], TypeId::I32, None, None)
            .unwrap();
        let z = fb.const_zero(TypeId::I32);
        let equal = fb.icmp(ICmpPred::Eq, order, z);
        let next = fb.add(cur, one);
        fb.store(cursor, next, 8);
        let more = fb.icmp(ICmpPred::Ult, next, limit);
        let again = fb.binop(Opcode::And, InstFlags::NONE, equal, more);
        fb.branch(again, body, exit);

        fb.switch_to_block(exit);
        let wide = fb.cast(Opcode::ZExt, byte, TypeId::I64);
        let result = fb.add(next, wide);
        fb.lifetime_end(slot);
        fb.ret(&[result]);
        fb.finish();
        let mut m = mb.finish();
        wz_ir::verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut first = OptPipeline::empty(cfg.clone());
        first.add_function_pass(SroaMem2RegPass);
        first.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let sub = live(f).find(|i| i.op == Opcode::Sub).unwrap();
        let folded = ValueId::new(f.inst_raw_operands(sub)[0]);
        assert_eq!(const_int_of(f, folded), Some((1, 8)));

        let mut cleanup = OptPipeline::empty(cfg);
        cleanup.add_function_pass(InstCombinePass);
        cleanup.add_function_pass(SccpPass);
        cleanup.add_function_pass(CfgSimplifyPass);
        cleanup.add_function_pass(SroaMem2RegPass);
        cleanup.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        assert!(live(f).any(|i| {
            i.op == Opcode::Phi && f.value_type(i.result) == Some(TypeId::I64)
        }));
        assert!(live(f).any(|i| {
            i.op == Opcode::ZExt
                && const_int_of(f, ValueId::new(f.inst_raw_operands(i)[0])) == Some((45, 8))
        }));
        for inst in live(f) {
            assert!(!matches!(inst.op, Opcode::Call | Opcode::Store));
            if inst.op == Opcode::Load {
                assert_eq!(ValueId::new(f.inst_raw_operands(inst)[0]), hay);
            }
        }
    }

    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum Case {
        Clean,
        Overlap,
        Escape,
        Volatile,
        LoopStart,
        End,
        DynamicStore,
        LateStore,
        ReturnedAlias,
    }

    #[test]
    fn subload_requires_a_unique_dominating_writer_and_safe_uses() {
        use Case::*;
        for case in [
            Clean, Overlap, Escape, Volatile, LoopStart, End,
            DynamicStore, LateStore, ReturnedAlias,
        ] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let escape = mb.declare_extern(
                "capture",
                Signature::new(vec![TypeId::PTR], vec![TypeId::I32], CallingConv::C),
            );
            let find = mb.declare_extern(
                "memchr",
                Signature::new(
                    vec![TypeId::PTR, TypeId::I32, TypeId::I64],
                    vec![TypeId::PTR],
                    CallingConv::C,
                ),
            );
            let fid = mb.declare_function(
                "read",
                vec![TypeId::I8, TypeId::I64, TypeId::I1],
                vec![TypeId::I8],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let val = fb.param(0);
            let idx = fb.param(1);
            let again = fb.param(2);
            let slot = fb.create_slot(72, 8);
            let entry = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let base = fb.addr_of_slot(slot);
            let word = fb.const_int(TypeId::I32, 0x1234_2dff);
            let one = fb.const_int(TypeId::I64, 1);
            let p = fb.ptr_offset(base, one);
            if case == End {
                fb.store(base, word, 4);
                fb.lifetime_end(slot);
            }
            fb.jump(body);
            fb.switch_to_block(body);
            if case == LoopStart {
                fb.lifetime_start(slot);
            }
            if !matches!(case, LateStore | End) {
                fb.store(base, word, 4);
            }
            match case {
                Overlap => {
                    fb.store(p, val, 1);
                }
                Escape => {
                    fb.call(escape, &[p], TypeId::I32, None, None).unwrap();
                }
                DynamicStore => {
                    let q = fb.ptr_offset(base, idx);
                    fb.store(q, val, 1);
                }
                ReturnedAlias => {
                    let c = fb.const_int(TypeId::I32, 45);
                    let q = fb
                        .call(find, &[p, c, one], TypeId::PTR, None, None)
                        .unwrap();
                    fb.store(q, val, 1);
                }
                _ => {}
            }
            let flags = if case == Volatile {
                InstFlags::VOLATILE
            } else {
                InstFlags::NONE
            };
            let byte = fb.load_with_flags(p, TypeId::I8, 1, flags);
            if case == LateStore {
                fb.store(base, word, 4);
            }
            if case == LoopStart {
                fb.branch(again, body, exit);
            } else {
                fb.jump(exit);
            }
            fb.switch_to_block(exit);
            fb.ret(&[byte]);
            fb.finish();
            let m = mb.finish();
            let mut f = m.defined_func(fid).unwrap().clone();
            let mut analyses = FunctionAnalysisCache::default();
            let dom = analyses.dom_tree(&f);
            let changed = forward_const_scalar_fields(&mut f, Some(&m), dom);
            assert_eq!(changed, case == Clean, "{case:?}");
            let ret = live(&f).find(|i| i.op == Opcode::Return).unwrap();
            let result = ValueId::new(f.inst_raw_operands(ret)[0]);
            if case == Clean {
                assert_eq!(const_int_of(&f, result), Some((45, 8)));
            } else {
                assert_eq!(result, byte, "{case:?}");
            }
        }
    }
}
