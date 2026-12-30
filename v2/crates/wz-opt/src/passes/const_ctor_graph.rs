//! Graph staging for sret constructors. Included as a child of const_ctor_fold.
//! The plan owns its symbol closure so cached plans outlive the evaluation module.

use std::cell::RefCell;
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};
use wz_ir::{
    AllocId, AllocOrigin, BlockId, CallData, CallTarget, ConstData,
    DataId, DataObject, DataReloc, DataRelocKind, DataSection, ExternAction, FuncEntry,
    FuncId, Function, FunctionBuilder as Builder, GlobalRef, ICmpPred, Inst, InstFlags,
    InstId, InterpConfig, InterpError, InterpStatus, InterpValue as V, Interpreter,
    Linkage, Module, Opcode, ParamAttrs, Pointer, ShadowMemory, Signature,
    TypeId as T, ValueFlags, ValueId as Id,
};
use wz_target::{Arch, CallingConv};
use crate::passes::util::{const_int_of, for_each_inst_value_use, rename_phi_pred, resolve_rodata_ptr, sign_extend_bits};
use super::{FuncAppendRaw, find_rust_alloc, find_rust_dealloc, register_ctor_externs, slot_const_off};

const MAX_GRAPH_STEP_FUEL: u64 = 25_000_000;
const MAX_GRAPH_CALL_DEPTH: usize = 64;
const MAX_GRAPH_TOTAL_EVAL_ALLOCS: usize = 16_384;
const MAX_GRAPH_LIVE_ALLOCS: usize = 1_024;
const MAX_GRAPH_SINGLE_ALLOC: usize = 1_048_576;
const MAX_GRAPH_TOTAL_BYTES: usize = 1_048_576;
const MAX_GRAPH_RELOCS: usize = 16_384;
const MAX_GRAPH_SRET_BYTES: usize = 256;
const MAX_RAND_TOKENS: usize = 8;
const ROOT: u32 = u32::MAX;
const HELPER: &str = "__wz_ctor_materialize";
const RANDOM: &str = "__wz_eval_random";
const WATCH: &str = "__wz_eval_watch";
const STOP: &str = "__wz_eval_stop";
const UTF8_CHECK: &str = "__wz_eval_utf8_check";

fn immutable(d: &DataObject) -> bool {
    !d.writable && d.section == DataSection::Rodata && d.align.is_power_of_two()
        && !matches!(d.linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
enum GraphArgSpec {
    Int(u128, T),
    Ptr(usize, usize),
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct Input {
    bytes: Vec<u8>,
    align: u32,
    links: Vec<(usize, usize, usize)>,
    is_rodata: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(super) struct GraphArgsBundle {
    args: Vec<GraphArgSpec>,
    inputs: Vec<Input>,
}

impl GraphArgsBundle {
    pub(super) fn has_ptr_arg(&self) -> bool {
        self.args.iter().any(|a| matches!(a, GraphArgSpec::Ptr(..)))
    }
}

// A slot copy or constant-field initialization must dominate its only consumer,
// with no other way to name or mutate the slot and no intervening lifetime end.
fn slot_input(m: &Module, f: &Function, v: Id, args: &[u32], pool: &mut Inputs) -> Option<usize> {
    let (slot, 0) = slot_const_off(f, v)? else { return None };
    let info = f.slots.get(slot.index())?;
    if info.scalable || info.size == 0 || info.size > 4096 { return None }
    let size = info.size as usize;
    let mut derived: Map<Id, usize> = Map::default();
    derived.insert(v, 0);
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, _) in f.blocks.iter().enumerate() {
            for iid in f.block_insts(BlockId::from_usize(bi)) {
                let i = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(i);
                if i.op == Opcode::AddrOfSlot && ops.first() == Some(&slot.raw()) && i.result != v {
                    return None;
                }
                if !i.result.is_valid() || derived.contains_key(&i.result) { continue }
                match i.op {
                    Opcode::Bitcast if !ops.is_empty() => {
                        if let Some(&off) = derived.get(&Id::new(ops[0])) {
                            derived.insert(i.result, off);
                            changed = true;
                        }
                    }
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        if let Some(&base_off) = derived.get(&Id::new(ops[0]))
                            && let Some((bits, w)) = const_int_of(f, Id::new(ops[1]))
                            && let Ok(delta) = usize::try_from(sign_extend_bits(bits, w))
                            && let Some(off) = base_off.checked_add(delta)
                            && off <= size
                        {
                            derived.insert(i.result, off);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let mut memcpy: Option<(BlockId, InstId, DataId, usize)> = None;
    let mut stores: Vec<(BlockId, InstId, usize, Id)> = Vec::new();
    let mut consumer: Option<(BlockId, InstId)> = None;
    let mut lifetimes: Vec<(BlockId, InstId)> = Vec::new();
    for (bi, _) in f.blocks.iter().enumerate() {
        let bb = BlockId::from_usize(bi);
        for iid in f.block_insts(bb) {
            let i = &f.insts[iid.index()];
            let ops = f.inst_raw_operands(i);
            if matches!(i.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && ops.first() == Some(&slot.raw())
            {
                lifetimes.push((bb, iid));
                continue;
            }
            if matches!(i.op, Opcode::PtrOffset | Opcode::Bitcast)
                && i.result.is_valid()
                && derived.contains_key(&i.result)
            {
                continue;
            }
            let mut uses = 0;
            let mut hit_v = false;
            for_each_inst_value_use(f, i, |x| {
                if derived.contains_key(&x) {
                    uses += 1;
                    if x == v { hit_v = true; }
                }
            });
            if uses == 0 { continue }
            if uses != 1 { return None }
            match i.op {
                Opcode::Memcpy | Opcode::Memmove if memcpy.is_none() && ops.first() == Some(&v.raw()) => {
                    let (n, _) = const_int_of(f, Id::new(*ops.get(2)?))?;
                    if n != u128::from(info.size) || i.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    let (d, ro_off) = resolve_rodata_ptr(f, Id::new(ops[1]))?;
                    memcpy = Some((bb, iid, d, ro_off));
                }
                Opcode::Store if !i.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                    let dst = Id::new(ops[0]);
                    let val = Id::new(ops[1]);
                    let &off = derived.get(&dst)?;
                    if derived.contains_key(&val) { return None }
                    stores.push((bb, iid, off, val));
                }
                Opcode::Call | Opcode::Invoke if consumer.is_none() && hit_v => {
                    let start = 1 + 2 * usize::from(i.op == Opcode::Invoke);
                    if ops.get(start..)? != args { return None }
                    consumer = Some((bb, iid));
                }
                _ => return None,
            }
        }
    }
    let (cbb, ciid) = consumer?;
    let mut pos: Map<InstId, usize> = Map::default();
    for (idx, iid) in f.block_insts(cbb).enumerate() {
        pos.insert(iid, idx);
    }
    let cpos = *pos.get(&ciid)?;
    let has_mid_lifetime = |first_pos: usize| {
        lifetimes.iter().any(|&(lbb, liid)| {
            lbb == cbb && pos.get(&liid).is_some_and(|&lp| lp > first_pos && lp < cpos)
        })
    };
    if let Some((mbb, miid, d, ro_off)) = memcpy {
        if !stores.is_empty() || mbb != cbb { return None }
        let mpos = *pos.get(&miid)?;
        if mpos >= cpos || has_mid_lifetime(mpos) { return None }
        return pool.add(m, d, Some((ro_off, info.align, size)));
    }
    if stores.is_empty() { return None }
    let mut ordered: Vec<(usize, usize, Id)> = Vec::with_capacity(stores.len());
    for (sbb, siid, off, val) in stores {
        if sbb != cbb { return None }
        let spos = *pos.get(&siid)?;
        if spos >= cpos { return None }
        ordered.push((spos, off, val));
    }
    ordered.sort_unstable_by_key(|&(spos, _, _)| spos);
    if has_mid_lifetime(ordered[0].0) { return None }
    let mut bytes = vec![0u8; size];
    let mut written = vec![false; size];
    let mut links = Vec::new();
    for (_, off, val) in ordered {
        if let Some((d, ro_off)) = resolve_rodata_ptr(f, val) {
            let end = off.checked_add(8)?;
            if end > size || written[off..end].iter().any(|&w| w) { return None }
            let j = pool.add(m, d, None)?;
            if ro_off > pool.bundle.inputs[j].bytes.len() { return None }
            written[off..end].fill(true);
            links.push((off, j, ro_off));
        } else if let Some((bits, w)) = const_int_of(f, val) {
            if w == 0 || !w.is_multiple_of(8) { return None }
            let sz = usize::from(w) / 8;
            let end = off.checked_add(sz)?;
            if end > size || written[off..end].iter().any(|&w| w) { return None }
            bytes[off..end].copy_from_slice(&bits.to_le_bytes()[..sz]);
            written[off..end].fill(true);
        } else if let Some(meta) = f.value_meta(val)
            && !meta.flags.contains(ValueFlags::IS_PARAM)
            && let Some(li) = f.insts.get(meta.def as usize)
            && li.op == Opcode::Load
            && !li.flags.contains(InstFlags::VOLATILE)
            && let Some(&lp) = f.inst_raw_operands(li).first()
            && let Some((d, ro_off)) = resolve_rodata_ptr(f, Id::new(lp))
        {
            let sz = f.value_type(val)?.byte_size(8)? as usize;
            let obj = m.data_object(d)?;
            let ro_end = ro_off.checked_add(sz)?;
            let dst_end = off.checked_add(sz)?;
            if !immutable(obj) || ro_end > obj.bytes.len() || dst_end > size
                || written[off..dst_end].iter().any(|&w| w)
            {
                return None;
            }
            bytes[off..dst_end].copy_from_slice(&obj.bytes[ro_off..ro_end]);
            for r in &obj.relocs {
                let p = r.offset as usize;
                if p >= ro_end || p + 8 <= ro_off { continue }
                if p < ro_off || p + 8 > ro_end || r.kind != DataRelocKind::AbsPtr { return None }
                let GlobalRef::Data(child) = r.target else { return None };
                let j = pool.add(m, child, None)?;
                let ro_add = usize::try_from(r.addend).ok()?;
                if ro_add > pool.bundle.inputs[j].bytes.len() { return None }
                links.push((off + (p - ro_off), j, ro_add));
            }
            written[off..dst_end].fill(true);
        } else {
            return None;
        }
    }
    if !written.iter().all(|&w| w) { return None }
    pool.bytes = pool.bytes.checked_add(size)?;
    pool.links = pool.links.checked_add(links.len())?;
    if pool.bytes > MAX_GRAPH_TOTAL_BYTES || pool.links > MAX_GRAPH_RELOCS { return None }
    let idx = pool.bundle.inputs.len();
    pool.bundle.inputs.push(Input { bytes, align: info.align, links, is_rodata: false });
    Some(idx)
}

#[derive(Default)]
struct Inputs {
    done: Map<DataId, usize>,
    active: Set<DataId>,
    bytes: usize,
    links: usize,
    bundle: GraphArgsBundle,
}

impl Inputs {
    fn add(&mut self, m: &Module, id: DataId, slice: Option<(usize, u32, usize)>) -> Option<usize> {
        if slice.is_none() && let Some(&i) = self.done.get(&id) { return Some(i) }
        let d = m.data_object(id)?;
        if !immutable(d) || self.active.len() >= MAX_GRAPH_CALL_DEPTH || !self.active.insert(id) {
            return None;
        }
        let (start, align, n) = slice.unwrap_or((0, d.align, d.bytes.len()));
        let end = start.checked_add(n)?;
        self.bytes = self.bytes.checked_add(n)?;
        self.links = self.links.checked_add(d.relocs.len())?;
        if self.bytes > MAX_GRAPH_TOTAL_BYTES || self.links > MAX_GRAPH_RELOCS { return None }
        let mut input = Input { bytes: d.bytes.get(start..end)?.to_vec(), align, links: vec![], is_rodata: slice.is_none() };
        for r in &d.relocs {
            let p = r.offset as usize;
            if p >= end || p + 8 <= start { continue }
            if p < start || p + 8 > end || r.kind != DataRelocKind::AbsPtr { return None }
            let GlobalRef::Data(child) = r.target else { return None };
            let j = self.add(m, child, None)?;
            let off = usize::try_from(r.addend).ok()?;
            if off > self.bundle.inputs[j].bytes.len() { return None }
            input.links.push((p - start, j, off));
        }
        self.active.remove(&id);
        let i = self.bundle.inputs.len();
        self.bundle.inputs.push(input);
        if slice.is_none() { self.done.insert(id, i); }
        Some(i)
    }
}

/// Pass the operands after the sret pointer, excluding Invoke destinations.
pub(super) fn extract_graph_args_bundle(m: &Module, f: &Function, args: &[u32]) -> Option<GraphArgsBundle> {
    let mut pool = Inputs::default();
    for &raw in args {
        let v = Id::new(raw);
        let ty = f.value_type(v)?;
        let arg = if ty == T::PTR {
            if let Some((d, off)) = resolve_rodata_ptr(f, v) {
                let j = pool.add(m, d, None)?;
                if off > pool.bundle.inputs[j].bytes.len() { return None }
                GraphArgSpec::Ptr(j, off)
            } else {
                GraphArgSpec::Ptr(slot_input(m, f, v, args, &mut pool)?, 0)
            }
        } else {
            ty.int_bits()?;
            GraphArgSpec::Int(const_int_of(f, v)?.0, ty)
        };
        pool.bundle.args.push(arg);
    }
    Some(pool.bundle)
}

#[derive(Clone, Copy)]
struct Heap {
    id: AllocId,
    size: usize,
    align: u32,
    live: bool,
}

#[derive(Default)]
struct Ledger {
    second: bool,
    watch_enabled: bool,
    need_watch: bool,
    fail_tag: &'static str,
    heap: Vec<Heap>,
    bytes: usize,
    leaves: Map<u64, (String, Signature)>,
    tokens: Vec<(String, Signature)>,
    // An overapproximation. Overwriting a key never makes a read safer.
    tagged: Map<AllocId, Set<i64>>,
    #[cfg(test)]
    freed: Vec<AllocId>,
}

thread_local! {
    static LOG: RefCell<Ledger> = RefCell::new(Ledger::default());
}

type Host = Result<ExternAction, InterpError>;
fn invalid() -> InterpError { InterpError::NullOrInvalidPtr }

fn pointer(v: &V) -> Result<Pointer, InterpError> {
    if let V::Ptr(p) = v { Ok(*p) } else { Err(invalid()) }
}

fn number(v: &V) -> Result<u64, InterpError> { v.as_u64().ok_or_else(invalid) }

fn allocate(mem: &mut ShadowMemory, size: usize, align: u32) -> Result<Pointer, InterpError> {
    LOG.with_borrow_mut(|l| {
        if size == 0 || size > MAX_GRAPH_SINGLE_ALLOC || !align.is_power_of_two()
            || align > 4096 || l.heap.len() >= MAX_GRAPH_TOTAL_EVAL_ALLOCS
            || l.bytes + size > MAX_GRAPH_TOTAL_BYTES {
            return Err(InterpError::OutOfFuel);
        }
        if l.second {
            let pad = 4096 + l.heap.len() % 64;
            mem.alloc_external(&vec![0; pad], 8, false);
        }
        let p = mem.alloc_external(&vec![0; size], align, true);
        l.heap.push(Heap { id: p.alloc.ok_or_else(invalid)?, size, align, live: true });
        l.bytes += size;
        Ok(p)
    })
}

fn alloc(mem: &mut ShadowMemory, a: &[V]) -> Host {
    let [n, al] = a else { return Err(invalid()) };
    let p = allocate(mem, number(n)? as usize, number(al)?.try_into().map_err(|_| invalid())?)?;
    Ok(ExternAction::Return(vec![V::Ptr(p)]))
}

fn retire(a: &[V]) -> Result<Heap, InterpError> {
    let [v, n, al] = a else { return Err(invalid()) };
    let p = pointer(v)?;
    LOG.with_borrow_mut(|l| {
        let h = l.heap.iter_mut().rev().find(|h| Some(h.id) == p.alloc && h.live).ok_or_else(invalid)?;
        if p.offset != 0 || number(n)? != h.size as u64 || number(al)? != u64::from(h.align) {
            return Err(invalid());
        }
        h.live = false;
        l.bytes -= h.size;
        #[cfg(test)]
        l.freed.push(h.id);
        Ok(*h)
    })
}

fn dealloc(mem: &mut ShadowMemory, a: &[V]) -> Host {
    mem.mark_alloc_dead(retire(a)?.id);
    Ok(ExternAction::Return(vec![]))
}

fn realloc(mem: &mut ShadowMemory, a: &[V]) -> Host {
    let Some((n, old)) = a.split_last() else { return Err(invalid()) };
    let h = retire(old)?;
    let size = number(n)? as usize;
    let p = allocate(mem, size, h.align)?;
    let id = p.alloc.ok_or_else(invalid)?;
    let len = size.min(h.size);
    mem.copy_alloc_with_provenance(id, h.id, len)?;
    LOG.with_borrow_mut(|l| {
        if let Some(words) = l.tagged.remove(&h.id) { l.tagged.insert(id, words); }
    });
    mem.mark_alloc_dead(h.id);
    Ok(ExternAction::Return(vec![V::Ptr(p)]))
}

// Each run, token and lane gets a different word. Neither image is a pointer.
fn sentinel(second: bool, t: usize, lane: usize) -> u64 {
    let n = 1 + 16 * usize::from(second) + t * 2 + lane;
    ((n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23)) | (1u64 << 63)
}

fn random(_: &mut ShadowMemory, a: &[V]) -> Host {
    let [id] = a else { return Err(invalid()) };
    LOG.with_borrow_mut(|l| {
        if !l.watch_enabled {
            l.need_watch = true;
            return Err(invalid());
        }
        let t = l.tokens.len();
        if t >= MAX_RAND_TOKENS { return Err(InterpError::OutOfFuel) }
        let leaf = l.leaves.get(&number(id)?).ok_or_else(invalid)?.clone();
        l.tokens.push(leaf);
        let lane = |k| u128::from(sentinel(l.second, t, k));
        Ok(ExternAction::Return(vec![V::int(lane(0) | lane(1) << 64, 128)]))
    })
}

// The two samples alone cannot disprove a branch on an unobserved key bit.
// Track key words through bulk copies and permit only store-only scalar reads.
// Any partial copy, arithmetic, comparison or unknown consumer bails out.
fn watch(_mem: &mut ShadowMemory, a: &[V]) -> Host {
    LOG.with_borrow_mut(|l| {
        if !l.tokens.is_empty() {
            match a {
                [V::Int { bits, width }] => {
                    for k in 0..usize::from(*width) / 64 {
                        let w = (*bits >> (k * 64)) as u64;
                        if (0..2 * l.tokens.len()).any(|j| sentinel(l.second, j / 2, j % 2) == w) {
                            l.fail_tag = "watch_int1";
                            return Err(invalid());
                        }
                    }
                }
                [V::Vec { bytes, width, .. }, V::Ptr(dst)] => {
                    for k in 0..(width.bytes() as usize) / 8 {
                        let w = u64::from_le_bytes(bytes[k * 8..(k + 1) * 8].try_into().unwrap());
                        if (0..2 * l.tokens.len()).any(|j| sentinel(l.second, j / 2, j % 2) == w) {
                            let id = dst.alloc.ok_or_else(|| { l.fail_tag = "watch_v_dst"; invalid() })?;
                            l.tagged.entry(id).or_default().insert(dst.offset.checked_add(8 * k as i64).ok_or_else(invalid)?);
                        }
                    }
                }
                [V::Int { bits, width }, V::Ptr(dst)] => {
                    for k in 0..usize::from(*width) / 64 {
                        let w = (*bits >> (k * 64)) as u64;
                        if (0..2 * l.tokens.len()).any(|j| sentinel(l.second, j / 2, j % 2) == w) {
                            let id = dst.alloc.ok_or_else(|| { l.fail_tag = "watch_i_dst"; invalid() })?;
                            l.tagged.entry(id).or_default().insert(dst.offset.checked_add(8 * k as i64).ok_or_else(invalid)?);
                        }
                    }
                }
                [V::Ptr(val), V::Ptr(dst)] => {
                    if val.alloc.is_none() {
                        let w = val.offset as u64;
                        if (0..2 * l.tokens.len()).any(|j| sentinel(l.second, j / 2, j % 2) == w) {
                            let id = dst.alloc.ok_or_else(|| { l.fail_tag = "watch_p_dst"; invalid() })?;
                            l.tagged.entry(id).or_default().insert(dst.offset);
                        }
                    }
                }
                [V::Ptr(src), n, rest @ ..] => {
                    let len = i64::try_from(number(n)?).map_err(|_| { l.fail_tag = "watch_len"; invalid() })?;
                    let end = src.offset.checked_add(len).ok_or_else(|| { l.fail_tag = "watch_end"; invalid() })?;
                    if let Some(words) = src.alloc.and_then(|id| l.tagged.get(&id)) {
                        let mut add = vec![];
                        for &off in words {
                            if off >= end || off.saturating_add(8) <= src.offset { continue }
                            if off < src.offset || off.saturating_add(8) > end {
                                l.fail_tag = "watch_partial";
                                return Err(invalid());
                            }
                            match rest {
                                [V::Ptr(dst)] => add.push((dst.alloc.ok_or_else(|| { l.fail_tag = "watch_mc_dst"; invalid() })?,
                                    dst.offset.checked_add(off - src.offset).ok_or_else(invalid)?)),
                                [V::Int { .. }] if (off - src.offset) % 8 == 0 => {}
                                _ => {
                                    l.fail_tag = "watch_read";
                                    return Err(invalid());
                                }
                            }
                        }
                        for (id, off) in add { l.tagged.entry(id).or_default().insert(off); }
                    }
                }
                _ => {
                    l.fail_tag = "watch_arity";
                    return Err(invalid());
                }
            }
        }
        Ok(ExternAction::Return(vec![]))
    })
}

fn rand_sigs() -> Vec<Signature> {
    let mut sigs = vec![];
    for cc in [CallingConv::Rust, CallingConv::C] {
        let s = Signature::new(vec![T::PTR], vec![], cc);
        sigs.push(s.clone().with_param_attrs(vec![ParamAttrs::SRET]));
        sigs.push(s);
        sigs.push(Signature::new(vec![], vec![T::I128], cc));
        sigs.push(Signature::new(vec![], vec![T::I64, T::I64], cc));
    }
    sigs
}

fn start(f: &mut Function) -> Builder<'_> {
    let mut b = Builder::new(f);
    let bb = b.create_block();
    b.switch_to_block(bb);
    b
}

fn ci(b: &mut Builder<'_>, n: u64) -> Id { b.const_int(T::I64, u128::from(n)) }

// Keep the original FuncId for direct calls, vtables and function addresses.
// The extra dispatch entry now owns the original external declaration.
fn wrap<'a>(m: &'a mut Module, e: &wz_ir::ExternFunc) -> (FuncId, Builder<'a>) {
    let copy = m.define_function(format!("__wz_eval_{}", e.id.raw()), e.sig.clone(), None);
    let FuncEntry::Extern(idx) = m.func_index[e.id.index()] else { unreachable!() };
    m.func_index.swap(copy.index(), e.id.index());
    m.extern_funcs[idx as usize].id = copy;
    let f = m.defined_func_mut(e.id).unwrap();
    f.id = e.id;
    (copy, start(f))
}

fn prepare(m: &mut Module, watch_keys: bool) -> Option<Map<u64, (String, Signature)>> {
    if [RANDOM, WATCH, STOP, UTF8_CHECK].iter().any(|n| m.find_func_by_name(n).is_some()) { return None }
    let exts = m.extern_funcs.clone();
    let rust_alloc = find_rust_alloc(m);
    let rand = m.declare_extern_func(RANDOM, Signature::new(vec![T::I64], vec![T::I128], CallingConv::C));
    let mut variadic = Signature::new(vec![], vec![], CallingConv::C);
    variadic.variadic = true;
    let watch_id = m.declare_extern_func(WATCH, variadic);
    let stop = m.declare_extern_func(STOP, Signature::new(vec![], vec![], CallingConv::C));
    let utf8_check = m.declare_extern_func(UTF8_CHECK, Signature::new(vec![T::PTR, T::I64], vec![T::I128], CallingConv::C));
    let mut leaves = Map::default();
    let mut direct = Set::default();
    let mut hmk_key: Option<u64> = None;
    let mut slow_inits = Set::default();
    for e in exts {
        let name = e.name.trim_start_matches('_');
        let sig = &e.sig;
        if sig.variadic { continue }
        if name.contains("11RandomState3new") || name == "RandomState::new" || name.contains("19hashmap_random_keys") {
            if !rand_sigs().contains(sig) { continue }
            let (_, mut b) = wrap(m, &e);
            let key = ci(&mut b, u64::from(e.id.raw()));
            let x = b.call(rand, &[key], T::I128, None, None)?;
            match sig.returns.as_slice() {
                [] => {
                    b.store(b.param(0), x, 1);
                    b.ret(&[]);
                }
                [T::I128] => { b.ret(&[x]); }
                _ => {
                    let lo = b.cast(Opcode::Trunc, x, T::I64);
                    let shift = b.const_int(T::I128, 64);
                    let hi = b.binop(Opcode::LShr, InstFlags::NONE, x, shift);
                    let hi = b.cast(Opcode::Trunc, hi, T::I64);
                    b.ret(&[lo, hi]);
                }
            }
            b.finish();
            if !sig.returns.is_empty() { direct.insert(e.id); }
            if name.contains("19hashmap_random_keys") { hmk_key = Some(u64::from(e.id.raw())); }
            leaves.insert(u64::from(e.id.raw()), (e.name, e.sig));
        } else if name.contains("6String")
            && name.ends_with("5Clone5clone")
            && sig.sret_index() == Some(0)
            && sig.params == [T::PTR, T::PTR]
            && sig.returns.is_empty()
            && let Some(alloc_id) = rust_alloc
        {
            let (_, mut b) = wrap(m, &e);
            let (sret, src) = (b.param(0), b.param(1));
            let len_p = at(&mut b, src, 16);
            let len = b.load(len_p, T::I64, 8);
            let zero = ci(&mut b, 0);
            let is_empty = b.icmp(ICmpPred::Eq, len, zero);
            let [empty_bb, alloc_bb, copy_bb, oom_bb, done_bb] = std::array::from_fn(|_| b.create_block());
            b.branch(is_empty, empty_bb, alloc_bb);
            b.switch_to_block(empty_bb);
            let one = ci(&mut b, 1);
            let dangling = b.cast(Opcode::IntToPtr, one, T::PTR);
            b.jump(done_bb);
            b.switch_to_block(alloc_bb);
            let ptr_p = at(&mut b, src, 8);
            let src_ptr = b.load(ptr_p, T::PTR, 8);
            let al = ci(&mut b, 1);
            let buf = b.call(alloc_id, &[len, al], T::PTR, None, None)?;
            let null = b.const_zero(T::PTR);
            let ok = b.icmp(ICmpPred::Ne, buf, null);
            b.branch(ok, copy_bb, oom_bb);
            b.switch_to_block(oom_bb);
            b.call(stop, &[], T::VOID, None, None);
            b.unreachable();
            b.switch_to_block(copy_bb);
            b.memcpy(buf, src_ptr, len, 1, false);
            b.jump(done_bb);
            b.switch_to_block(done_bb);
            let (_, out_ptr) = b.phi(T::PTR, &[(empty_bb, dangling), (copy_bb, buf)]);
            b.store(sret, len, 8);
            let s8 = at(&mut b, sret, 8);
            b.store(s8, out_ptr, 8);
            let s16 = at(&mut b, sret, 16);
            b.store(s16, len, 8);
            b.ret(&[]);
            b.finish();
        } else if name.ends_with("4core3str8converts9from_utf8")
            && sig.sret_index() == Some(0)
            && sig.params == [T::PTR, T::PTR, T::I64]
            && sig.returns.is_empty()
        {
            let (_, mut b) = wrap(m, &e);
            let (sret, ptr, len) = (b.param(0), b.param(1), b.param(2));
            let res = b.call(utf8_check, &[ptr, len], T::I128, None, None)?;
            let sh64 = b.const_int(T::I128, 64);
            let hi128 = b.binop(Opcode::LShr, InstFlags::NONE, res, sh64);
            let hi = b.cast(Opcode::Trunc, hi128, T::I64);
            let lo = b.cast(Opcode::Trunc, res, T::I64);
            let z64 = ci(&mut b, 0);
            let is_ok = b.icmp(ICmpPred::Eq, hi, z64);
            let [ok_bb, err_bb] = std::array::from_fn(|_| b.create_block());
            b.branch(is_ok, ok_bb, err_bb);
            b.switch_to_block(ok_bb);
            b.store(sret, z64, 8);
            let s8 = at(&mut b, sret, 8);
            b.store(s8, ptr, 8);
            let s16 = at(&mut b, sret, 16);
            b.store(s16, len, 8);
            b.ret(&[]);
            b.switch_to_block(err_bb);
            let one = ci(&mut b, 1);
            b.store(sret, one, 8);
            let e8 = at(&mut b, sret, 8);
            b.store(e8, lo, 8);
            let c8 = ci(&mut b, 8);
            let c16 = ci(&mut b, 16);
            let has_el_64 = b.binop(Opcode::LShr, InstFlags::NONE, hi, c8);
            let has_el = b.cast(Opcode::Trunc, has_el_64, T::I8);
            let el_64 = b.binop(Opcode::LShr, InstFlags::NONE, hi, c16);
            let el = b.cast(Opcode::Trunc, el_64, T::I8);
            let e16 = at(&mut b, sret, 16);
            b.store(e16, has_el, 1);
            let e17 = at(&mut b, sret, 17);
            b.store(e17, el, 1);
            b.ret(&[]);
            b.finish();
        } else if matches!(name, "memcpy" | "memmove" | "memset")
            && matches!(sig.params.as_slice(), [T::PTR, T::PTR | T::I32 | T::I8, T::I64])
            && (sig.params[1] == T::PTR) == (name != "memset")
            && matches!(sig.returns.as_slice(), [] | [T::PTR]) {
            let (_, mut b) = wrap(m, &e);
            let (d, v, n) = (b.param(0), b.param(1), b.param(2));
            match name {
                "memcpy" => { b.memcpy(d, v, n, 1, false); }
                "memmove" => { b.memmove(d, v, n, 1, false); }
                _ => {
                    let byte = if sig.params[1] == T::I8 { v } else { b.cast(Opcode::Trunc, v, T::I8) };
                    b.memset(d, byte, n, 1, false);
                }
            }
            b.ret(&[d][..sig.returns.len()]);
            b.finish();
        } else if sig.params.len() == 3 && (matches!(name, "memchr" | "memrchr" | "memcmp" | "bcmp")
            || name.contains("memchr_aligned") || name.contains("memrchr_aligned")) {
            let (orig, mut b) = wrap(m, &e);
            let args = b.params().to_vec();
            for j in 0..2 {
                if sig.params[j] == T::PTR {
                    b.call(watch_id, &[args[j], args[2]], T::VOID, Some(0), None);
                }
            }
            let res = b.call(orig, &args, sig.call_result_type()?, None, None)?;
            if sig.returns.len() == 2 {
                let a = b.extract_result(res, 0);
                let c = b.extract_result(res, 1);
                b.ret(&[a, c]);
            } else { b.ret(&[res]); }
            b.finish();
        }
    }
    // Wrap inlined `RandomState::new::KEYS` TLS `get_or_init_slow` helpers and defined/extern
    // `RandomState::new` / `LocalKey::with::<RandomState::new>` wrappers (mapped to `hashmap_random_keys`).
    if let Some(hk) = hmk_key {
        let is_rs_wrapper = |name: &str, sig: &Signature| -> bool {
            let n = name.trim_start_matches('_');
            let is_name = n == "RandomState::new"
                || n.ends_with("11RandomState3new")
                || (n.contains("8LocalKey") && n.contains("4withNC") && n.contains("11RandomState3new0") && !n.contains("4KEYS"));
            if !is_name || sig.variadic { return false; }
            match sig.returns.as_slice() {
                [] => sig.sret_index() == Some(0) && (1..=2).contains(&sig.params.len()),
                [T::I128] | [T::I64, T::I64] => sig.params.len() <= 2,
                _ => false,
            }
        };
        let emit_rs_body = |mut b: Builder<'_>, sig: &Signature| -> Option<()> {
            let key = ci(&mut b, hk);
            let x = b.call(rand, &[key], T::I128, None, None)?;
            match sig.returns.as_slice() {
                [] => { b.store(b.param(0), x, 1); b.ret(&[]); }
                [T::I128] => { b.ret(&[x]); }
                _ => {
                    let lo = b.cast(Opcode::Trunc, x, T::I64);
                    let shift = b.const_int(T::I128, 64);
                    let hi = b.binop(Opcode::LShr, InstFlags::NONE, x, shift);
                    let hi = b.cast(Opcode::Trunc, hi, T::I64);
                    b.ret(&[lo, hi]);
                }
            }
            b.finish();
            Some(())
        };
        let rs_defs: Vec<FuncId> = m.functions.iter()
            .filter(|f| is_rs_wrapper(&f.name, &f.sig)).map(|f| f.id).collect();
        for fid in rs_defs {
            let f = m.defined_func_mut(fid)?;
            let (name, sig, meta) = (f.name.clone(), f.sig.clone(), f.meta.clone());
            let has_ret = !sig.returns.is_empty();
            *f = Function::new(fid, name, sig.clone(), meta);
            emit_rs_body(start(f), &sig)?;
            if has_ret { direct.insert(fid); }
        }
        let rs_exts: Vec<_> = m.extern_funcs.iter()
            .filter(|e| is_rs_wrapper(&e.name, &e.sig)).cloned().collect();
        for e in rs_exts {
            let has_ret = !e.sig.returns.is_empty();
            let (_, b) = wrap(m, &e);
            emit_rs_body(b, &e.sig)?;
            if has_ret { direct.insert(e.id); }
        }
        let slow_defs: Vec<FuncId> = m.functions.iter()
            .filter(|f| f.name.contains("16get_or_init_slow") && f.name.contains("11RandomState3new4KEYS")
                && f.sig.params.as_slice() == [T::PTR, T::PTR] && f.sig.returns.as_slice() == [T::PTR])
            .map(|f| f.id).collect();
        for fid in slow_defs {
            let f = m.defined_func_mut(fid)?;
            let (name, sig, meta) = (f.name.clone(), f.sig.clone(), f.meta.clone());
            *f = Function::new(fid, name, sig, meta);
            let mut b = start(f);
            let storage = b.param(0);
            let key = ci(&mut b, hk);
            let x = b.call(rand, &[key], T::I128, None, None)?;
            b.store(storage, x, 8);
            b.ret(&[storage]);
            b.finish();
            slow_inits.insert(fid);
        }
        let slow_exts: Vec<_> = m.extern_funcs.iter()
            .filter(|e| e.name.contains("16get_or_init_slow") && e.name.contains("11RandomState3new4KEYS")
                && e.sig.params.as_slice() == [T::PTR, T::PTR] && e.sig.returns.as_slice() == [T::PTR])
            .cloned().collect();
        for e in slow_exts {
            let (_, mut b) = wrap(m, &e);
            let storage = b.param(0);
            let key = ci(&mut b, hk);
            let x = b.call(rand, &[key], T::I128, None, None)?;
            b.store(storage, x, 8);
            b.ret(&[storage]);
            b.finish();
            slow_inits.insert(e.id);
        }
    }
    // Do not let pointer reads of mutable or unsupported globals observe oracle placeholders.
    let mut keys_dids = Set::default();
    for d in &mut m.data_objects {
        if d.section == DataSection::Tls && d.name.contains("11RandomState3new4KEYS") && hmk_key.is_some() {
            d.bytes = vec![0u8; 24];
            d.relocs.clear();
            d.align = 8;
            d.writable = true;
            keys_dids.insert(d.id);
        } else if !immutable(d) {
            d.bytes.clear();
            d.relocs.clear();
            d.writable = false;
        }
    }
    for f in &mut m.functions {
        // Refine `ConstUndef` (e.g. inactive enum payload padding) to `ConstZero` during
        // evaluation; any UB-free Rust program permits choosing zero for `undef`.
        for inst in &mut f.insts {
            if inst.op == Opcode::ConstUndef {
                inst.op = Opcode::ConstZero;
            }
        }
        split_wide_copies(f);
        instrument(f, &direct, &keys_dids, &slow_inits, watch_id, stop, watch_keys && !leaves.is_empty())?;
    }
    Some(leaves)
}

// Split store-only 8/16/32/64-byte `I64`/`I128`/`Vec` loads+stores into 8-byte `PTR` copies
// (with align=1) so `ShadowMemory` preserves full pointer provenance across `widen_copies` idioms.
fn split_wide_copies(f: &mut Function) {
    let mut store_uses: Map<Id, Vec<InstId>> = Map::default();
    let mut non_store = Set::default();
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let inst = &f.insts[iid.index()];
            let ops = f.inst_raw_operands(inst);
            let is_plain_store = inst.op == Opcode::Store && !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2;
            for_each_inst_value_use(f, inst, |v| {
                if is_plain_store && ops[1] == v.raw() && ops[0] != v.raw() {
                    store_uses.entry(v).or_default().push(iid);
                } else {
                    non_store.insert(v);
                }
            });
        }
    }
    let mut cands: Vec<(InstId, Id, Id, usize)> = Vec::new();
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let inst = &f.insts[iid.index()];
            if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) || !inst.result.is_valid() {
                continue;
            }
            if non_store.contains(&inst.result) || !store_uses.contains_key(&inst.result) {
                continue;
            }
            let Some(ty) = f.value_type(inst.result) else { continue };
            if !(ty == T::I64 || ty == T::I128 || ty.is_vec()) { continue }
            let Some(n) = ty.byte_size(8).map(|x| x as usize) else { continue };
            if n < 8 || !n.is_multiple_of(8) || n > 64 { continue }
            let ops = f.inst_raw_operands(inst);
            if ops.is_empty() { continue }
            cands.push((iid, inst.result, Id::new(ops[0]), n / 8));
        }
    }
    for (ld_iid, val, src, words) in cands {
        let mut loaded = Vec::with_capacity(words);
        for j in 0..words {
            let ptr = if j == 0 {
                src
            } else {
                let off_v = push_const_i64(f, ld_iid, (j * 8) as u64);
                let p_v = f.alloc_value(f.insts.len() as u32, T::PTR, ValueFlags::NONE);
                let (ops_start, ops_len) = f.push_operands(&[src.raw(), off_v.raw()]);
                f.insert_inst_before(ld_iid, Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE,
                    aux: 0, ops_start, ops_len, result: p_v });
                p_v
            };
            let w_v = f.alloc_value(f.insts.len() as u32, T::PTR, ValueFlags::NONE);
            let (ops_start, ops_len) = f.push_operands(&[ptr.raw(), 1]);
            f.insert_inst_before(ld_iid, Inst { op: Opcode::Load, flags: InstFlags::NONE,
                aux: 0, ops_start, ops_len, result: w_v });
            loaded.push(w_v);
        }
        if let Some(stores) = store_uses.get(&val) {
            for &st_iid in stores {
                let dst = Id::new(f.inst_raw_operands(&f.insts[st_iid.index()])[0]);
                for (j, &w_v) in loaded.iter().enumerate() {
                    let ptr = if j == 0 {
                        dst
                    } else {
                        let off_v = push_const_i64(f, st_iid, (j * 8) as u64);
                        let p_v = f.alloc_value(f.insts.len() as u32, T::PTR, ValueFlags::NONE);
                        let (ops_start, ops_len) = f.push_operands(&[dst.raw(), off_v.raw()]);
                        f.insert_inst_before(st_iid, Inst { op: Opcode::PtrOffset, flags: InstFlags::NONE,
                            aux: 0, ops_start, ops_len, result: p_v });
                        p_v
                    };
                    let (ops_start, ops_len) = f.push_operands(&[ptr.raw(), w_v.raw(), 1]);
                    f.insert_inst_before(st_iid, Inst { op: Opcode::Store, flags: InstFlags::NONE,
                        aux: 0, ops_start, ops_len, result: Id::INVALID });
                }
                f.unlink_inst(st_iid);
            }
        }
        f.unlink_inst(ld_iid);
    }
}

fn insert_watch_call(f: &mut Function, id: InstId, target: FuncId, fixed_zero: bool, args: &[u32]) -> Option<()> {
    let aux = u16::try_from(f.aux_calls.len()).ok()?;
    f.aux_calls.push(CallData { target: CallTarget::Direct(target), funclet: None,
        fixed_arg_count: fixed_zero.then_some(0) });
    let (ops_start, ops_len) = f.push_operands(args);
    f.insert_inst_before(id, Inst { op: Opcode::Call, flags: InstFlags::NONE,
        aux, ops_start, ops_len, result: Id::INVALID });
    Some(())
}

fn push_const_i64(f: &mut Function, id: InstId, n: u64) -> Id {
    let cid = f.aux_consts.len() as u32;
    f.aux_consts.push(ConstData::Int(u128::from(n)));
    let v = f.alloc_value(f.insts.len() as u32, T::I64, ValueFlags::CONST);
    f.insert_inst_before(id, Inst { op: Opcode::ConstInt, flags: InstFlags::NONE,
        aux: 0, ops_start: cid, ops_len: 0, result: v });
    v
}

fn is_key_word_ty(ty: T) -> bool {
    matches!(ty, T::I64 | T::I128 | T::PTR) || (ty.is_vec() && ty.byte_size(8) == Some(16))
}

fn instrument(f: &mut Function, direct: &Set<FuncId>, keys_dids: &Set<DataId>,
    slow_inits: &Set<FuncId>, watch: FuncId, stop: FuncId, keys: bool) -> Option<()> {
    let live_ids: Vec<_> = (0..f.blocks.len()).flat_map(|i| f.block_insts(BlockId::from_usize(i))).collect();
    let mut unsafe_use = Set::default();
    let mut keys_ptrs = Set::default();
    if keys {
        // Identify pointers derived solely from `RandomState::new::KEYS` TLS cells so the dead
        // `KEYS.k0 = k0.wrapping_add(1)` writeback (which is never read because `KEYS[16]` stays 0)
        // does not falsely taint `k0` as an unsafe arithmetic use.
        let mut dead_incs = Set::default();
        if !keys_dids.is_empty() {
            for &iid in &live_ids {
                let i = &f.insts[iid.index()];
                if !i.result.is_valid() { continue }
                let ops = f.inst_raw_operands(i);
                let is_seed = match i.op {
                    Opcode::AddrOfGlobal if !i.flags.contains(InstFlags::GLOBAL_IS_FUNC) && !ops.is_empty() =>
                        keys_dids.contains(&DataId::new(ops[0])),
                    Opcode::Call | Opcode::Invoke => matches!(
                        f.aux_calls.get(i.aux as usize).map(|c| &c.target),
                        Some(CallTarget::Direct(fid)) if slow_inits.contains(fid)
                    ),
                    _ => false,
                };
                if is_seed { keys_ptrs.insert(i.result); }
            }
            let mut changed = !keys_ptrs.is_empty();
            while changed {
                changed = false;
                for &iid in &live_ids {
                    let i = &f.insts[iid.index()];
                    if !i.result.is_valid() || keys_ptrs.contains(&i.result) { continue }
                    let ops = f.inst_raw_operands(i);
                    let derived = match i.op {
                        Opcode::Bitcast | Opcode::PtrOffset if !ops.is_empty() => keys_ptrs.contains(&Id::new(ops[0])),
                        Opcode::Select if ops.len() >= 3 => keys_ptrs.contains(&Id::new(ops[1])) && keys_ptrs.contains(&Id::new(ops[2])),
                        Opcode::Phi if ops.len() >= 2 => ops.iter().skip(1).step_by(2).all(|&r| keys_ptrs.contains(&Id::new(r))),
                        _ => false,
                    };
                    if derived { keys_ptrs.insert(i.result); changed = true; }
                }
            }
            let mut only_keys_store: Map<Id, bool> = Map::default();
            for &iid in &live_ids {
                let i = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(i);
                let is_kstore = i.op == Opcode::Store && ops.len() >= 2 && keys_ptrs.contains(&Id::new(ops[0]));
                for_each_inst_value_use(f, i, |v| {
                    let ok = is_kstore && ops[1] == v.raw();
                    let e = only_keys_store.entry(v).or_insert(true);
                    *e &= ok;
                });
            }
            for &iid in &live_ids {
                let i = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(i);
                let is_add1 = i.op == Opcode::Add && ops.len() >= 2 && (
                    const_int_of(f, Id::new(ops[1])).is_some_and(|(b, _)| b == 1)
                    || const_int_of(f, Id::new(ops[0])).is_some_and(|(b, _)| b == 1)
                );
                if is_add1 && only_keys_store.get(&i.result).copied() == Some(true) {
                    dead_incs.insert(iid);
                }
            }
        }
        for &iid in &live_ids {
            let i = &f.insts[iid.index()];
            if i.op != Opcode::ExtractResult && !dead_incs.contains(&iid) {
                for_each_inst_value_use(f, i, |v| {
                    if i.op != Opcode::Store || f.inst_raw_operands(i)[1] != v.raw() {
                        unsafe_use.insert(v);
                    }
                });
            }
        }
        for &iid in &live_ids {
            let i = &f.insts[iid.index()];
            if i.op == Opcode::ExtractResult && unsafe_use.contains(&i.result) {
                unsafe_use.insert(Id::new(f.inst_raw_operands(i)[0]));
            }
        }
    }
    for id in live_ids {
        let i = f.insts[id.index()];
        let ops = f.inst_raw_operands(&i).to_vec();
        let mut target = watch;
        let args = match i.op {
            Opcode::Load | Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset
                if i.flags.contains(InstFlags::VOLATILE) => { target = stop; vec![] }
            Opcode::VecMaskedLoad | Opcode::VecMaskedStore => { target = stop; vec![] }
            Opcode::Load if keys => {
                let addr = ops[0];
                let ty = f.value_type(i.result)?;
                let n = ty.byte_size(8)?;
                let v = push_const_i64(f, id, u64::from(n));
                if is_key_word_ty(ty) && !unsafe_use.contains(&i.result) {
                    vec![addr, v.raw(), v.raw()]
                } else { vec![addr, v.raw()] }
            }
            Opcode::AtomicLoad if keys => {
                let ty = f.value_type(i.result)?;
                let v = push_const_i64(f, id, u64::from(ty.byte_size(8)?));
                vec![ops[0], v.raw()]
            }
            Opcode::Store | Opcode::AtomicStore if keys && is_key_word_ty(f.value_type(Id::new(ops[1]))?) =>
                vec![ops[1], ops[0]],
            Opcode::AtomicRmw if keys => {
                let ty = f.value_type(i.result)?;
                let v = push_const_i64(f, id, u64::from(ty.byte_size(8)?));
                if matches!(ty, T::I64 | T::I128) {
                    insert_watch_call(f, id, watch, true, &[ops[1]])?;
                }
                vec![ops[0], v.raw()]
            }
            Opcode::AtomicCmpXchg if keys => {
                let ty = f.value_type(Id::new(ops[1]))?;
                let v = push_const_i64(f, id, u64::from(ty.byte_size(8)?));
                if matches!(ty, T::I64 | T::I128) {
                    insert_watch_call(f, id, watch, true, &[ops[1]])?;
                    insert_watch_call(f, id, watch, true, &[ops[2]])?;
                }
                vec![ops[0], v.raw()]
            }
            Opcode::Memcpy | Opcode::Memmove if keys => vec![ops[1], ops[2], ops[0]],
            Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall if keys && !direct.is_empty() => {
                let dangerous = match &f.aux_calls[i.aux as usize].target {
                    CallTarget::Direct(fid) => direct.contains(fid),
                    CallTarget::Indirect(s) => matches!(s.returns.as_slice(), [T::I128] | [T::I64, T::I64]),
                };
                if !dangerous || (i.op != Opcode::TailCall && !unsafe_use.contains(&i.result)) { continue }
                target = stop;
                vec![]
            }
            _ => continue,
        };
        insert_watch_call(f, id, target, target == watch, &args)?;
    }
    Some(())
}

struct Run<'m> {
    vm: Interpreter<'m>,
    root: Heap,
    live: Vec<Heap>,
    inputs: Vec<(AllocId, usize, bool)>,
    tokens: Vec<(String, Signature)>,
}

fn ext_utf8_check(mem: &mut ShadowMemory, a: &[V]) -> Host {
    let [pv, lv] = a else { return Err(invalid()) };
    let len = number(lv)? as usize;
    if len == 0 {
        return Ok(ExternAction::Return(vec![V::int(0, 128)]));
    }
    let p = pointer(pv)?;
    let aid = p.alloc.ok_or_else(invalid)?;
    if p.offset < 0 {
        return Err(invalid());
    }
    let off = p.offset as usize;
    let end = off.checked_add(len).ok_or_else(invalid)?;
    LOG.with_borrow(|l| {
        if !l.tokens.is_empty()
            && let Some(words) = l.tagged.get(&aid)
            && words.iter().any(|&w| w < end as i64 && w.saturating_add(8) > off as i64)
        {
            return Err(invalid());
        }
        Ok(())
    })?;
    let bytes = mem.read_alloc_bytes(aid).ok_or(InterpError::UseAfterFree { alloc: aid })?;
    let slice = bytes.get(off..end).ok_or_else(invalid)?;
    let bits = match std::str::from_utf8(slice) {
        Ok(_) => 0u128,
        Err(e) => {
            let valid = u128::from(e.valid_up_to() as u64);
            let (has_el, el) = match e.error_len() {
                Some(n) => (1u128, u128::from(n as u8)),
                None => (0u128, 0u128),
            };
            let hi = 1u128 | (has_el << 8) | (el << 16);
            valid | (hi << 64)
        }
    };
    Ok(ExternAction::Return(vec![V::int(bits, 128)]))
}

fn ext_char_count_general_case(mem: &mut ShadowMemory, a: &[V]) -> Host {
    let [pv, lv] = a else { return Err(invalid()) };
    let len = number(lv)? as usize;
    if len == 0 {
        return Ok(ExternAction::Return(vec![V::i64(0)]));
    }
    let p = pointer(pv)?;
    let aid = p.alloc.ok_or_else(invalid)?;
    if p.offset < 0 {
        return Err(invalid());
    }
    let off = p.offset as usize;
    let end = off.checked_add(len).ok_or_else(invalid)?;
    LOG.with_borrow(|l| {
        if !l.tokens.is_empty()
            && let Some(words) = l.tagged.get(&aid)
            && words.iter().any(|&w| w < end as i64 && w.saturating_add(8) > off as i64)
        {
            return Err(invalid());
        }
        Ok(())
    })?;
    let bytes = mem.read_alloc_bytes(aid).ok_or(InterpError::UseAfterFree { alloc: aid })?;
    let slice = bytes.get(off..end).ok_or_else(invalid)?;
    let count = slice.iter().filter(|&&b| (b as i8) >= -64).count();
    Ok(ExternAction::Return(vec![V::i64(count as i64)]))
}

fn ext_int_minmax<const MAX: bool, const SIGNED: bool>(_: &mut ShadowMemory, a: &[V]) -> Host {
    let [x, y] = a else { return Err(invalid()) };
    let (xb, xw) = x.as_int_bits().ok_or_else(invalid)?;
    let (yb, yw) = y.as_int_bits().ok_or_else(invalid)?;
    if xw != yw || xw == 0 {
        return Err(invalid());
    }
    let pick_x = if SIGNED {
        let sx = sign_extend_bits(xb, xw);
        let sy = sign_extend_bits(yb, yw);
        if MAX { sx >= sy } else { sx <= sy }
    } else if MAX {
        xb >= yb
    } else {
        xb <= yb
    };
    Ok(ExternAction::Return(vec![V::int(if pick_x { xb } else { yb }, xw)]))
}

fn arcinner_layout(args: &[V]) -> Result<(u64, u64), InterpError> {
    let (old_align, size) = match args {
        [al_v, sz_v] => (number(al_v)?, number(sz_v)?),
        [V::Int { bits, width: 128 }] => (*bits as u64, (*bits >> 64) as u64),
        _ => return Err(invalid()),
    };
    if old_align == 0 || !old_align.is_power_of_two() || old_align > (1u64 << 63) {
        return Err(invalid());
    }
    let new_align = old_align.max(8);
    let offset = old_align.checked_add(15).ok_or_else(invalid)? & old_align.wrapping_neg();
    let unpadded = offset.checked_add(size).ok_or_else(invalid)?;
    let max_size = (1u64 << 63).wrapping_sub(new_align);
    if unpadded > max_size {
        return Err(invalid());
    }
    let padded = unpadded.checked_add(new_align - 1).ok_or_else(invalid)? & new_align.wrapping_neg();
    Ok((new_align, padded))
}

fn ext_arcinner_layout_pair(_: &mut ShadowMemory, a: &[V]) -> Host {
    let (al, sz) = arcinner_layout(a)?;
    Ok(ExternAction::Return(vec![V::i64(al as i64), V::i64(sz as i64)]))
}

fn ext_arcinner_layout_i128(_: &mut ShadowMemory, a: &[V]) -> Host {
    let (al, sz) = arcinner_layout(a)?;
    Ok(ExternAction::Return(vec![V::int(u128::from(al) | (u128::from(sz) << 64), 128)]))
}

pub(super) fn register_extra_ctor_externs(m: &Module, vm: &mut Interpreter<'_>) {
    for e in &m.extern_funcs {
        if e.name.contains("23char_count_general_case")
            && e.sig.params.as_slice() == [T::PTR, T::I64]
            && e.sig.returns.as_slice() == [T::I64]
        {
            vm.register_extern(e.name.clone(), ext_char_count_general_case);
        } else if e.name.contains("32arcinner_layout_for_value_layout")
            && matches!(e.sig.params.as_slice(), [T::I64, T::I64] | [T::I128])
        {
            match e.sig.returns.as_slice() {
                [T::I64, T::I64] => { vm.register_extern(e.name.clone(), ext_arcinner_layout_pair); }
                [T::I128] => { vm.register_extern(e.name.clone(), ext_arcinner_layout_i128); }
                _ => {}
            }
        } else if e.sig.params.len() == 2
            && e.sig.returns.len() == 1
            && e.sig.params[0] == e.sig.params[1]
            && e.sig.params[0] == e.sig.returns[0]
            && e.sig.params[0].int_bits().is_some()
        {
            let tag = e.name.split_once("11integer_max").map(|(_, r)| (true, r))
                .or_else(|| e.name.split_once("11integer_min").map(|(_, r)| (false, r)));
            if let Some((is_max, rest)) = tag {
                let signed = match rest.as_bytes().first().copied() {
                    Some(b'a' | b's' | b'l' | b'x' | b'i' | b'n') => Some(true),
                    Some(b'h' | b't' | b'm' | b'y' | b'j' | b'o') => Some(false),
                    _ => None,
                };
                match (is_max, signed) {
                    (true, Some(true)) => { vm.register_extern(e.name.clone(), ext_int_minmax::<true, true>); }
                    (true, Some(false)) => { vm.register_extern(e.name.clone(), ext_int_minmax::<true, false>); }
                    (false, Some(true)) => { vm.register_extern(e.name.clone(), ext_int_minmax::<false, true>); }
                    (false, Some(false)) => { vm.register_extern(e.name.clone(), ext_int_minmax::<false, false>); }
                    _ => {}
                }
            }
        }
    }
}

fn run<'m>(m: &'m Module, fid: FuncId, layout: (usize, u32), args: &GraphArgsBundle,
    leaves: &Map<u64, (String, Signature)>, second: bool, watch_enabled: bool) -> Result<Run<'m>, String> {
    let config = InterpConfig { step_fuel: MAX_GRAPH_STEP_FUEL, max_call_depth: MAX_GRAPH_CALL_DEPTH };
    let mut vm = Interpreter::new_with_base_addr(m, config, if second { 0x3000_0000 } else { 0x1000_0000 })
        .with_zero_init_stack_slots(true);
    register_ctor_externs(m, &mut vm);
    for e in &m.extern_funcs {
        let name = e.name.as_str();
        if name.ends_with("__rust_alloc") || name.ends_with("__rust_alloc_zeroed") {
            vm.register_extern(name, alloc);
        } else if name.ends_with("__rust_realloc") {
            vm.register_extern(name, realloc);
        } else if name.ends_with("__rust_dealloc") {
            vm.register_extern(name, dealloc);
        } else if name.trim_start_matches('_') == "strlen" {
            vm.register_extern(name, |_, _| Err(invalid()));
        }
    }
    vm.register_extern(RANDOM, random);
    vm.register_extern(WATCH, watch);
    vm.register_extern(UTF8_CHECK, ext_utf8_check);
    let mem = vm.memory_mut();
    if second { mem.alloc_external(&[0; 4096], 16, false); }
    let (size, align) = layout;
    let p = mem.alloc_external(&vec![if second { 0xa5 } else { 0 }; size], align, true);
    let root = Heap { id: p.alloc.ok_or_else(|| "root_null".to_owned())?, size, align, live: true };
    let mut buffers: Vec<Pointer> = vec![];
    let mut input_allocs: Vec<(AllocId, usize, bool)> = vec![];
    for input in &args.inputs {
        let links: Vec<_> = input.links.iter().map(|&(at, j, off)|
            (at, Pointer { offset: off as i64, ..buffers[j] })).collect();
        let bp = mem.alloc_external_with_relocs(&input.bytes, input.align, false, &links).map_err(|e| format!("reloc:{e:?}"))?;
        input_allocs.push((bp.alloc.ok_or_else(|| "inp_null".to_owned())?, input.bytes.len(), input.is_rodata));
        buffers.push(bp);
    }
    let mut vals = vec![V::Ptr(p)];
    for spec in &args.args {
        vals.push(match *spec {
            GraphArgSpec::Int(x, ty) => V::int(x, ty.int_bits().ok_or_else(|| "int_bits".to_owned())?),
            GraphArgSpec::Ptr(j, off) => V::Ptr(Pointer { offset: off as i64, ..buffers[j] }),
        });
    }
    LOG.set(Ledger { second, watch_enabled, leaves: leaves.clone(), ..Ledger::default() });
    let out = vm.run(fid, &vals);
    let log = LOG.take();
    if log.need_watch {
        return Err("need_watch".to_owned());
    }
    match out {
        Ok(res) if matches!(res.status, InterpStatus::Returned(ref v) if v.is_empty()) => {}
        Ok(res) => return Err(format!("status:{:?}", res.status)),
        Err(e) => {
            if let InterpError::OutOfBounds { alloc, .. } = &e {
                let origin = vm.memory().alloc_origin(*alloc);
                let extra = match origin {
                    Some(AllocOrigin::GlobalData(did)) => m.data_object(did).map(|d| {
                        format!(" data={} sec={:?} w={} len={}", d.name, d.section, d.writable, d.bytes.len())
                    }).unwrap_or_default(),
                    other => format!(" origin={other:?}"),
                };
                return Err(format!("interp:{e:?}{extra}"));
            }
            return Err(if log.fail_tag.is_empty() {
                format!("interp:{e:?}")
            } else {
                format!("interp:{e:?} tag={}", log.fail_tag)
            });
        }
    }
    let live: Vec<_> = log.heap.into_iter().filter(|h| h.live).collect();
    if live.len() > MAX_GRAPH_LIVE_ALLOCS {
        return Err(format!("live={}", live.len()));
    }
    Ok(Run { vm, root, live, inputs: input_allocs, tokens: log.tokens })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StaticReloc {
    Data { did: DataId, off: usize },
    Input { idx: usize, off: usize },
    Func { fid: FuncId },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Target {
    Heap(usize, usize),
    Static(StaticReloc),
}

impl Run<'_> {
    fn target(&self, id: AllocId, addr: u64, m: &Module) -> Option<Target> {
        let mem = self.vm.memory();
        let off = usize::try_from(addr.checked_sub(mem.alloc_base_addr(id)?)?).ok()?;
        match mem.alloc_origin(id)? {
            AllocOrigin::External => {
                if let Some(j) = self.live.iter().position(|h| h.id == id && off <= h.size) {
                    return Some(Target::Heap(j, off));
                }
                let idx = self.inputs.iter().position(|&(aid, sz, ro)| ro && aid == id && off <= sz)?;
                Some(Target::Static(StaticReloc::Input { idx, off }))
            }
            AllocOrigin::GlobalData(did) => {
                let d = m.data_object(did)?;
                (immutable(d) && off <= d.bytes.len()).then_some(Target::Static(StaticReloc::Data { did, off }))
            }
            AllocOrigin::FunctionCode(fid) if off == 0 => Some(Target::Static(StaticReloc::Func { fid })),
            _ => None,
        }
    }
}

#[derive(Clone, Default)]
struct Template {
    bytes: Vec<u8>,
    align: u32,
    relocs: Vec<(usize, StaticReloc)>,
}

#[derive(Clone)]
struct HeapReloc { src_node: u32, src_off: u32, dst_node: u32, dst_off: u32 }

#[derive(Clone)]
struct RandPatch { dst_node: u32, dst_off: u32, token_idx: usize, lane: usize }

#[derive(Clone, Default)]
pub(super) struct GraphPlan {
    nodes: Vec<Template>,
    root: Template,
    spans: Vec<(usize, usize)>,
    heap: Vec<HeapReloc>,
    patches: Vec<RandPatch>,
    tokens: Vec<(String, Signature)>,
    inputs: Vec<Input>,
    data: Map<DataId, DataObject>,
    funcs: Map<FuncId, (String, Signature, bool)>,
}

fn word(bytes: &[u8], pos: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(pos..pos + 8)?.try_into().ok()?))
}

impl GraphPlan {
    fn classify(&mut self, m: &Module, runs: [&Run<'_>; 2], node: u32, shifts: &[u64]) -> Result<Template, String> {
        let [a, b] = runs;
        let [x, y] = runs.map(|r| if node == ROOT { r.root } else { r.live[node as usize] });
        let ma = a.vm.memory();
        let mb = b.vm.memory();
        let u = ma.read_alloc_bytes(x.id).ok_or_else(|| "u_bytes".to_owned())?;
        let v = mb.read_alloc_bytes(y.id).ok_or_else(|| "v_bytes".to_owned())?;
        if u.len() != v.len() || u.len() != x.size { return Err("len".to_owned()) }
        let pa = ma.read_alloc_provenance(x.id).ok_or_else(|| "pa".to_owned())?;
        let pb = mb.read_alloc_provenance(y.id).ok_or_else(|| "pb".to_owned())?;
        if pa.len() != pb.len() { return Err(format!("prov_len:{}/{}", pa.len(), pb.len())) }
        let mut t = Template { bytes: u.to_vec(), align: x.align, relocs: vec![] };
        let mut fixed = vec![false; u.len()];
        for ((p, i), (q, j)) in pa.into_iter().zip(pb) {
            if p != q || !p.is_multiple_of(8) { return Err(format!("prov_pos:{p}/{q}")) }
            let (l, r) = (word(u, p).ok_or("wl")?, word(v, p).ok_or("wr")?);
            let target = a.target(i, l, m).ok_or_else(|| format!("target_a@{p}:{:?}", ma.alloc_origin(i)))?;
            if b.target(j, r, m) != Some(target) { return Err(format!("target_b@{p}:{:?}", mb.alloc_origin(j))) }
            match target {
                Target::Heap(k, off) => {
                    if r.wrapping_sub(l) != shifts[k] { return Err(format!("shift@{p}")) }
                    self.heap.push(HeapReloc { src_node: node, src_off: p as u32,
                        dst_node: k as u32, dst_off: off as u32 });
                }
                Target::Static(s) => t.relocs.push((p, s)),
            }
            fixed[p..p + 8].fill(true);
            t.bytes[p..p + 8].fill(0);
        }
        let mut pos = 0usize;
        let mut span = 0;
        const STATIC_BIAS: u64 = 0x2000_0000;
        while pos < u.len() {
            if fixed[pos] { pos += 8; continue }
            if pos.is_multiple_of(8) && pos + 8 <= u.len() {
                let pair = (word(u, pos).ok_or("p0")?, word(v, pos).ok_or("p1")?);
                if pair.0 != pair.1 {
                    if let Some(j) = (0..2 * self.tokens.len()).find(|&j| pair ==
                        (sentinel(false, j / 2, j % 2), sentinel(true, j / 2, j % 2))) {
                        self.patches.push(RandPatch { dst_node: node, dst_off: pos as u32,
                            token_idx: j / 2, lane: j % 2 });
                        t.bytes[pos..pos + 8].fill(0);
                        pos += 8;
                        continue;
                    }
                    let delta = pair.1.wrapping_sub(pair.0);
                    if delta == STATIC_BIAS
                        && let Some(aid) = ma.find_alloc_for_addr(pair.0)
                        && let Some(bid) = mb.find_alloc_for_addr(pair.1)
                        && let Some(Target::Static(s)) = a.target(aid, pair.0, m)
                        && b.target(bid, pair.1, m) == Some(Target::Static(s))
                    {
                        t.relocs.push((pos, s));
                        t.bytes[pos..pos + 8].fill(0);
                        pos += 8;
                        continue;
                    }
                    if let Some(k) = shifts.iter().position(|&s| s == delta)
                        && let Some(ba) = ma.alloc_base_addr(a.live[k].id)
                        && let Some(off) = pair.0.checked_sub(ba)
                        && off <= a.live[k].size as u64
                    {
                        self.heap.push(HeapReloc { src_node: node, src_off: pos as u32,
                            dst_node: k as u32, dst_off: off as u32 });
                        t.bytes[pos..pos + 8].fill(0);
                        pos += 8;
                        continue;
                    }
                    if let Some((idx, off)) = a.inputs.iter().zip(&b.inputs).enumerate().find_map(|(idx, (&(aid, sz, ro), &(bid, _, _)))| {
                        if !ro { return None }
                        let ba = ma.alloc_base_addr(aid)?;
                        let bb = mb.alloc_base_addr(bid)?;
                        let off = pair.0.checked_sub(ba)?;
                        (off <= sz as u64 && pair.1 == bb.wrapping_add(off)).then_some((idx, off as usize))
                    }) {
                        t.relocs.push((pos, StaticReloc::Input { idx, off }));
                        t.bytes[pos..pos + 8].fill(0);
                        pos += 8;
                        continue;
                    }
                }
            }
            if u[pos] != v[pos] {
                if node != ROOT || (u[pos], v[pos]) != (0, 0xa5) { return Err(format!("byte_diff@{pos}:{:02x}/{:02x}", u[pos], v[pos])) }
                if pos > span { self.spans.push((span, pos - span)); }
                span = pos + 1;
            }
            pos += 1;
        }
        if node == ROOT && pos > span { self.spans.push((span, pos - span)); }
        Ok(t)
    }

    fn capture(&mut self, m: &Module) -> Option<()> {
        let mut queue = vec![];
        let mut n = self.heap.len() + self.patches.len();
        for t in self.nodes.iter().chain([&self.root]) {
            for &(_, s) in &t.relocs {
                match s {
                    StaticReloc::Data { did, .. } => queue.push(GlobalRef::Data(did)),
                    StaticReloc::Func { fid } => queue.push(GlobalRef::Func(fid)),
                    StaticReloc::Input { .. } => {}
                }
                n += 1;
            }
        }
        let mut bytes = 0;
        while let Some(g) = queue.pop() {
            match g {
                GlobalRef::Func(id) => {
                    let local = m.defined_func(id).is_some_and(|f|
                        matches!(f.meta.linkage, Linkage::Internal | Linkage::Private));
                    self.funcs.insert(id, (m.func_name(id)?.to_owned(), m.func_signature(id)?.clone(), local));
                }
                GlobalRef::Data(id) => {
                    if self.data.contains_key(&id) { continue }
                    let d = m.data_object(id)?;
                    bytes += d.bytes.len();
                    n += d.relocs.len();
                    if !immutable(d) || bytes > MAX_GRAPH_TOTAL_BYTES || n > MAX_GRAPH_RELOCS { return None }
                    for r in &d.relocs {
                        if r.kind != DataRelocKind::AbsPtr { return None }
                        queue.push(r.target);
                    }
                    self.data.insert(id, d.clone());
                }
            }
        }
        (n <= MAX_GRAPH_RELOCS).then_some(())
    }
}

fn eval_prepared(m: &Module, eval: &Module, fid: FuncId, layout: (usize, u32),
    args: &GraphArgsBundle, leaves: &Map<u64, (String, Signature)>, watch_enabled: bool) -> Result<GraphPlan, String> {
    let a = run(eval, fid, layout, args, leaves, false, watch_enabled).map_err(|e| format!("r1:{e}"))?;
    let b = run(eval, fid, layout, args, leaves, true, watch_enabled).map_err(|e| format!("r2:{e}"))?;
    if a.live.len() != b.live.len() || a.tokens != b.tokens {
        return Err(format!("diff_live_or_tok:{}/{}/{}/{}", a.live.len(), b.live.len(), a.tokens.len(), b.tokens.len()));
    }
    let mut shifts = vec![];
    for (x, y) in a.live.iter().zip(&b.live) {
        if (x.size, x.align) != (y.size, y.align) { return Err("alloc_layout_diff".to_owned()); }
        let b2 = b.vm.memory().alloc_base_addr(y.id).ok_or_else(|| "base2".to_owned())?;
        let b1 = a.vm.memory().alloc_base_addr(x.id).ok_or_else(|| "base1".to_owned())?;
        let d = b2.wrapping_sub(b1);
        if d == 0 || shifts.contains(&d) { return Err("shift_collision".to_owned()); }
        shifts.push(d);
    }
    let mut plan = GraphPlan { tokens: a.tokens.clone(), inputs: args.inputs.clone(), ..GraphPlan::default() };
    plan.root = plan.classify(m, [&a, &b], ROOT, &shifts).map_err(|e| format!("classify_root:{e}"))?;
    if plan.spans.is_empty() { return Err("empty_spans".to_owned()); }
    if a.live.is_empty() && plan.root.relocs.is_empty() && plan.tokens.is_empty() {
        return Err("live=0".to_owned());
    }
    for i in 0..a.live.len() {
        let t = plan.classify(m, [&a, &b], i as u32, &shifts)
            .map_err(|e| format!("classify_node_{i}:{e}"))?;
        plan.nodes.push(t);
    }
    plan.capture(m).ok_or_else(|| "capture_failed".to_owned())?;
    Ok(plan)
}

pub(super) fn eval_graph_plan_result(m: &Module, fid: FuncId, layout: (usize, u32),
    args: &GraphArgsBundle) -> Result<GraphPlan, String> {
    let sig = &m.defined_func(fid).ok_or_else(|| "not_defined".to_owned())?.sig;
    if !matches!(m.target.arch, Arch::AArch64 | Arch::X86_64) || sig.sret_index() != Some(0)
        || sig.variadic || !sig.returns.is_empty() || sig.params.len() != args.args.len() + 1
        || !(1..=MAX_GRAPH_SRET_BYTES).contains(&layout.0) || !layout.1.is_power_of_two() {
        return Err("sig_or_layout".to_owned());
    }
    for (s, &ty) in args.args.iter().zip(&sig.params[1..]) {
        if ty != match *s { GraphArgSpec::Int(_, t) => t, GraphArgSpec::Ptr(..) => T::PTR } {
            return Err("arg_ty_mismatch".to_owned());
        }
    }
    let mut eval = m.clone();
    let leaves = prepare(&mut eval, false).ok_or_else(|| "prepare_failed".to_owned())?;
    match eval_prepared(m, &eval, fid, layout, args, &leaves, false) {
        Err(e) if e == "r1:need_watch" => {
            let mut eval_w = m.clone();
            let leaves_w = prepare(&mut eval_w, true).ok_or_else(|| "prepare_failed".to_owned())?;
            eval_prepared(m, &eval_w, fid, layout, args, &leaves_w, true)
        }
        res => res,
    }
}

#[cfg(test)]
fn eval_graph_plan(m: &Module, fid: FuncId, layout: (usize, u32),
    args: &GraphArgsBundle) -> Option<GraphPlan> {
    eval_graph_plan_result(m, fid, layout, args).ok()
}

fn bind(m: &mut Module, name: &str, sig: &Signature, local: bool) -> Option<FuncId> {
    if let Some(id) = m.find_func_by_name(name) {
        return (m.func_signature(id)? == sig).then_some(id);
    }
    if local || name.starts_with("__wz_co_") { return None }
    Some(m.declare_extern_func(name, sig.clone()))
}

fn ro(m: &mut Module, bytes: Vec<u8>, align: u32, relocs: Vec<DataReloc>) -> DataId {
    let name = format!("__wz_ctor_graph_{}", m.data_objects.len());
    let id = m.add_data_object(name, align, DataSection::Rodata, bytes);
    let d = &mut m.data_objects[id.index()];
    d.linkage = Linkage::Private;
    d.relocs = relocs;
    id
}

// All descriptor fields are little endian. Header = five counts and root template.
// Records follow in order: nodes (ptr,size,align), spans (off,len), heap edges
// (src,off,dst,off), random calls (fn,abi), key patches (node,off,scratch offset).
fn descriptor(m: &mut Module, plan: &GraphPlan) -> Option<DataId> {
    let mut funcs = Map::default();
    let mut data = Map::default();
    let mut remap = vec![];
    for (&id, (name, sig, local)) in &plan.funcs {
        let fid = bind(m, name, sig, *local)?;
        funcs.insert(id, fid);
    }
    for (&id, d) in &plan.data {
        let to = if !d.name.starts_with("__wz_co_") && let Some(found) = m.find_data_by_name(&d.name) {
            let obj = m.data_object(found)?;
            if !immutable(obj) || obj.bytes != d.bytes || obj.align != d.align { return None }
            remap.push((found, d, false));
            found
        } else {
            let new = ro(m, d.bytes.clone(), d.align, vec![]);
            remap.push((new, d, true));
            new
        };
        data.insert(id, to);
    }
    for (new, d, fresh) in remap {
        let mut relocs = vec![];
        for r in &d.relocs {
            let g = match r.target {
                GlobalRef::Data(id) => GlobalRef::Data(data[&id]),
                GlobalRef::Func(id) => GlobalRef::Func(funcs[&id]),
            };
            relocs.push(DataReloc::abs_ptr(r.offset, g, r.addend));
        }
        if fresh { m.data_objects[new.index()].relocs = relocs; }
        else if m.data_objects[new.index()].relocs != relocs { return None }
    }
    let mut need_input = vec![false; plan.inputs.len()];
    for t in std::iter::once(&plan.root).chain(&plan.nodes) {
        for &(_, s) in &t.relocs {
            if let StaticReloc::Input { idx, .. } = s { need_input[idx] = true; }
        }
    }
    for i in (0..plan.inputs.len()).rev() {
        if need_input[i] {
            for &(_, j, _) in &plan.inputs[i].links { need_input[j] = true; }
        }
    }
    let mut input_dids = vec![None; plan.inputs.len()];
    for i in 0..plan.inputs.len() {
        if !need_input[i] { continue }
        let inp = &plan.inputs[i];
        let relocs = inp.links.iter().map(|&(at, j, off)|
            DataReloc::abs_ptr(at as u32, GlobalRef::Data(input_dids[j].unwrap()), off as i64)
        ).collect();
        input_dids[i] = Some(ro(m, inp.bytes.clone(), inp.align, relocs));
    }
    let template = |m: &mut Module, t: &Template| {
        let relocs = t.relocs.iter().map(|&(p, s)| match s {
            StaticReloc::Data { did, off } =>
                DataReloc::abs_ptr(p as u32, GlobalRef::Data(data[&did]), off as i64),
            StaticReloc::Input { idx, off } =>
                DataReloc::abs_ptr(p as u32, GlobalRef::Data(input_dids[idx].unwrap()), off as i64),
            StaticReloc::Func { fid } => DataReloc::abs_ptr(p as u32, GlobalRef::Func(funcs[&fid]), 0),
        }).collect();
        ro(m, t.bytes.clone(), t.align, relocs)
    };
    let mut bytes = vec![];
    let mut relocs = vec![];
    for count in [plan.nodes.len(), plan.spans.len(), plan.heap.len(), plan.tokens.len(), plan.patches.len()] {
        bytes.extend((count as u64).to_le_bytes());
    }
    for t in std::iter::once(&plan.root).chain(&plan.nodes) {
        let id = template(m, t);
        relocs.push(DataReloc::abs_ptr(bytes.len() as u32, GlobalRef::Data(id), 0));
        bytes.extend([0; 8]);
        if !std::ptr::eq(t, &plan.root) {
            bytes.extend((t.bytes.len() as u64).to_le_bytes());
            bytes.extend(u64::from(t.align).to_le_bytes());
        }
    }
    for &(off, len) in &plan.spans {
        bytes.extend((off as u32).to_le_bytes());
        bytes.extend((len as u32).to_le_bytes());
    }
    for h in &plan.heap {
        for x in [h.src_node, h.src_off, h.dst_node, h.dst_off] { bytes.extend(x.to_le_bytes()); }
    }
    let sigs = rand_sigs();
    for (name, sig) in &plan.tokens {
        let fid = bind(m, name, sig, false)?;
        relocs.push(DataReloc::abs_ptr(bytes.len() as u32, GlobalRef::Func(fid), 0));
        bytes.extend([0; 8]);
        bytes.extend((sigs.iter().position(|s| s == sig)? as u64).to_le_bytes());
    }
    for p in &plan.patches {
        for x in [p.dst_node, p.dst_off, (16 * p.token_idx + 8 * p.lane) as u32] {
            bytes.extend(x.to_le_bytes());
        }
    }
    Some(ro(m, bytes, 8, relocs))
}

fn at(b: &mut Builder<'_>, base: Id, off: u64) -> Id {
    let k = ci(b, off);
    b.ptr_offset(base, k)
}

fn index(b: &mut Builder<'_>, base: Id, i: Id, stride: u64) -> Id {
    let k = ci(b, stride);
    let off = b.mul(i, k);
    b.ptr_offset(base, off)
}

fn field(b: &mut Builder<'_>, base: Id, off: u64, ty: T) -> Id {
    let p = at(b, base, off);
    b.load(p, ty, 8)
}

fn small(b: &mut Builder<'_>, base: Id, off: u64) -> Id {
    let p = at(b, base, off);
    let x = b.load(p, T::I32, 4);
    b.cast(Opcode::ZExt, x, T::I64)
}

fn counted(b: &mut Builder<'_>, n: Id, body: impl FnOnce(&mut Builder<'_>, Id)) {
    let pre = b.current_block();
    let [head, work, end] = std::array::from_fn(|_| b.create_block());
    let zero = ci(b, 0);
    b.jump(head);
    b.switch_to_block(head);
    let (phi, i) = b.phi(T::I64, &[(pre, zero)]);
    let more = b.icmp(ICmpPred::Ult, i, n);
    b.branch(more, work, end);
    b.switch_to_block(work);
    body(b, i);
    let one = ci(b, 1);
    let next = b.add(i, one);
    b.add_phi_incoming(phi, b.current_block(), next);
    b.jump(head);
    b.switch_to_block(end);
}

fn destination(b: &mut Builder<'_>, ptrs: Id, rec: Id) -> Id {
    let i = small(b, rec, 0);
    let off = small(b, rec, 4);
    let marker = ci(b, u64::from(ROOT));
    let root = b.icmp(ICmpPred::Eq, i, marker);
    let zero = ci(b, 0);
    let safe = b.select(root, zero, i);
    let slot = index(b, ptrs, safe, 8);
    let p = b.load(slot, T::PTR, 8);
    let base = b.select(root, b.param(1), p);
    b.ptr_offset(base, off)
}

fn emit_random(b: &mut Builder<'_>, rec: Id, dst: Id) {
    let fp = field(b, rec, 0, T::PTR);
    let abi = field(b, rec, 8, T::I64);
    let end = b.create_block();
    for (i, sig) in rand_sigs().into_iter().enumerate() {
        let [hit, miss] = std::array::from_fn(|_| b.create_block());
        let code = ci(b, i as u64);
        let eq = b.icmp(ICmpPred::Eq, abi, code);
        b.branch(eq, hit, miss);
        b.switch_to_block(hit);
        let n = sig.returns.len();
        let args = &[dst][..sig.params.len()];
        let result = b.indirect_call(fp, sig, args, None, None);
        if let Some(v) = result {
            if n == 2 {
                let lo = b.extract_result(v, 0);
                let hi = b.extract_result(v, 1);
                b.store(dst, lo, 8);
                let p = at(b, dst, 8);
                b.store(p, hi, 8);
            } else { b.store(dst, v, 16); }
        }
        b.jump(end);
        b.switch_to_block(miss);
    }
    b.unreachable();
    b.switch_to_block(end);
}

fn materializer(m: &mut Module, alloc: FuncId, free: FuncId) -> Option<FuncId> {
    let sig = Signature::new(vec![T::PTR, T::PTR], vec![T::I1], CallingConv::Rust);
    if let Some(id) = m.find_func_by_name(HELPER) {
        let f = m.defined_func(id)?;
        return (f.meta.linkage == Linkage::Internal && f.sig == sig).then_some(id);
    }
    let id = m.define_function(HELPER, sig, None);
    let f = m.defined_func_mut(id)?;
    f.meta.linkage = Linkage::Internal;
    f.meta.no_inline = true;
    let mut b = start(f);
    let (desc, root) = (b.param(0), b.param(1));
    let slot = b.create_slot(8 * MAX_GRAPH_LIVE_ALLOCS as u32, 8);
    let ptrs = b.addr_of_slot(slot);
    let tmp = b.create_slot(16 * MAX_RAND_TOKENS as u32, 16);
    let scratch = b.addr_of_slot(tmp);
    let [nn, ns, nh, nt, np] = [0, 8, 16, 24, 32].map(|p| field(&mut b, desc, p, T::I64));
    let src = field(&mut b, desc, 40, T::PTR);
    let nodes = at(&mut b, desc, 48);
    let spans = index(&mut b, nodes, nn, 24);
    let edges = index(&mut b, spans, ns, 8);
    let tokens = index(&mut b, edges, nh, 16);
    let patches = index(&mut b, tokens, nt, 16);
    counted(&mut b, nn, |b, i| {
        let rec = index(b, nodes, i, 24);
        let template = field(b, rec, 0, T::PTR);
        let n = field(b, rec, 8, T::I64);
        let al = field(b, rec, 16, T::I64);
        let p = b.call(alloc, &[n, al], T::PTR, None, None).unwrap();
        let null = b.const_zero(T::PTR);
        let ok = b.icmp(ICmpPred::Ne, p, null);
        let [init, oom] = std::array::from_fn(|_| b.create_block());
        b.set_block_cold(oom, true);
        b.branch(ok, init, oom);
        b.switch_to_block(oom);
        counted(b, i, |b, j| {
            let one = ci(b, 1);
            let left = b.sub(i, j);
            let k = b.sub(left, one);
            let prev = index(b, nodes, k, 24);
            let n = field(b, prev, 8, T::I64);
            let al = field(b, prev, 16, T::I64);
            let slot = index(b, ptrs, k, 8);
            let p = b.load(slot, T::PTR, 8);
            b.call(free, &[p, n, al], T::VOID, None, None);
        });
        let no = b.const_int(T::I1, 0);
        b.ret(&[no]);
        b.switch_to_block(init);
        let dst = index(b, ptrs, i, 8);
        b.store(dst, p, 8);
        b.memcpy(p, template, n, 1, false);
    });
    counted(&mut b, ns, |b, i| {
        let rec = index(b, spans, i, 8);
        let off = small(b, rec, 0);
        let len = small(b, rec, 4);
        let d = b.ptr_offset(root, off);
        let s = b.ptr_offset(src, off);
        b.memcpy(d, s, len, 1, false);
    });
    counted(&mut b, nh, |b, i| {
        let rec = index(b, edges, i, 16);
        let d = destination(b, ptrs, rec);
        let j = small(b, rec, 8);
        let off = small(b, rec, 12);
        let slot = index(b, ptrs, j, 8);
        let p = b.load(slot, T::PTR, 8);
        let val = b.ptr_offset(p, off);
        b.store(d, val, 1);
    });
    counted(&mut b, nt, |b, i| {
        let rec = index(b, tokens, i, 16);
        let dst = index(b, scratch, i, 16);
        emit_random(b, rec, dst);
    });
    counted(&mut b, np, |b, i| {
        let rec = index(b, patches, i, 12);
        let d = destination(b, ptrs, rec);
        let off = small(b, rec, 8);
        let p = b.ptr_offset(scratch, off);
        let x = b.load(p, T::I64, 8);
        b.store(d, x, 1);
    });
    let yes = b.const_int(T::I1, 1);
    b.ret(&[yes]);
    b.finish();
    Some(id)
}

pub(super) fn emit_graph_folded_call(m: &mut Module, caller: FuncId, iid: InstId,
    sret: Id, plan: &GraphPlan) -> Option<()> {
    let f = m.defined_func(caller)?;
    let inst = *f.insts.get(iid.index())?;
    let bb = f.inst_links[iid.index()].block;
    if !bb.is_valid() || !matches!(inst.op, Opcode::Call | Opcode::Invoke)
        || inst.result.is_valid() || f.aux_calls.len() >= u16::MAX as usize
        || f.aux_calls[inst.aux as usize].funclet.is_some() { return None }
    let mut ops = f.inst_raw_operands(&inst).to_vec();
    let invoke = inst.op == Opcode::Invoke;
    if ops.get(2 * usize::from(invoke)) != Some(&sret.raw()) { return None }
    let alloc = find_rust_alloc(m)?;
    let free = find_rust_dealloc(m)?;
    let lengths = (m.data_objects.len(), m.extern_funcs.len(), m.func_index.len());
    let Some((desc, helper)) = descriptor(m, plan).and_then(|d| materializer(m, alloc, free).map(|h| (d, h))) else {
        m.data_objects.truncate(lengths.0);
        m.extern_funcs.truncate(lengths.1);
        m.func_index.truncate(lengths.2);
        return None;
    };
    let f = m.defined_func_mut(caller)?;
    let fallback = f.create_block();
    let merge = f.create_block();
    f.blocks[fallback.index()].cold = true;
    if invoke {
        let normal = BlockId::new(ops[0]);
        rename_phi_pred(f, normal, bb, merge);
        rename_phi_pred(f, BlockId::new(ops[1]), bb, fallback);
        ops[0] = merge.raw();
        let (start, len) = f.push_operands(&ops);
        f.insts[iid.index()].ops_start = start;
        f.insts[iid.index()].ops_len = len;
        let mut b = Builder::new(f);
        b.switch_to_block(merge);
        b.jump(normal);
    } else {
        for (block, _, _) in &mut f.branch_weights {
            if *block == bb { *block = merge; }
        }
        let mut cur = f.inst_links[iid.index()].next;
        while cur.is_valid() {
            let next = f.inst_links[cur.index()].next;
            f.unlink_inst(cur);
            f.append_existing_inst_raw(merge, cur);
            cur = next;
        }
        let term = f.blocks[merge.index()].last_inst;
        for succ in f.terminator_succs(&f.insts[term.index()]) {
            rename_phi_pred(f, succ, bb, merge);
        }
    }
    f.unlink_inst(iid);
    f.append_existing_inst_raw(fallback, iid);
    let mut b = Builder::new(f);
    if !invoke {
        b.switch_to_block(fallback);
        b.jump(merge);
    }
    b.switch_to_block(bb);
    let p = b.addr_of_data(desc);
    let ok = b.call(helper, &[p, sret], T::I1, None, None).unwrap();
    b.branch(ok, merge, fallback);
    b.set_branch_weight(bb, 2000, 1);
    b.finish();
    Some(())
}

#[cfg(test)]
#[path = "const_ctor_graph_tests.rs"]
mod tests;
