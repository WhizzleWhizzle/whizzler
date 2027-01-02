//! `-O3` `ToString::to_string` / `Display::fmt` `String` Buffer Optimization.
//!
//! Eliminates the `0 -> 8 -> 16 -> 32` realloc cascade on local empty-initialized 24-byte
//! `String` slots (`{0: cap, 8: ptr, 16: len}`) via two sound paths:
//! 1. **64-byte stack staging**: when writes/grows are visible in-function and the `String`
//!    moves out (`sret` or destination store), stage into `[u8; 64]`, spill to heap if `> 64B`,
//!    skip stack frees on unwind, and materialize an exact `___rust_alloc(len, 1)` + `memcpy`
//!    on move-out (0 allocations when `len == 0`).
//! 2. **64-byte pre-allocation**: when formatting goes through an opaque `<String as
//!    core::fmt::Write>` vtable (`Display::fmt` / `core::fmt::write`) or out-of-line `String`
//!    write helper, pre-allocate `___rust_alloc(64, 1)` right before the first formatting call
//!    (with transparent null fallback and `len == 0` cleanup before move-out).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    Arch, BlockId, CallTarget, DataId, DataSection, FuncId, Function, FunctionBuilder, GlobalRef,
    ICmpPred, Inst, InstFlags, InstId, Module, Opcode, SlotId, StackSlot, TypeId, ValueFlags,
    ValueId,
};

use crate::analysis::{
    AllocatorKind, CfgInfo, DomTree, FnEffectSummary, classify_callee_allocator,
};
use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::util::{
    const_int_of, rename_phi_pred, resolve_rodata_ptr, sign_extend_bits, split_block_before,
};

use super::super::{
    HeapOptSummary, append_existing_inst, append_jump, call_arg_slice,
    check_buffer_only_drop_glue, check_callee_does_not_capture_param, check_raw_vec_grow_one,
    collect_live_insts, const_dangling_ptr_align, duplicate_phi_incoming, heap_opt_ext,
    insert_const_int_before, insert_slot_addr_before, slot_and_const_offset,
};
use super::{
    PTR, Uses, WORD, disamb, int, is_std_bytes_drop, offset, read_use, rust_name, strip_wzm_suffix,
    users, uses, word,
};

const STAGE_BUF_CAP: usize = 64;
const PREALLOC_CAP: usize = 64;
const STAGE_SLOT_MARKER: &str = "wz.fmt.to_string.buf";
const MAX_SLOTS_PER_FUNC: usize = 4;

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

#[derive(Clone, Copy)]
struct Oom { fid: FuncId, size_first: bool }
#[derive(Clone, Copy)]
enum Act { Grow, Reserve, Drop, Free(ValueId) }

struct Init {
    bb: BlockId,
    cap_store: Option<InstId>,
    ptr_store: InstId,
    last: InstId,
    insts: FxHashSet<InstId>,
}

struct MoveOut {
    anchor: InstId,
    last_load: InstId,
    cap_val: ValueId,
    ptr_val: ValueId,
}

enum Plan {
    Staged {
        slot: SlotId,
        init: Init,
        sites: Vec<(InstId, Act)>,
        moves: Vec<InstId>,
        caps: FxHashSet<ValueId>,
    },
    Prealloc {
        slot: SlotId,
        first_fmt: InstId,
        moves: Vec<InstId>,
        caps: FxHashSet<ValueId>,
    },
}

#[derive(Default)]
struct SlotInfo {
    cap_loads: Vec<InstId>,
    ptr_loads: Vec<InstId>,
    len_loads: Vec<InstId>,
    lens: FxHashSet<ValueId>,
    sites: FxHashMap<InstId, Act>,
    barriers: FxHashSet<InstId>,
    barrier_bbs: FxHashSet<BlockId>,
    slot_accs: FxHashSet<InstId>,
    release_insts: FxHashSet<InstId>,
    zero_edges: FxHashSet<(BlockId, BlockId)>,
}

struct Ctx<'a> {
    f: &'a Function,
    m: &'a Module,
    s: Option<&'a HeapOptSummary>,
    effects: Option<&'a FxHashMap<FuncId, FnEffectSummary>>,
    live: Vec<InstId>,
    cleanup_pads: Vec<BlockId>,
    uses: Uses,
    cfg: CfgInfo,
    dom: DomTree,
    oom: Option<Oom>,
}

fn sig_ok(m: &Module, id: FuncId, params: &[TypeId], returns: &[TypeId]) -> bool {
    m.func_signature(id).is_some_and(|s| {
        !s.variadic && s.sret_index().is_none() && s.params == params && s.returns == returns
    })
}

fn find_alloc_fn(m: &Module, s: Option<&HeapOptSummary>, is_alloc: bool) -> Option<FuncId> {
    let ok = |id: FuncId| if is_alloc {
        classify_callee_allocator(m, id) == Some(AllocatorKind::Alloc)
            && m.func_name(id).is_some_and(|n| { let c = strip_wzm_suffix(n); c.ends_with("rust_alloc") && !c.contains("zeroed") })
            && sig_ok(m, id, &[WORD, WORD], &[PTR])
    } else {
        classify_callee_allocator(m, id) == Some(AllocatorKind::Dealloc)
            && m.func_name(id).is_some_and(|n| strip_wzm_suffix(n).ends_with("rust_dealloc"))
            && sig_ok(m, id, &[PTR, WORD, WORD], &[])
    };
    if let Some(s) = s {
        let set = if is_alloc { &s.alloc_callees } else { &s.dealloc_callees };
        return set.iter().copied().filter(|&id| ok(id)).min_by_key(|id| id.raw());
    }
    m.extern_funcs.iter().map(|e| e.id).find(|&id| ok(id))
}

fn find_oom(m: &Module) -> Option<Oom> {
    let classify = |id: FuncId| -> Option<(u8, bool)> {
        if !sig_ok(m, id, &[WORD, WORD], &[]) { return None; }
        let n = strip_wzm_suffix(m.func_name(id)?);
        let r = n.trim_start_matches('_').starts_with('R');
        if matches!(n, "__rust_alloc_error_handler" | "___rust_alloc_error_handler")
            || (r && n.ends_with("7___rustc26___rust_alloc_error_handler"))
        { return Some((0, true)); }
        if matches!(n, "handle_alloc_error" | "alloc::alloc::handle_alloc_error")
            || (r && n.ends_with("5alloc5alloc18handle_alloc_error"))
        { return Some((1, false)); }
        if n == "alloc::raw_vec::handle_error" || (r && n.ends_with("5alloc7raw_vec12handle_error"))
        { return Some((2, false)); }
        None
    };
    m.extern_funcs.iter().map(|e| e.id).chain(m.functions.iter().map(|f| f.id))
        .filter_map(|fid| classify(fid).map(|(t, sf)| (t, fid.raw(), fid, sf)))
        .min_by_key(|&(t, raw, _, _)| (t, raw))
        .map(|(_, _, fid, size_first)| Oom { fid, size_first })
}

fn direct_call(f: &Function, i: Inst) -> Option<FuncId> {
    if !matches!(i.op, Opcode::Call | Opcode::Invoke) { return None; }
    if i.op == Opcode::Invoke {
        let ops = f.inst_raw_operands(&i);
        if ops.len() < 2 || ops[0] == ops[1] { return None; }
    }
    let cd = f.aux_calls.get(i.aux as usize)?;
    match cd.target {
        CallTarget::Direct(id) if cd.funclet.is_none() && cd.fixed_arg_count.is_none() => Some(id),
        _ => None,
    }
}

fn direct_call_allow_cleanup(f: &Function, i: Inst) -> Option<(FuncId, bool)> {
    if !matches!(i.op, Opcode::Call | Opcode::Invoke) { return None; }
    if i.op == Opcode::Invoke {
        let ops = f.inst_raw_operands(&i);
        if ops.len() < 2 || ops[0] == ops[1] { return None; }
    }
    let cd = f.aux_calls.get(i.aux as usize)?;
    let in_cleanup = match cd.funclet {
        None => false,
        Some(tok) => {
            let meta = f.value_meta(tok)?;
            if meta.flags.contains(ValueFlags::IS_PARAM)
                || f.insts.get(meta.def as usize).is_none_or(|p| p.op != Opcode::CleanupPad)
            {
                return None;
            }
            true
        }
    };
    match cd.target {
        CallTarget::Direct(id) if cd.fixed_arg_count.is_none() => Some((id, in_cleanup)),
        _ => None,
    }
}

fn pure_jump_trampoline_target(f: &Function, bb: BlockId) -> Option<BlockId> {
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

fn string_owner(name: &str) -> Option<&str> {
    let (_, am) = rust_name(name)?.split_once("5alloc6string")?;
    am.strip_prefix("6String").or_else(|| {
        am.strip_prefix("NtB").and_then(|s| s.split_once('_')).and_then(|(_, t)| t.strip_prefix("6String"))
    })
}

fn is_str_write_meth(name: &str, method: &str) -> bool {
    let base = name.split_once(".__wz").map_or(name, |(p, _)| p);
    string_owner(base).and_then(|s| s.strip_prefix("NtNtCs")).and_then(disamb)
        .and_then(|s| s.strip_prefix("4core3fmt5Write")).and_then(|s| s.strip_prefix(method))
        .is_some_and(|t| t.is_empty() || t.starts_with("Cs") || t.starts_with('B'))
}

fn is_str_direct_write(name: &str) -> bool {
    ["9write_str", "10write_char", "9write_fmt"].into_iter().any(|m| is_str_write_meth(name, m))
        || string_owner(name).is_some_and(|r| {
            ["8push_str", "4push"].into_iter().any(|m| r.strip_prefix(m).is_some_and(|t| t.is_empty() || t.starts_with("Cs")))
        })
}

pub(super) fn is_str_write_vtable(m: &Module, did: DataId) -> bool {
    let Some(obj) = m.data_object(did) else { return false };
    if obj.section != DataSection::Rodata || obj.writable || obj.bytes.len() != 48 { return false; }
    let (Ok(sz), Ok(al)) = (obj.bytes[8..16].try_into(), obj.bytes[16..24].try_into()) else { return false };
    if u64::from_le_bytes(sz) != 24 || u64::from_le_bytes(al) != 8 { return false; }
    let ok = |off: u32, meth: &str| obj.relocs.iter().any(|r| {
        r.offset == off && r.addend == 0 && matches!(r.target, GlobalRef::Func(fid) if m.func_name(fid).is_some_and(|n| is_str_write_meth(n, meth)))
    });
    ok(24, "9write_str") && ok(32, "10write_char") && ok(40, "9write_fmt")
}

pub(super) fn is_bytes_drop(m: &Module, s: Option<&HeapOptSummary>, id: FuncId, depth: u8) -> bool {
    let Some(sig) = m.func_signature(id) else { return false };
    if sig.variadic || sig.sret_index().is_some() || sig.params != [PTR] || !sig.returns.is_empty() { return false; }
    if m.func_name(id).is_some_and(|n| is_std_bytes_drop(n, sig)) || s.is_some_and(|x| x.format.drops.contains(&id)) { return true; }
    if m.defined_func(id).is_none()
        && let Some(name) = m.func_name(id)
        && crate::analysis::alias_scope::with_scoped_extern_effects(|effs| {
            effs.and_then(|map| map.get(name)).is_some_and(|e| {
                (e.vec_slot_safe_params & crate::analysis::alias_scope::BYTES_DROP_GLUE_BIT) != 0
            })
        })
    {
        return true;
    }
    let Some(g) = m.defined_func(id) else { return false };
    if !check_buffer_only_drop_glue(m, s, id) { return false; }
    let live = collect_live_insts(g);
    let mut param0_aliases = FxHashSet::default();
    param0_aliases.insert(g.params[0]);
    for &iid in &live {
        let i = g.insts[iid.index()];
        let ops = g.inst_raw_operands(&i);
        if i.result.is_valid()
            && ((i.op == Opcode::Bitcast && ops.first().is_some_and(|&r| param0_aliases.contains(&ValueId::new(r))))
                || (i.op == Opcode::PtrOffset
                    && ops.len() >= 2
                    && param0_aliases.contains(&ValueId::new(ops[0]))
                    && int(g, ops[1]) == Some(0)))
        {
            param0_aliases.insert(i.result);
        }
    }
    let mut caps = FxHashSet::default();
    for &iid in &live {
        let i = g.insts[iid.index()];
        let ops = g.inst_raw_operands(&i);
        if i.op == Opcode::Load
            && ops.first().is_some_and(|&r| param0_aliases.contains(&ValueId::new(r)))
            && g.value_type(i.result) == Some(WORD)
        {
            caps.insert(i.result);
        }
    }
    for &iid in &live {
        let i = g.insts[iid.index()];
        if matches!(i.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall)
            && let Some(cd) = g.aux_calls.get(i.aux as usize)
            && let CallTarget::Direct(sub) = cd.target
        {
            let args = call_arg_slice(g, &i);
            if classify_callee_allocator(m, sub) == Some(AllocatorKind::Dealloc) {
                return args.len() == 3 && caps.contains(&ValueId::new(args[1])) && int(g, args[2]) == Some(1);
            }
            if depth > 0 && args.len() == 1 && param0_aliases.contains(&ValueId::new(args[0])) {
                return is_bytes_drop(m, s, sub, depth - 1);
            }
        }
    }
    false
}

fn growth_act(m: &Module, s: Option<&HeapOptSummary>, f: &Function, i: Inst, cid: FuncId) -> Option<(Act, bool)> {
    let args = call_arg_slice(f, &i);
    let name = strip_wzm_suffix(m.func_name(cid)?);
    let u8_rv = name.contains("6RawVechE");
    if args.len() == 1 && check_raw_vec_grow_one(m, s, cid) && sig_ok(m, cid, &[PTR], &[]) { return Some((Act::Grow, u8_rv)); }
    let am = name.split_once("5alloc7raw_vec").map(|(_, r)| r);
    let has = |o: &str, mth: &str| name == format!("alloc::raw_vec::{o}::{mth}")
        || (o == "RawVecInner" && mth == "do_reserve_and_handle" && name == "alloc::raw_vec::RawVecInner::reserve::do_reserve_and_handle")
        || am.and_then(|x| x.split_once(format!("{}{o}", o.len()).as_str()))
            .and_then(|(_, ao)| ao.rsplit_once(format!("{}{mth}", mth.len()).as_str()))
            .is_some_and(|(_, t)| t.is_empty() || t.starts_with(['B', 'C', 'E']));
    match args.len() {
        1 if has("RawVec", "grow_one") && sig_ok(m, cid, &[PTR], &[]) => Some((Act::Grow, u8_rv)),
        3 if (has("RawVec", "reserve") || has("RawVec", "reserve_exact") || has("RawVec", "reserve_for_push"))
            && sig_ok(m, cid, &[PTR, WORD, WORD], &[]) => Some((Act::Reserve, u8_rv)),
        5 if (has("RawVecInner", "do_reserve_and_handle") || has("RawVecInner", "reserve") || has("RawVecInner", "reserve_exact"))
            && sig_ok(m, cid, &[PTR, WORD, WORD, WORD, WORD], &[])
            && int(f, args[3]) == Some(1) && int(f, args[4]) == Some(1) => Some((Act::Reserve, true)),
        _ => None,
    }
}

fn inst_after(f: &Function, anchor: InstId, target: InstId) -> bool {
    let mut cur = f.inst_links[anchor.index()].next;
    while cur.is_valid() {
        if cur == target { return true; }
        cur = f.inst_links[cur.index()].next;
    }
    false
}

fn dom_inst(f: &Function, dom: &DomTree, a: InstId, b: InstId) -> bool {
    let (ba, bb) = (f.inst_links[a.index()].block, f.inst_links[b.index()].block);
    if ba == bb { inst_after(f, a, b) } else { dom.strictly_dominates(ba, bb) }
}

fn ptr_diff(f: &Function, base: ValueId, derived: ValueId) -> Option<u64> {
    let peel = |mut v: ValueId| -> (ValueId, u64) {
        let mut off = 0u64;
        for _ in 0..8 {
            let Some(m) = f.value_meta(v) else { break };
            if m.flags.contains(ValueFlags::IS_PARAM) { break; }
            let Some(i) = f.insts.get(m.def as usize) else { break };
            let ops = f.inst_raw_operands(i);
            match i.op {
                Opcode::Bitcast if f.value_type(v) == Some(PTR) && !ops.is_empty() => v = ValueId::new(ops[0]),
                Opcode::PtrOffset if ops.len() >= 2 => {
                    let Some((b, w)) = const_int_of(f, ValueId::new(ops[1])) else { break };
                    let Ok(d) = u64::try_from(sign_extend_bits(b, w)) else { break };
                    let Some(n) = off.checked_add(d) else { break };
                    off = n; v = ValueId::new(ops[0]);
                }
                _ => break,
            }
        }
        (v, off)
    };
    let ((rb, ob), (rd, od)) = (peel(base), peel(derived));
    (rb == rd && od >= ob).then_some(od - ob)
}

fn slot_accs(f: &Function, live: &[InstId], um: &Uses, slot: SlotId) -> Option<Vec<(InstId, ValueId, u64)>> {
    let mut work: Vec<ValueId> = live.iter().filter_map(|&id| {
        let i = &f.insts[id.index()];
        (i.op == Opcode::AddrOfSlot && f.inst_raw_operands(i) == [slot.raw()]).then_some(i.result)
    }).collect();
    let mut out = Vec::new();
    while let Some(p) = work.pop() {
        let (base, off) = slot_and_const_offset(f, p)?;
        if base != slot { return None; }
        for &id in users(um, p) {
            let i = &f.insts[id.index()];
            if matches!(i.op, Opcode::PtrOffset | Opcode::Bitcast) && f.inst_raw_operands(i).first() == Some(&p.raw()) {
                work.push(i.result);
            } else {
                out.push((id, p, off));
            }
        }
    }
    Some(out)
}

fn reaches_no_bar(f: &Function, starts: &[BlockId], target: BlockId, bar: BlockId) -> bool {
    let mut vis = vec![false; f.blocks.len()];
    let mut q = VecDeque::new();
    for &s in starts {
        if s == bar { continue; }
        if s == target { return true; }
        if s.index() < vis.len() && !vis[s.index()] { vis[s.index()] = true; q.push_back(s); }
    }
    while let Some(bb) = q.pop_front() {
        let last = f.blocks[bb.index()].last_inst;
        if last.is_invalid() { continue; }
        for succ in f.terminator_succs(&f.insts[last.index()]) {
            if succ == bar { continue; }
            if succ == target { return true; }
            if succ.index() < vis.len() && !vis[succ.index()] { vis[succ.index()] = true; q.push_back(succ); }
        }
    }
    false
}

impl Ctx<'_> {
    fn find_init(&self, accs: &[(InstId, ValueId, u64)]) -> Option<Init> {
        let f = self.f;
        let mut ptr_store = None;
        for &(id, p, off) in accs {
            let i = f.insts[id.index()];
            let ops = f.inst_raw_operands(&i);
            if off == 8 && i.op == Opcode::Store && i.flags == InstFlags::NONE
                && ops[0] == p.raw() && const_dangling_ptr_align(f, ValueId::new(ops[1])) == Some(1)
                && ptr_store.replace(id).is_some()
            { return None; }
        }
        let ptr_store = ptr_store?;
        let bb = f.inst_links[ptr_store.index()].block;
        if !self.cfg.is_reachable(bb) || f.blocks[bb.index()].cold { return None; }
        let (mut cap_s, mut len_s, mut ms_s) = (None, None, None);
        for &(id, p, off) in accs {
            if f.inst_links[id.index()].block != bb { continue; }
            let i = f.insts[id.index()];
            let ops = f.inst_raw_operands(&i);
            if i.op == Opcode::Store && i.flags == InstFlags::NONE && ops[0] == p.raw() && int(f, ops[1]) == Some(0) {
                if off == 0 && cap_s.replace(id).is_some() { return None; }
                if off == 16 && len_s.replace(id).is_some() { return None; }
            } else if off == 0 && i.op == Opcode::Memset && i.flags == InstFlags::NONE && ops[0] == p.raw()
                && int(f, ops[1]) == Some(0) && int(f, ops[2]) == Some(24) && ms_s.replace(id).is_some()
            { return None; }
        }
        let mut insts = FxHashSet::default();
        insts.insert(ptr_store);
        let cap_store = if let (Some(c), Some(l)) = (cap_s, len_s) {
            insts.insert(c); insts.insert(l); Some(c)
        } else if let Some(ms) = ms_s && inst_after(f, ms, ptr_store) {
            insts.insert(ms); None
        } else { return None; };
        let last = f.block_insts(bb).filter(|id| insts.contains(id)).last()?;
        for &(id, _, _) in accs {
            if !insts.contains(&id) && !matches!(f.insts[id.index()].op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && !dom_inst(f, &self.dom, last, id)
            { return None; }
        }
        Some(Init { bb, cap_store, ptr_store, last, insts })
    }

    fn check_fmt_slot(&self, fmt_slot: SlotId, buf_off: u64, store_bb: BlockId, out: &mut Vec<InstId>) -> bool {
        if !buf_off.is_multiple_of(8) { return false; }
        let Some(accs) = slot_accs(self.f, &self.live, &self.uses, fmt_slot) else { return false };
        let (mut saw_vt, mut saw_call) = (false, false);
        for (id, p, off) in accs {
            let i = self.f.insts[id.index()];
            let ops = self.f.inst_raw_operands(&i);
            match i.op {
                Opcode::Store if i.flags == InstFlags::NONE && ops[0] == p.raw() => {
                    if self.f.inst_links[id.index()].block == store_bb
                        && (off == buf_off + 8 || off + 8 == buf_off)
                        && let Some((did, 0)) = resolve_rodata_ptr(self.f, ValueId::new(ops[1]))
                        && is_str_write_vtable(self.m, did)
                    { saw_vt = true; }
                }
                Opcode::Load | Opcode::Memset if i.flags == InstFlags::NONE && ops[0] == p.raw() => {}
                Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Call | Opcode::Invoke if off == 0 && direct_call(self.f, i).is_some() => {
                    out.push(id); saw_call = true;
                }
                _ => return false,
            }
        }
        saw_vt && saw_call
    }

    fn find_moveouts(&self, slot: SlotId, st: &SlotInfo) -> Vec<MoveOut> {
        let f = self.f;
        let mut out = Vec::new();
        for &cid in &st.cap_loads {
            let cv = f.insts[cid.index()].result;
            let [cs] = users(&self.uses, cv) else { continue };
            let csi = f.insts[cs.index()];
            let cops = f.inst_raw_operands(&csi);
            if csi.op != Opcode::Store || csi.flags != InstFlags::NONE || cops[1] != cv.raw() { continue; }
            let dst0 = ValueId::new(cops[0]);
            if slot_and_const_offset(f, dst0).is_some_and(|(s, _)| s == slot) { continue; }
            let bb = f.inst_links[cid.index()].block;
            let Some((pid, pv)) = st.ptr_loads.iter().find_map(|&pid| {
                if f.inst_links[pid.index()].block != bb { return None; }
                let pv = f.insts[pid.index()].result;
                let [ps] = users(&self.uses, pv) else { return None };
                let psi = f.insts[ps.index()];
                let pops = f.inst_raw_operands(&psi);
                (psi.op == Opcode::Store && psi.flags == InstFlags::NONE && pops[1] == pv.raw()
                    && ptr_diff(f, dst0, ValueId::new(pops[0])) == Some(8)).then_some((pid, pv))
            }) else { continue };
            let Some(lid) = st.len_loads.iter().copied().find(|&lid| {
                f.inst_links[lid.index()].block == bb && users(&self.uses, f.insts[lid.index()].result).iter().any(|&ls| {
                    let lsi = f.insts[ls.index()];
                    let lops = f.inst_raw_operands(&lsi);
                    lsi.op == Opcode::Store && lsi.flags == InstFlags::NONE
                        && lops[1] == f.insts[lid.index()].result.raw()
                        && ptr_diff(f, dst0, ValueId::new(lops[0])) == Some(16)
                })
            }) else { continue };
            let ord: Vec<InstId> = f.block_insts(bb).filter(|x| *x == cid || *x == pid || *x == lid).collect();
            if ord.len() != 3 { continue; }
            let (anchor, last_load) = (ord[0], ord[2]);
            let mut cur = f.inst_links[anchor.index()].next;
            let mut ok = true;
            while cur.is_valid() && cur != last_load {
                if st.barriers.contains(&cur) { ok = false; break; }
                cur = f.inst_links[cur.index()].next;
            }
            if ok { out.push(MoveOut { anchor, last_load, cap_val: cv, ptr_val: pv }); }
        }
        out
    }

    fn fresh(&self, st: &SlotInfo, v: ValueId, at: InstId) -> bool {
        let f = self.f;
        let Some(meta) = f.value_meta(v) else { return false };
        if meta.flags.contains(ValueFlags::IS_PARAM) { return false; }
        let start = InstId::new(meta.def);
        let (db, ub) = (f.inst_links[start.index()].block, f.inst_links[at.index()].block);
        if db == ub {
            let mut cur = f.inst_links[at.index()].prev;
            while cur.is_valid() {
                if cur == start { return true; }
                if st.barriers.contains(&cur) { return false; }
                cur = f.inst_links[cur.index()].prev;
            }
            return false;
        }
        if !self.dom.dominates(db, ub) { return false; }
        let scan = |mut cur: InstId, fwd: bool| {
            while cur.is_valid() {
                if st.barriers.contains(&cur) { return false; }
                cur = if fwd { f.inst_links[cur.index()].next } else { f.inst_links[cur.index()].prev };
            }
            true
        };
        if (st.barrier_bbs.contains(&ub) && !scan(f.inst_links[at.index()].prev, false))
            || (st.barrier_bbs.contains(&db) && !scan(f.inst_links[start.index()].next, true))
        { return false; }
        let (mut vis, mut work) = (FxHashSet::default(), Vec::new());
        for &p in self.cfg.preds(ub) { if p != db && vis.insert(p) { work.push(p); } }
        while let Some(b) = work.pop() {
            if st.barrier_bbs.contains(&b) { return false; }
            for &p in self.cfg.preds(b) { if p != db && vis.insert(p) { work.push(p); } }
        }
        true
    }

    fn safe_buf_call(&self, cid: FuncId, args: &[u32], v: ValueId, i: Inst) -> bool {
        if read_use(self.m, self.f, &i, v) { return true; }
        if let Some(ext) = self.m.extern_func(cid) {
            let c = ext.name.strip_prefix('_').unwrap_or(&ext.name);
            let ok = |k: usize| match c {
                "memcmp" | "bcmp" | "strcmp" | "strncmp" => k <= 1,
                "strlen" | "strnlen" => k == 0,
                "memcpy" | "memmove" => k == 1 || (k == 0 && (!i.result.is_valid() || users(&self.uses, i.result).is_empty())),
                "memset" => k == 0 && (!i.result.is_valid() || users(&self.uses, i.result).is_empty()),
                _ => heap_opt_ext::is_known_nocapture_extern(self.m, cid, k),
            };
            return !ext.sig.variadic && args.iter().enumerate().all(|(k, &a)| a != v.raw() || ok(k));
        }
        args.iter().enumerate().all(|(k, &a)| {
            a != v.raw() || check_callee_does_not_capture_param(self.m, self.s, cid, k)
                || self.effects.and_then(|e| e.get(&cid)).is_some_and(|e| e.nocapture_params.get(k) == Some(&true))
        })
    }

    fn check_cap_guard(&self, st: &mut SlotInfo, cap: ValueId, uid: InstId, allow_grow: bool) -> bool {
        let f = self.f;
        let inst = f.insts[uid.index()];
        let (is_drop, need_val, need_const, cmp_id, side) = match inst.op {
            Opcode::ICmp => {
                let ops = f.inst_raw_operands(&inst);
                let other = ValueId::new(ops[usize::from(ops[0] == cap.raw())]);
                if other == cap { return false; }
                let Some(eq_side) = ICmpPred::from_u16(inst.aux).and_then(|p| match p {
                    ICmpPred::Eq => Some(1usize), ICmpPred::Ne => Some(2), _ => None,
                }) else { return false };
                if int(f, other.raw()) == Some(0) { (true, None, None, uid, 3 - eq_side) }
                else if allow_grow && st.lens.contains(&other) { (false, None, Some(1u128), uid, eq_side) }
                else { return false; }
            }
            Opcode::Sub if allow_grow => {
                let ops = f.inst_raw_operands(&inst);
                if ops.len() < 2 || ops[0] != cap.raw() || !st.lens.contains(&ValueId::new(ops[1])) { return false; }
                let [cmp_id] = users(&self.uses, inst.result) else { return false };
                let cmp = f.insts[cmp_id.index()];
                if cmp.op != Opcode::ICmp { return false; }
                let cops = f.inst_raw_operands(&cmp);
                let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                let Some(pred) = ICmpPred::from_u16(cmp.aux) else { return false };
                let sp = inst.result;
                let (nv, nc, s) = if lhs == sp {
                    match pred {
                        ICmpPred::Ult => (Some(rhs), None, 1), ICmpPred::Uge => (Some(rhs), None, 2),
                        ICmpPred::Ule => (None, int(f, rhs.raw()).and_then(|c| c.checked_add(1)), 1),
                        ICmpPred::Ugt => (None, int(f, rhs.raw()).and_then(|c| c.checked_add(1)), 2),
                        ICmpPred::Eq if int(f, rhs.raw()) == Some(0) => (None, Some(1), 1),
                        ICmpPred::Ne if int(f, rhs.raw()) == Some(0) => (None, Some(1), 2),
                        _ => return false,
                    }
                } else if rhs == sp {
                    match pred {
                        ICmpPred::Ugt => (Some(lhs), None, 1), ICmpPred::Ule => (Some(lhs), None, 2),
                        ICmpPred::Uge => (None, int(f, lhs.raw()).and_then(|c| c.checked_add(1)), 1),
                        ICmpPred::Ult => (None, int(f, lhs.raw()).and_then(|c| c.checked_add(1)), 2),
                        ICmpPred::Eq if int(f, lhs.raw()) == Some(0) => (None, Some(1), 1),
                        ICmpPred::Ne if int(f, lhs.raw()) == Some(0) => (None, Some(1), 2),
                        _ => return false,
                    }
                } else { return false; };
                if nv.is_none() && nc.is_none() { return false; }
                (false, nv, nc, *cmp_id, s)
            }
            _ => return false,
        };
        let [br] = users(&self.uses, f.insts[cmp_id.index()].result) else { return false };
        let term = f.insts[br.index()];
        if term.op != Opcode::Branch || !self.fresh(st, cap, *br) { return false; }
        let arms = f.inst_raw_operands(&term);
        let (cold, raw_join) = (BlockId::new(arms[side]), BlockId::new(arms[3 - side]));
        let br_bb = f.inst_links[br.index()].block;
        if cold == raw_join || self.cfg.preds(cold) != [br_bb] { return false; }
        let (join, bypass_pred) = if is_drop
            && self.cfg.preds(raw_join) == [br_bb]
            && let Some(tgt) = pure_jump_trampoline_target(f, raw_join)
            && tgt != cold
            && tgt != br_bb
        {
            (tgt, raw_join)
        } else {
            (raw_join, br_bb)
        };
        let mut found = None;
        for iid in f.block_insts(cold) {
            let i = f.insts[iid.index()];
            match i.op {
                Opcode::Call | Opcode::Invoke => {
                    let Some(&act) = st.sites.get(&iid) else { return false };
                    let args = call_arg_slice(f, &i);
                    let ok = match (is_drop, act) {
                        (true, Act::Drop | Act::Free(_)) => true,
                        (false, Act::Grow) => need_const == Some(1),
                        (false, Act::Reserve) if args.len() >= 3 => {
                            need_val.is_some_and(|nv| ValueId::new(args[2]) == nv)
                                || need_const.is_some_and(|nc| int(f, args[2]) == Some(nc))
                        }
                        _ => false,
                    };
                    if !ok || found.replace(iid).is_some() { return false; }
                }
                Opcode::Jump | Opcode::ConstInt | Opcode::ConstZero | Opcode::AddrOfSlot
                | Opcode::PtrOffset | Opcode::Bitcast | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Load if st.slot_accs.contains(&iid) => {}
                _ => return false,
            }
        }
        if found.is_none() { return false; }
        let end = f.insts[f.blocks[cold.index()].last_inst.index()];
        let tgt = match end.op {
            Opcode::Jump => BlockId::new(f.inst_raw_operands(&end)[0]),
            Opcode::Invoke => {
                let eops = f.inst_raw_operands(&end);
                let (n, u) = (BlockId::new(eops[0]), BlockId::new(eops[1]));
                if u == join || u == cold || u == n { return false; }
                n
            }
            _ => return false,
        };
        if tgt != join {
            if is_drop { return false; }
            let jlast = f.blocks[join.index()].last_inst;
            if !jlast.is_valid() || f.insts[jlast.index()].op != Opcode::Branch { return false; }
            if !f.terminator_succs(&f.insts[jlast.index()]).contains(&tgt) { return false; }
        } else {
            for iid in f.block_insts(join) {
                let phi = &f.insts[iid.index()];
                if phi.op != Opcode::Phi { break; }
                let incs = f.phi_incomings(phi);
                let vb = incs.iter().find(|x| x.0 == bypass_pred).map(|x| x.1);
                let vc = incs.iter().find(|x| x.0 == cold).map(|x| x.1);
                if is_drop && (vb.is_none() || vb != vc) { return false; }
            }
        }
        if is_drop { st.zero_edges.insert((bypass_pred, join)); }
        true
    }

    fn verify_exits(&self, init_bb: BlockId, starts: &[(BlockId, Option<InstId>)], st: &SlotInfo, req_rel: bool) -> bool {
        let f = self.f;
        let mut vis: FxHashSet<(BlockId, bool)> = FxHashSet::default();
        let mut q: VecDeque<(BlockId, Option<InstId>, bool)> = VecDeque::new();
        for &(bb, after) in starts { q.push_back((bb, after, false)); }
        while let Some((bb, start_inst, mut rel)) = q.pop_front() {
            if start_inst.is_none() && !vis.insert((bb, rel)) { continue; }
            let mut cur = start_inst.unwrap_or(f.blocks[bb.index()].first_inst);
            while cur.is_valid() {
                if rel {
                    if st.slot_accs.contains(&cur) { return false; }
                } else if st.release_insts.contains(&cur) {
                    rel = true;
                }
                cur = f.inst_links[cur.index()].next;
            }
            let last = f.blocks[bb.index()].last_inst;
            if last.is_invalid() { continue; }
            let term = f.insts[last.index()];
            match term.op {
                Opcode::Return | Opcode::Resume | Opcode::TailCall => { if req_rel && !rel { return false; } }
                Opcode::CleanupRet => {
                    let succs = f.terminator_succs(&term);
                    if succs.is_empty() {
                        if req_rel && !rel { return false; }
                    } else {
                        for succ in succs {
                            if succ == init_bb {
                                if req_rel && !rel { return false; }
                            } else {
                                let nrel = rel || st.zero_edges.contains(&(bb, succ));
                                if !vis.contains(&(succ, nrel)) { q.push_back((succ, None, nrel)); }
                            }
                        }
                    }
                }
                Opcode::Trap | Opcode::Unreachable => {}
                _ => for succ in f.terminator_succs(&term) {
                    if succ == init_bb {
                        if req_rel && !rel { return false; }
                    } else {
                        let nrel = rel || st.zero_edges.contains(&(bb, succ));
                        if !vis.contains(&(succ, nrel)) { q.push_back((succ, None, nrel)); }
                    }
                },
            }
        }
        true
    }

    fn analyze_slot(&self, slot: SlotId) -> Option<Plan> {
        let f = self.f;
        let sl = f.slots.get(slot.index())?;
        if sl.scalable || sl.size != 24 || sl.align < 8 { return None; }
        let accs = slot_accs(f, &self.live, &self.uses, slot)?;
        let init = self.find_init(&accs)?;
        if self.cleanup_pads.iter().any(|&cp_bb| self.dom.dominates(cp_bb, init.bb)) {
            return None;
        }
        let mut st = SlotInfo::default();
        for &id in &init.insts { st.barriers.insert(id); st.barrier_bbs.insert(f.inst_links[id.index()].block); }
        let (mut fmt_calls, mut fmt_stores, mut moves) = (Vec::new(), FxHashSet::default(), Vec::new());
        let (mut has_grow, mut byte_layout, mut len_stores) = (false, false, false);
        for &(id, p, off) in &accs {
            if init.insts.contains(&id) { continue; }
            let i = f.insts[id.index()];
            if matches!(i.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) { continue; }
            st.slot_accs.insert(id);
            let ops = f.inst_raw_operands(&i);
            match i.op {
                Opcode::Load if i.flags == InstFlags::NONE && ops[0] == p.raw() && matches!(off, 0 | 8 | 16)
                    && matches!(f.value_type(i.result), Some(ty) if (off == 8 && matches!(ty, PTR | WORD)) || (off != 8 && ty == WORD)) =>
                {
                    match off {
                        0 => st.cap_loads.push(id),
                        8 => st.ptr_loads.push(id),
                        _ => { st.len_loads.push(id); st.lens.insert(i.result); }
                    }
                }
                Opcode::Store if i.flags == InstFlags::NONE && ops[0] == p.raw() && off == 16 && f.value_type(ValueId::new(ops[1])) == Some(WORD) => {
                    len_stores = true;
                }
                Opcode::Store if i.flags == InstFlags::NONE && ops[1] == p.raw() && off == 0 => {
                    let (fs, bo) = slot_and_const_offset(f, ValueId::new(ops[0]))?;
                    if fs == slot || !self.check_fmt_slot(fs, bo, f.inst_links[id.index()].block, &mut fmt_calls) { return None; }
                    fmt_stores.insert(id);
                }
                Opcode::Memcpy if i.flags == InstFlags::NONE && off == 0 && ops[1] == p.raw() && ops[0] != p.raw() && int(f, ops[2]) == Some(24) => {
                    moves.push(id); st.release_insts.insert(id);
                    st.barriers.insert(id); st.barrier_bbs.insert(f.inst_links[id.index()].block);
                }
                Opcode::Call | Opcode::Invoke if off == 0 => {
                    let (cid, in_cleanup) = direct_call_allow_cleanup(f, i)?;
                    let args = call_arg_slice(f, &i);
                    if !i.result.is_valid() && args == [p.raw()] && is_bytes_drop(self.m, self.s, cid, 1) {
                        st.sites.insert(id, Act::Drop); st.release_insts.insert(id); byte_layout = true;
                        st.barriers.insert(id); st.barrier_bbs.insert(f.inst_links[id.index()].block);
                    } else if !in_cleanup && !i.result.is_valid() && args.first() == Some(&p.raw())
                        && let Some((act, proven)) = growth_act(self.m, self.s, f, i, cid)
                    {
                        st.sites.insert(id, act); has_grow = true; byte_layout |= proven;
                        st.barriers.insert(id); st.barrier_bbs.insert(f.inst_links[id.index()].block);
                    } else if !in_cleanup && args.contains(&p.raw()) && (args.iter().any(|&a| {
                        resolve_rodata_ptr(f, ValueId::new(a)).is_some_and(|(d, o)| o == 0 && is_str_write_vtable(self.m, d))
                    }) || (args.first() == Some(&p.raw()) && self.m.func_name(cid).is_some_and(is_str_direct_write))) {
                        fmt_calls.push(id);
                    } else { return None; }
                }
                _ => return None,
            }
        }
        let scalar_moves = self.find_moveouts(slot, &st);
        let (mut mv_caps, mut mv_ptrs) = (FxHashSet::default(), FxHashSet::default());
        for mv in &scalar_moves {
            moves.push(mv.anchor); st.release_insts.insert(mv.last_load);
            mv_caps.insert(mv.cap_val); mv_ptrs.insert(mv.ptr_val);
        }
        let mut cap_vals = FxHashSet::default();
        for &cid in &st.cap_loads { cap_vals.insert(f.insts[cid.index()].result); }
        let mut work: Vec<(ValueId, ValueId)> = st.ptr_loads.iter().map(|&id| f.insts[id.index()].result)
            .filter(|v| !mv_ptrs.contains(v)).map(|v| (v, v)).collect();
        let mut free_caps = FxHashSet::default();
        while let Some((root, v)) = work.pop() {
            for &uid in users(&self.uses, v) {
                if has_grow && !self.fresh(&st, root, uid) { return None; }
                let i = f.insts[uid.index()];
                let args = call_arg_slice(f, &i);
                let first = args.first() == Some(&v.raw());
                match i.op {
                    Opcode::PtrOffset | Opcode::Bitcast if first && f.value_type(i.result) == Some(PTR) => work.push((root, i.result)),
                    Opcode::Load if first && i.flags == InstFlags::NONE => {}
                    Opcode::Store if first && args[1] != v.raw() && i.flags == InstFlags::NONE => {}
                    Opcode::Memcpy | Opcode::Memmove if i.flags == InstFlags::NONE && (first || args[1] == v.raw()) => {}
                    Opcode::Memset if first && i.flags == InstFlags::NONE => {}
                    Opcode::Call | Opcode::Invoke => {
                        let (cid, in_cleanup) = direct_call_allow_cleanup(f, i)?;
                        if root == v && first && !i.result.is_valid() && args.len() == 3
                            && classify_callee_allocator(self.m, cid) == Some(AllocatorKind::Dealloc)
                            && cap_vals.contains(&ValueId::new(args[1])) && int(f, args[2]) == Some(1)
                        {
                            free_caps.insert((ValueId::new(args[1]), uid));
                            st.sites.insert(uid, Act::Free(v)); st.release_insts.insert(uid); byte_layout = true;
                            st.barriers.insert(uid); st.barrier_bbs.insert(f.inst_links[uid.index()].block);
                        } else if in_cleanup || !self.safe_buf_call(cid, args, v, i) { return None; }
                    }
                    _ => return None,
                }
            }
        }
        for &cv in &cap_vals {
            if mv_caps.contains(&cv) { continue; }
            for &uid in users(&self.uses, cv) {
                if !free_caps.contains(&(cv, uid)) && !self.check_cap_guard(&mut st, cv, uid, has_grow && fmt_calls.is_empty()) {
                    return None;
                }
            }
        }
        if fmt_calls.is_empty() && has_grow && byte_layout && !moves.is_empty() && self.oom.is_some() {
            let next = f.inst_links[init.last.index()].next;
            if !self.verify_exits(init.bb, &[(init.bb, next.is_valid().then_some(next))], &st, false) { return None; }
            let mut sites: Vec<(InstId, Act)> = st.sites.into_iter().collect();
            sites.sort_by_key(|&(id, _)| id.raw());
            moves.sort_by_key(|id| id.raw()); moves.dedup();
            return Some(Plan::Staged { slot, init, sites, moves, caps: cap_vals });
        }
        if !fmt_calls.is_empty() && !has_grow && !len_stores {
            fmt_calls.sort_by_key(|id| id.raw()); fmt_calls.dedup();
            let first_fmt = fmt_calls.iter().copied().find(|&fc| {
                let fbb = f.inst_links[fc.index()].block;
                !f.blocks[fbb.index()].cold && st.slot_accs.iter().all(|&a| {
                    a == fc || fmt_stores.contains(&a) || dom_inst(f, &self.dom, fc, a)
                }) && fmt_calls.iter().all(|&c| c == fc || dom_inst(f, &self.dom, fc, c))
            })?;
            let fbb = f.inst_links[first_fmt.index()].block;
            let fi = f.insts[first_fmt.index()];
            let (succs, starts): (Vec<BlockId>, Vec<(BlockId, Option<InstId>)>) = if fi.op == Opcode::Invoke {
                let ops = f.inst_raw_operands(&fi);
                let (n, u) = (BlockId::new(ops[0]), BlockId::new(ops[1]));
                (vec![n, u], vec![(n, None), (u, None)])
            } else {
                let next = f.inst_links[first_fmt.index()].next;
                let last = f.blocks[fbb.index()].last_inst;
                (f.terminator_succs(&f.insts[last.index()]), vec![(fbb, next.is_valid().then_some(next))])
            };
            if reaches_no_bar(f, &succs, fbb, init.bb) || !self.verify_exits(init.bb, &starts, &st, true) { return None; }
            moves.sort_by_key(|id| id.raw()); moves.dedup();
            return Some(Plan::Prealloc { slot, first_fmt, moves, caps: cap_vals });
        }
        None
    }
}

fn new_bb(b: &mut FunctionBuilder<'_>, like: BlockId, cold: bool) -> BlockId {
    let bb = b.create_block();
    b.func_mut().blocks[bb.index()].region = b.func().blocks[like.index()].region;
    b.func_mut().blocks[bb.index()].cold = cold;
    bb
}

fn split_before_bw(f: &mut Function, bb: BlockId, iid: InstId) -> BlockId {
    let cont = split_block_before(f, bb, iid);
    for bw in &mut f.branch_weights { if bw.0 == bb { bw.0 = cont; } }
    cont
}

struct Split { head: BlockId, heap: BlockId, after: BlockId, unwind: Option<BlockId> }

fn split_site(f: &mut Function, id: InstId) -> Split {
    let head = f.inst_links[id.index()].block;
    let (heap, after) = (f.create_block(), f.create_block());
    for dst in [heap, after] {
        f.blocks[dst.index()].region = f.blocks[head.index()].region;
        f.blocks[dst.index()].cold = f.blocks[head.index()].cold;
    }
    let i = f.insts[id.index()];
    let unwind = if i.op == Opcode::Invoke {
        let mut ops = f.inst_raw_operands(&i).to_vec();
        let (norm, pad) = (BlockId::new(ops[0]), BlockId::new(ops[1]));
        rename_phi_pred(f, norm, head, after);
        rename_phi_pred(f, pad, head, heap);
        ops[0] = after.raw();
        let (os, ol) = f.push_operands(&ops);
        f.insts[id.index()].ops_start = os; f.insts[id.index()].ops_len = ol;
        append_jump(f, after, norm);
        Some(pad)
    } else {
        for bw in &mut f.branch_weights { if bw.0 == head { bw.0 = after; } }
        let mut cur = f.inst_links[id.index()].next;
        while cur.is_valid() {
            let next = f.inst_links[cur.index()].next;
            f.unlink_inst(cur); append_existing_inst(f, after, cur);
            cur = next;
        }
        let last = f.blocks[after.index()].last_inst;
        if last.is_valid() {
            for succ in f.terminator_succs(&f.insts[last.index()]) { rename_phi_pred(f, succ, head, after); }
        }
        None
    };
    f.unlink_inst(id); append_existing_inst(f, heap, id);
    if unwind.is_none() { append_jump(f, heap, after); }
    Split { head, heap, after, unwind }
}

fn replace_store_val(f: &mut Function, id: InstId, val: ValueId) {
    let mut ops = f.inst_raw_operands(&f.insts[id.index()]).to_vec();
    ops[1] = val.raw();
    let (os, ol) = f.push_operands(&ops);
    f.insts[id.index()].ops_start = os; f.insts[id.index()].ops_len = ol;
}

fn call_or_invoke(b: &mut FunctionBuilder<'_>, unw: Option<BlockId>, heap: BlockId, cid: FuncId, args: &[ValueId], ok: BlockId) {
    if let Some(pad) = unw {
        let pred = b.current_block();
        duplicate_phi_incoming(b.func_mut(), pad, heap, pred);
        b.invoke(cid, args, TypeId::VOID, ok, pad, None, None);
    } else {
        b.call(cid, args, TypeId::VOID, None, None);
        b.jump(ok);
    }
    b.switch_to_block(ok);
}

#[allow(clippy::too_many_arguments)]
fn apply_staged(f: &mut Function, slot: SlotId, init: Init, sites: Vec<(InstId, Act)>, moves: Vec<InstId>, caps: FxHashSet<ValueId>, alloc: FuncId, oom: Oom) {
    if !f.value_ranges.is_empty() { f.value_ranges.retain(|&(v, _)| !caps.contains(&v)); }
    let mut buf_s = StackSlot::new(STAGE_BUF_CAP as u32, 8);
    buf_s.name = Some(STAGE_SLOT_MARKER.into()); buf_s.addr_taken = true;
    let buf = f.create_slot(buf_s);
    if let Some(cs) = init.cap_store {
        let c = insert_const_int_before(f, cs, WORD, STAGE_BUF_CAP as u128);
        replace_store_val(f, cs, c);
    } else {
        let base = insert_slot_addr_before(f, init.ptr_store, slot);
        let c = insert_const_int_before(f, init.ptr_store, WORD, STAGE_BUF_CAP as u128);
        insert_store_before(f, init.ptr_store, base, c, 8);
    }
    let bp = insert_slot_addr_before(f, init.ptr_store, buf);
    replace_store_val(f, init.ptr_store, bp);
    let mut tmp_rv = None;
    for (id, act) in sites {
        let sp = split_site(f, id);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(sp.head);
        let base = b.addr_of_slot(slot);
        let ptr_f = offset(&mut b, base, 8);
        let cur = match act { Act::Free(p) => p, _ => b.load(ptr_f, PTR, 8) };
        let stack = b.addr_of_slot(buf);
        let inline = b.icmp(ICmpPred::Eq, cur, stack);
        if matches!(act, Act::Drop | Act::Free(_)) { b.branch(inline, sp.after, sp.heap); continue; }
        let spill = new_bb(&mut b, sp.head, false);
        b.branch(inline, spill, sp.heap);
        b.switch_to_block(spill);
        let len_f = offset(&mut b, base, 16);
        let len = b.load(len_f, WORD, 8);
        let (new_ptr, new_cap) = if let Act::Reserve = act {
            let i = b.func().insts[id.index()];
            let cid = direct_call(b.func(), i).unwrap();
            let mut args: Vec<ValueId> = call_arg_slice(b.func(), &i).iter().copied().map(ValueId::new).collect();
            let add = args[2];
            let cap_c = word(&mut b, STAGE_BUF_CAP);
            let spare = b.sub(cap_c, len);
            let fits = b.icmp(ICmpPred::Ule, add, spare);
            let grow_bb = new_bb(&mut b, sp.head, true);
            b.branch(fits, sp.after, grow_bb);
            b.switch_to_block(grow_bb);
            let sum = b.add(len, add);
            let wrap = b.icmp(ICmpPred::Ult, sum, len);
            let max = b.const_int(WORD, u128::from(u64::MAX));
            let req = b.select(wrap, max, sum);
            let dbl = word(&mut b, STAGE_BUF_CAP * 2);
            let bigger = b.icmp(ICmpPred::Ugt, req, dbl);
            let target = b.select(bigger, req, dbl);
            let tslot = *tmp_rv.get_or_insert_with(|| b.create_slot(16, 8));
            let raw = b.addr_of_slot(tslot);
            let rp = offset(&mut b, raw, 8);
            let zero = word(&mut b, 0);
            let one = word(&mut b, 1);
            let dang = b.cast(Opcode::IntToPtr, one, PTR);
            b.store(raw, zero, 8); b.store(rp, dang, 8);
            args[..3].copy_from_slice(&[raw, zero, target]);
            let ok = new_bb(&mut b, sp.head, false);
            call_or_invoke(&mut b, sp.unwind, sp.heap, cid, &args, ok);
            (b.load(rp, PTR, 8), b.load(raw, WORD, 8))
        } else {
            let bytes = word(&mut b, STAGE_BUF_CAP * 2);
            let one = word(&mut b, 1);
            let p = b.call(alloc, &[bytes, one], PTR, None, None).unwrap();
            let null = b.const_zero(PTR);
            let fail = b.icmp(ICmpPred::Eq, p, null);
            let (oom_bb, ok) = (new_bb(&mut b, sp.head, true), new_bb(&mut b, sp.head, false));
            b.branch(fail, oom_bb, ok);
            b.switch_to_block(oom_bb);
            let oargs = if oom.size_first { [bytes, one] } else { [one, bytes] };
            let unr = new_bb(&mut b, sp.head, true);
            call_or_invoke(&mut b, sp.unwind, sp.heap, oom.fid, &oargs, unr);
            b.unreachable();
            b.switch_to_block(ok);
            (p, bytes)
        };
        b.memcpy(new_ptr, stack, len, 1, false);
        b.store(ptr_f, new_ptr, 8); b.store(base, new_cap, 8);
        b.jump(sp.after);
    }
    for anchor in moves {
        let mbb = f.inst_links[anchor.index()].block;
        let cont = split_before_bw(f, mbb, anchor);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(mbb);
        let base = b.addr_of_slot(slot);
        let (ptr_f, len_f) = (offset(&mut b, base, 8), offset(&mut b, base, 16));
        let cur = b.load(ptr_f, PTR, 8);
        let stack = b.addr_of_slot(buf);
        let inline = b.icmp(ICmpPred::Eq, cur, stack);
        let chk = new_bb(&mut b, mbb, false);
        b.branch(inline, chk, cont);
        b.switch_to_block(chk);
        let len = b.load(len_f, WORD, 8);
        let zero = word(&mut b, 0);
        let is_z = b.icmp(ICmpPred::Eq, len, zero);
        let (empty_bb, alloc_bb) = (new_bb(&mut b, mbb, false), new_bb(&mut b, mbb, false));
        b.branch(is_z, empty_bb, alloc_bb);
        b.switch_to_block(empty_bb);
        let one0 = word(&mut b, 1);
        let dang = b.cast(Opcode::IntToPtr, one0, PTR);
        b.store(base, zero, 8); b.store(ptr_f, dang, 8);
        b.jump(cont);
        b.switch_to_block(alloc_bb);
        let one = word(&mut b, 1);
        let hp = b.call(alloc, &[len, one], PTR, None, None).unwrap();
        let null = b.const_zero(PTR);
        let fail = b.icmp(ICmpPred::Eq, hp, null);
        let (oom_bb, cp_bb) = (new_bb(&mut b, mbb, true), new_bb(&mut b, mbb, false));
        b.branch(fail, oom_bb, cp_bb);
        b.switch_to_block(oom_bb);
        let oargs = if oom.size_first { [len, one] } else { [one, len] };
        b.call(oom.fid, &oargs, TypeId::VOID, None, None);
        b.unreachable();
        b.switch_to_block(cp_bb);
        b.memcpy(hp, stack, len, 1, false);
        b.store(base, len, 8); b.store(ptr_f, hp, 8);
        b.jump(cont);
    }
}

fn apply_prealloc(f: &mut Function, slot: SlotId, first_fmt: InstId, moves: Vec<InstId>, caps: FxHashSet<ValueId>, alloc: FuncId, dealloc: Option<FuncId>) {
    if !f.value_ranges.is_empty() { f.value_ranges.retain(|&(v, _)| !caps.contains(&v)); }
    let cbb = f.inst_links[first_fmt.index()].block;
    let tail = split_before_bw(f, cbb, first_fmt);
    {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(cbb);
        let cap_c = word(&mut b, PREALLOC_CAP);
        let one = word(&mut b, 1);
        let bp = b.call(alloc, &[cap_c, one], PTR, None, None).unwrap();
        let null = b.const_zero(PTR);
        let is_null = b.icmp(ICmpPred::Eq, bp, null);
        let st_bb = new_bb(&mut b, cbb, false);
        b.branch(is_null, tail, st_bb);
        b.switch_to_block(st_bb);
        let base = b.addr_of_slot(slot);
        let ptr_f = offset(&mut b, base, 8);
        b.store(base, cap_c, 8); b.store(ptr_f, bp, 8);
        b.jump(tail);
    }
    if let Some(free_fid) = dealloc {
        for anchor in moves {
            let mbb = f.inst_links[anchor.index()].block;
            let cont = split_before_bw(f, mbb, anchor);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(mbb);
            let base = b.addr_of_slot(slot);
            let len_f = offset(&mut b, base, 16);
            let len = b.load(len_f, WORD, 8);
            let zero = word(&mut b, 0);
            let is_z = b.icmp(ICmpPred::Eq, len, zero);
            let chk = new_bb(&mut b, mbb, true);
            b.branch(is_z, chk, cont);
            b.switch_to_block(chk);
            let cap = b.load(base, WORD, 8);
            let has_c = b.icmp(ICmpPred::Ne, cap, zero);
            let fr = new_bb(&mut b, mbb, true);
            b.branch(has_c, fr, cont);
            b.switch_to_block(fr);
            let ptr_f = offset(&mut b, base, 8);
            let p = b.load(ptr_f, PTR, 8);
            let one = word(&mut b, 1);
            b.call(free_fid, &[p, cap, one], TypeId::VOID, None, None);
            let dang = b.cast(Opcode::IntToPtr, one, PTR);
            b.store(base, zero, 8); b.store(ptr_f, dang, 8);
            b.jump(cont);
        }
    }
}

pub(super) fn run(f: &mut Function, m: &Module, summary: Option<&HeapOptSummary>, effects: Option<&FxHashMap<FuncId, FnEffectSummary>>) -> bool {
    if !matches!(m.target.arch, Arch::AArch64 | Arch::X86_64) || f.blocks.is_empty() || f.aux_calls.is_empty() || f.meta.cold {
        return false;
    }
    if f.slots.iter().fold(0u32, |a, s| a.saturating_add(s.size)) >= 8192 { return false; }
    // Fast pre-filter: every eligible `String` slot is a 24B `align >= 8` slot with a non-cold
    // dangling-pointer (`ptr = 1`) store at offset 8. Avoids `CfgInfo`/`DomTree`/`Uses` on ~99.5% of functions.
    let mut cand_slots: Vec<SlotId> = Vec::new();
    for (bi, blk) in f.blocks.iter().enumerate() {
        if blk.cold { continue; }
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let i = f.insts[iid.index()];
            if i.op == Opcode::Store && i.flags == InstFlags::NONE {
                let ops = f.inst_raw_operands(&i);
                if ops.len() >= 2
                    && const_dangling_ptr_align(f, ValueId::new(ops[1])) == Some(1)
                    && let Some((sl, 8)) = slot_and_const_offset(f, ValueId::new(ops[0]))
                    && let Some(info) = f.slots.get(sl.index())
                    && !info.scalable && info.size == 24 && info.align >= 8
                    && !cand_slots.contains(&sl)
                {
                    cand_slots.push(sl);
                }
            }
        }
    }
    if cand_slots.is_empty() { return false; }
    let Some(alloc) = find_alloc_fn(m, summary, true) else { return false };
    let dealloc = find_alloc_fn(m, summary, false);
    let oom = match summary {
        Some(s) => s.format.oom.map(|(fid, size_first)| Oom { fid, size_first }),
        None => find_oom(m),
    };
    let mut done = FxHashSet::default();
    let mut changed = false;
    for _ in 0..MAX_SLOTS_PER_FUNC {
        let live = collect_live_insts(f);
        let mut cleanup_pads = Vec::new();
        for &id in &live {
            let op = f.insts[id.index()].op;
            if matches!(op, Opcode::CatchSwitch | Opcode::CatchPad | Opcode::CatchRet) {
                return changed;
            }
            if op == Opcode::CleanupPad {
                cleanup_pads.push(f.inst_links[id.index()].block);
            }
        }
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let ctx = Ctx { f, m, s: summary, effects, live, cleanup_pads, uses: uses(f), cfg, dom, oom };
        let next = cand_slots.iter().copied()
            .filter(|s| !done.contains(s))
            .find_map(|s| ctx.analyze_slot(s));
        let Some(plan) = next else { break };
        match plan {
            Plan::Staged { slot, init, sites, moves, caps } => {
                done.insert(slot);
                apply_staged(f, slot, init, sites, moves, caps, alloc, oom.unwrap());
            }
            Plan::Prealloc { slot, first_fmt, moves, caps } => {
                done.insert(slot);
                apply_prealloc(f, slot, first_fmt, moves, caps, alloc, dealloc);
            }
        }
        changed = true;
    }
    if changed {
        let _ = prune_dead_blocks_and_eh_pads(f);
        f.recompute_cfg();
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::FormatOptPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use std::cell::RefCell;
    use wz_ir::{
        AllocId, CallingConv, DataReloc, ExternAction, InterpConfig, InterpError, InterpStatus,
        InterpValue, Interpreter, Linkage, ModuleBuilder, ShadowMemory, Signature,
        TargetSpec, verify_module,
    };
    use wz_target::OptLevel;

    const DROP_STR: &str = "_RINvNtCsfPyaJjaLHKj_4core3ptr9drop_glueNtNtCs2W0zrHI5lMA_5alloc6string6StringE";
    const RESERVE: &str = "_RNvMs8_NtCs2W0zrHI5lMA_5alloc7raw_vecNtB5_11RawVecInner21do_reserve_and_handle";
    const WRITE_STR: &str = "_RNvXs15_NtCs2W0zrHI5lMA_5alloc6stringNtB6_6StringNtNtCsfPyaJjaLHKj_4core3fmt5Write9write_str";
    const WRITE_CHAR: &str = "_RNvXs15_NtCs2W0zrHI5lMA_5alloc6stringNtB6_6StringNtNtCsfPyaJjaLHKj_4core3fmt5Write10write_char";
    const WRITE_FMT: &str = "_RNvYNtNtCs2W0zrHI5lMA_5alloc6string6StringNtNtCsfPyaJjaLHKj_4core3fmt5Write9write_fmtCskDAlKknf23V_10systems100";

    #[derive(Clone, Default)]
    struct Stats { allocs: usize, reallocs: usize, deallocs: usize, live: FxHashMap<AllocId, usize> }
    thread_local! { static HEAP: RefCell<Stats> = RefCell::new(Stats::default()); }

    fn h_alloc(mem: &mut ShadowMemory, a: &[InterpValue]) -> Result<ExternAction, InterpError> {
        let (InterpValue::Int { bits: sz, .. }, InterpValue::Int { bits: al, .. }) = (&a[0], &a[1]) else { panic!() };
        assert!(*sz > 0);
        let p = mem.alloc_external(&vec![0u8; *sz as usize], (*al as u32).max(1), true);
        HEAP.with(|h| { let mut h = h.borrow_mut(); h.allocs += 1; h.live.insert(p.alloc.unwrap(), *sz as usize); });
        Ok(ExternAction::Return(vec![InterpValue::Ptr(p)]))
    }
    fn h_realloc(mem: &mut ShadowMemory, a: &[InterpValue]) -> Result<ExternAction, InterpError> {
        let (InterpValue::Ptr(op), InterpValue::Int { bits: os, .. }, InterpValue::Int { bits: al, .. }, InterpValue::Int { bits: ns, .. }) = (&a[0], &a[1], &a[2], &a[3]) else { panic!() };
        let oid = op.alloc.expect("realloc on non-heap ptr");
        let old = mem.read_alloc_bytes(oid).unwrap().to_vec();
        let mut buf = vec![0u8; *ns as usize];
        let n = (*os as usize).min(*ns as usize).min(old.len());
        buf[..n].copy_from_slice(&old[..n]);
        let np = mem.alloc_external(&buf, (*al as u32).max(1), true);
        HEAP.with(|h| {
            let mut h = h.borrow_mut();
            assert_eq!(h.live.remove(&oid), Some(*os as usize), "realloc invalid/stack ptr");
            h.reallocs += 1; h.live.insert(np.alloc.unwrap(), *ns as usize);
        });
        Ok(ExternAction::Return(vec![InterpValue::Ptr(np)]))
    }
    fn h_dealloc(_: &mut ShadowMemory, a: &[InterpValue]) -> Result<ExternAction, InterpError> {
        let (InterpValue::Ptr(p), InterpValue::Int { bits: sz, .. }) = (&a[0], &a[1]) else { panic!() };
        let id = p.alloc.expect("dealloc on null/dangling");
        HEAP.with(|h| {
            let mut h = h.borrow_mut();
            assert_eq!(h.live.remove(&id), Some(*sz as usize), "dealloc invalid/stack ptr");
            h.deallocs += 1;
        });
        Ok(ExternAction::Return(vec![]))
    }
    fn h_oom(_: &mut ShadowMemory, _: &[InterpValue]) -> Result<ExternAction, InterpError> {
        Err(InterpError::InvalidRuntimeState("oom".into()))
    }

    fn build_staged_fixture() -> (Module, FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc = mb.declare_extern("__rust_alloc", Signature::new(vec![WORD, WORD], vec![PTR], CallingConv::C));
        let realloc = mb.declare_extern("__rust_realloc", Signature::new(vec![PTR, WORD, WORD, WORD], vec![PTR], CallingConv::C));
        let dealloc = mb.declare_extern("__rust_dealloc", Signature::new(vec![PTR, WORD, WORD], vec![], CallingConv::C));
        let _oom = mb.declare_extern("__rust_alloc_error_handler", Signature::new(vec![WORD, WORD], vec![], CallingConv::C));
        let chunk = mb.add_data("chunk", 1, DataSection::Rodata, b"ab12".to_vec());
        let drop_fn = mb.declare_function(DROP_STR, vec![PTR], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(drop_fn);
            b.func_mut().meta.linkage = Linkage::Internal;
            let [b0, b_free, b_done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let p = b.param(0); let cap = b.load(p, WORD, 8); let z = word(&mut b, 0);
            let nz = b.icmp(ICmpPred::Ne, cap, z); b.branch(nz, b_free, b_done);
            b.switch_to_block(b_free);
            let dp = offset(&mut b, p, 8); let buf = b.load(dp, PTR, 8); let one = word(&mut b, 1);
            b.call(dealloc, &[buf, cap, one], TypeId::VOID, None, None); b.jump(b_done);
            b.switch_to_block(b_done); b.ret(&[]); b.finish();
        }
        let reserve = mb.declare_function(RESERVE, vec![PTR, WORD, WORD, WORD, WORD], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(reserve);
            b.func_mut().meta.linkage = Linkage::Internal;
            let [b0, b_grow, b_a, b_r, b_st, b_ret] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let (rv, len, add) = (b.param(0), b.param(1), b.param(2));
            let cap = b.load(rv, WORD, 8); let req = b.add(len, add);
            let ok = b.icmp(ICmpPred::Uge, cap, req); b.branch(ok, b_ret, b_grow);
            b.switch_to_block(b_grow);
            let (z, one, c8, c2) = (word(&mut b, 0), word(&mut b, 1), word(&mut b, 8), word(&mut b, 2));
            let dbl = b.mul(cap, c2); let gt8 = b.icmp(ICmpPred::Ugt, dbl, c8); let m1 = b.select(gt8, dbl, c8);
            let gtm = b.icmp(ICmpPred::Ugt, req, m1); let ncap = b.select(gtm, req, m1);
            let is_z = b.icmp(ICmpPred::Eq, cap, z); b.branch(is_z, b_a, b_r);
            b.switch_to_block(b_a);
            let pa = b.call(alloc, &[ncap, one], PTR, None, None).unwrap(); b.jump(b_st);
            b.switch_to_block(b_r);
            let pp = offset(&mut b, rv, 8); let oldp = b.load(pp, PTR, 8);
            let pr = b.call(realloc, &[oldp, cap, one, ncap], PTR, None, None).unwrap(); b.jump(b_st);
            b.switch_to_block(b_st);
            let (_, np) = b.phi(PTR, &[(b_a, pa), (b_r, pr)]);
            let pp2 = offset(&mut b, rv, 8); b.store(rv, ncap, 8); b.store(pp2, np, 8); b.jump(b_ret);
            b.switch_to_block(b_ret); b.ret(&[]); b.finish();
        }
        let id = mb.declare_function("fmt_staged", vec![PTR, WORD], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(id);
            let [entry, lp, grow_b, wr, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (out, n) = (b.param(0), b.param(1));
            let (z, one, c4) = (word(&mut b, 0), word(&mut b, 1), word(&mut b, 4));
            let slot = b.create_slot(24, 8);
            let base = b.addr_of_slot(slot);
            let (pf, lf) = (offset(&mut b, base, 8), offset(&mut b, base, 16));
            let dang = b.cast(Opcode::IntToPtr, one, PTR);
            b.store(base, z, 8); b.store(pf, dang, 8); b.store(lf, z, 8);
            let src = b.addr_of_data(chunk);
            b.jump(lp);
            b.switch_to_block(lp);
            let (ip, i) = b.phi(WORD, &[(entry, z)]);
            let more = b.icmp(ICmpPred::Ult, i, n);
            b.branch(more, grow_b, done);
            b.switch_to_block(grow_b);
            let cur_len = b.load(lf, WORD, 8);
            let cur_cap = b.load(base, WORD, 8);
            let spare = b.sub(cur_cap, cur_len);
            let need = b.icmp(ICmpPred::Ult, spare, c4);
            let do_res = b.create_block();
            b.branch(need, do_res, wr);
            b.switch_to_block(do_res);
            b.call(reserve, &[base, cur_len, c4, one, one], TypeId::VOID, None, None);
            b.jump(wr);
            b.switch_to_block(wr);
            let p = b.load(pf, PTR, 8);
            let dst = b.ptr_offset(p, cur_len);
            b.memcpy(dst, src, c4, 1, false);
            let nl = b.add(cur_len, c4);
            b.store(lf, nl, 8);
            let ni = b.add(i, one);
            b.add_phi_incoming(ip, wr, ni);
            b.jump(lp);
            b.switch_to_block(done);
            let c24 = word(&mut b, 24);
            b.memcpy(out, base, c24, 8, false);
            b.ret(&[]);
            b.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, id)
    }

    #[test]
    fn staged_to_string_eliminates_reallocs_and_matches_bytes() {
        let (mut m, id) = build_staged_fixture();
        let orig = m.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, m.target));
        pipe.add_function_pass(FormatOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        assert!(m.defined_func(id).unwrap().slots.iter().any(|s| s.name.as_deref() == Some(STAGE_SLOT_MARKER)));

        let run_case = |mod_ref: &Module, n: u64| -> (Vec<u8>, usize, usize) {
            HEAP.set(Stats::default());
            let mut vm = Interpreter::new(mod_ref, InterpConfig::default());
            vm.register_extern("__rust_alloc", h_alloc);
            vm.register_extern("__rust_realloc", h_realloc);
            vm.register_extern("__rust_dealloc", h_dealloc);
            vm.register_extern("__rust_alloc_error_handler", h_oom);
            let out_p = vm.memory_mut().alloc_external(&[0u8; 24], 8, true);
            assert!(matches!(
                vm.run(id, &[InterpValue::Ptr(out_p), InterpValue::i64(n as i64)]).unwrap().status,
                InterpStatus::Returned(_)
            ));
            let hdr = vm.memory().read_alloc_bytes(out_p.alloc.unwrap()).unwrap().to_vec();
            let cap = u64::from_le_bytes(hdr[0..8].try_into().unwrap()) as usize;
            let len = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
            assert_eq!(len, (n as usize) * 4);
            let st = HEAP.with(|h| h.borrow().clone());
            let bytes = if len == 0 {
                assert_eq!(cap, 0);
                assert!(st.live.is_empty());
                Vec::new()
            } else {
                assert_eq!(st.live.len(), 1);
                let (&alloc_id, _) = st.live.iter().next().unwrap();
                vm.memory().read_alloc_bytes(alloc_id).unwrap()[..len].to_vec()
            };
            (bytes, st.allocs, st.reallocs)
        };

        for n in [0u64, 1, 6, 16, 17, 30] {
            let (b_orig, _, _) = run_case(&orig, n);
            let (b_opt, allocs, reallocs) = run_case(&m, n);
            assert_eq!(b_orig, b_opt, "n={n}");
            if n == 0 {
                assert_eq!((allocs, reallocs), (0, 0));
            } else if n <= 16 {
                assert_eq!((allocs, reallocs), (1, 0), "n={n}");
            }
        }
    }

    #[test]
    fn prealloc_for_string_vtable_fmt_frees_empty_and_skips_realloc() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let _alloc = mb.declare_extern("__rust_alloc", Signature::new(vec![WORD, WORD], vec![PTR], CallingConv::C));
        let _dealloc = mb.declare_extern("__rust_dealloc", Signature::new(vec![PTR, WORD, WORD], vec![], CallingConv::C));
        let ws = mb.declare_extern(WRITE_STR, Signature::new(vec![PTR, PTR, WORD], vec![TypeId::I1], CallingConv::Rust));
        let wc = mb.declare_extern(WRITE_CHAR, Signature::new(vec![PTR, TypeId::I32], vec![TypeId::I1], CallingConv::Rust));
        let wf = mb.declare_extern(WRITE_FMT, Signature::new(vec![PTR, PTR], vec![TypeId::I1], CallingConv::Rust));
        let disp = mb.declare_extern("display_fmt", Signature::new(vec![PTR, PTR], vec![TypeId::I1], CallingConv::Rust));
        let mut vt_bytes = vec![0u8; 48];
        vt_bytes[8..16].copy_from_slice(&24u64.to_le_bytes());
        vt_bytes[16..24].copy_from_slice(&8u64.to_le_bytes());
        let vt = mb.add_data("str_write_vtable", 8, DataSection::Rodata, vt_bytes);
        mb.module_mut().data_objects[vt.index()].relocs.extend([
            DataReloc::abs_ptr(24, GlobalRef::Func(ws), 0),
            DataReloc::abs_ptr(32, GlobalRef::Func(wc), 0),
            DataReloc::abs_ptr(40, GlobalRef::Func(wf), 0),
        ]);
        let id = mb.declare_function("to_string_vtable", vec![PTR, PTR], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(id);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (out, val) = (b.param(0), b.param(1));
            let (z, one, c24) = (word(&mut b, 0), word(&mut b, 1), word(&mut b, 24));
            let s_slot = b.create_slot(24, 8);
            let s = b.addr_of_slot(s_slot);
            let (sp, sl) = (offset(&mut b, s, 8), offset(&mut b, s, 16));
            let dang = b.cast(Opcode::IntToPtr, one, PTR);
            b.store(s, z, 8); b.store(sp, dang, 8); b.store(sl, z, 8);
            let fmt_slot = b.create_slot(16, 8);
            let fmt = b.addr_of_slot(fmt_slot);
            let fmt_vt = offset(&mut b, fmt, 8);
            let vt_p = b.addr_of_data(vt);
            b.store(fmt, s, 8); b.store(fmt_vt, vt_p, 8);
            let _ = b.call(disp, &[val, fmt], TypeId::I1, None, None);
            b.memcpy(out, s, c24, 8, false);
            b.ret(&[]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, m.target));
        pipe.add_function_pass(FormatOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(id).unwrap();
        assert!(f.aux_calls.iter().any(|cd| matches!(cd.target, CallTarget::Direct(c) if m.func_name(c) == Some("__rust_alloc"))));
        assert!(f.aux_calls.iter().any(|cd| matches!(cd.target, CallTarget::Direct(c) if m.func_name(c) == Some("__rust_dealloc"))));
    }

    #[test]
    fn prealloc_to_string_with_win64_seh_cleanup_pad_drop() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let _alloc = mb.declare_extern("__rust_alloc", Signature::new(vec![WORD, WORD], vec![PTR], CallingConv::C));
        let _dealloc = mb.declare_extern("__rust_dealloc", Signature::new(vec![PTR, WORD, WORD], vec![], CallingConv::C));
        let pers = mb.declare_extern("__CxxFrameHandler3", Signature::new(vec![], vec![], CallingConv::C));
        let drop_str = mb.declare_extern(DROP_STR, Signature::new(vec![PTR], vec![], CallingConv::Rust));
        let ws = mb.declare_extern(WRITE_STR, Signature::new(vec![PTR, PTR, WORD], vec![TypeId::I1], CallingConv::Rust));
        let wc = mb.declare_extern(WRITE_CHAR, Signature::new(vec![PTR, TypeId::I32], vec![TypeId::I1], CallingConv::Rust));
        let wf = mb.declare_extern(WRITE_FMT, Signature::new(vec![PTR, PTR], vec![TypeId::I1], CallingConv::Rust));
        let disp = mb.declare_extern("display_fmt", Signature::new(vec![PTR, PTR], vec![TypeId::I1], CallingConv::Rust));
        let mut vt_bytes = vec![0u8; 48];
        vt_bytes[8..16].copy_from_slice(&24u64.to_le_bytes());
        vt_bytes[16..24].copy_from_slice(&8u64.to_le_bytes());
        let vt = mb.add_data("str_write_vtable_seh", 8, DataSection::Rodata, vt_bytes);
        mb.module_mut().data_objects[vt.index()].relocs.extend([
            DataReloc::abs_ptr(24, GlobalRef::Func(ws), 0),
            DataReloc::abs_ptr(32, GlobalRef::Func(wc), 0),
            DataReloc::abs_ptr(40, GlobalRef::Func(wf), 0),
        ]);
        let id = mb.declare_function("to_string_vtable_seh", vec![PTR, PTR], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(id);
            b.func_mut().meta.personality = Some(pers);
            let [entry, ok, pad] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (out, val) = (b.param(0), b.param(1));
            let (z, one, c24) = (word(&mut b, 0), word(&mut b, 1), word(&mut b, 24));
            let s_slot = b.create_slot(24, 8);
            let s = b.addr_of_slot(s_slot);
            let (sp, sl) = (offset(&mut b, s, 8), offset(&mut b, s, 16));
            let dang = b.cast(Opcode::IntToPtr, one, PTR);
            b.store(s, z, 8); b.store(sp, dang, 8); b.store(sl, z, 8);
            let fmt_slot = b.create_slot(16, 8);
            let fmt = b.addr_of_slot(fmt_slot);
            let fmt_vt = offset(&mut b, fmt, 8);
            let vt_p = b.addr_of_data(vt);
            b.store(fmt, s, 8); b.store(fmt_vt, vt_p, 8);
            b.invoke(disp, &[val, fmt], TypeId::I1, ok, pad, None, None);

            b.switch_to_block(ok);
            b.memcpy(out, s, c24, 8, false);
            b.ret(&[]);

            b.switch_to_block(pad);
            let (_, cp) = b.cleanup_pad(None, &[]);
            b.call(drop_str, &[s], TypeId::VOID, None, Some(cp));
            b.cleanup_ret(cp, None);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, m.target));
        pipe.add_function_pass(FormatOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(id).unwrap();
        assert!(f.aux_calls.iter().any(|cd| matches!(cd.target, CallTarget::Direct(c) if m.func_name(c) == Some("__rust_alloc"))));
        assert!(f.aux_calls.iter().any(|cd| matches!(cd.target, CallTarget::Direct(c) if m.func_name(c) == Some("__rust_dealloc"))));
    }
}
