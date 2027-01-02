//! Promote a single-owner RawVec header only after checking its entire use graph.
use super::*;
use std::cell::RefCell;
use wz_ir::FunctionBuilder;

#[path = "heap_opt_sbo_rewrite.rs"]
mod rewrite;

const MAX_SBO_SLOTS_PER_FUNC: usize = 8;
const MAX_TOTAL_SBO_BYTES: u32 = 1024;
const MARKER: &str = "wz.sbo.buffer";
const I: TypeId = TypeId::I64;
const P: TypeId = TypeId::PTR;
const V: TypeId = TypeId::VOID;

#[derive(Clone, Copy)]
struct Layout {
    size: u128,
    align: u128,
}

impl Layout {
    fn capacity(self) -> u128 {
        256 / self.size
    }
}

#[derive(Clone, Copy)]
struct Direct {
    alloc: FuncId,
    oom: FuncId,
    size_first: bool,
}

#[derive(Clone, Copy)]
enum Action {
    Grow,
    Reserve,
    Drop,
    Free(ValueId),
}

struct Plan {
    slot: SlotId,
    cap_store: Option<InstId>,
    ptr_store: InstId,
    alloc: Option<(InstId, u32, bool)>,
    layout: Layout,
    has_growth: bool,
    direct: Option<Direct>,
    sites: Vec<(InstId, Action)>,
}

impl Plan {
    fn buffer_bytes(&self) -> u32 {
        if !self.has_growth
            && let Some((_, b, _)) = self.alloc
        {
            b
        } else {
            (self.layout.capacity() * self.layout.size) as u32
        }
    }
}

fn signature(m: &Module, id: FuncId, params: &[TypeId], returns: &[TypeId]) -> bool {
    m.func_signature(id).is_some_and(|s| {
        !s.variadic && s.params == params && s.returns == returns
            && s.param_attrs.iter().all(|a| *a == wz_ir::ParamAttrs::PLAIN)
    })
}

fn strip_wzm_suffix(name: &str) -> &str {
    let Some((prefix, rest)) = name.rsplit_once("__wzm") else {
        return name;
    };
    let Some((m_digits, tail)) = rest.split_once('_') else {
        return name;
    };
    if m_digits.is_empty() || !m_digits.bytes().all(|b| b.is_ascii_digit()) {
        return name;
    }
    let Some(after_tag) = tail.strip_prefix('f') else {
        return name;
    };
    let ok = match after_tag.split_once('_') {
        Some((a, b)) => {
            !a.is_empty()
                && !b.is_empty()
                && a.bytes().all(|c| c.is_ascii_digit())
                && b.bytes().all(|c| c.is_ascii_digit())
        }
        None => !after_tag.is_empty() && after_tag.bytes().all(|c| c.is_ascii_digit()),
    };
    if ok { prefix } else { name }
}

fn is_rust_alloc_name(name: &str) -> bool {
    let clean = strip_wzm_suffix(name);
    matches!(clean, "__rust_alloc" | "___rust_alloc")
        || (clean.trim_start_matches('_').starts_with('R')
            && clean.ends_with("7___rustc12___rust_alloc"))
}

fn allocator(m: &Module, id: FuncId) -> bool {
    (classify_callee_allocator(m, id) == Some(AllocatorKind::Alloc)
        || (m.extern_func(id).is_some() && m.func_name(id).is_some_and(is_rust_alloc_name)))
        && m.func_name(id).is_some_and(|s| strip_wzm_suffix(s).ends_with("rust_alloc"))
        && signature(m, id, &[I, I], &[P])
}

fn fixed_allocator(m: &Module, id: FuncId) -> Option<bool> {
    if allocator(m, id) {
        return Some(false);
    }
    let z = classify_callee_allocator(m, id) == Some(AllocatorKind::AllocZeroed)
        || (m.extern_func(id).is_some()
            && m.func_name(id).is_some_and(|s| {
                crate::analysis::classify_allocator_symbol(strip_wzm_suffix(s))
                    == Some(AllocatorKind::AllocZeroed)
            }));
    (z && signature(m, id, &[I, I], &[P])).then_some(true)
}

fn oom_handler(m: &Module, id: FuncId) -> Option<(u8, bool)> {
    if !signature(m, id, &[I, I], &[]) {
        return None;
    }
    let name = strip_wzm_suffix(m.func_name(id)?);
    let mangled = name.trim_start_matches('_');
    if matches!(name, "__rust_alloc_error_handler" | "___rust_alloc_error_handler")
        || (mangled.starts_with('R') && name.ends_with("7___rustc26___rust_alloc_error_handler"))
    {
        return Some((0, true));
    }
    if matches!(name, "handle_alloc_error" | "alloc::alloc::handle_alloc_error")
        || (mangled.starts_with('R') && name.ends_with("5alloc5alloc18handle_alloc_error"))
        || (mangled.starts_with("ZN") && name.contains("5alloc5alloc18handle_alloc_error"))
    {
        return Some((1, false));
    }
    if name == "alloc::raw_vec::handle_error"
        || (mangled.starts_with('R') && name.ends_with("5alloc7raw_vec12handle_error"))
        || (mangled.starts_with("ZN") && name.contains("5alloc7raw_vec12handle_error"))
    {
        return Some((2, false));
    }
    None
}

fn find_direct(m: &Module, summary: Option<&HeapOptSummary>) -> Option<Direct> {
    if let Some(s) = summary {
        let alloc = s.format.sbo_alloc?;
        let (oom, size_first) = s.format.oom?;
        return Some(Direct { alloc, oom, size_first });
    }
    let ids = || m.extern_funcs.iter().map(|e| e.id).chain(m.functions.iter().map(|f| f.id));
    let alloc = ids().find(|&id| allocator(m, id))?;
    let (_, _, oom, size_first) = ids()
        .filter_map(|oom| {
            let (tier, size_first) = oom_handler(m, oom)?;
            Some((tier, oom.raw(), oom, size_first))
        })
        .min_by_key(|&(tier, raw, _, _)| (tier, raw))?;
    Some(Direct { alloc, oom, size_first })
}

fn callee(f: &Function, i: Inst) -> Option<FuncId> {
    if !matches!(i.op, Opcode::Call | Opcode::Invoke) {
        return None;
    }
    if i.op == Opcode::Invoke {
        let ops = f.inst_raw_operands(&i);
        if ops.len() < 2 || ops[0] == ops[1] {
            return None;
        }
    }
    let cd = f.aux_calls.get(i.aux as usize)?;
    match cd.target {
        CallTarget::Direct(id) if cd.funclet.is_none() && cd.fixed_arg_count.is_none() => Some(id),
        _ => None,
    }
}

fn callee_allow_cleanup(f: &Function, i: Inst) -> Option<(FuncId, bool)> {
    if !matches!(i.op, Opcode::Call | Opcode::Invoke) {
        return None;
    }
    if i.op == Opcode::Invoke {
        let ops = f.inst_raw_operands(&i);
        if ops.len() < 2 || ops[0] == ops[1] {
            return None;
        }
    }
    let cd = f.aux_calls.get(i.aux as usize)?;
    let in_cleanup = match cd.funclet {
        None => false,
        Some(tok) => {
            let pid = def(f, tok)?;
            if f.insts[pid.index()].op != Opcode::CleanupPad {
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

fn growth(m: &Module, summary: Option<&HeapOptSummary>, id: FuncId, argc: usize) -> Option<Action> {
    if argc == 1 && check_raw_vec_grow_one(m, summary, id) && signature(m, id, &[P], &[]) {
        return Some(Action::Grow);
    }
    let name = strip_wzm_suffix(m.func_name(id)?);
    let mangled = name.trim_start_matches('_');
    let is_v0 = mangled.starts_with("RNv") || mangled.starts_with("RINv");
    let is_legacy = mangled.starts_with("ZN");
    let after_raw_vec = (is_v0 || is_legacy)
        .then(|| name.split_once("5alloc7raw_vec").map(|(_, rest)| rest))
        .flatten();
    let method = |owner: &str, meth: &str| {
        if name == format!("alloc::raw_vec::{owner}::{meth}")
            || (owner == "RawVecInner"
                && meth == "do_reserve_and_handle"
                && name == "alloc::raw_vec::RawVecInner::reserve::do_reserve_and_handle")
        {
            return true;
        }
        let Some(after_mod) = after_raw_vec else {
            return false;
        };
        let owner_pat = format!("{}{owner}", owner.len());
        let after_owner = after_mod
            .split_once(owner_pat.as_str())
            .or_else(|| is_legacy.then(|| after_mod.split_once(owner)).flatten())
            .map(|(_, rest)| rest);
        let Some(after_owner) = after_owner else {
            return false;
        };
        let meth_pat = format!("{}{meth}", meth.len());
        let Some((_, tail)) = after_owner.rsplit_once(meth_pat.as_str()) else {
            return false;
        };
        if is_legacy {
            tail.is_empty() || tail == "E" || tail.starts_with("17h")
        } else {
            tail.is_empty()
                || tail.starts_with(['B', 'C', 'E'])
                || (mangled.starts_with("RI") && !tail.as_bytes()[0].is_ascii_digit())
        }
    };
    match argc {
        1 if method("RawVec", "grow_one") && signature(m, id, &[P], &[]) => Some(Action::Grow),
        3 if (method("RawVec", "reserve")
            || method("RawVec", "reserve_exact")
            || method("RawVec", "reserve_for_push"))
            && signature(m, id, &[P, I, I], &[]) =>
        {
            Some(Action::Reserve)
        }
        5 if (method("RawVecInner", "do_reserve_and_handle")
            || method("RawVecInner", "reserve")
            || method("RawVecInner", "reserve_exact"))
            && signature(m, id, &[P, I, I, I, I], &[]) =>
        {
            Some(Action::Reserve)
        }
        _ => None,
    }
}

fn def(f: &Function, v: ValueId) -> Option<InstId> {
    let meta = f.value_meta(v)?;
    (!meta.flags.contains(ValueFlags::IS_PARAM)).then(|| InstId::new(meta.def))
}

fn number(f: &Function, v: ValueId) -> Option<u128> {
    const_int_of(f, v).map(|x| x.0)
}

fn stored(f: &Function, id: InstId) -> ValueId {
    ValueId::new(f.inst_raw_operands(&f.insts[id.index()])[1])
}

fn block(f: &Function, id: InstId) -> BlockId {
    f.inst_links[id.index()].block
}

type Uses = FxHashMap<ValueId, Vec<InstId>>;

fn only(uses: &Uses, v: ValueId) -> Option<InstId> {
    let [id] = uses.get(&v)?.as_slice() else { return None };
    Some(*id)
}

fn oom_diverges(f: &Function, m: &Module, fail: BlockId, ok: BlockId) -> bool {
    let last = f.blocks[fail.index()].last_inst;
    if !last.is_valid() {
        return false;
    }
    let inst = f.insts[last.index()];
    if matches!(inst.op, Opcode::Unreachable | Opcode::Trap) {
        return true;
    }
    if inst.op != Opcode::Invoke {
        return false;
    }
    let ops = f.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let (norm, unw) = (BlockId::new(ops[0]), BlockId::new(ops[1]));
    if norm == fail
        || norm == ok
        || unw == fail
        || unw == ok
        || norm == unw
        || !callee(f, inst).is_some_and(|cid| oom_handler(m, cid).is_some())
    {
        return false;
    }
    let nl = f.blocks[norm.index()].last_inst;
    nl.is_valid()
        && matches!(f.insts[nl.index()].op, Opcode::Unreachable | Opcode::Trap)
        && f.block_insts(norm).all(|id| {
            id == nl || matches!(f.insts[id.index()].op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
        })
}

fn fixed(
    f: &Function,
    m: &Module,
    cfg: &CfgInfo,
    uses: &Uses,
    store: InstId,
    k: u128,
) -> Option<((InstId, u32, bool), Layout)> {
    let p = stored(f, store);
    let id = def(f, p)?;
    let alloc = f.insts[id.index()];
    let bb = block(f, id);
    let ok = block(f, store);
    let is_zeroed = fixed_allocator(m, callee(f, alloc)?)?;
    if alloc.op != Opcode::Call
        || cfg.preds(ok) != [bb]
        || cfg.succs(bb).iter().any(|&s| can_reach_block(cfg, s, bb))
    {
        return None;
    }
    let [sz, al] = call_arg_slice(f, &alloc) else { return None };
    let bytes = number(f, ValueId::new(*sz))?;
    let align = number(f, ValueId::new(*al))?;
    if bytes == 0 || bytes > 256 || !bytes.is_multiple_of(k) || uses.get(&p)?.len() != 2 {
        return None;
    }
    let term = f.blocks[bb.index()].last_inst;
    let br = f.insts[term.index()];
    if br.op != Opcode::Branch {
        return None;
    }
    let ops = f.inst_raw_operands(&br);
    let cond = ValueId::new(ops[0]);
    let cmp_id = def(f, cond)?;
    let cmp = f.insts[cmp_id.index()];
    if cmp.op != Opcode::ICmp || only(uses, cond)? != term {
        return None;
    }
    let pair = f.inst_raw_operands(&cmp);
    let (lhs, rhs) = (ValueId::new(pair[0]), ValueId::new(pair[1]));
    let pti_of_p = |v: ValueId| {
        def(f, v).is_some_and(|d| {
            let i = f.insts[d.index()];
            i.op == Opcode::PtrToInt
                && f.inst_raw_operands(&i).first() == Some(&p.raw())
                && only(uses, v) == Some(cmp_id)
        })
    };
    let null_cmp = lhs == p && is_const_null_ptr(f, rhs)
        || rhs == p && is_const_null_ptr(f, lhs)
        || (pti_of_p(lhs) && number(f, rhs) == Some(0))
        || (pti_of_p(rhs) && number(f, lhs) == Some(0));
    if !null_cmp {
        return None;
    }
    let (success, fail) = match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => (ops[2], ops[1]),
        ICmpPred::Ne => (ops[1], ops[2]),
        _ => return None,
    };
    if success != ok.raw() || success == fail || !oom_diverges(f, m, BlockId::new(fail), ok) {
        return None;
    }
    Some(((id, bytes as u32, is_zeroed), Layout { size: bytes / k, align }))
}

// Deallocation is the independent witness for the element stride. Never infer size
// from the dangling pointer (which encodes alignment alone).
fn stride(f: &Function, bytes: ValueId, caps: &FxHashSet<ValueId>) -> Option<(ValueId, u128)> {
    if caps.contains(&bytes) {
        return Some((bytes, 1));
    }
    let i = f.insts[def(f, bytes)?.index()];
    if !matches!(i.op, Opcode::Mul | Opcode::Shl) {
        return None;
    }
    let ops = f.inst_raw_operands(&i);
    let (mut a, mut b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    if i.op == Opcode::Mul && caps.contains(&b) {
        std::mem::swap(&mut a, &mut b);
    }
    let n = number(f, b)?;
    let size = if i.op == Opcode::Shl { 1u128.checked_shl(n.try_into().ok()?)? } else { n };
    caps.contains(&a).then_some((a, size))
}

fn dealloc(m: &Module, id: FuncId) -> bool {
    classify_callee_allocator(m, id) == Some(AllocatorKind::Dealloc)
        && m.func_name(id).is_some_and(|s| strip_wzm_suffix(s).ends_with("rust_dealloc"))
        && signature(m, id, &[P, I, I], &[])
}

fn glue_layout(m: &Module, summary: Option<&HeapOptSummary>, id: FuncId, depth: u8) -> Option<Layout> {
    let f = m.defined_func(id)?;
    let mut caps = FxHashSet::default();
    let mut free = None;
    let mut nested = None;
    for iid in collect_live_insts(f) {
        let i = f.insts[iid.index()];
        if i.op == Opcode::Load && f.inst_raw_operands(&i)[0] == f.params[0].raw()
            && f.value_type(i.result) == Some(I)
        {
            caps.insert(i.result);
        }
        if matches!(i.op, Opcode::Call | Opcode::Invoke) {
            let sub = callee(f, i)?;
            if dealloc(m, sub) {
                if free.replace(i).is_some() || nested.is_some() {
                    return None;
                }
            } else if depth > 0
                && call_arg_slice(f, &i) == [f.params[0].raw()]
                && check_buffer_only_drop_glue(m, summary, sub)
            {
                if nested.replace(sub).is_some() || free.is_some() {
                    return None;
                }
            } else {
                return None;
            }
        }
    }
    if let Some(sub) = nested {
        return glue_layout(m, summary, sub, depth - 1);
    }
    let call = free?;
    let [_, bytes, al] = call_arg_slice(f, &call) else { return None };
    Some(Layout {
        size: stride(f, ValueId::new(*bytes), &caps)?.1,
        align: number(f, ValueId::new(*al))?,
    })
}

fn same_value(f: &Function, a: ValueId, b: ValueId) -> bool {
    a == b
        || (f.value_type(a) == f.value_type(b)
            && ((number(f, a).is_some() && number(f, a) == number(f, b))
                || (is_const_null_ptr(f, a) && is_const_null_ptr(f, b))))
}

fn is_safe_c_buffer_extern(name: &str, arg_idx: usize, i: Inst, uses: &Uses) -> bool {
    let canon = name.strip_prefix('_').unwrap_or(name);
    match canon {
        "memcmp" | "bcmp" | "strcmp" | "strncmp" => arg_idx <= 1,
        "strlen" | "strnlen" => arg_idx == 0,
        "memcpy" | "memmove" => {
            arg_idx == 1
                || (arg_idx == 0
                    && (!i.result.is_valid() || uses.get(&i.result).is_none_or(Vec::is_empty)))
        }
        "memset" => {
            arg_idx == 0
                && (!i.result.is_valid() || uses.get(&i.result).is_none_or(Vec::is_empty))
        }
        _ => false,
    }
}

fn defined_calls_memchr(m: &Module, cid: FuncId) -> bool {
    let Some(callee) = m.defined_func(cid) else {
        return false;
    };
    callee.aux_calls.iter().any(|cd| {
        matches!(cd.target, CallTarget::Direct(sub)
            if m.extern_func(sub).is_some_and(|e| {
                let canon = e.name.as_str().strip_prefix('_').unwrap_or(e.name.as_str());
                matches!(canon, "memchr" | "memrchr")
            }))
    })
}

fn safe_buffer_param(scan: &Scan<'_>, cid: FuncId, arg_idx: usize, i: Inst) -> bool {
    let m = scan.m;
    if let Some(ext) = m.extern_func(cid) {
        if ext.sig.variadic {
            return false;
        }
        if is_safe_c_buffer_extern(ext.name.as_str(), arg_idx, i, &scan.uses) {
            return true;
        }
        return crate::analysis::alias_scope::with_scoped_extern_effects(|opt| {
            opt.and_then(|map| map.get(&ext.name)).is_some_and(|eff| {
                eff.nocapture_params.get(arg_idx).copied().unwrap_or(false)
                    && (eff.readonly
                        || eff.readnone
                        || eff.param_write_end.get(arg_idx).copied().flatten() == Some(0))
            })
        });
    }
    if m.defined_func(cid).is_none() {
        return false;
    }
    if i.result.is_valid()
        && scan.f.value_type(i.result) == Some(P)
        && defined_calls_memchr(m, cid)
    {
        return false;
    }
    if check_callee_does_not_capture_param(m, scan.summary, cid, arg_idx) {
        return true;
    }
    if scan.summary.is_none() {
        return false;
    }
    if let Some(&cached) = scan.nocap_cache.borrow().get(&(cid, arg_idx)) {
        return cached;
    }
    let ok = check_callee_does_not_capture_param(m, None, cid, arg_idx);
    scan.nocap_cache.borrow_mut().insert((cid, arg_idx), ok);
    ok
}

fn safe_buffer_call(scan: &Scan<'_>, cid: FuncId, args: &[u32], v: ValueId, i: Inst) -> bool {
    let mut matched = false;
    for (arg_idx, &raw) in args.iter().enumerate() {
        if raw == v.raw() {
            matched = true;
            if !safe_buffer_param(scan, cid, arg_idx, i) {
                return false;
            }
        }
    }
    matched
}

#[derive(Clone, Copy)]
enum GuardKind {
    Drop,
    GrowOrPush1,
    ReserveNeed(ValueId),
    ReserveConst(u128),
}

#[derive(Default)]
struct Facts {
    stores: Vec<(InstId, u64)>,
    memsets: Vec<InstId>,
    accesses: FxHashSet<InstId>,
    caps: FxHashSet<ValueId>,
    lens: FxHashSet<ValueId>,
    pointers: Vec<ValueId>,
    sites: FxHashMap<InstId, Action>,
    barriers: FxHashSet<InstId>,
    barrier_blocks: FxHashSet<BlockId>,
    layout: Option<Layout>,
    byte_uses: FxHashSet<(ValueId, InstId)>,
    const_frees: Vec<(u128, u128)>,
}

impl Facts {
    fn mark_barrier(&mut self, f: &Function, id: InstId) {
        self.barriers.insert(id);
        self.barrier_blocks.insert(block(f, id));
    }

    // Check that `v` (loaded at `start` in `def_bb`) is uninvalidated at `at` (in `use_bb`):
    // no header/buffer barrier may lie on any CFG path from `start` to `at` (including a
    // loop backedge to `use_bb` that does not re-execute `start`).
    fn fresh(&self, scan: &Scan<'_>, v: ValueId, at: InstId) -> bool {
        let f = scan.f;
        let Some(start) = def(f, v) else { return false };
        let def_bb = block(f, start);
        let use_bb = block(f, at);
        if def_bb == use_bb {
            let mut cur = f.inst_links[at.index()].prev;
            while cur.is_valid() {
                if cur == start {
                    return true;
                }
                if self.barriers.contains(&cur) {
                    return false;
                }
                cur = f.inst_links[cur.index()].prev;
            }
            return false;
        }
        if !scan.dom.dominates(def_bb, use_bb) {
            return false;
        }
        if self.barrier_blocks.contains(&use_bb) {
            let mut cur = f.inst_links[at.index()].prev;
            while cur.is_valid() {
                if self.barriers.contains(&cur) {
                    return false;
                }
                cur = f.inst_links[cur.index()].prev;
            }
        }
        if self.barrier_blocks.contains(&def_bb) {
            let mut cur = f.inst_links[start.index()].next;
            while cur.is_valid() {
                if self.barriers.contains(&cur) {
                    return false;
                }
                cur = f.inst_links[cur.index()].next;
            }
        }
        let mut visited = FxHashSet::default();
        let mut work = Vec::new();
        for &p in scan.cfg.preds(use_bb) {
            if p != def_bb && visited.insert(p) {
                work.push(p);
            }
        }
        while let Some(b) = work.pop() {
            if self.barrier_blocks.contains(&b) {
                return false;
            }
            for &p in scan.cfg.preds(b) {
                if p != def_bb && visited.insert(p) {
                    work.push(p);
                }
            }
        }
        true
    }
    fn witness(&mut self, l: Layout) -> Option<()> {
        if !(1..=256).contains(&l.size) || !l.align.is_power_of_two() || l.align > 16
            || !l.size.is_multiple_of(l.align)
            || self.layout.is_some_and(|x| x.size != l.size || x.align != l.align)
        {
            return None;
        }
        self.layout = Some(l);
        Some(())
    }

    fn header(&mut self, scan: &Scan<'_>, slot: SlotId) -> Option<()> {
        let Scan { f, m, summary, .. } = *scan;
        for &id in &scan.slot_insts[slot.index()] {
            let i = f.insts[id.index()];
            let mut field = None;
            let mut count = 0;
            for_each_inst_value_use(f, &i, |v| {
                if f.value_type(v) == Some(P)
                    && let Some((s, off)) = slot_and_const_offset(f, v)
                    && s == slot
                {
                    field = Some((v, off));
                    count += 1;
                }
            });
            let Some((v, off)) = field else { continue };
            let args = call_arg_slice(f, &i);
            if count != 1 || args.first() != Some(&v.raw()) || !matches!(off, 0 | 8 | 16) {
                return None;
            }
            let ty = if off == 8 { P } else { I };
            match i.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if f.value_type(i.result) != Some(P)
                        || !matches!(slot_and_const_offset(f, i.result), Some((s, 0 | 8 | 16)) if s == slot)
                    {
                        return None;
                    }
                    continue;
                }
                Opcode::Load if i.flags == InstFlags::NONE && f.value_type(i.result) == Some(ty) => {
                    match off {
                        0 => { self.caps.insert(i.result); }
                        8 => self.pointers.push(i.result),
                        _ => { self.lens.insert(i.result); }
                    }
                }
                Opcode::Store if i.flags == InstFlags::NONE && f.value_type(stored(f, id)) == Some(ty) => {
                    self.stores.push((id, off));
                    self.mark_barrier(f, id);
                }
                Opcode::Memset
                    if off == 0
                        && i.flags == InstFlags::NONE
                        && args.len() >= 3
                        && number(f, ValueId::new(args[1])) == Some(0)
                        && number(f, ValueId::new(args[2])) == Some(24) =>
                {
                    self.memsets.push(id);
                    self.mark_barrier(f, id);
                }
                Opcode::Call | Opcode::Invoke if off == 0 && !i.result.is_valid() => {
                    let (cid, in_cleanup) = callee_allow_cleanup(f, i)?;
                    let action = if !in_cleanup && let Some(a) = growth(m, summary, cid, args.len()) {
                        a
                    } else if args.len() == 1 && check_buffer_only_drop_glue(m, summary, cid) {
                        self.witness(glue_layout(m, summary, cid, 1)?)?;
                        Action::Drop
                    } else {
                        return None;
                    };
                    self.sites.insert(id, action);
                    self.mark_barrier(f, id);
                }
                _ => return None,
            }
            self.accesses.insert(id);
        }
        Some(())
    }

    fn buffers(&mut self, scan: &Scan<'_>) -> Option<()> {
        let Scan { f, m, ref uses, .. } = *scan;
        let mut work: Vec<_> = self.pointers.iter().map(|&v| (v, v)).collect();
        let mut borrows = Vec::new();
        let mut free_caps = Vec::new();
        while let Some((root, v)) = work.pop() {
            let Some(users) = uses.get(&v) else { continue };
            for &id in users {
                let i = f.insts[id.index()];
                let args = call_arg_slice(f, &i);
                borrows.push((root, id));
                let first = args.first() == Some(&v.raw());
                match i.op {
                    Opcode::PtrOffset | Opcode::Bitcast if first && f.value_type(i.result) == Some(P) => {
                        work.push((root, i.result));
                    }
                    Opcode::Load if first && i.flags == InstFlags::NONE => {}
                    Opcode::Store if first && args[1] != v.raw() && i.flags == InstFlags::NONE => {}
                    Opcode::Memcpy | Opcode::Memmove if i.flags == InstFlags::NONE
                        && (first || args[1] == v.raw()) => {}
                    Opcode::Memset if first && i.flags == InstFlags::NONE => {}
                    Opcode::Call | Opcode::Invoke => {
                        let (cid, in_cleanup) = callee_allow_cleanup(f, i)?;
                        if !in_cleanup
                            && !dealloc(m, cid)
                            && classify_callee_allocator(m, cid).is_none()
                            && growth(m, scan.summary, cid, args.len()).is_none()
                            && !heap_opt_ext::is_known_cold_raw_vec_grow_extern(m, cid)
                            && !check_buffer_only_drop_glue(m, scan.summary, cid)
                            && safe_buffer_call(scan, cid, args, v, i)
                        {
                            continue;
                        }
                        if root != v || !first || !dealloc(m, cid) || i.result.is_valid() {
                            return None;
                        }
                        let bytes = ValueId::new(args[1]);
                        let align = number(f, ValueId::new(args[2]))?;
                        let Some((cap, size)) = stride(f, bytes, &self.caps) else {
                            let fb = number(f, bytes)?;
                            if !(1..=256).contains(&fb)
                                || !align.is_power_of_two()
                                || align > 16
                                || !fb.is_multiple_of(align)
                            {
                                return None;
                            }
                            self.const_frees.push((fb, align));
                            self.sites.insert(id, Action::Free(v));
                            self.mark_barrier(f, id);
                            self.accesses.insert(id);
                            continue;
                        };
                        free_caps.push((cap, id));
                        self.witness(Layout { size, align })?;
                        if bytes == cap {
                            self.byte_uses.insert((cap, id));
                        } else {
                            if only(uses, bytes)? != id {
                                return None;
                            }
                            self.byte_uses.insert((cap, def(f, bytes)?));
                        }
                        self.sites.insert(id, Action::Free(v));
                        self.mark_barrier(f, id);
                        self.accesses.insert(id);
                    }
                    _ => return None,
                }
            }
        }
        for (cap, id) in free_caps {
            if !self.fresh(scan, cap, id) {
                return None;
            }
        }
        for (root, id) in borrows {
            if !self.fresh(scan, root, id) {
                return None;
            }
        }
        Some(())
    }

    // Only a canonical diamond with no observable choice at the join may use
    // capacity as a predicate. Join phis are allowed only when the bypass and
    // cold edges supply the same non-capacity value.
    fn guard(&self, scan: &Scan<'_>, cap: ValueId, id: InstId) -> Option<InstId> {
        let f = scan.f;
        let inst = f.insts[id.index()];
        let (kind, cmp_id, side, len_val) = match inst.op {
            Opcode::ICmp => {
                let ops = f.inst_raw_operands(&inst);
                let other = ValueId::new(ops[usize::from(ops[0] == cap.raw())]);
                if other == cap {
                    return None;
                }
                let eq = match ICmpPred::from_u16(inst.aux)? {
                    ICmpPred::Eq => 1usize,
                    ICmpPred::Ne => 2usize,
                    _ => return None,
                };
                if number(f, other) == Some(0) {
                    (GuardKind::Drop, id, 3 - eq, None)
                } else {
                    if !self.lens.contains(&other) {
                        return None;
                    }
                    (GuardKind::GrowOrPush1, id, eq, Some(other))
                }
            }
            Opcode::Sub => {
                let ops = f.inst_raw_operands(&inst);
                if ops.len() < 2 || ops[0] != cap.raw() {
                    return None;
                }
                let len = ValueId::new(ops[1]);
                if !self.lens.contains(&len) {
                    return None;
                }
                let spare = inst.result;
                let cmp_id = only(&scan.uses, spare)?;
                let cmp = f.insts[cmp_id.index()];
                if cmp.op != Opcode::ICmp {
                    return None;
                }
                let cops = f.inst_raw_operands(&cmp);
                let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                if lhs == rhs {
                    return None;
                }
                let pred = ICmpPred::from_u16(cmp.aux)?;
                let (kind, side) = if lhs == spare {
                    match pred {
                        ICmpPred::Ult => (GuardKind::ReserveNeed(rhs), 1),
                        ICmpPred::Uge => (GuardKind::ReserveNeed(rhs), 2),
                        ICmpPred::Ule => (GuardKind::ReserveConst(number(f, rhs)?.checked_add(1)?), 1),
                        ICmpPred::Ugt => (GuardKind::ReserveConst(number(f, rhs)?.checked_add(1)?), 2),
                        ICmpPred::Eq if number(f, rhs) == Some(0) => (GuardKind::ReserveConst(1), 1),
                        ICmpPred::Ne if number(f, rhs) == Some(0) => (GuardKind::ReserveConst(1), 2),
                        _ => return None,
                    }
                } else if rhs == spare {
                    match pred {
                        ICmpPred::Ugt => (GuardKind::ReserveNeed(lhs), 1),
                        ICmpPred::Ule => (GuardKind::ReserveNeed(lhs), 2),
                        ICmpPred::Uge => (GuardKind::ReserveConst(number(f, lhs)?.checked_add(1)?), 1),
                        ICmpPred::Ult => (GuardKind::ReserveConst(number(f, lhs)?.checked_add(1)?), 2),
                        ICmpPred::Eq if number(f, lhs) == Some(0) => (GuardKind::ReserveConst(1), 1),
                        ICmpPred::Ne if number(f, lhs) == Some(0) => (GuardKind::ReserveConst(1), 2),
                        _ => return None,
                    }
                } else {
                    return None;
                };
                (kind, cmp_id, side, Some(len))
            }
            _ => return None,
        };
        let cmp = f.insts[cmp_id.index()];
        let branch = only(&scan.uses, cmp.result)?;
        let term = f.insts[branch.index()];
        if term.op != Opcode::Branch
            || !self.fresh(scan, cap, branch)
            || len_val.is_some_and(|l| !self.fresh(scan, l, branch))
        {
            return None;
        }
        let arms = f.inst_raw_operands(&term);
        let cold = BlockId::new(arms[side]);
        let raw_join = BlockId::new(arms[3 - side]);
        let branch_bb = block(f, branch);
        if cold == raw_join || scan.cfg.preds(cold) != [branch_bb] {
            return None;
        }
        // Windows MSVC SEH lowering often routes the empty `cap == 0` drop branch through a
        // 1-instruction trampoline (`bb_empty: jmp bb_join`) alongside `bb_free: dealloc; jmp bb_join`.
        let (join, bypass_pred) = if matches!(kind, GuardKind::Drop)
            && scan.cfg.preds(raw_join) == [branch_bb]
            && let Some(tgt) = rewrite::pure_jump_trampoline_target(f, raw_join)
            && tgt != cold
            && tgt != branch_bb
        {
            (tgt, raw_join)
        } else {
            (raw_join, branch_bb)
        };
        let mut found = None;
        for iid in f.block_insts(cold) {
            let i = f.insts[iid.index()];
            match i.op {
                Opcode::Call | Opcode::Invoke => {
                    let action = *self.sites.get(&iid)?;
                    let ok = match (kind, action) {
                        (GuardKind::Drop, Action::Free(_) | Action::Drop)
                        | (GuardKind::GrowOrPush1, Action::Grow) => true,
                        (GuardKind::GrowOrPush1, Action::Reserve) => {
                            let args = call_arg_slice(f, &i);
                            args.len() >= 3 && number(f, ValueId::new(args[2])) == Some(1)
                        }
                        (GuardKind::ReserveNeed(need), Action::Reserve) => {
                            let args = call_arg_slice(f, &i);
                            args.len() >= 3 && same_value(f, need, ValueId::new(args[2]))
                        }
                        (GuardKind::ReserveConst(c), Action::Reserve) => {
                            let args = call_arg_slice(f, &i);
                            args.len() >= 3 && number(f, ValueId::new(args[2])) == Some(c)
                        }
                        _ => false,
                    };
                    if !ok || found.replace(iid).is_some() {
                        return None;
                    }
                }
                Opcode::Jump | Opcode::ConstInt | Opcode::ConstZero | Opcode::AddrOfSlot
                    | Opcode::PtrOffset | Opcode::Bitcast | Opcode::Mul | Opcode::Shl
                    | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Load if self.accesses.contains(&iid) => {}
                _ => return None,
            }
        }
        let last = f.blocks[cold.index()].last_inst;
        if !last.is_valid() {
            return None;
        }
        let end = f.insts[last.index()];
        let end_ops = f.inst_raw_operands(&end);
        let join_pred = match end.op {
            Opcode::Jump if end_ops.first().copied() == Some(join.raw()) => cold,
            Opcode::Invoke if end_ops.len() >= 2 => {
                let normal = BlockId::new(end_ops[0]);
                let unwind = BlockId::new(end_ops[1]);
                if unwind == join || unwind == cold || unwind == normal {
                    return None;
                }
                if normal == join {
                    cold
                } else if normal != cold
                    && scan.cfg.preds(normal) == [cold]
                    && f.blocks[normal.index()].first_inst == f.blocks[normal.index()].last_inst
                    && f.blocks[normal.index()].first_inst.is_valid()
                    && {
                        let j = f.insts[f.blocks[normal.index()].first_inst.index()];
                        j.op == Opcode::Jump
                            && f.inst_raw_operands(&j).first().copied() == Some(join.raw())
                    }
                {
                    normal
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        for iid in f.block_insts(join) {
            let i = f.insts[iid.index()];
            if i.op != Opcode::Phi {
                break;
            }
            let mut from_branch = None;
            let mut from_cold = None;
            let mut conflict = false;
            f.for_each_phi_incoming(&i, |pred, val| {
                if pred == bypass_pred {
                    if from_branch.is_some_and(|prev| prev != val) {
                        conflict = true;
                    }
                    from_branch = Some(val);
                } else if pred == join_pred {
                    if from_cold.is_some_and(|prev| prev != val) {
                        conflict = true;
                    }
                    from_cold = Some(val);
                }
            });
            if conflict {
                return None;
            }
            let (vb, vc) = (from_branch?, from_cold?);
            if self.caps.contains(&vb) || self.caps.contains(&vc) || !same_value(f, vb, vc) {
                return None;
            }
        }
        found
    }

    fn check_sites(&self, scan: &Scan<'_>, layout: Layout, has_fixed_alloc: bool) -> Option<(bool, bool)> {
        let f = scan.f;
        let mut guarded = FxHashSet::default();
        for &cap in &self.caps {
            if let Some(users) = scan.uses.get(&cap) {
                for &id in users {
                    if !self.byte_uses.contains(&(cap, id)) {
                        guarded.insert(self.guard(scan, cap, id)?);
                    }
                }
            }
        }
        let mut grow = false;
        let mut reserve = false;
        let mut dead = FxHashSet::default();
        let mut work = Vec::new();
        for (&id, action) in &self.sites {
            match action {
                Action::Grow => {
                    if !guarded.contains(&id) {
                        return None;
                    }
                    grow = true;
                }
                Action::Reserve => {
                    let args = call_arg_slice(f, &f.insts[id.index()]);
                    let len = ValueId::new(args[1]);
                    if !self.lens.contains(&len) || !self.fresh(scan, len, id) {
                        return None;
                    }
                    if args.len() == 5 {
                        let a = number(f, ValueId::new(args[3]))?;
                        let b = number(f, ValueId::new(args[4]))?;
                        if (a, b) != (layout.align, layout.size) && (b, a) != (layout.align, layout.size) {
                            return None;
                        }
                    }
                    reserve = true;
                }
                Action::Drop | Action::Free(_) => {
                    let bb = block(f, id);
                    if f.block_insts(bb).skip_while(|&x| x != id).skip(1)
                        .any(|x| self.accesses.contains(&x))
                    {
                        return None;
                    }
                    work.extend_from_slice(scan.cfg.succs(bb));
                }
            }
        }
        while let Some(bb) = work.pop() {
            if dead.insert(bb) {
                if f.block_insts(bb).any(|x| self.accesses.contains(&x)) {
                    return None;
                }
                work.extend_from_slice(scan.cfg.succs(bb));
            }
        }
        if grow || reserve {
            self.const_frees.is_empty().then_some((true, grow))
        } else {
            (has_fixed_alloc && !self.sites.is_empty()).then_some((false, false))
        }
    }
}

struct Scan<'a> {
    f: &'a Function,
    m: &'a Module,
    summary: Option<&'a HeapOptSummary>,
    cfg: &'a CfgInfo,
    dom: &'a DomTree,
    live: Vec<InstId>,
    cleanup_pads: Vec<BlockId>,
    slot_insts: Vec<Vec<InstId>>,
    uses: Uses,
    nocap_cache: RefCell<FxHashMap<(FuncId, usize), bool>>,
}

impl Scan<'_> {
    fn plan(&self, slot: SlotId) -> Option<Plan> {
        let f = self.f;
        let mut facts = Facts::default();
        facts.header(self, slot)?;
        let unique = |offset| {
            let mut ids = facts.stores.iter().filter(|x| x.1 == offset);
            let id = ids.next()?.0;
            ids.next().is_none().then_some(id)
        };
        let ptr_store = unique(8)?;
        let len_const =
            |id| facts.stores.contains(&(id, 16)).then(|| number(f, stored(f, id))).flatten();
        let (bb, cap_store, k, init_len) = match facts.memsets.as_slice() {
            [] => {
                let cap_store = unique(0)?;
                let bb = block(f, cap_store);
                if block(f, ptr_store) != bb {
                    return None;
                }
                let mut init = f.block_insts(bb).filter(|id| facts.accesses.contains(id));
                let first3 = [init.next()?, init.next()?, init.next()?];
                if !first3.contains(&cap_store) || !first3.contains(&ptr_store) {
                    return None;
                }
                let len_store = first3.into_iter().find(|&id| id != cap_store && id != ptr_store)?;
                let init_len = len_const(len_store)?;
                (bb, Some(cap_store), number(f, stored(f, cap_store))?, init_len)
            }
            &[memset_id] => {
                let bb = block(f, memset_id);
                if block(f, ptr_store) != bb {
                    return None;
                }
                let cap_stores: Vec<_> = facts.stores.iter().filter(|x| x.1 == 0).map(|x| x.0).collect();
                let mut init = f.block_insts(bb).filter(|id| facts.accesses.contains(id));
                if init.next()? != memset_id {
                    return None;
                }
                match cap_stores.as_slice() {
                    [] => {
                        let second = init.next()?;
                        if second != ptr_store
                            && !(len_const(second) == Some(0) && init.next()? == ptr_store)
                        {
                            return None;
                        }
                        (bb, None, 0, 0)
                    }
                    &[cap_store] => {
                        let pair = [init.next()?, init.next()?];
                        let init_len =
                            if pair == [cap_store, ptr_store] || pair == [ptr_store, cap_store] {
                                0
                            } else {
                                let trio = [pair[0], pair[1], init.next()?];
                                if !trio.contains(&cap_store) || !trio.contains(&ptr_store) {
                                    return None;
                                }
                                len_const(
                                    trio.into_iter()
                                        .find(|&id| id != cap_store && id != ptr_store)?,
                                )?
                            };
                        (bb, Some(cap_store), number(f, stored(f, cap_store))?, init_len)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        if self.cleanup_pads.iter().any(|&cp_bb| self.dom.dominates(cp_bb, bb))
            || self.cfg.succs(bb).iter().any(|&s| can_reach_block(self.cfg, s, bb))
            || facts.accesses.iter().any(|&id| !self.dom.dominates(bb, block(f, id)))
        {
            return None;
        }
        facts.buffers(self)?;
        let alloc = if k == 0 {
            if init_len != 0 || !facts.const_frees.is_empty() {
                return None;
            }
            let layout = facts.layout?;
            if const_dangling_ptr_align(f, stored(f, ptr_store))? != layout.align {
                return None;
            }
            None
        } else {
            let (a, l) = fixed(f, self.m, self.cfg, &self.uses, ptr_store, k)?;
            facts.witness(l)?;
            if facts.const_frees.iter().any(|&(fb, fa)| fb != u128::from(a.1) || fa != l.align)
                || (init_len > 0 && (!a.2 || init_len > k))
            {
                return None;
            }
            Some(a)
        };
        let layout = facts.layout?;
        let (has_growth, needs_direct) = facts.check_sites(self, layout, alloc.is_some())?;
        let direct = if needs_direct {
            Some(find_direct(self.m, self.summary)?)
        } else {
            None
        };
        let sites = self.live.iter().filter_map(|&id| Some((id, *facts.sites.get(&id)?))).collect();
        Some(Plan { slot, cap_store, ptr_store, alloc, layout, has_growth, direct, sites })
    }
}

pub(super) fn promote_local_vec_sbo(
    f: &mut Function, m: &Module, summary: Option<&HeapOptSummary>, cfg: &CfgInfo, dom: &DomTree,
) -> bool {
    if f.aux_calls.is_empty() {
        return false;
    }
    let mut count = 0;
    let mut total = 0u32;
    let mut slots = Vec::new();
    let mut is_cand_slot = vec![false; f.slots.len()];
    for (idx, slot) in f.slots.iter().enumerate() {
        if slot.name.as_deref() == Some(MARKER) {
            count += 1;
            total = total.saturating_add(slot.size);
        } else if slot.size == 24 && slot.align >= 8 && !slot.scalable {
            slots.push(SlotId::from_usize(idx));
            is_cand_slot[idx] = true;
        }
    }
    if count >= MAX_SBO_SLOTS_PER_FUNC || slots.is_empty() {
        return false;
    }
    let live = collect_live_insts(f);
    let mut uses = Uses::default();
    let mut cleanup_pads = Vec::new();
    let mut slot_insts: Vec<Vec<InstId>> = vec![Vec::new(); f.slots.len()];
    for &id in &live {
        let i = f.insts[id.index()];
        if matches!(i.op, Opcode::CatchSwitch | Opcode::CatchPad | Opcode::CatchRet) {
            return false;
        }
        if i.op == Opcode::CleanupPad {
            cleanup_pads.push(block(f, id));
        }
        for_each_inst_value_use(f, &i, |v| {
            uses.entry(v).or_default().push(id);
            if f.value_type(v) == Some(P)
                && let Some((s, _)) = slot_and_const_offset(f, v)
                && is_cand_slot[s.index()]
            {
                let list = &mut slot_insts[s.index()];
                if list.last().copied() != Some(id) {
                    list.push(id);
                }
            }
        });
    }
    // Plan against one immutable CFG. All references used during commit are
    // instruction IDs, so splitting a block for another slot is harmless.
    let scan = Scan {
        f,
        m,
        summary,
        cfg,
        dom,
        live,
        cleanup_pads,
        slot_insts,
        uses,
        nocap_cache: RefCell::new(FxHashMap::default()),
    };
    let mut plans = Vec::new();
    let mut calls = f.aux_calls.len();
    for slot in slots.into_iter().take(32) {
        let Some(plan) = scan.plan(slot) else { continue };
        let bytes = plan.buffer_bytes();
        let added = if plan.has_growth { 2 * plan.sites.len() } else { 0 };
        if calls + added > u16::MAX as usize || total.saturating_add(bytes) > MAX_TOTAL_SBO_BYTES {
            continue;
        }
        calls += added;
        total += bytes;
        plans.push(plan);
        if count + plans.len() == MAX_SBO_SLOTS_PER_FUNC {
            break;
        }
    }
    if plans.is_empty() {
        return false;
    }
    for plan in plans {
        rewrite::apply(f, plan);
    }
    if crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads(f).is_none() {
        f.recompute_cfg();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        CallingConv, ExternAction, InterpConfig, InterpError, InterpStatus, InterpValue as Val,
        Interpreter, ModuleBuilder, Pointer, ShadowMemory, Signature, TargetSpec, verify_module,
    };

    #[derive(Default)]
    pub(super) struct Heap {
        pub(super) live: FxHashMap<Pointer, usize>,
        pub(super) allocs: usize,
        pub(super) frees: usize,
        pub(super) reallocs: usize,
        pub(super) fail: bool,
    }

    thread_local! {
        pub(super) static HEAP: RefCell<Heap> = RefCell::default();
    }

    type Reply = Result<ExternAction, InterpError>;

    pub(super) fn allocate(mem: &mut ShadowMemory, args: &[Val]) -> Reply {
        let size = args[0].as_u64().unwrap() as usize;
        assert_eq!(args[1], Val::i64(8));
        let p = HEAP.with_borrow_mut(|h| {
            if h.fail {
                return Pointer::NULL;
            }
            let p = mem.alloc_external(&vec![0; size], 8, true);
            h.live.insert(p, size);
            h.allocs += 1;
            p
        });
        Ok(ExternAction::Return(vec![Val::Ptr(p)]))
    }

    fn take(h: &mut Heap, args: &[Val]) -> Pointer {
        let Val::Ptr(p) = args[0] else { panic!("not a pointer") };
        let old = h.live.remove(&p).expect("free/realloc of stack or stale pointer");
        assert_eq!(args[1], Val::i64(old as i64));
        assert_eq!(args[2], Val::i64(8));
        p
    }

    pub(super) fn release(_: &mut ShadowMemory, args: &[Val]) -> Reply {
        HEAP.with_borrow_mut(|h| {
            take(h, args);
            h.frees += 1;
        });
        Ok(ExternAction::Return(vec![]))
    }

    fn reallocate(mem: &mut ShadowMemory, args: &[Val]) -> Reply {
        let p = HEAP.with_borrow_mut(|h| {
            let old = take(h, args);
            let mut bytes = mem.read_alloc_bytes(old.alloc.unwrap()).unwrap().to_vec();
            bytes.resize(args[3].as_u64().unwrap() as usize, 0);
            let p = mem.alloc_external(&bytes, 8, true);
            h.live.insert(p, bytes.len());
            h.reallocs += 1;
            p
        });
        Ok(ExternAction::Return(vec![Val::Ptr(p)]))
    }

    pub(super) fn raise(_: &mut ShadowMemory, _: &[Val]) -> Reply {
        Ok(ExternAction::Unwind { exn_ptr: Pointer::NULL, selector: 1 })
    }

    pub(super) fn maybe_raise(mem: &mut ShadowMemory, args: &[Val]) -> Reply {
        if args[0] == Val::i64(0) {
            Ok(ExternAction::Return(vec![]))
        } else {
            raise(mem, args)
        }
    }

    pub(super) fn ext(m: &mut ModuleBuilder, name: &str, params: &[TypeId], ret: &[TypeId]) -> FuncId {
        m.declare_extern(name, Signature::new(params.to_vec(), ret.to_vec(), CallingConv::C))
    }

    pub(super) fn field(b: &mut FunctionBuilder<'_>, base: ValueId, n: u128) -> ValueId {
        let c = b.const_int(I, n);
        b.ptr_offset(base, c)
    }

    fn fixture(fixed: bool, reserve: bool, bad: &str) -> (Module, FuncId) {
        let mut m = ModuleBuilder::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let alloc = ext(&mut m, "___rust_alloc", &[I, I], &[P]);
        let free = ext(&mut m, "___rust_dealloc", &[P, I, I], &[]);
        let realloc = ext(&mut m, "___rust_realloc", &[P, I, I, I], &[P]);
        let oom = ext(&mut m, "__rust_alloc_error_handler", &[I, I], &[]);
        let hook = ext(&mut m, "hook", &[I], &[]);
        let unknown = ext(&mut m, "unknown", &[P], &[]);
        let pers = ext(&mut m, "personality", &[], &[]);
        let grow = m.declare_function(
            if reserve { "alloc::raw_vec::RawVec::reserve" } else { "alloc::raw_vec::RawVec::grow_one" },
            if reserve { vec![P, I, I] } else { vec![P] }, vec![], CallingConv::Rust,
        );
        {
            let mut b = m.build_function(grow);
            let entry = b.create_block();
            let new = b.create_block();
            let old = b.create_block();
            let merge = b.create_block();
            let done = b.create_block();
            let fail = b.create_block();
            b.switch_to_block(entry);
            let s = b.param(0);
            let ptr = field(&mut b, s, 8);
            let cap = b.load(s, I, 8);
            let zero = b.const_int(I, 0);
            let eight = b.const_int(I, 8);
            let empty = b.icmp(ICmpPred::Eq, cap, zero);
            let twice = b.add(cap, cap);
            let target = if reserve {
                let req = b.add(b.param(1), b.param(2));
                let enough = b.icmp(ICmpPred::Ule, req, cap);
                let slow = b.create_block();
                let fast = b.create_block();
                b.branch(enough, fast, slow);
                b.switch_to_block(fast);
                b.ret(&[]);
                b.switch_to_block(slow);
                let large = b.icmp(ICmpPred::Ugt, req, twice);
                b.select(large, req, twice)
            } else {
                b.select(empty, eight, twice)
            };
            let bytes = b.mul(target, eight);
            b.branch(empty, new, old);
            b.switch_to_block(new);
            let p = b.call(alloc, &[bytes, eight], P, None, None).unwrap();
            b.jump(merge);
            b.switch_to_block(old);
            let prev = b.load(ptr, P, 8);
            let size = b.mul(cap, eight);
            let q = b.call(realloc, &[prev, size, eight, bytes], P, None, None).unwrap();
            b.jump(merge);
            b.switch_to_block(merge);
            let (_, result) = b.phi(P, &[(new, p), (old, q)]);
            let null = b.const_zero(P);
            let failed = b.icmp(ICmpPred::Eq, result, null);
            b.branch(failed, fail, done);
            b.switch_to_block(fail);
            b.call(oom, &[bytes, eight], V, None, None);
            b.unreachable();
            b.switch_to_block(done);
            b.store(ptr, result, 8);
            b.store(s, target, 8);
            b.ret(&[]);
            b.finish();
        }
        let drop = m.declare_function("drop_vec", vec![P], vec![], CallingConv::Rust);
        {
            let mut b = m.build_function(drop);
            let entry = b.create_block();
            let dealloc = b.create_block();
            let done = b.create_block();
            b.switch_to_block(entry);
            let base = b.param(0);
            let cap = b.load(base, I, 8);
            let zero = b.const_int(I, 0);
            let empty = b.icmp(ICmpPred::Eq, cap, zero);
            b.branch(empty, done, dealloc);
            b.switch_to_block(dealloc);
            let field = field(&mut b, base, 8);
            let ptr = b.load(field, P, 8);
            let eight = b.const_int(I, 8);
            let size = b.mul(cap, eight);
            b.call(free, &[ptr, size, eight], V, None, None);
            b.jump(done);
            b.switch_to_block(done);
            b.ret(&[]);
            b.finish();
        }
        let id = m.declare_function("push", vec![I, I], vec![I], CallingConv::Rust);
        let mut b = m.build_function(id);
        let entry = b.create_block();
        let head = b.create_block();
        let check = b.create_block();
        let push = b.create_block();
        let exit = b.create_block();
        let read = b.create_block();
        let next = b.create_block();
        let destroy = b.create_block();
        let pad = b.create_block();
        b.switch_to_block(entry);
        b.func_mut().meta.personality = Some(pers);
        let slot = b.create_slot(24, 8);
        let base = b.addr_of_slot(slot);
        let ptr = field(&mut b, base, 8);
        let length = field(&mut b, base, 16);
        let zero = b.const_int(I, 0);
        let one = b.const_int(I, 1);
        let eight = b.const_int(I, 8);
        let (k, initial) = if fixed {
            let ok = b.create_block();
            let fail = b.create_block();
            let p = b.call(alloc, &[eight, eight], P, None, None).unwrap();
            let null = b.const_zero(P);
            let failed = b.icmp(ICmpPred::Eq, p, null);
            b.branch(failed, fail, ok);
            b.switch_to_block(fail);
            b.call(oom, &[eight, eight], V, None, None);
            b.unreachable();
            b.switch_to_block(ok);
            (one, p)
        } else {
            (zero, b.cast(Opcode::IntToPtr, eight, P))
        };
        b.store(base, k, 8);
        b.store(ptr, initial, 8);
        b.store(length, zero, 8);
        match bad {
            "escape" => {
                let p = b.load(ptr, P, 8);
                let out = b.create_slot(8, 8);
                let addr = b.addr_of_slot(out);
                b.store(addr, p, 8);
            }
            "unknown" => { b.call(unknown, &[base], V, None, None); }
            _ => {}
        }
        b.jump(head);
        b.switch_to_block(head);
        let n = b.param(0);
        let len = b.load(length, I, 8);
        let more = b.icmp(ICmpPred::Ult, len, n);
        b.branch(more, check, exit);
        b.switch_to_block(check);
        let cur = b.load(length, I, 8);
        if reserve {
            b.invoke(grow, &[base, cur, one], V, push, pad, None, None);
        } else {
            let slow = b.create_block();
            let cap = b.load(base, I, 8);
            let full = b.icmp(ICmpPred::Eq, cur, cap);
            b.branch(full, slow, push);
            b.switch_to_block(slow);
            b.invoke(grow, &[base], V, push, pad, None, None);
        }
        b.switch_to_block(push);
        let p = b.load(ptr, P, 8);
        let off = b.mul(cur, eight);
        let dst = b.ptr_offset(p, off);
        let inc = b.add(cur, one);
        b.store(dst, inc, 8);
        b.store(length, inc, 8);
        b.jump(head);
        b.switch_to_block(exit);
        b.invoke(hook, &[b.param(1)], V, read, pad, None, None);
        b.switch_to_block(read);
        let (idx, i) = b.phi(I, &[(exit, zero)]);
        let (acc, sum) = b.phi(I, &[(exit, zero)]);
        let more = b.icmp(ICmpPred::Ult, i, len);
        b.branch(more, next, destroy);
        b.switch_to_block(next);
        let p = b.load(ptr, P, 8);
        let off = b.mul(i, eight);
        let src = b.ptr_offset(p, off);
        let x = b.load(src, I, 8);
        let multiplier = b.const_int(I, 257);
        let hash = b.mul(sum, multiplier);
        let hash = b.add(hash, x);
        let inc = b.add(i, one);
        b.add_phi_incoming(idx, next, inc);
        b.add_phi_incoming(acc, next, hash);
        b.jump(read);
        b.switch_to_block(destroy);
        let result = if bad == "cap" { b.load(base, I, 8) } else { sum };
        let cap = b.load(base, I, 8);
        let empty = b.icmp(ICmpPred::Eq, cap, zero);
        let done = b.create_block();
        let release = b.create_block();
        b.branch(empty, done, release);
        b.switch_to_block(release);
        let p = b.load(ptr, P, 8);
        let size = b.mul(cap, eight);
        b.call(free, &[p, size, eight], V, None, None);
        b.jump(done);
        b.switch_to_block(done);
        b.ret(&[result]);
        b.switch_to_block(pad);
        let (_, exn) = b.landingpad(P, pers, true, vec![]);
        b.call(drop, &[base], V, None, None);
        b.resume(exn);
        b.finish();
        let mut module = m.finish();
        module.defined_func_mut(drop).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&module).unwrap();
        (module, id)
    }

    fn promote_with_summary(m: &mut Module, id: FuncId, with_summary: bool) -> bool {
        let snapshot = m.clone();
        let summary = with_summary.then(|| HeapOptSummary::compute(&snapshot));
        let f = m.defined_func_mut(id).unwrap();
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let changed = promote_local_vec_sbo(f, &snapshot, summary.as_ref(), &cfg, &dom);
        verify_module(m).unwrap();
        changed
    }

    pub(super) fn promote(m: &mut Module, id: FuncId) -> bool {
        promote_with_summary(m, id, false)
    }

    fn run(m: &Module, id: FuncId, n: i64, unwind: bool, fail: bool) -> (usize, usize, usize) {
        HEAP.set(Heap { fail, ..Heap::default() });
        let mut vm = Interpreter::new(m, InterpConfig::default());
        vm.register_extern("___rust_alloc", allocate);
        vm.register_extern("___rust_dealloc", release);
        vm.register_extern("___rust_realloc", reallocate);
        vm.register_extern("__rust_alloc_error_handler", raise);
        vm.register_extern("hook", maybe_raise);
        let out = vm.run(id, &[Val::i64(n), Val::i64(i64::from(unwind))]).unwrap();
        if unwind || fail {
            assert!(matches!(out.status, InterpStatus::Unwound { .. }));
        } else {
            let hash = (1..=n).fold(0i64, |h, x| h.wrapping_mul(257).wrapping_add(x));
            assert_eq!(out.status, InterpStatus::Returned(vec![Val::i64(hash)]));
        }
        HEAP.with_borrow(|h| {
            assert!(h.live.is_empty());
            (h.allocs, h.frees, h.reallocs)
        })
    }

    #[test]
    fn inline_spill_and_heap_growth() {
        for fixed in [false, true] {
            for reserve in [false, true] {
                let (mut m, id) = fixture(fixed, reserve, "");
                run(&m, id, 129, false, false);
                assert!(promote(&mut m, id));
                for n in [0, 1, 31, 32] {
                    assert_eq!(run(&m, id, n, false, false), (0, 0, 0));
                }
                assert_eq!(run(&m, id, 33, false, false), (1, 1, 0));
                assert_eq!(run(&m, id, 129, false, false), (1, 1, 2));
            }
        }
    }

    #[test]
    fn cleanup_before_during_and_after_spill() {
        for reserve in [false, true] {
            let (mut m, id) = fixture(false, reserve, "");
            assert!(promote(&mut m, id));
            assert_eq!(run(&m, id, 32, true, false), (0, 0, 0));
            assert_eq!(run(&m, id, 33, false, true), (0, 0, 0));
            assert_eq!(run(&m, id, 33, true, false), (1, 1, 0));
        }
    }

    #[test]
    fn reject_observable_headers_and_pointer_escape() {
        for bad in ["escape", "cap", "unknown"] {
            let (mut m, id) = fixture(false, false, bad);
            assert!(!promote(&mut m, id), "{bad}");
        }
    }

    const V0_HANDLE_ERROR: &str = "_RNvNtCs2W0zrHI5lMA_5alloc7raw_vec12handle_error__wzm4_f9";

    fn raise_align_first(_: &mut ShadowMemory, args: &[Val]) -> Reply {
        assert_eq!(args[0], Val::i64(8));
        assert_eq!(args[1], Val::i64(512));
        Ok(ExternAction::Unwind { exn_ptr: Pointer::NULL, selector: 1 })
    }

    fn run_real(m: &Module, id: FuncId, n: i64, unwind: bool, fail: bool) -> (usize, usize, usize) {
        HEAP.set(Heap { fail, ..Heap::default() });
        let mut vm = Interpreter::new(m, InterpConfig::default());
        vm.register_extern("___rust_alloc", allocate);
        vm.register_extern("___rust_dealloc", release);
        vm.register_extern("___rust_realloc", reallocate);
        vm.register_extern(V0_HANDLE_ERROR, raise_align_first);
        vm.register_extern("hook", maybe_raise);
        let out = vm.run(id, &[Val::i64(n), Val::i64(i64::from(unwind))]).unwrap();
        if unwind || fail {
            assert!(matches!(out.status, InterpStatus::Unwound { .. }));
        } else {
            let hash = (1..=n).fold(0i64, |h, x| h.wrapping_mul(257).wrapping_add(x));
            assert_eq!(out.status, InterpStatus::Returned(vec![Val::i64(hash)]));
        }
        HEAP.with_borrow(|h| {
            assert!(h.live.is_empty());
            (h.allocs, h.frees, h.reallocs)
        })
    }

    #[derive(Clone, Copy)]
    enum InitMode { LenFirst, Memset, MemsetInterveningLoad }

    #[derive(Clone, Copy)]
    enum GrowthMode { V0GrowOne, V0DoReserveAndHandle }

    #[derive(Clone, Copy)]
    enum ReadMode { MultiBlockAndNoCapture, StaleMultiBlock, CapturingCallee }

    fn real_ir_fixture(
        init: InitMode, growth: GrowthMode, read: ReadMode, join_phi: bool, observe_phi: bool,
    ) -> (Module, FuncId) {
        let mut m = ModuleBuilder::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        let alloc = ext(&mut m, "___rust_alloc", &[I, I], &[P]);
        let free = ext(&mut m, "___rust_dealloc", &[P, I, I], &[]);
        let realloc = ext(&mut m, "___rust_realloc", &[P, I, I, I], &[P]);
        let oom = ext(&mut m, V0_HANDLE_ERROR, &[I, I], &[]);
        let hook = ext(&mut m, "hook", &[I], &[]);
        let pers = ext(&mut m, "personality", &[], &[]);
        let (grow_name, grow_params) = match growth {
            GrowthMode::V0GrowOne => (
                "_RNvMs7_NtCs2W0zrHI5lMA_5alloc7raw_vecINtB5_6RawVechE8grow_oneB7___wzm12_f34",
                vec![P],
            ),
            GrowthMode::V0DoReserveAndHandle => (
                "_RINvNvMs5_NtCs2W0zrHI5lMA_5alloc7raw_vecINtB8_11RawVecInnerpE7reserve21do_reserve_and_handleNtNtBa_5alloc6GlobalECskDAl_10systems100__wzm7_f11",
                vec![P, I, I, I, I],
            ),
        };
        let grow = m.declare_function(grow_name, grow_params, vec![], CallingConv::Rust);
        {
            let mut b = m.build_function(grow);
            let [entry, new_b, old_b, check, die, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let h = b.param(0);
            let zero = b.const_int(I, 0);
            let eight = b.const_int(I, 8);
            let ptr = b.ptr_offset(h, eight);
            let cap = b.load(h, I, 8);
            let p = b.load(ptr, P, 8);
            let target = match growth {
                GrowthMode::V0GrowOne => {
                    let doubled = b.add(cap, cap);
                    let empty = b.icmp(ICmpPred::Eq, cap, zero);
                    let four = b.const_int(I, 4);
                    b.select(empty, four, doubled)
                }
                GrowthMode::V0DoReserveAndHandle => {
                    let need = b.add(b.param(1), b.param(2));
                    let doubled = b.add(cap, cap);
                    let big = b.icmp(ICmpPred::Ugt, need, doubled);
                    b.select(big, need, doubled)
                }
            };
            let new_bytes = b.mul(target, eight);
            let old_bytes = b.mul(cap, eight);
            let fresh = b.icmp(ICmpPred::Eq, cap, zero);
            b.branch(fresh, new_b, old_b);
            b.switch_to_block(new_b);
            let a = b.call(alloc, &[new_bytes, eight], P, None, None).unwrap();
            b.jump(check);
            b.switch_to_block(old_b);
            let r = b.call(realloc, &[p, old_bytes, eight, new_bytes], P, None, None).unwrap();
            b.jump(check);
            b.switch_to_block(check);
            let (_, next) = b.phi(P, &[(new_b, a), (old_b, r)]);
            let null = b.const_zero(P);
            let failed = b.icmp(ICmpPred::Eq, next, null);
            b.branch(failed, die, done);
            b.switch_to_block(die);
            b.call(oom, &[eight, new_bytes], V, None, None);
            b.unreachable();
            b.switch_to_block(done);
            b.store(h, target, 8);
            b.store(ptr, next, 8);
            b.ret(&[]);
            b.finish();
        }
        let drop_id = m.declare_function("drop_glue_v0", vec![P], vec![], CallingConv::Rust);
        {
            let mut b = m.build_function(drop_id);
            let [entry, rel, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let h = b.param(0);
            let zero = b.const_int(I, 0);
            let eight = b.const_int(I, 8);
            let cap = b.load(h, I, 8);
            let empty = b.icmp(ICmpPred::Eq, cap, zero);
            b.branch(empty, done, rel);
            b.switch_to_block(rel);
            let ptr = b.ptr_offset(h, eight);
            let p = b.load(ptr, P, 8);
            let bytes = b.mul(cap, eight);
            b.call(free, &[p, bytes, eight], V, None, None);
            b.jump(done);
            b.switch_to_block(done);
            b.ret(&[]);
            b.finish();
        }
        let hash_fn = m.declare_function("hash_buf", vec![P, I], vec![I], CallingConv::Rust);
        {
            let mut b = m.build_function(hash_fn);
            let [entry, lp, body, done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (buf, len) = (b.param(0), b.param(1));
            let (z, one, eight, mult) = (b.const_int(I, 0), b.const_int(I, 1), b.const_int(I, 8), b.const_int(I, 257));
            if matches!(read, ReadMode::CapturingCallee) {
                let leak = b.create_slot(8, 8);
                let lp_slot = b.addr_of_slot(leak);
                b.store(lp_slot, buf, 8);
                let _ = b.cast(Opcode::PtrToInt, buf, I);
            }
            b.jump(lp);
            b.switch_to_block(lp);
            let (ip, i) = b.phi(I, &[(entry, z)]);
            let (hp, h) = b.phi(I, &[(entry, z)]);
            let more = b.icmp(ICmpPred::Slt, i, len);
            b.branch(more, body, done);
            b.switch_to_block(body);
            let off = b.mul(i, eight);
            let ep = b.ptr_offset(buf, off);
            let x = b.load(ep, I, 8);
            let h1 = b.mul(h, mult);
            let h2 = b.add(h1, x);
            let ni = b.add(i, one);
            b.add_phi_incoming(ip, body, ni);
            b.add_phi_incoming(hp, body, h2);
            b.jump(lp);
            b.switch_to_block(done);
            b.ret(&[h]);
            b.finish();
        }
        let id = m.declare_function("real_vec_driver", vec![I, I], vec![I], CallingConv::Rust);
        {
            let mut b = m.build_function(id);
            let [entry, lp, push_blk, cold, cont, write, after, mid, finish, pad] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (n, unwind) = (b.param(0), b.param(1));
            let (zero, one, eight, sixteen) =
                (b.const_int(I, 0), b.const_int(I, 1), b.const_int(I, 8), b.const_int(I, 16));
            let slot = b.create_slot(24, 8);
            let base = b.addr_of_slot(slot);
            let ptr = b.ptr_offset(base, eight);
            let len_f = b.ptr_offset(base, sixteen);
            let dangling = b.cast(Opcode::IntToPtr, eight, P);
            match init {
                InitMode::LenFirst => {
                    b.store(len_f, zero, 8);
                    b.store(base, zero, 8);
                    b.store(ptr, dangling, 8);
                }
                InitMode::Memset => {
                    let z8 = b.const_int(TypeId::I8, 0);
                    let c24 = b.const_int(I, 24);
                    b.memset(base, z8, c24, 8, false);
                    b.store(ptr, dangling, 8);
                }
                InitMode::MemsetInterveningLoad => {
                    let z8 = b.const_int(TypeId::I8, 0);
                    let c24 = b.const_int(I, 24);
                    b.memset(base, z8, c24, 8, false);
                    let _ = b.load(len_f, I, 8);
                    b.store(ptr, dangling, 8);
                }
            }
            b.jump(lp);
            b.switch_to_block(lp);
            let (ip, i) = b.phi(I, &[(entry, zero)]);
            let more = b.icmp(ICmpPred::Slt, i, n);
            b.branch(more, push_blk, after);
            b.switch_to_block(push_blk);
            let cur_cap = b.load(base, I, 8);
            let cur_len = b.load(len_f, I, 8);
            match growth {
                GrowthMode::V0GrowOne => {
                    let full = b.icmp(ICmpPred::Eq, cur_cap, cur_len);
                    b.branch(full, cold, write);
                }
                GrowthMode::V0DoReserveAndHandle => {
                    let spare = b.sub(cur_cap, cur_len);
                    let need = b.icmp(ICmpPred::Ult, spare, one);
                    b.branch(need, cold, write);
                }
            }
            b.switch_to_block(cold);
            match growth {
                GrowthMode::V0GrowOne => { b.invoke(grow, &[base], V, cont, pad, None, None); }
                GrowthMode::V0DoReserveAndHandle => {
                    b.invoke(grow, &[base, cur_len, one, eight, eight], V, cont, pad, None, None);
                }
            }
            b.switch_to_block(cont);
            b.jump(write);
            b.switch_to_block(write);
            if join_phi {
                let c_obs = if observe_phi { one } else { cur_len };
                let _ = b.phi(I, &[(push_blk, cur_len), (cont, c_obs)]);
            }
            let p = b.load(ptr, P, 8);
            let off = b.mul(cur_len, eight);
            let dst = b.ptr_offset(p, off);
            let val = b.add(i, one);
            b.store(dst, val, 8);
            let next_len = b.add(cur_len, one);
            b.store(len_f, next_len, 8);
            let ni = b.add(i, one);
            b.add_phi_incoming(ip, write, ni);
            b.jump(lp);
            b.switch_to_block(after);
            let hook_ok = b.create_block();
            b.invoke(hook, &[unwind], V, hook_ok, pad, None, None);
            b.switch_to_block(hook_ok);
            let p_after = b.load(ptr, P, 8);
            let l_after = b.load(len_f, I, 8);
            b.jump(mid);
            b.switch_to_block(mid);
            if matches!(read, ReadMode::StaleMultiBlock) {
                b.store(len_f, l_after, 8);
            }
            let h = b.call(hash_fn, &[p_after, l_after], I, None, None).unwrap();
            b.jump(finish);
            b.switch_to_block(finish);
            b.call(drop_id, &[base], V, None, None);
            b.ret(&[h]);
            b.switch_to_block(pad);
            let (_, exn) = b.landingpad(P, pers, true, vec![]);
            b.call(drop_id, &[base], V, None, None);
            b.resume(exn);
            b.finish();
        }
        let mut module = m.finish();
        module.defined_func_mut(drop_id).unwrap().meta.linkage = Linkage::Internal;
        module.defined_func_mut(hash_fn).unwrap().meta.linkage = Linkage::Internal;
        verify_module(&module).unwrap();
        (module, id)
    }

    #[test]
    fn real_rust_v0_shapes_promote_and_preserve_semantics() {
        for (init, growth, with_summary) in [
            (InitMode::LenFirst, GrowthMode::V0GrowOne, true),
            (InitMode::Memset, GrowthMode::V0DoReserveAndHandle, false),
        ] {
            let (mut m, id) = real_ir_fixture(init, growth, ReadMode::MultiBlockAndNoCapture, true, false);
            run_real(&m, id, 40, false, false);
            assert!(promote_with_summary(&mut m, id, with_summary));
            for n in [0, 1, 32] {
                assert_eq!(run_real(&m, id, n, false, false), (0, 0, 0));
            }
            assert_eq!(run_real(&m, id, 33, false, false), (1, 1, 0));
            assert_eq!(run_real(&m, id, 32, true, false), (0, 0, 0));
            assert_eq!(run_real(&m, id, 33, false, true), (0, 0, 0));
            assert_eq!(run_real(&m, id, 33, true, false), (1, 1, 0));
        }
    }

    #[test]
    fn real_rust_v0_shapes_reject_stale_capture_and_observable_phi() {
        for (init, read, obs) in [
            (InitMode::MemsetInterveningLoad, ReadMode::MultiBlockAndNoCapture, false),
            (InitMode::LenFirst, ReadMode::StaleMultiBlock, false),
            (InitMode::LenFirst, ReadMode::CapturingCallee, false),
            (InitMode::LenFirst, ReadMode::MultiBlockAndNoCapture, true),
        ] {
            let (mut m, id) = real_ir_fixture(init, GrowthMode::V0GrowOne, read, true, obs);
            assert!(!promote_with_summary(&mut m, id, true));
        }
    }
}
