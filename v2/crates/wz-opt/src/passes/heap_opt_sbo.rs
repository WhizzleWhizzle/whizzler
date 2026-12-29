//! Promote a single-owner RawVec header only after checking its entire use graph.
use super::*;
use wz_ir::{FunctionBuilder, RegionKind};

#[path = "heap_opt_sbo_rewrite.rs"]
mod rewrite;

const MAX_SBO_SLOTS_PER_FUNC: usize = 4;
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
    cap_store: InstId,
    ptr_store: InstId,
    alloc: Option<InstId>,
    layout: Layout,
    direct: Option<Direct>,
    sites: Vec<(InstId, Action)>,
}

fn signature(m: &Module, id: FuncId, params: &[TypeId], returns: &[TypeId]) -> bool {
    m.func_signature(id).is_some_and(|s| {
        !s.variadic && s.params == params && s.returns == returns
            && s.param_attrs.iter().all(|a| *a == wz_ir::ParamAttrs::PLAIN)
    })
}

fn allocator(m: &Module, id: FuncId) -> bool {
    classify_callee_allocator(m, id) == Some(AllocatorKind::Alloc)
        && m.func_name(id).is_some_and(|s| s.ends_with("rust_alloc"))
        && signature(m, id, &[I, I], &[P])
}

fn find_direct(m: &Module, summary: Option<&HeapOptSummary>) -> Option<Direct> {
    let ids = || m.extern_funcs.iter().map(|e| e.id).chain(m.functions.iter().map(|f| f.id));
    let alloc = if let Some(s) = summary {
        s.alloc_callees.iter().copied().filter(|&id| allocator(m, id)).min_by_key(|id| id.raw())?
    } else {
        ids().find(|&id| allocator(m, id))?
    };
    ids().find_map(|oom| {
        let name = m.func_name(oom)?;
        let size_first = matches!(name, "__rust_alloc_error_handler" | "___rust_alloc_error_handler")
            || name.ends_with("7___rustc26___rust_alloc_error_handler");
        if !size_first && !matches!(name, "handle_alloc_error" | "alloc::alloc::handle_alloc_error")
            && !name.ends_with("5alloc5alloc18handle_alloc_error")
        {
            return None;
        }
        signature(m, oom, &[I, I], &[]).then_some(Direct { alloc, oom, size_first })
    })
}

fn callee(f: &Function, i: Inst) -> Option<FuncId> {
    if !matches!(i.op, Opcode::Call | Opcode::Invoke) {
        return None;
    }
    let cd = f.aux_calls.get(i.aux as usize)?;
    match cd.target {
        CallTarget::Direct(id) if cd.funclet.is_none() && cd.fixed_arg_count.is_none() => Some(id),
        _ => None,
    }
}

fn growth(m: &Module, id: FuncId, argc: usize) -> Option<Action> {
    let name = m.func_name(id)?;
    let mangled = name.trim_start_matches('_');
    let raw = (mangled.starts_with('R') || mangled.starts_with("ZN"))
        && name.contains("5alloc7raw_vec");
    let method = |owner: &str, method: &str| {
        name == format!("alloc::raw_vec::{owner}::{method}")
            || (raw && name.contains(format!("{}{owner}", owner.len()).as_str())
                && name.split_once(format!("{}{method}", method.len()).as_str()).is_some_and(|(_, tail)| {
                    tail.is_empty() || tail.starts_with("17h") || tail.starts_with('C')
                }))
    };
    match argc {
        1 if method("RawVec", "grow_one") && signature(m, id, &[P], &[]) => Some(Action::Grow),
        3 if (method("RawVec", "reserve") || method("RawVec", "reserve_exact"))
            && signature(m, id, &[P, I, I], &[]) => Some(Action::Reserve),
        5 if method("RawVecInner", "do_reserve_and_handle")
            && signature(m, id, &[P, I, I, I, I], &[]) => Some(Action::Reserve),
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

fn fixed(
    f: &Function, m: &Module, cfg: &CfgInfo, uses: &Uses, store: InstId, k: u128,
) -> Option<(InstId, Layout)> {
    let p = stored(f, store);
    let id = def(f, p)?;
    let alloc = f.insts[id.index()];
    let bb = block(f, id);
    let ok = block(f, store);
    if alloc.op != Opcode::Call || !allocator(m, callee(f, alloc)?) || cfg.preds(ok) != [bb] {
        return None;
    }
    let [sz, al] = call_arg_slice(f, &alloc) else { return None };
    let bytes = number(f, ValueId::new(*sz))?;
    let align = number(f, ValueId::new(*al))?;
    if bytes > 256 || !bytes.is_multiple_of(k) || uses.get(&p)?.len() != 2 {
        return None;
    }
    let term = f.blocks[bb.index()].last_inst;
    let br = f.insts[term.index()];
    if br.op != Opcode::Branch {
        return None;
    }
    let ops = f.inst_raw_operands(&br);
    let cond = ValueId::new(ops[0]);
    let cmp = f.insts[def(f, cond)?.index()];
    if cmp.op != Opcode::ICmp || only(uses, cond)? != term {
        return None;
    }
    let pair = f.inst_raw_operands(&cmp);
    if !(pair[0] == p.raw() && is_const_null_ptr(f, ValueId::new(pair[1]))
        || pair[1] == p.raw() && is_const_null_ptr(f, ValueId::new(pair[0])))
    {
        return None;
    }
    let (success, fail) = match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => (ops[2], ops[1]),
        ICmpPred::Ne => (ops[1], ops[2]),
        _ => return None,
    };
    let last = f.blocks[BlockId::new(fail).index()].last_inst;
    if success != ok.raw() || success == fail
        || !matches!(f.insts[last.index()].op, Opcode::Unreachable | Opcode::Trap)
    {
        return None;
    }
    Some((id, Layout { size: bytes / k, align }))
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
        && m.func_name(id).is_some_and(|s| s.ends_with("rust_dealloc"))
        && signature(m, id, &[P, I, I], &[])
}

fn glue_layout(m: &Module, id: FuncId) -> Option<Layout> {
    let f = m.defined_func(id)?;
    let mut caps = FxHashSet::default();
    let mut free = None;
    for iid in collect_live_insts(f) {
        let i = f.insts[iid.index()];
        if i.op == Opcode::Load && f.inst_raw_operands(&i)[0] == f.params[0].raw()
            && f.value_type(i.result) == Some(I)
        {
            caps.insert(i.result);
        }
        if matches!(i.op, Opcode::Call | Opcode::Invoke)
            && (!dealloc(m, callee(f, i)?) || free.replace(i).is_some())
        {
            return None;
        }
    }
    let call = free?;
    let [_, bytes, al] = call_arg_slice(f, &call) else { return None };
    Some(Layout {
        size: stride(f, ValueId::new(*bytes), &caps)?.1,
        align: number(f, ValueId::new(*al))?,
    })
}

// Restrict buffer borrows to a single block and one ownership epoch. A phi,
// select, ptr-to-int, stored pointer or an unclassified argument ends the proof.
fn fresh(f: &Function, v: ValueId, at: InstId, barriers: &FxHashSet<InstId>) -> bool {
    let Some(start) = def(f, v) else { return false };
    let mut cur = f.inst_links[at.index()].prev;
    while cur.is_valid() {
        if cur == start {
            return true;
        }
        if barriers.contains(&cur) {
            return false;
        }
        cur = f.inst_links[cur.index()].prev;
    }
    false
}

#[derive(Default)]
struct Facts {
    stores: Vec<(InstId, u64)>,
    accesses: FxHashSet<InstId>,
    caps: FxHashSet<ValueId>,
    lens: FxHashSet<ValueId>,
    pointers: Vec<ValueId>,
    sites: FxHashMap<InstId, Action>,
    barriers: FxHashSet<InstId>,
    layout: Option<Layout>,
    byte_uses: FxHashSet<(ValueId, InstId)>,
}

impl Facts {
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
        for &id in &scan.live {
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
                    self.barriers.insert(id);
                }
                Opcode::Call | Opcode::Invoke if off == 0 && !i.result.is_valid() => {
                    let cid = callee(f, i)?;
                    let action = if let Some(a) = growth(m, cid, args.len()) {
                        a
                    } else if args.len() == 1 && check_buffer_only_drop_glue(m, summary, cid) {
                        self.witness(glue_layout(m, cid)?)?;
                        Action::Drop
                    } else {
                        return None;
                    };
                    self.sites.insert(id, action);
                    self.barriers.insert(id);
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
                        let cid = callee(f, i)?;
                        if let Some(e) = m.extern_func(cid)
                            && matches!(e.name.as_str(), "memcmp" | "_memcmp" | "bcmp" | "_bcmp")
                            && signature(m, cid, &[P, P, I], &[TypeId::I32])
                            && (first || args[1] == v.raw())
                        {
                            continue;
                        }
                        if root != v || !first || !dealloc(m, cid) || i.result.is_valid() {
                            return None;
                        }
                        let bytes = ValueId::new(args[1]);
                        let (cap, size) = stride(f, bytes, &self.caps)?;
                        if !fresh(f, cap, id, &self.barriers) {
                            // A zero-capacity guard commonly loads cap in the parent.
                            self.sites.insert(id, Action::Free(v));
                            let [parent] = scan.cfg.preds(block(f, id)) else { return None };
                            let term = f.blocks[parent.index()].last_inst;
                            if !fresh(f, cap, term, &self.barriers)
                                || !uses.get(&cap)?.iter().any(|&u| self.guard(scan, cap, u) == Some(id))
                            {
                                return None;
                            }
                        }
                        let align = number(f, ValueId::new(args[2]))?;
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
                        self.barriers.insert(id);
                        self.accesses.insert(id);
                    }
                    _ => return None,
                }
            }
        }
        for (root, id) in borrows {
            if !fresh(f, root, id, &self.barriers) {
                return None;
            }
        }
        Some(())
    }

    // Only a canonical diamond with no observable choice at the join may use
    // capacity as a predicate. In particular, reject phis even on the bypass.
    fn guard(&self, scan: &Scan<'_>, cap: ValueId, id: InstId) -> Option<InstId> {
        let f = scan.f;
        let cmp = f.insts[id.index()];
        if cmp.op != Opcode::ICmp {
            return None;
        }
        let ops = f.inst_raw_operands(&cmp);
        let other = ValueId::new(ops[usize::from(ops[0] == cap.raw())]);
        let drop = number(f, other) == Some(0);
        let branch = only(&scan.uses, cmp.result)?;
        let term = f.insts[branch.index()];
        if term.op != Opcode::Branch || !fresh(f, cap, branch, &self.barriers)
            || !drop && (!self.lens.contains(&other) || !fresh(f, other, branch, &self.barriers))
        {
            return None;
        }
        let arms = f.inst_raw_operands(&term);
        let eq = match ICmpPred::from_u16(cmp.aux)? {
            ICmpPred::Eq => 1,
            ICmpPred::Ne => 2,
            _ => return None,
        };
        let side = if drop { 3 - eq } else { eq };
        let cold = BlockId::new(arms[side]);
        let join = BlockId::new(arms[3 - side]);
        if cold == join || scan.cfg.preds(cold) != [block(f, branch)]
            || f.block_insts(join).any(|i| f.insts[i.index()].op == Opcode::Phi)
        {
            return None;
        }
        let mut found = None;
        for iid in f.block_insts(cold) {
            let i = f.insts[iid.index()];
            match i.op {
                Opcode::Call | Opcode::Invoke => {
                    match (drop, self.sites.get(&iid)?) {
                        (true, Action::Free(_) | Action::Drop) | (false, Action::Grow) => {}
                        _ => return None,
                    }
                    if found.replace(iid).is_some() {
                        return None;
                    }
                }
                Opcode::Jump | Opcode::ConstInt | Opcode::AddrOfSlot | Opcode::PtrOffset
                    | Opcode::Mul | Opcode::Shl => {}
                Opcode::Load if self.accesses.contains(&iid) => {}
                _ => return None,
            }
        }
        let end = f.insts[f.blocks[cold.index()].last_inst.index()];
        (f.inst_raw_operands(&end)[0] == join.raw()).then_some(found?)
    }

    fn check_sites(&self, scan: &Scan<'_>, layout: Layout) -> Option<bool> {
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
                    if !self.lens.contains(&len) || !fresh(f, len, id, &self.barriers) {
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
        (grow || reserve).then_some(grow)
    }
}

struct Scan<'a> {
    f: &'a Function,
    m: &'a Module,
    summary: Option<&'a HeapOptSummary>,
    cfg: &'a CfgInfo,
    dom: &'a DomTree,
    live: Vec<InstId>,
    uses: Uses,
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
        let cap_store = unique(0)?;
        let ptr_store = unique(8)?;
        let bb = block(f, cap_store);
        if self.cfg.succs(bb).iter().any(|&s| can_reach_block(self.cfg, s, bb)) {
            return None;
        }
        let mut init = f.block_insts(bb).filter(|id| facts.accesses.contains(id)).take(3);
        let mut pair = [init.next()?, init.next()?];
        if pair[0] == ptr_store {
            pair.swap(0, 1);
        }
        let len = init.next()?;
        if pair != [cap_store, ptr_store] || !facts.stores.contains(&(len, 16))
            || number(f, stored(f, len))? != 0
            || facts.accesses.iter().any(|&id| !self.dom.dominates(bb, block(f, id)))
        {
            return None;
        }
        facts.buffers(self)?;
        let layout = facts.layout?;
        let k = number(f, stored(f, cap_store))?;
        let alloc = if k == 0 {
            if const_dangling_ptr_align(f, stored(f, ptr_store))? != layout.align {
                return None;
            }
            None
        } else {
            let (id, l) = fixed(f, self.m, self.cfg, &self.uses, ptr_store, k)?;
            facts.witness(l)?;
            Some(id)
        };
        let direct = if facts.check_sites(self, layout)? {
            Some(find_direct(self.m, self.summary)?)
        } else {
            None
        };
        let sites = self.live.iter().filter_map(|&id| Some((id, *facts.sites.get(&id)?))).collect();
        Some(Plan { slot, cap_store, ptr_store, alloc, layout, direct, sites })
    }
}

pub(super) fn promote_local_vec_sbo(
    f: &mut Function, m: &Module, summary: Option<&HeapOptSummary>, cfg: &CfgInfo, dom: &DomTree,
) -> bool {
    if f.aux_calls.iter().any(|cd| cd.funclet.is_some())
        || f.regions.iter().any(|r| matches!(r.kind, RegionKind::EhScope { is_funclet: true, .. }))
    {
        return false;
    }
    let mut count = 0;
    let mut total = 0u32;
    let mut slots = Vec::new();
    for (idx, slot) in f.slots.iter().enumerate() {
        if slot.name.as_deref() == Some(MARKER) {
            count += 1;
            total = total.saturating_add(slot.size);
        } else if slot.size == 24 && slot.align >= 8 && !slot.scalable {
            slots.push(SlotId::from_usize(idx));
        }
    }
    if count >= MAX_SBO_SLOTS_PER_FUNC || slots.is_empty() {
        return false;
    }
    let live = collect_live_insts(f);
    let mut uses = Uses::default();
    for &id in &live {
        let i = f.insts[id.index()];
        if matches!(i.op, Opcode::CatchSwitch | Opcode::CatchPad | Opcode::CleanupPad
            | Opcode::CatchRet | Opcode::CleanupRet)
        {
            return false;
        }
        for_each_inst_value_use(f, &i, |v| uses.entry(v).or_default().push(id));
    }
    // Plan against one immutable CFG. All references used during commit are
    // instruction IDs, so splitting a block for another slot is harmless.
    let scan = Scan { f, m, summary, cfg, dom, live, uses };
    let mut plans = Vec::new();
    let mut calls = f.aux_calls.len();
    for slot in slots.into_iter().take(32) {
        let Some(plan) = scan.plan(slot) else { continue };
        let bytes = (plan.layout.capacity() * plan.layout.size) as u32;
        calls += 2 * plan.sites.len();
        if calls > u16::MAX as usize || total.saturating_add(bytes) > MAX_TOTAL_SBO_BYTES {
            break;
        }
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
    f.recompute_cfg();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use wz_ir::{
        CallingConv, ExternAction, InterpConfig, InterpError, InterpStatus, InterpValue as Val,
        Interpreter, ModuleBuilder, Pointer, ShadowMemory, Signature, TargetSpec, verify_module,
    };

    #[derive(Default)]
    struct Heap {
        live: FxHashMap<Pointer, usize>,
        allocs: usize,
        frees: usize,
        reallocs: usize,
        fail: bool,
    }

    thread_local! {
        static HEAP: RefCell<Heap> = RefCell::default();
    }

    type Reply = Result<ExternAction, InterpError>;

    fn allocate(mem: &mut ShadowMemory, args: &[Val]) -> Reply {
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

    fn release(_: &mut ShadowMemory, args: &[Val]) -> Reply {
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

    fn raise(_: &mut ShadowMemory, _: &[Val]) -> Reply {
        Ok(ExternAction::Unwind { exn_ptr: Pointer::NULL, selector: 1 })
    }

    fn maybe_raise(mem: &mut ShadowMemory, args: &[Val]) -> Reply {
        if args[0] == Val::i64(0) {
            Ok(ExternAction::Return(vec![]))
        } else {
            raise(mem, args)
        }
    }

    fn ext(m: &mut ModuleBuilder, name: &str, params: &[TypeId], ret: &[TypeId]) -> FuncId {
        m.declare_extern(name, Signature::new(params.to_vec(), ret.to_vec(), CallingConv::C))
    }

    fn field(b: &mut FunctionBuilder<'_>, base: ValueId, n: u128) -> ValueId {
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

    fn promote(m: &mut Module, id: FuncId) -> bool {
        let snapshot = m.clone();
        let f = m.defined_func_mut(id).unwrap();
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let changed = promote_local_vec_sbo(f, &snapshot, None, &cfg, &dom);
        verify_module(m).unwrap();
        changed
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
}
