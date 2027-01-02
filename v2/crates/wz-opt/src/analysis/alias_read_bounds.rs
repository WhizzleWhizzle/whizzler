//! Structural slice contracts. No symbol names or optimistic SCC assumptions.
use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Linkage,
    Module, Opcode, ParamKind, Signature, TypeId, ValueFlags, ValueId,
};

use super::with_scoped_extern_effects;
use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{const_int_of, for_each_inst_value_use};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefixFact {
    Read { ptr_arg: u16, len_arg: u16, stride: u16, low4_at_zero: bool },
    InitReturnedPrefix { ptr_arg: u16, capacity_arg: u16, stride: u16, low4_at_zero: bool },
    ZipRanges16 { sret: u16, dst_begin: u16, dst_end: u16, src_begin: u16, src_end: u16 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixSummary {
    pub sig: Signature,
    pub fact: PrefixFact,
}

fn trusted(l: Linkage) -> bool {
    !matches!(l, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        | Linkage::AvailableExternally)
}

pub fn lookup_prefix_summary(module: &Module, fid: FuncId) -> Option<PrefixSummary> {
    lookup(module, fid, 4)
}

fn lookup(m: &Module, id: FuncId, depth: usize) -> Option<PrefixSummary> {
    if let Some(f) = m.defined_func(id) {
        return infer(m, f, depth.checked_sub(1)?);
    }
    let e = m.extern_func(id)?;
    if !trusted(e.linkage) {
        return None;
    }
    with_scoped_extern_effects(|table| {
        let s = table?.get(&e.name)?.prefix_summary.as_deref()?;
        (s.sig == e.sig).then(|| s.clone())
    })
}

pub(crate) fn def(f: &Function, v: ValueId) -> Option<&Inst> {
    let meta = f.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(meta.def as usize).filter(|i| i.result == v)
}

pub(crate) fn arg(f: &Function, i: &Inst, n: usize) -> Option<ValueId> {
    Some(ValueId::new(*f.inst_raw_operands(i).get(n)?))
}

pub(crate) fn num(f: &Function, v: ValueId) -> Option<u64> {
    if f.value_type(v)? != TypeId::I64 {
        return None;
    }
    if def(f, v)?.op == Opcode::ConstZero {
        return Some(0);
    }
    Some(const_int_of(f, v)?.0 as u64)
}

pub(crate) fn binary(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != op { return None; }
    Some((arg(f, i, 0)?, arg(f, i, 1)?))
}

pub(crate) fn direct(f: &Function, i: &Inst) -> Option<FuncId> {
    let cd = f.aux_calls.get(i.aux as usize)?;
    match cd.target {
        CallTarget::Direct(id) if matches!(i.op, Opcode::Call | Opcode::Invoke)
            && cd.funclet.is_none() => Some(id),
        _ => None,
    }
}

pub(crate) fn field(f: &Function, mut p: ValueId, root: ValueId) -> Option<u64> {
    let mut offset = 0u64;
    for _ in 0..8 {
        if p == root {
            return Some(offset);
        }
        let (base, delta) = binary(f, p, Opcode::PtrOffset)?;
        offset = offset.checked_add(num(f, delta)?)?;
        p = base;
    }
    None
}

pub(crate) fn uses(
    f: &Function, cfg: &CfgInfo, roots: &[ValueId],
) -> Option<Vec<(InstId, Vec<usize>)>> {
    collect_uses(f, cfg, roots, false)
}

// Seed candidate iterator phis before walking their offsets in RPO. Check all
// uses again after propagation so a backedge or hidden operand cannot escape.
fn collect_uses(
    f: &Function, cfg: &CfgInfo, roots: &[ValueId], summary: bool,
) -> Option<Vec<(InstId, Vec<usize>)>> {
    let mut derived = vec![false; f.values.len()];
    for v in roots {
        derived[v.index()] = true;
    }
    for &b in cfg.rpo() {
        for id in f.block_insts(b) {
            let i = &f.insts[id.index()];
            if i.op == Opcode::PtrOffset && derived[arg(f, i, 0)?.index()] {
                derived[i.result.index()] = true;
            } else if summary && i.op == Opcode::Phi {
                f.for_each_phi_incoming(i, |_, v| {
                    if roots.contains(&v) {
                        derived[i.result.index()] = true;
                    }
                });
            }
        }
    }
    let mut result = Vec::new();
    for &b in cfg.rpo() {
        for id in f.block_insts(b) {
            let i = &f.insts[id.index()];
            let mut pos = Vec::new();
            let mut n = 0;
            for_each_inst_value_use(f, i, |v| {
                if derived.get(v.index()) == Some(&true) {
                    pos.push(n);
                }
                n += 1;
            });
            if pos.is_empty() {
                continue;
            }
            if i.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            match i.op {
                Opcode::PtrOffset if pos == [0] => {}
                Opcode::Load | Opcode::Store if pos == [0] => result.push((id, pos)),
                Opcode::Phi if summary && derived[i.result.index()] => result.push((id, pos)),
                Opcode::Invoke if summary => result.push((id, pos)),
                Opcode::Call | Opcode::ICmp => result.push((id, pos)),
                _ => return None,
            }
        }
    }
    Some(result)
}

fn distance(f: &Function, v: ValueId, start: ValueId, end: ValueId) -> Option<()> {
    let (bytes, shift) = binary(f, v, Opcode::LShr)?;
    let (a, b) = binary(f, bytes, Opcode::Sub)?;
    let address = |p| {
        let i = def(f, p)?;
        (i.op == Opcode::PtrToInt).then_some(arg(f, i, 0)?)
    };
    (num(f, shift)? == 4 && f.value_type(v)? == TypeId::I64
        && address(a)? == end && address(b)? == start).then_some(())
}

fn zip(f: &Function) -> Option<PrefixFact> {
    let &[out, d, de, s, se] = f.params.as_slice() else { return None };
    let mut words = [None; 6];
    let cfg = CfgInfo::compute(f);
    for &bb in cfg.rpo() {
        for id in f.block_insts(bb) {
            let i = &f.insts[id.index()];
            match i.op {
                Opcode::Store if !i.flags.contains(InstFlags::VOLATILE) => {
                    let off = field(f, arg(f, i, 0)?, out)?;
                    let val = arg(f, i, 1)?;
                    if off % 8 != 0 || words.get_mut((off / 8) as usize)?.replace(val).is_some() {
                        return None;
                    }
                }
                Opcode::Jump | Opcode::Return | Opcode::ConstInt | Opcode::ConstZero
                | Opcode::PtrOffset | Opcode::PtrToInt | Opcode::Sub | Opcode::LShr
                | Opcode::Select | Opcode::ICmp | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ => return None,
            }
        }
    }
    if f.insts[f.blocks[cfg.rpo().last()?.index()].last_inst.index()].op != Opcode::Return
        || words[..4] != [Some(d), Some(de), Some(s), Some(se)] || num(f, words[4]?)? != 0
    {
        return None;
    }
    let min = def(f, words[5]?)?;
    let cmp = def(f, arg(f, min, 0)?)?;
    let (x, y) = (arg(f, min, 1)?, arg(f, min, 2)?);
    if min.op != Opcode::Select || cmp.op != Opcode::ICmp
        || !matches!(ICmpPred::from_u16(cmp.aux)?, ICmpPred::Ult | ICmpPred::Ule)
        || arg(f, cmp, 0)? != x || arg(f, cmp, 1)? != y
    {
        return None;
    }
    distance(f, x, d, de)?;
    distance(f, y, s, se)?;
    Some(PrefixFact::ZipRanges16 { sret: 0, dst_begin: 1, dst_end: 2, src_begin: 3, src_end: 4 })
}

pub(crate) fn width(f: &Function, i: &Inst) -> Option<u64> {
    let v = if i.op == Opcode::Store { arg(f, i, 1)? } else { i.result };
    match f.value_type(v)? {
        TypeId::I32 => Some(4),
        TypeId::PTR | TypeId::I64 => Some(8),
        TypeId::V128_I64 | TypeId::I128 => Some(16),
        _ => None,
    }
}

// Return the cursor, incrementing predecessor and nonempty branch polarity.
fn iterator_guard(
    f: &Function, cfg: &CfgInfo, c: &Inst, root: ValueId, len: ValueId,
) -> Option<(ValueId, BlockId, bool)> {
    let (a, b) = (arg(f, c, 0)?, arg(f, c, 1)?);
    let reversed = def(f, a)?.op != Opcode::Phi;
    let (cur, end) = if reversed { (b, a) } else { (a, b) };
    let nonempty = match (ICmpPred::from_u16(c.aux)?, reversed) {
        (ICmpPred::Ne, _) | (ICmpPred::Ult, false) | (ICmpPred::Ugt, true) => true,
        (ICmpPred::Eq, _) | (ICmpPred::Uge, false) | (ICmpPred::Ule, true) => false,
        _ => return None,
    };
    let (base, bytes) = binary(f, end, Opcode::PtrOffset)?;
    let (count, shift) = binary(f, bytes, Opcode::Shl)?;
    let &[x, y] = f.phi_incomings(def(f, cur)?).as_slice() else { return None };
    let ((entry, start), (latch, next)) = if x.1 == root { (x, y) } else { (y, x) };
    let (prev, step) = binary(f, next, Opcode::PtrOffset)?;
    let preds = cfg.preds(f.inst_links[f.value_meta(cur)?.def as usize].block);
    (preds.len() == 2 && entry != latch && preds.contains(&entry) && preds.contains(&latch)
        && base == root && count == len && num(f, shift)? == 4
        && start == root && prev == cur && num(f, step)? == 16)
        .then_some((cur, latch, nonempty))
}

/// Returns `Some(reads_hi4_at_zero)` when `id` is a bounded load within `[0, len * 16)`.
/// `reads_hi4_at_zero` is `true` if the load reads bytes `[4..8)` of an element (i.e. an
/// 8-byte or 16-byte load at element offset 0, incompatible with Windows `WSABUF`'s 4B `len` + 4B pad).
fn bounded_load(
    f: &Function, cfg: &CfgInfo, dom: &DomTree, id: InstId, root: ValueId, len: ValueId,
) -> Option<bool> {
    let i = &f.insts[id.index()];
    let mut p = arg(f, i, 0)?;
    let w = width(f, i)?;
    let mut off = 0u64;
    let mut index = None;
    for _ in 0..6 {
        if p == root || def(f, p)?.op == Opcode::Phi {
            break;
        }
        let (base, delta) = binary(f, p, Opcode::PtrOffset)?;
        if let Some(n) = num(f, delta) {
            off = off.checked_add(n)?;
        } else {
            let (k, shift) = binary(f, delta, Opcode::Shl)?;
            if index.replace(k).is_some() || num(f, shift)? != 4 {
                return None;
            }
        }
        p = base;
    }
    let end = off.checked_add(w)?;
    if end > 16 || (p != root && index.is_some()) {
        return None;
    }
    let reads_hi4_at_zero = off < 8 && end > 4;
    let mut child = f.inst_links[id.index()].block;
    while let Some(parent) = dom.idom(child) {
        if parent == child {
            break;
        }
        let term = &f.insts[f.blocks[parent.index()].last_inst.index()];
        if term.op == Opcode::Branch && cfg.preds(child) == [parent] {
            let ops = f.inst_raw_operands(term);
            let yes = ops[1] == child.raw();
            if ops[1] != ops[2] && (yes || ops[2] == child.raw())
                && let Some(c) = def(f, ValueId::new(ops[0])) && c.op == Opcode::ICmp
            {
                // The same edge must guard the increment, or a path could skip end.
                if p != root && let Some((cur, latch, nonempty)) = iterator_guard(f, cfg, c, root, len)
                    && cur == p && yes == nonempty && dom.dominates(child, latch)
                {
                    return Some(reads_hi4_at_zero);
                }
                let (a, b) = (arg(f, c, 0)?, arg(f, c, 1)?);
                let idx = |v| index.map_or_else(|| num(f, v) == Some(0), |k| k == v);
                let ok = match (ICmpPred::from_u16(c.aux)?, yes) {
                    (ICmpPred::Ult, true) | (ICmpPred::Uge, false) => idx(a) && b == len,
                    (ICmpPred::Ugt, true) | (ICmpPred::Ule, false) => a == len && idx(b),
                    (ICmpPred::Ne, true) | (ICmpPred::Eq, false) if index.is_none() =>
                        (a == len && idx(b)) || (b == len && idx(a)),
                    _ => false,
                };
                if p == root && ok {
                    return Some(reads_hi4_at_zero);
                }
            }
        }
        child = parent;
    }
    None
}

pub fn infer_prefix_summary(module: &Module, func: &Function) -> Option<PrefixSummary> {
    infer(module, func, 3)
}

fn infer(m: &Module, f: &Function, depth: usize) -> Option<PrefixSummary> {
    let sig = &f.sig;
    if !trusted(f.meta.linkage) || f.blocks.is_empty() || sig.variadic
        || m.target.pointer_bytes() != 8 || f.insts.len() > 4096
        || sig.param_attrs.iter().any(|a| matches!(a.kind, ParamKind::ByVal { .. }))
    {
        return None;
    }
    let fact = if sig.sret_index() == Some(0) && sig.params == [TypeId::PTR; 5]
        && sig.returns.is_empty()
    {
        zip(f)?
    } else {
        let n = sig.params.len().checked_sub(2)?;
        if n > 3 || sig.sret_index().is_some_and(|s| s != 0 || n == 0)
            || sig.params[n..] != [TypeId::PTR, TypeId::I64]
            || !f.insts.iter().any(|i| matches!(i.op,
                Opcode::Call | Opcode::Invoke | Opcode::Load | Opcode::Store))
        {
            return None;
        }
        let (p, len) = (f.params[n], f.params[n + 1]);
        let cfg = CfgInfo::compute(f);
        let accesses = collect_uses(f, &cfg, &[p], true)?;
        if accesses.iter().all(|(id, _)| matches!(f.insts[id.index()].op, Opcode::Phi | Opcode::ICmp)) {
            return None;
        }
        let dom = DomTree::compute(f, &cfg);
        if accesses.iter().any(|(id, _)| f.insts[id.index()].op == Opcode::Store) {
            if n > 2 || sig.sret_index().is_some() || sig.returns != [TypeId::I64] {
                return None;
            }
            let mut walk = Walk::new(f, &cfg, &dom, p);
            for (id, _) in accesses {
                walk.memory(id)?;
            }
            let full_ok = (0..=4).all(|cap| walk.check(BlockId::new(0), None, cap, Some(len), false).is_some());
            let low4_at_zero = if full_ok {
                false
            } else {
                for cap in 0..=4 {
                    walk.check(BlockId::new(0), None, cap, Some(len), true)?;
                }
                true
            };
            PrefixFact::InitReturnedPrefix {
                ptr_arg: n as u16,
                capacity_arg: n as u16 + 1,
                stride: 16,
                low4_at_zero,
            }
        } else {
            let mut forwarded = false;
            let mut low4_at_zero = true;
            for (id, pos) in accesses {
                let i = &f.insts[id.index()];
                if i.op == Opcode::Phi {
                    continue;
                } else if i.op == Opcode::ICmp {
                    iterator_guard(f, &cfg, i, p, len)?;
                } else if i.op == Opcode::Load {
                    if bounded_load(f, &cfg, &dom, id, p, len)? {
                        low4_at_zero = false;
                    }
                } else {
                    if forwarded {
                        return None;
                    }
                    forwarded = true;
                    let PrefixFact::Read { ptr_arg, len_arg, stride: 16, low4_at_zero: callee_low4 } =
                        lookup(m, direct(f, i)?, depth)?.fact else { return None };
                    if !callee_low4 {
                        low4_at_zero = false;
                    }
                    // Value-use positions already exclude Invoke's two block IDs.
                    let skip = if i.op == Opcode::Invoke { 2 } else { 0 };
                    let get = |n: u16| arg(f, i, skip + n as usize);
                    if pos != [ptr_arg as usize] || get(ptr_arg)? != p || get(len_arg)? != len
                    {
                        return None;
                    }
                }
            }
            PrefixFact::Read { ptr_arg: n as u16, len_arg: n as u16 + 1, stride: 16, low4_at_zero }
        }
    };
    Some(PrefixSummary { sig: sig.clone(), fact })
}

// Even bit positions (0, 2, 4, ...) correspond to the first 8-byte half of each 16-byte element
// (`off % 16 == 0`), where Windows `WSABUF` stores a 4-byte `len: u32` followed by 4B padding.
const EVEN_HALF_MASK: u128 = 0x5555_5555_5555_5555_5555_5555_5555_5555;

// Each bit covers an eight-byte half of a 16-byte element; `pad4_unwritten` records halves where
// only the low 4 bytes (`[+0..+4)`) were written (so 8B/16B loads reject them while 4B loads pass).
#[derive(Clone, Default, Hash, PartialEq, Eq)]
struct State {
    written: u128,
    pad4_unwritten: u128,
    zip_one: bool,
    values: Vec<(ValueId, u64)>,
}

impl State {
    fn mask(off: u64, bytes: u64, cap: u64) -> Option<u128> {
        if off % 8 != 0 || off.checked_add(bytes)? > cap * 16 {
            return None;
        }
        if bytes == 4 {
            let bit = (off / 8) as u32;
            return (bit < 128).then(|| 1u128 << bit);
        }
        if bytes % 8 != 0 {
            return None;
        }
        let low = |n: u64| 1u128.checked_shl((n / 8) as u32).unwrap_or(0).wrapping_sub(1);
        Some(low(off + bytes) ^ low(off))
    }

    fn covers(&self, off: u64, n: u64, cap: u64, allow_low4_at_zero: bool) -> Option<()> {
        let mask = Self::mask(off, n.checked_mul(16)?, cap)?;
        if self.written & mask != mask {
            return None;
        }
        let bad_pad = if allow_low4_at_zero {
            self.pad4_unwritten & mask & !EVEN_HALF_MASK
        } else {
            self.pad4_unwritten & mask
        };
        (bad_pad == 0).then_some(())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Action {
    Access(ValueId, u64, bool),
    Produce(ValueId, ValueId, ValueId, bool),
    Read(ValueId, ValueId, bool),
    Zip(ValueId, ValueId),
    End,
    Reject,
}

pub(crate) struct Walk<'a> {
    f: &'a Function,
    cfg: &'a CfgInfo,
    dom: &'a DomTree,
    root: ValueId,
    pub(crate) actions: Vec<Option<Action>>,
    pub(crate) copies: Vec<(ValueId, ValueId)>,
    pub(crate) zeros: Vec<ValueId>,
    pub(crate) nonnull: Vec<ValueId>,
}

impl<'a> Walk<'a> {
    pub(crate) fn new(f: &'a Function, cfg: &'a CfgInfo, dom: &'a DomTree, root: ValueId) -> Self {
        Self {
            f, cfg, dom, root, actions: vec![None; f.insts.len()],
            copies: Vec::new(), zeros: Vec::new(), nonnull: Vec::new(),
        }
    }

    pub(crate) fn memory(&mut self, id: InstId) -> Option<()> {
        let i = &self.f.insts[id.index()];
        if !matches!(i.op, Opcode::Load | Opcode::Store) {
            return None;
        }
        self.actions[id.index()] = Some(Action::Access(
            arg(self.f, i, 0)?, width(self.f, i)?, i.op == Opcode::Store,
        ));
        Some(())
    }

    // Re-evaluate pure SSA trees at their uses. Values crossing a backedge
    // must pass through a phi. Bound both depth and total expression visits.
    fn eval(&self, s: &State, v: ValueId, big: Option<ValueId>, fuel: &mut u32) -> Option<u64> {
        *fuel = fuel.checked_sub(1)?;
        let f = self.f;
        if v == self.root || self.zeros.contains(&v) {
            return Some(0);
        }
        if let Some(&(_, n)) = s.values.iter().find(|x| x.0 == v) {
            return Some(n);
        }
        if let Some(&(_, src)) = self.copies.iter().find(|x| x.0 == v) {
            return self.eval(s, src, big, fuel);
        }
        let i = def(f, v)?;
        if matches!(i.op, Opcode::ConstInt | Opcode::ConstZero) {
            return num(f, v);
        }
        if !matches!(i.op, Opcode::ICmp | Opcode::PtrOffset | Opcode::Select
            | Opcode::Add | Opcode::Sub | Opcode::Shl)
        {
            return None;
        }
        let a = arg(f, i, 0)?;
        let b = arg(f, i, 1)?;
        if i.op == Opcode::ICmp {
            let pred = ICmpPred::from_u16(i.aux)?;
            if f.value_type(a)? == TypeId::PTR {
                if self.nonnull.contains(&a) && def(f, b)?.op == Opcode::ConstZero
                    && self.eval(s, a, big, fuel)? < 1024
                {
                    return match pred {
                        ICmpPred::Eq => Some(0),
                        ICmpPred::Ne => Some(1),
                        _ => None,
                    };
                }
                return None;
            }
            if f.value_type(a)? != TypeId::I64 {
                return None;
            }
            let (x, y) = if big == Some(a) {
                (4, self.eval(s, b, big, fuel).filter(|n| *n < 4)?)
            } else if big == Some(b) {
                (self.eval(s, a, big, fuel).filter(|n| *n < 4)?, 4)
            } else {
                (self.eval(s, a, big, fuel)?, self.eval(s, b, big, fuel)?)
            };
            return Some(u64::from(match pred {
                ICmpPred::Eq => x == y,
                ICmpPred::Ne => x != y,
                ICmpPred::Ult => x < y,
                ICmpPred::Ule => x <= y,
                ICmpPred::Ugt => x > y,
                ICmpPred::Uge => x >= y,
                _ => return None,
            }));
        }
        if i.op == Opcode::PtrOffset {
            if f.value_type(b)? != TypeId::I64 {
                return None;
            }
            return self.eval(s, a, big, fuel)?.checked_add(self.eval(s, b, big, fuel)?);
        }
        if f.value_type(v)? != TypeId::I64 {
            return None;
        }
        let x = self.eval(s, a, big, fuel)?;
        if i.op == Opcode::Select {
            return self.eval(s, if x == 0 { arg(f, i, 2)? } else { b }, big, fuel);
        }
        let y = self.eval(s, b, big, fuel)?;
        match i.op {
            Opcode::Add => x.checked_add(y),
            Opcode::Sub => x.checked_sub(y),
            Opcode::Shl => x.checked_mul(1u64.checked_shl(u32::try_from(y).ok()?)?),
            _ => None,
        }
    }

    // Project away induction variables unrelated to addresses or lengths.
    // Unknown branches are always explored in both directions.
    fn needed(&self, producer: bool) -> Vec<bool> {
        let mut needed = vec![false; self.f.values.len()];
        let mut work = Vec::new();
        for a in self.actions.iter().flatten() {
            match *a {
                Action::Access(p, ..) => work.push(p),
                Action::Produce(p, n, _, _) | Action::Read(p, n, _) | Action::Zip(p, n) => work.extend([p, n]),
                _ => {}
            }
        }
        if producer {
            for i in &self.f.insts {
                if i.op == Opcode::Return {
                    work.extend(arg(self.f, i, 0));
                }
            }
        }
        while let Some(v) = work.pop() {
            if std::mem::replace(&mut needed[v.index()], true) {
                continue;
            }
            if let Some(&(_, src)) = self.copies.iter().find(|x| x.0 == v) {
                work.push(src);
            }
            if let Some(i) = def(self.f, v)
                && matches!(i.op, Opcode::Phi | Opcode::PtrOffset | Opcode::Add | Opcode::Sub
                    | Opcode::Select | Opcode::ICmp | Opcode::Shl)
            {
                for_each_inst_value_use(self.f, i, |x| work.push(x));
            }
        }
        needed
    }

    // For producer summaries check 0, 1, 2, 3 separately and [4, MAX] as
    // one interval. In that interval only comparisons with values <4 fold.
    pub(crate) fn check(
        &self, start: BlockId, from: Option<BlockId>, cap: u64, len: Option<ValueId>,
        allow_low4_at_zero: bool,
    ) -> Option<()> {
        let f = self.f;
        let big = len.filter(|_| cap == 4);
        let mut init = State::default();
        if let Some(v) = len.filter(|_| cap < 4) {
            init.values.push((v, cap));
        }
        let needed = self.needed(len.is_some());
        let mut work = vec![(start, from, init)];
        let mut seen = FxHashSet::default();
        let mut budget = if len.is_some() { 2048usize } else { 65536 };
        let mut finished = false;
        while let Some((b, pred, mut s)) = work.pop() {
            budget = budget.checked_sub(1)?;
            let mut incoming = Vec::new();
            for id in f.block_insts(b) {
                let i = &f.insts[id.index()];
                if i.op != Opcode::Phi {
                    break;
                }
                if needed[i.result.index()] {
                    let mut source = None;
                    f.for_each_phi_incoming(i, |p, v| {
                        if Some(p) == pred { source = Some(v); }
                    });
                    if let Some(n) = self.eval(&s, source?, big, &mut 64) {
                        incoming.push((i.result, n));
                    }
                }
            }
            s.values.retain(|&(v, _)| {
                let meta = &f.values[v.index()];
                meta.flags.contains(ValueFlags::IS_PARAM)
                    || self.dom.strictly_dominates(f.inst_links[meta.def as usize].block, b)
            });
            s.values.extend(incoming);
            if !seen.insert((b, s.clone())) {
                continue;
            }
            let mut states = vec![s];
            for id in f.block_insts(b) {
                let Some(action) = self.actions[id.index()] else { continue };
                let mut next = Vec::new();
                for mut state in states {
                    let val = |v| self.eval(&state, v, big, &mut 64);
                    match action {
                        Action::Reject => return None,
                        Action::End => {
                            finished = true;
                            continue;
                        }
                        Action::Access(p, bytes, store) => {
                            let off = val(p)?;
                            let mask = State::mask(off, bytes, cap)?;
                            if cap == 16 && (off + bytes > 16 || (!store && !state.zip_one)) {
                                return None;
                            }
                            if cap == 64 && store {
                                state.covers(0, off / 16, cap, allow_low4_at_zero)?;
                            }
                            if store {
                                state.written |= mask;
                                if bytes == 4 {
                                    state.pad4_unwritten |= mask;
                                } else {
                                    state.pad4_unwritten &= !mask;
                                }
                            } else if state.written & mask != mask
                                || (bytes > 4 && state.pad4_unwritten & mask != 0)
                            {
                                return None;
                            }
                        }
                        Action::Read(p, n, reader_low4_ok) => {
                            if val(p)? != 0 { return None; }
                            state.covers(0, val(n)?, cap, reader_low4_ok)?;
                        }
                        Action::Zip(p, k) => {
                            let n = val(k)?;
                            if n > 1 { return None; }
                            if cap == 16 {
                                state.covers(0, n, cap, allow_low4_at_zero)?;
                                state.zip_one = n == 1;
                            } else {
                                let off = val(p)?;
                                if off % 16 != 0 || off.checked_add(n * 16)? > cap * 16 {
                                    return None;
                                }
                                state.covers(0, off / 16, cap, allow_low4_at_zero)?;
                            }
                        }
                        Action::Produce(p, count, result, prod_low4_only) => {
                            let (off, n) = (val(p)?, val(count)?);
                            if off % 16 != 0 || (off / 16).checked_add(n)? != cap {
                                return None;
                            }
                            state.covers(0, off / 16, cap, allow_low4_at_zero)?;
                            for r in 0..=n {
                                let mut branch = state.clone();
                                let pm = State::mask(off, r * 16, cap)?;
                                branch.written |= pm;
                                if prod_low4_only {
                                    branch.pad4_unwritten |= pm & EVEN_HALF_MASK;
                                } else {
                                    branch.pad4_unwritten &= !pm;
                                }
                                branch.values.push((result, r));
                                next.push(branch);
                            }
                            continue;
                        }
                    }
                    next.push(state);
                }
                if next.len() > 256 { return None; }
                states = next;
            }
            let term = &f.insts[f.blocks[b.index()].last_inst.index()];
            for state in states {
                let val = |v| self.eval(&state, v, big, &mut 64);
                match term.op {
                    Opcode::Return => {
                        len?;
                        state.covers(0, val(arg(f, term, 0)?)?, cap, allow_low4_at_zero)?;
                        finished = true;
                    }
                    Opcode::Unreachable | Opcode::Trap => {}
                    Opcode::Branch | Opcode::Jump | Opcode::Switch => {
                        if term.op == Opcode::Branch && let Some(test) = val(arg(f, term, 0)?) {
                            let dest = f.inst_raw_operands(term)[if test != 0 { 1 } else { 2 }];
                            work.push((BlockId::new(dest), Some(b), state));
                        } else {
                            for &succ in self.cfg.succs(b) {
                                if work.len() >= 4096 { return None; }
                                work.push((succ, Some(b), state.clone()));
                            }
                        }
                    }
                    _ => return None,
                }
            }
        }
        finished.then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, ParamAttrs};
    use wz_target::{CallingConv, TargetSpec};

    fn sig() -> Signature {
        let mut attrs = vec![ParamAttrs::PLAIN; 5];
        attrs[0] = ParamAttrs::SRET;
        let mut params = vec![TypeId::PTR; 4];
        params.push(TypeId::I64);
        Signature::new(params, vec![], CallingConv::Rust).with_param_attrs(attrs)
    }

    fn reader(m: &mut ModuleBuilder, offset: u128, bypass: bool) -> FuncId {
        let id = m.declare_function_sig("reader", sig());
        let mut b = m.build_function(id);
        let (entry, head, body) = (b.create_block(), b.create_block(), b.create_block());
        let (latch, exit) = (b.create_block(), b.create_block());
        b.switch_to_block(entry);
        let (p, len) = (b.param(3), b.param(4));
        let four = b.const_int(TypeId::I64, 4);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, len, four);
        let end = b.ptr_offset(p, bytes);
        b.jump(head);
        b.switch_to_block(head);
        let (phi, cur) = b.phi(TypeId::PTR, &[(entry, p)]);
        let more = b.icmp(ICmpPred::Ne, cur, end);
        b.branch(more, body, if bypass { latch } else { exit });
        b.switch_to_block(body);
        let off = b.const_int(TypeId::I64, offset);
        let addr = b.ptr_offset(cur, off);
        b.load(addr, TypeId::I64, 8);
        b.jump(latch);
        b.switch_to_block(latch);
        let step = b.const_int(TypeId::I64, 16);
        let next = b.ptr_offset(cur, step);
        b.add_phi_incoming(phi, latch, next);
        b.jump(head);
        b.switch_to_block(exit);
        b.ret(&[]);
        b.finish();
        id
    }

    const READ: PrefixFact = PrefixFact::Read { ptr_arg: 3, len_arg: 4, stride: 16, low4_at_zero: true };

    #[test]
    fn sret_invoke_checks_unwind_uses() {
        for escape in [false, true] {
            let mut m = ModuleBuilder::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
            let callee = reader(&mut m, 8, false);
            let pers = m.declare_extern("personality", Signature::new(vec![], vec![], CallingConv::Rust));
            let id = m.declare_function_sig("wrapper", sig());
            let mut b = m.build_function(id);
            b.func_mut().meta.personality = Some(pers);
            let (entry, done, unwind) = (b.create_block(), b.create_block(), b.create_block());
            b.switch_to_block(entry);
            let args = b.func().params.clone();
            b.invoke(callee, &args, TypeId::VOID, done, unwind, None, None);
            b.switch_to_block(done);
            b.ret(&[]);
            b.switch_to_block(unwind);
            let (_, exn) = b.landingpad(TypeId::PTR, pers, true, vec![]);
            if escape { b.store(args[1], args[3], 8); }
            b.resume(exn);
            b.finish();
            let fact = lookup_prefix_summary(&m.finish(), id).map(|s| s.fact);
            assert_eq!(fact, (!escape).then_some(READ));
        }
    }

    #[test]
    fn iterator_load_stays_in_element() {
        for (offset, bypass) in [(8, false), (32, false), (8, true)] {
            let mut m = ModuleBuilder::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
            let id = reader(&mut m, offset, bypass);
            let fact = lookup_prefix_summary(&m.finish(), id).map(|s| s.fact);
            assert_eq!(fact, (offset == 8 && !bypass).then_some(READ));
        }
    }
}
