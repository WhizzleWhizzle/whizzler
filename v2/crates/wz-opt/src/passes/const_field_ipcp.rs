//! Immutable Local Struct-Field Constant Propagation (`ConstFieldIPCP`) and
//! Recursive Parameter Integer Interval Analysis (`ParamRangeIPCP`).
//!
//! 1. **ConstFieldIPCP:** When every external direct call site of a non-address-taken
//!    `Internal`/`Private` function passes a local stack slot (`AddrOfSlot`, e.g., `&Vec<T>` /
//!    `&mut Vec<T>` header `{cap, ptr, len}`), self-recursive calls forward that parameter
//!    unchanged, and field `[slot + off]` is only ever stored a single compile-time integer
//!    constant `C` (and never mutated by the callee or any escaping call), every `Load(p + off)`
//!    in the callee is replaced with `ConstInt(C)`.
//! 2. **ParamRangeIPCP:** Computes sound fixed-point signed intervals `[lo, hi]` for `i64`
//!    parameters of non-address-taken `Internal`/`Private` functions across external and
//!    self-recursive call sites (refined by dominating `ICmp` guards and simple bounded loop
//!    counters), then folds any `ICmp` inside the callee that is statically proven `true` or
//!    `false` (e.g., eliminating redundant slice bounds checks in recursive tree/graph/search
//!    kernels such as BVH, TSP, and maze DFS).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode,
    TypeId, ValueFlags, ValueId,
};
use wz_target::CallingConv;

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{const_int_of, for_each_inst_value_use, insert_const_int_before, replace_all_uses_with};

fn call_args<'a>(func: &'a Function, inst: &Inst) -> &'a [u32] {
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::Invoke {
        ops.get(2..).unwrap_or(&[])
    } else {
        ops
    }
}

fn def_inst(f: &Function, v: ValueId) -> Option<Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize).copied()
}

fn is_dead_stub(f: &Function) -> bool {
    f.blocks.len() == 1
        && f.aux_calls.is_empty()
        && f.blocks[0].last_inst.is_valid()
        && matches!(
            f.insts[f.blocks[0].last_inst.index()].op,
            Opcode::Unreachable | Opcode::Trap
        )
}

/// Inspects a local stack `slot` in `caller` and returns a map `byte_offset -> (bits, ty)` for
/// every 8-byte aligned integer field of `slot` that is ONLY ever stored a single compile-time
/// constant integer and never mutated via non-constant offsets, `Memcpy`/`Memset`, or unknown
/// escaping calls (other than calls to `allowed_callee` as param `allowed_param_idx`).
fn analyze_immutable_slot_fields(
    caller: &Function,
    slot: u32,
    allowed_callee: FuncId,
    allowed_param_idx: usize,
) -> Option<FxHashMap<i64, (u128, TypeId)>> {
    // Track all pointer values derived from `AddrOfSlot(slot)` with their constant byte offset.
    let mut ptr_offs: FxHashMap<ValueId, i64> = FxHashMap::default();
    for bi in 0..caller.blocks.len() {
        for iid in caller.block_insts(BlockId::from_usize(bi)) {
            let ins = caller.insts[iid.index()];
            if ins.op == Opcode::AddrOfSlot
                && ins.result.is_valid()
                && caller.inst_raw_operands(&ins).first().copied() == Some(slot)
            {
                ptr_offs.insert(ins.result, 0);
            }
        }
    }
    if ptr_offs.is_empty() {
        return None;
    }

    // Transitively trace `PtrOffset(const)` and `Bitcast` from `slot`.
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..caller.blocks.len() {
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let ins = caller.insts[iid.index()];
                let ops = caller.inst_raw_operands(&ins);
                match ins.op {
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        let base = ValueId::new(ops[0]);
                        if let Some(&boff) = ptr_offs.get(&base) {
                            let (d, _) = const_int_of(caller, ValueId::new(ops[1]))?;
                            let noff = boff.checked_add(d as i64)?;
                            if ins.result.is_valid() && !ptr_offs.contains_key(&ins.result) {
                                ptr_offs.insert(ins.result, noff);
                                changed = true;
                            }
                        }
                    }
                    Opcode::Bitcast if !ops.is_empty() => {
                        let base = ValueId::new(ops[0]);
                        if let Some(&boff) = ptr_offs.get(&base)
                            && ins.result.is_valid()
                            && !ptr_offs.contains_key(&ins.result)
                        {
                            ptr_offs.insert(ins.result, boff);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Inspect EVERY use of any derived pointer into `slot`.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FieldWrite {
        Const(u128, TypeId),
        Varying,
    }
    let mut writes: FxHashMap<i64, FieldWrite> = FxHashMap::default();
    for bi in 0..caller.blocks.len() {
        for iid in caller.block_insts(BlockId::from_usize(bi)) {
            let ins = caller.insts[iid.index()];
            let ops = caller.inst_raw_operands(&ins);
            let mut touches_slot = false;
            for_each_inst_value_use(caller, &ins, |v| touches_slot |= ptr_offs.contains_key(&v));
            if !touches_slot {
                continue;
            }
            match ins.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    // Already validated in transitive closure above; reject if used as offset index.
                    if ops.get(1).is_some_and(|&w| ptr_offs.contains_key(&ValueId::new(w))) {
                        return None;
                    }
                }
                Opcode::Load | Opcode::ICmp => {}
                Opcode::Store if ops.len() >= 2 => {
                    let dst = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    // Never allow the slot pointer itself to be stored (escapes!).
                    if ptr_offs.contains_key(&val) {
                        return None;
                    }
                    let &off = ptr_offs.get(&dst)?;
                    let val_ty = caller.value_type(val)?;
                    // Only track exact 8-byte integer writes cleanly; mark overlapping writes varying.
                    if val_ty == TypeId::I64 && off % 8 == 0 {
                        let next_w = match const_int_of(caller, val) {
                            Some((bits, 64)) => FieldWrite::Const(bits, TypeId::I64),
                            _ => FieldWrite::Varying,
                        };
                        writes
                            .entry(off)
                            .and_modify(|e| {
                                if *e != next_w {
                                    *e = FieldWrite::Varying;
                                }
                            })
                            .or_insert(next_w);
                    } else {
                        // Mark all overlapping 8-byte slots as varying.
                        let aligned = off & !7;
                        writes.insert(aligned, FieldWrite::Varying);
                        writes.insert(aligned + 8, FieldWrite::Varying);
                    }
                }
                Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                    let cd = caller.aux_calls.get(ins.aux as usize)?;
                    let CallTarget::Direct(cid) = cd.target else {
                        return None;
                    };
                    if cid != allowed_callee {
                        return None;
                    }
                    let args = call_args(caller, &ins);
                    for (idx, &raw_a) in args.iter().enumerate() {
                        let av = ValueId::new(raw_a);
                        if let Some(&off) = ptr_offs.get(&av)
                            && (idx != allowed_param_idx || off != 0)
                        {
                            return None;
                        }
                    }
                }
                _ => return None,
            }
        }
    }

    let mut out = FxHashMap::default();
    for (off, w) in writes {
        if let FieldWrite::Const(bits, ty) = w {
            out.insert(off, (bits, ty));
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Checks that `callee` never mutates or escapes `param` (only reads through `PtrOffset(const)`
/// -> `Load` and passes `param` unchanged to self-recursive calls). Note: writing through a
/// *loaded* heap pointer (`*(param + 8)`) does NOT alias the stack header `param`!
fn callee_param_header_readonly(callee: &Function, param_idx: usize) -> Option<Vec<(InstId, ValueId, i64, TypeId)>> {
    let param = callee.params[param_idx];
    let mut ptr_offs: FxHashMap<ValueId, i64> = FxHashMap::default();
    ptr_offs.insert(param, 0);
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..callee.blocks.len() {
            for iid in callee.block_insts(BlockId::from_usize(bi)) {
                let ins = callee.insts[iid.index()];
                let ops = callee.inst_raw_operands(&ins);
                match ins.op {
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        if let Some(&boff) = ptr_offs.get(&ValueId::new(ops[0])) {
                            let (d, _) = const_int_of(callee, ValueId::new(ops[1]))?;
                            let noff = boff.checked_add(d as i64)?;
                            if ins.result.is_valid() && !ptr_offs.contains_key(&ins.result) {
                                ptr_offs.insert(ins.result, noff);
                                changed = true;
                            }
                        }
                    }
                    Opcode::Bitcast if !ops.is_empty() => {
                        if let Some(&boff) = ptr_offs.get(&ValueId::new(ops[0]))
                            && ins.result.is_valid()
                            && !ptr_offs.contains_key(&ins.result)
                        {
                            ptr_offs.insert(ins.result, boff);
                            changed = true;
                        }
                    }
                    Opcode::Phi => {
                        // Allow self-forwarding Phis whose incoming values are all offset-0 copies of `param`.
                        let all_param0 = !ops.is_empty()
                            && ops.as_chunks::<2>().0.iter().all(|p| {
                                let v = ValueId::new(p[1]);
                                v == ins.result || ptr_offs.get(&v) == Some(&0)
                            });
                        if all_param0 && ins.result.is_valid() && !ptr_offs.contains_key(&ins.result) {
                            ptr_offs.insert(ins.result, 0);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut loads = Vec::new();
    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let ins = callee.insts[iid.index()];
            let ops = callee.inst_raw_operands(&ins);
            let mut touches = false;
            for_each_inst_value_use(callee, &ins, |v| touches |= ptr_offs.contains_key(&v));
            if !touches {
                continue;
            }
            match ins.op {
                Opcode::PtrOffset | Opcode::Bitcast | Opcode::Phi => {
                    if ins.op == Opcode::PtrOffset
                        && ops.get(1).is_some_and(|&w| ptr_offs.contains_key(&ValueId::new(w)))
                    {
                        return None;
                    }
                }
                Opcode::Load if !ins.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                    let off = *ptr_offs.get(&ValueId::new(ops[0]))?;
                    if let Some(ty) = callee.value_type(ins.result)
                        && ty == TypeId::I64
                    {
                        loads.push((iid, ins.result, off, ty));
                    }
                }
                Opcode::ICmp => {}
                Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                    let cd = callee.aux_calls.get(ins.aux as usize)?;
                    if cd.target != CallTarget::Direct(callee.id) {
                        return None;
                    }
                    let args = call_args(callee, &ins);
                    for (idx, &raw_a) in args.iter().enumerate() {
                        let av = ValueId::new(raw_a);
                        if let Some(&off) = ptr_offs.get(&av)
                            && (idx != param_idx || off != 0)
                        {
                            return None;
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    (!loads.is_empty()).then_some(loads)
}

/// Part 1: Propagates immutable constant integer fields of local stack-allocated structs
/// (such as `&Vec<T>` / `&mut Vec<T>` `.len` at offset +16) into non-address-taken internal callees.
fn propagate_const_struct_fields(
    module: &mut Module,
    addr_taken: &FxHashSet<FuncId>,
) -> Vec<FuncId> {
    let mut has_incoming: FxHashSet<FuncId> = FxHashSet::default();
    for caller in &module.functions {
        if caller.blocks.is_empty() || caller.aux_calls.is_empty() || is_dead_stub(caller) {
            continue;
        }
        for cd in &caller.aux_calls {
            if let CallTarget::Direct(cid) = cd.target
                && cid != caller.id
            {
                has_incoming.insert(cid);
            }
        }
    }

    // Collect `(callee_id, param_idx)` candidates with pointer params.
    let mut per_callee_calls: FxHashMap<FuncId, Vec<(FuncId, InstId)>> = FxHashMap::default();
    for caller in &module.functions {
        if caller.blocks.is_empty()
            || caller.aux_calls.is_empty()
            || is_dead_stub(caller)
            || (!addr_taken.contains(&caller.id) && !has_incoming.contains(&caller.id))
        {
            continue;
        }
        for bi in 0..caller.blocks.len() {
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let ins = caller.insts[iid.index()];
                if !matches!(ins.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
                    continue;
                }
                let Some(cd) = caller.aux_calls.get(ins.aux as usize) else {
                    continue;
                };
                if let CallTarget::Direct(cid) = cd.target
                    && !addr_taken.contains(&cid)
                {
                    per_callee_calls.entry(cid).or_default().push((caller.id, iid));
                }
            }
        }
    }

    type LoadRewrite = (InstId, ValueId, u128, TypeId);
    let mut rewrites: Vec<(FuncId, Vec<LoadRewrite>)> = Vec::new();
    let mut cids: Vec<FuncId> = per_callee_calls.keys().copied().collect();
    cids.sort();

    for cid in cids {
        let Some(callee) = module.defined_func(cid) else {
            continue;
        };
        if callee.blocks.is_empty()
            || callee.sig.variadic
            || callee.meta.no_inline
            || callee.meta.calling_conv == CallingConv::Naked
        {
            continue;
        }
        let sites = &per_callee_calls[&cid];
        let mut func_rewrites = Vec::new();
        for p_idx in 0..callee.params.len() {
            if callee.sig.params.get(p_idx) != Some(&TypeId::PTR) {
                continue;
            }
            let Some(callee_loads) = callee_param_header_readonly(callee, p_idx) else {
                continue;
            };
            let mut common: Option<FxHashMap<i64, (u128, TypeId)>> = None;
            let mut ext_count = 0usize;
            let mut all_ok = true;
            for &(caller_id, call_iid) in sites {
                if caller_id == cid {
                    // Self-recursion already validated by `callee_param_header_readonly`.
                    continue;
                }
                ext_count += 1;
                let Some(caller) = module.defined_func(caller_id) else {
                    all_ok = false;
                    break;
                };
                let args = call_args(caller, &caller.insts[call_iid.index()]);
                let Some(&raw_a) = args.get(p_idx) else {
                    all_ok = false;
                    break;
                };
                let Some(def) = def_inst(caller, ValueId::new(raw_a)) else {
                    all_ok = false;
                    break;
                };
                if def.op != Opcode::AddrOfSlot {
                    all_ok = false;
                    break;
                }
                let Some(&slot) = caller.inst_raw_operands(&def).first() else {
                    all_ok = false;
                    break;
                };
                let Some(fields) = analyze_immutable_slot_fields(caller, slot, cid, p_idx) else {
                    all_ok = false;
                    break;
                };
                match &mut common {
                    None => common = Some(fields),
                    Some(cur) => {
                        cur.retain(|k, v| fields.get(k) == Some(v));
                        if cur.is_empty() {
                            all_ok = false;
                            break;
                        }
                    }
                }
            }
            if !all_ok || ext_count == 0 {
                continue;
            }
            let Some(fields) = common else {
                continue;
            };
            for (load_iid, load_val, off, ty) in callee_loads {
                if let Some(&(bits, fty)) = fields.get(&off)
                    && fty == ty
                {
                    func_rewrites.push((load_iid, load_val, bits, ty));
                }
            }
        }
        if !func_rewrites.is_empty() {
            rewrites.push((cid, func_rewrites));
        }
    }

    let mut mutated = Vec::new();
    for (cid, list) in rewrites {
        if let Some(callee) = module.defined_func_mut(cid) {
            for (load_iid, load_val, bits, ty) in list {
                let cval = insert_const_int_before(callee, load_iid, ty, bits);
                replace_all_uses_with(callee, load_val, cval);
            }
            mutated.push(cid);
        }
    }
    mutated
}

// =============================================================================
// Part 2: Sound Recursive Parameter Integer Interval Analysis (`ParamRangeIPCP`)
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Interval {
    lo: i64,
    hi: i64,
}

impl Interval {
    const TOP: Self = Self {
        lo: i64::MIN,
        hi: i64::MAX,
    };

    fn point(c: i64) -> Self {
        Self { lo: c, hi: c }
    }

    fn is_top(self) -> bool {
        self.lo == i64::MIN && self.hi == i64::MAX
    }

    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    fn meet(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        (lo <= hi).then_some(Self { lo, hi })
    }

    fn widen(old: Self, new: Self) -> Self {
        Self {
            lo: if new.lo < old.lo { i64::MIN } else { old.lo },
            hi: if new.hi > old.hi { i64::MAX } else { old.hi },
        }
    }

    fn add(self, other: Self) -> Self {
        match (self.lo.checked_add(other.lo), self.hi.checked_add(other.hi)) {
            (Some(lo), Some(hi)) => Self { lo, hi },
            _ => Self::TOP,
        }
    }

    fn sub(self, other: Self) -> Self {
        match (self.lo.checked_sub(other.hi), self.hi.checked_sub(other.lo)) {
            (Some(lo), Some(hi)) => Self { lo, hi },
            _ => Self::TOP,
        }
    }

    fn mul_const(self, k: i64) -> Self {
        if k == 0 {
            return Self::point(0);
        }
        match (self.lo.checked_mul(k), self.hi.checked_mul(k)) {
            (Some(a), Some(b)) => Self {
                lo: a.min(b),
                hi: a.max(b),
            },
            _ => Self::TOP,
        }
    }

    fn shl_const(self, s: u32) -> Self {
        if s >= 63 {
            return Self::TOP;
        }
        self.mul_const(1i64 << s)
    }
}

fn eval_icmp_const(pred: ICmpPred, a: Interval, b: Interval) -> Option<bool> {
    match pred {
        ICmpPred::Eq => {
            if a.lo == a.hi && b.lo == b.hi && a.lo == b.lo {
                Some(true)
            } else if a.hi < b.lo || b.hi < a.lo {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Ne => eval_icmp_const(ICmpPred::Eq, a, b).map(|v| !v),
        ICmpPred::Slt => {
            if a.hi < b.lo {
                Some(true)
            } else if a.lo >= b.hi {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Sle => {
            if a.hi <= b.lo {
                Some(true)
            } else if a.lo > b.hi {
                Some(false)
            } else {
                None
            }
        }
        ICmpPred::Sgt => eval_icmp_const(ICmpPred::Slt, b, a),
        ICmpPred::Sge => eval_icmp_const(ICmpPred::Sle, b, a),
        ICmpPred::Ult => {
            if a.lo >= 0 && b.lo >= 0 {
                eval_icmp_const(ICmpPred::Slt, a, b)
            } else if a.hi < 0 && b.lo >= 0 {
                Some(false)
            } else if a.lo >= 0 && b.hi < 0 {
                Some(true)
            } else {
                None
            }
        }
        ICmpPred::Ule => {
            if a.lo >= 0 && b.lo >= 0 {
                eval_icmp_const(ICmpPred::Sle, a, b)
            } else {
                None
            }
        }
        ICmpPred::Ugt => eval_icmp_const(ICmpPred::Ult, b, a),
        ICmpPred::Uge => eval_icmp_const(ICmpPred::Ule, b, a),
    }
}

fn refine_from_icmp(
    pred: ICmpPred,
    take_true: bool,
    lhs: ValueId,
    rhs: ValueId,
    a: Interval,
    b: Interval,
) -> Option<(ValueId, Interval)> {
    let eff = if take_true {
        pred
    } else {
        match pred {
            ICmpPred::Eq => ICmpPred::Ne,
            ICmpPred::Ne => ICmpPred::Eq,
            ICmpPred::Slt => ICmpPred::Sge,
            ICmpPred::Sle => ICmpPred::Sgt,
            ICmpPred::Sgt => ICmpPred::Sle,
            ICmpPred::Sge => ICmpPred::Slt,
            ICmpPred::Ult => ICmpPred::Uge,
            ICmpPred::Ule => ICmpPred::Ugt,
            ICmpPred::Ugt => ICmpPred::Ule,
            ICmpPred::Uge => ICmpPred::Ult,
        }
    };
    if b.lo == b.hi {
        let c = b.lo;
        let bound = match eff {
            ICmpPred::Eq => Some(Interval::point(c)),
            ICmpPred::Slt if c > i64::MIN => Some(Interval { lo: i64::MIN, hi: c - 1 }),
            ICmpPred::Sle => Some(Interval { lo: i64::MIN, hi: c }),
            ICmpPred::Sgt if c < i64::MAX => Some(Interval { lo: c + 1, hi: i64::MAX }),
            ICmpPred::Sge => Some(Interval { lo: c, hi: i64::MAX }),
            ICmpPred::Ult if c > 0 => Some(Interval { lo: 0, hi: c - 1 }),
            ICmpPred::Ule if c >= 0 => Some(Interval { lo: 0, hi: c }),
            _ => None,
        };
        if let Some(bnd) = bound
            && let Some(m) = a.meet(bnd)
            && m != a
        {
            return Some((lhs, m));
        }
    }
    if a.lo == a.hi && b.lo != b.hi {
        let swapped = match eff {
            ICmpPred::Eq => ICmpPred::Eq,
            ICmpPred::Ne => ICmpPred::Ne,
            ICmpPred::Slt => ICmpPred::Sgt,
            ICmpPred::Sle => ICmpPred::Sge,
            ICmpPred::Sgt => ICmpPred::Slt,
            ICmpPred::Sge => ICmpPred::Sle,
            ICmpPred::Ult => ICmpPred::Ugt,
            ICmpPred::Ule => ICmpPred::Uge,
            ICmpPred::Ugt => ICmpPred::Ult,
            ICmpPred::Uge => ICmpPred::Ule,
        };
        return refine_from_icmp(swapped, true, rhs, lhs, b, a);
    }
    None
}

/// Computes an abstract interval for `v` given current `env` (for constants/simple ops).
fn eval_expr_interval(f: &Function, env: &FxHashMap<ValueId, Interval>, v: ValueId) -> Interval {
    if let Some(&iv) = env.get(&v) {
        return iv;
    }
    if let Some((bits, 64)) = const_int_of(f, v) {
        return Interval::point(bits as i64);
    }
    let Some(ins) = def_inst(f, v) else {
        return Interval::TOP;
    };
    let ops = f.inst_raw_operands(&ins);
    if ops.len() < 2 {
        return Interval::TOP;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let ia = env.get(&a).copied().unwrap_or_else(|| {
        const_int_of(f, a)
            .filter(|&(_, w)| w == 64)
            .map_or(Interval::TOP, |(c, _)| Interval::point(c as i64))
    });
    let ib = env.get(&b).copied().unwrap_or_else(|| {
        const_int_of(f, b)
            .filter(|&(_, w)| w == 64)
            .map_or(Interval::TOP, |(c, _)| Interval::point(c as i64))
    });
    match ins.op {
        Opcode::Add => ia.add(ib),
        Opcode::Sub => ia.sub(ib),
        Opcode::Mul => {
            if ib.lo == ib.hi {
                ia.mul_const(ib.lo)
            } else if ia.lo == ia.hi {
                ib.mul_const(ia.lo)
            } else {
                Interval::TOP
            }
        }
        Opcode::Shl if ib.lo == ib.hi && (0..63).contains(&ib.lo) => ia.shl_const(ib.lo as u32),
        Opcode::And => {
            if ib.lo == ib.hi && ib.lo >= 0 {
                Interval { lo: 0, hi: ib.lo }
            } else if ia.lo == ia.hi && ia.lo >= 0 {
                Interval { lo: 0, hi: ia.lo }
            } else {
                Interval::TOP
            }
        }
        Opcode::SRem if ib.lo == ib.hi && ib.lo > 0 => {
            let m = ib.lo - 1;
            if ia.lo >= 0 {
                Interval { lo: 0, hi: m.min(ia.hi) }
            } else {
                Interval { lo: -m, hi: m }
            }
        }
        Opcode::Select if ops.len() >= 3 => {
            let t = eval_expr_interval(f, env, ValueId::new(ops[1]));
            let fv = eval_expr_interval(f, env, ValueId::new(ops[2]));
            t.join(fv)
        }
        _ => Interval::TOP,
    }
}

/// Computes block-entry interval maps for `f` given parameter intervals `param_ivs`.
/// Performs monotone dataflow with widening on loop headers so it always terminates soundly.
fn analyze_function_intervals(
    f: &Function,
    g: &CfgInfo,
    dom: &DomTree,
    param_ivs: &[Interval],
) -> Vec<FxHashMap<ValueId, Interval>> {
    let n = f.blocks.len();
    let mut in_envs: Vec<Option<FxHashMap<ValueId, Interval>>> = vec![None; n];
    let mut entry_env: FxHashMap<ValueId, Interval> = FxHashMap::default();
    for (&pv, &iv) in f.params.iter().zip(param_ivs.iter()) {
        if !iv.is_top() {
            entry_env.insert(pv, iv);
        }
    }
    in_envs[0] = Some(entry_env);

    // Order blocks in simple RPO (dominator-friendly).
    let mut rpo = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    fn dfs(g: &CfgInfo, u: BlockId, seen: &mut [bool], out: &mut Vec<BlockId>) {
        if seen[u.index()] {
            return;
        }
        seen[u.index()] = true;
        for &s in g.succs(u) {
            dfs(g, s, seen, out);
        }
        out.push(u);
    }
    dfs(g, BlockId::from_usize(0), &mut seen, &mut rpo);
    rpo.reverse();

    let mut out_envs: Vec<Option<FxHashMap<ValueId, Interval>>> = vec![None; n];
    let mut edge_envs: FxHashMap<(BlockId, BlockId), FxHashMap<ValueId, Interval>> =
        FxHashMap::default();

    for round in 0..10usize {
        let mut changed = false;
        for &bb in &rpo {
            let Some(mut env) = in_envs[bb.index()].clone() else {
                continue;
            };
            for iid in f.block_insts(bb) {
                let ins = f.insts[iid.index()];
                if !ins.result.is_valid() || f.value_type(ins.result) != Some(TypeId::I64) {
                    continue;
                }
                let iv = if ins.op == Opcode::Phi {
                    let ops = f.inst_raw_operands(&ins);
                    let mut acc: Option<Interval> = None;
                    for pair in ops.as_chunks::<2>().0 {
                        let pb = BlockId::new(pair[0]);
                        let pv = ValueId::new(pair[1]);
                        if !seen[pb.index()] {
                            continue;
                        }
                        let Some(penv) = edge_envs.get(&(pb, bb)) else {
                            if round >= 1 {
                                acc = Some(Interval::TOP);
                            }
                            continue;
                        };
                        let piv = eval_expr_interval(f, penv, pv);
                        acc = Some(match acc {
                            None => piv,
                            Some(cur) => cur.join(piv),
                        });
                    }
                    let joined = acc.unwrap_or(Interval::TOP);
                    if round >= 5
                        && let Some(prev_out) = out_envs[bb.index()].as_ref()
                        && let Some(&old_iv) = prev_out.get(&ins.result)
                    {
                        Interval::widen(old_iv, old_iv.join(joined))
                    } else {
                        joined
                    }
                } else {
                    eval_expr_interval(f, &env, ins.result)
                };
                if !iv.is_top() {
                    env.insert(ins.result, iv);
                } else {
                    env.remove(&ins.result);
                }
            }
            if out_envs[bb.index()].as_ref() != Some(&env) {
                out_envs[bb.index()] = Some(env.clone());
                changed = true;
            }

            // Propagate to successors with `Branch(ICmp)` edge refinements.
            let tid = f.blocks[bb.index()].last_inst;
            if !tid.is_valid() {
                continue;
            }
            let term = f.insts[tid.index()];
            let mut edges: Vec<(BlockId, Option<(ValueId, Interval)>)> = Vec::new();
            match term.op {
                Opcode::Branch => {
                    let ops = f.inst_raw_operands(&term);
                    if ops.len() >= 3 {
                        let cv = ValueId::new(ops[0]);
                        let (tb, fb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
                        let mut ref_t = None;
                        let mut ref_f = None;
                        if let Some(cmp) = def_inst(f, cv)
                            && cmp.op == Opcode::ICmp
                            && cmp.flags == InstFlags::NONE
                            && let Some(pred) = ICmpPred::from_u16(cmp.aux)
                            && let &[cl, cr] = f.inst_raw_operands(&cmp)
                        {
                            let (lv, rv) = (ValueId::new(cl), ValueId::new(cr));
                            if f.value_type(lv) == Some(TypeId::I64) {
                                let la = eval_expr_interval(f, &env, lv);
                                let rb = eval_expr_interval(f, &env, rv);
                                ref_t = refine_from_icmp(pred, true, lv, rv, la, rb);
                                ref_f = refine_from_icmp(pred, false, lv, rv, la, rb);
                            }
                        }
                        edges.push((tb, ref_t));
                        edges.push((fb, ref_f));
                    }
                }
                _ => {
                    // Propagate along ALL CFG successors (`Jump`, `Invoke` normal+unwind,
                    // `Switch`, `InlineAsmBr`) so no reachable predecessor edge is ever missed.
                    for &succ in g.succs(bb) {
                        edges.push((succ, None));
                    }
                }
            }
            for (succ, refine) in edges {
                let mut edge_env = env.clone();
                if let Some((rv, riv)) = refine {
                    edge_env.insert(rv, riv);
                }
                if edge_envs.get(&(bb, succ)) != Some(&edge_env) {
                    edge_envs.insert((bb, succ), edge_env.clone());
                    changed = true;
                }
                let is_backedge = dom.dominates(succ, bb);
                match &mut in_envs[succ.index()] {
                    None => {
                        in_envs[succ.index()] = Some(edge_env);
                        changed = true;
                    }
                    Some(existing) => {
                        let mut next_env: FxHashMap<ValueId, Interval> = FxHashMap::default();
                        for (&k, &old_iv) in existing.iter() {
                            if let Some(&new_iv) = edge_env.get(&k) {
                                let joined = if is_backedge && round >= 5 {
                                    Interval::widen(old_iv, old_iv.join(new_iv))
                                } else {
                                    old_iv.join(new_iv)
                                };
                                if !joined.is_top() {
                                    next_env.insert(k, joined);
                                }
                            }
                        }
                        if next_env != *existing {
                            *existing = next_env;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed && round >= 1 {
            break;
        }
    }

    (0..n)
        .map(|bi| {
            if in_envs[bi].is_some() {
                out_envs[bi].clone().unwrap_or_default()
            } else {
                FxHashMap::default()
            }
        })
        .collect()
}

/// Part 2: Interprocedural parameter interval analysis + intra-function statically proven `ICmp`
/// folding for non-address-taken internal functions.
fn fold_param_ranges(module: &mut Module, addr_taken: &FxHashSet<FuncId>) -> Vec<FuncId> {
    let mut has_incoming: FxHashSet<FuncId> = FxHashSet::default();
    for caller in &module.functions {
        if caller.blocks.is_empty() || caller.aux_calls.is_empty() || is_dead_stub(caller) {
            continue;
        }
        for cd in &caller.aux_calls {
            if let CallTarget::Direct(cid) = cd.target
                && cid != caller.id
            {
                has_incoming.insert(cid);
            }
        }
    }

    // Collect external calls into each non-address-taken internal callee.
    let mut ext_calls: FxHashMap<FuncId, Vec<(FuncId, InstId)>> = FxHashMap::default();
    for caller in &module.functions {
        if caller.blocks.is_empty()
            || caller.aux_calls.is_empty()
            || is_dead_stub(caller)
            || (!addr_taken.contains(&caller.id) && !has_incoming.contains(&caller.id))
        {
            continue;
        }
        for bi in 0..caller.blocks.len() {
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let ins = caller.insts[iid.index()];
                if !matches!(ins.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
                    continue;
                }
                let Some(cd) = caller.aux_calls.get(ins.aux as usize) else {
                    continue;
                };
                if let CallTarget::Direct(cid) = cd.target
                    && cid != caller.id
                    && !addr_taken.contains(&cid)
                {
                    ext_calls.entry(cid).or_default().push((caller.id, iid));
                }
            }
        }
    }

    let mut cids: Vec<FuncId> = ext_calls.keys().copied().collect();
    cids.sort();
    let mut mutated = Vec::new();

    for cid in cids {
        // Compute initial intervals from external call sites.
        let init_param_ivs: Option<Vec<Interval>> = (|| {
            let callee = module.defined_func(cid)?;
            if callee.blocks.is_empty()
                || callee.blocks.len() > 128
                || callee.sig.variadic
                || callee.meta.no_inline
                || callee.meta.calling_conv == CallingConv::Naked
            {
                return None;
            }
            let nparams = callee.params.len();
            if !callee.sig.params.contains(&TypeId::I64) {
                return None;
            }
            let mut ivs: Vec<Option<Interval>> = vec![None; nparams];
            for &(caller_id, call_iid) in &ext_calls[&cid] {
                let caller = module.defined_func(caller_id)?;
                let args = call_args(caller, &caller.insts[call_iid.index()]);
                if args.len() != nparams {
                    return None;
                }
                let empty_env = FxHashMap::default();
                for (i, &raw_a) in args.iter().enumerate() {
                    if callee.sig.params[i] != TypeId::I64 {
                        continue;
                    }
                    let aiv = eval_expr_interval(caller, &empty_env, ValueId::new(raw_a));
                    ivs[i] = Some(match ivs[i] {
                        None => aiv,
                        Some(cur) => cur.join(aiv),
                    });
                }
            }
            let res: Vec<Interval> = ivs.into_iter().map(|o| o.unwrap_or(Interval::TOP)).collect();
            Some(res)
        })();
        let Some(mut param_ivs) = init_param_ivs else {
            continue;
        };

        // Fixed-point across self-recursive calls inside `callee`.
        let callee = module.defined_func(cid).unwrap();
        let g = CfgInfo::compute(callee);
        let dom = DomTree::compute(callee, &g);

        let mut final_envs = Vec::new();
        for iter in 0..7usize {
            let envs = analyze_function_intervals(callee, &g, &dom, &param_ivs);
            let mut next_ivs = param_ivs.clone();
            let mut grew = false;
            for (bi, env) in envs.iter().enumerate() {
                let bb = BlockId::from_usize(bi);
                for iid in callee.block_insts(bb) {
                    let ins = callee.insts[iid.index()];
                    if !matches!(ins.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
                        continue;
                    }
                    let Some(cd) = callee.aux_calls.get(ins.aux as usize) else {
                        continue;
                    };
                    if cd.target != CallTarget::Direct(cid) {
                        continue;
                    }
                    let args = call_args(callee, &ins);
                    for (i, &raw_a) in args.iter().enumerate() {
                        if callee.sig.params.get(i) != Some(&TypeId::I64) {
                            continue;
                        }
                        let aiv = eval_expr_interval(callee, env, ValueId::new(raw_a));
                        let joined = next_ivs[i].join(aiv);
                        let updated = if iter >= 4 {
                            Interval::widen(next_ivs[i], joined)
                        } else {
                            joined
                        };
                        if updated != next_ivs[i] {
                            next_ivs[i] = updated;
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                final_envs = envs;
                break;
            }
            param_ivs = next_ivs;
            if iter == 6 {
                // Force conservative TOP for any parameter still growing, then recompute final env.
                for iv in &mut param_ivs {
                    if !iv.is_top() {
                        *iv = Interval::TOP;
                    }
                }
                final_envs = analyze_function_intervals(callee, &g, &dom, &param_ivs);
            }
        }
        if final_envs.is_empty() {
            continue;
        }

        // Collect all statically proven `ICmp`s in `callee`.
        let mut folds: Vec<(InstId, ValueId, bool)> = Vec::new();
        for (bi, env) in final_envs.iter().enumerate() {
            let bb = BlockId::from_usize(bi);
            for iid in callee.block_insts(bb) {
                let ins = callee.insts[iid.index()];
                if ins.op != Opcode::ICmp || ins.flags != InstFlags::NONE || !ins.result.is_valid()
                {
                    continue;
                }
                let Some(pred) = ICmpPred::from_u16(ins.aux) else {
                    continue;
                };
                let &[cl, cr] = callee.inst_raw_operands(&ins) else {
                    continue;
                };
                let (lv, rv) = (ValueId::new(cl), ValueId::new(cr));
                if callee.value_type(lv) != Some(TypeId::I64) {
                    continue;
                }
                let la = eval_expr_interval(callee, env, lv);
                let rb = eval_expr_interval(callee, env, rv);
                if let Some(res) = eval_icmp_const(pred, la, rb) {
                    folds.push((iid, ins.result, res));
                }
            }
        }
        if !folds.is_empty()
            && let Some(callee_mut) = module.defined_func_mut(cid)
        {
            for (iid, res_v, truth) in folds {
                let cv = insert_const_int_before(callee_mut, iid, TypeId::I1, u128::from(truth));
                replace_all_uses_with(callee_mut, res_v, cv);
            }
            mutated.push(cid);
        }
    }
    mutated
}

/// Runs immutable struct-field constant IPCP followed by recursive parameter interval folding.
/// Returns all mutated `FuncId`s.
pub(super) fn run(module: &mut Module, addr_taken: &FxHashSet<FuncId>) -> Vec<FuncId> {
    let mut mutated = propagate_const_struct_fields(module, addr_taken);
    let range_mutated = fold_param_ranges(module, addr_taken);
    for fid in range_mutated {
        if !mutated.contains(&fid) {
            mutated.push(fid);
        }
    }
    mutated
}
