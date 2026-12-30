//! Intra-block byte-coverage DSE, scalar-stores -> `V128` register coalescing,
//! and 16B `V128`/`I128` store-to-`Memcpy`/`Load(I64)` forwarding (`W-UUID`).

use std::cmp::Ordering;
use rustc_hash::FxHashMap;
use wz_ir::{BlockId, FuncId, Function, Inst, InstFlags, InstId, Module, Opcode, SlotId, TypeId, ValueFlags, ValueId};
use crate::analysis::alias::{BaseObj, EscapeAndOrigins, PtrDecomp, decompose_ptr};
use crate::analysis::{EffectKind, EscapeKind, FnEffectSummary, classify_inst_effect};
use crate::passes::util::{batch_replace_uses, batch_unlink_insts_clean, const_int_of, insert_const_int_before};

const MAX_TRACKED_SLOTS: usize = 64;
const MAX_VEC16_ENTRIES: usize = 32;
#[derive(Copy, Clone, PartialEq, Eq)]
enum ByteSrc {
    Unknown,
    Scalar { val: ValueId, width: u8, src_byte: u8 },
    LoadByte { val: ValueId, src_root: ValueId, src_off: i64, epoch: u32 },
    MemCopy { src_root: ValueId, src_off: i64, epoch: u32 },
    ConstByte(u8),
}
#[derive(Copy, Clone)]
struct Vec16Store { off: u64, val: ValueId, ty: TypeId, bitcast_i64: Option<ValueId> }
struct Ctx<'a> {
    module: Option<&'a Module>, effects: Option<&'a FxHashMap<FuncId, FnEffectSummary>>,
    origins: &'a EscapeAndOrigins, ptr_bytes: u32, cache: FxHashMap<ValueId, PtrDecomp>,
}

fn is_v128(ty: TypeId) -> bool { ty.vec_info().is_some_and(|(w, _, _)| w.bytes() == 16) }
fn scalar_bytes(ty: TypeId) -> Option<u8> {
    match ty { TypeId::I8 => Some(1), TypeId::I16 => Some(2), TypeId::I32 => Some(4), TypeId::I64 => Some(8), _ => None }
}
fn const_u64(func: &Function, raw: u32) -> Option<u64> {
    const_int_of(func, ValueId::new(raw)).and_then(|(c, _)| u64::try_from(c).ok())
}
fn byte_mask(off: u64, len: u64) -> Option<u64> {
    if len == 0 || off.checked_add(len)? > 64 { return None; }
    Some((if len == 64 { u64::MAX } else { (1u64 << len) - 1 }) << off)
}

impl Ctx<'_> {
    fn exact_slot_off(&mut self, func: &Function, ptr: ValueId) -> Option<(SlotId, u64)> {
        if ptr.is_invalid() || self.origins.val_slots.is_empty(ptr.index()) { return None; }
        let d = self.cache.entry(ptr).or_insert_with(|| decompose_ptr(func, self.module, ptr));
        if !d.exact_terms || !d.terms.is_empty() { return None; }
        let BaseObj::Slot(slot) = d.base else { return None };
        let off = u64::try_from(d.const_off).ok()?;
        let si = slot.index();
        (func.slots.get(si).is_some_and(|s| !s.scalable && s.size > 0)
            && self.origins.escapes.get(si).copied() == Some(EscapeKind::NoEscape))
            .then_some((slot, off))
    }
    fn slot_cov_mask(&mut self, func: &Function, ptr: ValueId, len: u64) -> Option<(usize, u64)> {
        let (slot, off) = self.exact_slot_off(func, ptr)?;
        let (si, sz) = (slot.index(), u64::from(func.slots[slot.index()].size));
        if sz <= 64 && off.checked_add(len).is_some_and(|e| e <= sz) { byte_mask(off, len).map(|m| (si, m)) } else { None }
    }
    /// Peels `Bitcast` / constant `PtrOffset` chains back to a non-slot pointer `(root, off)`
    /// whose `val_slots` is empty (so writes to `NoEscape` local slots can never alias `root`).
    fn non_slot_ptr_off(&self, func: &Function, mut ptr: ValueId) -> Option<(ValueId, i64)> {
        if ptr.is_invalid() || !self.origins.val_slots.is_empty(ptr.index()) {
            return None;
        }
        let mut off = 0i64;
        for _ in 0..8 {
            let meta = func.value_meta(ptr)?;
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return Some((ptr, off));
            }
            let inst = func.insts.get(meta.def as usize)?;
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::Bitcast if func.value_type(ptr) == Some(TypeId::PTR) && !ops.is_empty() => {
                    ptr = ValueId::new(ops[0]);
                }
                Opcode::PtrOffset if ops.len() >= 2 => {
                    let (bits, w) = const_int_of(func, ValueId::new(ops[1]))?;
                    let delta = crate::passes::util::sign_extend_bits(bits, w);
                    let d = i64::try_from(delta).ok()?;
                    off = off.checked_add(d)?;
                    ptr = ValueId::new(ops[0]);
                }
                _ => break,
            }
        }
        self.origins.val_slots.is_empty(ptr.index()).then_some((ptr, off))
    }
}

fn emit_val(
    func: &mut Function, before: InstId, op: Opcode, ty: TypeId, ops: &[u32], aux: u16, extra: &mut Vec<InstId>,
) -> ValueId {
    let vflags = if op == Opcode::ConstZero { ValueFlags::CONST } else { ValueFlags::NONE };
    let val = func.alloc_value(func.insts.len() as u32, ty, vflags);
    let (ops_start, ops_len) = if ops.is_empty() { (0, 0) } else { func.push_operands(ops) };
    extra.push(func.insert_inst_before(before, Inst { op, flags: InstFlags::NONE, result: val, ops_start, ops_len, aux }));
    val
}
fn emit_c64(func: &mut Function, before: InstId, v: u64, extra: &mut Vec<InstId>) -> ValueId {
    let id = insert_const_int_before(func, before, TypeId::I64, u128::from(v));
    if let Some(m) = func.value_meta(id) { extra.push(InstId::new(m.def)); }
    id
}

fn emit_byte_run(
    func: &mut Function, before: InstId, (val, width, src_byte): (ValueId, usize, usize),
    run_len: usize, dst_pos: usize, extra: &mut Vec<InstId>,
) -> ValueId {
    let mut cur = if width == 8 { val } else { emit_val(func, before, Opcode::ZExt, TypeId::I64, &[val.raw()], 0, extra) };
    let (lo_g, hi_g) = match dst_pos.cmp(&src_byte) {
        Ordering::Equal => (src_byte > 0, src_byte + run_len < width),
        ord => {
            let (op, dist, lo_g, hi_g) = if ord == Ordering::Less {
                (Opcode::LShr, src_byte - dst_pos, dst_pos > 0, src_byte + run_len < width)
            } else {
                (Opcode::Shl, dst_pos - src_byte, src_byte > 0, src_byte + run_len < width && dst_pos + run_len < 8)
            };
            let sh = emit_c64(func, before, (dist * 8) as u64, extra);
            cur = emit_val(func, before, op, TypeId::I64, &[cur.raw(), sh.raw()], 0, extra);
            (lo_g, hi_g)
        }
    };
    if lo_g || hi_g {
        let mc = emit_c64(func, before, (((1u128 << (run_len * 8)) - 1) << (dst_pos * 8)) as u64, extra);
        cur = emit_val(func, before, Opcode::And, TypeId::I64, &[cur.raw(), mc.raw()], 0, extra);
    }
    cur
}

fn emit_ext_load(
    func: &mut Function, before: InstId, root: ValueId, off: i64, ty: TypeId, extra: &mut Vec<InstId>,
) -> ValueId {
    let ptr = if off == 0 {
        root
    } else {
        let oc = emit_c64(func, before, off as u64, extra);
        emit_val(func, before, Opcode::PtrOffset, TypeId::PTR, &[root.raw(), oc.raw()], 0, extra)
    };
    emit_val(func, before, Opcode::Load, ty, &[ptr.raw(), 1], 0, extra)
}

fn live_ext_src(b: ByteSrc, cur_epoch: u32) -> Option<(ValueId, i64)> {
    match b {
        ByteSrc::LoadByte { src_root, src_off, epoch, .. }
        | ByteSrc::MemCopy { src_root, src_off, epoch }
            if epoch == cur_epoch =>
        {
            Some((src_root, src_off))
        }
        _ => None,
    }
}

fn assemble_u64(
    func: &mut Function,
    before: InstId,
    slice: &[ByteSrc; 8],
    cur_epoch: u32,
    extra: &mut Vec<InstId>,
) -> Option<ValueId> {
    // Reject any stale `MemCopy` or `Unknown` up front before emitting any instructions.
    for &b in slice {
        match b {
            ByteSrc::Unknown => return None,
            ByteSrc::MemCopy { epoch, .. } if epoch != cur_epoch => return None,
            _ => {}
        }
    }
    let (mut c_acc, mut acc, mut dst) = (0u64, None::<ValueId>, 0usize);
    let mut or_acc = |func: &mut Function, v: ValueId, extra: &mut Vec<InstId>| {
        acc = Some(match acc { None => v, Some(p) => emit_val(func, before, Opcode::Or, TypeId::I64, &[p.raw(), v.raw()], 0, extra) });
    };
    while dst < 8 {
        if let Some((root, start_off)) = live_ext_src(slice[dst], cur_epoch) {
            let mut run = 1usize;
            while dst + run < 8
                && start_off.checked_add(run as i64).is_some_and(|want| {
                    live_ext_src(slice[dst + run], cur_epoch) == Some((root, want))
                })
            {
                run += 1;
            }
            if run == 8 && dst == 0 {
                let v = emit_ext_load(func, before, root, start_off, TypeId::I64, extra);
                or_acc(func, v, extra);
                dst += 8;
                continue;
            }
            if run >= 4 {
                let v = emit_ext_load(func, before, root, start_off, TypeId::I32, extra);
                let term = emit_byte_run(func, before, (v, 4, 0), 4, dst, extra);
                or_acc(func, term, extra);
                dst += 4;
                continue;
            }
            if matches!(slice[dst], ByteSrc::MemCopy { .. }) {
                let (w, ty) = if run >= 2 { (2usize, TypeId::I16) } else { (1usize, TypeId::I8) };
                let v = emit_ext_load(func, before, root, start_off, ty, extra);
                let term = emit_byte_run(func, before, (v, w, 0), w, dst, extra);
                or_acc(func, term, extra);
                dst += w;
                continue;
            }
        }
        match slice[dst] {
            ByteSrc::Unknown | ByteSrc::MemCopy { .. } => return None,
            ByteSrc::ConstByte(b) => { c_acc |= u64::from(b) << (dst * 8); dst += 1; }
            ByteSrc::LoadByte { val, .. } => {
                let term = emit_byte_run(func, before, (val, 1, 0), 1, dst, extra);
                or_acc(func, term, extra);
                dst += 1;
            }
            ByteSrc::Scalar { val, width, src_byte } => {
                let mut len = 1usize;
                while dst + len < 8 && slice[dst + len] == (ByteSrc::Scalar { val, width, src_byte: src_byte + len as u8 }) { len += 1; }
                let term = emit_byte_run(func, before, (val, usize::from(width), usize::from(src_byte)), len, dst, extra);
                or_acc(func, term, extra); dst += len;
            }
        }
    }
    if c_acc != 0 { let cv = emit_c64(func, before, c_acc, extra); or_acc(func, cv, extra); }
    acc
}

#[derive(Default)]
struct FwdState { scalar: FxHashMap<SlotId, [ByteSrc; 64]>, vec16: FxHashMap<SlotId, Vec<Vec16Store>> }
impl FwdState {
    fn clear(&mut self) { self.scalar.clear(); self.vec16.clear(); }
    fn remove(&mut self, s: SlotId) { self.scalar.remove(&s); self.vec16.remove(&s); }
    fn is_empty(&self) -> bool { self.scalar.is_empty() && self.vec16.is_empty() }
    fn scalar_slot_mut(&mut self, func: &Function, slot: SlotId, off: u64, len: u64) -> Option<&mut [ByteSrc]> {
        let sz = u64::from(func.slots[slot.index()].size);
        if sz <= 64 && off.checked_add(len).is_some_and(|e| e <= sz) && (self.scalar.contains_key(&slot) || self.scalar.len() < MAX_TRACKED_SLOTS) {
            Some(&mut self.scalar.entry(slot).or_insert([ByteSrc::Unknown; 64])[off as usize..(off + len) as usize])
        } else { None }
    }
    fn invalidate_write(&mut self, ctx: &mut Ctx<'_>, func: &Function, ptr: ValueId, len_opt: Option<u64>) {
        if self.is_empty() || ptr.is_invalid() || ctx.origins.val_slots.is_empty(ptr.index()) { return; }
        if let (Some((slot, off)), Some(len)) = (ctx.exact_slot_off(func, ptr), len_opt) {
            if len == 0 { return; }
            if let Some(bytes) = self.scalar.get_mut(&slot) {
                let (s, e) = (off.min(64) as usize, off.saturating_add(len).min(64) as usize);
                if s < e { bytes[s..e].fill(ByteSrc::Unknown); }
            }
            if let Some(entries) = self.vec16.get_mut(&slot) {
                let w_end = off.saturating_add(len);
                entries.retain(|e| e.off.saturating_add(16) <= off || w_end <= e.off);
                if entries.is_empty() { self.vec16.remove(&slot); }
            }
        } else { ctx.origins.val_slots.for_each_slot(ptr.index(), |s| self.remove(s)); }
    }
    fn record_vec16(&mut self, slot: SlotId, off: u64, val: ValueId, ty: TypeId) {
        if !self.vec16.contains_key(&slot) && self.vec16.len() >= MAX_TRACKED_SLOTS { return; }
        let entries = self.vec16.entry(slot).or_default();
        let end = off.saturating_add(16);
        entries.retain(|e| e.off.saturating_add(16) <= off || end <= e.off);
        if entries.len() >= MAX_VEC16_ENTRIES { entries.remove(0); }
        entries.push(Vec16Store { off, val, ty, bitcast_i64: None });
    }
}

pub(super) fn run(
    func: &mut Function, module: Option<&Module>, effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    origins: &EscapeAndOrigins, ptr_bytes: u32, extra_live: &mut Vec<InstId>,
) -> bool {
    if !origins.has_noescape_candidate_write { return false; }
    let (mut has_fixed, mut has_small) = (false, false);
    for (si, s) in func.slots.iter().enumerate() {
        if !s.scalable && s.size > 0 && origins.escapes.get(si).copied() == Some(EscapeKind::NoEscape) {
            has_fixed = true; if s.size <= 64 { has_small = true; }
        }
    }
    if !has_fixed { return false; }
    // `forward_loads_and_copies` only rewrites when there is a 16B (`V128`/`I128`) store or
    // a `V128` load; check cheaply before building `CfgInfo`/RPO/`end_vec16`.
    let (mut has_vec16_store, mut has_v128_load) = (false, false);
    for &iid in &origins.live_insts {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Store => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() >= 2
                    && func.value_type(ValueId::new(ops[1])).is_some_and(|t| is_v128(t) || t == TypeId::I128)
                {
                    has_vec16_store = true;
                }
            }
            Opcode::Load if has_small && inst.result.is_valid() && func.value_type(inst.result).is_some_and(is_v128) => {
                has_v128_load = true;
            }
            _ => {}
        }
        if has_vec16_store { break; }
    }
    let mut ctx = Ctx { module, effects, origins, ptr_bytes, cache: FxHashMap::default() };
    let mut changed = (has_vec16_store || has_v128_load)
        && forward_loads_and_copies(&mut ctx, func, has_vec16_store, extra_live);
    if has_small && kill_byte_covered(&mut ctx, func) { changed = true; }
    changed
}

fn forward_loads_and_copies(
    ctx: &mut Ctx<'_>, func: &mut Function, has_vec16_store: bool, extra: &mut Vec<InstId>,
) -> bool {
    let (mut state, mut repl, mut dead, mut changed) = (FwdState::default(), FxHashMap::default(), Vec::new(), false);
    let mut bb_byte_loads: FxHashMap<ValueId, (ValueId, i64, u32)> = FxHashMap::default();
    let use_cfg = has_vec16_store && func.blocks.len() > 1;
    let cfg = use_cfg.then(|| crate::analysis::CfgInfo::compute(func));
    let rpo: Vec<BlockId> = match cfg.as_ref() {
        Some(c) => c.rpo().to_vec(),
        None => (0..func.blocks.len()).map(BlockId::from_usize).collect(),
    };
    let mut rpo_idx = if use_cfg { vec![usize::MAX; func.blocks.len()] } else { Vec::new() };
    if use_cfg {
        for (pos, &bb) in rpo.iter().enumerate() {
            rpo_idx[bb.index()] = pos;
        }
    }
    let mut end_vec16: Vec<FxHashMap<SlotId, Vec<Vec16Store>>> = if use_cfg {
        vec![FxHashMap::default(); func.blocks.len()]
    } else {
        Vec::new()
    };
    for &bb in &rpo {
        let bi = bb.index();
        state.clear();
        bb_byte_loads.clear();
        if let Some(c) = cfg.as_ref() {
            let preds = c.preds(bb);
            if preds.len() == 1 {
                let pred = preds[0];
                if pred != bb && rpo_idx[pred.index()] < rpo_idx[bi] && !end_vec16[pred.index()].is_empty() {
                    state.vec16 = end_vec16[pred.index()].clone();
                }
            }
        }
        let mut ext_epoch: u32 = 0;
        let mut cur = func.blocks[bi].first_inst;
        while cur.is_valid() {
            let iid = cur; cur = func.inst_links[iid.index()].next;
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Bitcast | Opcode::Select | Opcode::Phi | Opcode::ICmp | Opcode::VecMaskedLoad => {}
                Opcode::LifetimeStart | Opcode::LifetimeEnd => if !state.is_empty() && let Some(&raw) = ops.first() { state.remove(SlotId::new(raw)); },
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 3 { state.clear(); ext_epoch = ext_epoch.wrapping_add(1); continue; }
                    let (ptr, val) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    let val_ty = func.value_type(val);
                    let dst_slot_off = ctx.exact_slot_off(func, ptr);
                    if dst_slot_off.is_none() {
                        ext_epoch = ext_epoch.wrapping_add(1);
                    }
                    state.invalidate_write(ctx, func, ptr, val_ty.and_then(|t| t.byte_size(ctx.ptr_bytes)).map(u64::from));
                    if let Some(ty) = val_ty && let Some((slot, off)) = dst_slot_off {
                        if let Some(w) = scalar_bytes(ty) {
                            if let Some(dst_b) = state.scalar_slot_mut(func, slot, off, u64::from(w)) {
                                if w == 1 && let Some(&(src_root, src_off, ld_ep)) = bb_byte_loads.get(&val) && ld_ep == ext_epoch {
                                    dst_b[0] = ByteSrc::LoadByte { val, src_root, src_off, epoch: ext_epoch };
                                } else {
                                    for (k, b) in dst_b.iter_mut().enumerate() { *b = ByteSrc::Scalar { val, width: w, src_byte: k as u8 }; }
                                }
                            }
                        } else if (is_v128(ty) || ty == TypeId::I128) && off.checked_add(16).is_some_and(|e| e <= u64::from(func.slots[slot.index()].size)) {
                            state.record_vec16(slot, off, val, ty);
                        }
                    }
                }
                Opcode::Memset => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 4 { state.clear(); ext_epoch = ext_epoch.wrapping_add(1); continue; }
                    let (dst, byte_v, len_opt) = (ValueId::new(ops[0]), ValueId::new(ops[1]), const_u64(func, ops[2]));
                    let dst_slot_off = ctx.exact_slot_off(func, dst);
                    if dst_slot_off.is_none() {
                        ext_epoch = ext_epoch.wrapping_add(1);
                    }
                    state.invalidate_write(ctx, func, dst, len_opt);
                    if let Some(len) = len_opt && len > 0 && let Some((c, _)) = const_int_of(func, byte_v)
                        && let Some((slot, off)) = dst_slot_off && let Some(dst_b) = state.scalar_slot_mut(func, slot, off, len)
                    { dst_b.fill(ByteSrc::ConstByte(c as u8)); }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 4 { state.clear(); ext_epoch = ext_epoch.wrapping_add(1); continue; }
                    let (dst, src, align, len_opt) = (ValueId::new(ops[0]), ValueId::new(ops[1]), ops[3], const_u64(func, ops[2]));
                    let dst_slot_off = ctx.exact_slot_off(func, dst);
                    if dst_slot_off.is_none() {
                        ext_epoch = ext_epoch.wrapping_add(1);
                    }
                    let mut fwd = None;
                    if !state.is_empty() && len_opt == Some(16) && dst.is_valid() && let Some((src_s, src_off)) = ctx.exact_slot_off(func, src)
                        && !ctx.origins.val_slots.contains(dst.index(), src_s)
                        && let Some(e) = state.vec16.get(&src_s).and_then(|v| v.iter().find(|e| e.off == src_off))
                    {
                        let (val, ty) = (e.val, e.ty);
                        let (os, ol) = func.push_operands(&[dst.raw(), val.raw(), align]);
                        func.insts[iid.index()] = Inst { op: Opcode::Store, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start: os, ops_len: ol, aux: 0 };
                        fwd = Some((val, ty)); changed = true;
                    }
                    state.invalidate_write(ctx, func, dst, len_opt);
                    if let Some((val, ty)) = fwd && let Some((dst_s, dst_off)) = dst_slot_off
                        && dst_off.checked_add(16).is_some_and(|e| e <= u64::from(func.slots[dst_s.index()].size))
                    {
                        state.record_vec16(dst_s, dst_off, val, ty);
                    } else if fwd.is_none()
                        && let Some((dst_s, dst_off)) = dst_slot_off
                        && let Some(len) = len_opt
                        && (1..=32).contains(&len)
                        && let Some((src_root, src_base_off)) = ctx.non_slot_ptr_off(func, src)
                        && src_base_off.checked_add(len as i64).is_some()
                        && let Some(dst_b) = state.scalar_slot_mut(func, dst_s, dst_off, len)
                    {
                        for (k, b) in dst_b.iter_mut().enumerate() {
                            *b = ByteSrc::MemCopy { src_root, src_off: src_base_off + k as i64, epoch: ext_epoch };
                        }
                    }
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.is_empty() { state.clear(); ext_epoch = ext_epoch.wrapping_add(1); continue; }
                    let ptr = ValueId::new(ops[0]);
                    let res_ty = func.value_type(inst.result);
                    if res_ty == Some(TypeId::I8) && inst.result.is_valid()
                        && let Some((src_root, src_off)) = ctx.non_slot_ptr_off(func, ptr)
                    {
                        bb_byte_loads.insert(inst.result, (src_root, src_off, ext_epoch));
                    }
                    if state.is_empty() { continue; }
                    let (Some(ty), Some((slot, off))) = (res_ty, ctx.exact_slot_off(func, ptr)) else { continue };
                    if (is_v128(ty) || ty == TypeId::I128)
                        && let Some(es) = state.vec16.get(&slot)
                        && let Some(e) = es.iter().find(|e| e.off == off)
                    {
                        let fwd_v = if e.ty == ty {
                            e.val
                        } else {
                            emit_val(func, iid, Opcode::Bitcast, ty, &[e.val.raw()], 0, extra)
                        };
                        repl.insert(inst.result, fwd_v);
                        dead.push(iid);
                        changed = true;
                        continue;
                    }
                    if is_v128(ty) && u64::from(func.slots[slot.index()].size) <= 64
                        && off.checked_add(16).is_some_and(|e| e <= u64::from(func.slots[slot.index()].size))
                        && let Some(bytes) = state.scalar.get(&slot)
                        && bytes[off as usize..off as usize + 16].iter().all(|b| {
                            !matches!(*b, ByteSrc::Unknown)
                                && !matches!(*b, ByteSrc::MemCopy { epoch, .. } if epoch != ext_epoch)
                        })
                    {
                        let b = off as usize;
                        let lo_b: [ByteSrc; 8] = bytes[b..b + 8].try_into().unwrap();
                        let hi_b: [ByteSrc; 8] = bytes[b + 8..b + 16].try_into().unwrap();
                        let lo = assemble_u64(func, iid, &lo_b, ext_epoch, extra);
                        let hi = assemble_u64(func, iid, &hi_b, ext_epoch, extra);
                        let packed = if lo.is_none() && hi.is_none() { emit_val(func, iid, Opcode::ConstZero, ty, &[], 0, extra) } else {
                            let mut vec = emit_val(func, iid, Opcode::ConstZero, TypeId::V128_I64, &[], 0, extra);
                            if let Some(v) = lo { vec = emit_val(func, iid, Opcode::VecInsertLane, TypeId::V128_I64, &[vec.raw(), v.raw()], 0, extra); }
                            if let Some(v) = hi { vec = emit_val(func, iid, Opcode::VecInsertLane, TypeId::V128_I64, &[vec.raw(), v.raw()], 1, extra); }
                            if ty == TypeId::V128_I64 { vec } else { emit_val(func, iid, Opcode::Bitcast, ty, &[vec.raw()], 0, extra) }
                        };
                        repl.insert(inst.result, packed); dead.push(iid); changed = true; continue;
                    }
                    if ty == TypeId::I64 && let Some(es) = state.vec16.get_mut(&slot)
                        && let Some(e) = es.iter_mut().find(|e| is_v128(e.ty) && (off == e.off || off == e.off + 8))
                    {
                        let lane = u16::from(off != e.off);
                        let v64 = if e.ty == TypeId::V128_I64 { e.val } else {
                            *e.bitcast_i64.get_or_insert_with(|| emit_val(func, iid, Opcode::Bitcast, TypeId::V128_I64, &[e.val.raw()], 0, extra))
                        };
                        repl.insert(inst.result, emit_val(func, iid, Opcode::VecExtractLane, TypeId::I64, &[v64.raw()], lane, extra));
                        dead.push(iid); changed = true;
                    }
                }
                Opcode::VecMaskedStore => {
                    ext_epoch = ext_epoch.wrapping_add(1);
                    if !state.is_empty() {
                        if let Some(&p) = ops.first() {
                            let ptr = ValueId::new(p);
                            if ptr.is_valid() { ctx.origins.val_slots.for_each_slot(ptr.index(), |s| state.remove(s)); }
                        } else { state.clear(); }
                    }
                }
                _ => {
                    if classify_inst_effect(func, &inst, ctx.effects) != EffectKind::Pure {
                        ext_epoch = ext_epoch.wrapping_add(1);
                        if !state.is_empty() { state.clear(); }
                    }
                }
            }
        }
        if use_cfg && !state.vec16.is_empty() {
            end_vec16[bi] = std::mem::take(&mut state.vec16);
        }
    }
    if !dead.is_empty() { batch_unlink_insts_clean(func, &dead); batch_replace_uses(func, &repl); }
    changed
}

fn clear_cov(covered: &mut [u64], dirty: &mut Vec<usize>) { for si in dirty.drain(..) { covered[si] = 0; } }
fn clear_read_cov(ctx: &mut Ctx<'_>, func: &Function, covered: &mut [u64], dirty: &[usize], ptr: ValueId, len_opt: Option<u64>) {
    if dirty.is_empty() || ptr.is_invalid() || ctx.origins.val_slots.is_empty(ptr.index()) { return; }
    if let Some((slot, off)) = ctx.exact_slot_off(func, ptr) {
        let si = slot.index();
        if si < covered.len() && covered[si] != 0 {
            if let Some(m) = len_opt.and_then(|l| byte_mask(off, l)) { covered[si] &= !m; } else { covered[si] = 0; }
        }
    } else { ctx.origins.val_slots.for_each_slot(ptr.index(), |s| if let Some(c) = covered.get_mut(s.index()) { *c = 0; }); }
}

fn kill_byte_covered(ctx: &mut Ctx<'_>, func: &mut Function) -> bool {
    let (num_slots, mut covered, mut dirty, mut insts, mut dead) =
        (func.slots.len(), Vec::<u64>::new(), Vec::<usize>::new(), Vec::new(), Vec::new());
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if func.block_insts(bb).filter(|&i| matches!(func.insts[i.index()].op, Opcode::Store | Opcode::Memset | Opcode::Memcpy | Opcode::Memmove)).take(2).count() < 2 { continue; }
        if covered.is_empty() { covered.resize(num_slots, 0); } else { clear_cov(&mut covered, &mut dirty); }
        insts.clear(); insts.extend(func.block_insts(bb));
        for &iid in insts.iter().rev() {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Store | Opcode::Memset => {
                    let is_store = inst.op == Opcode::Store;
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < if is_store { 3 } else { 4 } { clear_cov(&mut covered, &mut dirty); continue; }
                    let len_opt = if is_store { func.value_type(ValueId::new(ops[1])).and_then(|t| t.byte_size(ctx.ptr_bytes)).map(u64::from) } else { const_u64(func, ops[2]) };
                    let Some(len) = len_opt else { if is_store { clear_cov(&mut covered, &mut dirty); } continue; };
                    if !is_store && len == 0 { dead.push(iid); continue; }
                    if let Some((si, m)) = ctx.slot_cov_mask(func, ValueId::new(ops[0]), len) {
                        if (covered[si] & m) == m { dead.push(iid); } else { if covered[si] == 0 { dirty.push(si); } covered[si] |= m; }
                    }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    if inst.flags.contains(InstFlags::VOLATILE) || ops.len() < 4 { clear_cov(&mut covered, &mut dirty); continue; }
                    let (dst, src, len_opt) = (ValueId::new(ops[0]), ValueId::new(ops[1]), const_u64(func, ops[2]));
                    if let Some(len) = len_opt {
                        if len == 0 { continue; }
                        let dc = ctx.slot_cov_mask(func, dst, len);
                        if let Some((si, m)) = dc && (covered[si] & m) == m { dead.push(iid); continue; }
                        if let Some((si, m)) = dc { if covered[si] == 0 { dirty.push(si); } covered[si] |= m; }
                    }
                    clear_read_cov(ctx, func, &mut covered, &dirty, src, len_opt);
                }
                Opcode::Load | Opcode::VecMaskedLoad => {
                    if (inst.op == Opcode::Load && inst.flags.contains(InstFlags::VOLATILE)) || ops.is_empty() { clear_cov(&mut covered, &mut dirty); continue; }
                    let sz = func.value_type(inst.result).and_then(|t| t.byte_size(ctx.ptr_bytes)).map(u64::from);
                    clear_read_cov(ctx, func, &mut covered, &dirty, ValueId::new(ops[0]), sz);
                }
                Opcode::LifetimeStart | Opcode::LifetimeEnd => if let Some(&raw) = ops.first() && let Some(c) = covered.get_mut(SlotId::new(raw).index()) { *c = 0; },
                Opcode::VecMaskedStore => {}
                _ => if !dirty.is_empty() && classify_inst_effect(func, &inst, ctx.effects) != EffectKind::Pure { clear_cov(&mut covered, &mut dirty); },
            }
        }
    }
    if dead.is_empty() { false } else { batch_unlink_insts_clean(func, &dead); true }
}

#[cfg(test)]
mod tests {
    use wz_ir::{BlockId, CallingConv, DataSection, FuncId, FunctionBuilder, InstFlags, InterpConfig, Module, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId, ValueId, verify_module};
    use wz_target::OptLevel;
    use crate::fuzz::diff_check_pipeline;
    use crate::passes::DseAdcePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    const PARAMS: [TypeId; 7] = [TypeId::PTR, TypeId::I64, TypeId::I32, TypeId::I32, TypeId::I32, TypeId::I64, TypeId::I64];

    fn emit_hex_stores(fb: &mut FunctionBuilder<'_>, hex: ValueId, vals: &[ValueId; 6]) {
        for ((off, align), &v) in [(0u128, 8u32), (8, 4), (12, 4), (16, 4), (20, 4), (24, 8)].into_iter().zip(vals) {
            let p = if off == 0 { hex } else { let c = fb.const_int(TypeId::I64, off); fb.ptr_offset(hex, c) };
            fb.store(p, v, align);
        }
    }

    fn run_and_verify(module: &Module, entry: FuncId) -> Module {
        verify_module(module).expect("initial module must verify");
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, TargetSpec::host());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(DseAdcePass);
        let after = diff_check_pipeline(module, &pipe, entry, &[], InterpConfig::default()).expect("diff_check_pipeline");
        verify_module(&after).expect("post-opt module must verify");
        after
    }

    #[test]
    fn vec_fwd_parse_hyphenated_coalesces_and_forwards() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let pfid = mb.declare_function("parse_like", PARAMS.to_vec(), vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(pfid); let bb0 = fb.create_block(); fb.switch_to_block(bb0);
            let (dst, vals) = (fb.param(0), [fb.param(1), fb.param(2), fb.param(3), fb.param(4), fb.param(5), fb.param(6)]);
            let hex_s = fb.create_slot(32, 16); let buf_s = fb.create_slot(16, 16);
            let hex = fb.addr_of_slot(hex_s); let buf = fb.addr_of_slot(buf_s);
            let z8 = fb.const_int(TypeId::I8, 0); let c32 = fb.const_int(TypeId::I64, 32);
            let c16 = fb.const_int(TypeId::I64, 16); let c8 = fb.const_int(TypeId::I64, 8);
            fb.memset(hex, z8, c32, 16, false); emit_hex_stores(&mut fb, hex, &vals);
            let hex16 = fb.ptr_offset(hex, c16);
            let v0 = fb.load(hex, TypeId::V128_I8, 16); let v1 = fb.load(hex16, TypeId::V128_I8, 16);
            let comb = fb.binop(Opcode::Xor, InstFlags::NONE, v0, v1);
            fb.store(buf, comb, 16); fb.memcpy(dst, buf, c16, 1, false);
            let buf8 = fb.ptr_offset(buf, c8);
            let lo = fb.load(buf, TypeId::I64, 8); let hi = fb.load(buf8, TypeId::I64, 8);
            let sum = fb.add(lo, hi); fb.ret(&[sum]); fb.finish();
        }
        let cfid = mb.declare_function("byte_cov_kill", PARAMS[1..].to_vec(), vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(cfid); let bb0 = fb.create_block(); let bb1 = fb.create_block();
            let vals = [fb.param(0), fb.param(1), fb.param(2), fb.param(3), fb.param(4), fb.param(5)];
            let hex_s = fb.create_slot(32, 16); fb.switch_to_block(bb0);
            let hex = fb.addr_of_slot(hex_s); let z8 = fb.const_int(TypeId::I8, 0);
            let c32 = fb.const_int(TypeId::I64, 32); let c24 = fb.const_int(TypeId::I64, 24);
            fb.memset(hex, z8, c32, 16, false); emit_hex_stores(&mut fb, hex, &vals);
            fb.jump(bb1); fb.switch_to_block(bb1);
            let hex24 = fb.ptr_offset(hex, c24);
            let a = fb.load(hex, TypeId::I64, 8); let b = fb.load(hex24, TypeId::I64, 8);
            let s = fb.add(a, b); fb.ret(&[s]); fb.finish();
        }
        let out_g = mb.add_data("out_buf", 16, DataSection::Data, vec![0u8; 16]);
        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry); let bb0 = fb.create_block(); fb.switch_to_block(bb0);
            let dst = fb.addr_of_data(out_g);
            let a0 = fb.const_int(TypeId::I64, 0x0807_0605_0403_0201); let a1 = fb.const_int(TypeId::I32, 0x0c0b_0a09);
            let a2 = fb.const_int(TypeId::I32, 0x100f_0e0d); let a3 = fb.const_int(TypeId::I32, 0x1413_1211);
            let a4 = fb.const_int(TypeId::I64, 0xdead_beef_1817_1615); let a5 = fb.const_int(TypeId::I64, 0x201f_1e1d_1c1b_1a19);
            let r1 = fb.call(pfid, &[dst, a0, a1, a2, a3, a4, a5], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(cfid, &[a0, a1, a2, a3, a4, a5], TypeId::I64, None, None).unwrap();
            let c8 = fb.const_int(TypeId::I64, 8); let dst8 = fb.ptr_offset(dst, c8);
            let o0 = fb.load(dst, TypeId::I64, 8); let o1 = fb.load(dst8, TypeId::I64, 8);
            let s0 = fb.add(r1, r2); let s1 = fb.add(o0, o1); let tot = fb.add(s0, s1);
            fb.ret(&[tot]); fb.finish();
        }
        let after = run_and_verify(&mb.finish(), entry);
        let f = after.defined_func(pfid).unwrap();
        let insts: Vec<_> = f.block_insts(BlockId::new(0)).map(|i| f.insts[i.index()]).collect();
        assert!(!insts.iter().any(|i| matches!(i.op, Opcode::Memset | Opcode::Memcpy | Opcode::Load)));
        let stores: Vec<_> = insts.iter().filter(|i| i.op == Opcode::Store).collect();
        assert_eq!(stores.len(), 1);
        let sops = f.inst_raw_operands(stores[0]);
        assert_eq!((ValueId::new(sops[0]), f.value_type(ValueId::new(sops[1])), sops[2]), (f.params[0], Some(TypeId::V128_I8), 1));
        let fc = after.defined_func(cfid).unwrap();
        assert!(!fc.block_insts(BlockId::new(0)).any(|i| fc.insts[i.index()].op == Opcode::Memset));
    }

    #[test]
    fn vec_fwd_blocks_on_unknown_call_and_volatile_store() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let barrier = mb.declare_extern("opaque_barrier", Signature::new(vec![], vec![], CallingConv::Rust));
        let build = |mb: &mut ModuleBuilder, name: &str, use_call: bool| {
            let fid = mb.declare_function(name, PARAMS.to_vec(), vec![], CallingConv::Rust);
            let mut fb = mb.build_function(fid); let bb0 = fb.create_block(); fb.switch_to_block(bb0);
            let (dst, vals) = (fb.param(0), [fb.param(1), fb.param(2), fb.param(3), fb.param(4), fb.param(5), fb.param(6)]);
            let hex_s = fb.create_slot(32, 16); let buf_s = fb.create_slot(16, 16); let vol_s = fb.create_slot(8, 8);
            let hex = fb.addr_of_slot(hex_s); let buf = fb.addr_of_slot(buf_s); let vp = fb.addr_of_slot(vol_s);
            let z8 = fb.const_int(TypeId::I8, 0); let z64 = fb.const_int(TypeId::I64, 0);
            let c32 = fb.const_int(TypeId::I64, 32); let c16 = fb.const_int(TypeId::I64, 16);
            let emit_bar = |fb: &mut FunctionBuilder<'_>| if use_call { let _ = fb.call(barrier, &[], TypeId::VOID, None, None); } else { fb.store_with_flags(vp, z64, 8, InstFlags::VOLATILE); };
            fb.memset(hex, z8, c32, 16, false); emit_bar(&mut fb); emit_hex_stores(&mut fb, hex, &vals); emit_bar(&mut fb);
            let v0 = fb.load(hex, TypeId::V128_I8, 16); fb.store(buf, v0, 16); emit_bar(&mut fb);
            fb.memcpy(dst, buf, c16, 1, false); fb.ret(&[]); fb.finish(); fid
        };
        let call_fid = build(&mut mb, "blocked_call", true); let vol_fid = build(&mut mb, "blocked_vol", false);
        let out_g = mb.add_data("out_neg", 16, DataSection::Data, vec![0u8; 16]);
        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry); let bb0 = fb.create_block(); fb.switch_to_block(bb0);
            let dst = fb.addr_of_data(out_g); let c1 = fb.const_int(TypeId::I64, 1); let c2 = fb.const_int(TypeId::I32, 2);
            let _ = fb.call(vol_fid, &[dst, c1, c2, c2, c2, c1, c1], TypeId::VOID, None, None);
            let res = fb.load(dst, TypeId::I64, 8); fb.ret(&[res]); fb.finish();
        }
        let after = run_and_verify(&mb.finish(), entry);
        for fid in [call_fid, vol_fid] {
            let f = after.defined_func(fid).unwrap();
            let ops: Vec<_> = f.block_insts(BlockId::new(0)).map(|i| f.insts[i.index()].op).collect();
            assert!(ops.contains(&Opcode::Memset) && ops.contains(&Opcode::Load) && ops.contains(&Opcode::Memcpy));
        }
    }

    #[test]
    fn vec_fwd_coalesces_uuid_byte_loads_and_memcpy12_into_wide_loads() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let uuid_g = mb.add_data("uuid_in", 8, DataSection::Rodata, b"550e8400-e29b-41d4-a716-446655440000".to_vec());
        let pfid = mb.declare_function("uuid_like", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(pfid);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let src = fb.param(0);
            let hex_s = fb.create_slot(32, 16);
            let hex = fb.addr_of_slot(hex_s);
            let copy_byte = |fb: &mut FunctionBuilder<'_>, so: u128, doff: u128| {
                let sp = if so == 0 { src } else { let c = fb.const_int(TypeId::I64, so); fb.ptr_offset(src, c) };
                let dp = if doff == 0 { hex } else { let c = fb.const_int(TypeId::I64, doff); fb.ptr_offset(hex, c) };
                let b = fb.load(sp, TypeId::I8, 1);
                fb.store(dp, b, 1);
            };
            for i in 0..8u128 { copy_byte(&mut fb, i, i); }
            for i in 0..4u128 { copy_byte(&mut fb, 9 + i, 8 + i); }
            for i in 0..4u128 { copy_byte(&mut fb, 14 + i, 12 + i); }
            let c19 = fb.const_int(TypeId::I64, 19);
            let s19 = fb.ptr_offset(src, c19);
            let w19 = fb.load(s19, TypeId::I32, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            let h16 = fb.ptr_offset(hex, c16);
            fb.store(h16, w19, 4);
            let c20 = fb.const_int(TypeId::I64, 20);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c12 = fb.const_int(TypeId::I64, 12);
            let h20 = fb.ptr_offset(hex, c20);
            let s24 = fb.ptr_offset(src, c24);
            fb.memcpy(h20, s24, c12, 1, false);
            let v0 = fb.load(hex, TypeId::V128_I8, 16);
            let v1 = fb.load(h16, TypeId::V128_I8, 16);
            let x = fb.binop(Opcode::Xor, InstFlags::NONE, v0, v1);
            let x64 = fb.cast(Opcode::Bitcast, x, TypeId::V128_I64);
            let lo = fb.vec_extract_lane(x64, 0);
            let hi = fb.vec_extract_lane(x64, 1);
            let res = fb.add(lo, hi);
            fb.ret(&[res]);
            fb.finish();
        }
        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.addr_of_data(uuid_g);
            let r = fb.call(pfid, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let after = run_and_verify(&mb.finish(), entry);
        let f = after.defined_func(pfid).unwrap();
        let insts: Vec<_> = f.block_insts(BlockId::new(0)).map(|i| f.insts[i.index()]).collect();
        assert!(!insts.iter().any(|i| matches!(i.op, Opcode::Store | Opcode::Memcpy)), "all hex stores/memcpy must vanish");
        let i8_loads = insts.iter().filter(|i| i.op == Opcode::Load && f.value_type(i.result) == Some(TypeId::I8)).count();
        assert_eq!(i8_loads, 0, "16 byte loads should coalesce into wide I64/I32 loads");
    }

    #[test]
    fn vec_fwd_forwards_v128_across_single_pred_branch() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let data_g = mb.add_data("v128_in", 16, DataSection::Rodata, (0u8..32).collect());
        let fid = mb.declare_function("xblock_v128", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_err = fb.create_block();
            fb.switch_to_block(bb0);
            let (src, flag) = (fb.param(0), fb.param(1));
            let s = fb.create_slot(32, 16);
            let sp = fb.addr_of_slot(s);
            let c16 = fb.const_int(TypeId::I64, 16);
            let src16 = fb.ptr_offset(src, c16);
            let sp16 = fb.ptr_offset(sp, c16);
            let v0 = fb.load(src, TypeId::V128_I8, 16);
            let v1 = fb.load(src16, TypeId::V128_I8, 16);
            fb.store(sp, v0, 16);
            fb.store(sp16, v1, 16);
            let c0 = fb.const_int(TypeId::I64, 0);
            let ok = fb.icmp(wz_ir::ICmpPred::Eq, flag, c0);
            fb.branch(ok, bb_ok, bb_err);

            fb.switch_to_block(bb_ok);
            let r0 = fb.load(sp, TypeId::V128_I8, 16);
            let r1 = fb.load(sp16, TypeId::V128_I8, 16);
            let x = fb.binop(Opcode::Xor, InstFlags::NONE, r0, r1);
            let x64 = fb.cast(Opcode::Bitcast, x, TypeId::V128_I64);
            let lo = fb.vec_extract_lane(x64, 0);
            let hi = fb.vec_extract_lane(x64, 1);
            let sum = fb.add(lo, hi);
            fb.ret(&[sum]);

            fb.switch_to_block(bb_err);
            let m1 = fb.const_int(TypeId::I64, 99);
            fb.ret(&[m1]);
            fb.finish();
        }
        let entry = mb.declare_function("entry", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(entry);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.addr_of_data(data_g);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let a = fb.call(fid, &[p, z], TypeId::I64, None, None).unwrap();
            let b = fb.call(fid, &[p, one], TypeId::I64, None, None).unwrap();
            let res = fb.add(a, b);
            fb.ret(&[res]);
            fb.finish();
        }
        let after = run_and_verify(&mb.finish(), entry);
        let f = after.defined_func(fid).unwrap();
        let stores: usize = (0..f.blocks.len())
            .map(|bi| f.block_insts(BlockId::from_usize(bi)).filter(|&i| f.insts[i.index()].op == Opcode::Store).count())
            .sum();
        assert_eq!(stores, 0, "cross-block single-pred V128 forwarding should eliminate stack stores");
    }
}
