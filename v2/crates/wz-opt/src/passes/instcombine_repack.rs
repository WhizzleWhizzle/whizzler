//! Collapse a word split into byte fields, packed into a wider temporary, and
//! unpacked back into its original positions (e.g. little-endian readers), and
//! fold same-block small `NoEscape` stack-slot `Memcpy` + scalar `Load` pairs
//! directly into unaligned scalar loads (e.g. `u8to64_le` / `from_le_bytes`).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, ConstData, Inst, InstId, SlotId, TypeId, ValueFlags};

use super::{Function, InstFlags, Opcode, ValueId, const_int_of, defining_inst};
use crate::analysis::{EscapeKind, compute_escape_map_with_live};
use crate::passes::util::sign_extend_bits;

/// Walk backwards, carrying a mask in the current operand's coordinates.
/// Each surviving bit must end at the *same* position in one common source.
/// Zero bits are harmless under OR. Only an intact low prefix may survive.
struct Repack<'a> {
    f: &'a Function,
    width: u8,
    source: Option<ValueId>,
    remaining: u8,
}

impl Repack<'_> {
    fn trace(&mut self, v: ValueId, mask: u64, shift: i32) -> Option<u64> {
        self.remaining = self.remaining.checked_sub(1)?;
        let width = self.f.value_type(v)?.int_bits()?;
        if width > 64 || width == 0 {
            return None;
        }
        let mask = mask & (u64::MAX >> (64 - width));
        if let Some(inst) = defining_inst(self.f, v) {
            let ops = self.f.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Trunc | Opcode::ZExt => {
                    return self.trace(ValueId::new(ops[0]), mask, shift);
                }
                Opcode::And => {
                    let (x, y) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if let Some((m, _)) = const_int_of(self.f, y) {
                        return self.trace(x, mask & m as u64, shift);
                    }
                    if let Some((m, _)) = const_int_of(self.f, x) {
                        return self.trace(y, mask & m as u64, shift);
                    }
                }
                Opcode::Shl | Opcode::LShr => {
                    if inst.flags != InstFlags::NONE {
                        return None;
                    }
                    let n = const_int_of(self.f, ValueId::new(ops[1]))?.0;
                    if n >= u128::from(width) {
                        return None;
                    }
                    let src = ValueId::new(ops[0]);
                    return if inst.op == Opcode::Shl {
                        self.trace(src, mask >> n, shift - n as i32)
                    } else {
                        self.trace(src, mask << n, shift + n as i32)
                    };
                }
                Opcode::Or => {
                    let l = self.trace(ValueId::new(ops[0]), mask, shift)?;
                    let r = self.trace(ValueId::new(ops[1]), mask, shift)?;
                    return Some(l | r);
                }
                // Reuse one SSA result, without moving or repeating the
                // operation that produced it.
                Opcode::Load | Opcode::Call | Opcode::Invoke | Opcode::IndirectCall => {}
                _ => return None,
            }
        }
        if width != self.width || shift != 0 || *self.source.get_or_insert(v) != v {
            return None;
        }
        Some(mask)
    }
}

pub(super) fn source_and_mask(f: &Function, width: u8, a: ValueId, b: ValueId) -> Option<(ValueId, u64)> {
    if !matches!(width, 32 | 64) {
        return None;
    }
    // Avoid recursing on ordinary flag combinations. Bound the total number
    // of visits, including repeated visits to shared subexpressions.
    let field = |v| defining_inst(f, v).is_some_and(|i| matches!(i.op, Opcode::Shl | Opcode::Or));
    if !field(a) && !field(b) {
        return None;
    }
    let all = u64::MAX >> (64 - width);
    let mut proof = Repack {
        f,
        width,
        source: None,
        remaining: 48,
    };
    let covered = proof.trace(a, all, 0)? | proof.trace(b, all, 0)?;
    // A low prefix can be rebuilt with one immediate mask. Keep sparse
    // layouts unchanged so we never introduce a large materialized constant.
    (covered != 0 && covered & covered.wrapping_add(1) == 0).then_some((proof.source?, covered))
}

/// Folds same-block `Memcpy(slot + o1, src, N, align A); ...; Load(scalar_ty, slot + o2)`
/// directly into `Load(scalar_ty, src + (o2 - o1), align A')` for `NoEscape`, non-scalable
/// stack slots whose pointers only derive via constant `PtrOffset`.
///
/// Running at the end of `InstCombinePass` catches leaf functions (such as
/// `core::hash::sip::u8to64_le`) whose copy length only folds to a constant during
/// `InstCombine` after `for_pre_lto`'s initial `SroaMem2RegPass`, unlocking DSE of the
/// dead stack slot and shrinking the leaf before `InlinePass` evaluates it.
pub(crate) fn fold_small_slot_memcpy_loads(func: &mut Function) -> bool {
    if func.slots.is_empty() || func.blocks.is_empty() {
        return false;
    }

    // Cheap zero-allocation pre-scan: require at least one block with both a non-volatile
    // `Memcpy` and a non-volatile scalar `Load`.
    let mut any_cand_bb = false;
    for bi in 0..func.blocks.len() {
        let mut saw_mc = false;
        let mut saw_ld = false;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            if inst.op == Opcode::Memcpy {
                saw_mc = true;
            } else if inst.op == Opcode::Load
                && func.value_type(inst.result).is_some_and(|t| {
                    matches!(
                        t,
                        TypeId::I8
                            | TypeId::I16
                            | TypeId::I32
                            | TypeId::I64
                            | TypeId::F32
                            | TypeId::F64
                    )
                })
            {
                saw_ld = true;
            }
            if saw_mc && saw_ld {
                any_cand_bb = true;
                break;
            }
        }
        if any_cand_bb {
            break;
        }
    }
    if !any_cand_bb {
        return false;
    }

    let (escapes, live_insts, saw_addr) = compute_escape_map_with_live(func, None);
    if !saw_addr || !escapes.contains(&EscapeKind::NoEscape) {
        return false;
    }

    // Trace exact `(SlotId, const_offset)` for `NoEscape`, non-scalable slots.
    let num_slots = func.slots.len();
    let mut base_dq = vec![false; num_slots];
    for (si, sl) in func.slots.iter().enumerate() {
        if sl.scalable || escapes[si] != EscapeKind::NoEscape {
            base_dq[si] = true;
        }
    }
    let mut ptr_map: FxHashMap<ValueId, (SlotId, i128)> = FxHashMap::default();
    let mut ptr_offs: FxHashMap<ValueId, Vec<(ValueId, ValueId)>> = FxHashMap::default();
    let mut work: Vec<ValueId> = Vec::new();
    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        if !inst.result.is_valid() {
            continue;
        }
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots && !base_dq[s.index()] {
                        ptr_map.insert(inst.result, (s, 0));
                        work.push(inst.result);
                    }
                }
            }
            Opcode::PtrOffset => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() >= 2 {
                    ptr_offs
                        .entry(ValueId::new(ops[0]))
                        .or_default()
                        .push((inst.result, ValueId::new(ops[1])));
                }
            }
            _ => {}
        }
    }
    while let Some(base) = work.pop() {
        let Some(&(slot, base_off)) = ptr_map.get(&base) else {
            continue;
        };
        if base_dq[slot.index()] {
            continue;
        }
        let Some(children) = ptr_offs.get(&base) else {
            continue;
        };
        for &(res, off_v) in children {
            if let Some((bits, w)) = const_int_of(func, off_v)
                && let Some(tot) = base_off.checked_add(sign_extend_bits(bits, w))
            {
                if ptr_map.insert(res, (slot, tot)).is_none() {
                    work.push(res);
                }
            } else {
                base_dq[slot.index()] = true;
            }
        }
    }
    ptr_map.retain(|_, &mut (s, _)| !base_dq[s.index()]);
    if ptr_map.is_empty() {
        return false;
    }

    // Ensure every derived pointer of a tracked slot stays inside `ptr_map`:
    // disqualify any slot whose pointer escapes into `Phi`/`Select`/`Bitcast`/
    // `Store` value/calls/etc. so our intra-block store/memcpy scan is exhaustive.
    for &iid in &live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::PtrOffset => {
                for &r in ops.iter().skip(1) {
                    if let Some(&(s, _)) = ptr_map.get(&ValueId::new(r)) {
                        base_dq[s.index()] = true;
                    }
                }
            }
            Opcode::Load | Opcode::ICmp => {}
            Opcode::Store if ops.len() >= 2 => {
                if let Some(&(s, _)) = ptr_map.get(&ValueId::new(ops[1])) {
                    base_dq[s.index()] = true;
                }
            }
            Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                if let Some(&(s, _)) = ptr_map.get(&ValueId::new(ops[2])) {
                    base_dq[s.index()] = true;
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                for &r in &ops[1..3] {
                    if let Some(&(s, _)) = ptr_map.get(&ValueId::new(r)) {
                        base_dq[s.index()] = true;
                    }
                }
            }
            // Labels and global IDs can have the same index as a slot pointer.
            _ => crate::passes::util::for_each_inst_value_use(func, &inst, |v| {
                if let Some(&(s, _)) = ptr_map.get(&v) {
                    base_dq[s.index()] = true;
                }
            }),
        }
    }
    ptr_map.retain(|_, &mut (s, _)| !base_dq[s.index()]);
    if ptr_map.is_empty() {
        return false;
    }

    let mut blocks_with_mc: FxHashSet<BlockId> = FxHashSet::default();
    let mut loads_by_bb: FxHashMap<BlockId, Vec<(InstId, SlotId, i128, u64)>> =
        FxHashMap::default();
    for &iid in &live_insts {
        let bb = func.inst_links[iid.index()].block;
        if !bb.is_valid() {
            continue;
        }
        let inst = func.insts[iid.index()];
        if inst.flags.contains(InstFlags::VOLATILE) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        if inst.op == Opcode::Memcpy
            && ops.len() >= 4
            && let Some(&(s, off)) = ptr_map.get(&ValueId::new(ops[0]))
            && off >= 0
            && !base_dq[s.index()]
        {
            blocks_with_mc.insert(bb);
        } else if inst.op == Opcode::Load
            && ops.len() >= 2
            && let Some(&(s, off)) = ptr_map.get(&ValueId::new(ops[0]))
            && off >= 0
            && !base_dq[s.index()]
            && let Some(ty) = func.value_type(inst.result)
            && matches!(
                ty,
                TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::F32 | TypeId::F64
            )
            && let Some(sz) = ty.byte_size(8)
        {
            loads_by_bb
                .entry(bb)
                .or_default()
                .push((iid, s, off, u64::from(sz)));
        }
    }
    if blocks_with_mc.is_empty() || loads_by_bb.is_empty() {
        return false;
    }

    let mut rewrites: Vec<(InstId, ValueId, u64, u32)> = Vec::new();
    for (bb, loads) in loads_by_bb {
        if !blocks_with_mc.contains(&bb) {
            continue;
        }
        let bb_insts: Vec<InstId> = func.block_insts(bb).collect();
        let mut pos_of: FxHashMap<InstId, usize> = FxHashMap::default();
        for (idx, &id) in bb_insts.iter().enumerate() {
            pos_of.insert(id, idx);
        }

        for (ld_iid, slot, ld_off, sz) in loads {
            let Some(&ld_pos) = pos_of.get(&ld_iid) else {
                continue;
            };
            let ld_lo = ld_off as u64;
            let ld_hi = ld_lo.saturating_add(sz);

            let mut found_mc: Option<(usize, ValueId, u64, u32)> = None;
            for idx in (0..ld_pos).rev() {
                let id = bb_insts[idx];
                let inst = func.insts[id.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::Memcpy if ops.len() >= 4 => {
                        if let Some(&(ds, doff)) = ptr_map.get(&ValueId::new(ops[0]))
                            && ds == slot
                        {
                            let Some(len) = const_int_of(func, ValueId::new(ops[2]))
                                .and_then(|(lb, _)| u64::try_from(lb).ok())
                            else {
                                break;
                            };
                            if doff < 0 {
                                break;
                            }
                            let d_lo = doff as u64;
                            let d_hi = d_lo.saturating_add(len);
                            let src = ValueId::new(ops[1]);
                            if !inst.flags.contains(InstFlags::VOLATILE)
                                // Larger aggregate copies are profitable when
                                // scalarization immediately reads the fields back.
                                && (len <= 64 || (len <= 128 && ld_pos - idx <= 48
                                    && bb_insts[idx + 1..ld_pos].iter().all(|id| {
                                        let i = &func.insts[id.index()];
                                        matches!(i.op, Opcode::Load | Opcode::PtrOffset | Opcode::ConstInt)
                                            && !i.flags.contains(InstFlags::VOLATILE)
                                    })))
                                && d_lo <= ld_lo
                                && ld_hi <= d_hi
                                && ptr_map.get(&src).is_none_or(|&(ss, _)| ss != slot)
                            {
                                found_mc = Some((idx, src, ld_lo - d_lo, ops[3].max(1)));
                                break;
                            }
                            if d_lo < ld_hi && ld_lo < d_hi {
                                break;
                            }
                        }
                    }
                    Opcode::Store if ops.len() >= 2 => {
                        if let Some(&(ds, doff)) = ptr_map.get(&ValueId::new(ops[0]))
                            && ds == slot
                        {
                            let wsz = func
                                .value_type(ValueId::new(ops[1]))
                                .and_then(|t| t.byte_size(8))
                                .map_or(0, u64::from);
                            if wsz == 0 || doff < 0 {
                                break;
                            }
                            let lo = doff as u64;
                            let hi = lo.saturating_add(wsz);
                            if lo < ld_hi && ld_lo < hi {
                                break;
                            }
                        }
                    }
                    Opcode::Memset if ops.len() >= 3 => {
                        if ptr_map
                            .get(&ValueId::new(ops[0]))
                            .is_some_and(|&(ds, _)| ds == slot)
                        {
                            break;
                        }
                    }
                    Opcode::Memmove if ops.len() >= 4 => {
                        if ptr_map
                            .get(&ValueId::new(ops[0]))
                            .is_some_and(|&(ds, _)| ds == slot)
                        {
                            break;
                        }
                    }
                    Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                        if ops.first().copied() == Some(slot.raw()) {
                            break;
                        }
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::VecMaskedStore => break,
                    _ => {}
                }
            }

            let Some((mc_pos, src, delta, mc_align)) = found_mc else {
                continue;
            };

            let src_local_slot = ptr_map.get(&src).map(|&(ss, _)| ss);
            let mut src_clean = true;
            for &id in &bb_insts[(mc_pos + 1)..ld_pos] {
                let inst = func.insts[id.index()];
                let ops = func.inst_raw_operands(&inst);
                if let Some(s_slot) = src_local_slot {
                    match inst.op {
                        Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                            if ops
                                .first()
                                .copied()
                                .and_then(|r| ptr_map.get(&ValueId::new(r)))
                                .is_some_and(|&(ds, _)| ds == s_slot)
                            {
                                src_clean = false;
                                break;
                            }
                        }
                        Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                            if ops.first().copied() == Some(s_slot.raw()) {
                                src_clean = false;
                                break;
                            }
                        }
                        Opcode::InlineAsm
                        | Opcode::InlineAsmBr
                        | Opcode::VecMaskedStore
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                        | Opcode::Fence => {
                            src_clean = false;
                            break;
                        }
                        _ => {}
                    }
                } else {
                    match inst.op {
                        Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
                            if !ops
                                .first()
                                .copied()
                                .is_some_and(|r| ptr_map.contains_key(&ValueId::new(r)))
                            {
                                src_clean = false;
                                break;
                            }
                        }
                        Opcode::Call
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::Invoke
                        | Opcode::InlineAsm
                        | Opcode::InlineAsmBr
                        | Opcode::VecMaskedStore
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                        | Opcode::Fence => {
                            src_clean = false;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            if !src_clean {
                continue;
            }

            let new_align = if delta == 0 {
                mc_align
            } else {
                (delta.isolate_lowest_one() as u32).min(mc_align).max(1)
            };
            rewrites.push((ld_iid, src, delta, new_align));
        }
    }

    if rewrites.is_empty() {
        return false;
    }

    for (ld_iid, src, delta, new_align) in rewrites {
        let new_ptr = if delta == 0 {
            src
        } else {
            let cidx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Int(u128::from(delta)));
            let cid = func.insts.len() as u32;
            let cv = func.alloc_value(cid, TypeId::I64, ValueFlags::CONST);
            func.insert_inst_before(
                ld_iid,
                Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: cidx,
                    ops_len: 0,
                    result: cv,
                },
            );
            let (ps, pl) = func.push_operands(&[src.raw(), cv.raw()]);
            let pid = func.insts.len() as u32;
            let pv = func.alloc_value(pid, TypeId::PTR, ValueFlags::NONE);
            func.insert_inst_before(
                ld_iid,
                Inst {
                    op: Opcode::PtrOffset,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: ps,
                    ops_len: pl,
                    result: pv,
                },
            );
            pv
        };
        let base_idx = func.insts[ld_iid.index()].ops_start as usize;
        func.operand_pool[base_idx] = new_ptr.raw();
        func.operand_pool[base_idx + 1] = new_align;
        func.clear_inst_alias_scope(ld_iid);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{BlockId, CallingConv, ModuleBuilder, TargetSpec, TypeId};

    #[test]
    fn nested_word_repack_requires_full_unchanged_source() {
        for (mask, right, mixed, flags, expected) in [
            (0xffff, 8, false, InstFlags::NONE, true),
            (0xfffe, 8, false, InstFlags::NONE, false),
            (0xffff, 7, false, InstFlags::NONE, false),
            (0xffff, 8, true, InstFlags::NONE, false),
            (0xffff, 8, false, InstFlags::EXACT, false),
        ] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut m = ModuleBuilder::new(target);
            let t = TypeId::I32;
            let id = m.declare_function("repack", vec![t, t], vec![t], CallingConv::Rust);
            let mut f = m.build_function(id);
            let bb = f.create_block();
            f.switch_to_block(bb);
            let x = f.param(0);
            let y = if mixed { f.param(1) } else { x };
            let byte = f.const_int(t, 255);
            let half = f.const_int(t, mask);
            let n = f.const_int(t, right);
            let eight = f.const_int(t, 8);
            let hi = f.const_int(t, 0xff00_0000);
            let low = f.binop(Opcode::And, InstFlags::NONE, x, byte);
            let mid = f.binop(Opcode::LShr, flags, x, n);
            let mid = f.binop(Opcode::And, InstFlags::NONE, mid, half);
            let mid = f.binop(Opcode::Shl, InstFlags::NONE, mid, eight);
            let high = f.binop(Opcode::And, InstFlags::NONE, y, hi);
            let a = f.binop(Opcode::Or, InstFlags::NONE, low, high);
            let out = f.binop(Opcode::Or, InstFlags::NONE, a, mid);
            f.ret(&[out]);
            f.finish();
            let module = m.finish();
            wz_ir::verify_module(&module).unwrap();
            let func = module.defined_func(id).unwrap();
            assert_eq!(source_and_mask(func, 32, a, mid), expected.then_some((x, 0xffff_ffff)));
            if expected {
                let mut opt = func.clone();
                super::super::tests::run_ic_and_dce(&mut opt, target);
                assert!(
                    opt.block_insts(BlockId::new(0))
                        .all(|i| opt.insts[i.index()].op != Opcode::Or)
                );
            }
        }
    }

    #[test]
    fn repacked_call_result_keeps_only_the_low_three_bytes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let t = TypeId::I32;
        let next = mb.declare_extern("next", wz_ir::Signature::new(vec![], vec![t], CallingConv::Rust));
        let id = mb.declare_function("unpack", vec![], vec![t], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let x = b.call(next, &[], t, None, None).unwrap();
        let shift = b.const_int(t, 16);
        let byte = b.const_int(t, 255);
        let half = b.const_int(t, 65535);
        let top = b.binop(Opcode::LShr, InstFlags::NONE, x, shift);
        let top = b.binop(Opcode::And, InstFlags::NONE, top, byte);
        let top = b.binop(Opcode::Shl, InstFlags::NONE, top, shift);
        let mut result = x;
        for _ in 0..2 {
            let low = b.binop(Opcode::And, InstFlags::NONE, result, half);
            result = b.binop(Opcode::Or, InstFlags::NONE, low, top);
        }
        b.ret(&[result]);
        b.finish();
        let mut m = mb.finish();
        let f = m.defined_func_mut(id).unwrap();
        super::super::tests::run_ic_and_dce(f, target);
        let live: Vec<_> = f.block_insts(bb).map(|i| &f.insts[i.index()]).collect();
        assert_eq!(live.iter().filter(|i| i.op == Opcode::Call).count(), 1);
        let ret = f.inst_raw_operands(live.last().unwrap());
        let mask = defining_inst(f, ValueId::new(ret[0])).unwrap();
        assert_eq!(mask.op, Opcode::And);
        let ops = f.inst_raw_operands(&mask);
        assert_eq!(ops[0], x.raw());
        assert_eq!(const_int_of(f, ValueId::new(ops[1])).unwrap().0, 0xff_ffff);
        wz_ir::verify_module(&m).unwrap();
    }

    #[test]
    fn staged_aggregate_reads_stop_at_a_write_or_lifetime_end() {
        for barrier in ["none", "store", "end"] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let id = mb.declare_function("stage", vec![], vec![TypeId::I64], CallingConv::Rust);
            let mut b = mb.build_function(id);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let src = b.create_slot(144, 8);
            let tmp = b.create_slot(144, 8);
            b.lifetime_start(src);
            let sp = b.addr_of_slot(src);
            let tp = b.addr_of_slot(tmp);
            let n = b.const_int(TypeId::I64, 128);
            let off = b.const_int(TypeId::I64, 16);
            let from = b.ptr_offset(sp, off);
            let to = b.ptr_offset(tp, off);
            b.store(from, n, 8);
            b.memcpy(to, from, n, 8, false);
            if barrier == "store" {
                b.store(from, off, 8);
            } else if barrier == "end" {
                b.lifetime_end(src);
            }
            let result = b.load(to, TypeId::I64, 8);
            b.ret(&[result]);
            b.finish();
            let mut m = mb.finish();
            let f = m.defined_func_mut(id).unwrap();
            let changed = fold_small_slot_memcpy_loads(f);
            assert_eq!(changed, barrier == "none", "{barrier}");
            let load = &f.insts[f.values[result.index()].def as usize];
            assert_eq!(f.inst_raw_operands(load)[0], if changed { from } else { to }.raw());
            wz_ir::verify_module(&m).unwrap();
        }
    }

    #[test]
    fn folds_instcombine_mul_len_memcpy_and_load_into_direct_unaligned_load() {
        use crate::fuzz::diff_check_module;
        use crate::passes::{DseAdcePass, InstCombinePass};
        use crate::pipeline::{OptPipeline, OptPipelineConfig};
        use wz_ir::{InterpConfig, InterpValue};
        use wz_target::OptLevel;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "u8to64_le_4",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let buf = b.param(0);
            let s = b.create_slot(4, 4);
            b.lifetime_start(s);
            let sp = b.addr_of_slot(s);
            let c4 = b.const_int(TypeId::I64, 4);
            let c1 = b.const_int(TypeId::I64, 1);
            let len = b.binop(Opcode::Mul, InstFlags::NONE, c4, c1);
            b.memcpy(sp, buf, len, 1, false);
            let v32 = b.load(sp, TypeId::I32, 4);
            b.lifetime_end(s);
            let z64 = b.cast(Opcode::ZExt, v32, TypeId::I64);
            b.ret(&[z64]);
            b.finish();
        }
        let drv = mb.declare_function(
            "drv_u8to64_ic",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(drv);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let arr = b.create_slot(8, 8);
            let ap = b.addr_of_slot(arr);
            let pat = b.param(0);
            b.store(ap, pat, 8);
            let off1 = b.const_int(TypeId::I64, 1);
            let p1 = b.ptr_offset(ap, off1);
            let res = b.call(fid, &[p1], TypeId::I64, None, None).unwrap();
            b.ret(&[res]);
            b.finish();
        }

        let before = mb.finish();
        wz_ir::verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let mc_count = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(
            mc_count,
            0,
            "expected InstCombine + DSE to eliminate small stack-slot memcpy; IR:\n{}",
            wz_ir::print_module(&after)
        );
        diff_check_module(
            &before,
            &after,
            drv,
            &[InterpValue::i64(0x8877_6655_4433_2211u64 as i64)],
            InterpConfig::default(),
        )
        .unwrap();
    }
}
