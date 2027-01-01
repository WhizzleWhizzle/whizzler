//! Cross-block backward 64-byte live-mask Dead Store Elimination (DSE) for
//! non-escaping `NO_ALIAS` parameters (e.g. Rust `sret` return slots) and small
//! (`<= 64B`) `NoEscape` stack slots.
//!
//! Eliminates loop-carried dead stores such as `aho-corasick` Teddy's repeated
//! `*sret = Option::None` writes on every non-matching loop latch when every
//! downstream path (both match verification and loop exit) overwrites those bytes
//! before any read or return.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, InstFlags, InstId, Module, Opcode, SlotId, ValueId,
};

use crate::analysis::alias::{
    BaseObj, EscapeAndOrigins, PtrDecomp, compute_noalias_param_safe, decompose_ptr,
};
use crate::analysis::{CfgInfo, EscapeKind, FnEffectSummary};
use crate::passes::util::{batch_unlink_insts_clean, const_int_of, for_each_inst_value_use};

const MAX_BLOCKS: usize = 1024;
const MAX_OBJS: usize = 32;
const MAX_ITERS: usize = 16;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ObjKind {
    Slot(SlotId),
    Param(u32),
}

#[derive(Copy, Clone)]
struct TrackedObj {
    kind: ObjKind,
    full_mask: u64,
}

#[inline]
fn byte_mask(off: u64, len: u64) -> Option<u64> {
    if len == 0 || off.checked_add(len)? > 64 {
        return None;
    }
    let bits = if len == 64 { u64::MAX } else { (1u64 << len) - 1 };
    Some(bits << off)
}

#[inline]
fn const_u64(func: &Function, raw: u32) -> Option<u64> {
    const_int_of(func, ValueId::new(raw)).and_then(|(c, _)| u64::try_from(c).ok())
}

/// Runs cross-block backward `u64` live-byte DSE on `func`. Returns `true` if any
/// dead `Store` or `Memset` instruction was removed.
pub(super) fn run(
    func: &mut Function,
    module: Option<&Module>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    origins: &EscapeAndOrigins,
    ptr_bytes: u32,
) -> bool {
    let nb = func.blocks.len();
    if !(2..=MAX_BLOCKS).contains(&nb) {
        return false;
    }

    // 1. Collect candidate tracked objects (<= 64B `NoEscape` slots + `param_safe` params).
    let param_safe = compute_noalias_param_safe(func, effects);
    let mut objs: Vec<TrackedObj> = Vec::new();
    let mut slot_to_obj: Vec<u8> = vec![u8::MAX; func.slots.len()];
    let mut param_to_obj: Vec<u8> = vec![u8::MAX; func.params.len()];

    for (p_idx, &is_safe) in param_safe.iter().enumerate() {
        if is_safe && objs.len() < MAX_OBJS {
            param_to_obj[p_idx] = objs.len() as u8;
            objs.push(TrackedObj {
                kind: ObjKind::Param(p_idx as u32),
                full_mask: u64::MAX,
            });
        }
    }
    for (s_idx, slot) in func.slots.iter().enumerate() {
        if objs.len() >= MAX_OBJS {
            break;
        }
        if origins.escapes.get(s_idx).copied() == Some(EscapeKind::NoEscape)
            && slot.size > 0
            && slot.size <= 64
            && let Some(fm) = byte_mask(0, slot.size as u64)
        {
            slot_to_obj[s_idx] = objs.len() as u8;
            objs.push(TrackedObj {
                kind: ObjKind::Slot(SlotId::from_usize(s_idx)),
                full_mask: fm,
            });
        }
    }
    if objs.is_empty() {
        return false;
    }

    // 2. Compute over-approximate tracked-param bitmask per ValueId (`O(V + E)`).
    let has_tracked_param = objs.iter().any(|o| matches!(o.kind, ObjKind::Param(_)));
    let mut val_param_mask: Vec<u32> = if has_tracked_param {
        vec![0u32; func.values.len()]
    } else {
        Vec::new()
    };
    if has_tracked_param {
        for (p_idx, &vid) in func.params.iter().enumerate() {
            let oi = param_to_obj[p_idx];
            if oi != u8::MAX && vid.is_valid() {
                val_param_mask[vid.index()] = 1u32 << oi;
            }
        }
        for _ in 0..8 {
            let mut changed = false;
            for bi in 0..nb {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = &func.insts[iid.index()];
                    if inst.result.is_invalid() {
                        continue;
                    }
                    let ops = func.inst_raw_operands(inst);
                    let m = match inst.op {
                        Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                            let s = ValueId::new(ops[0]);
                            val_param_mask.get(s.index()).copied().unwrap_or(0)
                        }
                        Opcode::Select if ops.len() >= 3 => {
                            let a = ValueId::new(ops[1]);
                            let b = ValueId::new(ops[2]);
                            val_param_mask.get(a.index()).copied().unwrap_or(0)
                                | val_param_mask.get(b.index()).copied().unwrap_or(0)
                        }
                        Opcode::Phi => {
                            let mut acc = 0u32;
                            let mut k = 1usize;
                            while k < ops.len() {
                                let v = ValueId::new(ops[k]);
                                acc |= val_param_mask.get(v.index()).copied().unwrap_or(0);
                                k += 2;
                            }
                            acc
                        }
                        _ => 0,
                    };
                    if m != 0 {
                        let dst = &mut val_param_mask[inst.result.index()];
                        let next = *dst | m;
                        if next != *dst {
                            *dst = next;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    // Helper: over-approximate tracked-object bitmask for any pointer ValueId.
    let obj_mask_of_val = |v: ValueId| -> u32 {
        if v.is_invalid() {
            return 0;
        }
        let mut mask = if has_tracked_param {
            val_param_mask.get(v.index()).copied().unwrap_or(0)
        } else {
            0
        };
        if !origins.val_slots.is_empty(v.index()) {
            origins.val_slots.for_each_slot(v.index(), |slot| {
                if let Some(&oi) = slot_to_obj.get(slot.index())
                    && oi != u8::MAX
                {
                    mask |= 1u32 << oi;
                }
            });
        }
        mask
    };

    // Quick reject: must have at least one non-volatile Store/Memset targeting a tracked object.
    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
    let mut has_candidate_write = false;
    for bi in 0..nb {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            if matches!(inst.op, Opcode::Store | Opcode::Memset)
                && !inst.flags.contains(InstFlags::VOLATILE)
                && let Some(&ptr_raw) = func.inst_raw_operands(inst).first()
                && obj_mask_of_val(ValueId::new(ptr_raw)) != 0
            {
                has_candidate_write = true;
                break;
            }
        }
        if has_candidate_write {
            break;
        }
    }
    if !has_candidate_write {
        return false;
    }

    // Exact tracked object + byte offset resolution: succeeds ONLY when the pointer decomposes
    // to a single tracked base object with zero variable terms AND its provenance bitmask
    // contains no other tracked object (guarding against Phi/Select aliasing).
    let mut exact_obj_off = |func: &Function, ptr: ValueId| -> Option<(usize, u64)> {
        if ptr.is_invalid() {
            return None;
        }
        let d = decomp_cache
            .entry(ptr)
            .or_insert_with(|| decompose_ptr(func, module, ptr));
        let (base, off) = d.exact_const_offset()?;
        let oi = match base {
            BaseObj::Slot(s) => *slot_to_obj.get(s.index())?,
            BaseObj::Param(p) => *param_to_obj.get(p as usize)?,
            _ => return None,
        };
        if oi == u8::MAX {
            return None;
        }
        let expected_bit = 1u32 << oi;
        if obj_mask_of_val(ptr) != expected_bit {
            return None;
        }
        Some((oi as usize, off))
    };

    // Build CFG for successor join and postorder iteration (fast backward convergence).
    let cfg = CfgInfo::compute(func);
    let n_objs = objs.len();
    let mut live_in: Vec<[u64; MAX_OBJS]> = vec![[0u64; MAX_OBJS]; nb];
    let mut live_out: Vec<[u64; MAX_OBJS]> = vec![[0u64; MAX_OBJS]; nb];

    let sret_idx = func.sig.sret_index();
    let (ret_live_init, unwind_live_init) = {
        let mut ret_init = [0u64; MAX_OBJS];
        let mut unwind_init = [0u64; MAX_OBJS];
        for (oi, o) in objs.iter().enumerate() {
            if let ObjKind::Param(p) = o.kind {
                ret_init[oi] = o.full_mask;
                // A Rust/C `sret` indirect return slot is never observed by the caller on unwind.
                if Some(p as usize) != sret_idx {
                    unwind_init[oi] = o.full_mask;
                }
            }
        }
        (ret_init, unwind_init)
    };

    let mark_all_live = |live: &mut [u64; MAX_OBJS], mut obj_bits: u32| {
        while obj_bits != 0 {
            let oi = obj_bits.trailing_zeros() as usize;
            live[oi] = objs[oi].full_mask;
            obj_bits &= obj_bits - 1;
        }
    };

    let call_is_nounwind = |func: &Function, inst: &wz_ir::Inst| -> bool {
        if inst.op != Opcode::Call {
            return false;
        }
        func.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
            matches!(cd.target, CallTarget::Direct(cid)
                if effects.and_then(|m| m.get(&cid)).is_some_and(|s| s.nounwind))
        })
    };

    // Backward transfer function for one block. When `delete_out` is `Some`, records dead
    // non-volatile `Store`/`Memset` instructions instead of only updating liveness.
    let mut transfer_block = |func: &Function,
                              bb: BlockId,
                              mut live: [u64; MAX_OBJS],
                              mut delete_out: Option<&mut Vec<InstId>>|
     -> [u64; MAX_OBJS] {
        let mut cur = func.blocks[bb.index()].last_inst;
        while cur.is_valid() {
            let inst = func.insts[cur.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Store => {
                    if let Some(&ptr_raw) = ops.first() {
                        let ptr = ValueId::new(ptr_raw);
                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && let Some(&val_raw) = ops.get(1)
                            && let Some(ty) = func.value_type(ValueId::new(val_raw))
                            && let Some(sz) = ty.byte_size(ptr_bytes)
                            && let Some((oi, off)) = exact_obj_off(func, ptr)
                            && let Some(mask) = byte_mask(off, u64::from(sz))
                        {
                            if (live[oi] & mask) == 0 {
                                if let Some(ref mut del) = delete_out {
                                    del.push(cur);
                                }
                            } else {
                                live[oi] &= !mask;
                            }
                        }
                    }
                }
                Opcode::Memset => {
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && ops.len() >= 3
                        && let Some(len) = const_u64(func, ops[2])
                        && let Some((oi, off)) = exact_obj_off(func, ValueId::new(ops[0]))
                        && let Some(mask) = byte_mask(off, len)
                    {
                        if (live[oi] & mask) == 0 {
                            if let Some(ref mut del) = delete_out {
                                del.push(cur);
                            }
                        } else {
                            live[oi] &= !mask;
                        }
                    }
                }
                Opcode::Load => {
                    if let Some(&ptr_raw) = ops.first() {
                        let ptr = ValueId::new(ptr_raw);
                        let bits = obj_mask_of_val(ptr);
                        if bits != 0 {
                            if let Some(ty) = func.value_type(inst.result)
                                && let Some(sz) = ty.byte_size(ptr_bytes)
                                && let Some((oi, off)) = exact_obj_off(func, ptr)
                                && let Some(mask) = byte_mask(off, u64::from(sz))
                            {
                                live[oi] |= mask;
                            } else {
                                mark_all_live(&mut live, bits);
                            }
                        }
                    }
                }
                Opcode::Memcpy | Opcode::Memmove => {
                    if ops.len() >= 3 {
                        let dst = ValueId::new(ops[0]);
                        let src = ValueId::new(ops[1]);
                        let len_opt = const_u64(func, ops[2]);
                        // Walking backwards: kill exact overwritten `dst` bytes first, then
                        // mark read `src` bytes live (sound even for overlapping `Memmove`).
                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && let Some(len) = len_opt
                            && let Some((oi, off)) = exact_obj_off(func, dst)
                            && let Some(mask) = byte_mask(off, len)
                        {
                            live[oi] &= !mask;
                        }
                        let src_bits = obj_mask_of_val(src);
                        if src_bits != 0 {
                            if let Some(len) = len_opt
                                && let Some((oi, off)) = exact_obj_off(func, src)
                                && let Some(mask) = byte_mask(off, len)
                            {
                                live[oi] |= mask;
                            } else {
                                mark_all_live(&mut live, src_bits);
                            }
                        }
                    }
                }
                Opcode::Call
                | Opcode::Invoke
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr => {
                    let mut arg_bits = 0u32;
                    for_each_inst_value_use(func, &inst, |u| {
                        arg_bits |= obj_mask_of_val(u);
                    });
                    mark_all_live(&mut live, arg_bits);
                    if has_tracked_param {
                        if inst.op == Opcode::TailCall {
                            for oi in 0..n_objs {
                                live[oi] |= ret_live_init[oi];
                            }
                        } else if !call_is_nounwind(func, &inst) {
                            for oi in 0..n_objs {
                                live[oi] |= unwind_live_init[oi];
                            }
                        }
                    }
                }
                Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    if let Some(&ptr_raw) = ops.first() {
                        mark_all_live(&mut live, obj_mask_of_val(ValueId::new(ptr_raw)));
                    }
                }
                Opcode::LifetimeEnd => {
                    if let Some(&s_raw) = ops.first()
                        && let Some(&oi) = slot_to_obj.get(s_raw as usize)
                        && oi != u8::MAX
                    {
                        live[oi as usize] = 0;
                    }
                }
                _ => {}
            }
            cur = func.inst_links[cur.index()].prev;
        }
        live
    };

    // 3. Backward fixed-point iteration in postorder (reverse of RPO).
    let mut order: Vec<BlockId> = cfg.rpo.iter().copied().rev().collect();
    // Ensure any unreachable blocks are ignored; reachable blocks are in `cfg.rpo`.
    if order.is_empty() {
        order.push(BlockId::new(0));
    }

    let mut converged = false;
    for _ in 0..MAX_ITERS {
        let mut changed = false;
        for &bb in &order {
            let bi = bb.index();
            let succs = cfg.succs(bb);
            let mut out = [0u64; MAX_OBJS];
            if succs.is_empty() {
                let last = func.blocks[bi].last_inst;
                let term_op = last.is_valid().then(|| func.insts[last.index()].op);
                if has_tracked_param {
                    match term_op {
                        Some(Opcode::Unreachable | Opcode::Trap) => {}
                        Some(Opcode::Return) => out = ret_live_init,
                        _ => out = unwind_live_init,
                    }
                }
            } else {
                for &s in succs {
                    let si = s.index();
                    for oi in 0..n_objs {
                        out[oi] |= live_in[si][oi];
                    }
                }
            }
            live_out[bi] = out;
            let new_in = transfer_block(func, bb, out, None);
            if new_in[..n_objs] != live_in[bi][..n_objs] {
                live_in[bi] = new_in;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return false;
    }

    // 4. Final pass: collect and unlink dead stores.
    let mut to_delete: Vec<InstId> = Vec::new();
    for &bb in &order {
        let out = live_out[bb.index()];
        let _ = transfer_block(func, bb, out, Some(&mut to_delete));
    }
    if to_delete.is_empty() {
        return false;
    }
    batch_unlink_insts_clean(func, &to_delete);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::dce_dse::DseAdcePass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        TargetSpec, TypeId, ValueFlags, verify_module,
    };
    use wz_target::OptLevel;

    fn run_pass(m: &mut Module, fid: FuncId) {
        verify_module(m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, m.target);
        let mut cache = FunctionAnalysisCache::new();
        let f = m.defined_func_mut(fid).unwrap();
        DseAdcePass.run(f, None, &cfg, &mut cache).unwrap();
        verify_module(m).unwrap();
    }

    #[test]
    fn eliminates_dead_loop_latch_sret_store_when_all_exits_overwrite() {
        // Models Teddy's hot loop: latch writes `*sret = 0` on every miss, while both
        // the hit block (before reading `*sret`) and the loop exit overwrite `*sret`.
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "teddy_sret_loop",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let (latch, exit) = {
            let mut fb = mb.build_function(fid);
            let sret = fb.param(0);
            let n = fb.param(1);
            fb.add_value_flags(sret, ValueFlags::NO_ALIAS);
            let [entry, hdr, hit, latch, exit] = [(); 5].map(|_| fb.create_block());

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let seven = fb.const_int(TypeId::I64, 7);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let done = fb.icmp(ICmpPred::Uge, i, n);
            let check = fb.create_block();
            fb.branch(done, exit, check);

            fb.switch_to_block(check);
            let is_hit = fb.icmp(ICmpPred::Eq, i, seven);
            fb.branch(is_hit, hit, latch);

            fb.switch_to_block(hit);
            // Overwrite `*sret` before reading it and returning.
            fb.store(sret, i, 8);
            let check_back = fb.load(sret, TypeId::I64, 8);
            let res = fb.add(check_back, one);
            fb.store(sret, res, 8);
            fb.ret(&[]);

            fb.switch_to_block(latch);
            // Dead loop-carried None store!
            fb.store(sret, z, 8);
            let i1 = fb.add(i, one);
            fb.add_phi_incoming(i_phi, latch, i1);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.store(sret, z, 8);
            fb.ret(&[]);
            fb.finish();
            (latch, exit)
        };

        let before = mb.finish();
        let mut after = before.clone();
        run_pass(&mut after, fid);

        let f = after.defined_func(fid).unwrap();
        let latch_stores = f
            .block_insts(latch)
            .filter(|id| f.insts[id.index()].op == Opcode::Store)
            .count();
        let exit_stores = f
            .block_insts(exit)
            .filter(|id| f.insts[id.index()].op == Opcode::Store)
            .count();
        assert_eq!(latch_stores, 0, "dead loop-latch sret store must be eliminated");
        assert_eq!(exit_stores, 1, "live exit sret store must be preserved");

        // Interpreter bit-exact parity for both miss (`n=5`) and hit (`n=10`).
        for n in [0i64, 5, 10] {
            let mut vm_b = Interpreter::new(&before, InterpConfig::default());
            let pb = vm_b.memory_mut().alloc_external(&[0xAAu8; 8], 8, true);
            assert!(matches!(
                vm_b.run(fid, &[InterpValue::Ptr(pb), InterpValue::i64(n)]).unwrap().status,
                InterpStatus::Returned(_)
            ));
            let mut vm_a = Interpreter::new(&after, InterpConfig::default());
            let pa = vm_a.memory_mut().alloc_external(&[0xAAu8; 8], 8, true);
            assert!(matches!(
                vm_a.run(fid, &[InterpValue::Ptr(pa), InterpValue::i64(n)]).unwrap().status,
                InterpStatus::Returned(_)
            ));
            assert_eq!(
                vm_a.memory().read_alloc_bytes(pa.alloc.unwrap()).unwrap(),
                vm_b.memory().read_alloc_bytes(pb.alloc.unwrap()).unwrap()
            );
        }
    }

    #[test]
    fn preserves_sret_store_when_one_exit_returns_without_overwriting() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "live_sret",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let bb_store = {
            let mut fb = mb.build_function(fid);
            let sret = fb.param(0);
            let cond = fb.param(1);
            fb.add_value_flags(sret, ValueFlags::NO_ALIAS);
            let [bb_store, bb_ovw, bb_ret] = [(); 3].map(|_| fb.create_block());

            fb.switch_to_block(bb_store);
            let c1 = fb.const_int(TypeId::I64, 1);
            let z = fb.const_int(TypeId::I64, 0);
            fb.store(sret, c1, 8);
            let take_ovw = fb.icmp(ICmpPred::Ne, cond, z);
            fb.branch(take_ovw, bb_ovw, bb_ret);

            fb.switch_to_block(bb_ovw);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.store(sret, c2, 8);
            fb.jump(bb_ret);

            fb.switch_to_block(bb_ret);
            fb.ret(&[]);
            fb.finish();
            bb_store
        };

        let mut after = mb.finish();
        run_pass(&mut after, fid);
        let f = after.defined_func(fid).unwrap();
        let stores = f
            .block_insts(bb_store)
            .filter(|id| f.insts[id.index()].op == Opcode::Store)
            .count();
        assert_eq!(stores, 1, "store live on false branch must NOT be deleted");
    }

    #[test]
    fn sret_ignores_cold_unwind_call_while_non_sret_noalias_param_preserves_store() {
        use wz_ir::{ParamAttrs, Signature};
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let panic_fn = mb.declare_extern(
            "cold_panic",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let mut sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        sig.param_attrs = vec![ParamAttrs::SRET, ParamAttrs::default(), ParamAttrs::default()];
        let fid = mb.declare_function_sig("sret_vs_mut_with_panic", sig);
        let bb_entry = {
            let mut fb = mb.build_function(fid);
            let sret = fb.param(0);
            let out_mut = fb.param(1);
            let flag = fb.param(2);
            fb.add_value_flags(sret, ValueFlags::NO_ALIAS);
            fb.add_value_flags(out_mut, ValueFlags::NO_ALIAS);
            let [bb_entry, bb_panic, bb_ret] = [(); 3].map(|_| fb.create_block());

            fb.switch_to_block(bb_entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let z = fb.const_int(TypeId::I64, 0);
            fb.store(sret, c1, 8);
            fb.store(out_mut, c1, 8);
            let do_panic = fb.icmp(ICmpPred::Eq, flag, z);
            fb.branch(do_panic, bb_panic, bb_ret);

            fb.switch_to_block(bb_panic);
            fb.call(panic_fn, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(bb_ret);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.store(sret, c2, 8);
            fb.store(out_mut, c2, 8);
            fb.ret(&[]);
            fb.finish();
            bb_entry
        };

        let mut after = mb.finish();
        run_pass(&mut after, fid);
        let f = after.defined_func(fid).unwrap();
        let entry_store_ptrs: Vec<ValueId> = f
            .block_insts(bb_entry)
            .filter_map(|id| {
                let inst = &f.insts[id.index()];
                (inst.op == Opcode::Store).then(|| ValueId::new(f.inst_raw_operands(inst)[0]))
            })
            .collect();
        assert_eq!(
            entry_store_ptrs,
            vec![f.params[1]],
            "sret store must be killed across cold unwind call, while non-sret &mut store must survive"
        );
    }
}
