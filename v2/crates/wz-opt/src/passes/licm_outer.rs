//! Profitability and field-address handling for LICM in larger loops.

use std::borrow::Cow;

use super::*;
use crate::analysis::alias::{compute_noalias_param_safe_in_blocks, param_is_noalias, ptr_base_readonly_noalias_param};

/// Computes loop-scoped `NO_ALIAS` parameter safety over the predecessor-closed block set
/// reaching `lp`. Excludes post-loop exits and EH `CleanupPad`s that only drop/read saved
/// Win64 SEH slots outside the loop, borrowing `fn_param_safe` at zero cost when every
/// `NO_ALIAS` pointer parameter is already function-wide safe.
pub(super) fn param_safe_for_loop<'a>(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    fn_param_safe: &'a [bool],
) -> Cow<'a, [bool]> {
    let has_unsafe_noalias = func.params.iter().enumerate().any(|(i, &vid)| {
        vid.is_valid()
            && func.value_type(vid) == Some(TypeId::PTR)
            && param_is_noalias(func, i as u32)
            && !fn_param_safe.get(i).copied().unwrap_or(false)
    });
    if !has_unsafe_noalias {
        return Cow::Borrowed(fn_param_safe);
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut reaching: Vec<BlockId> = Vec::with_capacity(lp.blocks.len().saturating_add(8));
    for &bb in &lp.blocks {
        if bb.index() < visited.len() && !visited[bb.index()] {
            visited[bb.index()] = true;
            reaching.push(bb);
        }
    }
    let mut cursor = 0usize;
    while cursor < reaching.len() {
        let bb = reaching[cursor];
        cursor += 1;
        for &pred in cfg_info.preds(bb) {
            if pred.index() < visited.len() && !visited[pred.index()] {
                visited[pred.index()] = true;
                reaching.push(pred);
            }
        }
    }
    if reaching.len() >= func.blocks.len() {
        return Cow::Borrowed(fn_param_safe);
    }
    Cow::Owned(compute_noalias_param_safe_in_blocks(func, &reaching, effects))
}

/// Profitability only. The caller still proves dereferenceability at the
/// original entry edge and checks for loop clobbers before moving the load.
pub(in crate::passes) fn allow_large_loop_load(
    func: &Function,
    inst: &Inst,
    used: usize,
    ptr_bytes: u32,
) -> bool {
    if used >= 12 || inst.flags.contains(InstFlags::VOLATILE) {
        return false;
    }
    let Some(ty) = func.value_type(inst.result) else {
        return false;
    };
    if ty.is_vec() {
        return used < 8;
    }
    !ty.is_pair()
        && !ty.is_token()
        && matches!(ty.byte_size(ptr_bytes), Some(1 | 2 | 4 | 8))
        && func.inst_raw_operands(inst).first().is_some_and(|&p| {
            ptr_base_readonly_noalias_param(func, ValueId::new(p)).is_some()
        })
}

/// Called only when an ordinary hoist or a field promotion has committed.
pub(super) fn ensure_preheader(
    func: &mut Function,
    header: BlockId,
    active: &mut Option<(BlockId, InstId)>,
    branch: Option<(BlockId, InstId)>,
    cfg_changed: &mut bool,
) -> (BlockId, InstId) {
    *active.get_or_insert_with(|| {
        let (pred, term) = branch.expect("missing LICM entry edge");
        let ph = materialize_split_preheader(func, pred, term, header);
        *cfg_changed = true;
        (ph, func.blocks[ph.index()].last_inst)
    })
}

fn pure_offset(func: &Function, inst: &Inst) -> bool {
    inst.op == Opcode::PtrOffset
        && func.value_type(inst.result) == Some(TypeId::PTR)
        && func.inst_raw_operands(inst).len() == 2
        && !inst.flags.contains(InstFlags::VOLATILE)
        && classify_inst_effect(func, inst, None) == EffectKind::Pure
}

/// Cache the offsets with a non-address use, including uses outside the
/// loop. Follow offset chains backwards so a child cannot hide an escape.
/// Build this lazily at most once per CFG round, never once per field.
#[derive(Default)]
pub(super) struct OffsetUses {
    escaping: Option<FxHashSet<ValueId>>,
}

impl OffsetUses {
    fn collect(func: &Function) -> FxHashSet<ValueId> {
        let mut bad = FxHashSet::default();
        let mut mark = |mut v: ValueId| {
            while let Some(def) = def_inst_of(func, v) {
                let src = &func.insts[def.index()];
                if src.op != Opcode::PtrOffset || !bad.insert(v) {
                    break;
                }
                let Some(&base) = func.inst_raw_operands(src).first() else {
                    break;
                };
                v = ValueId::new(base);
            }
        };
        for b in 0..func.blocks.len() {
            for id in func.block_insts(BlockId::from_usize(b)) {
                let inst = &func.insts[id.index()];
                // The field validator checks the memory addresses with
                // matching_ptrs or alias_at. Inspect all other value operands.
                let non_address = match inst.op {
                    Opcode::Load => continue,
                    Opcode::Store => 1..2,
                    Opcode::Memset => 1..3,
                    Opcode::Memcpy | Opcode::Memmove => 2..3,
                    Opcode::PtrOffset if pure_offset(func, inst) => 1..2,
                    _ => {
                        crate::passes::util::for_each_inst_value_use(func, inst, &mut mark);
                        continue;
                    }
                };
                if let Some(words) = func.inst_raw_operands(inst).get(non_address) {
                    for &w in words {
                        mark(ValueId::new(w));
                    }
                }
            }
        }
        bad
    }

    fn escapes(&mut self, func: &Function, ptr: ValueId) -> bool {
        self.escaping
            .get_or_insert_with(|| Self::collect(func))
            .contains(&ptr)
    }

    pub(super) fn allowed(
        &mut self,
        func: &Function,
        inst: &Inst,
        fields: &FxHashSet<ValueId>,
    ) -> bool {
        let [base, delta] = *func.inst_raw_operands(inst) else {
            return false;
        };
        !fields.contains(&ValueId::new(delta))
            && (!fields.contains(&ValueId::new(base))
                || (pure_offset(func, inst) && !self.escapes(func, inst.result)))
    }

    // The ordinary hoist sweep can already have moved the derivation
    // while leaving a capturing use (such as a store of the pointer) behind.
    pub(super) fn preheader_safe(
        &mut self,
        func: &Function,
        active: Option<(BlockId, InstId)>,
        fields: &FxHashSet<ValueId>,
    ) -> bool {
        active.is_none_or(|(ph, _)| {
            func.block_insts(ph).all(|id| {
                let inst = &func.insts[id.index()];
                inst.op != Opcode::PtrOffset || self.allowed(func, inst, fields)
            })
        })
    }

    /// Choose a real SSA definition for alias/deref analysis without editing IR.
    pub(super) fn representative(
        &mut self,
        func: &Function,
        blocks: &FxHashSet<BlockId>,
        fields: &FxHashSet<ValueId>,
    ) -> Option<ValueId> {
        fields.iter().copied().find(|&p| {
            let Some(id) = def_inst_of(func, p) else {
                return false;
            };
            let inst = &func.insts[id.index()];
            if !pure_offset(func, inst) {
                return false;
            }
            let ops = func.inst_raw_operands(inst);
            let delta = ValueId::new(ops[1]);
            is_ptr_loop_invariant(func, ValueId::new(ops[0]), blocks)
                && def_inst_of(func, delta).is_some_and(|d| {
                    matches!(func.insts[d.index()].op, Opcode::ConstInt | Opcode::ConstZero)
                })
                && const_int_of(func, delta).is_some()
                && !self.escapes(func, p)
        })
    }
}

/// Move the chosen definition, preserving its identity in matching_ptrs.
/// A loop-local literal must dominate the offset in its new home too.
pub(super) fn materialize_offset(
    func: &mut Function,
    blocks: &FxHashSet<BlockId>,
    ptr: ValueId,
    term: InstId,
) {
    if is_ptr_loop_invariant(func, ptr, blocks) {
        return;
    }
    let id = def_inst_of(func, ptr).expect("validated field offset");
    let delta = ValueId::new(func.inst_raw_operands(&func.insts[id.index()])[1]);
    if !is_ptr_loop_invariant(func, delta, blocks) {
        let literal = def_inst_of(func, delta).expect("validated offset literal");
        move_inst_before(func, literal, term);
    }
    move_inst_before(func, id, term);
}

/// Emits a loop-interior merge `Phi` at the top of `bb` for `incomings` (non-backedge
/// predecessors) and appends self-referential `(p, phi_val)` entries for any inner-loop
/// backedge predecessors `(p, bb)` in `all_backedges`. Because `check_field_promotable`
/// rejects stores and barriers inside descendant loops, the promoted field and its dirty
/// flag are invariant across every inner-loop iteration.
pub(super) fn emit_loop_merge_phi(
    func: &mut Function,
    cur_cfg: &CfgInfo,
    loop_blocks: &FxHashSet<BlockId>,
    all_backedges: &FxHashSet<(BlockId, BlockId)>,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> ValueId {
    let phi_iid = emit_phi_at_top(func, bb, ty, incomings);
    let phi_val = func.insts[phi_iid.index()].result;
    let mut extra: Vec<(BlockId, ValueId)> = Vec::new();
    for &p in cur_cfg.preds(bb) {
        if loop_blocks.contains(&p)
            && all_backedges.contains(&(p, bb))
            && !extra.iter().any(|&(ep, _)| ep == p)
        {
            extra.push((p, phi_val));
        }
    }
    append_phi_incomings(func, phi_iid, &extra);
    phi_val
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        CallingConv, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, TargetSpec,
    };
    use wz_target::OptLevel;

    fn target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    fn optimize(before: &Module, fid: FuncId) -> Module {
        wz_ir::verify_module(before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target());
        LicmPass
            .run(
                after.defined_func_mut(fid).unwrap(),
                Some(before),
                &cfg,
                &mut FunctionAnalysisCache::new(),
            )
            .unwrap();
        wz_ir::verify_module(&after).unwrap();
        after
    }

    fn run(m: &Module, fid: FuncId, data: &[u8], n: i64) -> InterpStatus {
        let mut vm = Interpreter::new(m, InterpConfig::default());
        let p = vm.memory_mut().alloc_external(data, 8, true);
        vm.run(fid, &[InterpValue::Ptr(p), InterpValue::i64(n)])
            .unwrap()
            .status
    }

    fn count(f: &Function, bb: BlockId, op: Opcode) -> usize {
        f.block_insts(bb)
            .filter(|id| f.insts[id.index()].op == op)
            .count()
    }

    #[test]
    fn config_byte_in_large_optional_arm() {
        let both = ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY);
        for (flags, bytes, hoist) in [
            (both, 4, true),
            (both, 3, false),
            (ValueFlags::NO_ALIAS, 4, false),
            (ValueFlags::READ_ONLY, 4, false),
        ] {
            let mut mb = ModuleBuilder::new(target());
            let fid = mb.declare_function(
                "config_byte",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I8],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let config = fb.param(0);
            let n = fb.param(1);
            fb.add_value_flags(config, flags);
            fb.set_param_deref(0, bytes, 1);
            let [ph, hdr, read, latch, exit] = [(); 5].map(|_| fb.create_block());
            let path = [(); 15].map(|_| fb.create_block());

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let init = fb.const_zero(TypeId::I8);
            let off = fb.const_int(TypeId::I64, 3);
            let p = fb.ptr_offset(config, off);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (sum, acc) = fb.phi(TypeId::I8, &[(ph, init)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, path[0], exit);
            for pair in path.windows(2) {
                fb.switch_to_block(pair[0]);
                fb.jump(pair[1]);
            }
            fb.switch_to_block(path[14]);
            let first = fb.icmp(ICmpPred::Eq, i, zero);
            fb.branch(first, latch, read);

            fb.switch_to_block(read);
            let byte = fb.load(p, TypeId::I8, 1);
            let plus = fb.add(acc, byte);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, value) = fb.phi(TypeId::I8, &[(path[14], acc), (read, plus)]);
            let next = fb.add(i, one);
            fb.add_phi_incoming(iv, latch, next);
            fb.add_phi_incoming(sum, latch, value);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();

            let before = mb.finish();
            let after = optimize(&before, fid);
            let f = after.defined_func(fid).unwrap();
            assert_eq!(count(f, ph, Opcode::Load), usize::from(hoist));
            assert_eq!(count(f, read, Opcode::Load), usize::from(!hoist));
            for n in [0, 1, 2, 7] {
                let data = [0, 1, 2, 19];
                let expected = run(&before, fid, &data, n);
                assert!(matches!(&expected, InterpStatus::Returned(_)));
                assert_eq!(run(&after, fid, &data, n), expected);
            }
        }
    }

    enum Cursor {
        Base,
        Offset,
        EscapingEnd,
    }

    fn check_cursor(case: Cursor, cold: bool) {
        let offset = matches!(case, Cursor::Offset);
        let escape = matches!(case, Cursor::EscapingEnd);
        let mut mb = ModuleBuilder::new(target());
        let fid = mb.declare_function(
            "bytes_cursor",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let base = fb.param(0);
        let n = fb.param(1);
        fb.add_value_flags(base, ValueFlags::NO_ALIAS);
        fb.set_param_deref(0, 24, 8);
        let [entry, hdr, step, latch, done] = [(); 5].map(|_| fb.create_block());
        fb.switch_to_block(entry);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let sink = escape.then(|| {
            let slot = fb.create_slot(8, 8);
            fb.addr_of_slot(slot)
        });
        let enter = fb.icmp(ICmpPred::Ne, n, zero);
        fb.branch(enter, hdr, done);

        fb.switch_to_block(hdr);
        let (iv, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        // The base load is guaranteed even when the derived address escapes.
        let initial = (!offset).then(|| fb.load(base, TypeId::I64, 8));
        let more = fb.icmp(ICmpPred::Ult, i, n);
        fb.branch(more, step, done);

        fb.switch_to_block(step);
        let field = if offset {
            let k = fb.const_int(TypeId::I64, 16);
            fb.ptr_offset(base, k)
        } else {
            base
        };
        let pos = initial.unwrap_or_else(|| fb.load(field, TypeId::I64, 8));
        let eight = fb.const_int(TypeId::I64, 8);
        let end_ptr = fb.ptr_offset(base, eight);
        let end = fb.load(end_ptr, TypeId::I64, 8);
        if let Some(slot) = sink {
            fb.store(slot, end_ptr, 8);
        }
        let next = fb.add(pos, one);
        fb.store(field, next, 8);
        fb.jump(latch);

        fb.switch_to_block(latch);
        let inc = fb.add(i, one);
        fb.add_phi_incoming(iv, latch, inc);
        let cont = fb.icmp(ICmpPred::Ult, next, end);
        fb.branch(cont, hdr, done);

        fb.switch_to_block(done);
        let result_ptr = if offset {
            let k = fb.const_int(TypeId::I64, 16);
            fb.ptr_offset(base, k)
        } else {
            base
        };
        let result = fb.load(result_ptr, TypeId::I64, 8);
        fb.ret(&[result]);
        fb.finish();

        // A cold optional arm prevents the generic profitability filter from
        // moving either offset first. A hot arm exercises preheader reuse.
        let mut before = mb.finish();
        before.defined_func_mut(fid).unwrap().blocks[step.index()].cold = cold;
        let after = optimize(&before, fid);
        let f = after.defined_func(fid).unwrap();
        let branch = &f.insts[f.blocks[entry.index()].last_inst.index()];
        assert_eq!(branch.op, Opcode::Branch);
        let edges = f.inst_raw_operands(branch);
        assert_eq!(BlockId::new(edges[2]), done);
        let ph = BlockId::new(edges[1]);
        if escape {
            assert_eq!(count(f, hdr, Opcode::Phi), 1);
            assert_eq!(count(f, hdr, Opcode::Load), 1);
            assert_eq!(count(f, step, Opcode::Store), 2);
            if cold {
                assert_eq!(ph, hdr);
            }
        } else {
            assert_ne!(ph, hdr);
            assert!(preheader_jump_terminator(f, ph, hdr).is_some());
            assert!(count(f, ph, Opcode::Load) >= 1);
            assert!(count(f, hdr, Opcode::Phi) >= 2);
            assert_eq!(count(f, hdr, Opcode::Load), 0);
            assert_eq!(count(f, step, Opcode::Store), 0);
            if cold {
                assert_eq!(count(f, ph, Opcode::PtrOffset), usize::from(offset));
                assert_eq!(count(f, step, Opcode::Load), 1);
                assert_eq!(count(f, step, Opcode::PtrOffset), 1);
            }
        }
        let data = [2i64.to_le_bytes(), 6i64.to_le_bytes(), 3i64.to_le_bytes()].concat();
        for n in [0, 1, 2, 9] {
            let start = if offset { 3 } else { 2 };
            let expected = run(&before, fid, &data, n);
            assert_eq!(
                expected,
                InterpStatus::Returned(vec![InterpValue::i64((start + n).min(6))])
            );
            assert_eq!(run(&after, fid, &data, n), expected);
        }
    }

    #[test]
    fn promote_bytes_cursor_on_branch_entry() {
        check_cursor(Cursor::Base, true);
        check_cursor(Cursor::Offset, true);
        check_cursor(Cursor::Base, false);
    }

    #[test]
    fn stored_end_pointer_blocks_cursor_promotion() {
        check_cursor(Cursor::EscapingEnd, true);
        check_cursor(Cursor::EscapingEnd, false);
    }

    #[test]
    fn outer_loop_field_promotion_preserves_inner_loop_backedge_phi() {
        // Outer loop updates `*ptr` on one branch arm before entering an inner loop header
        // with two outer-loop predecessors and an inner backedge; `LicmPass` must include the
        // inner backedge incoming on any merge Phi inserted at the inner loop header.
        let mut mb = ModuleBuilder::new(target());
        let fid = mb.declare_function(
            "outer_inner_merge",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let ptr = fb.param(0);
        let n = fb.param(1);
        fb.add_value_flags(ptr, ValueFlags::NO_ALIAS);
        fb.set_param_deref(0, 8, 8);

        let [ph, outer_hdr, arm_store, inner_hdr, inner_latch, outer_latch, exit] =
            [(); 7].map(|_| fb.create_block());

        fb.switch_to_block(ph);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let two = fb.const_int(TypeId::I64, 2);
        fb.jump(outer_hdr);

        fb.switch_to_block(outer_hdr);
        let (oi_phi, oi) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
        let outer_more = fb.icmp(ICmpPred::Ult, oi, n);
        fb.branch(outer_more, arm_store, exit);

        // Two paths into `inner_hdr` with different stored values in `*ptr`:
        // `arm_store` writes `cur + 1` on even iterations, or skips store via `outer_hdr`?
        // Split `arm_store` into a check + store block so `inner_hdr` has 2 outer predecessors.
        let [branch_bb, store_bb] = [(); 2].map(|_| fb.create_block());
        fb.switch_to_block(arm_store);
        let cur = fb.load(ptr, TypeId::I64, 8);
        let is_zero = fb.icmp(ICmpPred::Eq, oi, zero);
        fb.branch(is_zero, store_bb, branch_bb);

        fb.switch_to_block(store_bb);
        let next_cur = fb.add(cur, one);
        fb.store(ptr, next_cur, 8);
        fb.jump(inner_hdr);

        fb.switch_to_block(branch_bb);
        fb.jump(inner_hdr);

        fb.switch_to_block(inner_hdr);
        let (ii_phi, ii) = fb.phi(TypeId::I64, &[(store_bb, zero), (branch_bb, zero)]);
        let (isum_phi, isum) = fb.phi(TypeId::I64, &[(store_bb, acc), (branch_bb, acc)]);
        let v = fb.load(ptr, TypeId::I64, 8);
        let isum2 = fb.add(isum, v);
        let ii2 = fb.add(ii, one);
        let inner_more = fb.icmp(ICmpPred::Ult, ii2, two);
        fb.branch(inner_more, inner_latch, outer_latch);

        fb.switch_to_block(inner_latch);
        fb.add_phi_incoming(ii_phi, inner_latch, ii2);
        fb.add_phi_incoming(isum_phi, inner_latch, isum2);
        fb.jump(inner_hdr);

        fb.switch_to_block(outer_latch);
        let oi2 = fb.add(oi, one);
        fb.add_phi_incoming(oi_phi, outer_latch, oi2);
        fb.add_phi_incoming(acc_phi, outer_latch, isum2);
        fb.jump(outer_hdr);

        fb.switch_to_block(exit);
        let final_v = fb.load(ptr, TypeId::I64, 8);
        let out = fb.add(acc, final_v);
        fb.ret(&[out]);
        fb.finish();

        let before = mb.finish();
        let after = optimize(&before, fid);
        let f = after.defined_func(fid).unwrap();
        assert_eq!(count(f, inner_hdr, Opcode::Load), 0, "inner load should be promoted");
        assert!(count(f, inner_hdr, Opcode::Phi) >= 3, "inner_hdr should hold promoted value Phi");
        let data = 5i64.to_le_bytes();
        for n in [0, 1, 2, 5] {
            let expected = run(&before, fid, &data, n);
            assert!(matches!(&expected, InterpStatus::Returned(_)));
            assert_eq!(run(&after, fid, &data, n), expected);
        }
    }

    #[test]
    fn hoists_noalias_param_load_when_saved_only_to_exit_read_seh_slot() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let drop_fid = mb.declare_extern(
            "drop_elem",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let fid = mb.declare_function(
            "extend_like",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let dst_holder = fb.param(0);
        let elem = fb.param(1);
        let n = fb.param(2);
        fb.add_value_flags(dst_holder, ValueFlags::NO_ALIAS);
        fb.add_value_flags(elem, ValueFlags::NO_ALIAS);
        fb.set_param_deref(1, 8, 8);
        let seh_slot = fb.create_slot(8, 8);

        let [entry, hdr, exit] = [(); 3].map(|_| fb.create_block());
        fb.switch_to_block(entry);
        let slot_ptr = fb.addr_of_slot(seh_slot);
        // Mirrors Win64 SEH drop-slot capture: `elem` is saved into a local slot only read on exit.
        fb.store(slot_ptr, elem, 8);
        let dst_buf = fb.load(dst_holder, TypeId::PTR, 8);
        let zero = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        let eight = fb.const_int(TypeId::I64, 8);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let (acc_phi, acc) = fb.phi(TypeId::I64, &[(entry, zero)]);
        let v = fb.load(elem, TypeId::I64, 8);
        let off = fb.mul(i, eight);
        let p = fb.ptr_offset(dst_buf, off);
        fb.store(p, v, 8);
        let acc2 = fb.add(acc, v);
        let i2 = fb.add(i, one);
        fb.add_phi_incoming(i_phi, hdr, i2);
        fb.add_phi_incoming(acc_phi, hdr, acc2);
        let more = fb.icmp(ICmpPred::Ult, i2, n);
        fb.branch(more, hdr, exit);

        fb.switch_to_block(exit);
        let saved = fb.load(slot_ptr, TypeId::PTR, 8);
        fb.call(drop_fid, &[saved], TypeId::VOID, None, None);
        fb.ret(&[acc2]);
        fb.finish();

        let before = mb.finish();
        let after = optimize(&before, fid);
        let f = after.defined_func(fid).unwrap();
        assert_eq!(
            count(f, hdr, Opcode::Load),
            0,
            "load from NO_ALIAS param saved only to exit-read slot should hoist out of loop"
        );
        assert!(count(f, entry, Opcode::Load) >= 2);
    }
}
