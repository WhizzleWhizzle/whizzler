//! Contiguous fill-loop to `Opcode::Memset` idiom recognition (`FillMemsetPass`).
//!
//! Recognizes innermost single-latch, acyclic-body natural loops that fill a
//! contiguous buffer with a single splattable byte value—both direct `Store`
//! loops (`a[i] = val` or `*p = val`) and Rust `SpecExtendWith`-style `Memcpy`
//! loops copying a constant/splattable local slot into `base + i * elem_sz`—and
//! lowers them to a guarded `Opcode::Memset` fast path while keeping exact
//! zero-trip and overflow-safe semantics. ARM64 can also broadcast a full
//! integer word when its bytes differ.

mod unroll4;
mod wide;

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, SlotId, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::alias::collect_dominating_unsigned_bounds;
use crate::analysis::{
    CfgInfo, DomTree, EffectKind, EscapeKind, LoopInfo, classify_inst_effect, compute_escape_map,
};
use crate::passes::util::{
    const_int_of, inst_value_uses, insert_const_int_before, mask_bits, remove_phi_incoming,
    rename_phi_pred,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

/// Lowers contiguous byte-splattable fill loops to `Opcode::Memset`.
#[derive(Copy, Clone, Debug, Default)]
pub struct FillMemsetPass;

impl FunctionPass for FillMemsetPass {
    fn name(&self) -> &'static str {
        "fill-memset"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.len() < 3
            || !crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(func))
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let has_candidate_loop = analyses.loop_forest(func).loops.iter().any(|lp| {
            lp.children.is_empty()
                && lp.latches.len() == 1
                && lp.blocks.len() <= 2
                && lp.blocks.iter().any(|&bb| {
                    func.block_insts(bb).any(|iid| {
                        let inst = &func.insts[iid.index()];
                        !inst.flags.contains(InstFlags::VOLATILE)
                            && matches!(inst.op, Opcode::Store | Opcode::Memcpy)
                    })
                })
        });
        if !has_candidate_loop {
            return Ok(PreservedAnalyses::ALL);
        }

        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let mut fills = Vec::new();
        let mut pair16s = Vec::new();
        let mut unroll4s = Vec::new();
        let pair16_ok = wide::const_pair16_eligible(func, cfg);
        let unroll4_ok = unroll4::eligible(func, cfg);
        let (cfg_info, dom, loops) = analyses.cfg_dom_loops(func);
        let escapes = compute_escape_map(func, None);

        // Process innermost loops only.
        for lp in &loops.loops {
            if !lp.children.is_empty() {
                continue;
            }
            if let Some(fill) = plan_fill_loop(func, cfg_info, dom, &escapes, lp, ptr_bytes) {
                if let FillValue::Word(_) = fill.pattern.fill_byte
                    && !wide::eligible(func, lp, cfg)
                {
                    continue;
                }
                fills.push(fill);
            } else if pair16_ok
                && let Some(plan) = wide::plan_const_pair16_loop(func, cfg_info, dom, lp)
            {
                let dead = module.is_some_and(|m| {
                    wide::is_dead_prefix_init(func, m, cfg_info, dom, &plan)
                });
                pair16s.push((plan, dead));
            } else if unroll4_ok
                && let Some(plan) = unroll4::plan_struct_fill_unroll4(func, cfg_info, lp)
            {
                unroll4s.push(plan);
            }
        }

        // Match on the original graph. Each candidate owns an unconditional
        // preheader and a disjoint innermost loop. Exit phis are extended in
        // place, so sequential fills need only one CFG rebuild.
        let mut changed = false;
        if let Some(m) = module
            && wide::eliminate_dead_vec_prefix_inits(func, m, cfg_info, dom, loops)
        {
            changed = true;
        }
        if fills.is_empty() && pair16s.is_empty() && unroll4s.is_empty() {
            if changed {
                func.recompute_cfg();
                return Ok(PreservedAnalyses::NONE);
            }
            return Ok(PreservedAnalyses::ALL);
        }
        let mut safe_flags = Vec::with_capacity(fills.len());
        for fill in &fills {
            let max_safe = (i64::MAX as u64) / fill.pattern.elem_bytes.max(1);
            let mut safe = count_known_le_max_safe(func, fill.pattern.count, max_safe);
            if !safe {
                let bounds =
                    collect_dominating_unsigned_bounds(func, cfg_info, dom, fill.pattern.preheader);
                if bounds
                    .get(fill.pattern.count)
                    .is_some_and(|r| r.max <= max_safe)
                {
                    safe = true;
                }
            }
            safe_flags.push(safe);
        }
        for (fill, provably_safe) in fills.into_iter().zip(safe_flags) {
            lower_fill_loop(func, fill, provably_safe);
        }
        let use_avx2 = matches!(
            cfg.target.target.features,
            wz_target::CpuFeatures::X86_64(f) if f.supports_avx2()
        ) && matches!(
            func.meta.target_features,
            wz_target::CpuFeatures::X86_64(f) if f.supports_avx2()
        );
        for (pair16, dead) in pair16s {
            wide::lower_const_pair16_loop(func, pair16, dead, use_avx2);
        }
        for plan in unroll4s {
            unroll4::lower_struct_fill_unroll4(func, plan);
        }
        func.recompute_cfg();
        Ok(PreservedAnalyses::NONE)
    }
}

enum FillValue {
    Const(u8),
    RuntimeI8(ValueId),
    Word(ValueId),
}

struct FillPattern {
    preheader: BlockId,
    header: BlockId,
    exit_bb: BlockId,
    base: ValueId,
    count: ValueId,
    elem_bytes: u64,
    fill_byte: FillValue,
    align: u32,
}

struct FillPlan {
    pattern: FillPattern,
    exit_phis: Vec<(InstId, ValueId)>,
}

fn plan_fill_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    escapes: &[EscapeKind],
    lp: &LoopInfo,
    ptr_bytes: u32,
) -> Option<FillPlan> {
    let pattern = match_fill_loop(func, cfg_info, dom, escapes, lp, ptr_bytes)?;

    // Guarded fast path inserted between `preheader` and `header`:
    //   preheader: ...; br (count == 0), exit_bb, check_bb
    //   check_bb:  br (count <= max_safe_elems), memset_bb, header
    //   memset_bb: byte_len = count * elem_bytes; memset(base, fill_byte, byte_len, align); jmp exit_bb
    //   header:    original fallback loop (only reached if count * elem_bytes would overflow i64!)
    //
    // Note: if `exit_bb` has Phis referencing `header`, we only allow loop-invariant incoming values
    // from `header`, and copy those exact incoming entries for `preheader` and `memset_bb`.
    let ph_term = func.blocks[pattern.preheader.index()].last_inst;
    if ph_term.is_invalid() || func.insts[ph_term.index()].op != Opcode::Jump {
        return None;
    }
    let ph_ops = func.inst_raw_operands(&func.insts[ph_term.index()]);
    if ph_ops.first().copied() != Some(pattern.header.raw()) {
        return None;
    }

    let exit_phis: Vec<(InstId, ValueId)> = {
        let mut out = Vec::new();
        for iid in func
            .block_insts(pattern.exit_bb)
            .take_while(|&id| func.insts[id.index()].op == Opcode::Phi)
        {
            let inst = func.insts[iid.index()];
            let (_, inc_val) = func
                .phi_incomings(&inst)
                .into_iter()
                .find(|&(p, _)| p == pattern.header)?;
            // Ensure `inc_val` dominates `preheader` so it is valid on the bypass/memset edges.
            if !value_dominates_block(func, dom, inc_val, pattern.preheader) {
                return None;
            }
            out.push((iid, inc_val));
        }
        out
    };

    // Do not mutate the graph until all legality checks succeed.
    if func.value_type(pattern.count) != Some(TypeId::I64) {
        return None;
    }
    Some(FillPlan { pattern, exit_phis })
}

fn count_known_le_max_safe(func: &Function, count: ValueId, max_safe: u64) -> bool {
    if let Some((c, _)) = const_int_of(func, count) {
        return c <= u128::from(max_safe);
    }
    if func
        .value_ranges
        .iter()
        .any(|&(v, vr)| v == count && vr.hi <= u128::from(max_safe))
    {
        return true;
    }
    let Some(meta) = func.value_meta(count) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(def) = func.insts.get(meta.def as usize) else {
        return false;
    };
    let ops = func.inst_raw_operands(def);
    match def.op {
        Opcode::ZExt if !ops.is_empty() => {
            func.value_type(ValueId::new(ops[0]))
                .and_then(TypeId::int_bits)
                .is_some_and(|w| w < 64 && ((1u128 << w) - 1) <= u128::from(max_safe))
        }
        Opcode::And if ops.len() >= 2 => {
            const_int_of(func, ValueId::new(ops[0]))
                .or_else(|| const_int_of(func, ValueId::new(ops[1])))
                .is_some_and(|(m, _)| m <= u128::from(max_safe))
        }
        Opcode::LShr if ops.len() >= 2 => const_int_of(func, ValueId::new(ops[1]))
            .is_some_and(|(sh, _)| sh > 0 && sh < 64 && (u64::MAX >> sh) <= max_safe),
        _ => false,
    }
}

fn lower_fill_loop(
    func: &mut Function,
    FillPlan { pattern, exit_phis }: FillPlan,
    provably_safe: bool,
) {
    if let FillValue::Word(v) = pattern.fill_byte {
        wide::lower(func, &pattern, v);
        return;
    }
    let ph_term = func.blocks[pattern.preheader.index()].last_inst;
    let max_safe = (i64::MAX as u64) / pattern.elem_bytes.max(1);
    let memset_bb = func.create_block();
    let check_bb = if provably_safe {
        memset_bb
    } else {
        func.create_block()
    };
    // 1. Skip the fill on a zero trip count.
    let count_ty = TypeId::I64;
    let zero = insert_const_int_before(func, ph_term, count_ty, 0);
    let is_zero = insert_binop_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        ICmpPred::Eq as u16,
        TypeId::I1,
        &[pattern.count, zero],
    );
    let (br0_start, br0_len) =
        func.push_operands(&[is_zero.raw(), pattern.exit_bb.raw(), check_bb.raw()]);
    func.insts[ph_term.index()] = Inst {
        op: Opcode::Branch,
        flags: InstFlags::NONE,
        aux: 0,
        ops_len: br0_len,
        ops_start: br0_start,
        result: ValueId::INVALID,
    };

    // 2. Populate `check_bb` only when `count <= max_safe` is not statically proven.
    if !provably_safe {
        let max_const = append_const_int(func, check_bb, count_ty, u128::from(max_safe));
        let safe_len = append_inst_val(
            func,
            check_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            ICmpPred::Ule as u16,
            TypeId::I1,
            &[pattern.count, max_const],
        );
        append_branch(func, check_bb, safe_len, memset_bb, pattern.header);
    }

    // 3. Populate `memset_bb`: compute i64 byte length, emit `Opcode::Memset`, jump to `exit_bb`.
    let count_i64 = pattern.count;
    let byte_len = if pattern.elem_bytes == 1 {
        count_i64
    } else if pattern.elem_bytes.is_power_of_two() {
        let shift = append_const_int(
            func,
            memset_bb,
            TypeId::I64,
            u128::from(pattern.elem_bytes.trailing_zeros()),
        );
        append_inst_val(
            func,
            memset_bb,
            Opcode::Shl,
            InstFlags::NUW,
            0,
            TypeId::I64,
            &[count_i64, shift],
        )
    } else {
        let elem_c = append_const_int(func, memset_bb, TypeId::I64, u128::from(pattern.elem_bytes));
        append_inst_val(
            func,
            memset_bb,
            Opcode::Mul,
            InstFlags::NUW,
            0,
            TypeId::I64,
            &[count_i64, elem_c],
        )
    };
    let fill_i8 = match pattern.fill_byte {
        FillValue::Const(b) => append_const_int(func, memset_bb, TypeId::I8, u128::from(b)),
        FillValue::RuntimeI8(v) => v,
        FillValue::Word(_) => unreachable!("handled before byte fill lowering"),
    };
    let align = pattern.align.max(1).next_power_of_two();
    let (ms_start, ms_len) =
        func.push_operands(&[pattern.base.raw(), fill_i8.raw(), byte_len.raw(), align]);
    func.append_inst(
        memset_bb,
        Inst {
            op: Opcode::Memset,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len: ms_len,
            ops_start: ms_start,
            result: ValueId::INVALID,
        },
    );
    append_jump(func, memset_bb, pattern.exit_bb);

    // 4. Update `header` Phis: predecessor `preheader` -> `check_bb` (or detach when skipped).
    if provably_safe {
        remove_phi_incoming(func, pattern.header, pattern.preheader);
    } else {
        rename_phi_pred(func, pattern.header, pattern.preheader, check_bb);
    }

    // 5. Update `exit_bb` Phis: add incoming edges from `preheader` and `memset_bb`.
    for (phi_id, inc_val) in exit_phis {
        let inst = func.insts[phi_id.index()];
        let mut words: Vec<u32> = Vec::new();
        for (p, v) in func.phi_incomings(&inst) {
            words.push(p.raw());
            words.push(v.raw());
        }
        words.push(pattern.preheader.raw());
        words.push(inc_val.raw());
        words.push(memset_bb.raw());
        words.push(inc_val.raw());
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[phi_id.index()].ops_start = ops_start;
        func.insts[phi_id.index()].ops_len = ops_len;
    }
}

fn match_fill_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    escapes: &[EscapeKind],
    lp: &LoopInfo,
    ptr_bytes: u32,
) -> Option<FillPattern> {
    if lp.latches.len() != 1 || lp.blocks.len() > 4 {
        return None;
    }
    let preheader = lp.preheader?;
    let header = lp.header;
    let latch = lp.latches[0];
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // Must be a simple 2-block header->body/latch loop (or 1-block header-only loop is skipped
    // because header-tested fill loops execute store only on the taken body path).
    if lp.blocks.len() != 2 || latch == header {
        return None;
    }
    // Check header terminates in Branch(cond, latch, exit_bb) or Branch(cond, exit_bb, latch),
    // and latch unconditionally jumps back to header.
    let hdr_term = func.blocks[header.index()].last_inst;
    let latch_term = func.blocks[latch.index()].last_inst;
    if hdr_term.is_invalid() || latch_term.is_invalid() {
        return None;
    }
    let hdr_inst = func.insts[hdr_term.index()];
    let latch_inst = func.insts[latch_term.index()];
    if hdr_inst.op != Opcode::Branch || latch_inst.op != Opcode::Jump {
        return None;
    }
    let latch_ops = func.inst_raw_operands(&latch_inst);
    if latch_ops.first().copied() != Some(header.raw()) {
        return None;
    }
    let hdr_ops = func.inst_raw_operands(&hdr_inst);
    if hdr_ops.len() < 3 {
        return None;
    }
    let cond_val = ValueId::new(hdr_ops[0]);
    let t_bb = BlockId::new(hdr_ops[1]);
    let f_bb = BlockId::new(hdr_ops[2]);
    let (body_on_true, exit_bb) = if t_bb == latch && !loop_blocks.contains(&f_bb) {
        (true, f_bb)
    } else if f_bb == latch && !loop_blocks.contains(&t_bb) {
        (false, t_bb)
    } else {
        return None;
    };
    if cfg_info.preds(header).len() != 2 {
        return None;
    }

    // Collect all loop defs and locate the single memory write (Store or Memcpy).
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    let mut write_inst: Option<InstId> = None;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() {
                loop_defs.insert(inst.result);
            }
            if inst.op == Opcode::Phi || inst.op.is_terminator() {
                continue;
            }
            if inst.op.is_eh_pad() {
                return None;
            }
            match inst.op {
                Opcode::Store | Opcode::Memcpy => {
                    if bb != latch || inst.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    if write_inst.is_some() {
                        return None;
                    }
                    write_inst = Some(iid);
                }
                _ => {
                    if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                        return None;
                    }
                }
            }
        }
    }
    let write_iid = write_inst?;

    // Reject if any loop-defined value escapes outside the loop.
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            for u in inst_value_uses(func, &func.insts[iid.index()]) {
                if loop_defs.contains(&u) {
                    return None;
                }
            }
        }
    }

    // Extract `(dst_ptr, elem_bytes, fill_byte, align)` from the single Store or Memcpy.
    let w_inst = func.insts[write_iid.index()];
    let w_ops = func.inst_raw_operands(&w_inst);
    let (dst_ptr, elem_bytes, fill_byte, align) = match w_inst.op {
        Opcode::Store => {
            if w_ops.len() < 3 {
                return None;
            }
            let ptr = ValueId::new(w_ops[0]);
            let val = ValueId::new(w_ops[1]);
            let align = w_ops[2];
            if loop_defs.contains(&val) {
                return None;
            }
            let ty = func.value_type(val)?;
            let elem_bytes = u64::from(ty.byte_size(ptr_bytes)?);
            let fill_byte = extract_fill_byte(func, val, ty, elem_bytes).or_else(|| {
                (ty == TypeId::I64 && func.insts[write_iid.index()].flags == InstFlags::NONE
                    && value_dominates_block(func, dom, val, preheader))
                    .then_some(FillValue::Word(val))
            })?;
            (ptr, elem_bytes, fill_byte, align)
        }
        Opcode::Memcpy => {
            if w_ops.len() < 4 {
                return None;
            }
            let dst = ValueId::new(w_ops[0]);
            let src = ValueId::new(w_ops[1]);
            let len_v = ValueId::new(w_ops[2]);
            let align = w_ops[3];
            let (len_bits, _) = const_int_of(func, len_v)?;
            let elem_bytes = u64::try_from(len_bits).ok()?;
            if elem_bytes == 0 || elem_bytes > 16 {
                return None;
            }
            let fill_byte = extract_slot_fill_byte(
                func, cfg_info, dom, escapes, src, elem_bytes, preheader, exit_bb, ptr_bytes,
            )?;
            (dst, elem_bytes, fill_byte, align)
        }
        _ => return None,
    };

    // Match header condition `ICmp`: either index IV (`i < n` / `i != n`) or pointer IV (`p != end` / `p < end`).
    let cmp_meta = func.value_meta(cond_val)?;
    if cmp_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts[cmp_meta.def as usize];
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let cmp_ops = func.inst_raw_operands(&cmp_inst);
    if cmp_ops.len() < 2 {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let pred = if body_on_true {
        raw_pred
    } else if raw_pred == ICmpPred::Eq {
        ICmpPred::Ne
    } else if raw_pred == ICmpPred::Ne {
        ICmpPred::Eq
    } else if raw_pred == ICmpPred::Uge {
        ICmpPred::Ult
    } else if raw_pred == ICmpPred::Ule {
        ICmpPred::Ugt
    } else {
        return None;
    };
    let lhs = ValueId::new(cmp_ops[0]);
    let rhs = ValueId::new(cmp_ops[1]);

    // Match index-IV loop: `i = phi [preheader: 0], [latch: i + 1]`, `pred` is `Ult`/`Ne` against `n`.
    let (iv_phi, count) = match pred {
        ICmpPred::Ult | ICmpPred::Ne if loop_defs.contains(&lhs) && !loop_defs.contains(&rhs) => {
            (lhs, rhs)
        }
        ICmpPred::Ugt | ICmpPred::Ne if loop_defs.contains(&rhs) && !loop_defs.contains(&lhs) => {
            (rhs, lhs)
        }
        _ => return None,
    };

    let iv_ty = func.value_type(iv_phi)?;
    if iv_ty == TypeId::PTR {
        if matches!(fill_byte, FillValue::Word(_)) {
            return None;
        }
        // Pointer-range IV: `p = phi [preheader: start], [latch: PtrOffset(p, elem_bytes)]`
        // with `dst_ptr == p` and `end == PtrOffset(start, count * elem_bytes)`.
        if dst_ptr != iv_phi {
            return None;
        }
        let (start, step_val) = match_simple_loop_phi(func, iv_phi, preheader, latch)?;
        if !is_ptr_step(func, step_val, iv_phi, elem_bytes) {
            return None;
        }
        let elem_count = match_ptr_end_count(func, count, start, elem_bytes)?;
        if !value_dominates_block(func, dom, start, preheader)
            || !value_dominates_block(func, dom, elem_count, preheader)
        {
            return None;
        }
        return Some(FillPattern {
            preheader,
            header,
            exit_bb,
            base: start,
            count: elem_count,
            elem_bytes,
            fill_byte,
            align,
        });
    }

    // Integer index IV: require `i64` (`usize` on 64-bit targets), start at 0, step +1.
    if iv_ty != TypeId::I64 {
        return None;
    }
    let (init_val, step_val) = match_simple_loop_phi(func, iv_phi, preheader, latch)?;
    if const_int_of(func, init_val)?.0 != 0 {
        return None;
    }
    if !is_unit_int_step(func, step_val, iv_phi) {
        return None;
    }
    let base = match_indexed_ptr(func, dst_ptr, iv_phi, elem_bytes, &loop_defs)?;
    if !value_dominates_block(func, dom, base, preheader)
        || !value_dominates_block(func, dom, count, preheader)
    {
        return None;
    }

    Some(FillPattern {
        preheader,
        header,
        exit_bb,
        base,
        count,
        elem_bytes,
        fill_byte,
        align,
    })
}

fn extract_fill_byte(func: &Function, val: ValueId, ty: TypeId, elem_bytes: u64) -> Option<FillValue> {
    if ty == TypeId::I8 {
        if let Some((bits, _)) = const_int_of(func, val) {
            return Some(FillValue::Const(bits as u8));
        }
        return Some(FillValue::RuntimeI8(val));
    }
    let (bits, width) = const_int_of(func, val)?;
    if u64::from(width) != elem_bytes * 8 {
        return None;
    }
    let byte = (bits & 0xFF) as u8;
    for k in 1..elem_bytes {
        if ((bits >> (k * 8)) & 0xFF) as u8 != byte {
            return None;
        }
    }
    Some(FillValue::Const(byte))
}

fn block_reaches(cfg_info: &CfgInfo, start: BlockId, target: BlockId) -> bool {
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut stack = vec![start];
    while let Some(cur) = stack.pop() {
        for &succ in cfg_info.succs(cur) {
            if succ == target {
                return true;
            }
            if visited.insert(succ) {
                stack.push(succ);
            }
        }
    }
    false
}

/// Checks if `src` is a `NoEscape` `AddrOfSlot(s)` holding a single known splattable
/// value written in a block dominating `preheader` with no other modifying uses anywhere.
#[allow(clippy::too_many_arguments)]
fn extract_slot_fill_byte(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    escapes: &[EscapeKind],
    src: ValueId,
    elem_bytes: u64,
    preheader: BlockId,
    exit_bb: BlockId,
    ptr_bytes: u32,
) -> Option<FillValue> {
    let meta = func.value_meta(src)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def_inst = func.insts[meta.def as usize];
    if def_inst.op != Opcode::AddrOfSlot {
        return None;
    }
    let slot = SlotId::new(*func.inst_raw_operands(&def_inst).first()?);
    if escapes.get(slot.index()).copied() != Some(EscapeKind::NoEscape) {
        return None;
    }
    if u64::from(func.slots.get(slot.index())?.size) < elem_bytes {
        return None;
    }

    // Collect all pointer values derived from `slot` (only direct AddrOfSlot allowed).
    let mut slot_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
                && inst.result.is_valid()
            {
                slot_ptrs.insert(inst.result);
            }
        }
    }

    // Find all writes to `slot_ptrs`. Allow at most one dominating Store and at most one
    // dominating Memset; if both exist, the Memset must precede the Store in the same block
    // (the exact `memset %s0, 0, 8; store %s0, %val` pattern rustc emits).
    let mut store_hit: Option<(BlockId, usize, ValueId)> = None;
    let mut memset_hit: Option<(BlockId, usize, u8, u64)> = None;
    let mut lifetime_starts: Vec<(BlockId, usize)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for (pos, iid) in func.block_insts(bb).enumerate() {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Store if ops.len() >= 2 && slot_ptrs.contains(&ValueId::new(ops[0])) => {
                    if !dom.dominates(bb, preheader) || store_hit.is_some() {
                        return None;
                    }
                    store_hit = Some((bb, pos, ValueId::new(ops[1])));
                }
                Opcode::Memset if ops.len() >= 3 && slot_ptrs.contains(&ValueId::new(ops[0])) => {
                    if !dom.dominates(bb, preheader) || memset_hit.is_some() {
                        return None;
                    }
                    let (b, _) = const_int_of(func, ValueId::new(ops[1]))?;
                    let (len_bits, _) = const_int_of(func, ValueId::new(ops[2]))?;
                    let len = u64::try_from(len_bits).ok()?;
                    memset_hit = Some((bb, pos, b as u8, len));
                }
                Opcode::Memcpy | Opcode::Memmove if ops.len() >= 2 => {
                    // Destination write to slot disqualifies; reading `src` is fine.
                    if slot_ptrs.contains(&ValueId::new(ops[0])) {
                        return None;
                    }
                }
                Opcode::LifetimeStart => {
                    if ops.first().copied() == Some(slot.raw()) {
                        lifetime_starts.push((bb, pos));
                    }
                }
                Opcode::LifetimeEnd => {
                    // Allow LifetimeEnd on `slot` only strictly after the loop exits
                    // (`exit_bb` dominates `bb`) and with no outer-loop path back to `preheader`.
                    if ops.first().copied() == Some(slot.raw())
                        && (!dom.dominates(exit_bb, bb) || block_reaches(cfg_info, bb, preheader))
                    {
                        return None;
                    }
                }
                Opcode::Load => {}
                _ => {
                    if inst_value_uses(func, &inst)
                        .iter()
                        .any(|v| slot_ptrs.contains(v))
                    {
                        return None;
                    }
                }
            }
        }
    }

    if let (Some((s_bb, s_pos, _)), Some((m_bb, m_pos, _, _))) = (store_hit, memset_hit)
        && !(m_bb == s_bb && m_pos < s_pos)
    {
        return None;
    }

    let (eff_bb, eff_pos) = if let Some((s_bb, s_pos, _)) = store_hit {
        (s_bb, s_pos)
    } else if let Some((m_bb, m_pos, _, _)) = memset_hit {
        (m_bb, m_pos)
    } else {
        return None;
    };

    // Every `LifetimeStart(slot)` must execute in `bb0` strictly before the effective write
    // (or in `bb0` when the effective write is in a later block, since `bb0` has no preds).
    for (l_bb, l_pos) in lifetime_starts {
        if l_bb != BlockId::new(0) {
            return None;
        }
        if eff_bb == BlockId::new(0) && l_pos >= eff_pos {
            return None;
        }
    }

    if let Some((_bb, _pos, val)) = store_hit {
        let ty = func.value_type(val)?;
        if u64::from(ty.byte_size(ptr_bytes)?) != elem_bytes {
            return None;
        }
        return extract_fill_byte(func, val, ty, elem_bytes);
    }
    if let Some((_bb, _pos, byte, len)) = memset_hit {
        if len < elem_bytes {
            return None;
        }
        return Some(FillValue::Const(byte));
    }
    None
}

fn match_simple_loop_phi(
    func: &Function,
    phi_val: ValueId,
    preheader: BlockId,
    latch: BlockId,
) -> Option<(ValueId, ValueId)> {
    let meta = func.value_meta(phi_val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::Phi {
        return None;
    }
    let incs = func.phi_incomings(&inst);
    if incs.len() != 2 {
        return None;
    }
    let mut init = None;
    let mut next = None;
    for (p, v) in incs {
        if p == preheader {
            init = Some(v);
        } else if p == latch {
            next = Some(v);
        }
    }
    Some((init?, next?))
}

fn is_unit_int_step(func: &Function, step_val: ValueId, iv_phi: ValueId) -> bool {
    let Some(meta) = func.value_meta(step_val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    (a == iv_phi && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
        || (b == iv_phi && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
}

fn is_ptr_step(func: &Function, step_val: ValueId, iv_phi: ValueId, elem_bytes: u64) -> bool {
    let Some(meta) = func.value_meta(step_val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let step_off = ValueId::new(ops[1]);
    ValueId::new(ops[0]) == iv_phi
        && func.value_type(step_off) == Some(TypeId::I64)
        && const_int_of(func, step_off).is_some_and(|(c, _)| c == u128::from(elem_bytes))
}

fn match_ptr_end_count(
    func: &Function,
    end: ValueId,
    start: ValueId,
    elem_bytes: u64,
) -> Option<ValueId> {
    let meta = func.value_meta(end)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 || ValueId::new(ops[0]) != start {
        return None;
    }
    let byte_off = ValueId::new(ops[1]);
    if func.value_type(byte_off) != Some(TypeId::I64) {
        return None;
    }
    if elem_bytes == 1 {
        return Some(byte_off);
    }
    match_scaled_index(func, byte_off, elem_bytes)
}

fn match_indexed_ptr(
    func: &Function,
    dst_ptr: ValueId,
    iv_phi: ValueId,
    elem_bytes: u64,
    loop_defs: &FxHashSet<ValueId>,
) -> Option<ValueId> {
    let meta = func.value_meta(dst_ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let base = ValueId::new(ops[0]);
    let off = ValueId::new(ops[1]);
    if loop_defs.contains(&base) || func.value_type(off) != Some(TypeId::I64) {
        return None;
    }
    if elem_bytes == 1 {
        return (off == iv_phi).then_some(base);
    }
    let idx = match_scaled_index(func, off, elem_bytes)?;
    (idx == iv_phi).then_some(base)
}

fn match_scaled_index(func: &Function, off: ValueId, elem_bytes: u64) -> Option<ValueId> {
    let meta = func.value_meta(off)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    match inst.op {
        Opcode::Shl if elem_bytes.is_power_of_two() => {
            let (sh, _) = const_int_of(func, b)?;
            if sh == u128::from(elem_bytes.trailing_zeros()) {
                Some(a)
            } else {
                None
            }
        }
        Opcode::Mul => {
            if const_int_of(func, b).is_some_and(|(c, _)| c == u128::from(elem_bytes)) {
                Some(a)
            } else if const_int_of(func, a).is_some_and(|(c, _)| c == u128::from(elem_bytes)) {
                Some(b)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn value_dominates_block(
    func: &Function,
    dom: &DomTree,
    val: ValueId,
    target_bb: BlockId,
) -> bool {
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_iid = InstId::new(meta.def);
    if def_iid.is_invalid() || def_iid.index() >= func.inst_links.len() {
        return false;
    }
    let def_bb = func.inst_links[def_iid.index()].block;
    def_bb.is_valid() && dom.dominates(def_bb, target_bb)
}

fn insert_binop_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    aux: u16,
    ty: TypeId,
    vals: &[ValueId],
) -> ValueId {
    let words: Vec<u32> = vals.iter().map(|v| v.raw()).collect();
    let (ops_start, ops_len) = func.push_operands(&words);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            aux,
            ops_len,
            ops_start,
            result: res,
        },
    );
    res
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, raw_bits: u128) -> ValueId {
    let bits = ty.int_bits().unwrap_or(64);
    let masked = mask_bits(raw_bits, bits);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let inst = if masked == 0 {
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len: 0,
            ops_start: 0,
            result: res,
        }
    } else {
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(wz_ir::ConstData::Int(masked));
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len: 0,
            ops_start: cidx,
            result: res,
        }
    };
    func.append_inst(bb, inst);
    res
}

fn append_inst_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    aux: u16,
    ty: TypeId,
    vals: &[ValueId],
) -> ValueId {
    let words: Vec<u32> = vals.iter().map(|v| v.raw()).collect();
    let (ops_start, ops_len) = func.push_operands(&words);
    let next_iid = func.insts.len() as u32;
    let res = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            aux,
            ops_len,
            ops_start,
            result: res,
        },
    );
    res
}

fn append_branch(
    func: &mut Function,
    bb: BlockId,
    cond: ValueId,
    then_bb: BlockId,
    else_bb: BlockId,
) {
    let (ops_start, ops_len) = func.push_operands(&[cond.raw(), then_bb.raw(), else_bb.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len,
            ops_start,
            result: ValueId::INVALID,
        },
    );
}

fn append_jump(func: &mut Function, bb: BlockId, target: BlockId) {
    let (ops_start, ops_len) = func.push_operands(&[target.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            aux: 0,
            ops_len,
            ops_start,
            result: ValueId::INVALID,
        },
    );
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, TypeId,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;

    fn build_u64_fill_fixture(
        name: &str,
        fill_val: u64,
        via_slot_memcpy: bool,
        read_elem3: bool,
    ) -> (wz_ir::Module, wz_ir::FuncId, TargetSpec) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(name, vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let buf = fb.create_slot(64, 8);
            let elem_slot = via_slot_memcpy.then(|| fb.create_slot(8, 8));
            let blocks = [
                fb.create_block(),
                fb.create_block(),
                fb.create_block(),
                fb.create_block(),
            ];
            fb.switch_to_block(blocks[0]);
            let base = fb.addr_of_slot(buf);
            let zbyte = fb.const_int(TypeId::I8, 0);
            let sz64 = fb.const_int(TypeId::I64, 64);
            fb.memset(base, zbyte, sz64, 8, false);
            let fill_c = fb.const_int(TypeId::I64, u128::from(fill_val));
            let src_ptr = elem_slot.map(|s| {
                let p = fb.addr_of_slot(s);
                fb.store(p, fill_c, 8);
                p
            });
            let zero = fb.const_int(TypeId::I64, 0);
            fb.jump(blocks[1]);

            fb.switch_to_block(blocks[1]);
            let (phi_iid, iv) = fb.phi(TypeId::I64, &[(blocks[0], zero)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(cond, blocks[2], blocks[3]);

            fb.switch_to_block(blocks[2]);
            let sh3 = fb.const_int(TypeId::I64, 3);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, sh3);
            let dst = fb.ptr_offset(base, off);
            if let Some(src) = src_ptr {
                let eight = fb.const_int(TypeId::I64, 8);
                fb.memcpy(dst, src, eight, 8, false);
            } else {
                fb.store(dst, fill_c, 8);
            }
            let one = fb.const_int(TypeId::I64, 1);
            let next = fb.add(iv, one);
            fb.add_phi_incoming(phi_iid, blocks[2], next);
            fb.jump(blocks[1]);

            fb.switch_to_block(blocks[3]);
            let mut ans = fb.load(base, TypeId::I64, 8);
            if read_elem3 {
                let off24 = fb.const_int(TypeId::I64, 24);
                let p3 = fb.ptr_offset(base, off24);
                let ld3 = fb.load(p3, TypeId::I64, 8);
                ans = fb.add(ans, ld3);
            }
            fb.ret(&[ans]);
            fb.finish();
        }
        (mb.finish(), fid, target)
    }

    fn count_memsets(m: &wz_ir::Module, fid: wz_ir::FuncId) -> usize {
        let f = m.defined_func(fid).unwrap();
        (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memset)
            .count()
    }

    #[test]
    fn lowers_consecutive_fills_in_one_pass() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "two_fills",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let n = fb.param(0);
        let buf = fb.create_slot(64, 8);
        let mut pre = fb.create_block();
        fb.switch_to_block(pre);
        let base = fb.addr_of_slot(buf);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        let shift = fb.const_int(TypeId::I64, 3);
        let ones = fb.const_int(TypeId::I64, u64::MAX as u128);
        fb.store(base, zero, 8);
        let mut sum = zero;
        for val in [ones, zero] {
            let head = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.jump(head);
            fb.switch_to_block(head);
            let (phi, i) = fb.phi(TypeId::I64, &[(pre, zero)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);
            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, i, shift);
            let dst = fb.ptr_offset(base, off);
            fb.store(dst, val, 8);
            let next = fb.add(i, one);
            fb.add_phi_incoming(phi, body, next);
            fb.jump(head);
            fb.switch_to_block(exit);
            let value = fb.load(base, TypeId::I64, 8);
            sum = fb.add(sum, value);
            pre = exit;
        }
        fb.ret(&[sum]);
        fb.finish();
        let module = mb.finish();
        for n in [0, 1, 8] {
            let after = diff_check_pass(
                &module,
                &FillMemsetPass,
                fid,
                &[InterpValue::i64(n)],
                OptPipelineConfig::for_level(OptLevel::Aggressive, target),
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(count_memsets(&after, fid), 2);
        }
    }

    #[test]
    fn fill_memset_lowers_indexed_u64_max_store_loop_and_matches_interp() {
        let (module, fid, target) = build_u64_fill_fixture("fill_u64_max", u64::MAX, false, true);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut after_mod = None;
        for n in [0i64, 3, 8] {
            after_mod = Some(
                diff_check_pass(
                    &module,
                    &FillMemsetPass,
                    fid,
                    &[InterpValue::i64(n)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .unwrap(),
            );
        }
        assert_eq!(count_memsets(&after_mod.unwrap(), fid), 2);
    }

    #[test]
    fn fill_memset_lowers_spec_extend_with_memcpy_slot_loop() {
        let (module, fid, target) =
            build_u64_fill_fixture("fill_memcpy_slot", u64::MAX, true, false);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut after_mod = None;
        for n in [0i64, 4] {
            after_mod = Some(
                diff_check_pass(
                    &module,
                    &FillMemsetPass,
                    fid,
                    &[InterpValue::i64(n)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .unwrap(),
            );
        }
        assert_eq!(count_memsets(&after_mod.unwrap(), fid), 2);
    }

    #[test]
    fn fill_memset_rejects_non_splattable_constant() {
        let (module, fid, target) =
            build_u64_fill_fixture("fill_non_splat", 0x0102_0304_0506_0708, false, false);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &module,
            &FillMemsetPass,
            fid,
            &[InterpValue::i64(4)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(count_memsets(&after, fid), 1, "only initial zeroing memset remains");
    }
}
