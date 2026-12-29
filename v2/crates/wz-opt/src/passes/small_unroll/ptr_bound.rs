//! Pointer-bound constant-trip loop matching and offset emission for `SmallConstLoopUnrollPass`.
//!
//! Rust's fixed-size slice/array iterators (`for (i, &b) in buf.iter().enumerate()` over
//! `[u8; 8]`, e.g. `httparse`'s 8-byte header-token tail loop) step a pointer IV via
//! `PtrOffset(iv, step)` and exit on `ICmp(Eq | Ne, ptr_iv, PtrOffset(base, end_off))`.
//! Because `(base + a) == (base + b) (mod 2^64)` iff `a == b (mod 2^64)` for every pointer
//! `base`, pointer equality/inequality yields an exact constant trip count unconditionally.
//! Unrolling such loops exposes constant `0..N` offsets into stack slots so `SroaMem2RegPass`
//! scalarizes the stack buffer into registers.

use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};

use super::UnrollShape;
use crate::passes::util::const_int_of;

/// Matched pointer induction variable `base + init_off + k * step`.
#[derive(Copy, Clone, Debug)]
pub(super) struct PtrIv {
    pub base: ValueId,
    pub init_off: i64,
    pub step: i64,
}

/// Cheap pre-scan check: returns `true` if `func` has any `ICmp(Eq | Ne, ptr, ptr)` where at
/// least one operand is a constant-offset `PtrOffset`.
pub(super) fn has_const_ptr_icmp(func: &Function) -> bool {
    (0..func.blocks.len()).any(|bi| {
        func.block_insts(BlockId::from_usize(bi)).any(|iid| {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp
                || !matches!(ICmpPred::from_u16(inst.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
            {
                return false;
            }
            let ops = func.inst_raw_operands(&inst);
            ops.len() >= 2
                && (is_const_ptr_offset(func, ValueId::new(ops[0]))
                    || is_const_ptr_offset(func, ValueId::new(ops[1])))
        })
    })
}

fn is_const_ptr_offset(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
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
    ops.len() >= 2 && const_int_of(func, ValueId::new(ops[1])).is_some()
}

/// Decomposes up to 4 chained constant `PtrOffset`s into `(root_base, signed_byte_offset)`.
fn decompose_ptr_offset(func: &Function, mut v: ValueId) -> Option<(ValueId, i64)> {
    let mut total: i64 = 0;
    for _ in 0..4 {
        let Some(meta) = func.value_meta(v) else {
            break;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let inst = func.insts[meta.def as usize];
        if inst.op != Opcode::PtrOffset {
            break;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            break;
        }
        let Some((c, w)) = const_int_of(func, ValueId::new(ops[1])) else {
            break;
        };
        let off = super::sext(c, w);
        let off_i64 = i64::try_from(off).ok()?;
        total = total.checked_add(off_i64)?;
        v = ValueId::new(ops[0]);
    }
    Some((v, total))
}

/// Checks if `back_v` is `PtrOffset(iv, step)` with nonzero `step` in `-64..=64`.
fn match_ptr_step(func: &Function, iv: ValueId, back_v: ValueId) -> Option<i64> {
    let meta = func.value_meta(back_v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 || ValueId::new(ops[0]) != iv {
        return None;
    }
    let (c, w) = const_int_of(func, ValueId::new(ops[1]))?;
    let s = i64::try_from(super::sext(c, w)).ok()?;
    (s != 0 && s.abs() <= 64).then_some(s)
}

/// Matches a pointer-bound loop exit `ICmp(Eq | Ne, lhs, rhs)` against a header pointer PHI.
///
/// Returns `(iv_idx, ptr_iv, trip)` when the loop executes an exact constant `trip <= max_trip`.
#[allow(clippy::too_many_arguments)]
pub(super) fn match_ptr_iv(
    func: &Function,
    shape: UnrollShape,
    hdr_phis: &[(InstId, ValueId, ValueId, ValueId)],
    pred: ICmpPred,
    lhs: ValueId,
    rhs: ValueId,
    cont_on_true: bool,
    max_trip: usize,
) -> Option<(usize, PtrIv, usize)> {
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    for (idx, &(_, phi_val, init_v, back_v)) in hdr_phis.iter().enumerate() {
        if func.value_type(phi_val) != Some(TypeId::PTR) {
            continue;
        }
        let Some(step) = match_ptr_step(func, phi_val, back_v) else {
            continue;
        };
        let (tested_val, end_val) = match shape {
            UnrollShape::TopTested { .. } => {
                if lhs == phi_val {
                    (lhs, rhs)
                } else if rhs == phi_val {
                    (rhs, lhs)
                } else {
                    continue;
                }
            }
            UnrollShape::BottomTested | UnrollShape::BottomTestedHdr { .. } => {
                if lhs == phi_val || lhs == back_v {
                    (lhs, rhs)
                } else if rhs == phi_val || rhs == back_v {
                    (rhs, lhs)
                } else {
                    continue;
                }
            }
        };
        let Some((init_base, init_off)) = decompose_ptr_offset(func, init_v) else {
            continue;
        };
        let Some((end_base, end_off)) = decompose_ptr_offset(func, end_val) else {
            continue;
        };
        if init_base != end_base {
            continue;
        }
        let trip = match shape {
            UnrollShape::TopTested { .. } => {
                let mut cur = init_off;
                let mut t = None;
                for k in 0..=max_trip {
                    let cmp = if pred == ICmpPred::Eq {
                        cur == end_off
                    } else {
                        cur != end_off
                    };
                    let cont = if cont_on_true { cmp } else { !cmp };
                    if !cont {
                        t = Some(k);
                        break;
                    }
                    let Some(next) = cur.checked_add(step) else {
                        break;
                    };
                    cur = next;
                }
                t?
            }
            UnrollShape::BottomTested | UnrollShape::BottomTestedHdr { .. } => {
                let tests_next = tested_val == back_v;
                let mut cur = init_off;
                let mut t = None;
                for k in 1..=max_trip {
                    let Some(next) = cur.checked_add(step) else {
                        break;
                    };
                    let cmp_arg = if tests_next { next } else { cur };
                    let cmp = if pred == ICmpPred::Eq {
                        cmp_arg == end_off
                    } else {
                        cmp_arg != end_off
                    };
                    let cont = if cont_on_true { cmp } else { !cmp };
                    if !cont {
                        t = Some(k);
                        break;
                    }
                    cur = next;
                }
                t?
            }
        };
        return Some((
            idx,
            PtrIv {
                base: init_base,
                init_off,
                step,
            },
            trip,
        ));
    }
    None
}

/// Appends `base` (when `off == 0`) or `PtrOffset(base, ConstInt(off))` to `dst_bb`.
pub(super) fn append_ptr_at_offset(
    func: &mut Function,
    dst_bb: BlockId,
    base: ValueId,
    off: i64,
) -> ValueId {
    if off == 0 {
        return base;
    }
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int((off as u64) as u128));
    let cid = func.insts.len() as u32;
    let cv = func.alloc_value(cid, TypeId::I64, ValueFlags::CONST);
    func.append_inst(
        dst_bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: cv,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    let (ps, pl) = func.push_operands(&[base.raw(), cv.raw()]);
    let pid = func.insts.len() as u32;
    let pv = func.alloc_value(pid, TypeId::PTR, ValueFlags::NONE);
    func.append_inst(
        dst_bb,
        Inst {
            op: Opcode::PtrOffset,
            flags: InstFlags::NONE,
            result: pv,
            ops_start: ps,
            ops_len: pl,
            aux: 0,
        },
    );
    pv
}

/// A header with side effects must run on the final iteration, so it can
/// only be folded as a bottom test when the latch just jumps back.
pub(super) fn match_header_test(
    func: &Function,
    cfg: &crate::analysis::CfgInfo,
    loop_set: &rustc_hash::FxHashSet<BlockId>,
    hdr: BlockId,
    hdr_term: InstId,
    empty_latch: Option<BlockId>,
) -> Option<(UnrollShape, BlockId, ValueId, bool)> {
    let hti = func.insts[hdr_term.index()];
    if hti.op != Opcode::Branch {
        return None;
    }
    let hops = func.inst_raw_operands(&hti);
    if hops.len() < 3 {
        return None;
    }
    let (cond, t_bb, f_bb) = (
        ValueId::new(hops[0]),
        BlockId::new(hops[1]),
        BlockId::new(hops[2]),
    );
    let (body0, exit_bb, cont_on_true) =
        if loop_set.contains(&t_bb) && !loop_set.contains(&f_bb) {
            (t_bb, f_bb, true)
        } else if !loop_set.contains(&t_bb) && loop_set.contains(&f_bb) {
            (f_bb, t_bb, false)
        } else {
            return None;
        };
    if body0 == hdr || cfg.preds(body0) != [hdr] {
        return None;
    }
    for iid in func.block_insts(hdr) {
        if iid == hdr_term {
            break;
        }
        let i = &func.insts[iid.index()];
        if matches!(
            i.op,
            Opcode::Store
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::VecMaskedStore
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::SDiv
                | Opcode::UDiv
                | Opcode::SRem
                | Opcode::URem
        ) || (matches!(i.op, Opcode::Load | Opcode::VecMaskedLoad)
            && i.flags.contains(InstFlags::VOLATILE))
        {
            return (empty_latch == Some(body0)).then_some((
                UnrollShape::BottomTestedHdr { body0 }, exit_bb, cond, cont_on_true,
            ));
        }
    }
    Some((UnrollShape::TopTested { body0 }, exit_bb, cond, cont_on_true))
}

/// Inserts `base` (when `off == 0`) or `PtrOffset(base, ConstInt(off))` before `before`.
pub(super) fn insert_ptr_at_offset_before(
    func: &mut Function,
    before: InstId,
    base: ValueId,
    off: i64,
) -> ValueId {
    if off == 0 {
        return base;
    }
    let cv = crate::passes::util::insert_const_int_before(
        func,
        before,
        TypeId::I64,
        (off as u64) as u128,
    );
    let (ps, pl) = func.push_operands(&[base.raw(), cv.raw()]);
    let pid = func.insts.len() as u32;
    let pv = func.alloc_value(pid, TypeId::PTR, ValueFlags::NONE);
    func.insert_inst_before(
        before,
        Inst {
            op: Opcode::PtrOffset,
            flags: InstFlags::NONE,
            result: pv,
            ops_start: ps,
            ops_len: pl,
            aux: 0,
        },
    );
    pv
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        BlockId, CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, TypeId,
        verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::fuzz::diff_check_module;
    use crate::passes::{
        CfgSimplifyPass, DseAdcePass, GvnPass, InstCombinePass, SmallConstLoopUnrollPass,
        SroaMem2RegPass,
    };
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn unrolls_httparse_8byte_pointer_iv_tail_loop_with_empty_break_and_scalarizes_slot() {
        // Models `httparse::parse_headers_iter_uninit` bb178 -> bb183 -> bb182:
        // stores an `i64` word into an 8-byte stack slot, then scans bytes 0..8 using a
        // pointer IV (`slot+1` .. `slot+8`), breaking early on the first zero byte via an
        // empty jump block `b_break -> b_join` carrying the integer index PHI.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "find_zero_byte_8",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let word = b.param(0);
            let s = b.create_slot(8, 8);
            let [b_pre, b_hdr, b_latch, b_break, b_norm, b_join] =
                std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b_pre);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c8 = b.const_int(TypeId::I64, 8);
            let z8 = b.const_int(TypeId::I8, 0);
            let base = b.addr_of_slot(s);
            let init_next = b.ptr_offset(base, c1);
            let end_ptr = b.ptr_offset(base, c8);
            b.store(base, word, 8);
            b.jump(b_hdr);

            b.switch_to_block(b_hdr);
            let (p_next_id, p_next) = b.phi(TypeId::PTR, &[(b_pre, init_next)]);
            let (idx_id, idx) = b.phi(TypeId::I64, &[(b_pre, c0)]);
            let (p_cur_id, p_cur) = b.phi(TypeId::PTR, &[(b_pre, base)]);
            let byte = b.load(p_cur, TypeId::I8, 1);
            let ok = b.icmp(ICmpPred::Ne, byte, z8);
            b.branch(ok, b_latch, b_break);

            b.switch_to_block(b_latch);
            let done = b.icmp(ICmpPred::Eq, p_next, end_ptr);
            let p_adv = b.ptr_offset(p_next, c1);
            let idx_adv = b.add(idx, c1);
            b.add_phi_incoming(p_next_id, b_latch, p_adv);
            b.add_phi_incoming(idx_id, b_latch, idx_adv);
            b.add_phi_incoming(p_cur_id, b_latch, p_next);
            b.branch(done, b_norm, b_hdr);

            b.switch_to_block(b_break);
            b.jump(b_join);

            b.switch_to_block(b_norm);
            b.jump(b_join);

            b.switch_to_block(b_join);
            let (_, res) = b.phi(TypeId::I64, &[(b_break, idx), (b_norm, c8)]);
            b.ret(&[res]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SmallConstLoopUnrollPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let cfg_after = crate::analysis::CfgInfo::compute(f);
        let dom_after = crate::analysis::DomTree::compute(f, &cfg_after);
        let loops_after = crate::analysis::LoopForest::compute(f, &cfg_after, &dom_after);
        assert!(
            loops_after.loops.is_empty(),
            "8-byte pointer-IV loop must be fully unrolled; IR:\n{}",
            wz_ir::print_module(&after)
        );
        let has_slot_load_store = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store));
        assert!(
            !has_slot_load_store,
            "unrolled 8-byte slot must fully scalarize in SROA; IR:\n{}",
            wz_ir::print_module(&after)
        );

        for sample in [
            0x0011_2233_4455_6677u64,
            0x1122_3344_5566_7700u64,
            0x1122_3300_5566_7788u64,
            0x1122_3344_5566_7788u64,
            0u64,
        ] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(sample as i64)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn unrolls_pre_rotate_top_tested_pointer_iv_loop_with_conditional_break_latch() {
        // Models `httparse` 8-byte tail loop BEFORE `LoopRotatePass`:
        // `hdr` tests `icmp.eq ptr_iv, end_ptr` (TopTested -> exit / body),
        // `body` (latch) loads byte, checks `byte != 0`, and branches back to `hdr` or `b_break`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "find_zero_top_tested_8",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let word = b.param(0);
            let s = b.create_slot(8, 8);
            let [b_pre, b_hdr, b_body, b_break, b_norm, b_join] =
                std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b_pre);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c8 = b.const_int(TypeId::I64, 8);
            let z8 = b.const_int(TypeId::I8, 0);
            let base = b.addr_of_slot(s);
            let end_ptr = b.ptr_offset(base, c8);
            b.store(base, word, 8);
            b.jump(b_hdr);

            b.switch_to_block(b_hdr);
            let (p_id, p_iv) = b.phi(TypeId::PTR, &[(b_pre, base)]);
            let (idx_id, idx) = b.phi(TypeId::I64, &[(b_pre, c0)]);
            let done = b.icmp(ICmpPred::Eq, p_iv, end_ptr);
            b.branch(done, b_norm, b_body);

            b.switch_to_block(b_body);
            let byte = b.load(p_iv, TypeId::I8, 1);
            let ok = b.icmp(ICmpPred::Ne, byte, z8);
            let p_next = b.ptr_offset(p_iv, c1);
            let idx_next = b.add(idx, c1);
            b.add_phi_incoming(p_id, b_body, p_next);
            b.add_phi_incoming(idx_id, b_body, idx_next);
            b.branch(ok, b_hdr, b_break);

            b.switch_to_block(b_break);
            b.jump(b_join);

            b.switch_to_block(b_norm);
            b.jump(b_join);

            b.switch_to_block(b_join);
            let (_, res) = b.phi(TypeId::I64, &[(b_break, idx), (b_norm, c8)]);
            b.ret(&[res]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SmallConstLoopUnrollPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let cfg_after = crate::analysis::CfgInfo::compute(f);
        let dom_after = crate::analysis::DomTree::compute(f, &cfg_after);
        let loops_after = crate::analysis::LoopForest::compute(f, &cfg_after, &dom_after);
        assert!(
            loops_after.loops.is_empty(),
            "pre-rotate TopTested pointer-IV loop must unroll; IR:\n{}",
            wz_ir::print_module(&after)
        );
        let has_slot_mem = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .any(|iid| matches!(f.insts[iid.index()].op, Opcode::Load | Opcode::Store));
        assert!(
            !has_slot_mem,
            "unrolled pre-rotate slot must scalarize completely; IR:\n{}",
            wz_ir::print_module(&after)
        );

        for sample in [
            0x0011_2233_4455_6677u64,
            0x1122_3344_5566_7700u64,
            0x1122_3300_5566_7788u64,
            0x1122_3344_5566_7788u64,
            0u64,
        ] {
            diff_check_module(
                &before,
                &after,
                fid,
                &[InterpValue::i64(sample as i64)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
