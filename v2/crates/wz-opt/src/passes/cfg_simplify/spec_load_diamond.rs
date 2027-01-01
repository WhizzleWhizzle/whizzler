//! Speculative same-aligned-word load diamond-to-`Select` conversion for `CfgSimplifyPass`.
//!
//! Converts a diamond `A -> {T, F} -> M` where one arm is empty (`Jump(M)`) and the other arm
//! executes a single non-volatile `Load` (plus up to 3 pure integer/address ops) whose target
//! address `(base, off_b)` lies strictly inside the same aligned memory word already loaded by
//! a non-volatile `Load` at `(base, off_a)` in `A` (with `align_a >= 8` and no intervening
//! memory-clobbering op in `A`).
//!
//! Because `A` has already dereferenced an `align_a`-aligned word containing `[off_b .. off_b + size_b)`,
//! speculating that non-volatile load into `A` cannot cross a page boundary or trap. Collapsing
//! the diamond replaces mispredicting short-circuit filter branches (`r.latency > 500 && r.status >= 400`)
//! with branchless `Select` / `And` -> ARM64 `cmp` + `ccmp` + `cinc`.

use rustc_hash::FxHashSet;
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId};

use super::{
    hoist_inst_before, insert_select_before, is_safe_to_speculate, replace_block_with_unreachable,
    rewrite_to_jump,
};
use crate::analysis::CfgInfo;
use crate::passes::util::{const_int_of, sign_extend_bits};

/// Decomposes `ptr` into `(base, constant_byte_offset)` through up to 4 `PtrOffset` steps.
fn decompose_const_ptr(func: &Function, mut ptr: ValueId) -> (ValueId, i64) {
    let mut off: i64 = 0;
    for _ in 0..4 {
        let Some(meta) = func.value_meta(ptr) else {
            break;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let Some(def) = func.insts.get(meta.def as usize) else {
            break;
        };
        if def.op == Opcode::PtrOffset {
            let ops = func.inst_raw_operands(def);
            if ops.len() >= 2
                && let Some((bits, w)) = const_int_of(func, ValueId::new(ops[1]))
                && let Ok(delta) = i64::try_from(sign_extend_bits(bits, w))
                && let Some(sum) = off.checked_add(delta)
            {
                off = sum;
                ptr = ValueId::new(ops[0]);
                continue;
            }
        }
        break;
    }
    (ptr, off)
}

fn load_byte_size(ty: TypeId, ptr_bytes: u32) -> Option<i64> {
    let sz = ty.byte_size(ptr_bytes)?;
    (1..=16).contains(&sz).then_some(i64::from(sz))
}

fn may_clobber_or_trap(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Store
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::TailCall
            | Opcode::InlineAsm
            | Opcode::InlineAsmBr
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::Trap
            | Opcode::Unreachable
    )
}

/// Collects `(base, word_start, word_end)` intervals already dereferenced by non-volatile
/// `align >= 8` loads in block `a` after the last memory-clobbering instruction.
/// Because `(base + off)` is `>= 8`-byte aligned, `[base + off .. base + off + 8)` cannot
/// cross a hardware page boundary; we additionally reject stack slots whose declared size is
/// smaller than `word_end` so IR-interpreter slot bounds are always respected.
fn collect_proven_words_in_block(func: &Function, a: BlockId, ptr_bytes: u32) -> Vec<(ValueId, i64, i64)> {
    let mut words = Vec::new();
    for iid in func.block_insts(a) {
        let inst = func.insts[iid.index()];
        if may_clobber_or_trap(inst.op) {
            words.clear();
            continue;
        }
        if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) || !inst.result.is_valid() {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            continue;
        }
        let align = u64::from(ops[1]);
        if align < 8 || !align.is_power_of_two() || align > 64 {
            continue;
        }
        let Some(ty) = func.value_type(inst.result) else {
            continue;
        };
        let Some(sz) = load_byte_size(ty, ptr_bytes) else {
            continue;
        };
        let (base, off) = decompose_const_ptr(func, ValueId::new(ops[0]));
        let w_start = off;
        let Some(w_end) = w_start.checked_add(8) else {
            continue;
        };
        if sz > 8 {
            continue;
        }
        // If `base` is a stack slot or global data object, ensure the full 8-byte window fits.
        if let Some(meta) = func.value_meta(base)
            && !meta.flags.contains(ValueFlags::IS_PARAM)
            && let Some(bdef) = func.insts.get(meta.def as usize)
        {
            match bdef.op {
                Opcode::AddrOfSlot => {
                    let Some(&sid) = func.inst_raw_operands(bdef).first() else { continue };
                    let Some(slot) = func.slots.get(sid as usize) else { continue };
                    if w_start < 0 || (w_end as u64) > u64::from(slot.size) {
                        continue;
                    }
                }
                Opcode::AddrOfGlobal => continue,
                _ => {}
            }
        }
        words.push((base, w_start, w_end));
    }
    words
}

fn is_load_proven_safe(
    func: &Function,
    inst: &Inst,
    proven: &[(ValueId, i64, i64)],
    ptr_bytes: u32,
) -> bool {
    if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) || !inst.result.is_valid() {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let Some(ty) = func.value_type(inst.result) else {
        return false;
    };
    let Some(sz) = load_byte_size(ty, ptr_bytes) else {
        return false;
    };
    let (base, off) = decompose_const_ptr(func, ValueId::new(ops[0]));
    let Some(end) = off.checked_add(sz) else {
        return false;
    };
    proven.iter().any(|&(pb, ws, we)| pb == base && off >= ws && end <= we)
}

/// Inspects an arm `bb` for `Jump(target)` preceded by `<= 4` instructions consisting of pure
/// speculatable ops plus at most one proven-same-word non-volatile `Load`.
fn inspect_arm(
    func: &Function,
    bb: BlockId,
    proven: &[(ValueId, i64, i64)],
    ptr_bytes: u32,
) -> Option<(Vec<InstId>, InstId, BlockId, bool)> {
    let insts: Vec<InstId> = func.block_insts(bb).collect();
    let &last = insts.last()?;
    let last_inst = func.insts[last.index()];
    if last_inst.op != Opcode::Jump {
        return None;
    }
    let target = BlockId::new(*func.inst_raw_operands(&last_inst).first()?);
    let body = &insts[..insts.len() - 1];
    if body.len() > 4 {
        return None;
    }
    let mut loads = 0usize;
    for &iid in body {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi || inst.op.is_eh_pad() {
            return None;
        }
        if inst.op == Opcode::Load {
            if loads > 0 || !is_load_proven_safe(func, &inst, proven, ptr_bytes) {
                return None;
            }
            loads += 1;
        } else if !is_safe_to_speculate(func, &inst) {
            return None;
        }
    }
    Some((body.to_vec(), last, target, loads > 0))
}

/// Converts diamonds `A -> {T, F} -> M` where one arm is empty and the other executes a
/// proven-same-aligned-word non-volatile load (plus up to 3 pure ops) into `Select`.
pub(super) fn run(
    func: &mut Function,
    module: Option<&Module>,
    shared_cfg: &mut Option<CfgInfo>,
    ptr_bytes: u32,
    dirty_vr: &mut FxHashSet<ValueId>,
    dirty_bw: &mut FxHashSet<BlockId>,
) -> bool {
    if super::cond_rmw::run(func, module, shared_cfg, ptr_bytes, dirty_vr, dirty_bw) {
        return true;
    }
    let num_blocks = func.blocks.len();
    if num_blocks < 4 {
        return false;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let mut changed = false;
    let mut touched = vec![false; num_blocks];

    for ai in 0..num_blocks {
        if touched[ai] {
            continue;
        }
        let a = BlockId::from_usize(ai);
        if !cfg.is_reachable(a) || func.blocks[ai].cold {
            continue;
        }
        let a_last = func.blocks[ai].last_inst;
        if !a_last.is_valid() {
            continue;
        }
        let a_term = func.insts[a_last.index()];
        if a_term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&a_term);
        if tops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(tops[0]);
        let t_bb = BlockId::new(tops[1]);
        let f_bb = BlockId::new(tops[2]);
        if t_bb == f_bb
            || t_bb == a
            || f_bb == a
            || t_bb.index() == 0
            || f_bb.index() == 0
            || t_bb.index() >= num_blocks
            || f_bb.index() >= num_blocks
            || touched[t_bb.index()]
            || touched[f_bb.index()]
            || func.blocks[t_bb.index()].cold
            || func.blocks[f_bb.index()].cold
        {
            continue;
        }
        if cfg.preds(t_bb) != [a] || cfg.preds(f_bb) != [a] {
            continue;
        }
        // Skip heavily skewed branches where short-circuiting avoids real work.
        if crate::passes::pgo_util::is_pgo_skewed_branch(func, a, t_bb, f_bb) {
            continue;
        }

        let proven = collect_proven_words_in_block(func, a, ptr_bytes);
        if proven.is_empty() {
            continue;
        }
        let Some((t_body, t_jump, m_t, t_load)) = inspect_arm(func, t_bb, &proven, ptr_bytes) else {
            continue;
        };
        let Some((f_body, f_jump, m_f, f_load)) = inspect_arm(func, f_bb, &proven, ptr_bytes) else {
            continue;
        };
        // Require at least one proven load (pure diamonds are handled by convert_tiny_diamonds_to_select)
        // and one empty arm (short-circuit `&&` / `||` shape).
        if !(t_load ^ f_load) || (!t_body.is_empty() && !f_body.is_empty()) {
            continue;
        }
        if m_t != m_f
            || m_t == a
            || m_t == t_bb
            || m_t == f_bb
            || m_t.index() == 0
            || m_t.index() >= num_blocks
            || touched[m_t.index()]
        {
            continue;
        }
        let m_bb = m_t;
        // Skip if `M` ends in a Branch driven by a merged boolean Phi (leave short-circuit
        // control-flow branches for branch threading; target value-producing counts/selects).
        let m_phis: Vec<InstId> = func
            .block_insts(m_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        if m_phis.is_empty() || m_phis.len() > 2 {
            continue;
        }
        let phis_ok = m_phis.iter().all(|&pid| {
            func.value_type(func.insts[pid.index()].result)
                .is_some_and(|ty| ty.is_valid() && !ty.is_void() && !ty.is_token())
        });
        if !phis_ok {
            continue;
        }
        let m_last = func.blocks[m_bb.index()].last_inst;
        if m_last.is_valid() && func.insts[m_last.index()].op == Opcode::Branch {
            let bcond = ValueId::new(func.inst_raw_operands(&func.insts[m_last.index()])[0]);
            if m_phis.iter().any(|&pid| func.insts[pid.index()].result == bcond) {
                continue;
            }
        }

        touched[ai] = true;
        touched[t_bb.index()] = true;
        touched[f_bb.index()] = true;
        touched[m_bb.index()] = true;

        for &iid in t_body.iter().chain(f_body.iter()) {
            hoist_inst_before(func, iid, a_last, dirty_vr);
        }
        for &phi_id in &m_phis {
            let phi_inst = func.insts[phi_id.index()];
            let phi_ty = func.values[phi_inst.result.index()].ty;
            let mut t_val = ValueId::INVALID;
            let mut f_val = ValueId::INVALID;
            let mut new_words = Vec::new();
            func.for_each_phi_incoming(&phi_inst, |p, v| {
                if p == t_bb {
                    t_val = v;
                } else if p == f_bb {
                    f_val = v;
                } else {
                    new_words.push(p.raw());
                    new_words.push(v.raw());
                }
            });
            debug_assert!(t_val.is_valid() && f_val.is_valid());
            let merged_val = if t_val == f_val {
                t_val
            } else {
                insert_select_before(func, a_last, phi_ty, cond, t_val, f_val)
            };
            new_words.push(a.raw());
            new_words.push(merged_val.raw());
            let (ops_start, ops_len) = func.push_operands(&new_words);
            func.insts[phi_id.index()].ops_start = ops_start;
            func.insts[phi_id.index()].ops_len = ops_len;
        }
        rewrite_to_jump(func, a, a_last, m_bb, dirty_bw);
        replace_block_with_unreachable(func, t_bb, t_jump, dirty_bw);
        replace_block_with_unreachable(func, f_bb, f_jump, dirty_bw);
        changed = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use crate::passes::cfg_simplify::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    fn build_diamond_module(first_align: u32) -> (wz_ir::Module, wz_ir::FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "filter_pair",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a_in = fb.param(0);
            let b_in = fb.param(1);
            let slot = fb.create_slot(8, 8);
            let entry = fb.create_block();
            let t_bb = fb.create_block();
            let f_bb = fb.create_block();
            let m_bb = fb.create_block();

            fb.switch_to_block(entry);
            let p0 = fb.addr_of_slot(slot);
            let c4 = fb.const_int(TypeId::I64, 4);
            let p4 = fb.ptr_offset(p0, c4);
            fb.store(p0, a_in, 4);
            fb.store(p4, b_in, 4);
            let v0 = fb.load_with_flags(p0, TypeId::I32, first_align, InstFlags::NONE);
            let zero = fb.const_int(TypeId::I32, 0);
            let k500 = fb.const_int(TypeId::I32, 500);
            let c1 = fb.icmp(ICmpPred::Sgt, v0, k500);
            fb.branch(c1, t_bb, f_bb);

            fb.switch_to_block(t_bb);
            let v1 = fb.load_with_flags(p4, TypeId::I32, 4, InstFlags::NONE);
            let k400 = fb.const_int(TypeId::I32, 400);
            let c2 = fb.icmp(ICmpPred::Sge, v1, k400);
            let z2 = fb.cast(Opcode::ZExt, c2, TypeId::I32);
            fb.jump(m_bb);

            fb.switch_to_block(f_bb);
            fb.jump(m_bb);

            fb.switch_to_block(m_bb);
            let (_, res) = fb.phi(TypeId::I32, &[(t_bb, z2), (f_bb, zero)]);
            fb.ret(&[res]);
            fb.finish();
        }
        (mb.finish(), fid)
    }

    #[test]
    fn speculates_same_aligned_word_load_diamond_and_rejects_narrow_align() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CfgSimplifyPass);

        let (m_ok, fid_ok) = build_diamond_module(8);
        verify_module(&m_ok).unwrap();
        for (a, b) in [(499, 500), (501, 399), (501, 400), (900, 450)] {
            let after = crate::fuzz::diff_check_pipeline(
                &m_ok,
                &pipe,
                fid_ok,
                &[InterpValue::i32(a), InterpValue::i32(b)],
                InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid_ok).unwrap();
            let has_select = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                .any(|iid| f.insts[iid.index()].op == Opcode::Select);
            assert!(has_select, "align>=8 diamond must collapse to Select");
        }

        // Negative: align=4 does not prove `[off+4..off+8)` lies in the same aligned word.
        let (m_no, fid_no) = build_diamond_module(4);
        verify_module(&m_no).unwrap();
        let after_no = crate::fuzz::diff_check_pipeline(
            &m_no,
            &pipe,
            fid_no,
            &[InterpValue::i32(501), InterpValue::i32(400)],
            InterpConfig::default(),
        )
        .unwrap();
        let f_no = after_no.defined_func(fid_no).unwrap();
        let has_select_no = (0..f_no.blocks.len())
            .flat_map(|bi| f_no.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| f_no.insts[iid.index()].op == Opcode::Select);
        assert!(!has_select_no, "align=4 must NOT speculate second word load");
    }
}
