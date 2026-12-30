//! Late `-O3` pass (post-`fp_loops` and post-`SlpVectorizePass`) that splits remaining scalar
//! 2D indexed `PtrOffset(inv_base, Shl(Add(non_const_inv, var), s))` (`1 <= s <= 3`) in
//! innermost loops and hoists the invariant row base pointer into the preheader.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags, ValueId};
use wz_target::OptLevel;

use crate::analysis::LoopInfo;
use crate::passes::util::{const_int_of, insert_const_int_before};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    cfg_has_rpo_back_edge,
};

/// Hoists invariant 2D row base pointers out of innermost scalar loops after `fp_loops` and SLP.
pub(crate) struct Hoist2dRowPtrsPass;

impl FunctionPass for Hoist2dRowPtrsPass {
    fn name(&self) -> &'static str {
        "hoist-2d-row-ptrs"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg_opt: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg_opt.level != OptLevel::Aggressive
            || crate::optimize_for_size(cfg_opt.level)
            || func.blocks.len() < 3
            || !cfg_has_rpo_back_edge(analyses.cfg(func))
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let loops = analyses.loop_forest(func).clone();
        if loops.loops.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut changed = false;
        for lp in &loops.loops {
            if !lp.children.is_empty() || func.blocks[lp.header.index()].cold {
                continue;
            }
            let Some(ph) = lp.preheader else {
                continue;
            };
            let ph_term = func.blocks[ph.index()].last_inst;
            if !ph_term.is_valid() {
                continue;
            }
            let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
            if try_hoist_2d_row_ptrs(func, lp, ph_term, &loop_blocks) {
                changed = true;
            }
        }
        if cfg_opt.target.target.arch == wz_target::Arch::AArch64
            && func.blocks.len() >= 4
            && func.insts.iter().any(|i| i.op == Opcode::FMul)
        {
            if changed {
                analyses.invalidate(PreservedAnalyses::CFG_ONLY);
                let _ = crate::passes::GvnPass.run(func, _module, cfg_opt, analyses);
            }
            if crate::pipeline::fp_loops::wavefront::run(func) {
                func.recompute_cfg();
                return Ok(PreservedAnalyses::NONE);
            }
        }
        Ok(if changed {
            PreservedAnalyses::CFG_ONLY
        } else {
            PreservedAnalyses::ALL
        })
    }
}

/// Splits 2D indexed `PtrOffset(inv_base, Shl(Add(non_const_inv, var), s))` (`1 <= s <= 3`)
/// in innermost loops into `PtrOffset(PtrOffset(inv_base, Shl(non_const_inv, s)), Shl(var, s))`,
/// hoisting the row base pointer into the preheader (`(a + b) << s == (a << s) + (b << s)` mod 2^64).
pub(crate) fn try_hoist_2d_row_ptrs(
    func: &mut Function,
    lp: &LoopInfo,
    ph_term: InstId,
    loop_blocks: &FxHashSet<BlockId>,
) -> bool {
    if !lp.children.is_empty() || !ph_term.is_valid() {
        return false;
    }
    let is_inv = |f: &Function, v: ValueId| -> bool {
        f.value_meta(v).is_some_and(|m| {
            m.flags.contains(ValueFlags::IS_PARAM)
                || !loop_blocks.contains(&f.inst_links[m.def as usize].block)
        })
    };
    let mut cands: Vec<(BlockId, InstId, ValueId, ValueId, ValueId, u128, i32)> = Vec::new();
    let mut distinct_rows: Vec<(ValueId, ValueId, u128)> = Vec::new();
    let peel_const_add_sub = |f: &Function, v: ValueId| -> (ValueId, i64) {
        let Some(m) = f.value_meta(v) else {
            return (v, 0);
        };
        if m.flags.contains(ValueFlags::IS_PARAM) || f.value_type(v) != Some(TypeId::I64) {
            return (v, 0);
        }
        let inst = f.insts[m.def as usize];
        if !matches!(inst.op, Opcode::Add | Opcode::Sub) {
            return (v, 0);
        }
        let ops = f.inst_raw_operands(&inst);
        if ops.len() < 2 {
            return (v, 0);
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if let Some((c, 64)) = const_int_of(f, b) {
            let sc = c as i64;
            let disp = if inst.op == Opcode::Add { sc } else { sc.wrapping_neg() };
            return (a, disp);
        }
        if inst.op == Opcode::Add
            && let Some((c, 64)) = const_int_of(f, a)
        {
            return (b, c as i64);
        }
        (v, 0)
    };
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::PtrOffset {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let base = ValueId::new(ops[0]);
            let off = ValueId::new(ops[1]);
            if !is_inv(func, base) || is_inv(func, off) {
                continue;
            }
            let (shl_v, byte_disp0) = peel_const_add_sub(func, off);
            let Some(om) = func.value_meta(shl_v) else { continue };
            if om.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let oinst = func.insts[om.def as usize];
            if oinst.op != Opcode::Shl {
                continue;
            }
            let oops = func.inst_raw_operands(&oinst);
            if oops.len() < 2 {
                continue;
            }
            let raw_idx = ValueId::new(oops[0]);
            let Some((s, 64)) = const_int_of(func, ValueId::new(oops[1])) else {
                continue;
            };
            if !(1..=3).contains(&s) || is_inv(func, raw_idx) {
                continue;
            }
            let (idx, elem_disp) = peel_const_add_sub(func, raw_idx);
            let Some(elem_bytes) = elem_disp.checked_shl(s as u32) else {
                continue;
            };
            let Some(total_disp64) = byte_disp0.checked_add(elem_bytes) else {
                continue;
            };
            let Ok(total_disp) = i32::try_from(total_disp64) else {
                continue;
            };
            if is_inv(func, idx) {
                continue;
            }
            let Some(im) = func.value_meta(idx) else { continue };
            if im.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let iinst = func.insts[im.def as usize];
            if iinst.op != Opcode::Add || func.value_type(idx) != Some(TypeId::I64) {
                continue;
            }
            let iops = func.inst_raw_operands(&iinst);
            if iops.len() < 2 {
                continue;
            }
            let (a, b) = (ValueId::new(iops[0]), ValueId::new(iops[1]));
            let (inv, var) = if is_inv(func, a) && !is_inv(func, b) && const_int_of(func, a).is_none() {
                (a, b)
            } else if is_inv(func, b) && !is_inv(func, a) && const_int_of(func, b).is_none() {
                (b, a)
            } else {
                continue;
            };
            let key = (base, inv, s);
            if !distinct_rows.contains(&key) {
                if distinct_rows.len() >= 4 {
                    continue;
                }
                distinct_rows.push(key);
            }
            cands.push((bb, iid, base, inv, var, s, total_disp));
        }
    }
    if cands.is_empty() {
        return false;
    }
    let insert_bin = |f: &mut Function, before: InstId, op: Opcode, ty: TypeId, a: ValueId, b: ValueId| -> ValueId {
        let res = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
        let (ops_start, ops_len) = f.push_operands(&[a.raw(), b.raw()]);
        let id = f.insert_inst_before(
            before,
            Inst { op, flags: InstFlags::NONE, aux: 0, result: res, ops_start, ops_len },
        );
        f.values[res.index()].def = id.raw();
        res
    };
    let mut row_ptrs: FxHashMap<(ValueId, ValueId, u128), ValueId> = FxHashMap::default();
    for (base, inv, s) in distinct_rows {
        let sc = insert_const_int_before(func, ph_term, TypeId::I64, s);
        let inv_bytes = insert_bin(func, ph_term, Opcode::Shl, TypeId::I64, inv, sc);
        let row_ptr = insert_bin(func, ph_term, Opcode::PtrOffset, TypeId::PTR, base, inv_bytes);
        row_ptrs.insert((base, inv, s), row_ptr);
    }
    let mut var_shifts: FxHashMap<(BlockId, ValueId, u128), ValueId> = FxHashMap::default();
    let mut base_var_ptrs: FxHashMap<(BlockId, ValueId, ValueId), ValueId> = FxHashMap::default();
    for (bb, iid, base, inv, var, s, disp) in cands {
        let row_ptr = row_ptrs[&(base, inv, s)];
        let var_bytes = if let Some(&existing) = var_shifts.get(&(bb, var, s)) {
            existing
        } else {
            let sc = insert_const_int_before(func, iid, TypeId::I64, s);
            let vb = insert_bin(func, iid, Opcode::Shl, TypeId::I64, var, sc);
            var_shifts.insert((bb, var, s), vb);
            vb
        };
        if disp == 0 {
            let (ops_start, ops_len) = func.push_operands(&[row_ptr.raw(), var_bytes.raw()]);
            func.insts[iid.index()].ops_start = ops_start;
            func.insts[iid.index()].ops_len = ops_len;
            base_var_ptrs
                .entry((bb, row_ptr, var_bytes))
                .or_insert(func.insts[iid.index()].result);
        } else {
            let base_var = if let Some(&existing) = base_var_ptrs.get(&(bb, row_ptr, var_bytes)) {
                existing
            } else {
                let p = insert_bin(func, iid, Opcode::PtrOffset, TypeId::PTR, row_ptr, var_bytes);
                base_var_ptrs.insert((bb, row_ptr, var_bytes), p);
                p
            };
            let disp_c =
                insert_const_int_before(func, iid, TypeId::I64, u128::from(disp as i64 as u64));
            let (ops_start, ops_len) = func.push_operands(&[base_var.raw(), disp_c.raw()]);
            func.insts[iid.index()].ops_start = ops_start;
            func.insts[iid.index()].ops_len = ops_len;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::Hoist2dRowPtrsPass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{ICmpPred, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn hoists_2d_row_base_pointers_out_of_inner_dot_loop() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "dot_rows",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        let entry;
        let hdr;
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let row_i = fb.param(1);
            let row_j = fb.param(2);
            let n = fb.param(3);
            entry = fb.create_block();
            hdr = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let zf = fb.const_float_bits(TypeId::F64, u128::from(0.0f64.to_bits()));
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (k_id, k) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (s_id, s) = fb.phi(TypeId::F64, &[(entry, zf)]);
            let idx1 = fb.add(row_i, k);
            let off1 = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, idx1, c3);
            let p1 = fb.ptr_offset(base, off1);
            let v1 = fb.load(p1, TypeId::F64, 8);
            let idx2 = fb.add(row_j, k);
            let off2 = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, idx2, c3);
            let p2 = fb.ptr_offset(base, off2);
            let v2 = fb.load(p2, TypeId::F64, 8);
            let prod = fb.binop(Opcode::FMul, wz_ir::InstFlags::NONE, v1, v2);
            let s2 = fb.binop(Opcode::FAdd, wz_ir::InstFlags::NONE, s, prod);
            let k2 = fb.add(k, c1);
            fb.add_phi_incoming(k_id, hdr, k2);
            fb.add_phi_incoming(s_id, hdr, s2);
            let more = fb.icmp(ICmpPred::Slt, k2, n);
            fb.branch(more, hdr, exit);
            fb.switch_to_block(exit);
            fb.ret(&[s2]);
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        Hoist2dRowPtrsPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let pre_ptr_offsets = f
            .block_insts(entry)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::PtrOffset)
            .count();
        assert_eq!(pre_ptr_offsets, 2, "both row_i and row_j base pointers must hoist into preheader");
    }

    #[test]
    fn hoists_2d_row_base_with_constant_stencil_offsets() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "stencil_row",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::F64],
            CallingConv::Rust,
        );
        let entry;
        let hdr;
        {
            let mut fb = mb.build_function(fid);
            let base = fb.param(0);
            let row = fb.param(1);
            let n = fb.param(2);
            entry = fb.create_block();
            hdr = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c64 = fb.const_int(TypeId::I64, 64);
            let zf = fb.const_float_bits(TypeId::F64, u128::from(0.0f64.to_bits()));
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (x_id, x) = fb.phi(TypeId::I64, &[(entry, c1)]);
            let (s_id, s) = fb.phi(TypeId::F64, &[(entry, zf)]);
            let p = fb.add(row, x);
            let p_r = fb.add(p, c1);
            let p_u = fb.sub(p, c64);
            let o_r = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, p_r, c3);
            let o_u = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, p_u, c3);
            let ptr_r = fb.ptr_offset(base, o_r);
            let ptr_u = fb.ptr_offset(base, o_u);
            let v_r = fb.load(ptr_r, TypeId::F64, 8);
            let v_u = fb.load(ptr_u, TypeId::F64, 8);
            let sum = fb.binop(Opcode::FAdd, wz_ir::InstFlags::NONE, s, v_r);
            let sum2 = fb.binop(Opcode::FAdd, wz_ir::InstFlags::NONE, sum, v_u);
            let x2 = fb.add(x, c1);
            fb.add_phi_incoming(x_id, hdr, x2);
            fb.add_phi_incoming(s_id, hdr, sum2);
            let more = fb.icmp(ICmpPred::Slt, x2, n);
            fb.branch(more, hdr, exit);
            fb.switch_to_block(exit);
            fb.ret(&[sum2]);
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        Hoist2dRowPtrsPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let pre_ptr_offsets = f
            .block_insts(entry)
            .filter(|&iid| f.insts[iid.index()].op == Opcode::PtrOffset)
            .count();
        assert_eq!(pre_ptr_offsets, 1, "row base pointer must hoist for stencil +/- offsets");
        let hdr_adds_row = f.block_insts(hdr).any(|iid| {
            let i = f.insts[iid.index()];
            i.op == Opcode::PtrOffset && f.inst_raw_operands(&i)[0] == f.params[0].raw()
        });
        assert!(!hdr_adds_row, "inner loop loads must reuse hoisted row_ptr, not raw base");
    }
}
