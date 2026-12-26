//! x86-64 SIMD loop-vectorization configuration, `VecSDot` (`pmaddwd`/`vpmaddwd`)
//! widening accumulation, AVX2 `V256` elementwise-map support, and `x86-64-v3`
//! multiversion eligibility probing for [`super::SimdLoopVecPass`].

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, InstFlags, LaneType, Module, Opcode, TypeId, ValueId, VecWidth};
use wz_target::{Arch, CpuFeatures, OptLevel, TargetSpec};

use super::{
    ElemMapPlan, LaneNode, WideAccTerm, WideTerm, analyze_elem_map, analyze_fused_map_wide_reduce,
    analyze_widening_reduction, append_const_int, append_val_inst, append_void_inst,
    eval_lane_dag_pair, eval_lane_dag_quad, has_simd_loop_candidate,
};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

/// Returns `true` iff `target` is x86-64 with AVX2 statically enabled.
#[inline]
pub(super) fn target_supports_avx2(target: &TargetSpec) -> bool {
    target.arch == Arch::X86_64
        && matches!(target.features, CpuFeatures::X86_64(f) if f.supports_avx2())
}

/// Parameterized vector geometry for widening (`i16 -> i32`) reductions and fused
/// producer-consumer SIMD loops across ARM64 NEON and x86-64 SSE2/AVX2.
#[derive(Clone, Copy, Debug)]
pub(super) struct WideVecConfig {
    pub(super) vty_elem: TypeId,
    pub(super) vty_wide: TypeId,
    pub(super) elem_bytes: u64,
    pub(super) lanes: u64,
    /// Number of vector chunks per main-loop iteration.
    pub(super) unroll: u64,
    /// Lockstep load/store group size (`4` for ARM64 `ldp/stp` quad, `2` for pair, `1` for single).
    pub(super) group_size: usize,
    /// Independent vector accumulator streams per output.
    pub(super) streams: usize,
    /// Emit signed `i16` `Opcode::VecSDot` (`pmaddwd`/`vpmaddwd`) instead of `SExt+Mul+Add`.
    pub(super) use_sdot_i16: bool,
}

impl WideVecConfig {
    pub(super) fn supports_fused(target: &TargetSpec) -> bool {
        matches!(target.arch, Arch::AArch64 | Arch::X86_64)
    }

    pub(super) fn for_wide_reduce(target: &TargetSpec, n_acc: usize) -> Option<Self> {
        match target.arch {
            Arch::AArch64 => {
                // Unroll 8× (64 i16 elements = 128B = 2 cache lines/iter) for 1..=2 accumulators,
                // 2× (16 i16 elements = 32B/iter) for 3..=4.
                let unroll = if n_acc <= 2 { 8 } else { 2 };
                let group_size = if unroll % 4 == 0 { 4 } else { 2 };
                // 1 output -> 4 streams (8 NEON regs), 2 outputs -> 2 streams each (8 NEON regs).
                let streams = match n_acc {
                    1 => 4,
                    2 => 2,
                    _ => 1,
                };
                Some(Self {
                    vty_elem: TypeId::vec(VecWidth::V128, LaneType::I16),
                    vty_wide: TypeId::vec(VecWidth::V256, LaneType::I32),
                    elem_bytes: 2,
                    lanes: 8,
                    unroll,
                    group_size,
                    streams,
                    use_sdot_i16: false,
                })
            }
            Arch::X86_64 => {
                let width = if target_supports_avx2(target) {
                    VecWidth::V256
                } else {
                    VecWidth::V128
                };
                let lanes = u64::from(width.bytes()) / 2;
                let unroll = if n_acc <= 2 { 4 } else { 2 };
                let group_size = 2;
                let streams = if n_acc == 1 { 2 } else { 1 };
                Some(Self {
                    vty_elem: TypeId::vec(width, LaneType::I16),
                    vty_wide: TypeId::vec(width, LaneType::I32),
                    elem_bytes: 2,
                    lanes,
                    unroll,
                    group_size,
                    streams,
                    use_sdot_i16: true,
                })
            }
        }
    }

    pub(super) fn for_fused_map_reduce(
        target: &TargetSpec,
        n_acc: usize,
        chunk_size: Option<u64>,
    ) -> Option<Self> {
        match target.arch {
            Arch::AArch64 => {
                let lanes = 8u64;
                // 4-vector (32 × i16 = 64B) groups keep peak live NEON regs in 18..22 (zero spills)
                // and emit back-to-back `ldp q, q; ldp q, q` and `stp q, q; stp q, q`.
                let unroll = match chunk_size {
                    Some(c) if c >= 32 && c % 32 == 0 => 4u64,
                    Some(c) if c >= 16 && c % 16 == 0 => 2u64,
                    None => 4u64,
                    _ => return None,
                };
                let group_size = if unroll % 4 == 0 { 4 } else { 2 };
                let streams = match n_acc {
                    1 => {
                        if group_size == 4 {
                            4
                        } else {
                            2
                        }
                    }
                    2 => 2,
                    _ => 1,
                };
                Some(Self {
                    vty_elem: TypeId::vec(VecWidth::V128, LaneType::I16),
                    vty_wide: TypeId::vec(VecWidth::V256, LaneType::I32),
                    elem_bytes: 2,
                    lanes,
                    unroll,
                    group_size,
                    streams,
                    use_sdot_i16: false,
                })
            }
            Arch::X86_64 => {
                let (width, lanes, unroll) = if target_supports_avx2(target) {
                    let u = match chunk_size {
                        Some(c) if c >= 32 && c % 32 == 0 => 2u64,
                        Some(c) if c >= 16 && c % 16 == 0 => 1u64,
                        None => 2u64,
                        _ => return None,
                    };
                    (VecWidth::V256, 16u64, u)
                } else {
                    let u = match chunk_size {
                        Some(c) if c >= 16 && c % 16 == 0 => 2u64,
                        Some(c) if c >= 8 && c % 8 == 0 => 1u64,
                        None => 2u64,
                        _ => return None,
                    };
                    (VecWidth::V128, 8u64, u)
                };
                let group_size = unroll as usize;
                let streams = if n_acc == 1 && unroll >= 2 { 2 } else { 1 };
                Some(Self {
                    vty_elem: TypeId::vec(width, LaneType::I16),
                    vty_wide: TypeId::vec(width, LaneType::I32),
                    elem_bytes: 2,
                    lanes,
                    unroll,
                    group_size,
                    streams,
                    use_sdot_i16: true,
                })
            }
        }
    }
}

/// Returns `true` iff every accumulator term is signed (`SExt`), which is required for
/// x86-64 `pmaddwd`/`vpmaddwd` (`Opcode::VecSDot` on `I16`).
pub(super) fn wide_accs_signed_only(accs: &[WideAccTerm]) -> bool {
    accs.iter().all(|acc| match acc.term {
        WideTerm::MulExt { signed, .. } | WideTerm::Ext { signed, .. } => signed,
    })
}

/// Emits one signed `i16 -> i32` `VecSDot` accumulation (`pmaddwd`/`vpmaddwd`), using the
/// 3-operand accumulating form for `Add` and 2-operand `VecSDot` + `Sub` for `Sub`.
pub(super) fn emit_wide_sdot_accum(
    func: &mut Function,
    bb: BlockId,
    vty_wide: TypeId,
    is_sub: bool,
    cur_acc: ValueId,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    if !is_sub {
        append_val_inst(
            func,
            bb,
            Opcode::VecSDot,
            InstFlags::NONE,
            vty_wide,
            &[cur_acc.raw(), lhs.raw(), rhs.raw()],
            0,
        )
    } else {
        let prod = append_val_inst(
            func,
            bb,
            Opcode::VecSDot,
            InstFlags::NONE,
            vty_wide,
            &[lhs.raw(), rhs.raw()],
            0,
        );
        append_val_inst(
            func,
            bb,
            Opcode::Sub,
            InstFlags::NONE,
            vty_wide,
            &[cur_acc.raw(), prod.raw()],
            0,
        )
    }
}

pub(super) fn emit_wide_accum_from_vals(
    func: &mut Function,
    bb: BlockId,
    vcfg: WideVecConfig,
    ones_v: Option<ValueId>,
    accs: &[WideAccTerm],
    vals: &[ValueId],
    cur_accs: &mut [ValueId],
) {
    let vty_wide = vcfg.vty_wide;
    if vcfg.use_sdot_i16 {
        for (ai, acc) in accs.iter().enumerate() {
            match acc.term {
                WideTerm::MulExt {
                    signed: true,
                    lhs,
                    rhs,
                } => {
                    cur_accs[ai] = emit_wide_sdot_accum(
                        func,
                        bb,
                        vty_wide,
                        acc.is_sub,
                        cur_accs[ai],
                        vals[lhs],
                        vals[rhs],
                    );
                }
                WideTerm::Ext { signed: true, src } => {
                    let ones = ones_v.expect("ones_v must be pre-splatted for Ext + use_sdot_i16");
                    cur_accs[ai] = emit_wide_sdot_accum(
                        func,
                        bb,
                        vty_wide,
                        acc.is_sub,
                        cur_accs[ai],
                        vals[src],
                        ones,
                    );
                }
                WideTerm::MulExt { signed: false, .. } | WideTerm::Ext { signed: false, .. } => {
                    unreachable!("unsigned wide reduction must not enter use_sdot_i16 path");
                }
            }
        }
        return;
    }

    let mut ext_cache: FxHashMap<(bool, usize), ValueId> = FxHashMap::default();
    let get_ext = |func: &mut Function,
                   ext_cache: &mut FxHashMap<(bool, usize), ValueId>,
                   signed: bool,
                   node_idx: usize|
     -> ValueId {
        if let Some(&v) = ext_cache.get(&(signed, node_idx)) {
            return v;
        }
        let op = if signed { Opcode::SExt } else { Opcode::ZExt };
        let v = append_val_inst(
            func,
            bb,
            op,
            InstFlags::NONE,
            vty_wide,
            &[vals[node_idx].raw()],
            0,
        );
        ext_cache.insert((signed, node_idx), v);
        v
    };

    for (ai, acc) in accs.iter().enumerate() {
        let term_v = match acc.term {
            WideTerm::MulExt { signed, lhs, rhs } => {
                let e1 = get_ext(func, &mut ext_cache, signed, lhs);
                let e2 = get_ext(func, &mut ext_cache, signed, rhs);
                append_val_inst(
                    func,
                    bb,
                    Opcode::Mul,
                    InstFlags::NONE,
                    vty_wide,
                    &[e1.raw(), e2.raw()],
                    0,
                )
            }
            WideTerm::Ext { signed, src } => get_ext(func, &mut ext_cache, signed, src),
        };
        let aop = if acc.is_sub { Opcode::Sub } else { Opcode::Add };
        cur_accs[ai] = append_val_inst(
            func,
            bb,
            aop,
            InstFlags::NONE,
            vty_wide,
            &[cur_accs[ai].raw(), term_v.raw()],
            0,
        );
    }
}

/// Returns `true` iff every node in `p` lowers natively to AVX2 `V256` in `wz-x86_64`
/// without multi-scratch fallback sequences (keeping `i8`/`i64` `Mul` at `V128`).
pub(super) fn elem_map_supports_v256(p: &ElemMapPlan) -> bool {
    if !matches!(
        p.lane_ty,
        LaneType::I8 | LaneType::I16 | LaneType::I32 | LaneType::I64
    ) {
        return false;
    }
    p.nodes.iter().all(|n| match *n {
        LaneNode::Load { .. }
        | LaneNode::Const(_)
        | LaneNode::Invariant(_)
        | LaneNode::CmpSelect { .. } => true,
        LaneNode::BinOp { op, .. } => match op {
            Opcode::Add | Opcode::Sub | Opcode::And | Opcode::Or | Opcode::Xor => true,
            Opcode::Mul => matches!(p.lane_ty, LaneType::I16 | LaneType::I32),
            _ => false,
        },
    })
}

/// Vector geometry for `emit_elem_map` across ARM64 NEON (`V128`), x86-64 AVX2 (`V256`),
/// and x86-64 baseline SSE2 (`V128`).
#[derive(Clone, Copy, Debug)]
pub(super) struct ElemMapVecConfig {
    pub(super) width: VecWidth,
    pub(super) vec_bytes: u64,
    pub(super) lanes: u64,
    pub(super) unroll: u64,
    pub(super) group_size: usize,
}

impl ElemMapVecConfig {
    pub(super) fn for_plan(target: &TargetSpec, p: &ElemMapPlan) -> Self {
        match target.arch {
            Arch::X86_64 => {
                if target_supports_avx2(target) && elem_map_supports_v256(p) {
                    let unroll = if p.bases.len() <= 5 { 4 } else { 2 };
                    Self {
                        width: VecWidth::V256,
                        vec_bytes: 32,
                        lanes: 32 / p.elem_bytes,
                        unroll,
                        group_size: if unroll % 4 == 0 { 4 } else { 2 },
                    }
                } else {
                    Self {
                        width: VecWidth::V128,
                        vec_bytes: 16,
                        lanes: 16 / p.elem_bytes,
                        unroll: 4,
                        group_size: 4,
                    }
                }
            }
            _ => Self {
                width: VecWidth::V128,
                vec_bytes: 16,
                lanes: 16 / p.elem_bytes,
                unroll: if p.bases.len() <= 5 { 8 } else { 4 },
                group_size: 4,
            },
        }
    }
}

/// Emits the unrolled vector groups for `emit_elem_map`'s main loop body (`group_size` 4 or 2).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_elem_map_groups(
    func: &mut Function,
    bb: BlockId,
    vty: TypeId,
    ecfg: ElemMapVecConfig,
    p: &ElemMapPlan,
    splats: &[Option<ValueId>],
    v4_base_ptrs: &[ValueId],
    v4_dst_base: ValueId,
) {
    let vec_bytes = ecfg.vec_bytes;
    if ecfg.group_size == 4 {
        let n_groups = (ecfg.unroll as usize) / 4;
        for grp in 0..n_groups {
            let base_off = (grp as u64) * (4 * vec_bytes);
            let quads = eval_lane_dag_quad(
                func,
                bb,
                vty,
                p.store_align,
                &p.nodes,
                splats,
                v4_base_ptrs,
                [
                    base_off,
                    base_off + vec_bytes,
                    base_off + 2 * vec_bytes,
                    base_off + 3 * vec_bytes,
                ],
            );
            let outs = [
                quads[0][p.root_node],
                quads[1][p.root_node],
                quads[2][p.root_node],
                quads[3][p.root_node],
            ];
            let mut dst_ptrs = [v4_dst_base; 4];
            for (u, dst_ptr) in dst_ptrs.iter_mut().enumerate() {
                let off = base_off + (u as u64) * vec_bytes;
                if off > 0 {
                    let d = append_const_int(func, bb, TypeId::I64, u128::from(off));
                    *dst_ptr = append_val_inst(
                        func,
                        bb,
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        &[v4_dst_base.raw(), d.raw()],
                        0,
                    );
                }
            }
            for u in 0..4usize {
                append_void_inst(
                    func,
                    bb,
                    Opcode::Store,
                    InstFlags::NONE,
                    &[dst_ptrs[u].raw(), outs[u].raw(), p.store_align],
                    0,
                );
            }
        }
    } else {
        let n_pairs = (ecfg.unroll as usize) / 2;
        for pair in 0..n_pairs {
            let base_off = (pair as u64) * (2 * vec_bytes);
            let (va, vb) = eval_lane_dag_pair(
                func,
                bb,
                vty,
                p.store_align,
                &p.nodes,
                splats,
                v4_base_ptrs,
                base_off,
                base_off + vec_bytes,
            );
            let outs = [va[p.root_node], vb[p.root_node]];
            let mut dst_ptrs = [v4_dst_base; 2];
            for (u, dst_ptr) in dst_ptrs.iter_mut().enumerate() {
                let off = base_off + (u as u64) * vec_bytes;
                if off > 0 {
                    let d = append_const_int(func, bb, TypeId::I64, u128::from(off));
                    *dst_ptr = append_val_inst(
                        func,
                        bb,
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        &[v4_dst_base.raw(), d.raw()],
                        0,
                    );
                }
            }
            for u in 0..2usize {
                append_void_inst(
                    func,
                    bb,
                    Opcode::Store,
                    InstFlags::NONE,
                    &[dst_ptrs[u].raw(), outs[u].raw(), p.store_align],
                    0,
                );
            }
        }
    }
}

/// Read-only eligibility probe for `MultiversionX86SimdLoopsPass`: returns `true` iff
/// `SimdLoopVecPass` matches a `FusedMapWideReduce`, `WideReduce`, or AVX2 `V256`-capable
/// `ElemMap` loop under `cfg` (with `x86-64-v3` features).
pub(crate) fn can_vectorize_simd_loop_v3(
    func: &Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if func.blocks.len() < 2
        || !target_supports_avx2(&cfg.target.target)
        || !has_simd_loop_candidate(func)
        || analyses.loop_forest(func).loops.is_empty()
    {
        return false;
    }

    let orig_blocks = func.blocks.len();
    let claimed: FxHashSet<BlockId> = FxHashSet::default();
    let (cfg_info, _dom, loops, cold_tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);

    if cfg.level == OptLevel::Aggressive
        && !crate::optimize_for_size(cfg.level)
        && WideVecConfig::supports_fused(&cfg.target.target)
        && analyze_fused_map_wide_reduce(
            func,
            cfg_info,
            loops,
            cold_tiers,
            cfg,
            orig_blocks,
            &claimed,
        )
        .is_some()
    {
        return true;
    }

    for lp in loops.loops.iter().rev() {
        if !lp.children.is_empty() || lp.header.index() >= orig_blocks {
            continue;
        }
        if WideVecConfig::for_wide_reduce(&cfg.target.target, 1).is_some()
            && analyze_widening_reduction(func, cfg_info, lp, cold_tiers, cfg).is_some()
        {
            return true;
        }
        if let Some(p) = analyze_elem_map(func, cfg_info, lp, cold_tiers, cfg)
            && elem_map_supports_v256(&p)
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue,
        LaneType, Module, ModuleBuilder, Opcode, TargetSpec, TypeId, VecWidth, verify_module,
    };
    use wz_target::{CpuFeatures, OptLevel, X86_64Features};

    use super::super::{SimdLoopVecPass, analyze_elem_map_or_prevec};
    use crate::fuzz::diff_check_pass;
    use crate::pipeline::{
        FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    };

    fn x86_sse2_target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    fn x86_avx2_target() -> TargetSpec {
        let mut t = x86_sse2_target();
        t.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        t
    }

    fn i16_bytes(vals: &[i16]) -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn func_has_inst(m: &Module, fn_name: &str, pred: impl Fn(&wz_ir::Function, &wz_ir::Inst) -> bool) -> bool {
        let f = m.functions.iter().find(|f| f.name == fn_name).unwrap();
        f.insts.iter().any(|inst| pred(f, inst))
    }

    fn build_screlu_wide_reduce_module(
        target: TargetSpec,
        vs: &[i16],
        ws: &[i16],
        n: i64,
        signed: bool,
        is_sub: bool,
    ) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(vs));
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(ws));
        let k = mb.declare_function(
            "run_sum",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let vp = fb.param(0);
            let wp = fb.param(1);
            let len = fb.param(2);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let s0 = fb.const_int(TypeId::I32, 0);
            let lo = fb.const_int(TypeId::I16, 0);
            let hi = fb.const_int(TypeId::I16, 255);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, s0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let pv = fb.ptr_offset(vp, off);
            let pw = fb.ptr_offset(wp, off);
            let vv = fb.load(pv, TypeId::I16, 2);
            let wv = fb.load(pw, TypeId::I16, 2);
            let (lhs_16, rhs_16) = if signed {
                let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
                let t_hi = fb.select(c_hi, vv, hi);
                let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
                let x = fb.select(c_lo, lo, t_hi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv);
                (xw, x)
            } else {
                (vv, wv)
            };
            let ext_op = if signed { Opcode::SExt } else { Opcode::ZExt };
            let e1 = fb.cast(ext_op, lhs_16, TypeId::I32);
            let e2 = fb.cast(ext_op, rhs_16, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, e1, e2);
            let aop = if is_sub { Opcode::Sub } else { Opcode::Add };
            let acc_next = fb.binop(aop, InstFlags::NONE, acc, prod);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);

            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(acc_id, body, acc_next);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pv = fb.addr_of_data(d_v);
            let pw = fb.addr_of_data(d_w);
            let cn = fb.const_int(TypeId::I64, n as u128);
            let r = fb.call(k, &[pv, pw, cn], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        (mb.finish(), entry)
    }

    #[test]
    fn x86_avx2_wide_reduce_emits_v256_sdot_and_matches_interpreter() {
        let target = x86_avx2_target();
        let vs: Vec<i16> = (0..256).map(|i| ((i * 37) % 600) as i16 - 200).collect();
        let ws: Vec<i16> = (0..256).map(|i| ((i * 19) % 240) as i16 - 120).collect();
        let expected: i32 = vs
            .iter()
            .zip(&ws)
            .map(|(&v, &w)| {
                let x = v.clamp(0, 255);
                i32::from(x.wrapping_mul(w)).wrapping_mul(i32::from(x))
            })
            .fold(0i32, i32::wrapping_add);

        for &n in &[0i64, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 256] {
            let (m, entry) = build_screlu_wide_reduce_module(target, &vs, &ws, n, true, false);
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .expect("x86 AVX2 WideReduce must match interpreter");
            verify_module(&after).expect("verify_module clean");
            if n == 256 {
                assert!(func_has_inst(&after, "run_sum", |f, inst| {
                    inst.op == Opcode::VecSDot
                        && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I32))
                }));
                assert!(func_has_inst(&after, "run_sum", |f, inst| {
                    inst.op == Opcode::Load
                        && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I16))
                }));
                assert!(func_has_inst(&after, "run_sum", |_, inst| {
                    inst.op == Opcode::VecReduceAdd
                }));
                let mut interp = wz_ir::Interpreter::new(&after, InterpConfig::default());
                let res = interp.run(entry, &[]).unwrap();
                assert_eq!(
                    res.status,
                    InterpStatus::Returned(vec![InterpValue::int(expected as u32 as u128, 32)])
                );
            }
        }

        // Also test subtraction (`is_sub = true`) on AVX2!
        let (m_sub, entry_sub) = build_screlu_wide_reduce_module(target, &vs, &ws, 130, true, true);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after_sub =
            diff_check_pass(&m_sub, &SimdLoopVecPass, entry_sub, &[], cfg, InterpConfig::default())
                .expect("x86 AVX2 WideReduce sub must match interpreter");
        verify_module(&after_sub).expect("verify_module clean");
        assert!(func_has_inst(&after_sub, "run_sum", |f, inst| {
            inst.op == Opcode::VecSDot
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I32))
        }));
    }

    #[test]
    fn x86_sse2_wide_reduce_emits_v128_sdot_and_matches_interpreter() {
        let target = x86_sse2_target();
        let vs: Vec<i16> = (0..128).map(|i| ((i * 29) % 500) as i16 - 180).collect();
        let ws: Vec<i16> = (0..128).map(|i| ((i * 13) % 200) as i16 - 100).collect();

        for &n in &[0i64, 1, 7, 8, 9, 31, 32, 33, 128] {
            let (m, entry) = build_screlu_wide_reduce_module(target, &vs, &ws, n, true, false);
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .expect("x86 SSE2 WideReduce must match interpreter");
            verify_module(&after).expect("verify_module clean");
            if n == 128 {
                assert!(func_has_inst(&after, "run_sum", |f, inst| {
                    inst.op == Opcode::VecSDot
                        && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I32))
                }));
                assert!(!func_has_inst(&after, "run_sum", |f, inst| {
                    inst.result.is_valid()
                        && f.value_type(inst.result)
                            .and_then(|t| t.vec_info())
                            .is_some_and(|(w, _, _)| w == VecWidth::V256)
                }));
            }
        }
    }

    #[test]
    fn x86_wide_reduce_ext_only_uses_sdot_with_ones_and_matches_interpreter() {
        let target = x86_avx2_target();
        let vs: Vec<i16> = (0..130).map(|i| (i * 53 - 3000) as i16).collect();
        let mut mb = ModuleBuilder::new(target);
        let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
        let k = mb.declare_function(
            "sum_sext",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let vp = fb.param(0);
            let len = fb.param(1);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let s0 = fb.const_int(TypeId::I32, 0);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, s0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);
            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let pv = fb.ptr_offset(vp, off);
            let vv = fb.load(pv, TypeId::I16, 2);
            let e = fb.cast(Opcode::SExt, vv, TypeId::I32);
            let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, e);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(acc_id, body, acc_next);
            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pv = fb.addr_of_data(d_v);
            let cn = fb.const_int(TypeId::I64, 130);
            let r = fb.call(k, &[pv, cn], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("x86 AVX2 Ext-only WideReduce must match interpreter");
        verify_module(&after).expect("verify_module clean");
        assert!(func_has_inst(&after, "sum_sext", |f, inst| {
            inst.op == Opcode::VecSDot
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I32))
        }));
    }

    #[test]
    fn x86_unsigned_zext_wide_reduce_never_emits_signed_sdot() {
        let target = x86_avx2_target();
        // Include high-bit values (`>= 0x8000`) where `ZExt` differs drastically from `SExt`.
        let vs: Vec<i16> = (0..128).map(|i| (0x8000u16.wrapping_add(i as u16 * 17)) as i16).collect();
        let ws: Vec<i16> = (0..128).map(|i| (0x9000u16.wrapping_add(i as u16 * 31)) as i16).collect();
        let (m, entry) = build_screlu_wide_reduce_module(target, &vs, &ws, 128, false, false);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("unsigned ZExt reduction must stay exact");
        verify_module(&after).expect("verify_module clean");
        assert!(
            !func_has_inst(&after, "run_sum", |_, inst| inst.op == Opcode::VecSDot),
            "unsigned u16 ZExt reduction must NEVER emit signed VecSDot!"
        );
    }

    fn build_fused_map_chunked_screlu_module(
        target: TargetSpec,
        chunk_size: u64,
        n: i64,
    ) -> (Module, wz_ir::FuncId) {
        let cap = (n.max(1) as usize).max(chunk_size as usize);
        let src: Vec<i16> = (0..cap).map(|i| ((i * 23) % 500) as i16 - 200).collect();
        let upd: Vec<i16> = (0..cap).map(|i| ((i * 11) % 90) as i16 - 45).collect();
        let wts: Vec<i16> = (0..cap).map(|i| ((i * 17) % 180) as i16 - 90).collect();
        let dst_init = vec![0i16; cap];

        let mut mb = ModuleBuilder::new(target);
        let d_src = mb.add_data("src", 2, DataSection::Rodata, i16_bytes(&src));
        let d_upd = mb.add_data("upd", 2, DataSection::Rodata, i16_bytes(&upd));
        let d_wts = mb.add_data("wts", 2, DataSection::Rodata, i16_bytes(&wts));
        let d_dst = mb.add_data("dst", 2, DataSection::Data, i16_bytes(&dst_init));

        let k = mb.declare_function(
            "fused_eval",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let sp = fb.param(1);
            let up = fb.param(2);
            let wp = fb.param(3);
            let len = fb.param(4);

            let entry = fb.create_block();
            let l1_hdr = fb.create_block();
            let l1_body = fb.create_block();
            let bridge = fb.create_block();
            let out_hdr = fb.create_block();
            let in_hdr = fb.create_block();
            let in_body = fb.create_block();
            let out_latch = fb.create_block();
            let rem_hdr = fb.create_block();
            let rem_body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c_chunk = fb.const_int(TypeId::I64, u128::from(chunk_size));
            let c_chunk_shift = fb.const_int(TypeId::I64, u128::from(chunk_size.trailing_zeros()));
            let c_chunk_mask = fb.const_int(TypeId::I64, u128::from(chunk_size - 1));
            let c_chunk_bytes = fb.const_int(TypeId::I64, u128::from(chunk_size * 2));
            let s0_32 = fb.const_int(TypeId::I32, 0);
            let lo = fb.const_int(TypeId::I16, 0);
            let hi = fb.const_int(TypeId::I16, 255);
            fb.jump(l1_hdr);

            // L1: ElemMap `dst[i] = src[i] + upd[i]`
            fb.switch_to_block(l1_hdr);
            let (i1_id, i1) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let c_l1 = fb.icmp(ICmpPred::Ult, i1, len);
            fb.branch(c_l1, l1_body, bridge);

            fb.switch_to_block(l1_body);
            let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
            let ps = fb.ptr_offset(sp, off1);
            let pu = fb.ptr_offset(up, off1);
            let pd = fb.ptr_offset(dst, off1);
            let vs_v = fb.load(ps, TypeId::I16, 2);
            let vu_v = fb.load(pu, TypeId::I16, 2);
            let sum16 = fb.binop(Opcode::Add, InstFlags::NONE, vs_v, vu_v);
            fb.store(pd, sum16, 2);
            let i1_next = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
            fb.jump(l1_hdr);
            fb.add_phi_incoming(i1_id, l1_body, i1_next);

            // Bridge: compute `n_chunks = len >> shift`, `rem = len & mask`, and remainder base ptrs.
            fb.switch_to_block(bridge);
            let n_chunks = fb.binop(Opcode::LShr, InstFlags::NONE, len, c_chunk_shift);
            let rem_len = fb.binop(Opcode::And, InstFlags::NONE, len, c_chunk_mask);
            let rem_byte_off = fb.binop(Opcode::Mul, InstFlags::NONE, n_chunks, c_chunk_bytes);
            let rem_dst = fb.ptr_offset(dst, rem_byte_off);
            let rem_w = fb.ptr_offset(wp, rem_byte_off);
            fb.jump(out_hdr);

            // Outer chunk loop over `0..n_chunks`
            fb.switch_to_block(out_hdr);
            let (ci_id, ci) = fb.phi(TypeId::I64, &[(bridge, c0)]);
            let (os_id, osum) = fb.phi(TypeId::I64, &[(bridge, c0)]);
            let c_out = fb.icmp(ICmpPred::Ult, ci, n_chunks);
            let chunk_off = fb.binop(Opcode::Mul, InstFlags::NONE, ci, c_chunk_bytes);
            let ch_dst = fb.ptr_offset(dst, chunk_off);
            let ch_w = fb.ptr_offset(wp, chunk_off);
            fb.branch(c_out, in_hdr, rem_hdr);

            // Inner `0..chunk_size` SCReLU widening reduction into `i32`
            fb.switch_to_block(in_hdr);
            let (j_id, j) = fb.phi(TypeId::I64, &[(out_hdr, c0)]);
            let (ia_id, iacc) = fb.phi(TypeId::I32, &[(out_hdr, s0_32)]);
            let c_in = fb.icmp(ICmpPred::Ult, j, c_chunk);
            fb.branch(c_in, in_body, out_latch);

            fb.switch_to_block(in_body);
            let joff = fb.binop(Opcode::Shl, InstFlags::NONE, j, c1);
            let p_d = fb.ptr_offset(ch_dst, joff);
            let p_w = fb.ptr_offset(ch_w, joff);
            let dv = fb.load(p_d, TypeId::I16, 2);
            let wv = fb.load(p_w, TypeId::I16, 2);
            let ch = fb.icmp(ICmpPred::Slt, dv, hi);
            let th = fb.select(ch, dv, hi);
            let cl = fb.icmp(ICmpPred::Slt, dv, lo);
            let x = fb.select(cl, lo, th);
            let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv);
            let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
            let iacc_next = fb.binop(Opcode::Add, InstFlags::NONE, iacc, prod);
            let j_next = fb.binop(Opcode::Add, InstFlags::NONE, j, c1);
            fb.jump(in_hdr);
            fb.add_phi_incoming(j_id, in_body, j_next);
            fb.add_phi_incoming(ia_id, in_body, iacc_next);

            fb.switch_to_block(out_latch);
            let iacc64 = fb.cast(Opcode::SExt, iacc, TypeId::I64);
            let osum_next = fb.binop(Opcode::Add, InstFlags::NONE, osum, iacc64);
            let ci_next = fb.binop(Opcode::Add, InstFlags::NONE, ci, c1);
            fb.jump(out_hdr);
            fb.add_phi_incoming(ci_id, out_latch, ci_next);
            fb.add_phi_incoming(os_id, out_latch, osum_next);

            // Remainder loop (PerElemSExtI64) over `0..rem_len`
            fb.switch_to_block(rem_hdr);
            let (ri_id, ri) = fb.phi(TypeId::I64, &[(out_hdr, c0)]);
            let (rs_id, rsum) = fb.phi(TypeId::I64, &[(out_hdr, osum)]);
            let c_rem = fb.icmp(ICmpPred::Ult, ri, rem_len);
            fb.branch(c_rem, rem_body, exit);

            fb.switch_to_block(rem_body);
            let roff = fb.binop(Opcode::Shl, InstFlags::NONE, ri, c1);
            let rp_d = fb.ptr_offset(rem_dst, roff);
            let rp_w = fb.ptr_offset(rem_w, roff);
            let rdv = fb.load(rp_d, TypeId::I16, 2);
            let rwv = fb.load(rp_w, TypeId::I16, 2);
            let rch = fb.icmp(ICmpPred::Slt, rdv, hi);
            let rth = fb.select(rch, rdv, hi);
            let rcl = fb.icmp(ICmpPred::Slt, rdv, lo);
            let rx = fb.select(rcl, lo, rth);
            let rxw = fb.binop(Opcode::Mul, InstFlags::NONE, rx, rwv);
            let rxw32 = fb.cast(Opcode::SExt, rxw, TypeId::I32);
            let rx32 = fb.cast(Opcode::SExt, rx, TypeId::I32);
            let rprod = fb.binop(Opcode::Mul, InstFlags::NONE, rxw32, rx32);
            let rprod64 = fb.cast(Opcode::SExt, rprod, TypeId::I64);
            let rsum_next = fb.binop(Opcode::Add, InstFlags::NONE, rsum, rprod64);
            let ri_next = fb.binop(Opcode::Add, InstFlags::NONE, ri, c1);
            fb.jump(rem_hdr);
            fb.add_phi_incoming(ri_id, rem_body, ri_next);
            fb.add_phi_incoming(rs_id, rem_body, rsum_next);

            fb.switch_to_block(exit);
            fb.ret(&[rsum]);
            fb.finish();
        }

        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pd = fb.addr_of_data(d_dst);
            let ps = fb.addr_of_data(d_src);
            let pu = fb.addr_of_data(d_upd);
            let pw = fb.addr_of_data(d_wts);
            let cn = fb.const_int(TypeId::I64, n as u128);
            let sum = fb.call(k, &[pd, ps, pu, pw, cn], TypeId::I64, None, None).unwrap();
            // Also verify written `dst` bytes by folding a checksum of `dst[0]` and `dst[n-1]`!
            let res = if n > 0 {
                let first = fb.load(pd, TypeId::I16, 2);
                let last_off = fb.const_int(TypeId::I64, ((n - 1) * 2) as u128);
                let p_last = fb.ptr_offset(pd, last_off);
                let last = fb.load(p_last, TypeId::I16, 2);
                let f64 = fb.cast(Opcode::SExt, first, TypeId::I64);
                let l64 = fb.cast(Opcode::SExt, last, TypeId::I64);
                let t = fb.binop(Opcode::Add, InstFlags::NONE, sum, f64);
                fb.binop(Opcode::Xor, InstFlags::NONE, t, l64)
            } else {
                sum
            };
            fb.ret(&[res]);
            fb.finish();
        }
        (mb.finish(), entry)
    }

    #[test]
    fn x86_avx2_fused_map_wide_reduce_chunk256_emits_v256_store_and_sdot() {
        let target = x86_avx2_target();
        for &n in &[0i64, 1, 255, 256, 257, 512, 530] {
            let (m, entry) = build_fused_map_chunked_screlu_module(target, 256, n);
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .expect("x86 AVX2 FusedMapWideReduce must match interpreter");
            verify_module(&after).expect("verify_module clean");
            if n == 530 {
                assert!(func_has_inst(&after, "fused_eval", |f, inst| {
                    inst.op == Opcode::Store
                        && f.value_type(wz_ir::ValueId::new(f.inst_raw_operands(inst)[1]))
                            == Some(TypeId::vec(VecWidth::V256, LaneType::I16))
                }));
                assert!(func_has_inst(&after, "fused_eval", |f, inst| {
                    inst.op == Opcode::VecSDot
                        && f.value_type(inst.result)
                            == Some(TypeId::vec(VecWidth::V256, LaneType::I32))
                }));
                assert!(func_has_inst(&after, "fused_eval", |_, inst| {
                    inst.op == Opcode::VecReduceAdd
                }));
            }
        }
    }

    #[test]
    fn x86_sse2_fused_map_wide_reduce_chunk256_emits_v128_store_and_sdot() {
        let target = x86_sse2_target();
        let (m, entry) = build_fused_map_chunked_screlu_module(target, 256, 520);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("x86 SSE2 FusedMapWideReduce must match interpreter");
        verify_module(&after).expect("verify_module clean");
        assert!(func_has_inst(&after, "fused_eval", |f, inst| {
            inst.op == Opcode::VecSDot
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I32))
        }));
    }

    #[test]
    fn x86_avx2_elem_map_i16_emits_v256_and_matches_interpreter() {
        let target = x86_avx2_target();
        let from: Vec<i16> = (0..135).map(|i| (i * 13 - 500) as i16).collect();
        let a: Vec<i16> = (0..135).map(|i| (i * 7 + 11) as i16).collect();
        let b: Vec<i16> = (0..135).map(|i| (i * 5 - 30) as i16).collect();
        let dst_init = vec![0i16; 135];

        for &n in &[0i64, 1, 15, 16, 17, 63, 64, 65, 135] {
            let mut mb = ModuleBuilder::new(target);
            let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
            let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
            let d_b = mb.add_data("b", 2, DataSection::Rodata, i16_bytes(&b));
            let d_dst = mb.add_data("dst", 2, DataSection::Data, i16_bytes(&dst_init));

            let k = mb.declare_function(
                "update",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let dst = fb.param(0);
                let src = fb.param(1);
                let ap = fb.param(2);
                let bp = fb.param(3);
                let len = fb.param(4);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(ph);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);
                fb.switch_to_block(hdr);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, len);
                fb.branch(cond, body, exit);
                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let p_src = fb.ptr_offset(src, off);
                let v0 = fb.load(p_src, TypeId::I16, 2);
                let p_a = fb.ptr_offset(ap, off);
                let va = fb.load(p_a, TypeId::I16, 2);
                let p_b = fb.ptr_offset(bp, off);
                let vb = fb.load(p_b, TypeId::I16, 2);
                let t = fb.binop(Opcode::Add, InstFlags::NONE, v0, va);
                let r = fb.binop(Opcode::Sub, InstFlags::NONE, t, vb);
                let p_dst = fb.ptr_offset(dst, off);
                fb.store(p_dst, r, 2);
                let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(iv_id, body, iv_next);
                fb.switch_to_block(exit);
                fb.ret(&[]);
                fb.finish();
            }
            let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
            {
                let mut fb = mb.build_function(entry);
                let bb = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();
                fb.switch_to_block(bb);
                let pd = fb.addr_of_data(d_dst);
                let pf = fb.addr_of_data(d_from);
                let pa = fb.addr_of_data(d_a);
                let pb = fb.addr_of_data(d_b);
                let cn = fb.const_int(TypeId::I64, n as u128);
                let _ = fb.call(k, &[pd, pf, pa, pb, cn], TypeId::VOID, None, None);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let s0 = fb.const_int(TypeId::I32, 0);
                fb.jump(hdr);
                fb.switch_to_block(hdr);
                let (i_id, iv) = fb.phi(TypeId::I64, &[(bb, c0)]);
                let (s_id, sv) = fb.phi(TypeId::I32, &[(bb, s0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, cn);
                fb.branch(cond, body, exit);
                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let p_elem = fb.ptr_offset(pd, off);
                let elem = fb.load(p_elem, TypeId::I16, 2);
                let e32 = fb.cast(Opcode::SExt, elem, TypeId::I32);
                let s_next = fb.binop(Opcode::Add, InstFlags::NONE, sv, e32);
                let i_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(i_id, body, i_next);
                fb.add_phi_incoming(s_id, body, s_next);
                fb.switch_to_block(exit);
                fb.ret(&[sv]);
                fb.finish();
            }
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .expect("x86 AVX2 ElemMap must match interpreter");
            verify_module(&after).expect("verify_module clean");
            if n == 135 {
                let v256_i16 = TypeId::vec(VecWidth::V256, LaneType::I16);
                assert!(func_has_inst(&after, "update", |f, inst| {
                    inst.op == Opcode::Load && f.value_type(inst.result) == Some(v256_i16)
                }));
                assert!(func_has_inst(&after, "update", |f, inst| {
                    inst.op == Opcode::Add && f.value_type(inst.result) == Some(v256_i16)
                }));
                assert!(func_has_inst(&after, "update", |f, inst| {
                    inst.op == Opcode::Store
                        && f.value_type(wz_ir::ValueId::new(f.inst_raw_operands(inst)[1]))
                            == Some(v256_i16)
                }));
            }
        }
    }

    #[test]
    fn x86_avx2_elem_map_6_bases_uses_group_size_2_v256_and_i8_mul_stays_v128() {
        let target = x86_avx2_target();
        let data: Vec<i16> = (0..80).map(|i| (i * 3 - 50) as i16).collect();
        let dst_init = vec![0i16; 80];
        let mut mb = ModuleBuilder::new(target);
        let d_dst = mb.add_data("dst", 2, DataSection::Data, i16_bytes(&dst_init));
        let d_in = mb.add_data("in", 2, DataSection::Rodata, i16_bytes(&data));
        let k = mb.declare_function(
            "update6",
            vec![
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::PTR,
                TypeId::I64,
            ],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let ps: Vec<_> = (1..=6).map(|i| fb.param(i)).collect();
            let len = fb.param(7);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);
            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let p0 = fb.ptr_offset(ps[0], off);
            let mut acc = fb.load(p0, TypeId::I16, 2);
            for &p in &ps[1..] {
                let pi = fb.ptr_offset(p, off);
                let v = fb.load(pi, TypeId::I16, 2);
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v);
            }
            let p_dst = fb.ptr_offset(dst, off);
            fb.store(p_dst, acc, 2);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I16], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pd = fb.addr_of_data(d_dst);
            let pi = fb.addr_of_data(d_in);
            let cn = fb.const_int(TypeId::I64, 80);
            let _ = fb.call(k, &[pd, pi, pi, pi, pi, pi, pi, cn], TypeId::VOID, None, None);
            let c79 = fb.const_int(TypeId::I64, 79 * 2);
            let p79 = fb.ptr_offset(pd, c79);
            let r = fb.load(p79, TypeId::I16, 2);
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("x86 AVX2 6-base ElemMap must match interpreter");
        verify_module(&after).expect("verify_module clean");
        assert!(func_has_inst(&after, "update6", |f, inst| {
            inst.op == Opcode::Load
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V256, LaneType::I16))
        }));

        // i8 Mul has no native AVX2 vpmullb, so `elem_map_supports_v256` must keep it at V128!
        let mut mb2 = ModuleBuilder::new(target);
        let k2 = mb2.declare_function(
            "mul_i8",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(k2);
            let dst = fb.param(0);
            let a = fb.param(1);
            let b = fb.param(2);
            let len = fb.param(3);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);
            fb.switch_to_block(body);
            let pa = fb.ptr_offset(a, iv);
            let va = fb.load(pa, TypeId::I8, 1);
            let pb = fb.ptr_offset(b, iv);
            let vb = fb.load(pb, TypeId::I8, 1);
            let pr = fb.binop(Opcode::Mul, InstFlags::NONE, va, vb);
            let pd = fb.ptr_offset(dst, iv);
            fb.store(pd, pr, 1);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m2 = mb2.finish();
        let cfg2 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut fc = FunctionAnalysisCache::new();
        let pres = SimdLoopVecPass
            .run(&mut m2.functions[0], None, &cfg2, &mut fc)
            .unwrap();
        assert_ne!(pres, PreservedAnalyses::ALL);
        verify_module(&m2).expect("verify_module clean");
        assert!(func_has_inst(&m2, "mul_i8", |f, inst| {
            inst.op == Opcode::Mul
                && f.value_type(inst.result) == Some(TypeId::vec(VecWidth::V128, LaneType::I8))
        }));
    }

    #[test]
    fn analyze_elem_map_or_prevec_rejects_invariant_defined_in_guard_bb() {
        let target = x86_avx2_target();
        let mut mb = ModuleBuilder::new(target);
        let f_id = mb.declare_function(
            "prevec_inv_in_guard",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I16],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f_id);
            let dst = fb.param(0);
            let src = fb.param(1);
            let len = fb.param(2);
            let k_arg = fb.param(3);

            let entry = fb.create_block();
            let guard = fb.create_block();
            let fallback = fb.create_block();
            let vec_fast = fb.create_block();
            let tail_bridge = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c1_16 = fb.const_int(TypeId::I16, 1);
            fb.jump(guard);

            // Define loop-invariant `inv_in_guard` INSIDE `guard_bb`!
            fb.switch_to_block(guard);
            let inv_in_guard = fb.binop(Opcode::Add, InstFlags::NONE, k_arg, c1_16);
            let ge8 = fb.icmp(ICmpPred::Uge, len, c8);
            fb.branch(ge8, vec_fast, fallback);

            fb.switch_to_block(fallback);
            fb.jump(hdr);

            fb.switch_to_block(vec_fast);
            fb.jump(tail_bridge);

            fb.switch_to_block(tail_bridge);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(fallback, c0), (tail_bridge, c0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let p_src = fb.ptr_offset(src, off);
            let v = fb.load(p_src, TypeId::I16, 2);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, v, inv_in_guard);
            let p_dst = fb.ptr_offset(dst, off);
            fb.store(p_dst, sum, 2);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);
            fb.add_phi_incoming(iv_id, body, iv_next);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).expect("verify_module clean");
        let f = &m.functions[0];
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut fc = FunctionAnalysisCache::new();
        let (cfg_info, _dom, loops, cold_tiers) = fc.cfg_dom_loops_cold_tiers(f, Some(&m));
        assert_eq!(loops.loops.len(), 1);
        let plan = analyze_elem_map_or_prevec(f, cfg_info, &loops.loops[0], cold_tiers, &cfg);
        assert!(
            plan.is_none(),
            "analyze_elem_map_or_prevec must reject LaneNode::Invariant defined in guard_bb"
        );
    }
}
