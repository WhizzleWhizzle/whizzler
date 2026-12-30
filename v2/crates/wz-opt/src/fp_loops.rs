//! Late vectorization of hot memory loops and strict FP recurrences (AArch64 and x86-64).
//! Run after unrolling and memory promotion have exposed the register updates.
use crate::analysis::LoopInfo;
use crate::passes::util::{batch_replace_uses, first_non_phi_inst, for_each_inst_value_use};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses, allow_loop_expansion,
};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};

#[path = "fp_loops/aligned_groups.rs"]
mod aligned_groups;
#[path = "fp_loops/arg_extrema.rs"]
pub(crate) mod arg_extrema;
#[path = "fp_loops/argmin_unroll.rs"]
mod argmin_unroll;
#[path = "fp_loops/barycentric.rs"]
mod barycentric;
#[path = "fp_loops/best_key.rs"]
mod best_key;
#[path = "fp_loops/bit_iters.rs"]
mod bit_iters;
#[path = "fp_loops/bounded_peel.rs"]
mod bounded_peel;
#[path = "fp_loops/bounded_step.rs"]
mod bounded_step;
#[path = "fp_loops/bulk.rs"]
mod bulk;
#[path = "fp_loops/carry_array.rs"]
mod carry_array;
#[path = "fp_loops/carry_slot.rs"]
mod carry_slot;
#[path = "fp_loops/compact.rs"]
mod compact;
#[path = "fp_loops/cond_skip.rs"]
mod cond_skip;
#[path = "fp_loops/conditions.rs"]
mod conditions;
#[path = "fp_loops/copy.rs"]
mod copy;
#[path = "fp_loops/cyclic.rs"]
mod cyclic;
#[path = "fp_loops/descent.rs"]
mod descent;
#[cfg(test)]
#[path = "fp_loops/dispatch_tests.rs"]
mod dispatch_tests;
#[path = "fp_loops/distance.rs"]
mod distance;
#[path = "fp_loops/dyadic.rs"]
mod dyadic;
#[path = "fp_loops/edges.rs"]
mod edges;
#[path = "fp_loops/escape.rs"]
mod escape;
#[path = "fp_loops/excluded.rs"]
mod excluded;
#[path = "fp_loops/extrema_chain.rs"]
mod extrema_chain;
#[path = "fp_loops/f64_map_vec.rs"]
mod f64_map_vec;
#[path = "fp_loops/fdiv_v256.rs"]
mod fdiv_v256;
#[path = "fp_loops/fields.rs"]
mod fields;
#[path = "fp_loops/filtered.rs"]
mod filtered;
#[path = "fp_loops/fraction.rs"]
mod fraction;
#[path = "fp_loops/guards.rs"]
mod guards;
#[path = "fp_loops/insert_shift.rs"]
mod insert_shift;
#[path = "fp_loops/latch_iv.rs"]
mod latch_iv;
#[path = "fp_loops/lca_hoist.rs"]
mod lca_hoist;
#[path = "fp_loops/limit.rs"]
mod limit;
#[path = "fp_loops/masked_fold.rs"]
mod masked_fold;
#[path = "fp_loops/masked_sum.rs"]
mod masked_sum;
#[path = "fp_loops/mod_add_vec.rs"]
mod mod_add_vec;
#[path = "fp_loops/neighbors.rs"]
mod neighbors;
#[path = "fp_loops/nested.rs"]
mod nested;
#[path = "fp_loops/offset_rem.rs"]
mod offset_rem;
#[path = "fp_loops/ordered.rs"]
mod ordered;
#[path = "fp_loops/pairs.rs"]
mod pairs;
#[path = "fp_loops/pending.rs"]
mod pending;
#[path = "fp_loops/predicate.rs"]
mod predicate;
#[path = "fp_loops/probe.rs"]
mod probe;
#[path = "fp_loops/quotient.rs"]
mod quotient;
#[path = "fp_loops/rare_extremum.rs"]
mod rare_extremum;
#[path = "fp_loops/raster_vec.rs"]
mod raster_vec;
#[path = "fp_loops/recurrence.rs"]
mod recurrence;
#[path = "fp_loops/relax_ifconv.rs"]
mod relax_ifconv;
#[path = "fp_loops/remat.rs"]
mod remat;
#[path = "fp_loops/residue.rs"]
mod residue;
#[path = "fp_loops/root_guard.rs"]
mod root_guard;
#[path = "fp_loops/row_bits.rs"]
mod row_bits;
#[path = "fp_loops/row_products.rs"]
mod row_products;
#[path = "fp_loops/scale.rs"]
mod scale;
#[path = "fp_loops/scaled.rs"]
mod scaled;
#[path = "fp_loops/scan.rs"]
mod scan;
#[path = "fp_loops/series.rs"]
mod series;
#[path = "fp_loops/sparse_store.rs"]
mod sparse_store;
#[path = "fp_loops/srem_dispatch.rs"]
mod srem_dispatch;
#[path = "fp_loops/stencil.rs"]
mod stencil;
#[path = "fp_loops/store_count.rs"]
mod store_count;
#[path = "fp_loops/stream_extrema.rs"]
mod stream_extrema;
#[path = "fp_loops/streams.rs"]
mod streams;
#[path = "fp_loops/strict_vec.rs"]
mod strict_vec;
#[path = "fp_loops/strided_extrema.rs"]
mod strided_extrema;
#[path = "fp_loops/transitions.rs"]
mod transitions;
#[path = "fp_loops/wavefront.rs"]
pub(crate) mod wavefront;
#[path = "fp_loops/windows.rs"]
mod windows;
#[path = "fp_loops/wrapped_rows.rs"]
mod wrapped_rows;

fn has_hw_fma(target: wz_target::TargetSpec) -> bool {
    match target.features {
        wz_target::CpuFeatures::AArch64(_) => true,
        wz_target::CpuFeatures::X86_64(f) => f.fma && f.supports_avx(),
        _ => false,
    }
}

/// Returns true if `f` contains a candidate eligible for `x86-64-v3` post-SLP rewrites
/// (FMA3 exact `FDiv`, AVX2 4-wide affine rasterization, or AVX2 4-wide band-skip probing).
pub(crate) fn has_fma_fdiv_candidate(f: &Function) -> bool {
    fraction::has_candidate(f) || raster_vec::has_candidate(f) || cond_skip::has_candidate(f)
}

/// Runs `x86-64-v3`-specific post-SLP rewrites on a cloned `.__wz_v3` (or static-AVX2)
/// function: FMA3 exact reciprocals, `V256_F64` paired constant `FDiv`s, 4-wide Gauss-Seidel
/// anti-diagonal wavefronts, 4-wide affine rasterization, 4-wide band-skip probing, and
/// 8-wide strided 2D distance batch probing.
pub(crate) fn run_v3_fma_opts(
    f: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
) -> bool {
    let mut changed = fraction::run(f);
    changed |= f64_map_vec::run(f);
    changed |= fdiv_v256::run(f);
    changed |= wavefront::run(f);
    changed |= raster_vec::run(f);
    changed |= cond_skip::run(f);
    changed |= distance::scan_strided::run_on_function(f, module, cfg);
    changed
}

pub(crate) struct FpLoops;
impl FunctionPass for FpLoops {
    fn name(&self) -> &'static str {
        "fp-loops"
    }

    fn run(
        &self,
        f: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != wz_target::OptLevel::Aggressive
            || !matches!(
                cfg.target.target.arch,
                wz_target::Arch::AArch64 | wz_target::Arch::X86_64
            )
            || f.meta.cold
            || f.blocks.len() < 3
        {
            return Ok(PreservedAnalyses::ALL);
        }
        if !crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(f)) {
            return Ok(PreservedAnalyses::ALL);
        }
        let hw_fma = has_hw_fma(cfg.target.target);
        let peeled = bounded_peel::run(f);
        if peeled {
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            let _ = crate::passes::SccpPass.run(f, module, cfg, analyses);
            analyses.invalidate(PreservedAnalyses::NONE);
            let _ = crate::passes::InstCombinePass.run(f, module, cfg, analyses);
            analyses.invalidate(PreservedAnalyses::NONE);
            let _ = crate::passes::CfgSimplifyPass.run(f, module, cfg, analyses);
            analyses.invalidate(PreservedAnalyses::NONE);
            let _ = crate::passes::DseAdcePass.run(f, module, cfg, analyses);
            analyses.invalidate(PreservedAnalyses::NONE);
        }
        // Let the vectorizers see the original induction variables first.
        // Recompute the graph only when a preceding rewrite changed it.
        let mut preserved = Self::run_core(f, module, cfg, analyses)?;
        if peeled {
            preserved = PreservedAnalyses::NONE;
        }
        if scale::remove_unit_scales(f) {
            preserved = PreservedAnalyses::NONE;
        }
        if hw_fma && fraction::run(f) {
            preserved = PreservedAnalyses::NONE;
        }
        if preserved != PreservedAnalyses::ALL {
            f.recompute_cfg();
            analyses.invalidate(preserved);
        }
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.iter().any(|i| i.op == Opcode::FCmp)
        {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                let tier = tiers.tier(lp.header);
                if tier == crate::Tier::Hot
                    && lp.children.is_empty()
                    && allow_loop_expansion(cfg.level, tier, 64, 256)
                    && transitions::run(f, graph, lp).is_some()
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    preserved = PreservedAnalyses::NONE;
                    break;
                }
            }
        }
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.iter().any(|i| i.op == Opcode::FMul)
        {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                let tier = tiers.tier(lp.header);
                if tier == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, tier, 48, 144)
                    && match (lp.blocks.len(), lp.children.len()) {
                        (3, 1) => row_products::uniform::run_flat(f, graph, lp).is_some(),
                        (4, 1) => {
                            row_products::run(f, graph, lp).is_some()
                                || row_products::sliding::run(f, graph, lp).is_some()
                        }
                        (5, 2) => row_products::columns::run(f, graph, lp).is_some(),
                        (7, 1) => row_products::uniform::run(f, graph, lp).is_some(),
                        _ => false,
                    }
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    preserved = PreservedAnalyses::NONE;
                    break;
                }
            }
        }
        // Splitting a multiply chain must not prevent another hot loop
        // in the same function from receiving its vector or search pass.
        if f.insts.iter().any(|i| i.op == Opcode::FMul) {
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in loops.loops.iter().rev() {
                let tier = tiers.tier(lp.header);
                if lp.blocks.len() <= 2
                    && lp.children.is_empty()
                    && tier == crate::Tier::Hot
                    && !f.blocks[lp.header.index()].cold
                    && lp
                        .blocks
                        .iter()
                        .all(|bb| !f.blocks[bb.index()].region.is_valid())
                    && allow_loop_expansion(cfg.level, tier, 64, 128)
                    && scale::transform(f, lp)
                {
                    preserved = PreservedAnalyses::NONE;
                    f.recompute_cfg();
                    analyses.invalidate(preserved);
                    break;
                }
            }
        }
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.iter().any(|i| i.op == Opcode::Store)
        {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut changed = false;
            for lp in &loops.loops {
                let tier = tiers.tier(lp.header);
                if tier == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, tier, 48, 128)
                    && bulk::run(f, graph, lp).is_some()
                {
                    changed = true;
                }
            }
            if changed {
                f.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                preserved = PreservedAnalyses::NONE;
            }
        }
        if f.insts.iter().any(|i| i.op == Opcode::Store) {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut forwarded = false;
            for lp in &loops.loops {
                if lp.children.is_empty() && tiers.tier(lp.header) == crate::Tier::Hot {
                    forwarded |= neighbors::run(f, graph, lp).is_some();
                    forwarded |= neighbors::cursors(f, graph, lp).is_some();
                }
            }
            for lp in &loops.loops {
                if lp.children.is_empty()
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && lp
                        .blocks
                        .iter()
                        .all(|bb| !f.blocks[bb.index()].region.is_valid())
                    && carry_slot::forward(f, graph, lp).is_some()
                {
                    forwarded = true;
                }
            }
            for lp in loops.loops.iter().filter(|lp| lp.children.is_empty()) {
                if tiers.tier(lp.header) == crate::Tier::Hot
                    && lp
                        .blocks
                        .iter()
                        .any(|&b| guards::select_store(f, graph, b).is_some())
                {
                    forwarded = true;
                }
            }
            forwarded |= carry_array::run(f, loops, tiers, cfg);
            if forwarded {
                f.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                preserved = PreservedAnalyses::NONE;
            }
        }
        if f.insts.iter().any(|i| i.op == Opcode::SRem) && srem_dispatch::fold_guards(f, analyses) {
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            preserved = PreservedAnalyses::NONE;
        }
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.iter().any(|i| i.op == Opcode::FDiv)
        {
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                if dyadic::run(f, lp, tiers).is_some() {
                    preserved = PreservedAnalyses::NONE;
                }
            }
        }
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.iter().any(|i| i.op == Opcode::VecExtractLane)
        {
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut counts = None;
            for lp in &loops.loops {
                if tiers.tier(lp.header) == crate::Tier::Hot
                    && strict_vec::squared_deltas(f, lp, &mut counts).is_some()
                {
                    preserved = PreservedAnalyses::NONE;
                }
            }
        }
        if f.insts.iter().any(|i| i.op == Opcode::Xor) {
            let mut counts = None;
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                if lp.blocks.len() == 1
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && masked_fold::run(f, lp.header, &mut counts)
                {
                    preserved = PreservedAnalyses::NONE;
                }
            }
        }
        let allow_wrapping_incr = cfg.target.target.arch != wz_target::Arch::X86_64;
        if conditions::run(f, module, analyses.cfg(f).rpo(), allow_wrapping_incr) {
            preserved = PreservedAnalyses::NONE;
        }
        let sunk = latch_iv::run(
            f,
            module,
            analyses,
            cfg.target.target.arch == wz_target::Arch::X86_64,
        );
        if f.insts
            .iter()
            .any(|i| matches!(i.op, Opcode::Neg | Opcode::Sub))
        {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut uses = None;
            let mut moved = false;
            for lp in loops
                .loops
                .iter()
                .filter(|lp| lp.children.is_empty() && tiers.tier(lp.header) == crate::Tier::Hot)
            {
                if lp.blocks.len() == 2
                    && let Some(parent) = lp.parent
                {
                    moved |=
                        limit::backward_slice(f, graph, lp, &loops.loops[parent.index()]).is_some();
                }
                moved |= bounded_step::hoist(f, graph, lp, &mut uses).is_some();
            }
            if moved {
                f.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                preserved = PreservedAnalyses::NONE;
            }
        }
        if f.insts.iter().any(|i| i.op == Opcode::Select) {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                let tier = tiers.tier(lp.header);
                if matches!(lp.blocks.len(), 1 | 2)
                    && tier == crate::Tier::Hot
                    && arg_extrema::run(f, graph, lp).is_some()
                {
                    preserved = PreservedAnalyses::NONE;
                }
                if tier == crate::Tier::Hot
                    && cfg.target.target.max_simd_width().bytes() >= 16
                    && allow_loop_expansion(cfg.level, tier, 80, 160)
                    && match lp.blocks.len() {
                        1 | 3 => stream_extrema::update(f, graph, lp).is_some(),
                        2 => stream_extrema::opposing(f, graph, lp).is_some(),
                        _ => false,
                    }
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    return Ok(PreservedAnalyses::NONE);
                }
                if lp.blocks.len() == 1
                    && tier == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, tier, 48, 128)
                    && strided_extrema::run(f, graph, lp).is_some()
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.iter().any(|i| i.op == Opcode::Store)
        {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                let tier = tiers.tier(lp.header);
                if lp.children.is_empty()
                    && (5..=19).contains(&lp.blocks.len())
                    && tier == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, tier, 100, 256)
                    && stencil::run(f, graph, lp).is_some()
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    preserved = PreservedAnalyses::NONE;
                    break;
                }
            }
        }
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.iter().any(|i| i.op == Opcode::Load)
        {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                let tier = tiers.tier(lp.header);
                if lp.blocks.len() == 4
                    && lp.children.is_empty()
                    && tier == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, tier, 128, 256)
                    && masked_sum::run(f, graph, lp).is_some()
                    || lp.blocks.len() == 1
                        && tier == crate::Tier::Hot
                        && allow_loop_expansion(cfg.level, tier, 48, 144)
                        && (quotient::run(f, graph, lp).is_some()
                            || cyclic::run(f, graph, lp).is_some())
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        if f.insts.iter().any(|i| i.op == Opcode::Branch) {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut uses = None;
            for lp in &loops.loops {
                if lp.blocks.len() == 1
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, crate::Tier::Hot, 48, 128)
                    && scan::rolling_sum(f, lp).is_some()
                {
                    f.recompute_cfg();
                    return Ok(PreservedAnalyses::NONE);
                }
                if lp.blocks.len() <= 2
                    && lp.children.is_empty()
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, crate::Tier::Hot, 48, 128)
                    && cfg.target.target.max_simd_width().bytes() >= 16
                    && mod_add_vec::run(f, module, graph, lp, cfg.target.target.arch).is_some()
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    return Ok(PreservedAnalyses::NONE);
                }
                if lp.blocks.len() == 2
                    && lp.children.is_empty()
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, crate::Tier::Hot, 48, 128)
                    && (scan::first_match(f, module, graph, lp, cfg.target.target.arch).is_some()
                        || insert_shift::run(f, module, graph, lp, cfg.target.target.arch)
                            .is_some()
                        || (cfg.target.target.max_simd_width().bytes() >= 16
                            && barycentric::run(f, module, graph, lp, cfg.target.target.arch)
                                .is_some()))
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    return Ok(PreservedAnalyses::NONE);
                }
                if lp.blocks.len() == 3
                    && lp.children.is_empty()
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, crate::Tier::Hot, 48, 128)
                    && scan::first_match_backward(f, module, graph, lp, cfg.target.target.arch)
                        .is_some()
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    return Ok(PreservedAnalyses::NONE);
                }
                if !lp.children.is_empty()
                    || !(3..=24).contains(&lp.blocks.len())
                    || tiers.tier(lp.header) != crate::Tier::Hot
                {
                    continue;
                }
                if conditions::opposite_signs(f, graph, lp).is_some()
                    || relax_ifconv::run(f, module, graph, lp).is_some()
                    || scan::forward(f, graph, lp).is_some()
                    || (allow_loop_expansion(cfg.level, crate::Tier::Hot, 48, 128)
                        && (arg_extrema::neighbors(f, graph, lp).is_some()
                            || bit_iters::run(f, graph, lp).is_some()
                            || compact::run(f, graph, lp, cfg.target.target.arch).is_some()
                            || scan::reuse_hit(f, graph, lp).is_some()
                            || probe::run(f, graph, lp).is_some()
                            || probe::filter::run(f, graph, lp).is_some()
                            || probe::skip_range(f, graph, lp, None, cfg.target.target.arch).is_some()))
                    || descent::run(f, graph, lp).is_some()
                    || limit::run(f, graph, lp, &mut uses).is_some()
                    || guards::checked_end(f, graph, lp, &mut uses).is_some()
                    || guards::interval(f, graph, lp.header, &mut uses).is_some()
                {
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        if f.insts.iter().any(|i| i.op == Opcode::Shl) {
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut uses = None;
            let mut scales = FxHashMap::default();
            for lp in &loops.loops {
                if lp.children.is_empty()
                    && (3..=24).contains(&lp.blocks.len())
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && let Some((old, new)) = scaled::run(f, lp, &mut uses)
                {
                    scales.insert(old, new);
                }
            }
            if !scales.is_empty() {
                batch_replace_uses(f, &scales);
                preserved = PreservedAnalyses::NONE;
            }
        }
        if hw_fma && f.insts.iter().any(|i| i.op == Opcode::FDiv) {
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut changed = false;
            for lp in &loops.loops {
                if lp.children.is_empty()
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, crate::Tier::Hot, 32, 96)
                {
                    changed |= scale::divide(f, lp);
                }
            }
            if changed {
                f.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                return Ok(PreservedAnalyses::NONE);
            }
        }
        if f.insts
            .iter()
            .any(|i| matches!(i.op, Opcode::SRem | Opcode::URem))
        {
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                if lp.blocks.len() == 1
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, crate::Tier::Hot, 96, 256)
                    && aligned_groups::run(f, lp).is_some()
                {
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        if lca_hoist::run(f, analyses) {
            preserved = PreservedAnalyses::NONE;
        }
        if crate::passes::instcombine_pred::instcombine_range::fold_dom_nonneg_srem_sdiv_to_unsigned(f) {
            preserved = PreservedAnalyses::NONE;
        }
        if crate::passes::small_unroll::late_unroll(f, module, analyses) {
            return Ok(PreservedAnalyses::NONE);
        }
        if sunk {
            return Ok(preserved.intersect(
                PreservedAnalyses::CFG_ONLY
                    .union(PreservedAnalyses::CALL_GRAPH)
                    .union(PreservedAnalyses::EFFECTS)
                    .union(PreservedAnalyses::COLD_TIER),
            ));
        }
        Ok(preserved)
    }
}

impl FpLoops {
    fn run_core(
        f: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if f.aux_calls
            .iter()
            .any(|c| c.target == wz_ir::CallTarget::Direct(f.id))
        {
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            if let [lp] = loops.loops.as_slice()
                && tiers.tier(lp.header) == crate::Tier::Hot
                && crate::passes::inline::tree::expand(f, lp).is_some()
            {
                f.recompute_cfg();
                return Ok(PreservedAnalyses::NONE);
            }
        }
        let products = f.insts.iter().any(|i| i.op == Opcode::FMul);
        // Recognize a nest before the inner loop acquires its own vector path.
        if products && cfg.target.target.max_simd_width().bytes() >= 16 {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                let tier = tiers.tier(lp.header);
                if lp.blocks.len() == 3
                    && lp.children.len() == 1
                    && tier == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, tier, 96, 192)
                    && row_products::tile::run(f, graph, lp).is_some()
                {
                    f.recompute_cfg();
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        let keys = f.blocks.len() >= 19
            && f.insts
                .iter()
                .filter(|i| i.op == Opcode::FCmp)
                .nth(2)
                .is_some();
        let copies = matches!(
            cfg.target.target.arch,
            wz_target::Arch::AArch64 | wz_target::Arch::X86_64
        ) && cfg.target.target.max_simd_width().bytes() >= 16
            && copy::has_candidate(f);
        let grids = cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.len() >= 40
            && f.insts.iter().any(|i| i.op == Opcode::LShr)
            && f.insts.iter().any(|i| i.op == Opcode::Store);
        let remainders = f.insts.iter().any(|i| i.op == Opcode::SRem);
        let mut changed = remat::run(f, module, analyses);
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts
                .iter()
                .filter(|i| i.op == Opcode::Store)
                .nth(1)
                .is_some()
            && f.insts
                .iter()
                .any(|i| matches!(i.op, Opcode::Or | Opcode::Xor | Opcode::And))
        {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                let tier = tiers.tier(lp.header);
                if lp.blocks.len() == 4
                    && lp.children.is_empty()
                    && tier == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, tier, 64, 144)
                    && row_bits::cache(f, graph, lp).is_some()
                {
                    f.recompute_cfg();
                    return Ok(PreservedAnalyses::NONE);
                }
            }
            changed |= row_bits::run(
                f,
                graph.rpo().iter().copied().filter(|b| {
                    loops.block_loop[b.index()].is_some() && tiers.tier(*b) == crate::Tier::Hot
                }),
            );
        }
        if remainders {
            let (graph, _, loops) = analyses.cfg_dom_loops(f);
            changed |= residue::run(f, graph, loops);
            changed |= offset_rem::run(f, analyses.cfg(f).rpo());
            let (_, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            if cfg.target.target.arch == wz_target::Arch::AArch64 {
                let mut uses = None;
                changed |= loops.loops.iter().any(|lp| {
                    lp.children.is_empty()
                        && lp.parent.is_some()
                        && (3..=32).contains(&lp.blocks.len())
                        && tiers.tier(lp.header) == crate::Tier::Hot
                        && distance::stride_three(f, lp, &mut uses).is_some()
                });
            }
            for lp in &loops.loops {
                if lp.children.is_empty() && tiers.tier(lp.header) == crate::Tier::Hot {
                    changed |= offset_rem::counted(f, lp).unwrap_or(false);
                }
            }
            changed |= offset_rem::pow2_phi_srem(f, loops);
            changed |= srem_dispatch::run(f, analyses);
            let (graph, _, _, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            if guards::dispatch(f, graph, tiers) {
                changed = true;
                analyses.invalidate(PreservedAnalyses::NONE);
            }
            let graph = analyses.cfg(f);
            changed |= offset_rem::indices(f, graph);
        }
        if f.blocks.len() >= 7
            && f.insts
                .iter()
                .filter(|i| i.op == Opcode::ICmp)
                .nth(3)
                .is_some()
        {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                if lp.children.is_empty()
                    && (5..=28).contains(&lp.blocks.len())
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && predicate::transform(f, graph, lp)
                {
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        if products && f.insts.iter().any(|i| i.op == Opcode::FNeg) {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for &bb in graph.rpo() {
                if loops.loop_of(bb).is_some()
                    && tiers.tier(bb) == crate::Tier::Hot
                    && f.insts[f.blocks[bb.index()].last_inst.index()].op == Opcode::Branch
                {
                    changed |= strict_vec::factor_sign(f, graph, bb).is_some();
                }
            }
            changed |= strict_vec::fold_fcmp_abs(f, graph.rpo());
        }
        if cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts.iter().any(|i| i.op == Opcode::Store)
        {
            if let Some(m) = module {
                let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
                for lp in &loops.loops {
                    if lp.children.is_empty()
                        && (5..=24).contains(&lp.blocks.len())
                        && tiers.tier(lp.header) == crate::Tier::Hot
                        && allow_loop_expansion(cfg.level, crate::Tier::Hot, 48, 128)
                        && probe::skip_range(f, graph, lp, Some(m), cfg.target.target.arch)
                            .is_some()
                    {
                        f.recompute_cfg();
                        analyses.invalidate(PreservedAnalyses::NONE);
                        changed = true;
                        break;
                    }
                }
            }
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                if lp.children.is_empty()
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && allow_loop_expansion(cfg.level, crate::Tier::Hot, 32, 96)
                    && sparse_store::run(f, module, graph, lp, cfg.target.target.arch).is_some()
                {
                    return Ok(PreservedAnalyses::NONE);
                }
            }
            if rare_extremum::run(f, graph, loops, tiers, cfg) {
                f.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                changed = true;
            }
        }
        if cfg.target.target.arch == wz_target::Arch::X86_64 {
            let (graph, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            if argmin_unroll::run(f, graph, dom, loops, tiers, cfg) {
                f.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                changed = true;
            }
        }
        if !(changed || products || keys || copies || grids) {
            return Ok(PreservedAnalyses::ALL);
        }
        if grids {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            let mut escaping = None;
            for lp in loops.loops.iter().rev() {
                let tier = tiers.tier(lp.header);
                if lp.children.is_empty()
                    && tier == crate::Tier::Hot
                    && !f.blocks[lp.header.index()].cold
                    && allow_loop_expansion(cfg.level, tier, 64, 280)
                    && wrapped_rows::transform(f, graph, lp, &mut escaping)
                {
                    changed = true;
                    f.recompute_cfg();
                    analyses.invalidate(PreservedAnalyses::NONE);
                    break;
                }
            }
        }
        if copies {
            let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            if copy::transform_all(f, graph, loops, tiers, cfg) {
                f.recompute_cfg();
                analyses.invalidate(PreservedAnalyses::NONE);
                changed = true;
            }
        }
        if products
            && cfg.target.target.max_simd_width().bytes() >= 16
            && f.insts
                .iter()
                .filter(|i| i.op == Opcode::FCmp)
                .nth(3)
                .is_some()
        {
            let (_, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            for lp in &loops.loops {
                if tiers.tier(lp.header) == crate::Tier::Hot {
                    changed |= store_count::transform(f, lp, dom);
                }
            }
        }
        let preserved = if changed {
            PreservedAnalyses::NONE
        } else {
            PreservedAnalyses::ALL
        };
        if !products && !keys {
            return Ok(preserved);
        }
        let (graph, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
        let mut windows_changed = false;
        for lp in loops.loops.iter().rev() {
            let tier = tiers.tier(lp.header);
            if !lp.children.is_empty()
                || f.blocks[lp.header.index()].cold
                || tier != crate::Tier::Hot
                || lp
                    .blocks
                    .iter()
                    .any(|bb| f.blocks[bb.index()].region.is_valid())
            {
                continue;
            }
            // Three guarded updates require at least a header plus
            // three sets of three-to-five arms and a join.
            if keys
                && (13..=80).contains(&lp.blocks.len())
                && allow_loop_expansion(cfg.level, tier, 64, 96)
                && best_key::transform(f, graph, dom, lp)
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if !products {
                continue;
            }
            if remainders
                && (3..=4).contains(&lp.blocks.len())
                && allow_loop_expansion(cfg.level, tier, 16, 120)
                && pending::run(f, graph, dom, lp)
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.blocks.len() == 3
                && allow_loop_expansion(cfg.level, tier, 64, 320)
                && excluded::transform(f, graph, lp, cfg.target.target.arch)
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.blocks.len() == 2
                && let Some(parent) = lp.parent
                && allow_loop_expansion(cfg.level, tier, 64, 768)
                && escape::try_batch(f, graph, lp, &loops.loops[parent.index()])
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if (2..=12).contains(&lp.blocks.len())
                && lp.latches.len() == 1
                && cfg.target.target.max_simd_width().bytes() >= 16
                && let Some(parent) = lp.parent
                && allow_loop_expansion(cfg.level, tier, 64, 768)
                && recurrence::batch_recurrence(f, graph, dom, lp, &loops.loops[parent.index()])
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.blocks.len() == 1
                && cfg.target.target.max_simd_width().bytes() >= 16
                && let Some(parent) = lp.parent
                && allow_loop_expansion(cfg.level, tier, 64, 512)
            {
                if windows::run(f, graph, lp, &loops.loops[parent.index()]).is_some() {
                    // Fall through so sibling loops in the same function (e.g. setup `series`)
                    // still receive their optimizations.
                    windows_changed = true;
                    break;
                }
                if nested::batch_nested(f, graph, dom, lp, &loops.loops[parent.index()]) {
                    return Ok(PreservedAnalyses::NONE);
                }
            }
            if lp.latches.len() == 2
                && allow_loop_expansion(cfg.level, tier, 64, 96)
                && fields::share(f, lp, dom)
            {
                fields::predicate(f, lp, graph);
                fields::join_latches(f, lp, graph);
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.blocks.len() == 1
                && allow_loop_expansion(cfg.level, tier, 64, 128)
                && pairs::try_pack(f, lp, graph.preds(lp.header))
            {
                return Ok(PreservedAnalyses::NONE);
            }
        }
        if windows_changed {
            changed = true;
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
        }
        if !products {
            return Ok(if changed {
                PreservedAnalyses::NONE
            } else {
                preserved
            });
        }
        let (graph, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
        if cfg.target.target.max_simd_width().bytes() >= 16 {
            let mut uses = None;
            for lp in loops.loops.iter().rev() {
                if lp.blocks.len() == 1
                    && tiers.tier(lp.header) == crate::Tier::Hot
                    && !f.blocks[lp.header.index()].cold
                    && !f.blocks[lp.header.index()].region.is_valid()
                    && strict_vec::slp_block(f, dom, lp, &mut uses)
                {
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        if guards::run(f, graph, tiers) {
            changed = true;
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
        }
        let (graph, dom, _, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
        if edges::run(f, graph, dom, tiers) {
            changed = true;
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
        }
        for _ in 0..4 {
            let (graph, dom, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
            if !series::run(f, graph, dom, loops, tiers, cfg) {
                break;
            }
            changed = true;
            f.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
        }
        let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
        if products && cfg.target.target.max_simd_width().bytes() >= 16 {
            let mut uses = None;
            for lp in &loops.loops {
                if lp.blocks.len() == 1
                    && allow_loop_expansion(cfg.level, tiers.tier(lp.header), 64, 240)
                    && ordered::transform(f, graph, lp, tiers, cfg.target.target.arch, &mut uses)
                        .is_some()
                {
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        // Search before mutating individual loops. All candidates can
        // share a single lazy use count for the entire function.
        let mut pair_counts = None;
        if products && cfg.target.target.max_simd_width().bytes() >= 16 {
            for lp in loops.loops.iter().rev() {
                if !lp.children.is_empty()
                    || tiers.tier(lp.header) != crate::Tier::Hot
                    || f.blocks[lp.header.index()].cold
                    || lp
                        .blocks
                        .iter()
                        .any(|b| f.blocks[b.index()].region.is_valid())
                {
                    continue;
                }
                if lp.blocks.len() == 1
                    && allow_loop_expansion(cfg.level, tiers.tier(lp.header), 64, 512)
                    && distance::nearest::transform(f, lp, cfg.target.target.arch)
                {
                    return Ok(PreservedAnalyses::NONE);
                }
                if distance::nearest::straight_line(
                    f,
                    graph,
                    &lp.blocks,
                    &mut pair_counts,
                    cfg.target.target.arch,
                ) {
                    return Ok(PreservedAnalyses::NONE);
                }
            }
        }
        let mut counts = None;
        for lp in loops.loops.iter().rev() {
            if !lp.children.is_empty()
                || tiers.tier(lp.header) != crate::Tier::Hot
                || f.blocks[lp.header.index()].cold
                || lp
                    .blocks
                    .iter()
                    .any(|b| f.blocks[b.index()].region.is_valid())
            {
                continue;
            }
            if allow_loop_expansion(cfg.level, crate::Tier::Hot, 64, 112)
                && filtered::transform(f, graph, loops, lp).is_some()
            {
                changed = true;
            }
            if distance::pack(f, graph, &lp.blocks, &mut pair_counts) {
                changed = true;
            }
            if lp.blocks.len() == 4
                && allow_loop_expansion(cfg.level, crate::Tier::Hot, 64, 128)
                && (distance::scan::transform(f, graph, lp)
                    || (cfg.target.target.max_simd_width().bytes() >= 16
                        && distance::scan_strided::transform(
                            f,
                            module,
                            graph,
                            lp,
                            cfg.target.target.arch,
                        )))
            {
                return Ok(PreservedAnalyses::NONE);
            }
            if lp.blocks.len() == 4 && root_guard::sink(f, graph, lp, &mut counts).is_some() {
                changed = true;
            }
            if lp.blocks.len() == 3 && lp.latches.len() == 1 && fields::predicate(f, lp, graph) {
                return Ok(PreservedAnalyses::NONE);
            }
        }

        if streams::sweep::run(f, module, graph, loops, tiers, cfg) {
            return Ok(PreservedAnalyses::NONE);
        }
        let fused = streams::fuse::transform(f, graph, loops, tiers, cfg);
        changed |= fused.is_some();
        for lp in loops.loops.iter().rev() {
            let tier = tiers.tier(lp.header);
            if lp.children.is_empty()
                && !fused.is_some_and(|headers| headers.contains(&lp.header))
                && tier == crate::Tier::Hot
                && !lp
                    .blocks
                    .iter()
                    .any(|bb| f.blocks[bb.index()].region.is_valid())
                && allow_loop_expansion(cfg.level, tier, 64, 128)
                && streams::transform(f, graph, lp, cfg.target.target.arch)
            {
                changed = true;
            }
        }
        if changed {
            f.recompute_cfg();
            return Ok(PreservedAnalyses::NONE);
        }
        Ok(PreservedAnalyses::ALL)
    }
}

fn def(f: &Function, v: ValueId) -> Option<Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize).copied()
}

fn binary_args(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != op || i.flags != InstFlags::NONE {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

fn array_index_8(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId)> {
    let (base, bytes) = binary_args(f, ptr, Opcode::PtrOffset)?;
    let (idx, scale) = binary_args(f, bytes, Opcode::Shl)?;
    (crate::passes::util::const_int_of(f, scale)? == (3, 64) && f.value_type(idx)? == TypeId::I64)
        .then_some((base, idx))
}

fn before(
    f: &mut Function,
    pos: InstId,
    op: Opcode,
    ty: TypeId,
    args: &[u32],
    aux: u16,
) -> ValueId {
    let (ops_start, ops_len) = f.push_operands(args);
    let result = f.alloc_value(f.insts.len() as u32, ty, ValueFlags::NONE);
    f.insert_inst_before(
        pos,
        Inst {
            op,
            flags: InstFlags::NONE,
            result,
            ops_start,
            ops_len,
            aux,
        },
    );
    result
}

fn incoming(f: &Function, i: Inst, pred: BlockId) -> Option<ValueId> {
    f.inst_raw_operands(&i)
        .as_chunks::<2>()
        .0
        .iter()
        .find(|p| p[0] == pred.raw())
        .map(|p| ValueId::new(p[1]))
}

fn add_edge(f: &mut Function, phi: ValueId, bb: BlockId, v: ValueId) {
    let id = f.values[phi.index()].def as usize;
    let mut args = f.inst_raw_operands(&f.insts[id]).to_vec();
    args.extend([bb.raw(), v.raw()]);
    let (start, len) = f.push_operands(&args);
    f.insts[id].ops_start = start;
    f.insts[id].ops_len = len;
}

/// A fast path may skip the entire scalar block only if it produces
/// no value used in a different block. Compute this lazily once for all
/// candidate single-block loops in the same version of the function.
fn live_out_blocks(f: &Function) -> Vec<bool> {
    let mut escapes = vec![false; f.blocks.len()];
    for (i, link) in f.insts.iter().zip(&f.inst_links) {
        if !link.block.is_valid() {
            continue;
        }
        for_each_inst_value_use(f, i, |v| {
            if let Some(meta) = f.value_meta(v)
                && !meta.flags.contains(ValueFlags::IS_PARAM)
            {
                let bb = f.inst_links[meta.def as usize].block;
                if bb.is_valid() && bb != link.block {
                    escapes[bb.index()] = true;
                }
            }
        });
    }
    escapes
}

fn swap_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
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
    }
}

fn invert_pred(pred: ICmpPred) -> ICmpPred {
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
}

#[cfg(test)]
#[path = "fp_loops/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "fp_loops/dependence_tests.rs"]
mod dependence_tests;
