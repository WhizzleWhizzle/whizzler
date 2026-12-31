//! NEON byte loops with a single backedge. Collect independent plans before
//! editing the CFG so loop, dominance, and use information is built only once.

mod byte_predicate;
mod fixed_bytes;

use super::*;
use crate::passes::util::value_use_counts;
use std::cell::OnceCell;

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if cfg.level != wz_target::OptLevel::Aggressive
        || !matches!(
            cfg.target.target.features,
            wz_target::CpuFeatures::AArch64(cpu) if cpu.neon
        ) && !matches!(cfg.target.target.features, wz_target::CpuFeatures::X86_64(_))
        || crate::optimize_for_size(cfg.level)
        || analyses.loop_forest(f).loops.is_empty()
    {
        return false;
    }
    let (graph, _, loops, tiers) = analyses.cfg_dom_loops_cold_tiers(f, module);
    let uses = OnceCell::new();
    let mut fixed = Vec::new();
    let mut predicates = Vec::new();
    for lp in &loops.loops {
        let h = lp.header;
        if lp.blocks.len() != 1 || tiers.tier(h) == Tier::Cold {
            continue;
        }
        // Both patterns read a byte. Avoid constructing a counted loop or a
        // lane DAG for unrelated loops, e.g. integer arithmetic or hash probes.
        let mut read = false;
        let mut store = false;
        for id in f.block_insts(h) {
            let inst = &f.insts[id.index()];
            read |= inst.op == Opcode::Load && f.value_type(inst.result) == Some(TypeId::I8);
            store |= inst.op == Opcode::Store;
        }
        if !read {
            continue;
        }
        if store {
            if let Some(b) = match_counted_i64_loop(f, graph, lp, tiers, cfg)
                && let Some(plan) = fixed_bytes::analyze(f, &b, &uses, cfg.target.target.arch)
            {
                fixed.push(plan);
            }
        } else if let Some(plan) = byte_predicate::analyze(f, graph, h, &uses, cfg.target.target.arch) {
            predicates.push(plan);
        }
    }
    if fixed.is_empty() && predicates.is_empty() {
        return false;
    }
    // Emit scans first so replacements of fixed-loop outputs also update
    // any new uses introduced by the scans.
    let mut changed = !predicates.is_empty();
    for plan in predicates {
        byte_predicate::emit(f, plan);
    }
    changed |= fixed_bytes::apply(f, fixed);
    if changed {
        f.recompute_cfg();
        analyses.invalidate(PreservedAnalyses::NONE);
    }
    changed
}

/// Fixed maps can replace every use of a reduction result. A scan adds one
/// edge to an exit phi, so that phi must be the result's only external user.
fn live_outs_ok(
    f: &Function,
    h: BlockId,
    defs: &FxHashMap<ValueId, BlockId>,
    uses: &OnceCell<Vec<u32>>,
    result: Option<ValueId>,
    single_exit_use: bool,
) -> bool {
    live_outs_ok_with_hoistable_consts(f, h, defs, uses, result, single_exit_use, None)
}

/// Variant of [`live_outs_ok`] that optionally collects `ConstInt`/`ConstZero` values
/// defined inside `h` that also have external uses (e.g. GVN-merged constants in an
/// `h`-dominated `exit` block after zero-trip jump-threading) so the caller can hoist
/// those constants into the dominating preheader before bypassing `h`.
fn live_outs_ok_with_hoistable_consts(
    f: &Function,
    h: BlockId,
    defs: &FxHashMap<ValueId, BlockId>,
    uses: &OnceCell<Vec<u32>>,
    result: Option<ValueId>,
    single_exit_use: bool,
    mut hoist_consts: Option<&mut Vec<InstId>>,
) -> bool {
    let global = uses.get_or_init(|| value_use_counts(f));
    let mut local = FxHashMap::<ValueId, u32>::default();
    for id in f.block_insts(h) {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| {
            *local.entry(v).or_default() += 1
        });
    }
    for &v in defs.keys() {
        let count = local.get(&v).copied().unwrap_or(0);
        if Some(v) == result {
            if single_exit_use && count + 1 != global[v.index()] {
                return false;
            }
        } else if count != global[v.index()] {
            if let Some(ref mut out) = hoist_consts
                && let Some(meta) = f.value_meta(v)
                && !meta.flags.contains(ValueFlags::IS_PARAM)
                && let Some(inst) = f.insts.get(meta.def as usize)
                && matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero)
            {
                out.push(InstId::new(meta.def));
                continue;
            }
            return false;
        }
    }
    true
}
