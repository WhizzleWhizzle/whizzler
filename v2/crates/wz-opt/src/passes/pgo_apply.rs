//! Profile-application pass (`PgoApplyPass`) (`TS-1602`).
//!
//! Attaches `.wzpgo` v1 instrumentation or Auto-FDO sampling profiles onto [`wz_ir::Function`]
//! metadata (`pgo_entry_count`, `pgo_block_counts`, `pgo_edge_counts`, `pgo_cfg_hash`, and
//! derived `branch_weights`) right after early canonicalization so `HotFastPathSplitPass`,
//! `InlinePass` (early + late), `CfgSimplifyPass`, and `BisimulationIcfPass` consume exact
//! profile guidance.

use std::collections::BTreeMap;

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, Module};
use wz_runtime::ContentCache;
use wz_runtime::pgo::{WzPgoInstrRecord, WzPgoSampleRecord, normalize_pgo_symbol};

use crate::analysis::CfgInfo;
use crate::passes::pgo_util::{
    compute_pgo_cfg_hash, derive_branch_weights_from_pgo, reconstruct_from_mst_chords,
};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PgoMode, PreservedAnalyses};

/// Applies a loaded `.wzpgo` v1 profile to all matching defined functions in a [`Module`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PgoApplyPass;

/// Late PGO hot inlining round (`PgoMode::Use` + optimized only): re-runs [`crate::passes::InlinePass`]
/// right before `HeapOptPass` to inline hot sites exposed by devirtualization / `ConstSpecialize` / SCCP.
#[derive(Clone, Copy, Debug, Default)]
pub struct LatePgoInlinePass;

impl ModulePass for LatePgoInlinePass {
    fn name(&self) -> &'static str {
        "pgo-late-inline"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        // Post-LTO `InlinePass` runs after `ConstSpecializePass` and exposes constant-`.rodata`
        // constructor calls (e.g. `Client::post("http://...")` -> `IntoUrlSealed::into_url`)
        // right before `HeapOptPass`. Fold them here when the `-O3` ThinLTO oracle is active.
        let mut ctor_changed = false;
        if cfg.level == wz_target::OptLevel::Aggressive
            && !crate::optimize_for_size(cfg.level)
            && crate::passes::const_specialize::const_ctor_fold::has_scoped_const_ctor_oracle()
        {
            let mutated = crate::passes::const_specialize::const_ctor_fold::fold_const_ctors(module);
            if !mutated.is_empty() {
                ctor_changed = true;
                for fid in mutated {
                    analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
                }
            }
        }
        if cfg.pgo_mode != PgoMode::Use || !cfg.level.is_optimized() {
            return Ok(if ctor_changed {
                PreservedAnalyses::NONE
            } else {
                PreservedAnalyses::ALL
            });
        }
        let res = crate::passes::InlinePass.run(module, cfg, analyses, wfc6_cache)?;
        Ok(if ctor_changed { PreservedAnalyses::NONE } else { res })
    }
}

struct MergedInstr {
    entry_count: u64,
    block_counts: BTreeMap<u32, u64>,
    edge_counts: BTreeMap<(u32, u32), u64>,
}

struct MergedSample {
    total_samples: u64,
    line_samples: BTreeMap<(u32, u32), u64>,
    branch_pairs: BTreeMap<(u32, u32), u64>,
}

impl ModulePass for PgoApplyPass {
    fn name(&self) -> &'static str {
        "pgo-apply"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        _analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.pgo_mode != PgoMode::Use || !cfg.level.is_optimized() {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(ref profile) = cfg.pgo_profile else {
            return Ok(PreservedAnalyses::ALL);
        };
        if profile.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Normalize every record's symbol and saturating-merge duplicates (never overwrite!).
        let mut instr_by_sym_hash: FxHashMap<(String, u64), MergedInstr> = FxHashMap::default();
        for rec in &profile.instr_records {
            let norm = normalize_pgo_symbol(&rec.normalized_symbol);
            let slot = instr_by_sym_hash
                .entry((norm, rec.cfg_hash))
                .or_insert_with(|| MergedInstr {
                    entry_count: 0,
                    block_counts: BTreeMap::new(),
                    edge_counts: BTreeMap::new(),
                });
            merge_instr_into(slot, rec);
        }

        let mut sample_by_sym: FxHashMap<String, MergedSample> = FxHashMap::default();
        for rec in &profile.sample_records {
            let norm = normalize_pgo_symbol(&rec.normalized_symbol);
            let slot = sample_by_sym.entry(norm).or_insert_with(|| MergedSample {
                total_samples: 0,
                line_samples: BTreeMap::new(),
                branch_pairs: BTreeMap::new(),
            });
            merge_sample_into(slot, rec);
        }

        let mut applied_any = false;

        for func in &mut module.functions {
            if func.blocks.is_empty() || func.name.starts_with("__wz_pgo_") {
                continue;
            }
            let norm = normalize_pgo_symbol(&func.name);
            let cfg_hash = compute_pgo_cfg_hash(func);

            if let Some(irec) = instr_by_sym_hash.get(&(norm.clone(), cfg_hash)) {
                apply_instr_record(func, cfg_hash, irec);
                applied_any = true;
            } else if let Some(srec) = sample_by_sym.get(&norm) {
                apply_sample_record(func, cfg_hash, srec);
                applied_any = true;
            }
        }

        if applied_any {
            // Only metadata changed (CFG/Dom/Loop/Effects unchanged, ColdTier invalidated).
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn merge_instr_into(dst: &mut MergedInstr, rec: &WzPgoInstrRecord) {
    dst.entry_count = dst.entry_count.saturating_add(rec.entry_count);
    for &(bb, count) in &rec.block_counts {
        let e = dst.block_counts.entry(bb).or_insert(0);
        *e = e.saturating_add(count);
    }
    for &(src, dst_bb, count) in &rec.edge_counts {
        let e = dst.edge_counts.entry((src, dst_bb)).or_insert(0);
        *e = e.saturating_add(count);
    }
}

fn merge_sample_into(dst: &mut MergedSample, rec: &WzPgoSampleRecord) {
    dst.total_samples = dst.total_samples.saturating_add(rec.total_samples);
    for &(line, disc, count) in &rec.line_samples {
        let e = dst.line_samples.entry((line, disc)).or_insert(0);
        *e = e.saturating_add(count);
    }
    for &(src, dst_line, count) in &rec.branch_pairs {
        let e = dst.branch_pairs.entry((src, dst_line)).or_insert(0);
        *e = e.saturating_add(count);
    }
}

fn apply_instr_record(func: &mut Function, cfg_hash: u64, rec: &MergedInstr) {
    let num_blocks = func.blocks.len();
    func.pgo_cfg_hash = cfg_hash;
    func.pgo_block_counts.clear();
    func.pgo_edge_counts.clear();

    if !rec.block_counts.is_empty() {
        // Pre-reconstructed / explicit profile: apply exact entry, block, and edge counts
        // while strictly preserving `Some(0)` and `0` counts.
        func.pgo_entry_count = Some(rec.entry_count);
        for (&bb_raw, &count) in &rec.block_counts {
            if (bb_raw as usize) < num_blocks {
                func.set_pgo_block_count(BlockId::new(bb_raw), count);
            }
        }
        for (&(src_raw, dst_raw), &count) in &rec.edge_counts {
            if (src_raw as usize) < num_blocks && (dst_raw as usize) < num_blocks {
                func.set_pgo_edge_count(BlockId::new(src_raw), BlockId::new(dst_raw), count);
            }
        }
    } else {
        // Raw MST chord edge counts written by `PgoInstrumentPass`: reconstruct exact
        // entry, block, and edge counts via Kirchhoff flow conservation on the spanning tree.
        let chords: Vec<(u32, u32, u64)> = rec
            .edge_counts
            .iter()
            .map(|(&(s, d), &c)| (s, d, c))
            .collect();
        let (entry_count, block_counts, edge_counts) = reconstruct_from_mst_chords(func, &chords);
        func.pgo_entry_count = Some(entry_count);
        func.pgo_block_counts = block_counts;
        func.pgo_edge_counts = edge_counts;
    }

    derive_branch_weights_from_pgo(func);
}

fn apply_sample_record(func: &mut Function, cfg_hash: u64, rec: &MergedSample) {
    let cfg = CfgInfo::compute(func);
    let rpo = cfg.rpo();
    let num_blocks = func.blocks.len();
    func.pgo_cfg_hash = cfg_hash;
    func.pgo_block_counts.clear();
    func.pgo_edge_counts.clear();

    let total = rec.total_samples;
    func.pgo_entry_count = Some(total);

    if total == 0 || rpo.is_empty() {
        for bi in 0..num_blocks {
            func.set_pgo_block_count(BlockId::from_usize(bi), 0);
        }
        for &u in rpo {
            for &v in cfg.succs(u) {
                func.set_pgo_edge_count(u, v, 0);
            }
        }
        return;
    }

    // Build `source_line -> Vec<BlockId>` lookup from `func.locs`.
    // NEVER interpret raw sample line numbers or byte offsets as `BlockId` indices!
    let mut line_to_blocks: FxHashMap<u32, Vec<BlockId>> = FxHashMap::default();
    for &(bb, line) in &func.locs {
        if bb.is_valid() && bb.index() < num_blocks && line != 0 {
            line_to_blocks.entry(line).or_default().push(bb);
        }
    }

    let mut block_est = vec![0u64; num_blocks];
    block_est[rpo[0].index()] = total;

    // 1. Map `line_samples` strictly through `func.locs` when available.
    if !line_to_blocks.is_empty() {
        for (&(line, _disc), &count) in &rec.line_samples {
            if let Some(bbs) = line_to_blocks.get(&line) {
                let share = count / (bbs.len() as u64).max(1);
                for &bb in bbs {
                    block_est[bb.index()] = block_est[bb.index()].saturating_add(share);
                }
            }
        }
    }

    // 2. Map LBR `branch_pairs` `(src_line, dst_line, count)` strictly through `func.locs`
    //    matching actual CFG edges `(s -> d)` where `s` has `src_line` and `d` has `dst_line`.
    let mut explicit_edges: FxHashMap<(BlockId, BlockId), u64> = FxHashMap::default();
    if !line_to_blocks.is_empty() {
        for (&(src_line, dst_line), &count) in &rec.branch_pairs {
            let (Some(src_bbs), Some(dst_bbs)) =
                (line_to_blocks.get(&src_line), line_to_blocks.get(&dst_line))
            else {
                continue;
            };
            let mut matched_edges: Vec<(BlockId, BlockId)> = Vec::new();
            for &s in src_bbs {
                for &d in dst_bbs {
                    if cfg.succs(s).contains(&d) && !matched_edges.contains(&(s, d)) {
                        matched_edges.push((s, d));
                    }
                }
            }
            if matched_edges.is_empty() {
                continue;
            }
            let share = count / (matched_edges.len() as u64).max(1);
            for (s, d) in matched_edges {
                let slot = explicit_edges.entry((s, d)).or_insert(0);
                *slot = slot.saturating_add(share);
            }
        }
    }

    // 3. Forward-propagate along RPO to derive consistent block & edge counts.
    for &u in rpo {
        let u_cnt = block_est[u.index()];
        let succs = cfg.succs(u);
        if succs.is_empty() {
            continue;
        }
        if succs.len() == 1 {
            let v = succs[0];
            let ec = explicit_edges.get(&(u, v)).copied().unwrap_or(u_cnt);
            func.set_pgo_edge_count(u, v, ec);
            if !func.blocks[v.index()].cold && block_est[v.index()] < ec {
                block_est[v.index()] = ec;
            }
            continue;
        }
        let mut explicit_sum = 0u64;
        let mut any_explicit = false;
        for &v in succs {
            if let Some(&ec) = explicit_edges.get(&(u, v)) {
                explicit_sum = explicit_sum.saturating_add(ec);
                any_explicit = true;
            }
        }
        if any_explicit {
            for &v in succs {
                let ec = explicit_edges.get(&(u, v)).copied().unwrap_or(0);
                func.set_pgo_edge_count(u, v, ec);
                if block_est[v.index()] < ec {
                    block_est[v.index()] = ec;
                }
            }
            if explicit_sum > block_est[u.index()] {
                block_est[u.index()] = explicit_sum;
            }
        } else {
            let warm_succs: Vec<BlockId> = succs
                .iter()
                .copied()
                .filter(|&v| !func.blocks[v.index()].cold)
                .collect();
            let denom = warm_succs.len().max(1) as u64;
            for &v in succs {
                let ec = if func.blocks[v.index()].cold && !warm_succs.is_empty() {
                    0
                } else {
                    u_cnt / denom
                };
                func.set_pgo_edge_count(u, v, ec);
                if block_est[v.index()] < ec {
                    block_est[v.index()] = ec;
                }
            }
        }
    }

    for (bi, &cnt) in block_est.iter().enumerate() {
        func.set_pgo_block_count(BlockId::from_usize(bi), cnt);
    }

    derive_branch_weights_from_pgo(func);
}
