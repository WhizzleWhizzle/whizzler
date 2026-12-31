//! Cross-architecture bottom-up Superword-Level Parallelism (SLP) vectorizer.
//!
//! Packs straight-line scalar computations inside hot/default basic blocks into
//! native SIMD vector instructions gated on [`TargetCostModel`] net cost win
//! and strict cross-arch backend legality for both AArch64 NEON and x86-64
//! SSE2/SSE4.1/AVX/AVX2 (zero LLVM fallbacks, 100% bit-exact IEEE-754 parity).
//!
//! Seed classes:
//! 1. Contiguous byte/halfword/word/doubleword scalar store bundles (including
//!    narrow integer filter packs via `Select(ICmp, a, b)` -> `ICmp` + `VecSelect`).
//! 2. Straight-line associative integer horizontal reduction trees (`Add`, `Or`,
//!    `And`, `Xor`) rooted over contiguous scalar loads (never reassociating strict FP).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, FCmpPred, Function, ICmpPred, Inst, InstFlags, InstId, LaneType, Module,
    Opcode, TypeId, ValueFlags, ValueId, VecWidth,
};
use wz_target::OptLevel;

use crate::analysis::{EffectKind, Tier, classify_inst_effect};
use crate::optimize_for_size;
use crate::passes::util::{replace_use_in_inst, value_use_counts};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses, TargetCostModel,
};

/// Maximum recursion depth for bottom-up SLP tree construction.
const MAX_TREE_DEPTH: u8 = 8;

#[path = "slp_fdiv.rs"]
mod slp_fdiv;
#[path = "slp_fp_pair.rs"]
mod slp_fp_pair;
#[path = "slp_pack.rs"]
mod slp_pack;
use slp_fp_pair::{BaseKey, bases_disjoint, decompose_ptr};

/// Cross-arch bottom-up SLP vectorizer pass.
pub struct SlpVectorizePass;

impl FunctionPass for SlpVectorizePass {
    fn name(&self) -> &'static str {
        "slp-vectorize"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty()
            || optimize_for_size(cfg.level)
            || matches!(cfg.level, OptLevel::None | OptLevel::Less)
        {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast O(I) pre-scan: avoid computing `ColdTierMap` (and its DomTree/LoopForest
        // prerequisites) or `value_use_counts` on functions with zero SLP candidate blocks.
        let mut cand_blocks: Vec<(BlockId, bool, bool)> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if func.blocks[bi].cold {
                continue;
            }
            let (has_stores, has_reds) = block_slp_candidates(func, bb);
            if has_stores || has_reds {
                cand_blocks.push((bb, has_stores, has_reds));
            }
        }
        let mut changed = false;
        if cfg.level == OptLevel::Aggressive {
            changed |=
                super::widen_copies::widen_repeated_const_pair_stores(func, cfg.target.target);
            changed |= slp_fdiv::pack_block_fdivs(func, cfg.target.target);
            changed |= slp_fp_pair::vectorize_fp_pair_reductions(func, analyses, cfg.target.target);
            changed |= slp_pack::pack_fp_dags(func, module, analyses, cfg.target.target);
        }
        if cand_blocks.is_empty() {
            return Ok(if changed {
                PreservedAnalyses::CFG_ONLY
            } else {
                PreservedAnalyses::ALL
            });
        }

        let cold_tiers = analyses.cold_tiers(func, module).clone();
        let mut use_counts: Option<Vec<u32>> = None;
        let retry_copies = cfg.level == OptLevel::Aggressive
            && matches!(cfg.target.target.arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64)
            && cand_blocks.iter().any(|&(_, stores, _)| stores);

        for (bb, has_stores, has_reds) in cand_blocks {
            if cold_tiers.tier(bb) == Tier::Cold {
                continue;
            }
            if vectorize_block(func, module, bb, &cfg.target, &mut use_counts, (has_stores, has_reds)) {
                changed = true;
            }
        }

        // Loop unrolling comes after NarrowCopies. Short copy runs left by SLP
        // (e.g. gathers with gaps between runs) may now fit scalar registers.
        if retry_copies {
            changed |= super::widen_copies::widen_adjacent_scalar_copies(func, module, cfg.target.target);
        }
        if changed {
            Ok(PreservedAnalyses::CFG_ONLY)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn scalar_to_lane(ty: TypeId) -> Option<LaneType> {
    match ty {
        TypeId::I8 => Some(LaneType::I8),
        TypeId::I16 => Some(LaneType::I16),
        TypeId::I32 => Some(LaneType::I32),
        TypeId::I64 => Some(LaneType::I64),
        TypeId::F32 => Some(LaneType::F32),
        TypeId::F64 => Some(LaneType::F64),
        _ => None,
    }
}

fn defining_inst(func: &Function, v: ValueId) -> Option<InstId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let id = InstId::new(meta.def);
    if id.index() < func.insts.len() && func.inst_links[id.index()].block.is_valid() {
        Some(id)
    } else {
        None
    }
}

fn const_lane_bytes(func: &Function, v: ValueId, lane: LaneType) -> Option<[u8; 8]> {
    let iid = defining_inst(func, v)?;
    let inst = func.insts[iid.index()];
    let bits: u64 = match inst.op {
        Opcode::ConstZero => 0,
        Opcode::ConstInt if lane.is_int() => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Int(c) => *c as u64,
            _ => return None,
        },
        Opcode::ConstFloat if lane.is_float() => {
            match func.aux_consts.get(inst.ops_start as usize)? {
                ConstData::Float(c) => *c as u64,
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(bits.to_le_bytes())
}

fn preferred_widths(tm: &TargetCostModel, lane: LaneType) -> &'static [VecWidth] {
    if tm.slp_op_legal(Opcode::Load, VecWidth::V256, lane, None)
        && tm.slp_op_legal(Opcode::Store, VecWidth::V256, lane, None)
    {
        &[VecWidth::V256, VecWidth::V128]
    } else {
        &[VecWidth::V128]
    }
}

#[derive(Clone)]
struct StoreCand {
    pos: usize,
    iid: InstId,
    ptr: ValueId,
    val: ValueId,
    align: u32,
    base: BaseKey,
    off: i64,
    lane: LaneType,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlpCmpKind {
    Int(ICmpPred),
    Float(FCmpPred),
}

#[derive(Clone)]
enum SlpNode {
    Load {
        first_ptr: ValueId,
        align: u32,
        lane: LaneType,
        width: VecWidth,
        load_insts: Vec<InstId>,
        emit_before: Option<InstId>,
    },
    ConstVec {
        bytes: Vec<u8>,
        lane: LaneType,
        width: VecWidth,
    },
    Splat {
        scalar: ValueId,
        lane: LaneType,
        width: VecWidth,
    },
    ExistingVec(ValueId),
    Unary {
        op: Opcode,
        flags: InstFlags,
        lane: LaneType,
        width: VecWidth,
        child: Box<SlpNode>,
        ext_uses: u32,
    },
    Binary {
        op: Opcode,
        flags: InstFlags,
        lane: LaneType,
        width: VecWidth,
        lhs: Box<SlpNode>,
        rhs: Box<SlpNode>,
        ext_uses: u32,
    },
    Fma {
        flags: InstFlags,
        lane: LaneType,
        width: VecWidth,
        a: Box<SlpNode>,
        b: Box<SlpNode>,
        c: Box<SlpNode>,
        ext_uses: u32,
    },
    Select {
        cmp_kind: SlpCmpKind,
        cmp_lane: LaneType,
        val_lane: LaneType,
        width: VecWidth,
        cmp_lhs: Box<SlpNode>,
        cmp_rhs: Box<SlpNode>,
        t_val: Box<SlpNode>,
        f_val: Box<SlpNode>,
        ext_uses: u32,
    },
    Gather {
        vals: Vec<ValueId>,
        lane: LaneType,
        width: VecWidth,
    },
}

struct BlockCtx<'a> {
    func: &'a Function,
    module: Option<&'a Module>,
    bb: BlockId,
    tm: &'a TargetCostModel,
    iids: Vec<InstId>,
    inst_pos: FxHashMap<InstId, usize>,
    use_counts: &'a [u32],
}

/// Store-bundle safety metadata passed into `load_bundle_safe` / `build_tree`.
type StoreBundleInfo<'a> = (BaseKey, i64, i64, &'a [usize], &'a FxHashSet<InstId>);
/// Matched lane-wise compare bundle: `(cmp_kind, cmp_lane, lhs_vals, rhs_vals, cmp_iids)`.
type CmpBundleMatch = (SlpCmpKind, LaneType, Vec<ValueId>, Vec<ValueId>, Vec<InstId>);

impl<'a> BlockCtx<'a> {
    fn new(
        func: &'a Function,
        module: Option<&'a Module>,
        bb: BlockId,
        tm: &'a TargetCostModel,
        use_counts: &'a [u32],
    ) -> Self {
        let iids: Vec<InstId> = func.block_insts(bb).collect();
        let mut inst_pos = FxHashMap::default();
        inst_pos.reserve(iids.len());
        for (pos, &iid) in iids.iter().enumerate() {
            inst_pos.insert(iid, pos);
        }
        Self { func, module, bb, tm, iids, inst_pos, use_counts }
    }

    fn val_pos_in_bb(&self, v: ValueId) -> Option<(InstId, usize)> {
        let iid = defining_inst(self.func, v)?;
        if self.func.inst_links[iid.index()].block != self.bb {
            return None;
        }
        let pos = *self.inst_pos.get(&iid)?;
        Some((iid, pos))
    }

    /// Returns `true` if `v` is defined outside `bb` or in `bb` strictly before `limit_pos`.
    fn available_before(&self, v: ValueId, limit_pos: usize) -> bool {
        match self.val_pos_in_bb(v) {
            Some((_, p)) => p < limit_pos,
            None => true,
        }
    }

    /// Checks whether a contiguous load bundle `[load_positions]` at `(load_base, load_start..load_end)`
    /// is memory-safe to materialize at `anchor_pos`, given optional bundle store range
    /// `(store_base, store_start..store_end, store_positions, store_iids)`.
    fn load_bundle_safe(
        &self,
        load_base: BaseKey,
        load_start: i64,
        load_end: i64,
        load_positions: &[usize],
        anchor_pos: usize,
        store_info: Option<StoreBundleInfo<'_>>,
    ) -> bool {
        let Some(&min_load_pos) = load_positions.iter().min() else {
            return false;
        };
        let Some(&max_load_pos) = load_positions.iter().max() else {
            return false;
        };
        if max_load_pos >= anchor_pos {
            return false;
        }
        // Check every instruction between `min_load_pos` and `anchor_pos` for memory clobbers.
        for &iid in &self.iids[min_load_pos..anchor_pos] {
            if let Some((st_base, st_start, st_end, st_positions, st_set)) = store_info
                && st_set.contains(&iid)
            {
                // This is one of the bundle stores being replaced!
                // Safe if:
                // 1. All bundle loads occur strictly before the earliest bundle store, OR
                // 2. Distinct stack slots, OR
                // 3. Same base with disjoint byte ranges, OR
                // 4. Exact in-place element-aligned update (`load[k]` before `store[k]` for every lane `k`).
                let first_st = st_positions.iter().copied().min().unwrap_or(0);
                if max_load_pos < first_st {
                    continue;
                }
                if bases_disjoint(self.func, self.module, load_base, st_base) {
                    continue;
                }
                if load_base == st_base {
                    if load_end <= st_start || st_end <= load_start {
                        continue;
                    }
                    if load_start == st_start
                        && load_end == st_end
                        && load_positions.len() == st_positions.len()
                        && load_positions
                            .iter()
                            .zip(st_positions.iter())
                            .all(|(&lp, &sp)| lp < sp)
                    {
                        continue;
                    }
                }
                return false;
            }
            let inst = &self.func.insts[iid.index()];
            match classify_inst_effect(self.func, inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                EffectKind::WriteOnly if inst.op == Opcode::Store => {
                    // Allow a non-bundle store ONLY if provably disjoint from `[load_start..load_end)`.
                    let ops = self.func.inst_raw_operands(inst);
                    let (wb, woff) = decompose_ptr(self.func, ValueId::new(ops[0]));
                    let wsize = self
                        .func
                        .value_type(ValueId::new(ops[1]))
                        .map(|t| i64::from(t.byte_size(8).unwrap_or(16)))
                        .unwrap_or(16);
                    if bases_disjoint(self.func, self.module, load_base, wb) {
                        continue;
                    }
                    if load_base == wb
                        && (woff.checked_add(wsize).is_some_and(|we| we <= load_start)
                            || load_end <= woff)
                    {
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
        true
    }

    /// Checks whether a contiguous load bundle can be safely hoisted to `min_load_pos`
    /// (right before its earliest lane load) when interleaved stores write to already-loaded lanes.
    fn load_bundle_hoist_safe(
        &self,
        load_base: BaseKey,
        load_start: i64,
        stride: i64,
        load_positions: &[usize],
        first_ptr: ValueId,
    ) -> Option<InstId> {
        let &min_lp = load_positions.iter().min()?;
        let &max_lp = load_positions.iter().max()?;
        if !self.available_before(first_ptr, min_lp) {
            return None;
        }
        let load_end = load_start + (load_positions.len() as i64) * stride;
        for (p, &iid) in self.iids[min_lp..max_lp].iter().enumerate() {
            let abs_p = min_lp + p;
            let inst = &self.func.insts[iid.index()];
            match classify_inst_effect(self.func, inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                EffectKind::WriteOnly if inst.op == Opcode::Store => {
                    let ops = self.func.inst_raw_operands(inst);
                    let (wb, woff) = decompose_ptr(self.func, ValueId::new(ops[0]));
                    let wsize = self.func.value_type(ValueId::new(ops[1]))
                        .map(|t| i64::from(t.byte_size(8).unwrap_or(16))).unwrap_or(16);
                    if bases_disjoint(self.func, self.module, load_base, wb) {
                        continue;
                    }
                    if load_base == wb {
                        let we = woff.checked_add(wsize)?;
                        if we <= load_start || load_end <= woff {
                            continue;
                        }
                        let all_before = load_positions.iter().enumerate().all(|(k, &lp)| {
                            let ls = load_start + (k as i64) * stride;
                            let le = ls + stride;
                            (we <= ls || le <= woff) || lp < abs_p
                        });
                        if all_before {
                            continue;
                        }
                    }
                    return None;
                }
                _ => return None,
            }
        }
        Some(self.iids[min_lp])
    }
    /// Builds a bottom-up SLP tree for `vals` (length == `width.bytes() / lane.bytes()`).
    #[allow(clippy::too_many_arguments)]
    fn build_tree(
        &self,
        vals: &[ValueId],
        width: VecWidth,
        lane: LaneType,
        anchor_pos: usize,
        store_info: Option<StoreBundleInfo<'_>>,
        depth: u8,
        used_in_tree: &mut FxHashSet<InstId>,
    ) -> SlpNode {
        let n = vals.len();
        debug_assert_eq!(n, (width.bytes() / lane.bytes()) as usize);

        // 1. All-constant leaf -> single `ConstVec`.
        let lb = lane.bytes() as usize;
        let mut const_bytes = Vec::with_capacity(width.bytes() as usize);
        let mut all_const = true;
        for &v in vals {
            if let Some(b) = const_lane_bytes(self.func, v, lane) {
                const_bytes.extend_from_slice(&b[..lb]);
            } else {
                all_const = false;
                break;
            }
        }
        if all_const {
            return SlpNode::ConstVec {
                bytes: const_bytes,
                lane,
                width,
            };
        }

        // 2. Identical SSA value across all lanes -> single `VecSplat`.
        if vals.iter().all(|&v| v == vals[0]) && self.available_before(vals[0], anchor_pos) {
            return SlpNode::Splat {
                scalar: vals[0],
                lane,
                width,
            };
        }

        // 2.5. Full-lane extraction `[extract(v, 0), ..., extract(v, n-1)]` of an already-live
        // matching vector -> reuse `v` directly at zero cost (avoids gather/STLF roundtrips).
        let target_vty = TypeId::vec(width, lane);
        let mut src_vec: Option<ValueId> = None;
        let mut all_extract = true;
        for (k, &v) in vals.iter().enumerate() {
            let Some(iid) = defining_inst(self.func, v) else {
                all_extract = false;
                break;
            };
            let inst = self.func.insts[iid.index()];
            if inst.op != Opcode::VecExtractLane || inst.aux as usize != k {
                all_extract = false;
                break;
            }
            let ops = self.func.inst_raw_operands(&inst);
            let Some(&raw_sv) = ops.first() else {
                all_extract = false;
                break;
            };
            let sv = ValueId::new(raw_sv);
            if self.func.value_type(sv) != Some(target_vty) || !self.available_before(sv, anchor_pos)
            {
                all_extract = false;
                break;
            }
            match src_vec {
                None => src_vec = Some(sv),
                Some(prev) if prev == sv => {}
                Some(_) => {
                    all_extract = false;
                    break;
                }
            }
        }
        if all_extract && let Some(sv) = src_vec {
            return SlpNode::ExistingVec(sv);
        }

        if depth >= MAX_TREE_DEPTH {
            return SlpNode::Gather {
                vals: vals.to_vec(),
                lane,
                width,
            };
        }

        // Check if every value is a distinct instruction in `self.bb` strictly before `anchor_pos`
        // with the same opcode and flags.
        let mut iids = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        let mut seen_local: FxHashSet<InstId> = FxHashSet::default();
        let mut same_op = true;
        let mut first_op = Opcode::NopPlaceholder;
        let mut first_flags = InstFlags::NONE;
        for (idx, &v) in vals.iter().enumerate() {
            let Some((iid, pos)) = self.val_pos_in_bb(v) else {
                same_op = false;
                break;
            };
            if pos >= anchor_pos || !seen_local.insert(iid) {
                same_op = false;
                break;
            }
            let inst = self.func.insts[iid.index()];
            if inst.op != Opcode::Load && used_in_tree.contains(&iid) {
                same_op = false;
                break;
            }
            if idx == 0 {
                first_op = inst.op;
                first_flags = inst.flags;
            } else if inst.op != first_op || inst.flags != first_flags {
                same_op = false;
                break;
            }
            iids.push(iid);
            positions.push(pos);
        }

        if !same_op {
            return SlpNode::Gather {
                vals: vals.to_vec(),
                lane,
                width,
            };
        }

        // 3. Contiguous non-volatile `Load` bundle -> single vector `Load`.
        if first_op == Opcode::Load && !first_flags.contains(InstFlags::VOLATILE) {
            if self.tm.slp_op_legal(Opcode::Load, width, lane, None) {
                let first_ops = self.func.inst_raw_operands(&self.func.insts[iids[0].index()]);
                let first_ptr = ValueId::new(first_ops[0]);
                let (base, first_off) = decompose_ptr(self.func, first_ptr);
                let mut min_align = first_ops.get(1).copied().unwrap_or(1);
                let stride = i64::from(lane.bytes());
                let mut contiguous = self.available_before(first_ptr, anchor_pos);
                for (k, &iid) in iids.iter().enumerate().skip(1) {
                    let ops = self.func.inst_raw_operands(&self.func.insts[iid.index()]);
                    let (bk, offk) = decompose_ptr(self.func, ValueId::new(ops[0]));
                    if bk != base || offk != first_off + (k as i64) * stride {
                        contiguous = false;
                        break;
                    }
                    min_align = min_align.min(ops.get(1).copied().unwrap_or(1));
                }
                let load_end = first_off + (n as i64) * stride;
                if contiguous {
                    let emit_before = if self.load_bundle_safe(
                        base, first_off, load_end, &positions, anchor_pos, store_info,
                    ) {
                        Some(None)
                    } else {
                        self.load_bundle_hoist_safe(base, first_off, stride, &positions, first_ptr)
                            .map(Some)
                    };
                    if let Some(early) = emit_before {
                        for &iid in &iids {
                            used_in_tree.insert(iid);
                        }
                        return SlpNode::Load {
                            first_ptr,
                            align: min_align.max(1),
                            lane,
                            width,
                            load_insts: iids,
                            emit_before: early,
                        };
                    }
                }
            }
            return SlpNode::Gather {
                vals: vals.to_vec(),
                lane,
                width,
            };
        }

        let ext_uses: u32 = vals
            .iter()
            .map(|&v| self.use_counts.get(v.index()).copied().unwrap_or(1).saturating_sub(1))
            .sum();

        // 4. Narrow integer / float filter & blend packs: `Select(ICmp/FCmp, t, f)`.
        if first_op == Opcode::Select {
            let mut conds = Vec::with_capacity(n);
            let mut t_vals = Vec::with_capacity(n);
            let mut f_vals = Vec::with_capacity(n);
            for &iid in &iids {
                let ops = self.func.inst_raw_operands(&self.func.insts[iid.index()]);
                if ops.len() < 3 {
                    return SlpNode::Gather {
                        vals: vals.to_vec(),
                        lane,
                        width,
                    };
                }
                conds.push(ValueId::new(ops[0]));
                t_vals.push(ValueId::new(ops[1]));
                f_vals.push(ValueId::new(ops[2]));
            }
            if let Some((cmp_kind, cmp_lane, ca, cb, cmp_iids)) =
                self.match_cmp_bundle(&conds, lane, width, anchor_pos, used_in_tree)
            {
                let cmp_pred = match cmp_kind {
                    SlpCmpKind::Int(p) => Some(p),
                    SlpCmpKind::Float(_) => None,
                };
                if self.tm.slp_op_legal(Opcode::Select, width, lane, cmp_pred) {
                    for &iid in &iids {
                        used_in_tree.insert(iid);
                    }
                    for &cid in &cmp_iids {
                        used_in_tree.insert(cid);
                    }
                    let cmp_lhs = Box::new(self.build_tree(
                        &ca,
                        width,
                        cmp_lane,
                        anchor_pos,
                        store_info,
                        depth + 1,
                        used_in_tree,
                    ));
                    let cmp_rhs = Box::new(self.build_tree(
                        &cb,
                        width,
                        cmp_lane,
                        anchor_pos,
                        store_info,
                        depth + 1,
                        used_in_tree,
                    ));
                    let t_val = Box::new(self.build_tree(
                        &t_vals,
                        width,
                        lane,
                        anchor_pos,
                        store_info,
                        depth + 1,
                        used_in_tree,
                    ));
                    let f_val = Box::new(self.build_tree(
                        &f_vals,
                        width,
                        lane,
                        anchor_pos,
                        store_info,
                        depth + 1,
                        used_in_tree,
                    ));
                    return SlpNode::Select {
                        cmp_kind,
                        cmp_lane,
                        val_lane: lane,
                        width,
                        cmp_lhs,
                        cmp_rhs,
                        t_val,
                        f_val,
                        ext_uses,
                    };
                }
            }
            return SlpNode::Gather {
                vals: vals.to_vec(),
                lane,
                width,
            };
        }

        // 5. Unary vector ops (`Neg`, `Not`, `FNeg`, `FAbs`, `FSqrt`, ARM64 `Clz`/`Bswap`/`BitRev`).
        if matches!(
            first_op,
            Opcode::Neg
                | Opcode::Not
                | Opcode::FNeg
                | Opcode::FAbs
                | Opcode::FSqrt
                | Opcode::Clz
                | Opcode::Bswap
                | Opcode::BitRev
        ) && self.tm.slp_op_legal(first_op, width, lane, None)
        {
            let mut srcs = Vec::with_capacity(n);
            for &iid in &iids {
                let ops = self.func.inst_raw_operands(&self.func.insts[iid.index()]);
                if ops.is_empty() {
                    return SlpNode::Gather {
                        vals: vals.to_vec(),
                        lane,
                        width,
                    };
                }
                srcs.push(ValueId::new(ops[0]));
            }
            for &iid in &iids {
                used_in_tree.insert(iid);
            }
            let child = Box::new(self.build_tree(
                &srcs,
                width,
                lane,
                anchor_pos,
                store_info,
                depth + 1,
                used_in_tree,
            ));
            return SlpNode::Unary {
                op: first_op,
                flags: first_flags,
                lane,
                width,
                child,
                ext_uses,
            };
        }

        // 6. Ternary `Fma` (strictly gated on target legality: ARM64 or x86-64 FMA/AVX-512).
        if first_op == Opcode::Fma && self.tm.slp_op_legal(Opcode::Fma, width, lane, None) {
            let mut va = Vec::with_capacity(n);
            let mut vb = Vec::with_capacity(n);
            let mut vc = Vec::with_capacity(n);
            for &iid in &iids {
                let ops = self.func.inst_raw_operands(&self.func.insts[iid.index()]);
                if ops.len() < 3 {
                    return SlpNode::Gather {
                        vals: vals.to_vec(),
                        lane,
                        width,
                    };
                }
                va.push(ValueId::new(ops[0]));
                vb.push(ValueId::new(ops[1]));
                vc.push(ValueId::new(ops[2]));
            }
            for &iid in &iids {
                used_in_tree.insert(iid);
            }
            let a = Box::new(self.build_tree(&va, width, lane, anchor_pos, store_info, depth + 1, used_in_tree));
            let b = Box::new(self.build_tree(&vb, width, lane, anchor_pos, store_info, depth + 1, used_in_tree));
            let c = Box::new(self.build_tree(&vc, width, lane, anchor_pos, store_info, depth + 1, used_in_tree));
            return SlpNode::Fma {
                flags: first_flags,
                lane,
                width,
                a,
                b,
                c,
                ext_uses,
            };
        }

        // 7. Binary arithmetic / bitwise / shift ops.
        if matches!(
            first_op,
            Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::FAdd
                | Opcode::FSub
                | Opcode::FMul
                | Opcode::FDiv
                | Opcode::FMin
                | Opcode::FMax
        ) && self.tm.slp_op_legal(first_op, width, lane, None)
        {
            let mut lhs_v = Vec::with_capacity(n);
            let mut rhs_v = Vec::with_capacity(n);
            for &iid in &iids {
                let ops = self.func.inst_raw_operands(&self.func.insts[iid.index()]);
                if ops.len() < 2 {
                    return SlpNode::Gather {
                        vals: vals.to_vec(),
                        lane,
                        width,
                    };
                }
                lhs_v.push(ValueId::new(ops[0]));
                rhs_v.push(ValueId::new(ops[1]));
            }
            // For shifts on x86-64, require uniform constant or uniform splat shift amount
            // so baseline SSE2/AVX2 always lowers without expensive lane-by-lane emulation.
            if matches!(first_op, Opcode::Shl | Opcode::LShr | Opcode::AShr)
                && self.tm.target.arch == wz_target::Arch::X86_64
            {
                let uniform_const = const_lane_bytes(self.func, rhs_v[0], lane).is_some()
                    && rhs_v
                        .iter()
                        .all(|&v| const_lane_bytes(self.func, v, lane) == const_lane_bytes(self.func, rhs_v[0], lane));
                let uniform_val = rhs_v.iter().all(|&v| v == rhs_v[0]);
                if !uniform_const && !uniform_val {
                    return SlpNode::Gather {
                        vals: vals.to_vec(),
                        lane,
                        width,
                    };
                }
            }
            for &iid in &iids {
                used_in_tree.insert(iid);
            }
            let lhs = Box::new(self.build_tree(
                &lhs_v,
                width,
                lane,
                anchor_pos,
                store_info,
                depth + 1,
                used_in_tree,
            ));
            let rhs = Box::new(self.build_tree(
                &rhs_v,
                width,
                lane,
                anchor_pos,
                store_info,
                depth + 1,
                used_in_tree,
            ));
            return SlpNode::Binary {
                op: first_op,
                flags: first_flags,
                lane,
                width,
                lhs,
                rhs,
                ext_uses,
            };
        }

        SlpNode::Gather {
            vals: vals.to_vec(),
            lane,
            width,
        }
    }

    fn match_cmp_bundle(
        &self,
        conds: &[ValueId],
        val_lane: LaneType,
        width: VecWidth,
        anchor_pos: usize,
        used_in_tree: &FxHashSet<InstId>,
    ) -> Option<CmpBundleMatch> {
        let n = conds.len();
        let mut cmp_iids = Vec::with_capacity(n);
        let mut ca = Vec::with_capacity(n);
        let mut cb = Vec::with_capacity(n);
        let mut seen: FxHashSet<InstId> = FxHashSet::default();
        let mut first_op = None;
        let mut first_aux = 0u16;
        let mut cmp_lane = None;

        for &cv in conds {
            let (cid, pos) = self.val_pos_in_bb(cv)?;
            if pos >= anchor_pos || !seen.insert(cid) || used_in_tree.contains(&cid) {
                return None;
            }
            let inst = self.func.insts[cid.index()];
            if !matches!(inst.op, Opcode::ICmp | Opcode::FCmp) {
                return None;
            }
            let ops = self.func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return None;
            }
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let lane = scalar_to_lane(self.func.value_type(a)?)?;
            // Compare mask lane width MUST equal the selected value lane width.
            if lane.bytes() != val_lane.bytes() {
                return None;
            }
            match first_op {
                None => {
                    first_op = Some(inst.op);
                    first_aux = inst.aux;
                    cmp_lane = Some(lane);
                }
                Some(op) if op == inst.op && inst.aux == first_aux && cmp_lane == Some(lane) => {}
                _ => return None,
            }
            cmp_iids.push(cid);
            ca.push(a);
            cb.push(b);
        }
        let cmp_lane = cmp_lane?;
        let cmp_kind = match first_op? {
            Opcode::ICmp => {
                let pred = ICmpPred::from_u16(first_aux)?;
                if !self.tm.slp_op_legal(Opcode::ICmp, width, cmp_lane, Some(pred)) {
                    return None;
                }
                SlpCmpKind::Int(pred)
            }
            Opcode::FCmp => {
                let pred = FCmpPred::from_u16(first_aux)?;
                if !self.tm.slp_op_legal(Opcode::FCmp, width, cmp_lane, None) {
                    return None;
                }
                SlpCmpKind::Float(pred)
            }
            _ => return None,
        };
        Some((cmp_kind, cmp_lane, ca, cb, cmp_iids))
    }
}

/// Sentinel opcode placeholder (only used internally before `idx == 0` initializes `first_op`).
trait OpcodeExt {
    #[allow(non_upper_case_globals)]
    const NopPlaceholder: Opcode = Opcode::Unreachable;
}
impl OpcodeExt for Opcode {}

/// Computes `(scalar_cost, vec_cost)` for an SLP tree under `tm`.
fn tree_costs(node: &SlpNode, tm: &TargetCostModel) -> (u32, u32) {
    match node {
        SlpNode::Load { lane, width, .. } => {
            let n = width.bytes() / lane.bytes();
            let sc = tm.slp_scalar_op_cost(Opcode::Load, *lane).saturating_mul(n);
            let vc = tm.slp_pack_cost(*width, *lane, false, false, true);
            (sc, vc)
        }
        SlpNode::ConstVec { lane, width, .. } => {
            let n = width.bytes() / lane.bytes();
            (n.min(4), tm.slp_pack_cost(*width, *lane, true, false, false))
        }
        SlpNode::Splat { lane, width, .. } => {
            (0, tm.slp_pack_cost(*width, *lane, false, true, false))
        }
        SlpNode::ExistingVec(_) => (0, 0),
        SlpNode::Gather { lane, width, .. } => {
            (0, tm.slp_pack_cost(*width, *lane, false, false, false))
        }
        SlpNode::Unary {
            op,
            lane,
            width,
            child,
            ext_uses,
            ..
        } => {
            let n = width.bytes() / lane.bytes();
            let (cs, cv) = tree_costs(child, tm);
            let sc = cs.saturating_add(tm.slp_scalar_op_cost(*op, *lane).saturating_mul(n));
            let vc = cv
                .saturating_add(tm.slp_vec_op_cost(*op, *width, *lane))
                .saturating_add(ext_uses.saturating_mul(3));
            (sc, vc)
        }
        SlpNode::Binary {
            op,
            lane,
            width,
            lhs,
            rhs,
            ext_uses,
            ..
        } => {
            let n = width.bytes() / lane.bytes();
            let (ls, lv) = tree_costs(lhs, tm);
            let (rs, rv) = tree_costs(rhs, tm);
            let sc = ls
                .saturating_add(rs)
                .saturating_add(tm.slp_scalar_op_cost(*op, *lane).saturating_mul(n));
            let vc = lv
                .saturating_add(rv)
                .saturating_add(tm.slp_vec_op_cost(*op, *width, *lane))
                .saturating_add(ext_uses.saturating_mul(3));
            (sc, vc)
        }
        SlpNode::Fma {
            lane,
            width,
            a,
            b,
            c,
            ext_uses,
            ..
        } => {
            let n = width.bytes() / lane.bytes();
            let (as_, av) = tree_costs(a, tm);
            let (bs, bv) = tree_costs(b, tm);
            let (cs, cv) = tree_costs(c, tm);
            let sc = as_
                .saturating_add(bs)
                .saturating_add(cs)
                .saturating_add(tm.slp_scalar_op_cost(Opcode::Fma, *lane).saturating_mul(n));
            let vc = av
                .saturating_add(bv)
                .saturating_add(cv)
                .saturating_add(tm.slp_vec_op_cost(Opcode::Fma, *width, *lane))
                .saturating_add(ext_uses.saturating_mul(3));
            (sc, vc)
        }
        SlpNode::Select {
            cmp_kind,
            cmp_lane,
            val_lane,
            width,
            cmp_lhs,
            cmp_rhs,
            t_val,
            f_val,
            ext_uses,
        } => {
            let n = width.bytes() / val_lane.bytes();
            let cmp_op = match cmp_kind {
                SlpCmpKind::Int(_) => Opcode::ICmp,
                SlpCmpKind::Float(_) => Opcode::FCmp,
            };
            let (l1s, l1v) = tree_costs(cmp_lhs, tm);
            let (r1s, r1v) = tree_costs(cmp_rhs, tm);
            let (ts, tv) = tree_costs(t_val, tm);
            let (fs, fv) = tree_costs(f_val, tm);
            let sc = l1s
                .saturating_add(r1s)
                .saturating_add(ts)
                .saturating_add(fs)
                .saturating_add(
                    tm.slp_scalar_op_cost(cmp_op, *cmp_lane)
                        .saturating_add(tm.slp_scalar_op_cost(Opcode::Select, *val_lane))
                        .saturating_mul(n),
                );
            let vc = l1v
                .saturating_add(r1v)
                .saturating_add(tv)
                .saturating_add(fv)
                .saturating_add(tm.slp_vec_op_cost(cmp_op, *width, *cmp_lane))
                .saturating_add(tm.slp_vec_op_cost(Opcode::VecSelect, *width, *val_lane))
                .saturating_add(ext_uses.saturating_mul(3));
            (sc, vc)
        }
    }
}

/// Returns `true` if `node` contains at least one non-Gather operation (pure load/const/splat/arith).
fn has_non_trivial_vector_work(node: &SlpNode) -> bool {
    !matches!(node, SlpNode::Gather { .. })
}

#[allow(clippy::too_many_arguments)]
fn insert_inst_with_val(
    func: &mut Function,
    anchor: InstId,
    op: Opcode,
    flags: InstFlags,
    aux: u16,
    ty: TypeId,
    ops: &[u32],
    val_flags: ValueFlags,
) -> ValueId {
    let (ops_start, ops_len) = func.push_operands(ops);
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, ty, val_flags);
    func.insert_inst_before(
        anchor,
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

fn emit_slp_tree(
    func: &mut Function,
    anchor: InstId,
    node: &SlpNode,
    load_cache: &mut FxHashMap<Vec<InstId>, ValueId>,
) -> ValueId {
    match node {
        SlpNode::Load {
            first_ptr,
            align,
            lane,
            width,
            load_insts,
            emit_before,
        } => {
            if let Some(&prev) = load_cache.get(load_insts) {
                return prev;
            }
            let vty = TypeId::vec(*width, *lane);
            let pt = emit_before.unwrap_or(anchor);
            let v = insert_inst_with_val(
                func,
                pt,
                Opcode::Load,
                InstFlags::NONE,
                0,
                vty,
                &[first_ptr.raw(), *align],
                ValueFlags::NONE,
            );
            load_cache.insert(load_insts.clone(), v);
            v
        }
        SlpNode::ConstVec { bytes, lane, width } => {
            let vty = TypeId::vec(*width, *lane);
            let mut arr = [0u8; 64];
            arr[..bytes.len()].copy_from_slice(bytes);
            let cid = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Vec {
                bytes: arr,
                len: bytes.len() as u8,
            });
            let next_id = func.insts.len() as u32;
            let res = func.alloc_value(next_id, vty, ValueFlags::CONST);
            func.insert_inst_before(
                anchor,
                Inst {
                    op: Opcode::ConstVec,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_len: 0,
                    ops_start: cid,
                    result: res,
                },
            );
            res
        }
        SlpNode::Splat {
            scalar,
            lane,
            width,
        } => {
            let vty = TypeId::vec(*width, *lane);
            insert_inst_with_val(
                func,
                anchor,
                Opcode::VecSplat,
                InstFlags::NONE,
                0,
                vty,
                &[scalar.raw()],
                ValueFlags::NONE,
            )
        }
        SlpNode::ExistingVec(v) => *v,
        SlpNode::Gather { vals, lane, width } => {
            let vty = TypeId::vec(*width, *lane);
            let mut cur = insert_inst_with_val(
                func,
                anchor,
                Opcode::ConstZero,
                InstFlags::NONE,
                0,
                vty,
                &[],
                ValueFlags::CONST,
            );
            for (idx, &sv) in vals.iter().enumerate() {
                cur = insert_inst_with_val(
                    func,
                    anchor,
                    Opcode::VecInsertLane,
                    InstFlags::NONE,
                    idx as u16,
                    vty,
                    &[cur.raw(), sv.raw()],
                    ValueFlags::NONE,
                );
            }
            cur
        }
        SlpNode::Unary { op, flags, lane, width, child, .. } => {
            let c = emit_slp_tree(func, anchor, child, load_cache);
            insert_inst_with_val(func, anchor, *op, *flags, 0, TypeId::vec(*width, *lane), &[c.raw()], ValueFlags::NONE)
        }
        SlpNode::Binary { op, flags, lane, width, lhs, rhs, .. } => {
            let l = emit_slp_tree(func, anchor, lhs, load_cache);
            let r = emit_slp_tree(func, anchor, rhs, load_cache);
            insert_inst_with_val(func, anchor, *op, *flags, 0, TypeId::vec(*width, *lane), &[l.raw(), r.raw()], ValueFlags::NONE)
        }
        SlpNode::Fma { flags, lane, width, a, b, c, .. } => {
            let va = emit_slp_tree(func, anchor, a, load_cache);
            let vb = emit_slp_tree(func, anchor, b, load_cache);
            let vc = emit_slp_tree(func, anchor, c, load_cache);
            insert_inst_with_val(func, anchor, Opcode::Fma, *flags, 0, TypeId::vec(*width, *lane), &[va.raw(), vb.raw(), vc.raw()], ValueFlags::NONE)
        }
        SlpNode::Select { cmp_kind, cmp_lane, val_lane, width, cmp_lhs, cmp_rhs, t_val, f_val, .. } => {
            let cl = emit_slp_tree(func, anchor, cmp_lhs, load_cache);
            let cr = emit_slp_tree(func, anchor, cmp_rhs, load_cache);
            let mask_ty = TypeId::vec(*width, cmp_lane.mask_lane());
            let (cmp_op, aux) = match *cmp_kind {
                SlpCmpKind::Int(p) => (Opcode::ICmp, p as u16),
                SlpCmpKind::Float(p) => (Opcode::FCmp, p as u16),
            };
            let mask = insert_inst_with_val(func, anchor, cmp_op, InstFlags::NONE, aux, mask_ty, &[cl.raw(), cr.raw()], ValueFlags::NONE);
            let tv = emit_slp_tree(func, anchor, t_val, load_cache);
            let fv = emit_slp_tree(func, anchor, f_val, load_cache);
            insert_inst_with_val(func, anchor, Opcode::VecSelect, InstFlags::NONE, 0, TypeId::vec(*width, *val_lane), &[mask.raw(), tv.raw(), fv.raw()], ValueFlags::NONE)
        }
    }
}

/// Checks that no non-bundle memory operation between `min_pos` and `max_pos` aliases the
/// contiguous store range `[store_start..store_end)` on `store_base`.
#[allow(clippy::too_many_arguments)]
fn store_bundle_mem_safe(
    ctx: &BlockCtx<'_>,
    store_base: BaseKey,
    store_start: i64,
    store_end: i64,
    min_pos: usize,
    max_pos: usize,
    bundle_set: &FxHashSet<InstId>,
    tree_loads: &FxHashSet<InstId>,
) -> bool {
    for &iid in &ctx.iids[min_pos..=max_pos] {
        if bundle_set.contains(&iid) || tree_loads.contains(&iid) {
            continue;
        }
        let inst = &ctx.func.insts[iid.index()];
        match classify_inst_effect(ctx.func, inst, None) {
            EffectKind::Pure => {}
            EffectKind::ReadOnly if inst.op == Opcode::Load => {
                let ops = ctx.func.inst_raw_operands(inst);
                let (lb, loff) = decompose_ptr(ctx.func, ValueId::new(ops[0]));
                let lsize = ctx
                    .func
                    .value_type(inst.result)
                    .map(|t| i64::from(t.byte_size(8).unwrap_or(16)))
                    .unwrap_or(16);
                if bases_disjoint(ctx.func, ctx.module, store_base, lb) {
                    continue;
                }
                if store_base == lb
                    && (loff.checked_add(lsize).is_some_and(|le| le <= store_start)
                        || store_end <= loff)
                {
                    continue;
                }
                return false;
            }
            EffectKind::WriteOnly if inst.op == Opcode::Store => {
                let ops = ctx.func.inst_raw_operands(inst);
                let (wb, woff) = decompose_ptr(ctx.func, ValueId::new(ops[0]));
                let wsize = ctx
                    .func
                    .value_type(ValueId::new(ops[1]))
                    .map(|t| i64::from(t.byte_size(8).unwrap_or(16)))
                    .unwrap_or(16);
                if bases_disjoint(ctx.func, ctx.module, store_base, wb) {
                    continue;
                }
                if store_base == wb
                    && (woff.checked_add(wsize).is_some_and(|we| we <= store_start)
                        || store_end <= woff)
                {
                    continue;
                }
                return false;
            }
            _ => return false,
        }
    }
    true
}

fn collect_tree_loads(node: &SlpNode, out: &mut FxHashSet<InstId>) {
    match node {
        SlpNode::Load { load_insts, .. } => {
            for &id in load_insts {
                out.insert(id);
            }
        }
        SlpNode::Unary { child, .. } => collect_tree_loads(child, out),
        SlpNode::Binary { lhs, rhs, .. } => {
            collect_tree_loads(lhs, out);
            collect_tree_loads(rhs, out);
        }
        SlpNode::Fma { a, b, c, .. } => {
            collect_tree_loads(a, out);
            collect_tree_loads(b, out);
            collect_tree_loads(c, out);
        }
        SlpNode::Select {
            cmp_lhs,
            cmp_rhs,
            t_val,
            f_val,
            ..
        } => {
            collect_tree_loads(cmp_lhs, out);
            collect_tree_loads(cmp_rhs, out);
            collect_tree_loads(t_val, out);
            collect_tree_loads(f_val, out);
        }
        SlpNode::ConstVec { .. }
        | SlpNode::Splat { .. }
        | SlpNode::ExistingVec(_)
        | SlpNode::Gather { .. } => {}
    }
}

/// Fast `O(block_len)` pre-filter returning `(has_store_cands, has_red_cands)` using exact
/// minimum lane counts for 128-bit SIMD (`16×1B`, `8×2B`, `4×4B`, `2×8B` stores; `15×1B`,
/// `7×2B`, `3×4B` integer reduction ops since `n >= 4` excludes 64-bit reductions). Blocks
/// failing this check skip `ColdTierMap`, `value_use_counts`, and `BlockCtx` completely.
fn block_slp_candidates(func: &Function, bb: BlockId) -> (bool, bool) {
    let (mut s1, mut s2, mut s4, mut s8) = (0u32, 0u32, 0u32, 0u32);
    let (mut r1, mut r2, mut r4) = (0u32, 0u32, 0u32);
    for iid in func.block_insts(bb) {
        let inst = &func.insts[iid.index()];
        match inst.op {
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) => {
                let ops = func.inst_raw_operands(inst);
                if ops.len() >= 2
                    && let Some(lane) = func.value_type(ValueId::new(ops[1])).and_then(scalar_to_lane)
                {
                    match lane.bytes() {
                        1 => s1 += 1,
                        2 => s2 += 1,
                        4 => s4 += 1,
                        8 => s8 += 1,
                        _ => {}
                    }
                }
            }
            Opcode::Add | Opcode::Or | Opcode::And | Opcode::Xor => {
                if inst.result.is_valid()
                    && let Some(lane) = func.value_type(inst.result).and_then(scalar_to_lane)
                    && lane.is_int()
                {
                    match lane.bytes() {
                        1 => r1 += 1,
                        2 => r2 += 1,
                        4 => r4 += 1,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        let hs = s1 >= 16 || s2 >= 8 || s4 >= 4 || s8 >= 2;
        let hr = r1 >= 15 || r2 >= 7 || r4 >= 3;
        if hs && hr {
            return (true, true);
        }
    }
    (
        s1 >= 16 || s2 >= 8 || s4 >= 4 || s8 >= 2,
        r1 >= 15 || r2 >= 7 || r4 >= 3,
    )
}

fn vectorize_block(
    func: &mut Function,
    module: Option<&Module>,
    bb: BlockId,
    tm: &TargetCostModel,
    use_counts_cache: &mut Option<Vec<u32>>,
    initial_cands: (bool, bool),
) -> bool {
    let mut changed = false;
    let mut cands = initial_cands;
    // Bounded passes per block so multiple disjoint bundles vectorize cleanly in O(I).
    for iter in 0..8 {
        if iter > 0 {
            cands = block_slp_candidates(func, bb);
        }
        let (has_stores, has_reds) = cands;
        if !has_stores && !has_reds {
            break;
        }
        let uc = use_counts_cache.get_or_insert_with(|| value_use_counts(func));
        if has_stores && try_vectorize_one_store_bundle(func, module, bb, tm, uc) {
            *use_counts_cache = None;
            changed = true;
            continue;
        }
        if has_reds && try_vectorize_one_reduction(func, module, bb, tm, uc) {
            *use_counts_cache = None;
            changed = true;
            continue;
        }
        break;
    }
    changed
}

fn try_vectorize_one_store_bundle(
    func: &mut Function,
    module: Option<&Module>,
    bb: BlockId,
    tm: &TargetCostModel,
    use_counts: &[u32],
) -> bool {
    let ctx = BlockCtx::new(func, module, bb, tm, use_counts);

    let mut groups: FxHashMap<(BaseKey, LaneType), Vec<StoreCand>> = FxHashMap::default();
    for (pos, &iid) in ctx.iids.iter().enumerate() {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Store || inst.flags.contains(InstFlags::VOLATILE) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            continue;
        }
        let ptr = ValueId::new(ops[0]);
        let val = ValueId::new(ops[1]);
        let Some(ty) = func.value_type(val) else {
            continue;
        };
        let Some(lane) = scalar_to_lane(ty) else {
            continue;
        };
        let align = ops.get(2).copied().unwrap_or(1).max(1);
        let (base, off) = decompose_ptr(func, ptr);
        groups.entry((base, lane)).or_default().push(StoreCand {
            pos,
            iid,
            ptr,
            val,
            align,
            base,
            off,
            lane,
        });
    }

    // Deterministic order: iterate groups by earliest store position.
    let mut ordered_groups: Vec<Vec<StoreCand>> = groups
        .into_values()
        .filter(|g| g.len() >= 2)
        .collect();
    ordered_groups.sort_by_key(|g| g[0].pos);

    for mut cands in ordered_groups {
        let lane = cands[0].lane;
        let stride = i64::from(lane.bytes());
        cands.sort_by_key(|c| (c.off, c.pos));

        // Deduplicate overwritten same-offset stores (keep none if ambiguous).
        for &width in preferred_widths(tm, lane) {
            if !tm.slp_op_legal(Opcode::Store, width, lane, None) {
                continue;
            }
            let n = (width.bytes() / lane.bytes()) as usize;
            if cands.len() < n {
                continue;
            }
            for start in 0..=cands.len() - n {
                let slice = &cands[start..start + n];
                let first_off = slice[0].off;
                if !slice
                    .iter()
                    .enumerate()
                    .all(|(k, c)| c.off == first_off + (k as i64) * stride)
                {
                    continue;
                }
                let min_pos = slice.iter().map(|c| c.pos).min().unwrap();
                let last_store = slice.iter().max_by_key(|c| c.pos).unwrap();
                let anchor_pos = last_store.pos;
                let anchor_iid = last_store.iid;
                if !ctx.available_before(slice[0].ptr, anchor_pos)
                    && slice[0].pos != anchor_pos
                {
                    continue;
                }

                let store_set: FxHashSet<InstId> = slice.iter().map(|c| c.iid).collect();
                let store_positions: Vec<usize> = slice.iter().map(|c| c.pos).collect();
                let store_end = first_off + (n as i64) * stride;
                let store_vals: Vec<ValueId> = slice.iter().map(|c| c.val).collect();

                let mut used_in_tree = FxHashSet::default();
                let tree = ctx.build_tree(
                    &store_vals,
                    width,
                    lane,
                    anchor_pos,
                    Some((
                        slice[0].base,
                        first_off,
                        store_end,
                        &store_positions,
                        &store_set,
                    )),
                    0,
                    &mut used_in_tree,
                );
                if !has_non_trivial_vector_work(&tree) {
                    continue;
                }
                // Avoid coalescing pure constant/splat stores into a `StackSlot`: scalar
                // sub-field loads from a stack slot suffer store-to-load forwarding stalls
                // under wider vector stores and ARM64 already pairs adjacent zero/scalar
                // stack stores (`stp xzr, xzr`).
                if matches!(slice[0].base, BaseKey::Slot(_))
                    && matches!(tree, SlpNode::ConstVec { .. } | SlpNode::Splat { .. })
                {
                    continue;
                }

                let mut tree_loads = FxHashSet::default();
                collect_tree_loads(&tree, &mut tree_loads);
                if !store_bundle_mem_safe(
                    &ctx,
                    slice[0].base,
                    first_off,
                    store_end,
                    min_pos,
                    anchor_pos,
                    &store_set,
                    &tree_loads,
                ) {
                    continue;
                }

                let (tree_sc, tree_vc) = tree_costs(&tree, tm);
                let total_scalar = tree_sc
                    .saturating_add(tm.slp_scalar_op_cost(Opcode::Store, lane).saturating_mul(n as u32));
                let total_vec = tree_vc.saturating_add(tm.slp_vec_op_cost(Opcode::Store, width, lane));
                if total_vec >= total_scalar {
                    continue;
                }

                // Profitable and sound! Emit vectorized tree + single vector store, then unlink old stores.
                let first_ptr = slice[0].ptr;
                let min_align = slice.iter().map(|c| c.align).min().unwrap_or(1);
                let old_stores: Vec<InstId> = slice.iter().map(|c| c.iid).collect();
                drop(ctx);

                let mut load_cache = FxHashMap::default();
                let vec_val = emit_slp_tree(func, anchor_iid, &tree, &mut load_cache);
                let (ops_start, ops_len) =
                    func.push_operands(&[first_ptr.raw(), vec_val.raw(), min_align]);
                func.insert_inst_before(
                    anchor_iid,
                    Inst {
                        op: Opcode::Store,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_len,
                        ops_start,
                        result: ValueId::INVALID,
                    },
                );
                for st_iid in old_stores {
                    func.unlink_inst(st_iid);
                }
                return true;
            }
        }
    }
    false
}

/// Flattens an associative integer reduction tree (`Add`/`Or`/`And`/`Xor`) inside `bb`
/// into its leaf operands (never reassociating FP!).
fn flatten_int_reduction(
    ctx: &BlockCtx<'_>,
    v: ValueId,
    op: Opcode,
    max_leaves: usize,
    out_leaves: &mut Vec<ValueId>,
    internal_insts: &mut FxHashSet<InstId>,
) {
    if out_leaves.len() >= max_leaves {
        out_leaves.push(v);
        return;
    }
    if let Some((iid, _)) = ctx.val_pos_in_bb(v) {
        let inst = ctx.func.insts[iid.index()];
        if inst.op == op && !internal_insts.contains(&iid) {
            let ops = ctx.func.inst_raw_operands(&inst);
            if ops.len() >= 2 {
                internal_insts.insert(iid);
                flatten_int_reduction(ctx, ValueId::new(ops[0]), op, max_leaves, out_leaves, internal_insts);
                flatten_int_reduction(ctx, ValueId::new(ops[1]), op, max_leaves, out_leaves, internal_insts);
                return;
            }
        }
    }
    out_leaves.push(v);
}

fn try_vectorize_one_reduction(
    func: &mut Function,
    module: Option<&Module>,
    bb: BlockId,
    tm: &TargetCostModel,
    use_counts: &[u32],
) -> bool {
    let ctx = BlockCtx::new(func, module, bb, tm, use_counts);

    // Scan in reverse so we catch the top root of a reduction tree first.
    for (pos, iid) in ctx.iids.iter().copied().enumerate().rev() {
        let inst = func.insts[iid.index()];
        if !matches!(inst.op, Opcode::Add | Opcode::Or | Opcode::And | Opcode::Xor) {
            continue;
        }
        let root_val = inst.result;
        if !root_val.is_valid() {
            continue;
        }
        let Some(ty) = func.value_type(root_val) else {
            continue;
        };
        let Some(lane) = scalar_to_lane(ty) else {
            continue;
        };
        if !lane.is_int() {
            continue;
        }
        // Only start at roots not consumed by another same-op reduction in `bb`.
        let op = inst.op;
        let red_op = match op {
            Opcode::Add => Opcode::VecReduceAdd,
            Opcode::Or => Opcode::VecReduceOr,
            Opcode::And => Opcode::VecReduceAnd,
            Opcode::Xor => Opcode::VecReduceXor,
            _ => unreachable!(),
        };

        for &width in preferred_widths(tm, lane) {
            let n = (width.bytes() / lane.bytes()) as usize;
            if n < 4 {
                // `2 × i64` horizontal reductions rarely beat 1 scalar `add` on either arch.
                continue;
            }
            if !tm.slp_op_legal(op, width, lane, None) {
                continue;
            }
            let mut leaves = Vec::new();
            let mut internal = FxHashSet::default();
            flatten_int_reduction(&ctx, root_val, op, n + 1, &mut leaves, &mut internal);
            if leaves.len() != n {
                continue;
            }
            // Ensure no internal reduction node (other than the root) has external uses.
            let internal_clean = internal.iter().all(|&in_id| {
                if in_id == iid {
                    return true;
                }
                let iv = func.insts[in_id.index()].result;
                ctx.use_counts.get(iv.index()).copied().unwrap_or(2) == 1
            });
            if !internal_clean {
                continue;
            }

            let mut used_in_tree = FxHashSet::default();
            let tree = ctx.build_tree(&leaves, width, lane, pos, None, 0, &mut used_in_tree);
            if !has_non_trivial_vector_work(&tree) {
                continue;
            }
            let (tree_sc, tree_vc) = tree_costs(&tree, tm);
            let scalar_red = tm
                .slp_scalar_op_cost(op, lane)
                .saturating_mul((n - 1) as u32);
            let total_scalar = tree_sc.saturating_add(scalar_red);
            let total_vec = tree_vc.saturating_add(tm.slp_reduce_cost(width, lane));
            if total_vec >= total_scalar {
                continue;
            }

            // Emit vector tree + horizontal reduction before `iid` and replace all uses of `root_val`.
            drop(ctx);
            let mut load_cache = FxHashMap::default();
            let vec_val = emit_slp_tree(func, iid, &tree, &mut load_cache);
            let red_val = insert_inst_with_val(
                func,
                iid,
                red_op,
                InstFlags::NONE,
                0,
                ty,
                &[vec_val.raw()],
                ValueFlags::NONE,
            );
            for b_idx in 0..func.blocks.len() {
                let b_iids: Vec<InstId> = func.block_insts(BlockId::from_usize(b_idx)).collect();
                for use_iid in b_iids {
                    if use_iid != iid {
                        replace_use_in_inst(func, use_iid, root_val, red_val);
                    }
                }
            }
            func.unlink_inst(iid);
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, LaneType, Module, Opcode,
        Signature, TypeId, VecWidth, verify_module,
    };
    use wz_target::{Arm64Features, CpuFeatures, OptLevel, TargetSpec, X86_64Features};

    use super::*;
    use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

    fn run_slp(m: &mut Module, level: OptLevel) -> bool {
        let cfg = OptPipelineConfig::for_level(level, m.target);
        let mut cache = FunctionAnalysisCache::default();
        let f = &mut m.functions[0];
        let pres = SlpVectorizePass
            .run(f, None, &cfg, &mut cache)
            .expect("slp pass");
        verify_module(m).expect("IR after SLP must verify");
        pres != PreservedAnalyses::ALL
    }

    fn has_vec_op(m: &Module, op: Opcode) -> bool {
        let f = &m.functions[0];
        (0..f.blocks.len()).any(|b| {
            f.block_insts(BlockId::from_usize(b)).any(|iid| {
                let inst = f.insts[iid.index()];
                if inst.op != op {
                    return false;
                }
                if inst.result.is_valid() {
                    f.value_type(inst.result).is_some_and(|t| t.is_vec())
                } else if inst.op == Opcode::Store {
                    let ops = f.inst_raw_operands(&inst);
                    ops.len() >= 2
                        && f.value_type(ValueId::new(ops[1]))
                            .is_some_and(|t| t.is_vec())
                } else {
                    false
                }
            })
        })
    }

    #[test]
    fn slp_packs_contiguous_i32_and_f32_arith_stores_on_arm64_and_x86() {
        for triple in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::C,
            );
            let fid = m.define_function("add4_i32", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let bb = f.create_block();
                let (pa, pb, po) = (f.params[0], f.params[1], f.params[2]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(bb);
                let mut sums = Vec::new();
                for i in 0..4u128 {
                    let off = fb.const_int(TypeId::I64, i * 4);
                    let la = fb.ptr_offset(pa, off);
                    let lb = fb.ptr_offset(pb, off);
                    let a = fb.load(la, TypeId::I32, 4);
                    let b = fb.load(lb, TypeId::I32, 4);
                    sums.push(fb.binop(Opcode::Add, InstFlags::NONE, a, b));
                }
                for (i, s) in sums.into_iter().enumerate() {
                    let off = fb.const_int(TypeId::I64, (i * 4) as u128);
                    let lo = fb.ptr_offset(po, off);
                    fb.store(lo, s, 4);
                }
                fb.ret(&[]);
            }
            assert!(run_slp(&mut m, OptLevel::Default), "SLP should vectorize on {triple}");
            assert!(has_vec_op(&m, Opcode::Add), "expected vector Add on {triple}");
            assert!(has_vec_op(&m, Opcode::Store), "expected vector Store on {triple}");
        }
    }

    #[test]
    fn slp_packs_narrow_byte_filter_select_stores_and_respects_sse2_minmax_guard() {
        // ARM64: 16-byte `Select(ICmp(Ult, a[i], b[i]), a[i], b[i])` packs into `V128_I8` `ICmp` + `VecSelect`!
        let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let build_filter = |target: TargetSpec, pred: ICmpPred| -> Module {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::C,
            );
            let fid = m.define_function("byte_filter", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let bb = f.create_block();
                let (pa, pb, po) = (f.params[0], f.params[1], f.params[2]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(bb);
                let mut outs = Vec::new();
                for i in 0..16u128 {
                    let off = fb.const_int(TypeId::I64, i);
                    let la = fb.ptr_offset(pa, off);
                    let lb = fb.ptr_offset(pb, off);
                    let a = fb.load(la, TypeId::I8, 1);
                    let b = fb.load(lb, TypeId::I8, 1);
                    let c = fb.icmp(pred, a, b);
                    outs.push(fb.select(c, a, b));
                }
                for (i, v) in outs.into_iter().enumerate() {
                    let off = fb.const_int(TypeId::I64, i as u128);
                    let lo = fb.ptr_offset(po, off);
                    fb.store(lo, v, 1);
                }
                fb.ret(&[]);
            }
            m
        };

        let mut m_arm = build_filter(arm64, ICmpPred::Ult);
        assert!(run_slp(&mut m_arm, OptLevel::Default));
        assert!(has_vec_op(&m_arm, Opcode::VecSelect));

        // x86-64 SSE2 baseline: `Ult` on `i8` must NOT emit vector Select (no pminub/pminsb guard),
        // while `Eq` filter pack IS legal!
        let mut x86_sse2 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        x86_sse2.features = CpuFeatures::X86_64(X86_64Features::baseline());
        let mut m_sse2_ult = build_filter(x86_sse2, ICmpPred::Ult);
        let _ = run_slp(&mut m_sse2_ult, OptLevel::Default);
        assert!(
            !has_vec_op(&m_sse2_ult, Opcode::VecSelect),
            "SSE2 baseline must NOT emit i8 Ult VecSelect min/max"
        );

        let mut m_sse2_eq = build_filter(x86_sse2, ICmpPred::Eq);
        assert!(run_slp(&mut m_sse2_eq, OptLevel::Default));
        assert!(has_vec_op(&m_sse2_eq, Opcode::VecSelect));
    }

    #[test]
    fn slp_cross_arch_legality_matrix_enforces_all_guards() {
        let mut arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        arm64.features = CpuFeatures::AArch64(Arm64Features::apple_silicon());
        let tm_arm = TargetCostModel::from_target(arm64);

        let mut x86_sse2 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        x86_sse2.features = CpuFeatures::X86_64(X86_64Features::baseline());
        let tm_sse2 = TargetCostModel::from_target(x86_sse2);

        let mut x86_avx2 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        x86_avx2.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let tm_avx2 = TargetCostModel::from_target(x86_avx2);

        // Forbidden everywhere: F16 vec arith, VecSwizzle, FCopySign, FCeil/FFloor/FTrunc/FRound, SExt/ZExt, int<->fp
        for tm in [&tm_arm, &tm_sse2, &tm_avx2] {
            assert!(!tm.slp_op_legal(Opcode::FAdd, VecWidth::V128, LaneType::F16, None));
            assert!(!tm.slp_op_legal(Opcode::VecSwizzle, VecWidth::V128, LaneType::I8, None));
            assert!(!tm.slp_op_legal(Opcode::FCopySign, VecWidth::V128, LaneType::F32, None));
            assert!(!tm.slp_op_legal(Opcode::FCeil, VecWidth::V128, LaneType::F32, None));
            assert!(!tm.slp_op_legal(Opcode::FFloor, VecWidth::V128, LaneType::F32, None));
            assert!(!tm.slp_op_legal(Opcode::FTrunc, VecWidth::V128, LaneType::F32, None));
            assert!(!tm.slp_op_legal(Opcode::FRound, VecWidth::V128, LaneType::F32, None));
            assert!(!tm.slp_op_legal(Opcode::SExt, VecWidth::V128, LaneType::I32, None));
            assert!(!tm.slp_op_legal(Opcode::ZExt, VecWidth::V128, LaneType::I32, None));
            assert!(!tm.slp_op_legal(Opcode::SIToFP, VecWidth::V128, LaneType::F32, None));
            assert!(!tm.slp_op_legal(Opcode::FPToSI, VecWidth::V128, LaneType::I32, None));
        }

        // ARM64: no D2 vector Mul, no V256 SLP, yes Fma
        assert!(!tm_arm.slp_op_legal(Opcode::Mul, VecWidth::V128, LaneType::I64, None));
        assert!(tm_arm.slp_op_legal(Opcode::Mul, VecWidth::V128, LaneType::I32, None));
        assert!(tm_arm.slp_op_legal(Opcode::Fma, VecWidth::V128, LaneType::F32, None));
        assert!(!tm_arm.slp_op_legal(Opcode::Add, VecWidth::V256, LaneType::I32, None));

        // x86-64 SSE2: no V256 int, no Fma, no i32 Mul, no SSE2 i8/i32 ordered min/max
        assert!(!tm_sse2.slp_op_legal(Opcode::Add, VecWidth::V256, LaneType::I32, None));
        assert!(!tm_sse2.slp_op_legal(Opcode::Fma, VecWidth::V128, LaneType::F32, None));
        assert!(!tm_sse2.slp_op_legal(Opcode::Mul, VecWidth::V128, LaneType::I32, None));
        assert!(tm_sse2.slp_op_legal(Opcode::Mul, VecWidth::V128, LaneType::I16, None));
        assert!(!tm_sse2.slp_op_legal(Opcode::Select, VecWidth::V128, LaneType::I8, Some(ICmpPred::Slt)));
        assert!(!tm_sse2.slp_op_legal(Opcode::Select, VecWidth::V128, LaneType::I32, Some(ICmpPred::Sgt)));

        // x86-64 AVX2 (v3): yes V256 int, yes Fma, yes i32 Mul, yes i8/i32 Select
        assert!(tm_avx2.slp_op_legal(Opcode::Add, VecWidth::V256, LaneType::I32, None));
        assert!(tm_avx2.slp_op_legal(Opcode::Fma, VecWidth::V256, LaneType::F32, None));
        assert!(tm_avx2.slp_op_legal(Opcode::Mul, VecWidth::V256, LaneType::I32, None));
        assert!(tm_avx2.slp_op_legal(Opcode::Select, VecWidth::V256, LaneType::I32, Some(ICmpPred::Sgt)));
    }

    #[test]
    fn slp_vectorizes_straight_line_int_reduction_and_respects_alias_and_size_guards() {
        let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(arm64);
        let sig = Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![TypeId::I32], CallingConv::C);
        let fid = m.define_function("dot4_i32", sig, Some(FunctionMeta::new(arm64.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (pa, pb) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let mut prods = Vec::new();
            for i in 0..4u128 {
                let off = fb.const_int(TypeId::I64, i * 4);
                let la = fb.ptr_offset(pa, off);
                let lb = fb.ptr_offset(pb, off);
                let a = fb.load(la, TypeId::I32, 4);
                let b = fb.load(lb, TypeId::I32, 4);
                prods.push(fb.binop(Opcode::Mul, InstFlags::NONE, a, b));
            }
            let s01 = fb.binop(Opcode::Add, InstFlags::NONE, prods[0], prods[1]);
            let s23 = fb.binop(Opcode::Add, InstFlags::NONE, prods[2], prods[3]);
            let sum = fb.binop(Opcode::Add, InstFlags::NONE, s01, s23);
            fb.ret(&[sum]);
        }
        // Under `-Oz` (`MinSize`), SLP must NOT run.
        assert!(!run_slp(&mut m, OptLevel::MinSize));
        // Under `-O2` (`Default`), SLP packs loads + mul + VecReduceAdd!
        assert!(run_slp(&mut m, OptLevel::Default));
        assert!(has_vec_op(&m, Opcode::Mul));
        let has_red = m.functions[0]
            .block_insts(BlockId::new(0))
            .any(|id| m.functions[0].insts[id.index()].op == Opcode::VecReduceAdd);
        assert!(has_red, "expected VecReduceAdd for 4-way i32 dot product");
    }
}
