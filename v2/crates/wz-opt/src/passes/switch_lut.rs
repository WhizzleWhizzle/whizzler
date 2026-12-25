//! Dense switch and equality-comparison chain LUT lowering (`06-wz-opt.md` §4.1).
//!
//! Lowers constant-producing `Opcode::Switch` terminators and cascading equality
//! `if/else` chains (`len >= 4`) into:
//! - **Bitset-packed boolean LUTs** (`I1`, `span <= 64`, zero `.rodata`), or
//! - **Content-deduplicated `.rodata` LUTs** (`m >= 4`, `span <= 1024`,
//!   density `m / span >= 0.50`, profitable under `TargetCostModel`), supporting
//!   `I1`/`I8`/`I16`/`I32`/`I64` outputs, multi-phi merges, and direct constant returns.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, DataId, DataReloc, DataSection, FuncId, Function, GlobalRef, ICmpPred,
    Inst, InstFlags, InstId, Linkage, Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_runtime::ContentCache;
use wz_target::OptLevel;

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, insert_const_int_before, inst_value_uses, mask_bits,
    unlink_inst_clean,
};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Minimum number of distinct cases required to lower a switch or equality chain to a LUT.
const MIN_LUT_CASES: usize = 4;
/// Maximum key span (`k_max - k_min + 1`) for a `.rodata` lookup table.
const MAX_RODATA_SPAN: usize = 1024;
/// Maximum key span for a 64-bit bitset-packed boolean LUT (zero `.rodata`).
const MAX_BITSET_SPAN: usize = 64;

/// Dense switch and cascading equality-chain LUT lowering pass (`ModulePass`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SwitchLutPass;

impl ModulePass for SwitchLutPass {
    fn name(&self) -> &'static str {
        "switch-lut"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg.level, OptLevel::None | OptLevel::Less) {
            return Ok(PreservedAnalyses::ALL);
        }

        // Lazily seed BLAKE3 -> DataId maps from existing immutable `.rodata` / `.data.rel.ro`
        // objects only when a module actually lowers a table LUT.
        let mut rodata_dedup: Option<FxHashMap<[u8; 32], Vec<DataId>>> = None;
        let mut relro_dedup: Option<FxHashMap<[u8; 32], Vec<DataId>>> = None;

        let mut any_changed = false;
        let mut rodata_modified_fids: Vec<wz_ir::FuncId> = Vec::new();
        let num_funcs = module.functions.len();

        for fi in 0..num_funcs {
            if module.functions[fi].blocks.len() < 2 {
                continue;
            }
            let mut visited_entries: FxHashSet<BlockId> = FxHashSet::default();
            let mut cfg_cache: Option<CfgInfo> = None;
            let mut dom_cache: Option<DomTree> = None;
            let mut val_uses_cache: Option<Vec<Vec<(BlockId, InstId)>>> = None;
            let mut func_changed = false;
            let mut func_emitted_rodata = false;
            loop {
                let candidate = {
                    let func = &module.functions[fi];
                    find_next_candidate(
                        func,
                        &module.data_objects,
                        cfg,
                        &mut visited_entries,
                        &mut cfg_cache,
                        &mut dom_cache,
                        &mut val_uses_cache,
                    )
                };
                let Some(cand) = candidate else {
                    break;
                };
                visited_entries.insert(cand.entry_bb);

                let lowering = match choose_lowering(&cand, &module.data_objects, cfg) {
                    Some(l) => l,
                    None => continue,
                };

                // Allocate / deduplicate `.rodata` / `.data.rel.ro` tables at module scope
                // before mutating `func`.
                let table_ids = match &lowering {
                    LoweringPlan::Bitset { .. } | LoweringPlan::Linear { .. } => Vec::new(),
                    LoweringPlan::Rodata { tables, .. } => {
                        func_emitted_rodata = true;
                        tables
                            .iter()
                            .map(|t| {
                                if t.relocs.is_empty() {
                                    let dedup = rodata_dedup.get_or_insert_with(|| {
                                        let mut map: FxHashMap<[u8; 32], Vec<DataId>> =
                                            FxHashMap::default();
                                        for obj in &module.data_objects {
                                            if obj.section == DataSection::Rodata
                                                && !obj.writable
                                                && obj.relocs.is_empty()
                                                && matches!(
                                                    obj.linkage,
                                                    Linkage::Internal | Linkage::Private
                                                )
                                            {
                                                let hash = *blake3::hash(&obj.bytes).as_bytes();
                                                map.entry(hash).or_default().push(obj.id);
                                            }
                                        }
                                        map
                                    });
                                    intern_rodata_lut(module, dedup, &t.bytes, t.align)
                                } else {
                                    let dedup = relro_dedup.get_or_insert_with(|| {
                                        let mut map: FxHashMap<[u8; 32], Vec<DataId>> =
                                            FxHashMap::default();
                                        for obj in &module.data_objects {
                                            if obj.section == DataSection::Rodata
                                                && !obj.writable
                                                && !obj.relocs.is_empty()
                                                && matches!(
                                                    obj.linkage,
                                                    Linkage::Internal | Linkage::Private
                                                )
                                            {
                                                let hash = hash_relro_lut(&obj.bytes, &obj.relocs);
                                                map.entry(hash).or_default().push(obj.id);
                                            }
                                        }
                                        map
                                    });
                                    intern_relro_lut(module, dedup, &t.bytes, &t.relocs, t.align)
                                }
                            })
                            .collect()
                    }
                };

                let func = &mut module.functions[fi];
                apply_lowering(func, &cand, &lowering, &table_ids);
                cfg_cache = None;
                dom_cache = None;
                val_uses_cache = None;
                func_changed = true;
                any_changed = true;
            }
            if func_changed {
                let fid = module.functions[fi].id;
                analyses.func_cache(fid).invalidate(
                    PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::EFFECTS),
                );
                if func_emitted_rodata {
                    rodata_modified_fids.push(fid);
                }
            }
        }

        if any_changed {
            // Switch/equality-chain LUT lowering never adds, removes, or redirects calls.
            // Pure bitset lowering preserves all effect bits; `.rodata` LUTs add immutable
            // loads (still `readonly`), so updating `readnone` in place preserves `EFFECTS`
            // without forcing a full module effects recomputation.
            if !rodata_modified_fids.is_empty() {
                analyses.mark_rodata_read_non_readnone(&rodata_modified_fids);
            }
            Ok(PreservedAnalyses::CALL_GRAPH
                .union(PreservedAnalyses::EFFECTS)
                .union(PreservedAnalyses::FUNC_CACHES_MANAGED))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// ---------------------------------------------------------------------------
// Candidate representation & pattern recognition
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum LutOutcome {
    /// All cases converge on `merge_bb` whose leading `Phi` instructions receive constants.
    MergePhis {
        merge_bb: BlockId,
        phis: Vec<(InstId, TypeId)>,
    },
    /// All cases immediately `Return` constant scalar integer(s).
    DirectReturn { ret_tys: Vec<TypeId> },
}

impl LutOutcome {
    fn output_types(&self) -> Vec<TypeId> {
        match self {
            Self::MergePhis { phis, .. } => phis.iter().map(|&(_, ty)| ty).collect(),
            Self::DirectReturn { ret_tys } => ret_tys.clone(),
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum LutValue {
    Int(u128),
    NullPtr,
    GlobalPtr {
        target: GlobalRef,
        addend: i64,
    },
}

impl LutValue {
    #[inline]
    fn as_int(self) -> Option<u128> {
        match self {
            Self::Int(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
enum DefaultBehavior {
    /// Default path yields known constant scalar integer(s) or global pointer(s) and reaches
    /// the same outcome.
    Const { vals: Vec<LutValue>, target_bb: BlockId },
    /// Default path is `Opcode::Unreachable` (gaps may safely be zero-filled).
    Unreachable { target_bb: BlockId },
    /// Default path is arbitrary non-constant code (legal only when `m == span`, zero gaps).
    Arbitrary {
        target_bb: BlockId,
        /// When `target_bb == merge_bb` on an equality chain, exact Phi incoming values
        /// from `last_cond_bb` (verified dominated by `entry_bb`) to carry on the rewritten
        /// `entry_bb -> merge_bb` fallthrough edge.
        merge_phi_vals: Option<Vec<ValueId>>,
        /// When `!chain_cond_blocks.is_empty()` and `target_bb != merge_bb` has `Phi`s
        /// referencing `last_cond_bb`, the predecessor block to rename to `entry_bb`.
        rename_phi_pred_from: Option<BlockId>,
    },
}

impl DefaultBehavior {
    fn target_bb(&self) -> BlockId {
        match *self {
            Self::Const { target_bb, .. }
            | Self::Unreachable { target_bb }
            | Self::Arbitrary { target_bb, .. } => target_bb,
        }
    }
}

#[derive(Clone, Debug)]
struct LutCandidate {
    entry_bb: BlockId,
    key: ValueId,
    key_ty: TypeId,
    /// Distinct `(key_val, output_vals)` pairs sorted ascending by `key_val`.
    cases: Vec<(u128, Vec<LutValue>)>,
    outcome: LutOutcome,
    default: DefaultBehavior,
    /// Intermediate condition blocks of an equality chain (excluding `entry_bb`).
    chain_cond_blocks: Vec<BlockId>,
    /// Dedicated case blocks (and default block if branchless) that may become dead.
    candidate_dead_blocks: Vec<BlockId>,
}

struct RodataTable {
    bytes: Vec<u8>,
    align: u32,
    relocs: Vec<DataReloc>,
    /// Storage type loaded from the table (may be narrower than the logical `out_ty`,
    /// e.g. `I8` zero-extended to `I64` for `&'static str` length tables).
    load_ty: TypeId,
}

enum LoweringPlan {
    Bitset {
        k_min: u128,
        span: usize,
        bitmask: u64,
        /// Present when `default` is constant `0` or `1` (allows completely branchless `select`).
        branchless_default: Option<u128>,
    },
    /// Identity or constant-offset linear integer map (`val[slot] = base + step * slot`,
    /// with `step` in `{0, 1}`) — emits zero `.rodata` and preserves key value-range facts.
    Linear {
        k_min: u128,
        span: usize,
        /// Per-column `(base, step)` where `step` is `0` (constant) or `1` (identity + base).
        cols: Vec<(u128, u8)>,
        /// Present when `default` has constant integer values for every column (branchless `select`).
        branchless_default: Option<Vec<u128>>,
    },
    Rodata {
        k_min: u128,
        span: usize,
        tables: Vec<RodataTable>,
    },
}

fn is_lut_output_type(ty: TypeId) -> bool {
    matches!(
        ty,
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR
    )
}

/// Resolves a constant integer, null pointer, or `AddrOfGlobal` (+ optional constant
/// `PtrOffset` chain) into a static [`LutValue`].
fn const_lut_value_of(func: &Function, vid: ValueId, ty: TypeId) -> Option<LutValue> {
    if ty.is_int() {
        return const_int_of(func, vid).map(|(c, _)| LutValue::Int(c));
    }
    if ty != TypeId::PTR {
        return None;
    }
    let mut cur = vid;
    let mut total_addend: i64 = 0;
    for _ in 0..4 {
        let meta = func.value_meta(cur)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::ConstZero if total_addend == 0 => return Some(LutValue::NullPtr),
            Opcode::ConstInt if total_addend == 0 => {
                return const_int_of(func, cur)
                    .is_some_and(|(c, _)| c == 0)
                    .then_some(LutValue::NullPtr);
            }
            Opcode::AddrOfGlobal if !ops.is_empty() => {
                let target = if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                    if total_addend != 0 {
                        return None;
                    }
                    GlobalRef::Func(FuncId::new(ops[0]))
                } else {
                    GlobalRef::Data(DataId::new(ops[0]))
                };
                return Some(LutValue::GlobalPtr {
                    target,
                    addend: total_addend,
                });
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (raw_off, off_bits) = const_int_of(func, ValueId::new(ops[1]))?;
                let signed_off = crate::passes::util::sign_extend_bits(raw_off, off_bits);
                let off_i64 = i64::try_from(signed_off).ok()?;
                total_addend = total_addend.checked_add(off_i64)?;
                cur = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

fn is_valid_key_type(ty: TypeId) -> bool {
    matches!(
        ty,
        TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::I128
    )
}

/// Cheap `O(B)` pre-check avoiding `CfgInfo::compute` on functions that contain
/// neither an unvisited qualifying `Switch` nor enough `Branch` blocks for an equality chain.
fn func_may_have_lut_candidate(func: &Function, visited: &FxHashSet<BlockId>) -> bool {
    let mut branch_blocks = 0usize;
    for (bi, blk) in func.blocks.iter().enumerate() {
        let last = blk.last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = &func.insts[last.index()];
        match term.op {
            Opcode::Switch => {
                let bb = BlockId::from_usize(bi);
                if !visited.contains(&bb)
                    && func
                        .aux_switches
                        .get(term.aux as usize)
                        .is_some_and(|sw| sw.cases.len() >= MIN_LUT_CASES)
                {
                    return true;
                }
            }
            Opcode::Branch => {
                branch_blocks += 1;
                if branch_blocks >= MIN_LUT_CASES {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

#[inline]
fn value_def_block(func: &Function, v: ValueId) -> Option<BlockId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def_inst = InstId::new(meta.def);
    if def_inst.is_invalid() || def_inst.index() >= func.inst_links.len() {
        return None;
    }
    let def_bb = func.inst_links[def_inst.index()].block;
    if def_bb.is_invalid() || def_bb.index() >= func.blocks.len() {
        return None;
    }
    Some(def_bb)
}

fn find_next_candidate(
    func: &Function,
    data_objects: &[wz_ir::DataObject],
    cfg_opt: &OptPipelineConfig,
    visited: &mut FxHashSet<BlockId>,
    cfg_cache: &mut Option<CfgInfo>,
    dom_cache: &mut Option<DomTree>,
    val_uses_cache: &mut Option<Vec<Vec<(BlockId, InstId)>>>,
) -> Option<LutCandidate> {
    if func.blocks.is_empty()
        || (cfg_cache.is_none() && !func_may_have_lut_candidate(func, visited))
    {
        return None;
    }
    let cfg = cfg_cache.get_or_insert_with(|| CfgInfo::compute(func));
    for &bb in cfg.rpo() {
        if visited.contains(&bb) {
            continue;
        }
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            visited.insert(bb);
            continue;
        }
        let term = func.insts[last.index()];
        let cand = match term.op {
            Opcode::Switch => match_switch_pattern(func, bb, last),
            Opcode::Branch => {
                match_eq_chain_pattern(func, cfg, dom_cache, val_uses_cache, bb, visited)
            }
            _ => None,
        };
        visited.insert(bb);
        if let Some(c) = cand
            && choose_lowering(&c, data_objects, cfg_opt).is_some()
        {
            return Some(c);
        }
    }
    None
}

/// Inspects a pure constant-producing block `bb` (or a direct edge `pred_bb -> merge_bb`)
/// to extract constant scalar/global-pointer outputs matching `expected` (or inferring `LutOutcome`).
fn inspect_const_arm(
    func: &Function,
    pred_bb: BlockId,
    target_bb: BlockId,
    expected: Option<&LutOutcome>,
) -> Option<(LutOutcome, Vec<LutValue>, bool)> {
    // Direct edge into an existing merge_bb (target_bb == merge_bb)
    if let Some(LutOutcome::MergePhis { merge_bb, phis }) = expected
        && target_bb == *merge_bb
    {
        let vals = extract_phi_consts_from_pred(func, phis, pred_bb)?;
        return Some((
            LutOutcome::MergePhis {
                merge_bb: *merge_bb,
                phis: phis.clone(),
            },
            vals,
            false,
        ));
    }

    // Check if `target_bb` is a direct merge block with Phis (only when `expected` is None
    // and `target_bb` begins with Phis — handles direct edge from switch/chain to merge_bb).
    let first_id = func.blocks[target_bb.index()].first_inst;
    if first_id.is_invalid() {
        return None;
    }
    if func.insts[first_id.index()].op == Opcode::Phi {
        if let Some(LutOutcome::DirectReturn { .. }) = expected {
            return None;
        }
        let phis = collect_block_phis(func, target_bb)?;
        if let Some(LutOutcome::MergePhis { merge_bb, .. }) = expected
            && *merge_bb != target_bb
        {
            return None;
        }
        let vals = extract_phi_consts_from_pred(func, &phis, pred_bb)?;
        return Some((
            LutOutcome::MergePhis {
                merge_bb: target_bb,
                phis,
            },
            vals,
            false,
        ));
    }

    // Otherwise `target_bb` must be a pure constant block (only ConstInt/ConstZero/AddrOfGlobal/
    // PtrOffset + Jump/Return).
    let last_id = func.blocks[target_bb.index()].last_inst;
    if last_id.is_invalid() {
        return None;
    }
    for iid in func.block_insts(target_bb) {
        if iid == last_id {
            break;
        }
        let op = func.insts[iid.index()].op;
        if !matches!(
            op,
            Opcode::ConstInt | Opcode::ConstZero | Opcode::AddrOfGlobal | Opcode::PtrOffset
        ) {
            return None;
        }
    }

    let term = func.insts[last_id.index()];
    let ops = func.inst_raw_operands(&term);
    match term.op {
        Opcode::Jump => {
            let merge_bb = BlockId::new(*ops.first()?);
            if let Some(exp) = expected {
                match exp {
                    LutOutcome::MergePhis {
                        merge_bb: exp_merge,
                        phis,
                    } if *exp_merge == merge_bb => {
                        let vals = extract_phi_consts_from_pred(func, phis, target_bb)?;
                        Some((exp.clone(), vals, true))
                    }
                    _ => None,
                }
            } else {
                let phis = collect_block_phis(func, merge_bb)?;
                let vals = extract_phi_consts_from_pred(func, &phis, target_bb)?;
                Some((LutOutcome::MergePhis { merge_bb, phis }, vals, true))
            }
        }
        Opcode::Return => {
            if ops.is_empty() {
                return None;
            }
            let mut vals = Vec::with_capacity(ops.len());
            let mut tys = Vec::with_capacity(ops.len());
            for &raw in ops {
                let vid = ValueId::new(raw);
                let ty = func.value_type(vid)?;
                if !is_lut_output_type(ty) {
                    return None;
                }
                let lv = const_lut_value_of(func, vid, ty)?;
                vals.push(lv);
                tys.push(ty);
            }
            if let Some(exp) = expected {
                match exp {
                    LutOutcome::DirectReturn { ret_tys } if *ret_tys == tys => {
                        Some((exp.clone(), vals, true))
                    }
                    _ => None,
                }
            } else {
                Some((LutOutcome::DirectReturn { ret_tys: tys }, vals, true))
            }
        }
        _ => None,
    }
}

fn collect_block_phis(func: &Function, bb: BlockId) -> Option<Vec<(InstId, TypeId)>> {
    let mut phis = Vec::new();
    for iid in func.block_insts(bb) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let ty = func.value_type(inst.result)?;
        if !is_lut_output_type(ty) {
            return None;
        }
        phis.push((iid, ty));
    }
    if phis.is_empty() { None } else { Some(phis) }
}

fn extract_phi_consts_from_pred(
    func: &Function,
    phis: &[(InstId, TypeId)],
    pred: BlockId,
) -> Option<Vec<LutValue>> {
    let mut vals = Vec::with_capacity(phis.len());
    for &(phi_id, ty) in phis {
        let inst = &func.insts[phi_id.index()];
        let inc_val = func
            .phi_incomings(inst)
            .into_iter()
            .find_map(|(p, v)| if p == pred { Some(v) } else { None })?;
        let lv = const_lut_value_of(func, inc_val, ty)?;
        vals.push(lv);
    }
    Some(vals)
}

fn is_pure_unreachable_block(func: &Function, bb: BlockId) -> bool {
    let first = func.blocks[bb.index()].first_inst;
    let last = func.blocks[bb.index()].last_inst;
    first.is_valid() && first == last && func.insts[last.index()].op == Opcode::Unreachable
}

/// Pattern 1: Direct `Opcode::Switch(key, default_bb, cases)`.
fn match_switch_pattern(
    func: &Function,
    entry_bb: BlockId,
    term_id: InstId,
) -> Option<LutCandidate> {
    let term = func.insts[term_id.index()];
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 2 {
        return None;
    }
    let key = ValueId::new(ops[0]);
    let key_ty = func.value_type(key)?;
    if !is_valid_key_type(key_ty) {
        return None;
    }
    let default_bb = BlockId::new(ops[1]);
    let sw = func.aux_switches.get(term.aux as usize)?;
    if sw.cases.len() < MIN_LUT_CASES {
        return None;
    }

    let mut outcome: Option<LutOutcome> = None;
    let mut cases: Vec<(u128, Vec<LutValue>)> = Vec::with_capacity(sw.cases.len());
    let mut dead_blocks: Vec<BlockId> = Vec::new();
    let mut seen_dead: FxHashSet<BlockId> = FxHashSet::default();

    for &(k, target_bb) in &sw.cases {
        let (out, vals, is_dedicated_block) =
            inspect_const_arm(func, entry_bb, target_bb, outcome.as_ref())?;
        if outcome.is_none() {
            outcome = Some(out);
        }
        cases.push((k, vals));
        if is_dedicated_block && seen_dead.insert(target_bb) {
            dead_blocks.push(target_bb);
        }
    }

    let outcome = outcome?;
    cases.sort_unstable_by_key(|&(k, _)| k);
    cases.dedup_by_key(|(k, _)| *k);
    if cases.len() < MIN_LUT_CASES {
        return None;
    }

    // Classify default_bb.
    let default = if let Some((_, vals, is_dedicated)) =
        inspect_const_arm(func, entry_bb, default_bb, Some(&outcome))
    {
        if is_dedicated && seen_dead.insert(default_bb) {
            dead_blocks.push(default_bb);
        }
        DefaultBehavior::Const {
            vals,
            target_bb: default_bb,
        }
    } else if is_pure_unreachable_block(func, default_bb) {
        DefaultBehavior::Unreachable {
            target_bb: default_bb,
        }
    } else {
        DefaultBehavior::Arbitrary {
            target_bb: default_bb,
            merge_phi_vals: None,
            rename_phi_pred_from: None,
        }
    };

    Some(LutCandidate {
        entry_bb,
        key,
        key_ty,
        cases,
        outcome,
        default,
        chain_cond_blocks: Vec::new(),
        candidate_dead_blocks: dead_blocks,
    })
}

/// Extracts `(key, key_const, match_bb, next_bb)` from a block ending in `Branch(icmp_eq_or_ne, ...)`.
fn parse_eq_branch(func: &Function, bb: BlockId) -> Option<(ValueId, TypeId, u128, BlockId, BlockId)> {
    let last_id = func.blocks[bb.index()].last_inst;
    if last_id.is_invalid() {
        return None;
    }
    let term = func.insts[last_id.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let then_bb = BlockId::new(ops[1]);
    let else_bb = BlockId::new(ops[2]);

    let meta = func.value_meta(cond)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts.get(meta.def as usize)?;
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp_inst.aux)?;
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let cmp_ops = func.inst_raw_operands(cmp_inst);
    if cmp_ops.len() != 2 {
        return None;
    }
    let lhs = ValueId::new(cmp_ops[0]);
    let rhs = ValueId::new(cmp_ops[1]);

    let (key, c_val) = if let Some((c, _)) = const_int_of(func, rhs) {
        (lhs, c)
    } else if let Some((c, _)) = const_int_of(func, lhs) {
        (rhs, c)
    } else {
        return None;
    };

    let key_ty = func.value_type(key)?;
    if !is_valid_key_type(key_ty) {
        return None;
    }
    let (match_bb, next_bb) = if pred == ICmpPred::Eq {
        (then_bb, else_bb)
    } else {
        (else_bb, then_bb)
    };
    Some((key, key_ty, c_val, match_bb, next_bb))
}

/// Returns `true` if `bb` is a clean intermediate chain condition block:
/// single predecessor `expected_pred`, no `Phi`s, and only pure constant / `ICmp` / `Branch` ops.
fn is_clean_chain_cond_block(func: &Function, cfg: &CfgInfo, bb: BlockId, expected_pred: BlockId) -> bool {
    if bb == BlockId::new(0) {
        return false;
    }
    if cfg.preds(bb) != [expected_pred] {
        return false;
    }
    let last_id = func.blocks[bb.index()].last_inst;
    if last_id.is_invalid() {
        return false;
    }
    for iid in func.block_insts(bb) {
        if iid == last_id {
            break;
        }
        let op = func.insts[iid.index()].op;
        if !matches!(op, Opcode::ConstInt | Opcode::ConstZero | Opcode::ICmp) {
            return false;
        }
    }
    true
}

fn build_val_uses(func: &Function) -> Vec<Vec<(BlockId, InstId)>> {
    let mut uses: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); func.values.len()];
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            for v in inst_value_uses(func, inst) {
                if v.is_valid() && v.index() < uses.len() {
                    let list = &mut uses[v.index()];
                    if list.last() != Some(&(bb, iid)) {
                        list.push((bb, iid));
                    }
                }
            }
        }
    }
    uses
}

/// Checks whether any value defined in `chain_cond_blocks` is used outside `chain_cond_blocks`
/// (excluding incoming edges from `chain_cond_blocks` into `merge_bb`'s `Phi` nodes).
fn chain_defs_escape(
    func: &Function,
    chain_cond_blocks: &[BlockId],
    merge_bb: Option<BlockId>,
    val_uses_cache: &mut Option<Vec<Vec<(BlockId, InstId)>>>,
) -> bool {
    if chain_cond_blocks.is_empty() {
        return false;
    }
    let chain_set: FxHashSet<BlockId> = chain_cond_blocks.iter().copied().collect();
    let val_uses = val_uses_cache.get_or_insert_with(|| build_val_uses(func));
    for &cb in chain_cond_blocks {
        for iid in func.block_insts(cb) {
            let res = func.insts[iid.index()].result;
            if !res.is_valid() || res.index() >= val_uses.len() {
                continue;
            }
            for &(use_bb, use_iid) in &val_uses[res.index()] {
                if chain_set.contains(&use_bb) {
                    continue;
                }
                let use_inst = &func.insts[use_iid.index()];
                if use_inst.op == Opcode::Phi && merge_bb == Some(use_bb) {
                    for (p, v) in func.phi_incomings(use_inst) {
                        if v == res && !chain_set.contains(&p) {
                            return true;
                        }
                    }
                } else {
                    return true;
                }
            }
        }
    }
    false
}

/// Pattern 2: Cascading equality-comparison `if/else` chain (`len >= 4`) on the same scalar `key`.
fn match_eq_chain_pattern(
    func: &Function,
    cfg: &CfgInfo,
    dom_cache: &mut Option<DomTree>,
    val_uses_cache: &mut Option<Vec<Vec<(BlockId, InstId)>>>,
    entry_bb: BlockId,
    visited: &mut FxHashSet<BlockId>,
) -> Option<LutCandidate> {
    let (key, key_ty, c0, match0, mut next_bb) = parse_eq_branch(func, entry_bb)?;
    let (outcome, vals0, dead0) = inspect_const_arm(func, entry_bb, match0, None)?;

    let mut seen_keys: FxHashSet<u128> = FxHashSet::default();
    let mut cases: Vec<(u128, Vec<LutValue>)> = Vec::new();
    seen_keys.insert(c0);
    cases.push((c0, vals0));

    let mut chain_cond_blocks: Vec<BlockId> = Vec::new();
    let mut visited_chain: FxHashSet<BlockId> = FxHashSet::default();
    visited_chain.insert(entry_bb);

    let mut dead_blocks: Vec<BlockId> = Vec::new();
    let mut seen_dead: FxHashSet<BlockId> = FxHashSet::default();
    if dead0 && seen_dead.insert(match0) {
        dead_blocks.push(match0);
    }

    let mut last_cond_bb = entry_bb;
    while !visited_chain.contains(&next_bb)
        && is_clean_chain_cond_block(func, cfg, next_bb, last_cond_bb)
    {
        let Some((k2, _, ck, match_k, next_k)) = parse_eq_branch(func, next_bb) else {
            break;
        };
        if k2 != key {
            break;
        }
        let Some((_, vals_k, is_dead_k)) =
            inspect_const_arm(func, next_bb, match_k, Some(&outcome))
        else {
            break;
        };
        visited_chain.insert(next_bb);
        chain_cond_blocks.push(next_bb);
        if seen_keys.insert(ck) {
            cases.push((ck, vals_k));
        }
        if is_dead_k && seen_dead.insert(match_k) {
            dead_blocks.push(match_k);
        }
        last_cond_bb = next_bb;
        next_bb = next_k;
    }

    if cases.len() < MIN_LUT_CASES {
        // Any suffix starting inside `chain_cond_blocks` has strictly fewer cases and cannot
        // reach `MIN_LUT_CASES`, so mark them visited to avoid quadratic suffix re-scans.
        for &cb in &chain_cond_blocks {
            visited.insert(cb);
        }
        return None;
    }

    let merge_bb = match &outcome {
        LutOutcome::MergePhis { merge_bb, .. } => Some(*merge_bb),
        LutOutcome::DirectReturn { .. } => None,
    };
    if chain_defs_escape(func, &chain_cond_blocks, merge_bb, val_uses_cache) {
        return None;
    }

    cases.sort_unstable_by_key(|&(k, _)| k);

    let default = if let Some((_, vals, is_dedicated)) =
        inspect_const_arm(func, last_cond_bb, next_bb, Some(&outcome))
    {
        if is_dedicated && seen_dead.insert(next_bb) {
            dead_blocks.push(next_bb);
        }
        DefaultBehavior::Const {
            vals,
            target_bb: next_bb,
        }
    } else if is_pure_unreachable_block(func, next_bb) {
        DefaultBehavior::Unreachable { target_bb: next_bb }
    } else {
        if chain_cond_blocks.contains(&next_bb) {
            return None;
        }
        let dom = dom_cache.get_or_insert_with(|| DomTree::compute(func, cfg));
        match &outcome {
            LutOutcome::MergePhis { merge_bb, phis } if next_bb == *merge_bb => {
                // `last_cond_bb` falls through directly into `merge_bb` with non-constant
                // Phi incoming values. Verify every incoming value from `last_cond_bb` is
                // dominated by `entry_bb` so `entry_bb -> merge_bb` can carry it directly.
                let mut def_vals = Vec::with_capacity(phis.len());
                for &(phi_id, _) in phis {
                    let inst = &func.insts[phi_id.index()];
                    let inc_val = func
                        .phi_incomings(inst)
                        .into_iter()
                        .find_map(|(p, v)| if p == last_cond_bb { Some(v) } else { None })?;
                    if !value_dominates_block(func, dom, inc_val, entry_bb) {
                        return None;
                    }
                    def_vals.push(inc_val);
                }
                DefaultBehavior::Arbitrary {
                    target_bb: next_bb,
                    merge_phi_vals: Some(def_vals),
                    rename_phi_pred_from: None,
                }
            }
            _ => {
                // If `next_bb != merge_bb` has `Phi`s referencing `last_cond_bb`, verify
                // `entry_bb` is not already an existing distinct predecessor of `next_bb`
                // and every incoming value from `last_cond_bb` is dominated by `entry_bb`.
                let mut has_last_cond_phi = false;
                for iid in func.block_insts(next_bb) {
                    let inst = &func.insts[iid.index()];
                    if inst.op != Opcode::Phi {
                        break;
                    }
                    for (p, v) in func.phi_incomings(inst) {
                        if p == last_cond_bb {
                            has_last_cond_phi = true;
                            if !value_dominates_block(func, dom, v, entry_bb) {
                                return None;
                            }
                        }
                    }
                }
                if has_last_cond_phi && cfg.preds(next_bb).contains(&entry_bb) {
                    return None;
                }
                DefaultBehavior::Arbitrary {
                    target_bb: next_bb,
                    merge_phi_vals: None,
                    rename_phi_pred_from: has_last_cond_phi.then_some(last_cond_bb),
                }
            }
        }
    };

    Some(LutCandidate {
        entry_bb,
        key,
        key_ty,
        cases,
        outcome,
        default,
        chain_cond_blocks,
        candidate_dead_blocks: dead_blocks,
    })
}

// ---------------------------------------------------------------------------
// Density, profitability & lowering plan selection
// ---------------------------------------------------------------------------

fn choose_lowering(
    cand: &LutCandidate,
    data_objects: &[wz_ir::DataObject],
    cfg: &OptPipelineConfig,
) -> Option<LoweringPlan> {
    let m = cand.cases.len();
    if m < MIN_LUT_CASES {
        return None;
    }
    let k_min = cand.cases[0].0;
    let k_max = cand.cases[m - 1].0;
    let span_minus_1 = k_max.checked_sub(k_min)?;
    if span_minus_1 >= MAX_RODATA_SPAN as u128 {
        return None;
    }
    let span = (span_minus_1 + 1) as usize;

    // If there are gaps in [k_min, k_max], we must have a known constant (or Unreachable) default
    // so gap entries can be filled soundly without changing semantics.
    let has_gaps = m < span;
    if has_gaps && matches!(cand.default, DefaultBehavior::Arbitrary { .. }) {
        return None;
    }

    let output_tys = cand.outcome.output_types();
    if output_tys.is_empty() || !output_tys.iter().all(|&t| is_lut_output_type(t)) {
        return None;
    }

    // 1. Bitset-packed boolean LUT (single `I1` output, `span <= 64`, ZERO `.rodata`).
    if output_tys.len() == 1 && output_tys[0] == TypeId::I1 && span <= MAX_BITSET_SPAN {
        let def_bit = match &cand.default {
            DefaultBehavior::Const { vals, .. } => vals[0].as_int()? & 1,
            DefaultBehavior::Unreachable { .. } | DefaultBehavior::Arbitrary { .. } => 0,
        };
        let mut bitmask: u64 = if def_bit != 0 {
            if span == 64 {
                u64::MAX
            } else {
                (1u64 << span) - 1
            }
        } else {
            0
        };
        for &(k, ref vals) in &cand.cases {
            let bit_pos = (k - k_min) as u32;
            if (vals[0].as_int()? & 1) != 0 {
                bitmask |= 1u64 << bit_pos;
            } else {
                bitmask &= !(1u64 << bit_pos);
            }
        }
        let branchless_default = match &cand.default {
            DefaultBehavior::Const { vals, .. } => Some(vals[0].as_int()? & 1),
            _ => None,
        };
        return Some(LoweringPlan::Bitset {
            k_min,
            span,
            bitmask,
            branchless_default,
        });
    }

    // 1.5 Identity / constant-offset linear integer map (`val[slot] = base + step * slot`,
    //     `step` in `{0, 1}`): zero `.rodata`, branchless `select` when default is constant,
    //     and preserves key range info so downstream bounds checks eliminate cleanly.
    if cand.key_ty.is_int() && output_tys.iter().all(|&t| t.is_int() && t != TypeId::I1) {
        let mut linear_cols: Vec<(u128, u8)> = Vec::with_capacity(output_tys.len());
        let mut all_linear = true;
        for (col_idx, &out_ty) in output_tys.iter().enumerate() {
            let Some(out_bits) = out_ty.int_bits() else {
                all_linear = false;
                break;
            };
            let def_int = match &cand.default {
                DefaultBehavior::Const { vals, .. } => match vals[col_idx].as_int() {
                    Some(v) => Some(mask_bits(v, out_bits)),
                    None => {
                        all_linear = false;
                        break;
                    }
                },
                DefaultBehavior::Unreachable { .. } | DefaultBehavior::Arbitrary { .. } => None,
            };
            let Some(raw0) = cand.cases[0].1[col_idx].as_int() else {
                all_linear = false;
                break;
            };
            let base = mask_bits(raw0, out_bits);
            let mut matched_step: Option<u8> = None;
            for step in [0u8, 1u8] {
                let cases_ok = cand.cases.iter().all(|&(k, ref vals)| {
                    vals[col_idx].as_int().is_some_and(|v| {
                        let expected = mask_bits(
                            base.wrapping_add(u128::from(step).wrapping_mul(k - k_min)),
                            out_bits,
                        );
                        mask_bits(v, out_bits) == expected
                    })
                });
                if !cases_ok {
                    continue;
                }
                let gaps_ok =
                    if !has_gaps || matches!(cand.default, DefaultBehavior::Unreachable { .. }) {
                        true
                    } else if let Some(dv) = def_int {
                        let mut present = vec![false; span];
                        for &(k, _) in &cand.cases {
                            present[(k - k_min) as usize] = true;
                        }
                        (0..span).all(|slot| {
                            present[slot] || {
                                let expected = mask_bits(
                                    base.wrapping_add(u128::from(step).wrapping_mul(slot as u128)),
                                    out_bits,
                                );
                                dv == expected
                            }
                        })
                    } else {
                        false
                    };
                if gaps_ok {
                    matched_step = Some(step);
                    break;
                }
            }
            if let Some(step) = matched_step {
                linear_cols.push((base, step));
            } else {
                all_linear = false;
                break;
            }
        }
        if all_linear {
            let branchless_default = match &cand.default {
                DefaultBehavior::Const { vals, .. } => vals
                    .iter()
                    .zip(&output_tys)
                    .map(|(lv, &ty)| {
                        lv.as_int()
                            .map(|v| mask_bits(v, ty.int_bits().unwrap_or(64)))
                    })
                    .collect::<Option<Vec<u128>>>(),
                _ => None,
            };
            return Some(LoweringPlan::Linear {
                k_min,
                span,
                cols: linear_cols,
                branchless_default,
            });
        }
    }

    // 2. Constant `.rodata` / `.data.rel.ro` LUT: density `m / span >= 0.50` and target
    //    profitability check.
    if m.saturating_mul(2) < span {
        return None;
    }

    let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
    let has_ptr_col = output_tys.contains(&TypeId::PTR);
    if has_ptr_col {
        // Backend `IrDataRelocKind::AbsPtr` lowering emits 8-byte pointers.
        if ptr_bytes != 8 {
            return None;
        }
        // Static `.data.rel.ro` tables cannot hold per-thread TLS addresses.
        let ptr_val_ok = |lv: &LutValue| -> bool {
            match *lv {
                LutValue::GlobalPtr {
                    target: GlobalRef::Data(did),
                    ..
                } => data_objects
                    .get(did.index())
                    .is_some_and(|d| d.section != DataSection::Tls),
                LutValue::GlobalPtr {
                    target: GlobalRef::Func(_),
                    addend,
                } => addend == 0,
                LutValue::NullPtr | LutValue::Int(_) => true,
            }
        };
        if let DefaultBehavior::Const { vals, .. } = &cand.default
            && !vals.iter().all(ptr_val_ok)
        {
            return None;
        }
        if !cand.cases.iter().all(|(_, vals)| vals.iter().all(ptr_val_ok)) {
            return None;
        }
    }
    // For pointer-producing tables (e.g. `&'static str` `Errno::desc`), narrow companion
    // integer columns whose values all fit in `u8` (or `u16`) to compact `.rodata` tables
    // and zero-extend back to the logical output type.
    let col_load_tys: Vec<TypeId> = output_tys
        .iter()
        .enumerate()
        .map(|(col_idx, &ty)| {
            if !has_ptr_col || !ty.is_int() || ty.byte_size(ptr_bytes).unwrap_or(1) <= 1 {
                return ty;
            }
            let fits = |max_v: u128| -> bool {
                let def_ok = match &cand.default {
                    DefaultBehavior::Const { vals, .. } => vals[col_idx]
                        .as_int()
                        .is_some_and(|v| mask_bits(v, ty.int_bits().unwrap_or(64)) <= max_v),
                    _ => true,
                };
                def_ok
                    && cand.cases.iter().all(|(_, vals)| {
                        vals[col_idx]
                            .as_int()
                            .is_some_and(|v| mask_bits(v, ty.int_bits().unwrap_or(64)) <= max_v)
                    })
            };
            if fits(u8::MAX as u128) {
                TypeId::I8
            } else if ty.byte_size(ptr_bytes).unwrap_or(1) > 2 && fits(u16::MAX as u128) {
                TypeId::I16
            } else {
                ty
            }
        })
        .collect();

    let total_elem_size: u32 = col_load_tys
        .iter()
        .map(|ty| ty.byte_size(ptr_bytes).unwrap_or(1))
        .sum();
    let lut_est_bytes = cfg
        .target
        .lut_overhead_bytes
        .saturating_add((span as u32).saturating_mul(total_elem_size));
    let per_case_bytes = if has_ptr_col {
        let ptr_cols = output_tys.iter().filter(|&&t| t == TypeId::PTR).count() as u32;
        let int_cols = (output_tys.len() as u32).saturating_sub(ptr_cols);
        // Materializing a global pointer per switch arm takes `adrp+add` / `lea` plus
        // branch/dispatch overhead (~16B per ptr arm + ~4B per int arm).
        cfg.target
            .switch_case_bytes
            .max(ptr_cols.saturating_mul(16).saturating_add(int_cols.saturating_mul(4)))
    } else {
        cfg.target.switch_case_bytes
    };
    let switch_est_bytes = (m as u32).saturating_mul(per_case_bytes);
    if lut_est_bytes >= switch_est_bytes {
        return None;
    }

    // Build compact little-endian byte arrays (plus relocations for `TypeId::PTR` columns).
    let mut tables = Vec::with_capacity(output_tys.len());
    for (col_idx, (&out_ty, &load_ty)) in output_tys.iter().zip(&col_load_tys).enumerate() {
        let elem_size = load_ty.byte_size(ptr_bytes).unwrap_or(1) as usize;
        if out_ty == TypeId::PTR {
            let def_val = match &cand.default {
                DefaultBehavior::Const { vals, .. } => vals[col_idx],
                DefaultBehavior::Unreachable { .. } | DefaultBehavior::Arbitrary { .. } => {
                    LutValue::NullPtr
                }
            };
            let mut slot_vals = vec![def_val; span];
            for &(k, ref vals) in &cand.cases {
                slot_vals[(k - k_min) as usize] = vals[col_idx];
            }
            let bytes = vec![0u8; span * elem_size];
            let mut relocs = Vec::new();
            for (slot, lv) in slot_vals.into_iter().enumerate() {
                match lv {
                    LutValue::NullPtr => {}
                    LutValue::GlobalPtr { target, addend } => {
                        relocs.push(DataReloc::abs_ptr(
                            (slot * elem_size) as u32,
                            target,
                            addend,
                        ));
                    }
                    LutValue::Int(_) => return None,
                }
            }
            tables.push(RodataTable {
                bytes,
                align: elem_size as u32,
                relocs,
                load_ty,
            });
        } else {
            let bits = load_ty.int_bits().unwrap_or(8);
            let out_bits = out_ty.int_bits().unwrap_or(8);
            let def_val = match &cand.default {
                DefaultBehavior::Const { vals, .. } => {
                    mask_bits(mask_bits(vals[col_idx].as_int()?, out_bits), bits)
                }
                DefaultBehavior::Unreachable { .. } | DefaultBehavior::Arbitrary { .. } => 0,
            };
            let mut bytes = vec![0u8; span * elem_size];
            let def_le = def_val.to_le_bytes();
            for slot in 0..span {
                let off = slot * elem_size;
                bytes[off..off + elem_size].copy_from_slice(&def_le[..elem_size]);
            }
            for &(k, ref vals) in &cand.cases {
                let slot = (k - k_min) as usize;
                let off = slot * elem_size;
                let raw = mask_bits(vals[col_idx].as_int()?, out_bits);
                let val_le = mask_bits(raw, bits).to_le_bytes();
                bytes[off..off + elem_size].copy_from_slice(&val_le[..elem_size]);
            }
            tables.push(RodataTable {
                bytes,
                align: elem_size as u32,
                relocs: Vec::new(),
                load_ty,
            });
        }
    }

    Some(LoweringPlan::Rodata {
        k_min,
        span,
        tables,
    })
}

fn hash_relro_lut(bytes: &[u8], relocs: &[DataReloc]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
    hasher.update(&(relocs.len() as u64).to_le_bytes());
    for r in relocs {
        hasher.update(&r.offset.to_le_bytes());
        match r.target {
            GlobalRef::Data(did) => {
                hasher.update(&[0u8]);
                hasher.update(&did.raw().to_le_bytes());
            }
            GlobalRef::Func(fid) => {
                hasher.update(&[1u8]);
                hasher.update(&fid.raw().to_le_bytes());
            }
        }
        hasher.update(&r.addend.to_le_bytes());
        hasher.update(&[r.kind as u8]);
    }
    *hasher.finalize().as_bytes()
}

/// Content-deduplicates `.data.rel.ro` pointer LUT objects across `module` via BLAKE3 hash
/// of both raw bytes and relocation entries.
fn intern_relro_lut(
    module: &mut Module,
    dedup: &mut FxHashMap<[u8; 32], Vec<DataId>>,
    bytes: &[u8],
    relocs: &[DataReloc],
    align: u32,
) -> DataId {
    let hash_bytes = hash_relro_lut(bytes, relocs);
    if let Some(existing_ids) = dedup.get(&hash_bytes) {
        for &did in existing_ids {
            if let Some(obj) = module.data_objects.get_mut(did.index())
                && obj.section == DataSection::Rodata
                && !obj.writable
                && matches!(obj.linkage, Linkage::Internal | Linkage::Private)
                && obj.bytes == bytes
                && obj.relocs == relocs
            {
                if obj.align < align {
                    obj.align = align;
                }
                return did;
            }
        }
    }

    let hex = blake3::Hash::from_bytes(hash_bytes).to_hex();
    let base_name = format!("__wz_lut_rel_{}", &hex.as_str()[..16]);
    let mut name = base_name.clone();
    let mut suffix = 1u32;
    while module.find_data_by_name(&name).is_some()
        || module.find_func_by_name(&name).is_some()
        || module.find_alias_by_name(&name).is_some()
    {
        name = format!("{base_name}_{suffix}");
        suffix += 1;
    }

    let did = module.add_data_object(name, align, DataSection::Rodata, bytes.to_vec());
    let obj = &mut module.data_objects[did.index()];
    obj.linkage = Linkage::Internal;
    obj.relocs = relocs.to_vec();
    dedup.entry(hash_bytes).or_default().push(did);
    did
}

/// Content-deduplicates `.rodata` LUT byte arrays across `module` via BLAKE3 hash.
fn intern_rodata_lut(
    module: &mut Module,
    dedup: &mut FxHashMap<[u8; 32], Vec<DataId>>,
    bytes: &[u8],
    align: u32,
) -> DataId {
    let hash = blake3::hash(bytes);
    let hash_bytes = *hash.as_bytes();
    if let Some(existing_ids) = dedup.get(&hash_bytes) {
        for &did in existing_ids {
            if let Some(obj) = module.data_objects.get_mut(did.index())
                && obj.section == DataSection::Rodata
                && !obj.writable
                && obj.relocs.is_empty()
                && matches!(obj.linkage, Linkage::Internal | Linkage::Private)
                && obj.bytes == bytes
            {
                if obj.align < align {
                    obj.align = align;
                }
                return did;
            }
        }
    }

    let hex = hash.to_hex();
    let base_name = format!("__wz_lut_{}", &hex.as_str()[..16]);
    let mut name = base_name.clone();
    let mut suffix = 1u32;
    while module.find_data_by_name(&name).is_some()
        || module.find_func_by_name(&name).is_some()
        || module.find_alias_by_name(&name).is_some()
    {
        name = format!("{base_name}_{suffix}");
        suffix += 1;
    }

    let did = module.add_data_object(name, align, DataSection::Rodata, bytes.to_vec());
    module.data_objects[did.index()].linkage = Linkage::Internal;
    dedup.entry(hash_bytes).or_default().push(did);
    did
}

// ---------------------------------------------------------------------------
// IR rewriting & Phi / CFG maintenance
// ---------------------------------------------------------------------------

fn emit_inst_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    aux: u16,
    operands: &[u32],
    res_ty: TypeId,
) -> ValueId {
    let next_iid = func.insts.len() as u32;
    let val = func.alloc_value(next_iid, res_ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(operands);
    func.insert_inst_before(
        before,
        Inst {
            op,
            flags,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn append_val_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    aux: u16,
    operands: &[u32],
    res_ty: TypeId,
) -> ValueId {
    let next_iid = func.insts.len() as u32;
    let val = func.alloc_value(next_iid, res_ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(operands);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn append_void_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    aux: u16,
    operands: &[u32],
) {
    let (ops_start, ops_len) = func.push_operands(operands);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux,
        },
    );
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, raw_bits: u128) -> ValueId {
    let bits = ty.int_bits().unwrap_or(64);
    let masked = mask_bits(raw_bits, bits);
    let next_iid = func.insts.len() as u32;
    let val = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let inst = if masked == 0 {
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: val,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        }
    } else {
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(ConstData::Int(masked));
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        }
    };
    func.append_inst(bb, inst);
    val
}

fn emit_to_i64_before(func: &mut Function, before: InstId, val: ValueId, ty: TypeId) -> ValueId {
    match ty {
        TypeId::I64 => val,
        TypeId::I8 | TypeId::I16 | TypeId::I32 => {
            emit_inst_before(func, before, Opcode::ZExt, InstFlags::NONE, 0, &[val.raw()], TypeId::I64)
        }
        TypeId::I128 => {
            emit_inst_before(func, before, Opcode::Trunc, InstFlags::NONE, 0, &[val.raw()], TypeId::I64)
        }
        _ => val,
    }
}

fn append_to_i64(func: &mut Function, bb: BlockId, val: ValueId, ty: TypeId) -> ValueId {
    match ty {
        TypeId::I64 => val,
        TypeId::I8 | TypeId::I16 | TypeId::I32 => {
            append_val_inst(func, bb, Opcode::ZExt, InstFlags::NONE, 0, &[val.raw()], TypeId::I64)
        }
        TypeId::I128 => {
            append_val_inst(func, bb, Opcode::Trunc, InstFlags::NONE, 0, &[val.raw()], TypeId::I64)
        }
        _ => val,
    }
}

/// Replaces `bb`'s entire instruction list with a single `Opcode::Unreachable`.
fn kill_block_to_unreachable(func: &mut Function, bb: BlockId) {
    let insts: Vec<InstId> = func.block_insts(bb).collect();
    for iid in insts {
        unlink_inst_clean(func, iid);
    }
    func.branch_weights.retain(|&(b, _, _)| b != bb);
    append_void_inst(func, bb, Opcode::Unreachable, InstFlags::NONE, 0, &[]);
}

/// Disconnects all dedicated case/default blocks in `candidate_dead_blocks` that have
/// zero incoming CFG edges and no values escaping outside the block (ignoring `merge_bb`'s
/// Phi incoming edge from the block itself), using a single `O(I)` zero-alloc scan.
fn kill_dead_candidate_blocks(
    func: &mut Function,
    entry_bb: BlockId,
    merge_bb: Option<BlockId>,
    candidate_dead_blocks: &[BlockId],
) {
    if candidate_dead_blocks.is_empty() {
        return;
    }
    let num_blocks = func.blocks.len();
    let mut targeted = vec![false; num_blocks];
    for blk in &func.blocks {
        let last = blk.last_inst;
        if last.is_invalid() {
            continue;
        }
        let inst = &func.insts[last.index()];
        for succ in func.terminator_succs(inst) {
            if succ.index() < num_blocks {
                targeted[succ.index()] = true;
            }
        }
    }

    let mut is_eligible = vec![false; num_blocks];
    let mut eligible: Vec<BlockId> = Vec::new();
    for &db in candidate_dead_blocks {
        if db == entry_bb || db == BlockId::new(0) || Some(db) == merge_bb {
            continue;
        }
        if db.index() < num_blocks && !targeted[db.index()] && !is_eligible[db.index()] {
            is_eligible[db.index()] = true;
            eligible.push(db);
        }
    }
    if eligible.is_empty() {
        return;
    }

    let mut escapes = vec![false; num_blocks];
    for bi in 0..num_blocks {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi && merge_bb == Some(bb) {
                func.for_each_phi_incoming(inst, |p, v| {
                    if let Some(def_bb) = value_def_block(func, v)
                        && is_eligible[def_bb.index()]
                        && def_bb != bb
                        && p != def_bb
                    {
                        escapes[def_bb.index()] = true;
                    }
                });
            } else {
                for_each_inst_value_use(func, inst, |v| {
                    if let Some(def_bb) = value_def_block(func, v)
                        && is_eligible[def_bb.index()]
                        && def_bb != bb
                    {
                        escapes[def_bb.index()] = true;
                    }
                });
            }
        }
    }

    for db in eligible {
        if !escapes[db.index()] {
            kill_block_to_unreachable(func, db);
        }
    }
}

fn value_dominates_block(func: &Function, dom: &DomTree, v: ValueId, target_bb: BlockId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_inst = InstId::new(meta.def);
    if def_inst.is_invalid() || def_inst.index() >= func.inst_links.len() {
        return false;
    }
    let def_bb = func.inst_links[def_inst.index()].block;
    if def_bb.is_invalid() {
        return false;
    }
    dom.dominates(def_bb, target_bb)
}

fn rewrite_phi_pred(func: &mut Function, bb: BlockId, old_pred: BlockId, new_pred: BlockId) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        let mut new_words = Vec::with_capacity(incs.len() * 2);
        for (p, v) in incs {
            let mapped = if p == old_pred { new_pred } else { p };
            new_words.push(mapped.raw());
            new_words.push(v.raw());
        }
        let (ops_start, ops_len) = func.push_operands(&new_words);
        func.insts[phi_id.index()].ops_start = ops_start;
        func.insts[phi_id.index()].ops_len = ops_len;
    }
}

struct SavedMergePhis {
    merge_bb: BlockId,
    phis: Vec<(InstId, Vec<(BlockId, ValueId)>)>,
}

fn apply_lowering(
    func: &mut Function,
    cand: &LutCandidate,
    plan: &LoweringPlan,
    table_ids: &[DataId],
) {
    let entry_bb = cand.entry_bb;
    let old_term_id = func.blocks[entry_bb.index()].last_inst;

    // Snapshot existing merge_bb phi incomings before we modify blocks/edges.
    let old_merge_phis: Option<SavedMergePhis> = match &cand.outcome {
        LutOutcome::MergePhis { merge_bb, phis } => {
            let saved = phis
                .iter()
                .map(|&(pid, _)| (pid, func.phi_incomings(&func.insts[pid.index()])))
                .collect();
            Some(SavedMergePhis {
                merge_bb: *merge_bb,
                phis: saved,
            })
        }
        LutOutcome::DirectReturn { .. } => None,
    };

    let (k_min, span) = match *plan {
        LoweringPlan::Bitset { k_min, span, .. }
        | LoweringPlan::Linear { k_min, span, .. }
        | LoweringPlan::Rodata { k_min, span, .. } => (k_min, span),
    };

    // Emit `idx = key.wrapping_sub(k_min)` and `in_range = idx <=u (span - 1)` in `entry_bb`.
    let idx = if k_min == 0 {
        cand.key
    } else {
        let k_min_c = insert_const_int_before(func, old_term_id, cand.key_ty, k_min);
        emit_inst_before(
            func,
            old_term_id,
            Opcode::Sub,
            InstFlags::NONE,
            0,
            &[cand.key.raw(), k_min_c.raw()],
            cand.key_ty,
        )
    };
    let max_idx_c = insert_const_int_before(func, old_term_id, cand.key_ty, (span - 1) as u128);
    let in_range = emit_inst_before(
        func,
        old_term_id,
        Opcode::ICmp,
        InstFlags::NONE,
        ICmpPred::Ule as u16,
        &[idx.raw(), max_idx_c.raw()],
        TypeId::I1,
    );

    // Track explicit new/overridden incoming values for `merge_bb`'s phis: `(pred_bb, vals_per_phi)`.
    let mut new_phi_edges: Vec<(BlockId, Vec<ValueId>)> = Vec::new();

    match plan {
        LoweringPlan::Bitset {
            bitmask,
            branchless_default: Some(def_bit),
            ..
        } => {
            // Completely branchless bitset LUT right in `entry_bb` (zero `.rodata`, zero new blocks).
            let idx64 = emit_to_i64_before(func, old_term_id, idx, cand.key_ty);
            let mask63 = insert_const_int_before(func, old_term_id, TypeId::I64, 63);
            let safe_idx = emit_inst_before(
                func,
                old_term_id,
                Opcode::And,
                InstFlags::NONE,
                0,
                &[idx64.raw(), mask63.raw()],
                TypeId::I64,
            );
            let bitmask_c = insert_const_int_before(func, old_term_id, TypeId::I64, *bitmask as u128);
            let shifted = emit_inst_before(
                func,
                old_term_id,
                Opcode::LShr,
                InstFlags::NONE,
                0,
                &[bitmask_c.raw(), safe_idx.raw()],
                TypeId::I64,
            );
            let one_c = insert_const_int_before(func, old_term_id, TypeId::I64, 1);
            let lsb = emit_inst_before(
                func,
                old_term_id,
                Opcode::And,
                InstFlags::NONE,
                0,
                &[shifted.raw(), one_c.raw()],
                TypeId::I64,
            );
            let bit = emit_inst_before(
                func,
                old_term_id,
                Opcode::Trunc,
                InstFlags::NONE,
                0,
                &[lsb.raw()],
                TypeId::I1,
            );
            let def_c = insert_const_int_before(func, old_term_id, TypeId::I1, *def_bit);
            let res = emit_inst_before(
                func,
                old_term_id,
                Opcode::Select,
                InstFlags::NONE,
                0,
                &[in_range.raw(), bit.raw(), def_c.raw()],
                TypeId::I1,
            );

            unlink_inst_clean(func, old_term_id);
            func.branch_weights.retain(|&(b, _, _)| b != entry_bb);

            match &cand.outcome {
                LutOutcome::MergePhis { merge_bb, .. } => {
                    append_void_inst(func, entry_bb, Opcode::Jump, InstFlags::NONE, 0, &[merge_bb.raw()]);
                    new_phi_edges.push((entry_bb, vec![res]));
                }
                LutOutcome::DirectReturn { .. } => {
                    append_void_inst(func, entry_bb, Opcode::Return, InstFlags::NONE, 0, &[res.raw()]);
                }
            }
        }
        LoweringPlan::Bitset {
            bitmask,
            branchless_default: None,
            ..
        } => {
            // Bitset LUT inside `lut_bb` with fallback branch to non-constant `default_bb`.
            let default_bb = cand.default.target_bb();
            let lut_bb = func.create_block();

            if let (
                LutOutcome::MergePhis { merge_bb, .. },
                DefaultBehavior::Arbitrary {
                    target_bb,
                    merge_phi_vals: Some(def_vals),
                    ..
                },
            ) = (&cand.outcome, &cand.default)
                && *target_bb == *merge_bb
            {
                new_phi_edges.push((entry_bb, def_vals.clone()));
            }

            unlink_inst_clean(func, old_term_id);
            func.branch_weights.retain(|&(b, _, _)| b != entry_bb);
            append_void_inst(
                func,
                entry_bb,
                Opcode::Branch,
                InstFlags::NONE,
                0,
                &[in_range.raw(), lut_bb.raw(), default_bb.raw()],
            );

            let idx64 = append_to_i64(func, lut_bb, idx, cand.key_ty);
            let mask63 = append_const_int(func, lut_bb, TypeId::I64, 63);
            let safe_idx = append_val_inst(
                func,
                lut_bb,
                Opcode::And,
                InstFlags::NONE,
                0,
                &[idx64.raw(), mask63.raw()],
                TypeId::I64,
            );
            let bitmask_c = append_const_int(func, lut_bb, TypeId::I64, *bitmask as u128);
            let shifted = append_val_inst(
                func,
                lut_bb,
                Opcode::LShr,
                InstFlags::NONE,
                0,
                &[bitmask_c.raw(), safe_idx.raw()],
                TypeId::I64,
            );
            let one_c = append_const_int(func, lut_bb, TypeId::I64, 1);
            let lsb = append_val_inst(
                func,
                lut_bb,
                Opcode::And,
                InstFlags::NONE,
                0,
                &[shifted.raw(), one_c.raw()],
                TypeId::I64,
            );
            let bit = append_val_inst(
                func,
                lut_bb,
                Opcode::Trunc,
                InstFlags::NONE,
                0,
                &[lsb.raw()],
                TypeId::I1,
            );

            match &cand.outcome {
                LutOutcome::MergePhis { merge_bb, .. } => {
                    append_void_inst(func, lut_bb, Opcode::Jump, InstFlags::NONE, 0, &[merge_bb.raw()]);
                    new_phi_edges.push((lut_bb, vec![bit]));
                }
                LutOutcome::DirectReturn { .. } => {
                    append_void_inst(func, lut_bb, Opcode::Return, InstFlags::NONE, 0, &[bit.raw()]);
                }
            }
        }
        LoweringPlan::Linear {
            cols,
            branchless_default: Some(def_vals),
            ..
        } => {
            let output_tys = cand.outcome.output_types();
            let key_bits = cand.key_ty.int_bits().unwrap_or(64);
            let mut results = Vec::with_capacity(output_tys.len());
            for ((&out_ty, &(base, step)), &def_v) in
                output_tys.iter().zip(cols.iter()).zip(def_vals.iter())
            {
                let out_bits = out_ty.int_bits().unwrap_or(64);
                let lin_val = if step == 0 {
                    insert_const_int_before(func, old_term_id, out_ty, base)
                } else {
                    let idx_cast = if key_bits == out_bits {
                        idx
                    } else if key_bits < out_bits {
                        emit_inst_before(
                            func,
                            old_term_id,
                            Opcode::ZExt,
                            InstFlags::NONE,
                            0,
                            &[idx.raw()],
                            out_ty,
                        )
                    } else {
                        emit_inst_before(
                            func,
                            old_term_id,
                            Opcode::Trunc,
                            InstFlags::NONE,
                            0,
                            &[idx.raw()],
                            out_ty,
                        )
                    };
                    if base == 0 {
                        idx_cast
                    } else {
                        let base_c = insert_const_int_before(func, old_term_id, out_ty, base);
                        emit_inst_before(
                            func,
                            old_term_id,
                            Opcode::Add,
                            InstFlags::NONE,
                            0,
                            &[idx_cast.raw(), base_c.raw()],
                            out_ty,
                        )
                    }
                };
                let def_c = insert_const_int_before(func, old_term_id, out_ty, def_v);
                let sel = emit_inst_before(
                    func,
                    old_term_id,
                    Opcode::Select,
                    InstFlags::NONE,
                    0,
                    &[in_range.raw(), lin_val.raw(), def_c.raw()],
                    out_ty,
                );
                results.push(sel);
            }

            unlink_inst_clean(func, old_term_id);
            func.branch_weights.retain(|&(b, _, _)| b != entry_bb);

            match &cand.outcome {
                LutOutcome::MergePhis { merge_bb, .. } => {
                    append_void_inst(
                        func,
                        entry_bb,
                        Opcode::Jump,
                        InstFlags::NONE,
                        0,
                        &[merge_bb.raw()],
                    );
                    new_phi_edges.push((entry_bb, results));
                }
                LutOutcome::DirectReturn { .. } => {
                    let raw: Vec<u32> = results.iter().map(|v| v.raw()).collect();
                    append_void_inst(func, entry_bb, Opcode::Return, InstFlags::NONE, 0, &raw);
                }
            }
        }
        LoweringPlan::Linear {
            cols,
            branchless_default: None,
            ..
        } => {
            let default_bb = cand.default.target_bb();
            let lut_bb = func.create_block();

            if let (
                LutOutcome::MergePhis { merge_bb, .. },
                DefaultBehavior::Arbitrary {
                    target_bb,
                    merge_phi_vals: Some(def_vals),
                    ..
                },
            ) = (&cand.outcome, &cand.default)
                && *target_bb == *merge_bb
            {
                new_phi_edges.push((entry_bb, def_vals.clone()));
            }

            unlink_inst_clean(func, old_term_id);
            func.branch_weights.retain(|&(b, _, _)| b != entry_bb);
            append_void_inst(
                func,
                entry_bb,
                Opcode::Branch,
                InstFlags::NONE,
                0,
                &[in_range.raw(), lut_bb.raw(), default_bb.raw()],
            );

            let output_tys = cand.outcome.output_types();
            let key_bits = cand.key_ty.int_bits().unwrap_or(64);
            let mut results = Vec::with_capacity(output_tys.len());
            for (&out_ty, &(base, step)) in output_tys.iter().zip(cols.iter()) {
                let out_bits = out_ty.int_bits().unwrap_or(64);
                let lin_val = if step == 0 {
                    append_const_int(func, lut_bb, out_ty, base)
                } else {
                    let idx_cast = if key_bits == out_bits {
                        idx
                    } else if key_bits < out_bits {
                        append_val_inst(
                            func,
                            lut_bb,
                            Opcode::ZExt,
                            InstFlags::NONE,
                            0,
                            &[idx.raw()],
                            out_ty,
                        )
                    } else {
                        append_val_inst(
                            func,
                            lut_bb,
                            Opcode::Trunc,
                            InstFlags::NONE,
                            0,
                            &[idx.raw()],
                            out_ty,
                        )
                    };
                    if base == 0 {
                        idx_cast
                    } else {
                        let base_c = append_const_int(func, lut_bb, out_ty, base);
                        append_val_inst(
                            func,
                            lut_bb,
                            Opcode::Add,
                            InstFlags::NONE,
                            0,
                            &[idx_cast.raw(), base_c.raw()],
                            out_ty,
                        )
                    }
                };
                results.push(lin_val);
            }

            match &cand.outcome {
                LutOutcome::MergePhis { merge_bb, .. } => {
                    append_void_inst(
                        func,
                        lut_bb,
                        Opcode::Jump,
                        InstFlags::NONE,
                        0,
                        &[merge_bb.raw()],
                    );
                    new_phi_edges.push((lut_bb, results));
                }
                LutOutcome::DirectReturn { .. } => {
                    let raw: Vec<u32> = results.iter().map(|v| v.raw()).collect();
                    append_void_inst(func, lut_bb, Opcode::Return, InstFlags::NONE, 0, &raw);
                }
            }
        }
        LoweringPlan::Rodata { tables, .. } => {
            let default_bb = cand.default.target_bb();
            let lut_bb = func.create_block();

            // If `default_bb == merge_bb`, supply `entry_bb`'s fallthrough incoming values
            // (fresh constants for `Const`, or the verified `last_cond_bb` values for `Arbitrary`).
            if let LutOutcome::MergePhis { merge_bb, phis } = &cand.outcome {
                match &cand.default {
                    DefaultBehavior::Const { vals, target_bb } if *target_bb == *merge_bb => {
                        let mut def_vids = Vec::with_capacity(phis.len());
                        for (i, &(_, ty)) in phis.iter().enumerate() {
                            let v = match vals[i] {
                                LutValue::Int(c) => {
                                    insert_const_int_before(func, old_term_id, ty, c)
                                }
                                LutValue::NullPtr => {
                                    let next_iid = func.insts.len() as u32;
                                    let zv =
                                        func.alloc_value(next_iid, TypeId::PTR, ValueFlags::NONE);
                                    func.insert_inst_before(
                                        old_term_id,
                                        Inst {
                                            op: Opcode::ConstZero,
                                            flags: InstFlags::NONE,
                                            result: zv,
                                            ops_start: 0,
                                            ops_len: 0,
                                            aux: 0,
                                        },
                                    );
                                    zv
                                }
                                LutValue::GlobalPtr { target, addend } => {
                                    let (g_raw, g_flags) = match target {
                                        GlobalRef::Data(did) => (did.raw(), InstFlags::NONE),
                                        GlobalRef::Func(fid) => {
                                            (fid.raw(), InstFlags::GLOBAL_IS_FUNC)
                                        }
                                    };
                                    let base = emit_inst_before(
                                        func,
                                        old_term_id,
                                        Opcode::AddrOfGlobal,
                                        g_flags,
                                        0,
                                        &[g_raw],
                                        TypeId::PTR,
                                    );
                                    if addend == 0 {
                                        base
                                    } else {
                                        let off_c = insert_const_int_before(
                                            func,
                                            old_term_id,
                                            TypeId::I64,
                                            addend as u64 as u128,
                                        );
                                        emit_inst_before(
                                            func,
                                            old_term_id,
                                            Opcode::PtrOffset,
                                            InstFlags::NONE,
                                            0,
                                            &[base.raw(), off_c.raw()],
                                            TypeId::PTR,
                                        )
                                    }
                                }
                            };
                            def_vids.push(v);
                        }
                        new_phi_edges.push((entry_bb, def_vids));
                    }
                    DefaultBehavior::Arbitrary {
                        target_bb,
                        merge_phi_vals: Some(def_vals),
                        ..
                    } if *target_bb == *merge_bb => {
                        new_phi_edges.push((entry_bb, def_vals.clone()));
                    }
                    _ => {}
                }
            }

            unlink_inst_clean(func, old_term_id);
            func.branch_weights.retain(|&(b, _, _)| b != entry_bb);
            append_void_inst(
                func,
                entry_bb,
                Opcode::Branch,
                InstFlags::NONE,
                0,
                &[in_range.raw(), lut_bb.raw(), default_bb.raw()],
            );

            let idx64 = append_to_i64(func, lut_bb, idx, cand.key_ty);
            let output_tys = cand.outcome.output_types();
            let mut loaded_vals = Vec::with_capacity(output_tys.len());

            for ((&out_ty, table), &did) in output_tys
                .iter()
                .zip(tables.iter())
                .zip(table_ids.iter())
            {
                let base_ptr = append_val_inst(
                    func,
                    lut_bb,
                    Opcode::AddrOfGlobal,
                    InstFlags::NONE,
                    0,
                    &[did.raw()],
                    TypeId::PTR,
                );
                let elem_size = table.align;
                let byte_off = match elem_size {
                    1 => idx64,
                    2 => {
                        let sh = append_const_int(func, lut_bb, TypeId::I64, 1);
                        append_val_inst(
                            func,
                            lut_bb,
                            Opcode::Shl,
                            InstFlags::NONE,
                            0,
                            &[idx64.raw(), sh.raw()],
                            TypeId::I64,
                        )
                    }
                    4 => {
                        let sh = append_const_int(func, lut_bb, TypeId::I64, 2);
                        append_val_inst(
                            func,
                            lut_bb,
                            Opcode::Shl,
                            InstFlags::NONE,
                            0,
                            &[idx64.raw(), sh.raw()],
                            TypeId::I64,
                        )
                    }
                    8 => {
                        let sh = append_const_int(func, lut_bb, TypeId::I64, 3);
                        append_val_inst(
                            func,
                            lut_bb,
                            Opcode::Shl,
                            InstFlags::NONE,
                            0,
                            &[idx64.raw(), sh.raw()],
                            TypeId::I64,
                        )
                    }
                    other => {
                        let stride = append_const_int(func, lut_bb, TypeId::I64, u128::from(other));
                        append_val_inst(
                            func,
                            lut_bb,
                            Opcode::Mul,
                            InstFlags::NONE,
                            0,
                            &[idx64.raw(), stride.raw()],
                            TypeId::I64,
                        )
                    }
                };
                let elem_ptr = append_val_inst(
                    func,
                    lut_bb,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    0,
                    &[base_ptr.raw(), byte_off.raw()],
                    TypeId::PTR,
                );
                let raw_val = append_val_inst(
                    func,
                    lut_bb,
                    Opcode::Load,
                    InstFlags::NONE,
                    0,
                    &[elem_ptr.raw(), elem_size],
                    table.load_ty,
                );
                let val = if table.load_ty == out_ty {
                    raw_val
                } else {
                    append_val_inst(
                        func,
                        lut_bb,
                        Opcode::ZExt,
                        InstFlags::NONE,
                        0,
                        &[raw_val.raw()],
                        out_ty,
                    )
                };
                loaded_vals.push(val);
            }

            match &cand.outcome {
                LutOutcome::MergePhis { merge_bb, .. } => {
                    append_void_inst(func, lut_bb, Opcode::Jump, InstFlags::NONE, 0, &[merge_bb.raw()]);
                    new_phi_edges.push((lut_bb, loaded_vals));
                }
                LutOutcome::DirectReturn { .. } => {
                    let raw_rets: Vec<u32> = loaded_vals.iter().map(|v| v.raw()).collect();
                    append_void_inst(func, lut_bb, Opcode::Return, InstFlags::NONE, 0, &raw_rets);
                }
            }
        }
    }

    // Disconnect intermediate equality-chain condition blocks.
    for &cb in &cand.chain_cond_blocks {
        kill_block_to_unreachable(func, cb);
    }

    // Disconnect dedicated case/default blocks that now have zero incoming CFG edges.
    let merge_bb_opt = old_merge_phis.as_ref().map(|s| s.merge_bb);
    kill_dead_candidate_blocks(func, entry_bb, merge_bb_opt, &cand.candidate_dead_blocks);

    // Recompute CFG so `block_preds(merge_bb)` is exact, then rewrite `merge_bb` Phis.
    func.recompute_cfg();

    if let DefaultBehavior::Arbitrary {
        target_bb,
        rename_phi_pred_from: Some(old_pred),
        ..
    } = &cand.default
    {
        rewrite_phi_pred(func, *target_bb, *old_pred, entry_bb);
    }

    if let Some(SavedMergePhis {
        merge_bb,
        phis: saved_phis,
    }) = old_merge_phis
    {
        let new_preds: Vec<BlockId> = func.block_preds(merge_bb).to_vec();
        let override_map: FxHashMap<BlockId, Vec<ValueId>> = new_phi_edges.into_iter().collect();

        for (phi_idx, (phi_id, old_incs)) in saved_phis.into_iter().enumerate() {
            let old_map: FxHashMap<BlockId, ValueId> = old_incs.into_iter().collect();
            let mut new_words = Vec::with_capacity(new_preds.len() * 2);
            for &pred in &new_preds {
                let val = if let Some(vals) = override_map.get(&pred) {
                    vals[phi_idx]
                } else if let Some(&v) = old_map.get(&pred) {
                    v
                } else {
                    continue;
                };
                new_words.push(pred.raw());
                new_words.push(val.raw());
            }
            let (ops_start, ops_len) = func.push_operands(&new_words);
            func.insts[phi_id.index()].ops_start = ops_start;
            func.insts[phi_id.index()].ops_len = ops_len;
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, TargetSpec,
        TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pipeline;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn test_target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    #[test]
    fn switch_to_rodata_lut_and_dedup_across_functions() {
        let mut mb = ModuleBuilder::new(test_target());
        let build_switch_fn = |mb: &mut ModuleBuilder, name: &str| {
            let fid = mb.declare_function(name, vec![TypeId::I32], vec![TypeId::I32], CallingConv::Rust);
            {
                let mut fb = mb.build_function(fid);
                let k = fb.param(0);
                let entry = fb.create_block();
                let b0 = fb.create_block();
                let b1 = fb.create_block();
                let b2 = fb.create_block();
                let b3 = fb.create_block();
                let b4 = fb.create_block();
                let b5 = fb.create_block();
                let def = fb.create_block();
                let merge = fb.create_block();

                fb.switch_to_block(entry);
                fb.switch(
                    k,
                    def,
                    vec![
                        (10, b0),
                        (11, b1),
                        (12, b2),
                        (13, b3),
                        (14, b4),
                        (15, b5),
                    ],
                );

                let pairs = [
                    (b0, 100u128),
                    (b1, 200),
                    (b2, 300),
                    (b3, 400),
                    (b4, 500),
                    (b5, 600),
                    (def, 999),
                ];
                let mut incs = Vec::new();
                for (bb, c) in pairs {
                    fb.switch_to_block(bb);
                    let v = fb.const_int(TypeId::I32, c);
                    fb.jump(merge);
                    incs.push((bb, v));
                }

                fb.switch_to_block(merge);
                let (_, res) = fb.phi(TypeId::I32, &incs);
                fb.ret(&[res]);
                fb.finish();
            }
            fid
        };

        let f1 = build_switch_fn(&mut mb, "f1");
        let _f2 = build_switch_fn(&mut mb, "f2");
        let module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(SwitchLutPass);

        for probe in [0u128, 9, 10, 11, 12, 13, 14, 15, 16, 1000] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                f1,
                &[InterpValue::int(probe, 32)],
                InterpConfig::default(),
            )
            .unwrap();
            // Both f1 and f2 should share ONE deduplicated `.rodata` LUT object!
            assert_eq!(after.data_objects.len(), 1);
            assert_eq!(after.data_objects[0].section, DataSection::Rodata);
            assert_eq!(after.data_objects[0].linkage, Linkage::Internal);
            assert!(after.data_objects[0].name.starts_with("__wz_lut_"));

            let fn1 = after.defined_func(f1).unwrap();
            assert!(!fn1.blocks.iter().any(|b| {
                b.last_inst.is_valid() && fn1.insts[b.last_inst.index()].op == Opcode::Switch
            }));
        }
    }

    #[test]
    fn bitset_packed_boolean_lut_emits_zero_rodata() {
        let mut mb = ModuleBuilder::new(test_target());
        let fid = mb.declare_function(
            "is_vowel",
            vec![TypeId::I8],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let entry = fb.create_block();
            let b_a = fb.create_block();
            let b_e = fb.create_block();
            let b_i = fb.create_block();
            let b_o = fb.create_block();
            let b_u = fb.create_block();
            let def = fb.create_block();

            fb.switch_to_block(entry);
            fb.switch(
                k,
                def,
                vec![
                    (b'a' as u128, b_a),
                    (b'e' as u128, b_e),
                    (b'i' as u128, b_i),
                    (b'o' as u128, b_o),
                    (b'u' as u128, b_u),
                ],
            );

            for bb in [b_a, b_e, b_i, b_o, b_u] {
                fb.switch_to_block(bb);
                let t = fb.const_int(TypeId::I1, 1);
                fb.ret(&[t]);
            }
            fb.switch_to_block(def);
            let f = fb.const_int(TypeId::I1, 0);
            fb.ret(&[f]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(SwitchLutPass);

        for ch in [0u8, b'a', b'b', b'e', b'i', b'o', b'u', b'z', 255] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::int(u128::from(ch), 8)],
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(after.data_objects.len(), 0, "bitset LUT must emit 0 .rodata");
            let fn_after = after.defined_func(fid).unwrap();
            assert!(fn_after.block_insts(BlockId::new(0)).any(|id| {
                fn_after.insts[id.index()].op == Opcode::LShr
            }));
        }
    }

    #[test]
    fn bitset_boolean_lut_with_true_default_and_gaps() {
        let mut mb = ModuleBuilder::new(test_target());
        let fid = mb.declare_function(
            "is_not_excluded",
            vec![TypeId::I32],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let entry = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let def = fb.create_block();

            fb.switch_to_block(entry);
            // Gaps at 11, 13, 14 should yield default `1` (true).
            fb.switch(k, def, vec![(10, b0), (12, b1), (15, b2), (16, b3)]);
            for (bb, val) in [(b0, 0u128), (b1, 0), (b2, 1), (b3, 0)] {
                fb.switch_to_block(bb);
                let c = fb.const_int(TypeId::I1, val);
                fb.ret(&[c]);
            }
            fb.switch_to_block(def);
            let t = fb.const_int(TypeId::I1, 1);
            fb.ret(&[t]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::MinSize, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(SwitchLutPass);

        for probe in [0u128, 9, 10, 11, 12, 13, 14, 15, 16, 17, 1000] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::int(probe, 32)],
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(after.data_objects.len(), 0);
        }
    }

    #[test]
    fn cascading_if_else_eq_chain_to_multi_phi_rodata_lut() {
        let mut mb = ModuleBuilder::new(test_target());
        let fid = mb.declare_function(
            "chain_pair",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let c0 = fb.create_block();
            let c1 = fb.create_block();
            let c2 = fb.create_block();
            let c3 = fb.create_block();
            let c4 = fb.create_block();
            let c5 = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let b4 = fb.create_block();
            let b5 = fb.create_block();
            let def = fb.create_block();
            let merge = fb.create_block();

            let chain = [
                (c0, 0u128, b0, c1),
                (c1, 1, b1, c2),
                (c2, 2, b2, c3),
                (c3, 3, b3, c4),
                (c4, 4, b4, c5),
                (c5, 5, b5, def),
            ];
            for (cb, key_c, match_b, next_b) in chain {
                fb.switch_to_block(cb);
                let kc = fb.const_int(TypeId::I32, key_c);
                let cmp = fb.icmp(ICmpPred::Eq, k, kc);
                fb.branch(cmp, match_b, next_b);
            }

            let arms = [
                (b0, 10u128, 1u128),
                (b1, 20, 2),
                (b2, 30, 3),
                (b3, 40, 4),
                (b4, 50, 5),
                (b5, 60, 6),
                (def, 100, 7),
            ];
            let mut inc_a = Vec::new();
            let mut inc_b = Vec::new();
            for (bb, va, vb) in arms {
                fb.switch_to_block(bb);
                let a = fb.const_int(TypeId::I32, va);
                let b = fb.const_int(TypeId::I8, vb);
                fb.jump(merge);
                inc_a.push((bb, a));
                inc_b.push((bb, b));
            }

            fb.switch_to_block(merge);
            let (_, pa) = fb.phi(TypeId::I32, &inc_a);
            let (_, pb) = fb.phi(TypeId::I8, &inc_b);
            let pb32 = fb.cast(Opcode::ZExt, pb, TypeId::I32);
            let sum = fb.add(pa, pb32);
            fb.ret(&[sum]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(SwitchLutPass);

        for probe in [0u128, 1, 2, 3, 4, 5, 6, 99] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::int(probe, 32)],
                InterpConfig::default(),
            )
            .unwrap();
            // Two distinct `.rodata` tables (one I32, one I8).
            assert_eq!(after.data_objects.len(), 2);
        }
    }

    #[test]
    fn trap_default_lowers_when_dense_but_not_when_gapped() {
        let build = |gapped: bool| {
            let mut mb = ModuleBuilder::new(test_target());
            let fid = mb.declare_function("f", vec![TypeId::I32], vec![TypeId::I8], CallingConv::Rust);
            {
                let mut fb = mb.build_function(fid);
                let k = fb.param(0);
                let entry = fb.create_block();
                let b0 = fb.create_block();
                let b1 = fb.create_block();
                let b2 = fb.create_block();
                let b3 = fb.create_block();
                let b4 = fb.create_block();
                let def = fb.create_block();

                fb.switch_to_block(entry);
                let keys = if gapped {
                    vec![(0, b0), (1, b1), (3, b2), (4, b3), (5, b4)]
                } else {
                    vec![(0, b0), (1, b1), (2, b2), (3, b3), (4, b4)]
                };
                fb.switch(k, def, keys);
                for (i, bb) in [b0, b1, b2, b3, b4].into_iter().enumerate() {
                    fb.switch_to_block(bb);
                    let v = fb.const_int(TypeId::I8, (i as u128 + 1) * 10);
                    fb.ret(&[v]);
                }
                fb.switch_to_block(def);
                fb.trap(wz_ir::TrapCode::BoundsCheck);
                fb.finish();
            }
            (mb.finish(), fid)
        };

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(SwitchLutPass);

        // Dense + Trap default: lowers cleanly and traps identically on out-of-range.
        let (dense_mod, dense_f) = build(false);
        for probe in [0u128, 1, 2, 3, 4, 5, 99] {
            let after = diff_check_pipeline(
                &dense_mod,
                &pipe,
                dense_f,
                &[InterpValue::int(probe, 32)],
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(after.data_objects.len(), 1);
        }

        // Gapped + Trap default: MUST NOT lower (gap key `2` must still trap!).
        let (gap_mod, gap_f) = build(true);
        for probe in [0u128, 1, 2, 3, 4, 5, 6] {
            let after = diff_check_pipeline(
                &gap_mod,
                &pipe,
                gap_f,
                &[InterpValue::int(probe, 32)],
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(after.data_objects.len(), 0);
        }
    }

    #[test]
    fn eq_chain_with_direct_edge_to_merge_bb_as_default() {
        let mut mb = ModuleBuilder::new(test_target());
        let fid = mb.declare_function(
            "direct_merge_default",
            vec![TypeId::I32],
            vec![TypeId::I16],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let k = fb.param(0);
            let c0 = fb.create_block();
            let c1 = fb.create_block();
            let c2 = fb.create_block();
            let c3 = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(c0);
            let k0 = fb.const_int(TypeId::I32, 0);
            let cmp0 = fb.icmp(ICmpPred::Eq, k, k0);
            fb.branch(cmp0, b0, c1);

            fb.switch_to_block(c1);
            let k1 = fb.const_int(TypeId::I32, 1);
            let cmp1 = fb.icmp(ICmpPred::Eq, k, k1);
            fb.branch(cmp1, b1, c2);

            fb.switch_to_block(c2);
            let k2 = fb.const_int(TypeId::I32, 2);
            let cmp2 = fb.icmp(ICmpPred::Eq, k, k2);
            fb.branch(cmp2, b2, c3);

            // Final chain block branches directly to `merge` with a chain-local default const.
            fb.switch_to_block(c3);
            let k3 = fb.const_int(TypeId::I32, 3);
            let def_v = fb.const_int(TypeId::I16, 777);
            let cmp3 = fb.icmp(ICmpPred::Eq, k, k3);
            fb.branch(cmp3, b3, merge);

            let mut incs = vec![(c3, def_v)];
            for (bb, val) in [(b0, 11u128), (b1, 22), (b2, 33), (b3, 44)] {
                fb.switch_to_block(bb);
                let v = fb.const_int(TypeId::I16, val);
                fb.jump(merge);
                incs.push((bb, v));
            }

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I16, &incs);
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(SwitchLutPass);

        for probe in [0u128, 1, 2, 3, 4, 999] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                fid,
                &[InterpValue::int(probe, 32)],
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(after.data_objects.len(), 1);
        }
    }

    #[test]
    fn switch_to_ptr_and_len_relro_lut_deduped() {
        let mut mb = ModuleBuilder::new(test_target());
        let pool = mb.add_data(
            "ERR_POOL",
            1,
            DataSection::Rodata,
            b"ok!badio!eofmaxnil".to_vec(),
        );
        let fallback_str = mb.add_data("ERR_UNK", 1, DataSection::Rodata, b"unknown".to_vec());

        let build_desc = |mb: &mut ModuleBuilder, name: &str| {
            let fid = mb.declare_function(
                name,
                vec![TypeId::I32],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let k = fb.param(0);
                let entry = fb.create_block();
                let def = fb.create_block();
                let merge = fb.create_block();
                let arms: &[(u128, u64, u128)] = &[
                    (1, 0, 3),
                    (2, 3, 3),
                    (3, 6, 3),
                    (4, 9, 3),
                    (5, 12, 3),
                    (6, 15, 3),
                ];
                let mut arm_bbs = Vec::new();
                let mut sw_cases = Vec::new();
                for &(key, _, _) in arms {
                    let bb = fb.create_block();
                    arm_bbs.push(bb);
                    sw_cases.push((key, bb));
                }
                fb.switch_to_block(entry);
                fb.switch(k, def, sw_cases);

                let mut ptr_incs = Vec::new();
                let mut len_incs = Vec::new();
                for (&(_, off, len), &bb) in arms.iter().zip(&arm_bbs) {
                    fb.switch_to_block(bb);
                    let base = fb.addr_of_data(pool);
                    let p = if off == 0 {
                        base
                    } else {
                        let oc = fb.const_int(TypeId::I64, u128::from(off));
                        fb.ptr_offset(base, oc)
                    };
                    let l = fb.const_int(TypeId::I64, len);
                    fb.jump(merge);
                    ptr_incs.push((bb, p));
                    len_incs.push((bb, l));
                }
                fb.switch_to_block(def);
                let fp = fb.addr_of_data(fallback_str);
                let fl = fb.const_int(TypeId::I64, 7);
                fb.jump(merge);
                ptr_incs.push((def, fp));
                len_incs.push((def, fl));

                fb.switch_to_block(merge);
                let (_, ptr_v) = fb.phi(TypeId::PTR, &ptr_incs);
                let (_, len_v) = fb.phi(TypeId::I64, &len_incs);
                let first_b = fb.load(ptr_v, TypeId::I8, 1);
                let fb64 = fb.cast(Opcode::ZExt, first_b, TypeId::I64);
                let out = fb.add(fb64, len_v);
                fb.ret(&[out]);
                fb.finish();
            }
            fid
        };

        let f1 = build_desc(&mut mb, "errno_desc_a");
        let _f2 = build_desc(&mut mb, "errno_desc_b");
        let module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(SwitchLutPass);

        for probe in [0u128, 1, 2, 3, 4, 5, 6, 7, 99] {
            let after = diff_check_pipeline(
                &module,
                &pipe,
                f1,
                &[InterpValue::int(probe, 32)],
                InterpConfig::default(),
            )
            .unwrap();
            // pool + fallback + 1 deduplicated DataRelRo ptr LUT + 1 deduplicated u8 len LUT = 4.
            assert_eq!(after.data_objects.len(), 4);
            let rel_obj = after
                .data_objects
                .iter()
                .find(|d| d.name.starts_with("__wz_lut_rel_"))
                .expect("expected DataRelRo pointer LUT");
            assert_eq!(rel_obj.section, DataSection::Rodata);
            assert!(!rel_obj.writable);
            assert_eq!(rel_obj.relocs.len(), 6);
            assert_eq!(rel_obj.relocs[1].addend, 3);
            let len_obj = after
                .data_objects
                .iter()
                .find(|d| d.name.starts_with("__wz_lut_") && !d.name.starts_with("__wz_lut_rel_"))
                .expect("expected compacted length LUT");
            assert_eq!(len_obj.bytes.len(), 6, "I64 lengths <= 255 must compact to 1B/entry");
        }
    }
}
