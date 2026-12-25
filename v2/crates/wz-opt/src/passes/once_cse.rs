//! Dominated Monotonic `Once` / `LazyLock` CSE (`OnceLockCsePass`).
//!
//! Eliminates redundant acquire loads, completion checks, and cold init calls
//! on statically-initialized `std::sync::Once` / `LazyLock` / `OnceLock` globals
//! when dominated by an earlier completed check in the same function, and forwards
//! immutable payload loads across dominated lookups (even across intervening calls/stores)
//! when module-wide write-once & non-escape soundness holds.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, AtomicOrder, BlockId, CallTarget, DataId, DataSection, FuncId, Function,
    GlobalRef, ICmpPred, InstFlags, InstId, Linkage, Module, Opcode, SlotId, TypeId, ValueFlags,
    ValueId,
};
use wz_runtime::ContentCache;
use wz_target::OptLevel;

use crate::analysis::{CfgInfo, DomTree, FnEffectSummary};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
    remove_phi_incoming, sign_extend_bits, unlink_inst_clean, value_use_counts,
};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Release-only module pass eliminating dominated monotonic `Once`/`LazyLock` checks
/// and forwarding immutable payload loads on verified write-once globals.
pub struct OnceLockCsePass;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OnceFuncKind {
    /// High-level `std::sync::once::Once::call_once` / `call_once_force` (`(&Once, ...) -> ()`).
    CallOnce,
    /// Low-level cold slow-path `std::sys::sync::once::...::Once::call` (`(&Once, ...)`).
    SysOnceCall,
}

impl ModulePass for OnceLockCsePass {
    fn name(&self) -> &'static str {
        "once-lock-cse"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        // Strictly release-only (`-O2`/`-O3`): zero Debug (`-O0`/`-O1`) compile-time impact.
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive) {
            return Ok(PreservedAnalyses::ALL);
        }
        if module.functions.is_empty() || module.data_objects.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast-skip: classify recognized `std::sync::Once` symbols across defined + extern funcs.
        let mut once_funcs: FxHashMap<FuncId, OnceFuncKind> = FxHashMap::default();
        let mut atomic_load_funcs: FxHashSet<FuncId> = FxHashSet::default();
        for f in &module.functions {
            if let Some(kind) = classify_once_symbol(&f.name, &f.sig) {
                once_funcs.insert(f.id, kind);
            } else if is_atomic_load_symbol(&f.name, &f.sig) {
                atomic_load_funcs.insert(f.id);
            }
        }
        for ext in &module.extern_funcs {
            if let Some(kind) = classify_once_symbol(&ext.name, &ext.sig) {
                once_funcs.insert(ext.id, kind);
            } else if is_atomic_load_symbol(&ext.name, &ext.sig) {
                atomic_load_funcs.insert(ext.id);
            }
        }
        if once_funcs.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Discover candidate `Once` globals `(DataId, state_off)` referenced by `Once` calls.
        let mut candidate_globals: FxHashSet<DataId> = FxHashSet::default();
        let mut candidate_state_keys: FxHashSet<(DataId, i64)> = FxHashSet::default();
        let mut funcs_with_candidates: FxHashSet<FuncId> = FxHashSet::default();

        for func in &module.functions {
            if func.blocks.is_empty() || once_funcs.contains_key(&func.id) {
                continue;
            }
            for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = func.insts[iid.index()];
                    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                        continue;
                    }
                    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                        continue;
                    };
                    let CallTarget::Direct(callee) = cd.target else {
                        continue;
                    };
                    if !once_funcs.contains_key(&callee) {
                        continue;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    let arg0_idx = if inst.op == Opcode::Invoke { 2 } else { 0 };
                    let Some(&arg0_raw) = ops.get(arg0_idx) else {
                        continue;
                    };
                    if let Some((did, state_off)) =
                        resolve_global_data_offset(func, ValueId::new(arg0_raw))
                        && let Some(obj) = module.data_objects.get(did.index())
                        && obj.section != DataSection::Tls
                    {
                        candidate_globals.insert(did);
                        candidate_state_keys.insert((did, state_off));
                        funcs_with_candidates.insert(func.id);
                    }
                }
            }
        }

        if candidate_globals.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Module-wide write-once & escape soundness verification on all candidate globals.
        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        let verified = verify_once_globals(
            module,
            analyses,
            &once_funcs,
            &atomic_load_funcs,
            &candidate_globals,
            &candidate_state_keys,
            ptr_bytes,
        );
        if verified.state_monotonic.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Identify defined `Once::call_once[_force]` callees proven drop-free and
        // side-effect-free on their completed (`state == K`) fast path. Un-inlined calls
        // to opaque extern or drop-bearing `call_once` callees MUST NOT be deleted because
        // Rust's `Once::call_once` must still drop the closure argument `f`.
        let mut drop_free_call_once: FxHashMap<FuncId, u128> = FxHashMap::default();
        for f in &module.functions {
            if matches!(once_funcs.get(&f.id), Some(OnceFuncKind::CallOnce))
                && let Some(k) =
                    call_once_drop_free_complete_const(f, &once_funcs, &atomic_load_funcs)
            {
                drop_free_call_once.insert(f.id, k);
            }
        }

        // Optimize each defined function that references at least one verified `Once` global.
        let mut modified_fids: Vec<FuncId> = Vec::new();
        let num_funcs = module.functions.len();
        for fi in 0..num_funcs {
            let fid = module.functions[fi].id;
            if once_funcs.contains_key(&fid) || !funcs_with_candidates.contains(&fid) {
                continue;
            }
            if module.functions[fi].blocks.is_empty() {
                continue;
            }
            let (cfg_info, dom) = {
                let func_ref = &module.functions[fi];
                let (c, d) = analyses.func_cache(fid).cfg_and_dom(func_ref);
                (c.clone(), d.clone())
            };
            let func = &mut module.functions[fi];
            if optimize_function(
                func,
                &cfg_info,
                &dom,
                &once_funcs,
                &atomic_load_funcs,
                &drop_free_call_once,
                &verified,
                ptr_bytes,
            ) {
                modified_fids.push(fid);
            }
        }

        if modified_fids.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        for fid in modified_fids {
            analyses.invalidate_function(fid, PreservedAnalyses::NONE);
        }
        Ok(PreservedAnalyses::FUNC_CACHES_MANAGED)
    }
}

/// Classifies Rust `std::sync::Once` / `std::sys::sync::once::...::Once` init symbols
/// in both Rust v0 (`_R...`) and legacy (`_ZN...`) mangling.
fn classify_once_symbol(name: &str, sig: &wz_ir::Signature) -> Option<OnceFuncKind> {
    if sig.variadic || sig.params.first() != Some(&TypeId::PTR) {
        return None;
    }
    if name.contains("3sys4sync4once")
        && (name.contains("4Once4call") || name.contains("4Once10call_inner"))
    {
        return Some(OnceFuncKind::SysOnceCall);
    }
    if sig.returns.is_empty()
        && name.contains("4sync4once")
        && (name.contains("4Once15call_once_force") || name.contains("4Once9call_once"))
    {
        return Some(OnceFuncKind::CallOnce);
    }
    None
}

/// Recognizes un-inlined `core::sync::atomic::atomic_load` helpers.
fn is_atomic_load_symbol(name: &str, sig: &wz_ir::Signature) -> bool {
    !sig.variadic
        && sig.params.first() == Some(&TypeId::PTR)
        && sig.returns.len() == 1
        && name.contains("4sync6atomic11atomic_load")
}

/// Chases `AddrOfGlobal(DataId)` through constant-offset `PtrOffset` and PTR `Bitcast`,
/// returning `(DataId, byte_offset)`.
fn resolve_global_data_offset(func: &Function, mut ptr: ValueId) -> Option<(DataId, i64)> {
    let mut off: i64 = 0;
    for _ in 0..32 {
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfGlobal => {
                if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                    return None;
                }
                let &did_raw = ops.first()?;
                return Some((DataId::new(did_raw), off));
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (bits, width) = const_int_of(func, ValueId::new(ops[1]))?;
                let step = i64::try_from(sign_extend_bits(bits, width)).ok()?;
                off = off.checked_add(step)?;
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

struct VerifiedOnceGlobals {
    /// `(DataId, state_off)` pairs proven monotonic write-once (no non-`Once` writes in module).
    state_monotonic: FxHashSet<(DataId, i64)>,
    /// Internal/private `DataId`s whose non-state payload fields are proven immutable after
    /// `Once` completion (no non-`Once` writes, no `DataReloc` references, and no escaping uses).
    payload_immutable: FxHashSet<DataId>,
    /// Map from `DataId` to all verified `state_off` offsets on that global (to exclude state
    /// fields from non-atomic payload forwarding).
    state_offsets_by_global: FxHashMap<DataId, Vec<i64>>,
}

/// Verifies module-wide write-once & non-escape soundness for all candidate `Once` globals.
fn verify_once_globals(
    module: &Module,
    analyses: &mut AnalysisCache,
    once_funcs: &FxHashMap<FuncId, OnceFuncKind>,
    atomic_load_funcs: &FxHashSet<FuncId>,
    candidate_globals: &FxHashSet<DataId>,
    candidate_state_keys: &FxHashSet<(DataId, i64)>,
    ptr_bytes: u32,
) -> VerifiedOnceGlobals {
    let mut state_bad: FxHashSet<(DataId, i64)> = FxHashSet::default();
    let mut payload_bad: FxHashSet<DataId> = FxHashSet::default();

    // Index candidate `state_off` values per `DataId`.
    let mut state_offs_by_did: FxHashMap<DataId, Vec<i64>> = FxHashMap::default();
    for &(did, soff) in candidate_state_keys {
        state_offs_by_did.entry(did).or_default().push(soff);
    }

    // 1. Linkage, TLS, and DataReloc checks:
    //    - Only `Internal | Private` globals can be proven payload-immutable across arbitrary calls
    //      (external globals could hold interior-mutable payloads mutated by other CGUs).
    //    - Any `DataReloc` pointing to `G` conservatively disqualifies payload immutability.
    for &did in candidate_globals {
        let Some(obj) = module.data_objects.get(did.index()) else {
            payload_bad.insert(did);
            if let Some(soffs) = state_offs_by_did.get(&did) {
                for &soff in soffs {
                    state_bad.insert((did, soff));
                }
            }
            continue;
        };
        if obj.section == DataSection::Tls {
            payload_bad.insert(did);
            if let Some(soffs) = state_offs_by_did.get(&did) {
                for &soff in soffs {
                    state_bad.insert((did, soff));
                }
            }
            continue;
        }
        if !matches!(obj.linkage, Linkage::Internal | Linkage::Private) {
            payload_bad.insert(did);
        }
    }
    for obj in &module.data_objects {
        for reloc in &obj.relocs {
            if let GlobalRef::Data(did) = reloc.target
                && candidate_globals.contains(&did)
            {
                payload_bad.insert(did);
            }
        }
    }

    // Lazily fetch module effects only if a candidate global is actually passed to a
    // non-`Once` direct call.
    let mut cached_effects: Option<std::sync::Arc<FxHashMap<FuncId, FnEffectSummary>>> =
        if analyses.effects_if_cached().is_some() {
            Some(analyses.effects_arc(module))
        } else {
            None
        };

    // 2. Scan every defined function in the module (excluding `Once` implementations).
    for func in &module.functions {
        if func.blocks.is_empty() || once_funcs.contains_key(&func.id) {
            continue;
        }

        // Fast-skip functions that never take the address of any candidate global.
        let mut seed_globals: Vec<(ValueId, DataId)> = Vec::new();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::AddrOfGlobal && !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                {
                    let ops = func.inst_raw_operands(&inst);
                    if let Some(&did_raw) = ops.first() {
                        let did = DataId::new(did_raw);
                        if candidate_globals.contains(&did) && inst.result.is_valid() {
                            seed_globals.push((inst.result, did));
                        }
                    }
                }
            }
        }
        if seed_globals.is_empty() {
            continue;
        }

        // Identify local stack slots used exclusively as `Once` closure-environment wrappers
        // (e.g., `store %s0, G; store %s1, %s0; call Once::call(G, ..., %s1, vtable, ...)`
        // after `Once::call_once_force` is inlined into callers).
        let once_env_slots = compute_once_env_only_slots(func, once_funcs);

        // Propagate which candidate `DataId`s flow into each SSA value.
        let val_globals = propagate_global_origins(func, &seed_globals);

        let mark_all_states_bad = |did: DataId,
                                   state_offs_by_did: &FxHashMap<DataId, Vec<i64>>,
                                   state_bad: &mut FxHashSet<(DataId, i64)>| {
            if let Some(soffs) = state_offs_by_did.get(&did) {
                for &soff in soffs {
                    state_bad.insert((did, soff));
                }
            }
        };

        let mark_overlapping_states_bad = |func: &Function,
                                           ptr: ValueId,
                                           access_sz: Option<u64>,
                                           did: DataId,
                                           state_offs_by_did: &FxHashMap<DataId, Vec<i64>>,
                                           state_bad: &mut FxHashSet<(DataId, i64)>| {
            let Some(soffs) = state_offs_by_did.get(&did) else {
                return;
            };
            if let Some((exact_did, exact_off)) = resolve_global_data_offset(func, ptr)
                && exact_did == did
                && let Some(sz) = access_sz
            {
                for &soff in soffs {
                    if ranges_overlap(exact_off, sz, soff, 8) {
                        state_bad.insert((did, soff));
                    }
                }
            } else {
                for &soff in soffs {
                    state_bad.insert((did, soff));
                }
            }
        };

        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    // Non-mutating, non-escaping operations on global pointers.
                    Opcode::AddrOfGlobal
                    | Opcode::PtrOffset
                    | Opcode::Phi
                    | Opcode::Select
                    | Opcode::Load
                    | Opcode::AtomicLoad
                    | Opcode::VecMaskedLoad
                    | Opcode::ICmp
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd => {}
                    Opcode::Bitcast => {
                        if func.value_type(inst.result) != Some(TypeId::PTR)
                            && let Some(&src_raw) = ops.first()
                            && let Some(dids) = val_globals.get(&ValueId::new(src_raw))
                        {
                            for &did in dids {
                                payload_bad.insert(did);
                                mark_all_states_bad(did, &state_offs_by_did, &mut state_bad);
                            }
                        }
                    }
                    Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                        if let Some(&dst_raw) = ops.first() {
                            let dst = ValueId::new(dst_raw);
                            if let Some(dids) = val_globals.get(&dst) {
                                let sz = ops
                                    .get(1)
                                    .and_then(|&v| func.value_type(ValueId::new(v)))
                                    .and_then(|t| t.byte_size(ptr_bytes))
                                    .map(u64::from);
                                for &did in dids {
                                    payload_bad.insert(did);
                                    mark_overlapping_states_bad(
                                        func,
                                        dst,
                                        sz,
                                        did,
                                        &state_offs_by_did,
                                        &mut state_bad,
                                    );
                                }
                            }
                        }
                        if let Some(&val_raw) = ops.get(1) {
                            let val = ValueId::new(val_raw);
                            if let Some(dids) = val_globals.get(&val) {
                                // Storing `G` into a local `once-closure-env-only` stack slot
                                // (for `Once::call_once_force`'s inlined slow path) does NOT
                                // escape `G` outside `Once` — ONLY if that slot exclusively
                                // feeds `Once` calls targeting the exact same global `G` (or
                                // is never read/escaped at all).
                                let dst_slot_target = if inst.op == Opcode::Store {
                                    ops.first()
                                        .and_then(|&d| ptr_exact_slot(func, ValueId::new(d)))
                                        .and_then(|s| once_env_slots.get(s.index()).copied())
                                } else {
                                    None
                                };
                                for &did in dids {
                                    let into_same_global_once_env = matches!(
                                        dst_slot_target,
                                        Some(SlotOnceTarget::Unused)
                                    ) || matches!(
                                        dst_slot_target,
                                        Some(SlotOnceTarget::Only(target_did)) if target_did == did
                                    );
                                    if !into_same_global_once_env {
                                        payload_bad.insert(did);
                                        mark_all_states_bad(
                                            did,
                                            &state_offs_by_did,
                                            &mut state_bad,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    Opcode::AtomicCmpXchg => {
                        if let Some(&dst_raw) = ops.first() {
                            let dst = ValueId::new(dst_raw);
                            if let Some(dids) = val_globals.get(&dst) {
                                let sz = ops
                                    .get(1)
                                    .and_then(|&v| func.value_type(ValueId::new(v)))
                                    .and_then(|t| t.byte_size(ptr_bytes))
                                    .map(u64::from);
                                for &did in dids {
                                    payload_bad.insert(did);
                                    mark_overlapping_states_bad(
                                        func,
                                        dst,
                                        sz,
                                        did,
                                        &state_offs_by_did,
                                        &mut state_bad,
                                    );
                                }
                            }
                        }
                        for &val_raw in ops.iter().skip(1).take(2) {
                            if let Some(dids) = val_globals.get(&ValueId::new(val_raw)) {
                                for &did in dids {
                                    payload_bad.insert(did);
                                    mark_all_states_bad(did, &state_offs_by_did, &mut state_bad);
                                }
                            }
                        }
                    }
                    Opcode::VecMaskedStore => {
                        if let Some(&dst_raw) = ops.first()
                            && let Some(dids) = val_globals.get(&ValueId::new(dst_raw))
                        {
                            for &did in dids {
                                payload_bad.insert(did);
                                mark_all_states_bad(did, &state_offs_by_did, &mut state_bad);
                            }
                        }
                        if let Some(&val_raw) = ops.get(2)
                            && let Some(dids) = val_globals.get(&ValueId::new(val_raw))
                        {
                            for &did in dids {
                                payload_bad.insert(did);
                                mark_all_states_bad(did, &state_offs_by_did, &mut state_bad);
                            }
                        }
                    }
                    Opcode::Memcpy | Opcode::Memmove => {
                        if let Some(&dst_raw) = ops.first() {
                            let dst = ValueId::new(dst_raw);
                            if let Some(dids) = val_globals.get(&dst) {
                                let len = ops
                                    .get(2)
                                    .and_then(|&l| const_int_of(func, ValueId::new(l)))
                                    .and_then(|(c, _)| u64::try_from(c).ok());
                                for &did in dids {
                                    payload_bad.insert(did);
                                    mark_overlapping_states_bad(
                                        func,
                                        dst,
                                        len,
                                        did,
                                        &state_offs_by_did,
                                        &mut state_bad,
                                    );
                                }
                            }
                        }
                    }
                    Opcode::Memset => {
                        if let Some(&dst_raw) = ops.first() {
                            let dst = ValueId::new(dst_raw);
                            if let Some(dids) = val_globals.get(&dst) {
                                let len = ops
                                    .get(2)
                                    .and_then(|&l| const_int_of(func, ValueId::new(l)))
                                    .and_then(|(c, _)| u64::try_from(c).ok());
                                for &did in dids {
                                    payload_bad.insert(did);
                                    mark_overlapping_states_bad(
                                        func,
                                        dst,
                                        len,
                                        did,
                                        &state_offs_by_did,
                                        &mut state_bad,
                                    );
                                }
                            }
                        }
                    }
                    Opcode::Call | Opcode::Invoke | Opcode::TailCall | Opcode::IndirectCall => {
                        let args_start = if inst.op == Opcode::Invoke { 2 } else { 0 };
                        let direct_callee = func
                            .aux_calls
                            .get(inst.aux as usize)
                            .and_then(|cd| match cd.target {
                                CallTarget::Direct(c) => Some(c),
                                _ => None,
                            });
                        if let Some(callee) = direct_callee {
                            if atomic_load_funcs.contains(&callee) {
                                continue;
                            }
                            if once_funcs.contains_key(&callee) {
                                // `arg0` identifies the target `Once` global. Any argument
                                // carrying a *different* global `did != target_did` (e.g.
                                // `Once::call_once(&H, &G)`) escapes `G` into `H`'s closure!
                                let once_target_did = ops
                                    .get(args_start)
                                    .and_then(|&r| {
                                        resolve_global_data_offset(func, ValueId::new(r))
                                    })
                                    .map(|(d, _)| d);
                                for &arg_raw in ops.iter().skip(args_start) {
                                    let av = ValueId::new(arg_raw);
                                    let Some(dids) = val_globals.get(&av) else {
                                        continue;
                                    };
                                    for &did in dids {
                                        if once_target_did != Some(did) {
                                            payload_bad.insert(did);
                                            mark_all_states_bad(
                                                did,
                                                &state_offs_by_did,
                                                &mut state_bad,
                                            );
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                        for (arg_idx, &arg_raw) in ops.iter().skip(args_start).enumerate() {
                            let av = ValueId::new(arg_raw);
                            let Some(dids) = val_globals.get(&av) else {
                                continue;
                            };
                            let (readonly_nocap, param_w_end) = if let Some(callee) = direct_callee
                            {
                                let eff = cached_effects
                                    .get_or_insert_with(|| analyses.effects_arc(module));
                                match eff.get(&callee) {
                                    Some(s) => (
                                        s.readonly
                                            && s.nocapture_params.get(arg_idx) == Some(&true),
                                        s.param_write_end.get(arg_idx).copied().flatten(),
                                    ),
                                    None => (false, None),
                                }
                            } else {
                                (false, None)
                            };
                            if readonly_nocap {
                                continue;
                            }
                            for &did in dids {
                                payload_bad.insert(did);
                                // Passing a pointer at `exact_off` to a non-readonly callee:
                                // - If `param_write_end == Some(w_end)`, the callee is `nocapture`
                                //   and only writes `[exact_off, exact_off + w_end)`, so `soff`
                                //   is affected iff that range overlaps `[soff, soff + 8)`.
                                // - Otherwise (`param_write_end == None`), forward writes from
                                //   `exact_off` can reach any byte `>= exact_off`, so ANY
                                //   `exact_off < soff + 8` (including `exact_off < soff` when
                                //   `Once` sits at a non-zero offset!) must mark `state_bad`.
                                if let Some((exact_did, exact_off)) =
                                    resolve_global_data_offset(func, av)
                                    && exact_did == did
                                    && let Some(soffs) = state_offs_by_did.get(&did)
                                {
                                    for &soff in soffs {
                                        let may_overwrite_state = match param_w_end {
                                            Some(w_end) => {
                                                ranges_overlap(exact_off, w_end, soff, 8)
                                            }
                                            None => i128::from(exact_off) < i128::from(soff) + 8,
                                        };
                                        if may_overwrite_state {
                                            state_bad.insert((did, soff));
                                        }
                                    }
                                } else {
                                    mark_all_states_bad(did, &state_offs_by_did, &mut state_bad);
                                }
                            }
                        }
                    }
                    Opcode::InlineAsm => {
                        if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                            for op in &asm.operands {
                                let v = match *op {
                                    AsmOperandKind::In { value, .. }
                                    | AsmOperandKind::InOut {
                                        in_value: value, ..
                                    }
                                    | AsmOperandKind::InLateOut {
                                        in_value: value, ..
                                    } => value,
                                    _ => continue,
                                };
                                if let Some(dids) = val_globals.get(&v) {
                                    for &did in dids {
                                        payload_bad.insert(did);
                                        mark_all_states_bad(
                                            did,
                                            &state_offs_by_did,
                                            &mut state_bad,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    // Return, PtrToInt, Resume, etc.: conservatively mark escaped.
                    _ => {
                        for_each_inst_value_use(func, &inst, |v| {
                            if let Some(dids) = val_globals.get(&v) {
                                for &did in dids {
                                    payload_bad.insert(did);
                                    mark_all_states_bad(did, &state_offs_by_did, &mut state_bad);
                                }
                            }
                        });
                    }
                }
            }
        }
    }

    let state_monotonic: FxHashSet<(DataId, i64)> = candidate_state_keys
        .iter()
        .copied()
        .filter(|k| !state_bad.contains(k))
        .collect();
    let payload_immutable: FxHashSet<DataId> = candidate_globals
        .iter()
        .copied()
        .filter(|did| !payload_bad.contains(did))
        .collect();
    let mut state_offsets_by_global: FxHashMap<DataId, Vec<i64>> = FxHashMap::default();
    for &(did, soff) in &state_monotonic {
        state_offsets_by_global.entry(did).or_default().push(soff);
    }

    VerifiedOnceGlobals {
        state_monotonic,
        payload_immutable,
        state_offsets_by_global,
    }
}

#[inline]
fn ranges_overlap(off1: i64, sz1: u64, off2: i64, sz2: u64) -> bool {
    if sz1 == 0 || sz2 == 0 {
        return false;
    }
    let a0 = i128::from(off1);
    let a1 = a0 + i128::from(sz1);
    let b0 = i128::from(off2);
    let b1 = b0 + i128::from(sz2);
    a0 < b1 && b0 < a1
}

/// Returns `Some(slot)` iff `ptr` resolves directly to `AddrOfSlot(slot)` (through optional
/// PTR `Bitcast` / zero `PtrOffset`).
fn ptr_exact_slot(func: &Function, mut ptr: ValueId) -> Option<SlotId> {
    for _ in 0..16 {
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot => return ops.first().map(|&s| SlotId::new(s)),
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (c, _) = const_int_of(func, ValueId::new(ops[1]))?;
                if c != 0 {
                    return None;
                }
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Lattice describing which `Once` target global(s) a local stack slot can flow into.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SlotOnceTarget {
    /// Never loaded, escaped, or passed to any call.
    Unused,
    /// Only ever flows into `Once` calls whose `arg0` resolves to this exact `DataId`.
    Only(DataId),
    /// Escapes outside `Once`, flows to a `Once` call with unknown target, or flows to
    /// `Once` calls targeting two distinct `DataId`s.
    Invalid,
}

impl SlotOnceTarget {
    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unused, x) | (x, Self::Unused) => x,
            (Self::Only(a), Self::Only(b)) if a == b => Self::Only(a),
            _ => Self::Invalid,
        }
    }
}

/// Computes per-slot `Once` target provenance for local stack slots in `func`: a slot is
/// `SlotOnceTarget::Only(G)` iff its address is ONLY ever stored to, passed to recognized
/// `Once` calls targeting `G`, or stored into another slot with target `<= Only(G)`.
fn compute_once_env_only_slots(
    func: &Function,
    once_funcs: &FxHashMap<FuncId, OnceFuncKind>,
) -> Vec<SlotOnceTarget> {
    let n_slots = func.slots.len();
    if n_slots == 0 {
        return Vec::new();
    }

    // Track exact slot provenance per SSA value (`AddrOfSlot`, `PtrOffset`, PTR `Bitcast`,
    // `Select`, `Phi`).
    let mut val_slots: FxHashMap<ValueId, Vec<SlotId>> = FxHashMap::default();
    let mut prop_insts: Vec<InstId> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() {
                continue;
            }
            match inst.op {
                Opcode::AddrOfSlot => {
                    if let Some(&s) = func.inst_raw_operands(&inst).first() {
                        val_slots.insert(inst.result, vec![SlotId::new(s)]);
                    }
                }
                Opcode::PtrOffset => prop_insts.push(iid),
                Opcode::Bitcast | Opcode::Select | Opcode::Phi
                    if func.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    prop_insts.push(iid);
                }
                _ => {}
            }
        }
    }
    if val_slots.is_empty() {
        return vec![SlotOnceTarget::Unused; n_slots];
    }
    let mut changed = !prop_insts.is_empty();
    while changed {
        changed = false;
        for &iid in &prop_insts {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            let mut srcs: Vec<ValueId> = Vec::new();
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if let Some(&r) = ops.first() {
                        srcs.push(ValueId::new(r));
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    srcs.push(ValueId::new(ops[1]));
                    srcs.push(ValueId::new(ops[2]));
                }
                Opcode::Phi => {
                    func.for_each_phi_incoming(&inst, |_, v| srcs.push(v));
                }
                _ => {}
            }
            let mut add: Vec<SlotId> = Vec::new();
            for s in srcs {
                if let Some(ss) = val_slots.get(&s) {
                    add.extend_from_slice(ss);
                }
            }
            if !add.is_empty() {
                let entry = val_slots.entry(inst.result).or_default();
                for s in add {
                    if !entry.contains(&s) {
                        entry.push(s);
                        changed = true;
                    }
                }
            }
        }
    }

    // Fixed-point: start every slot at `Unused`; any use outside
    // `{Store dst, Store val into another slot, Once call arg targeting G, LifetimeStart/End}`
    // marks the slot `Invalid`, while passing to a `Once` call joins `Only(G)` (or `Invalid`
    // if `arg0` does not resolve to a specific global `DataId`).
    let mut target = vec![SlotOnceTarget::Unused; n_slots];
    let mut store_edges: Vec<(SlotId, SlotId)> = Vec::new(); // (src_slot stored into dst_slot)
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Select
                | Opcode::Phi
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {}
                Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) => {}
                Opcode::Store => {
                    if let Some(&val_raw) = ops.get(1)
                        && let Some(src_slots) = val_slots.get(&ValueId::new(val_raw))
                    {
                        if let Some(&dst_raw) = ops.first()
                            && let Some(dst_s) = ptr_exact_slot(func, ValueId::new(dst_raw))
                        {
                            for &src_s in src_slots {
                                store_edges.push((src_s, dst_s));
                            }
                        } else {
                            for &src_s in src_slots {
                                target[src_s.index()] = SlotOnceTarget::Invalid;
                            }
                        }
                    }
                }
                Opcode::Call | Opcode::Invoke => {
                    let is_once_call = func
                        .aux_calls
                        .get(inst.aux as usize)
                        .and_then(|cd| match cd.target {
                            CallTarget::Direct(c) => once_funcs.get(&c),
                            _ => None,
                        })
                        .is_some();
                    if is_once_call {
                        let arg0_idx = if inst.op == Opcode::Invoke { 2 } else { 0 };
                        let call_target = ops
                            .get(arg0_idx)
                            .and_then(|&r| resolve_global_data_offset(func, ValueId::new(r)))
                            .map_or(SlotOnceTarget::Invalid, |(did, _)| {
                                SlotOnceTarget::Only(did)
                            });
                        for_each_inst_value_use(func, &inst, |v| {
                            if let Some(ss) = val_slots.get(&v) {
                                for &s in ss {
                                    target[s.index()] = target[s.index()].join(call_target);
                                }
                            }
                        });
                    } else {
                        for_each_inst_value_use(func, &inst, |v| {
                            if let Some(ss) = val_slots.get(&v) {
                                for &s in ss {
                                    target[s.index()] = SlotOnceTarget::Invalid;
                                }
                            }
                        });
                    }
                }
                _ => {
                    for_each_inst_value_use(func, &inst, |v| {
                        if let Some(ss) = val_slots.get(&v) {
                            for &s in ss {
                                target[s.index()] = SlotOnceTarget::Invalid;
                            }
                        }
                    });
                }
            }
        }
    }
    let mut edge_changed = true;
    while edge_changed {
        edge_changed = false;
        for &(src_s, dst_s) in &store_edges {
            let merged = target[src_s.index()].join(target[dst_s.index()]);
            if merged != target[src_s.index()] {
                target[src_s.index()] = merged;
                edge_changed = true;
            }
        }
    }
    target
}

/// Chases `ptr` through constant-offset `PtrOffset` and PTR `Bitcast`, returning the byte
/// offset relative to `target_param` if `ptr` is directly derived from `target_param`.
fn resolve_param_offset(func: &Function, mut ptr: ValueId, target_param: ValueId) -> Option<i64> {
    let mut off: i64 = 0;
    for _ in 0..16 {
        if ptr == target_param {
            return Some(off);
        }
        let meta = func.value_meta(ptr)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (bits, width) = const_int_of(func, ValueId::new(ops[1]))?;
                let step = i64::try_from(sign_extend_bits(bits, width)).ok()?;
                off = off.checked_add(step)?;
                ptr = ValueId::new(ops[0]);
            }
            Opcode::Bitcast if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff `ptr` traces directly to a local stack slot (`AddrOfSlot`) through
/// `PtrOffset` and PTR `Bitcast`.
fn is_local_slot_ptr(func: &Function, mut ptr: ValueId) -> bool {
    for _ in 0..16 {
        let Some(meta) = func.value_meta(ptr) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot => return true,
            Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                let src = ValueId::new(ops[0]);
                if func.value_type(src) == Some(TypeId::PTR) {
                    ptr = src;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    false
}

/// Returns `true` iff `inst` has zero caller-visible side effects (no calls, no destructors,
/// no traps/unwinds, no non-local memory writes or reads, no volatile/atomic ops).
fn is_fast_path_safe_inst(func: &Function, inst: &wz_ir::Inst) -> bool {
    if inst.flags.contains(InstFlags::VOLATILE) {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::Phi
        | Opcode::ExtractResult
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::PtrOffset
        | Opcode::Bitcast
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::ICmp
        | Opcode::Select
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Neg
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd => true,
        Opcode::Load | Opcode::Store => ops
            .first()
            .is_some_and(|&p| is_local_slot_ptr(func, ValueId::new(p))),
        _ => false,
    }
}

/// Checks whether a defined `Once::call_once[_force]` callee is proven completely drop-free
/// and side-effect-free on its completed (`state == complete_const`) fast path.
///
/// Returns `Some(complete_const)` iff:
/// 1. `func` has void return and `param0: ptr` (`&Once`).
/// 2. Entry block `bb0` performs a non-volatile `Acquire` `AtomicLoad` (or non-`SeqCst`
///    `atomic_load` helper call) on `param0 + 0`, compares against `complete_const`, and
///    branches to `(fast_bb, cold_bb)`.
/// 3. `cold_bb` (walking a short linear chain) invokes a recognized `Once` slow path on
///    `param0 + 0`, proving `fast_bb` is indeed the completed branch.
/// 4. Every instruction on `bb0 -> fast_bb -> ... -> Return` (other than the single `Acquire`
///    state load on `param0 + 0`) satisfies `is_fast_path_safe_inst` (zero calls/destructors,
///    zero non-local memory accesses, zero traps/unwinds).
fn call_once_drop_free_complete_const(
    func: &Function,
    once_funcs: &FxHashMap<FuncId, OnceFuncKind>,
    atomic_load_funcs: &FxHashSet<FuncId>,
) -> Option<u128> {
    if func.blocks.is_empty() || !func.sig.returns.is_empty() || func.params.is_empty() {
        return None;
    }
    let param0 = func.params[0];
    if func.value_type(param0) != Some(TypeId::PTR) {
        return None;
    }

    let bb0 = BlockId::new(0);
    let term_iid = func.blocks[0].last_inst;
    if term_iid.is_invalid() {
        return None;
    }
    let term = func.insts[term_iid.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let cond_val = ValueId::new(tops[0]);
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    if t_bb == f_bb {
        return None;
    }

    let cond_meta = func.value_meta(cond_val)?;
    if cond_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let icmp_iid = InstId::new(cond_meta.def);
    if func.inst_links[icmp_iid.index()].block != bb0 {
        return None;
    }
    let icmp_inst = *func.insts.get(icmp_iid.index())?;
    if icmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(icmp_inst.aux)?;
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let iops = func.inst_raw_operands(&icmp_inst);
    if iops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(iops[0]);
    let rhs = ValueId::new(iops[1]);
    let (mut cur_val, complete_const) = if let Some(k) = const_int_or_null(func, rhs) {
        (lhs, k)
    } else if let Some(k) = const_int_or_null(func, lhs) {
        (rhs, k)
    } else {
        return None;
    };

    for _ in 0..3 {
        let m = func.value_meta(cur_val)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let iid = InstId::new(m.def);
        let inst = *func.insts.get(iid.index())?;
        if matches!(
            inst.op,
            Opcode::PtrToInt | Opcode::Bitcast | Opcode::ZExt | Opcode::Trunc
        ) {
            let cops = func.inst_raw_operands(&inst);
            cur_val = ValueId::new(*cops.first()?);
        } else {
            break;
        }
    }

    let load_meta = func.value_meta(cur_val)?;
    if load_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let load_iid = InstId::new(load_meta.def);
    if func.inst_links[load_iid.index()].block != bb0 {
        return None;
    }
    let load_inst = *func.insts.get(load_iid.index())?;
    let lops = func.inst_raw_operands(&load_inst);
    let ptr_val = match load_inst.op {
        Opcode::AtomicLoad => {
            if load_inst.flags.contains(InstFlags::VOLATILE) || lops.is_empty() {
                return None;
            }
            let order = AtomicOrder::from_u8(load_inst.aux as u8)?;
            if order != AtomicOrder::Acquire {
                return None;
            }
            ValueId::new(lops[0])
        }
        Opcode::Call => {
            let cd = func.aux_calls.get(load_inst.aux as usize)?;
            let CallTarget::Direct(callee) = cd.target else {
                return None;
            };
            if !atomic_load_funcs.contains(&callee) || lops.is_empty() {
                return None;
            }
            let is_seqcst = lops
                .get(1)
                .and_then(|&w| const_int_of(func, ValueId::new(w)))
                .is_none_or(|(c, _)| c == 5);
            if is_seqcst {
                return None;
            }
            ValueId::new(lops[0])
        }
        _ => return None,
    };

    if resolve_param_offset(func, ptr_val, param0) != Some(0) {
        return None;
    }

    // Verify all other instructions in `bb0` are strictly fast-path-safe.
    for iid in func.block_insts(bb0) {
        if iid == load_iid || iid == term_iid {
            continue;
        }
        if !is_fast_path_safe_inst(func, &func.insts[iid.index()]) {
            return None;
        }
    }

    let (fast_bb, cold_bb) = match pred {
        ICmpPred::Eq => (t_bb, f_bb),
        ICmpPred::Ne => (f_bb, t_bb),
        _ => return None,
    };

    // Verify the completed fast path (`fast_bb -> ... -> Return`) has zero side effects/drops.
    let mut cur = fast_bb;
    let mut visited_fast: FxHashSet<BlockId> = FxHashSet::default();
    let mut fast_returns = false;
    for _ in 0..8 {
        if !visited_fast.insert(cur) {
            return None;
        }
        let last = func.blocks[cur.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        for iid in func.block_insts(cur) {
            if iid == last {
                continue;
            }
            if !is_fast_path_safe_inst(func, &func.insts[iid.index()]) {
                return None;
            }
        }
        let last_inst = func.insts[last.index()];
        match last_inst.op {
            Opcode::Return => {
                fast_returns = true;
                break;
            }
            Opcode::Jump => {
                let Some(&next) = func.inst_raw_operands(&last_inst).first() else {
                    return None;
                };
                cur = BlockId::new(next);
            }
            _ => return None,
        }
    }
    if !fast_returns {
        return None;
    }

    // Verify `cold_bb` actually invokes the `Once` slow path on `param0 + 0`.
    let mut cur_cold = cold_bb;
    let mut visited_cold: FxHashSet<BlockId> = FxHashSet::default();
    let mut saw_once_slow_call = false;
    for _ in 0..8 {
        if !visited_cold.insert(cur_cold) {
            return None;
        }
        let mut invoke_normal: Option<BlockId> = None;
        for iid in func.block_insts(cur_cold) {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                let ops = func.inst_raw_operands(&inst);
                if inst.op == Opcode::Invoke && !ops.is_empty() {
                    invoke_normal = Some(BlockId::new(ops[0]));
                }
                if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                    && let CallTarget::Direct(callee) = cd.target
                    && callee != func.id
                    && once_funcs.contains_key(&callee)
                {
                    let arg0_idx = if inst.op == Opcode::Invoke { 2 } else { 0 };
                    if let Some(&arg0_raw) = ops.get(arg0_idx)
                        && resolve_param_offset(func, ValueId::new(arg0_raw), param0) == Some(0)
                    {
                        saw_once_slow_call = true;
                        break;
                    }
                }
            }
        }
        if saw_once_slow_call {
            break;
        }
        let last = func.blocks[cur_cold.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        let last_inst = func.insts[last.index()];
        let next_opt = match last_inst.op {
            Opcode::Jump => func
                .inst_raw_operands(&last_inst)
                .first()
                .map(|&b| BlockId::new(b)),
            Opcode::Invoke => invoke_normal,
            _ => None,
        };
        let Some(next_bb) = next_opt else {
            break;
        };
        cur_cold = next_bb;
    }

    saw_once_slow_call.then_some(complete_const)
}

/// Propagates candidate `DataId` provenance across pointer derivations (`PtrOffset`, PTR
/// `Bitcast`, PTR `Select`, PTR `Phi`).
fn propagate_global_origins(
    func: &Function,
    seeds: &[(ValueId, DataId)],
) -> FxHashMap<ValueId, Vec<DataId>> {
    let mut map: FxHashMap<ValueId, Vec<DataId>> = FxHashMap::default();
    for &(v, did) in seeds {
        let entry = map.entry(v).or_default();
        if !entry.contains(&did) {
            entry.push(did);
        }
    }
    let mut prop_insts: Vec<InstId> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() {
                continue;
            }
            match inst.op {
                Opcode::PtrOffset => prop_insts.push(iid),
                Opcode::Bitcast | Opcode::Select | Opcode::Phi
                    if func.value_type(inst.result) == Some(TypeId::PTR) =>
                {
                    prop_insts.push(iid);
                }
                _ => {}
            }
        }
    }
    let mut changed = !prop_insts.is_empty();
    while changed {
        changed = false;
        for &iid in &prop_insts {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            let mut srcs: Vec<ValueId> = Vec::new();
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast => {
                    if let Some(&r) = ops.first() {
                        srcs.push(ValueId::new(r));
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    srcs.push(ValueId::new(ops[1]));
                    srcs.push(ValueId::new(ops[2]));
                }
                Opcode::Phi => {
                    func.for_each_phi_incoming(&inst, |_, v| srcs.push(v));
                }
                _ => {}
            }
            let mut add: Vec<DataId> = Vec::new();
            for s in srcs {
                if let Some(dids) = map.get(&s) {
                    add.extend_from_slice(dids);
                }
            }
            if !add.is_empty() {
                let entry = map.entry(inst.result).or_default();
                for d in add {
                    if !entry.contains(&d) {
                        entry.push(d);
                        changed = true;
                    }
                }
            }
        }
    }
    map
}

/// Recognized inlined `Once` fast-path/slow-path diamond terminating `bb_check`.
struct OnceDiamond {
    data_id: DataId,
    state_off: i64,
    complete_const: u128,
    fast_bb: BlockId,
    cold_bb: BlockId,
    merge_bb: Option<BlockId>,
    icmp_iid: InstId,
    cast_iids: Vec<InstId>,
    load_iid: InstId,
    /// Only delete the `AtomicLoad` / `atomic_load` helper when ordering is NOT `SeqCst`
    /// (preserving global `SeqCst` total-order visibility).
    load_can_delete: bool,
}

/// Matches an inlined `Once` completion check diamond at the terminator of `bb_check`:
/// ```text
///   %s = atomic_load(Acquire/SeqCst, G + state_off)  // or call @core::sync::atomic::atomic_load
///   %c = icmp.eq (maybe_cast(%s)), K                 // or icmp.ne with swapped targets
///   br %c, fast_bb, cold_bb
/// ```
/// where `cold_bb` is a single-entry slow path that calls `Once::call(G + state_off, ...)` and
/// merges with `fast_bb` at `merge_bb` (or returns/unwinds).
fn match_once_diamond(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    bb_check: BlockId,
    once_funcs: &FxHashMap<FuncId, OnceFuncKind>,
    atomic_load_funcs: &FxHashSet<FuncId>,
    verified: &VerifiedOnceGlobals,
) -> Option<OnceDiamond> {
    let term_iid = func.blocks[bb_check.index()].last_inst;
    if term_iid.is_invalid() {
        return None;
    }
    let term = func.insts[term_iid.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let cond_val = ValueId::new(tops[0]);
    let t_bb = BlockId::new(tops[1]);
    let f_bb = BlockId::new(tops[2]);
    if t_bb == f_bb {
        return None;
    }

    // 1. Inspect `cond_val`: must be `ICmp(Eq | Ne, val, const_k)`.
    let cond_meta = func.value_meta(cond_val)?;
    if cond_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let icmp_iid = InstId::new(cond_meta.def);
    let icmp_inst = *func.insts.get(icmp_iid.index())?;
    if icmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(icmp_inst.aux)?;
    if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let iops = func.inst_raw_operands(&icmp_inst);
    if iops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(iops[0]);
    let rhs = ValueId::new(iops[1]);
    let (mut cur_val, complete_const) = if let Some(k) = const_int_or_null(func, rhs) {
        (lhs, k)
    } else if let Some(k) = const_int_or_null(func, lhs) {
        (rhs, k)
    } else {
        return None;
    };

    // 2. Unwrap optional `PtrToInt` / `Bitcast` / `ZExt` / `Trunc` casts to find the atomic load.
    let mut cast_iids: Vec<InstId> = Vec::new();
    for _ in 0..3 {
        let m = func.value_meta(cur_val)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let iid = InstId::new(m.def);
        let inst = *func.insts.get(iid.index())?;
        if matches!(
            inst.op,
            Opcode::PtrToInt | Opcode::Bitcast | Opcode::ZExt | Opcode::Trunc
        ) {
            let cops = func.inst_raw_operands(&inst);
            cur_val = ValueId::new(*cops.first()?);
            cast_iids.push(iid);
        } else {
            break;
        }
    }

    let load_meta = func.value_meta(cur_val)?;
    if load_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let load_iid = InstId::new(load_meta.def);
    let load_inst = *func.insts.get(load_iid.index())?;
    let lops = func.inst_raw_operands(&load_inst);
    let (ptr_val, load_can_delete) = match load_inst.op {
        Opcode::AtomicLoad => {
            if load_inst.flags.contains(InstFlags::VOLATILE) || lops.is_empty() {
                return None;
            }
            let order = AtomicOrder::from_u8(load_inst.aux as u8)?;
            if !matches!(order, AtomicOrder::Acquire | AtomicOrder::SeqCst) {
                return None;
            }
            (ValueId::new(lops[0]), order == AtomicOrder::Acquire)
        }
        Opcode::Call => {
            let cd = func.aux_calls.get(load_inst.aux as usize)?;
            let CallTarget::Direct(callee) = cd.target else {
                return None;
            };
            if !atomic_load_funcs.contains(&callee) || lops.is_empty() {
                return None;
            }
            // In Rust stdlib, `atomic_load(ptr, ordering)` takes ordering as arg 1 (0=Relaxed,
            // 2=Acquire, 5=SeqCst in `core::sync::atomic::Ordering` or platform enum; keep
            // safe by deleting only if arg 1 is a known non-SeqCst constant or simply Acquire).
            // Actually `core::sync::atomic::atomic_load` is only invoked from `Once` with Acquire.
            let is_seqcst = lops
                .get(1)
                .and_then(|&w| const_int_of(func, ValueId::new(w)))
                .is_none_or(|(c, _)| c == 5);
            (ValueId::new(lops[0]), !is_seqcst)
        }
        _ => return None,
    };

    let (data_id, state_off) = resolve_global_data_offset(func, ptr_val)?;
    if !verified.state_monotonic.contains(&(data_id, state_off)) {
        return None;
    }

    // 3. Identify `fast_bb` (`state == complete_const`) and `cold_bb` (`state != complete_const`).
    let (fast_bb, cold_bb) = match pred {
        ICmpPred::Eq => (t_bb, f_bb),
        ICmpPred::Ne => (f_bb, t_bb),
        _ => return None,
    };

    // Require `cold_bb` to be a single-entry block strictly dominated by `bb_check` with no Phis.
    if !dom.strictly_dominates(bb_check, cold_bb) {
        return None;
    }
    let cold_preds = cfg.preds(cold_bb);
    if cold_preds.len() != 1 || cold_preds[0] != bb_check {
        return None;
    }
    if func
        .block_insts(cold_bb)
        .next()
        .is_some_and(|first| func.insts[first.index()].op == Opcode::Phi)
    {
        return None;
    }

    // Determine optional trampoline merge target when `fast_bb` is a single-pred jump wrapper.
    let fast_jump_target = if cfg.preds(fast_bb) == [bb_check] {
        let flast = func.blocks[fast_bb.index()].last_inst;
        if flast.is_valid() && func.insts[flast.index()].op == Opcode::Jump {
            func.inst_raw_operands(&func.insts[flast.index()])
                .first()
                .map(|&b| BlockId::new(b))
        } else {
            None
        }
    } else {
        None
    };

    // 4. Walk the linear cold chain from `cold_bb`, verifying a `Once` call on `(data_id, state_off)`
    //    and locating the merge block (if any).
    let mut cur = cold_bb;
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut saw_once_call = false;
    let mut cold_exit_bb: Option<BlockId> = None;
    let mut candidate_merge: Option<BlockId> = None;

    for _ in 0..8 {
        if !visited.insert(cur) {
            return None;
        }
        let mut invoke_normal: Option<BlockId> = None;
        for iid in func.block_insts(cur) {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                let ops = func.inst_raw_operands(&inst);
                if inst.op == Opcode::Invoke && !ops.is_empty() {
                    invoke_normal = Some(BlockId::new(ops[0]));
                }
                if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                    && let CallTarget::Direct(callee) = cd.target
                    && once_funcs.contains_key(&callee)
                {
                    let arg0_idx = if inst.op == Opcode::Invoke { 2 } else { 0 };
                    if let Some(&arg0_raw) = ops.get(arg0_idx)
                        && resolve_global_data_offset(func, ValueId::new(arg0_raw))
                            == Some((data_id, state_off))
                    {
                        saw_once_call = true;
                    }
                }
            }
        }

        let last = func.blocks[cur.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        let last_inst = func.insts[last.index()];
        let next_opt = match last_inst.op {
            Opcode::Jump => func
                .inst_raw_operands(&last_inst)
                .first()
                .map(|&b| BlockId::new(b)),
            Opcode::Invoke => invoke_normal,
            Opcode::Return | Opcode::Unreachable | Opcode::Trap => {
                // Tail-position cold path that returns/traps without merging back.
                break;
            }
            _ => return None,
        };
        let Some(next_bb) = next_opt else {
            return None;
        };

        if next_bb == fast_bb || fast_jump_target == Some(next_bb) {
            cold_exit_bb = Some(cur);
            candidate_merge = Some(next_bb);
            break;
        }
        if cfg.preds(next_bb) == [cur] && dom.strictly_dominates(cold_bb, next_bb) {
            cur = next_bb;
        } else {
            return None;
        }
    }

    if !saw_once_call {
        return None;
    }

    // 5. Verify `merge_bb` is strictly dominated by `bb_check` and every predecessor of
    //    `merge_bb` comes from either the fast path, `cold_exit_bb`, or a loop backedge
    //    dominated by `merge_bb`.
    let merge_bb = if let (Some(mbb), Some(cexit)) = (candidate_merge, cold_exit_bb) {
        let fast_pred = if mbb == fast_bb { bb_check } else { fast_bb };
        let preds_ok = dom.strictly_dominates(bb_check, mbb)
            && cfg
                .preds(mbb)
                .iter()
                .all(|&p| p == fast_pred || p == cexit || dom.dominates(mbb, p));
        if preds_ok { Some(mbb) } else { None }
    } else {
        None
    };

    Some(OnceDiamond {
        data_id,
        state_off,
        complete_const,
        fast_bb,
        cold_bb,
        merge_bb,
        icmp_iid,
        cast_iids,
        load_iid,
        load_can_delete,
    })
}

fn const_int_or_null(func: &Function, v: ValueId) -> Option<u128> {
    if let Some((bits, _)) = const_int_of(func, v) {
        return Some(bits);
    }
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op == Opcode::ConstZero {
        Some(0)
    } else {
        None
    }
}

struct FoldedDiamond {
    check_bb: BlockId,
    fast_bb: BlockId,
    cold_bb: BlockId,
    icmp_iid: InstId,
    cast_iids: Vec<InstId>,
    load_iid: InstId,
    load_can_delete: bool,
}

/// Exact program point at which a `(DataId, state_off)` `Once` global is known to have
/// completed, used to verify that a candidate `Once` diamond's `AtomicLoad` executes strictly
/// *after* completion rather than holding a stale pre-init value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CompletionPoint {
    /// Completed on entry to `block` (strictly before instruction index 0 of `block`).
    BlockEntry(BlockId),
    /// Completed immediately after instruction index `inst_pos` inside `block`.
    AfterInst(BlockId, usize),
}

impl CompletionPoint {
    /// Returns `true` iff `(inst_bb, inst_pos)` is guaranteed to execute strictly after
    /// this completion point on every path from function entry.
    #[inline]
    fn strictly_precedes(self, inst_bb: BlockId, inst_pos: usize, dom: &DomTree) -> bool {
        match self {
            Self::BlockEntry(complete_bb) => dom.dominates(complete_bb, inst_bb),
            Self::AfterInst(complete_bb, complete_pos) => {
                if inst_bb == complete_bb {
                    inst_pos > complete_pos
                } else {
                    dom.strictly_dominates(complete_bb, inst_bb)
                }
            }
        }
    }
}

enum UndoEntry {
    CompletedOnce {
        key: (DataId, i64),
        prev: Option<(CompletionPoint, Option<u128>)>,
    },
    PayloadLoad {
        key: (DataId, i64, TypeId),
        prev: Option<ValueId>,
    },
}

/// Runs dominated `Once` check elision (drop-free calls + inlined `AtomicLoad` diamonds) and
/// immutable payload load CSE on `func` via an iterative dominator-tree DFS.
#[allow(clippy::too_many_arguments)]
fn optimize_function(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    once_funcs: &FxHashMap<FuncId, OnceFuncKind>,
    atomic_load_funcs: &FxHashSet<FuncId>,
    drop_free_call_once: &FxHashMap<FuncId, u128>,
    verified: &VerifiedOnceGlobals,
    ptr_bytes: u32,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    // Precompute 0-based instruction positions within each block for exact program-point
    // ordering checks against `CompletionPoint`.
    let mut inst_pos = vec![0u32; func.insts.len()];
    for bi in 0..func.blocks.len() {
        for (pos, iid) in func.block_insts(BlockId::from_usize(bi)).enumerate() {
            inst_pos[iid.index()] = pos as u32;
        }
    }

    let mut completed_once: FxHashMap<(DataId, i64), (CompletionPoint, Option<u128>)> =
        FxHashMap::default();
    let mut payload_loads: FxHashMap<(DataId, i64, TypeId), ValueId> = FxHashMap::default();
    let mut pending_block_completed: FxHashMap<BlockId, Vec<((DataId, i64), Option<u128>)>> =
        FxHashMap::default();

    let mut dead_insts: Vec<InstId> = Vec::new();
    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut folded_diamonds: Vec<FoldedDiamond> = Vec::new();

    // Iterative dominator-tree DFS with explicit undo log (zero recursion depth limit).
    enum DfsEvent {
        Enter(BlockId),
        Leave(usize),
    }
    let mut undo: Vec<UndoEntry> = Vec::new();
    let mut stack: Vec<DfsEvent> = vec![DfsEvent::Enter(BlockId::new(0))];

    while let Some(ev) = stack.pop() {
        match ev {
            DfsEvent::Leave(mark) => {
                while undo.len() > mark {
                    match undo.pop().unwrap() {
                        UndoEntry::CompletedOnce { key, prev } => {
                            if let Some(v) = prev {
                                completed_once.insert(key, v);
                            } else {
                                completed_once.remove(&key);
                            }
                        }
                        UndoEntry::PayloadLoad { key, prev } => {
                            if let Some(v) = prev {
                                payload_loads.insert(key, v);
                            } else {
                                payload_loads.remove(&key);
                            }
                        }
                    }
                }
            }
            DfsEvent::Enter(bb) => {
                let mark = undo.len();
                stack.push(DfsEvent::Leave(mark));

                // Activate any `Once` completion facts scheduled on entry to `bb`.
                if let Some(entries) = pending_block_completed.get(&bb) {
                    for &(key, complete_k) in entries {
                        let prev = completed_once.get(&key).copied();
                        match prev {
                            None => {
                                completed_once
                                    .insert(key, (CompletionPoint::BlockEntry(bb), complete_k));
                                undo.push(UndoEntry::CompletedOnce { key, prev });
                            }
                            Some((prev_pt, None)) if complete_k.is_some() => {
                                // Preserve the earlier (stronger) completion point while refining
                                // the known `COMPLETE` constant.
                                completed_once.insert(key, (prev_pt, complete_k));
                                undo.push(UndoEntry::CompletedOnce { key, prev });
                            }
                            _ => {}
                        }
                    }
                }

                // Walk instructions in `bb`.
                for (pos, iid) in func.block_insts(bb).enumerate() {
                    let inst = func.insts[iid.index()];
                    let ops = func.inst_raw_operands(&inst);
                    match inst.op {
                        Opcode::Call => {
                            if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                                && let CallTarget::Direct(callee) = cd.target
                                && matches!(once_funcs.get(&callee), Some(OnceFuncKind::CallOnce))
                                && let Some(&arg0_raw) = ops.first()
                                && let Some((did, soff)) =
                                    resolve_global_data_offset(func, ValueId::new(arg0_raw))
                                && verified.state_monotonic.contains(&(did, soff))
                            {
                                let key = (did, soff);
                                if let Some(&(_complete_pt, known_k)) = completed_once.get(&key) {
                                    // Dominated un-inlined `Once::call_once[_force]` call: only
                                    // delete when the callee body is proven drop-free and
                                    // side-effect-free on its completed fast path (otherwise
                                    // deleting the call would skip `Drop::drop` on the closure).
                                    if inst.result.is_invalid()
                                        && let Some(&callee_k) = drop_free_call_once.get(&callee)
                                        && (known_k.is_none() || known_k == Some(callee_k))
                                    {
                                        dead_insts.push(iid);
                                    }
                                } else {
                                    let known_k = drop_free_call_once.get(&callee).copied();
                                    let prev = completed_once.insert(
                                        key,
                                        (CompletionPoint::AfterInst(bb, pos), known_k),
                                    );
                                    undo.push(UndoEntry::CompletedOnce { key, prev });
                                }
                            }
                        }
                        Opcode::Invoke => {
                            if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                                && let CallTarget::Direct(callee) = cd.target
                                && matches!(once_funcs.get(&callee), Some(OnceFuncKind::CallOnce))
                                && ops.len() >= 3
                                && let Some((did, soff)) =
                                    resolve_global_data_offset(func, ValueId::new(ops[2]))
                                && verified.state_monotonic.contains(&(did, soff))
                            {
                                let normal_bb = BlockId::new(ops[0]);
                                if dom.strictly_dominates(bb, normal_bb)
                                    && cfg.preds(normal_bb) == [bb]
                                {
                                    let known_k = drop_free_call_once.get(&callee).copied();
                                    pending_block_completed
                                        .entry(normal_bb)
                                        .or_default()
                                        .push(((did, soff), known_k));
                                }
                            }
                        }
                        Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => {
                            if let Some(&ptr_raw) = ops.first()
                                && let Some((did, poff)) =
                                    resolve_global_data_offset(func, ValueId::new(ptr_raw))
                                && verified.payload_immutable.contains(&did)
                                && inst.result.is_valid()
                                && let Some(ty) = func.value_type(inst.result)
                                && let Some(load_size) =
                                    ty.byte_size(ptr_bytes).filter(|&s| s > 0).map(u64::from)
                            {
                                // Only forward payload loads when ALL `Once` state fields in `did`
                                // have already completed AND `[poff, poff + load_size)` does not
                                // overlap any `Once` state word `[soff, soff + 8)`.
                                let once_ready =
                                    verified.state_offsets_by_global.get(&did).is_some_and(
                                        |soffs| {
                                            !soffs.is_empty()
                                                && soffs.iter().all(|&soff| {
                                                    completed_once.contains_key(&(did, soff))
                                                        && !ranges_overlap(
                                                            poff, load_size, soff, 8,
                                                        )
                                                })
                                        },
                                    );
                                if once_ready {
                                    let pkey = (did, poff, ty);
                                    if let Some(&dom_val) = payload_loads.get(&pkey) {
                                        replacements.insert(inst.result, dom_val);
                                        dead_insts.push(iid);
                                    } else {
                                        let prev = payload_loads.insert(pkey, inst.result);
                                        undo.push(UndoEntry::PayloadLoad { key: pkey, prev });
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // Check if `bb` ends with an inlined `Once` completion diamond.
                let mut skip_child: Option<BlockId> = None;
                if let Some(diamond) = match_once_diamond(
                    func,
                    cfg,
                    dom,
                    bb,
                    once_funcs,
                    atomic_load_funcs,
                    verified,
                ) {
                    let key = (diamond.data_id, diamond.state_off);
                    if let Some(&(complete_pt, known_k)) = completed_once.get(&key) {
                        let load_bb = func.inst_links[diamond.load_iid.index()].block;
                        let load_p = inst_pos[diamond.load_iid.index()] as usize;
                        let load_after_complete = load_bb.is_valid()
                            && complete_pt.strictly_precedes(load_bb, load_p, dom);
                        let const_matches =
                            known_k.is_none() || known_k == Some(diamond.complete_const);
                        if load_after_complete && const_matches {
                            folded_diamonds.push(FoldedDiamond {
                                check_bb: bb,
                                fast_bb: diamond.fast_bb,
                                cold_bb: diamond.cold_bb,
                                icmp_iid: diamond.icmp_iid,
                                cast_iids: diamond.cast_iids,
                                load_iid: diamond.load_iid,
                                load_can_delete: diamond.load_can_delete,
                            });
                            // `cold_bb` has unique predecessor `bb` and is now unreachable;
                            // skip recursing into it.
                            skip_child = Some(diamond.cold_bb);
                        }
                    } else {
                        // First check on `(G, state_off)`: propagate completion to `merge_bb`
                        // (and `fast_bb` if `fast_bb` is a separate single-pred block).
                        let entry = (key, Some(diamond.complete_const));
                        if let Some(mbb) = diamond.merge_bb {
                            pending_block_completed.entry(mbb).or_default().push(entry);
                        }
                        if diamond.merge_bb != Some(diamond.fast_bb)
                            && dom.strictly_dominates(bb, diamond.fast_bb)
                            && cfg
                                .preds(diamond.fast_bb)
                                .iter()
                                .all(|&p| p == bb || dom.dominates(diamond.fast_bb, p))
                        {
                            pending_block_completed
                                .entry(diamond.fast_bb)
                                .or_default()
                                .push(entry);
                        }
                    }
                }

                // Push dom-tree children in reverse order so we visit in deterministic order.
                for &child in dom.children(bb).iter().rev() {
                    if Some(child) != skip_child {
                        stack.push(DfsEvent::Enter(child));
                    }
                }
            }
        }
    }

    if dead_insts.is_empty() && replacements.is_empty() && folded_diamonds.is_empty() {
        return false;
    }

    // Apply payload load forwarding replacements and unlink deleted Calls/Loads.
    if !replacements.is_empty() {
        batch_replace_uses(func, &replacements);
    }
    if !dead_insts.is_empty() {
        batch_unlink_insts_clean(func, &dead_insts);
    }

    // Apply folded `Once` diamonds: rewrite `Branch -> Jump(fast_bb)` and drop dead check ops.
    let cfg_changed = !folded_diamonds.is_empty();
    if cfg_changed {
        for fd in &folded_diamonds {
            let term_iid = func.blocks[fd.check_bb.index()].last_inst;
            if term_iid.is_valid() && func.insts[term_iid.index()].op == Opcode::Branch {
                let (ops_start, ops_len) = func.push_operands(&[fd.fast_bb.raw()]);
                let term = &mut func.insts[term_iid.index()];
                term.op = Opcode::Jump;
                term.flags = InstFlags::NONE;
                term.ops_start = ops_start;
                term.ops_len = ops_len;
                term.aux = 0;
                func.branch_weights.retain(|&(b, _, _)| b != fd.check_bb);
                remove_phi_incoming(func, fd.cold_bb, fd.check_bb);
            }
        }

        // Remove now-dead `ICmp`, casts, and redundant `AtomicLoad(Acquire)` / `atomic_load` calls.
        let mut uses = value_use_counts(func);
        let try_unlink_dead = |func: &mut Function, uses: &mut [u32], iid: InstId| -> bool {
            if iid.is_invalid()
                || iid.index() >= func.insts.len()
                || !func.inst_links[iid.index()].block.is_valid()
            {
                return false;
            }
            let inst = func.insts[iid.index()];
            let res = inst.result;
            if res.is_valid() && uses.get(res.index()).copied().unwrap_or(1) > 0 {
                return false;
            }
            let mut dec: Vec<ValueId> = Vec::new();
            for_each_inst_value_use(func, &inst, |u| dec.push(u));
            unlink_inst_clean(func, iid);
            for u in dec {
                if u.is_valid() && u.index() < uses.len() {
                    uses[u.index()] = uses[u.index()].saturating_sub(1);
                }
            }
            true
        };

        for fd in &folded_diamonds {
            try_unlink_dead(func, &mut uses, fd.icmp_iid);
            for &ciid in &fd.cast_iids {
                try_unlink_dead(func, &mut uses, ciid);
            }
            if fd.load_can_delete {
                try_unlink_dead(func, &mut uses, fd.load_iid);
            }
        }

        func.recompute_cfg();
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{AtomicOrder, ModuleBuilder, Signature, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    const CALL_ONCE_FORCE_SYM: &str =
        "_RINvMs0_NtNtCs2kfvueaKveG_3std4sync4onceNtB6_4Once15call_once_forceNCNvMNtB8_9lazy_lock5force0EB2g_";
    const SYS_ONCE_CALL_SYM: &str =
        "_RNvMNtNtNtNtCs2kfvueaKveG_3std3sys4sync4once5queueNtB2_4Once4call";

    fn run_once_cse(module: &mut Module, level: OptLevel) -> PreservedAnalyses {
        let cfg = OptPipelineConfig::for_level(level, TargetSpec::host());
        let mut cache = AnalysisCache::new();
        OnceLockCsePass
            .run(module, &cfg, &mut cache, None)
            .expect("OnceLockCsePass must succeed")
    }

    /// Defines an un-inlined `Once::call_once_force(&Once, env)` whose completed fast path
    /// (`state == 0`) simply returns without calling any destructor or side-effecting op.
    fn define_drop_free_call_once(mb: &mut ModuleBuilder, sys_once: FuncId) -> FuncId {
        let call_once = mb.declare_function(
            CALL_ONCE_FORCE_SYM,
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(call_once);
        let self_ptr = fb.param(0);
        let env_ptr = fb.param(1);
        let bb_entry = fb.create_block();
        let bb_fast = fb.create_block();
        let bb_cold = fb.create_block();

        fb.switch_to_block(bb_entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let st = fb.atomic_load(self_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
        let st_i = fb.cast(Opcode::PtrToInt, st, TypeId::I64);
        let cmp = fb.icmp(ICmpPred::Eq, st_i, c0);
        fb.branch(cmp, bb_fast, bb_cold);

        fb.switch_to_block(bb_fast);
        fb.ret(&[]);

        fb.switch_to_block(bb_cold);
        fb.call(sys_once, &[self_ptr, env_ptr], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
        call_once
    }

    #[test]
    fn elides_dominated_call_once_force_and_forwards_immutable_payload_load() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("STATIC_LAZY", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let call_once = define_drop_free_call_once(&mut mb, sys_once);
        let side_effect = mb.declare_extern(
            "external_opaque_work",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );

        let fid = mb.declare_function(
            "caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let g_ptr = fb.addr_of_data(g);
            let c8 = fb.const_int(TypeId::I64, 8);
            // First Once check + payload load.
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            let p1_addr = fb.ptr_offset(g_ptr, c8);
            let p1 = fb.load(p1_addr, TypeId::I64, 8);
            // Intervening opaque external call (cannot mutate internal write-once LazyLock!).
            let mid = fb
                .call(side_effect, &[x], TypeId::I64, None, None)
                .unwrap();
            // Dominated second Once check + second payload load.
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            let p2_addr = fb.ptr_offset(g_ptr, c8);
            let p2 = fb.load(p2_addr, TypeId::I64, 8);
            let s1 = fb.add(p1, p2);
            let s2 = fb.add(s1, mid);
            fb.ret(&[s2]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        // Debug (`OptLevel::None` / `OptLevel::Less`) must be a complete no-op.
        let mut debug_mod = module.clone();
        let p_dbg = run_once_cse(&mut debug_mod, OptLevel::Less);
        assert_eq!(p_dbg, PreservedAnalyses::ALL);

        // Release (`OptLevel::Aggressive`): elide 2nd CallOnce and forward 2nd payload load!
        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_ne!(preserved, PreservedAnalyses::ALL);
        verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let once_calls = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(
                        f.aux_calls.get(inst.aux as usize).map(|c| &c.target),
                        Some(CallTarget::Direct(c)) if *c == call_once
                    )
            })
            .count();
        assert_eq!(once_calls, 1, "dominated second call_once_force must be deleted");

        let payload_loads = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            payload_loads, 1,
            "dominated second payload load on internal write-once LazyLock must be forwarded"
        );
    }

    #[test]
    fn folds_dominated_inlined_atomic_load_acquire_diamond_and_deletes_ldar() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("INLINED_LAZY", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );

        let fid = mb.declare_function(
            "two_inlined_checks",
            vec![],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (bb_check2, bb_merge2);
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_cold1 = fb.create_block();
            let bb_merge1 = fb.create_block();
            bb_check2 = fb.create_block();
            let bb_cold2 = fb.create_block();
            bb_merge2 = fb.create_block();

            // First inlined Once diamond (including local closure-env slot %s0 -> %s1).
            fb.switch_to_block(bb_entry);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let s0_p = fb.addr_of_slot(s0);
            let s1_p = fb.addr_of_slot(s1);
            let g_ptr = fb.addr_of_data(g);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let st1 = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st1_i = fb.cast(Opcode::PtrToInt, st1, TypeId::I64);
            let cmp1 = fb.icmp(ICmpPred::Eq, st1_i, c0);
            fb.branch(cmp1, bb_merge1, bb_cold1);

            fb.switch_to_block(bb_cold1);
            fb.store(s0_p, g_ptr, 8);
            fb.store(s1_p, s0_p, 8);
            fb.call(sys_once, &[g_ptr, s1_p], TypeId::VOID, None, None);
            fb.jump(bb_merge1);

            fb.switch_to_block(bb_merge1);
            let p1_addr = fb.ptr_offset(g_ptr, c8);
            let p1 = fb.load(p1_addr, TypeId::I64, 8);
            fb.jump(bb_check2);

            // Second dominated inlined Once diamond on the same global `g`.
            fb.switch_to_block(bb_check2);
            let st2 = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st2_i = fb.cast(Opcode::PtrToInt, st2, TypeId::I64);
            let cmp2 = fb.icmp(ICmpPred::Eq, st2_i, c0);
            fb.branch(cmp2, bb_merge2, bb_cold2);

            fb.switch_to_block(bb_cold2);
            fb.call(sys_once, &[g_ptr, s1_p], TypeId::VOID, None, None);
            fb.jump(bb_merge2);

            fb.switch_to_block(bb_merge2);
            let p2_addr = fb.ptr_offset(g_ptr, c8);
            let p2 = fb.load(p2_addr, TypeId::I64, 8);
            let sum = fb.add(p1, p2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Default);
        assert_ne!(preserved, PreservedAnalyses::ALL);
        verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        // `bb_check2` must fold directly to `Jump(bb_merge2)` with zero `AtomicLoad`s remaining!
        let term2 = f.insts[f.blocks[bb_check2.index()].last_inst.index()];
        assert_eq!(term2.op, Opcode::Jump);
        assert_eq!(f.inst_raw_operands(&term2), &[bb_merge2.raw()]);
        assert_eq!(
            f.block_insts(bb_check2)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::AtomicLoad)
                .count(),
            0,
            "redundant dominated AtomicLoad(Acquire) must be deleted"
        );
        // Payload load in `bb_merge2` must also be forwarded to `p1` (even though `g_ptr`
        // was stored into `s0` inside the cold slow path!).
        assert_eq!(
            f.block_insts(bb_merge2)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            0,
            "dominated payload load must be forwarded even with once-env slot store in cold path"
        );
    }

    #[test]
    fn negative_does_not_optimize_global_mutated_elsewhere() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("MUTATED_ONCE", 8, DataSection::Bss, vec![0u8; 16]);
        let call_once = mb.declare_extern(
            CALL_ONCE_FORCE_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );

        // Separate function directly overwrites both the Once state (offset 0) and payload (+8).
        let mutator_fid =
            mb.declare_function("evil_mutator", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(mutator_fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let g_ptr = fb.addr_of_data(g);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c99 = fb.const_int(TypeId::I64, 99);
            fb.store(g_ptr, c0, 8);
            let p_addr = fb.ptr_offset(g_ptr, c8);
            fb.store(p_addr, c99, 8);
            fb.ret(&[]);
            fb.finish();
        }

        let caller_fid =
            mb.declare_function("caller", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(caller_fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let g_ptr = fb.addr_of_data(g);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            let p1_addr = fb.ptr_offset(g_ptr, c8);
            let p1 = fb.load(p1_addr, TypeId::I64, 8);
            fb.call(mutator_fid, &[], TypeId::VOID, None, None);
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            let p2_addr = fb.ptr_offset(g_ptr, c8);
            let p2 = fb.load(p2_addr, TypeId::I64, 8);
            let sum = fb.add(p1, p2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_eq!(
            preserved,
            PreservedAnalyses::ALL,
            "mutated Once global must NOT be optimized"
        );
        let f = module.defined_func(caller_fid).unwrap();
        assert_eq!(
            f.block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            2
        );
    }

    #[test]
    fn negative_payload_mutated_elides_once_check_only_not_payload_load() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("INTERIOR_MUT_LAZY", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let call_once = define_drop_free_call_once(&mut mb, sys_once);

        // Mutates ONLY payload at +8 (like `LazyLock<AtomicU64>`), never touches Once state at +0.
        let bump_fid = mb.declare_function("bump_payload", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(bump_fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let g_ptr = fb.addr_of_data(g);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c42 = fb.const_int(TypeId::I64, 42);
            let p_addr = fb.ptr_offset(g_ptr, c8);
            fb.store(p_addr, c42, 8);
            fb.ret(&[]);
            fb.finish();
        }

        let caller_fid =
            mb.declare_function("caller", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(caller_fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let g_ptr = fb.addr_of_data(g);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            let p1_addr = fb.ptr_offset(g_ptr, c8);
            let p1 = fb.load(p1_addr, TypeId::I64, 8);
            fb.call(bump_fid, &[], TypeId::VOID, None, None);
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            let p2_addr = fb.ptr_offset(g_ptr, c8);
            let p2 = fb.load(p2_addr, TypeId::I64, 8);
            let sum = fb.add(p1, p2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_ne!(preserved, PreservedAnalyses::ALL);
        verify_module(&module).unwrap();

        let f = module.defined_func(caller_fid).unwrap();
        let once_calls = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(
                        f.aux_calls.get(inst.aux as usize).map(|c| &c.target),
                        Some(CallTarget::Direct(c)) if *c == call_once
                    )
            })
            .count();
        assert_eq!(once_calls, 1, "Once state at +0 is still monotonic, so 2nd check elides");
        let payload_loads = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(
            payload_loads, 2,
            "mutated payload at +8 must NOT be forwarded across bump_payload"
        );
    }

    #[test]
    fn regression_bug1_does_not_delete_extern_call_once_but_folds_subsequent_diamond() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("EXTERN_ONCE_G", 8, DataSection::Bss, vec![0u8; 16]);
        let call_once = mb.declare_extern(
            CALL_ONCE_FORCE_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );

        let fid = mb.declare_function("caller", vec![], vec![TypeId::I64], CallingConv::Rust);
        let (bb_check, bb_merge);
        {
            let mut fb = mb.build_function(fid);
            bb_check = fb.create_block();
            let bb_cold = fb.create_block();
            bb_merge = fb.create_block();

            fb.switch_to_block(bb_check);
            let g_ptr = fb.addr_of_data(g);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            // Two un-inlined calls to opaque extern `Once::call_once_force` (may drop closure!).
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            let p1_addr = fb.ptr_offset(g_ptr, c8);
            let p1 = fb.load(p1_addr, TypeId::I64, 8);
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);

            // Followed by an inlined `Once` diamond whose `AtomicLoad` executes AFTER `call_once`.
            let st = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st_i = fb.cast(Opcode::PtrToInt, st, TypeId::I64);
            let cmp = fb.icmp(ICmpPred::Eq, st_i, c0);
            fb.branch(cmp, bb_merge, bb_cold);

            fb.switch_to_block(bb_cold);
            fb.call(sys_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            let p2_addr = fb.ptr_offset(g_ptr, c8);
            let p2 = fb.load(p2_addr, TypeId::I64, 8);
            let sum = fb.add(p1, p2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_ne!(preserved, PreservedAnalyses::ALL);
        verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let once_calls = f
            .block_insts(bb_check)
            .filter(|&iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(
                        f.aux_calls.get(inst.aux as usize).map(|c| &c.target),
                        Some(CallTarget::Direct(c)) if *c == call_once
                    )
            })
            .count();
        assert_eq!(
            once_calls, 2,
            "Bug 1: opaque extern Once::call_once_force MUST NOT be deleted (may drop closure)"
        );
        // Subsequent inlined diamond IS still folded and payload load IS still forwarded.
        let term = f.insts[f.blocks[bb_check.index()].last_inst.index()];
        assert_eq!(term.op, Opcode::Jump);
        assert_eq!(f.inst_raw_operands(&term), &[bb_merge.raw()]);
        assert_eq!(
            f.block_insts(bb_merge)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            0,
            "payload load after un-inlined call_once should still be forwarded"
        );
    }

    #[test]
    fn regression_bug1_does_not_delete_defined_call_once_with_fast_path_drop() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("DROP_CLOSURE_ONCE", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let drop_closure = mb.declare_extern(
            "drop_in_place_closure",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );

        // Defined `Once::call_once` whose `state == 0` fast path drops the closure argument!
        let call_once = mb.declare_function(
            CALL_ONCE_FORCE_SYM,
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(call_once);
            let self_ptr = fb.param(0);
            let closure_ptr = fb.param(1);
            let bb_entry = fb.create_block();
            let bb_fast = fb.create_block();
            let bb_cold = fb.create_block();

            fb.switch_to_block(bb_entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let st = fb.atomic_load(self_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st_i = fb.cast(Opcode::PtrToInt, st, TypeId::I64);
            let cmp = fb.icmp(ICmpPred::Eq, st_i, c0);
            fb.branch(cmp, bb_fast, bb_cold);

            fb.switch_to_block(bb_fast);
            // Fast path MUST run `Drop::drop` on the closure even when `Once` is complete!
            fb.call(drop_closure, &[closure_ptr], TypeId::VOID, None, None);
            fb.ret(&[]);

            fb.switch_to_block(bb_cold);
            fb.call(sys_once, &[self_ptr, closure_ptr], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let caller = mb.declare_function(
            "caller",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let env1 = fb.param(0);
            let env2 = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let g_ptr = fb.addr_of_data(g);
            fb.call(call_once, &[g_ptr, env1], TypeId::VOID, None, None);
            fb.call(call_once, &[g_ptr, env2], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_eq!(
            preserved,
            PreservedAnalyses::ALL,
            "Bug 1: defined Once::call_once with fast-path drop MUST NOT be deleted"
        );
        let f = module.defined_func(caller).unwrap();
        let once_calls = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Call)
            .count();
        assert_eq!(once_calls, 2);
    }

    #[test]
    fn regression_bug2_does_not_fold_stale_atomic_load_same_block() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("STALE_LOAD_SAME_BB", 8, DataSection::Bss, vec![0u8; 16]);
        let call_once = mb.declare_extern(
            CALL_ONCE_FORCE_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let side_effect = mb.declare_extern(
            "cold_path_observable_hook",
            Signature::new(vec![], vec![], CallingConv::C),
        );

        let fid = mb.declare_function("caller", vec![], vec![], CallingConv::Rust);
        let bb0;
        {
            let mut fb = mb.build_function(fid);
            bb0 = fb.create_block();
            let bb_fast = fb.create_block();
            let bb_cold = fb.create_block();

            fb.switch_to_block(bb0);
            let g_ptr = fb.addr_of_data(g);
            let c0 = fb.const_int(TypeId::I64, 0);
            // Stale `AtomicLoad` executes BEFORE `Once::call_once` in the SAME block!
            let stale_st = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            let st_i = fb.cast(Opcode::PtrToInt, stale_st, TypeId::I64);
            let cmp = fb.icmp(ICmpPred::Eq, st_i, c0);
            fb.branch(cmp, bb_fast, bb_cold);

            fb.switch_to_block(bb_cold);
            fb.call(side_effect, &[], TypeId::VOID, None, None);
            fb.call(sys_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_fast);

            fb.switch_to_block(bb_fast);
            fb.ret(&[]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_eq!(
            preserved,
            PreservedAnalyses::ALL,
            "Bug 2: branch on stale AtomicLoad from before call_once MUST NOT fold"
        );
        let f = module.defined_func(fid).unwrap();
        let term = f.insts[f.blocks[bb0.index()].last_inst.index()];
        assert_eq!(term.op, Opcode::Branch);
    }

    #[test]
    fn regression_bug2_does_not_fold_stale_atomic_load_dominating_pred() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("STALE_LOAD_PRED_BB", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let side_effect = mb.declare_extern(
            "cold_path_observable_hook",
            Signature::new(vec![], vec![], CallingConv::C),
        );

        let fid = mb.declare_function("caller", vec![], vec![], CallingConv::Rust);
        let bb_merge1;
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_cold1 = fb.create_block();
            bb_merge1 = fb.create_block();
            let bb_cold2 = fb.create_block();
            let bb_merge2 = fb.create_block();

            // `bb_entry`: load `%stale_st` BEFORE diamond 1 completes!
            fb.switch_to_block(bb_entry);
            let g_ptr = fb.addr_of_data(g);
            let c0 = fb.const_int(TypeId::I64, 0);
            let stale_st = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st1 = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st1_i = fb.cast(Opcode::PtrToInt, st1, TypeId::I64);
            let cmp1 = fb.icmp(ICmpPred::Eq, st1_i, c0);
            fb.branch(cmp1, bb_merge1, bb_cold1);

            fb.switch_to_block(bb_cold1);
            fb.call(sys_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge1);

            // `bb_merge1` is after diamond 1 completed, BUT branches on `%stale_st` loaded in `bb_entry`!
            fb.switch_to_block(bb_merge1);
            let stale_i = fb.cast(Opcode::PtrToInt, stale_st, TypeId::I64);
            let cmp2 = fb.icmp(ICmpPred::Eq, stale_i, c0);
            fb.branch(cmp2, bb_merge2, bb_cold2);

            fb.switch_to_block(bb_cold2);
            fb.call(side_effect, &[], TypeId::VOID, None, None);
            fb.call(sys_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge2);

            fb.switch_to_block(bb_merge2);
            fb.ret(&[]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_eq!(
            preserved,
            PreservedAnalyses::ALL,
            "Bug 2: branch in bb_merge1 using stale AtomicLoad from bb_entry MUST NOT fold"
        );
        let f = module.defined_func(fid).unwrap();
        let term = f.insts[f.blocks[bb_merge1.index()].last_inst.index()];
        assert_eq!(term.op, Opcode::Branch);
    }

    #[test]
    fn regression_bug3_call_arg_offset_below_state_marks_state_bad() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        // Struct layout: `{ payload: u64 @ +0, once: Once @ +8 }`.
        let g = mb.add_data("ONCE_AT_OFF_8", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let clobber_struct = mb.declare_extern(
            "clobber_whole_struct",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );

        let fid = mb.declare_function("caller", vec![], vec![], CallingConv::Rust);
        let bb_check2;
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_cold1 = fb.create_block();
            let bb_merge1 = fb.create_block();
            bb_check2 = fb.create_block();
            let bb_cold2 = fb.create_block();
            let bb_merge2 = fb.create_block();

            fb.switch_to_block(bb_entry);
            let g_ptr = fb.addr_of_data(g);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let once_ptr = fb.ptr_offset(g_ptr, c8);
            let st1 = fb.atomic_load(once_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st1_i = fb.cast(Opcode::PtrToInt, st1, TypeId::I64);
            let cmp1 = fb.icmp(ICmpPred::Eq, st1_i, c0);
            fb.branch(cmp1, bb_merge1, bb_cold1);

            fb.switch_to_block(bb_cold1);
            fb.call(sys_once, &[once_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge1);

            fb.switch_to_block(bb_merge1);
            // Passing `G + 0` (`exact_off = 0 < soff = 8`) to an opaque non-readonly callee
            // can overwrite the entire 16-byte struct including `Once` state at `G + 8`!
            fb.call(clobber_struct, &[g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_check2);

            fb.switch_to_block(bb_check2);
            let st2 = fb.atomic_load(once_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st2_i = fb.cast(Opcode::PtrToInt, st2, TypeId::I64);
            let cmp2 = fb.icmp(ICmpPred::Eq, st2_i, c0);
            fb.branch(cmp2, bb_merge2, bb_cold2);

            fb.switch_to_block(bb_cold2);
            fb.call(sys_once, &[once_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge2);

            fb.switch_to_block(bb_merge2);
            fb.ret(&[]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_eq!(
            preserved,
            PreservedAnalyses::ALL,
            "Bug 3: passing G + 0 to opaque callee must disqualify Once state at G + 8"
        );
        let f = module.defined_func(fid).unwrap();
        assert_eq!(
            f.insts[f.blocks[bb_check2.index()].last_inst.index()].op,
            Opcode::Branch
        );
    }

    #[test]
    fn regression_bug3_bounded_param_write_below_state_preserves_monotonicity() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        // Struct layout: `{ payload: u64 @ +0, once: Once @ +8 }`.
        let g = mb.add_data("ONCE_AT_OFF_8_BOUNDED", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );

        // Defined callee that ONLY writes `[0, 8)` through `param0` (`param_write_end = Some(8)`).
        let write_first_8 = mb.declare_function(
            "write_first_8_bytes",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(write_first_8);
            let p = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c77 = fb.const_int(TypeId::I64, 77);
            fb.store(p, c77, 8);
            fb.ret(&[]);
            fb.finish();
        }

        let fid = mb.declare_function("caller", vec![], vec![TypeId::I64], CallingConv::Rust);
        let (bb_check2, bb_merge2);
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_cold1 = fb.create_block();
            let bb_merge1 = fb.create_block();
            bb_check2 = fb.create_block();
            let bb_cold2 = fb.create_block();
            bb_merge2 = fb.create_block();

            fb.switch_to_block(bb_entry);
            let g_ptr = fb.addr_of_data(g);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let once_ptr = fb.ptr_offset(g_ptr, c8);
            let st1 = fb.atomic_load(once_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st1_i = fb.cast(Opcode::PtrToInt, st1, TypeId::I64);
            let cmp1 = fb.icmp(ICmpPred::Eq, st1_i, c0);
            fb.branch(cmp1, bb_merge1, bb_cold1);

            fb.switch_to_block(bb_cold1);
            fb.call(sys_once, &[once_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge1);

            fb.switch_to_block(bb_merge1);
            let v1 = fb.load(g_ptr, TypeId::I64, 8);
            // Writes only `[0, 8)` which stays strictly below `soff = 8`!
            fb.call(write_first_8, &[g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_check2);

            fb.switch_to_block(bb_check2);
            let st2 = fb.atomic_load(once_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st2_i = fb.cast(Opcode::PtrToInt, st2, TypeId::I64);
            let cmp2 = fb.icmp(ICmpPred::Eq, st2_i, c0);
            fb.branch(cmp2, bb_merge2, bb_cold2);

            fb.switch_to_block(bb_cold2);
            fb.call(sys_once, &[once_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge2);

            fb.switch_to_block(bb_merge2);
            let v2 = fb.load(g_ptr, TypeId::I64, 8);
            let sum = fb.add(v1, v2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_ne!(preserved, PreservedAnalyses::ALL);
        verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        // `bb_check2` folds because `write_first_8_bytes` writes `[0, 8)` strictly below `soff = 8`.
        let term2 = f.insts[f.blocks[bb_check2.index()].last_inst.index()];
        assert_eq!(term2.op, Opcode::Jump);
        assert_eq!(f.inst_raw_operands(&term2), &[bb_merge2.raw()]);
        // Payload at +0 was mutated, so `v2` MUST NOT be forwarded to `v1`!
        assert_eq!(
            f.block_insts(bb_merge2)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            1
        );
    }

    #[test]
    fn regression_bug4a_multibyte_load_overlapping_state_not_forwarded() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        // `Once` state sits at `soff = 4` (`[4, 12)`).
        let g = mb.add_data("OVERLAP_LOAD_G", 8, DataSection::Bss, vec![0u8; 16]);
        let call_once = mb.declare_extern(
            CALL_ONCE_FORCE_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );
        let side_effect = mb.declare_extern(
            "opaque_barrier",
            Signature::new(vec![], vec![], CallingConv::C),
        );

        let fid = mb.declare_function("caller", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let g_ptr = fb.addr_of_data(g);
            let c4 = fb.const_int(TypeId::I64, 4);
            let once_ptr = fb.ptr_offset(g_ptr, c4);
            fb.call(call_once, &[once_ptr, g_ptr], TypeId::VOID, None, None);
            // 8-byte `I64` load at `poff = 0` reads `[0, 8)`, overlapping `Once` state `[4, 12)`!
            let v1 = fb.load(g_ptr, TypeId::I64, 8);
            fb.call(side_effect, &[], TypeId::VOID, None, None);
            let v2 = fb.load(g_ptr, TypeId::I64, 8);
            let sum = fb.add(v1, v2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_eq!(
            preserved,
            PreservedAnalyses::ALL,
            "Bug 4a: 8-byte load at poff=0 overlaps Once state at [4, 12) and MUST NOT forward"
        );
        let f = module.defined_func(fid).unwrap();
        assert_eq!(
            f.block_insts(BlockId::new(0))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            2
        );
    }

    #[test]
    fn regression_bug4b_multiple_once_fields_requires_all_completed_for_payload_cse() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        // Static struct containing TWO `LazyLock`s:
        //   `a`: Once @ +0, payload_a @ +8
        //   `b`: Once @ +16, payload_b @ +24
        let g = mb.add_data("TWO_ONCE_STRUCT", 8, DataSection::Bss, vec![0u8; 32]);
        let call_once = mb.declare_extern(
            CALL_ONCE_FORCE_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );

        let fid = mb.declare_function("caller", vec![], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let g_ptr = fb.addr_of_data(g);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c24 = fb.const_int(TypeId::I64, 24);
            let once_b = fb.ptr_offset(g_ptr, c16);
            let payload_b = fb.ptr_offset(g_ptr, c24);

            // Complete ONLY `once_a` (`(G, 0)`), leaving `once_b` (`(G, 16)`) uninitialized!
            fb.call(call_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            // Pre-init load of `payload_b` (BEFORE `once_b` completes!):
            let pre_b = fb.load(payload_b, TypeId::I64, 8);
            // Now initialize `once_b` (`(G, 16)`):
            fb.call(call_once, &[once_b, g_ptr], TypeId::VOID, None, None);
            // Post-init load of `payload_b`: MUST NOT be forwarded to `pre_b`!
            let post_b1 = fb.load(payload_b, TypeId::I64, 8);
            // Third load of `payload_b` AFTER BOTH `once_a` and `once_b` completed: MAY forward to `post_b1`!
            let post_b2 = fb.load(payload_b, TypeId::I64, 8);

            let s1 = fb.add(pre_b, post_b1);
            let s2 = fb.add(s1, post_b2);
            fb.ret(&[s2]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_ne!(preserved, PreservedAnalyses::ALL);
        verify_module(&module).unwrap();

        let f = module.defined_func(fid).unwrap();
        let loads: Vec<InstId> = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .collect();
        assert_eq!(
            loads.len(),
            2,
            "Bug 4b: pre_b must NOT be forwarded past once_b (pre_b and post_b1 both remain; post_b2 forwards to post_b1)"
        );
    }

    #[test]
    fn regression_bug5_once_env_slot_passed_to_different_global_disqualifies() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("GLOBAL_G", 8, DataSection::Bss, vec![0u8; 16]);
        let h = mb.add_data("GLOBAL_H", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );

        let fid = mb.declare_function("caller", vec![], vec![TypeId::I64], CallingConv::Rust);
        let (bb_check2, bb_merge2);
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_cold1 = fb.create_block();
            let bb_merge1 = fb.create_block();
            bb_check2 = fb.create_block();
            let bb_cold2 = fb.create_block();
            bb_merge2 = fb.create_block();

            fb.switch_to_block(bb_entry);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let s0_p = fb.addr_of_slot(s0);
            let s1_p = fb.addr_of_slot(s1);
            let g_ptr = fb.addr_of_data(g);
            let h_ptr = fb.addr_of_data(h);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            // First Once diamond on `G`.
            let st1 = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st1_i = fb.cast(Opcode::PtrToInt, st1, TypeId::I64);
            let cmp1 = fb.icmp(ICmpPred::Eq, st1_i, c0);
            fb.branch(cmp1, bb_merge1, bb_cold1);

            fb.switch_to_block(bb_cold1);
            fb.call(sys_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge1);

            fb.switch_to_block(bb_merge1);
            let p1_addr = fb.ptr_offset(g_ptr, c8);
            let p1 = fb.load(p1_addr, TypeId::I64, 8);
            // Bug 5 counterexample: store `&G` into `s0 -> s1` and pass `s1` to `Once::call(&H, s1)`
            // for a *different* global `H != G`! `H`'s closure can mutate `G` after `G` completes!
            fb.store(s0_p, g_ptr, 8);
            fb.store(s1_p, s0_p, 8);
            fb.call(sys_once, &[h_ptr, s1_p], TypeId::VOID, None, None);
            fb.jump(bb_check2);

            // Second Once diamond on `G` + second payload load on `G + 8`.
            fb.switch_to_block(bb_check2);
            let st2 = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st2_i = fb.cast(Opcode::PtrToInt, st2, TypeId::I64);
            let cmp2 = fb.icmp(ICmpPred::Eq, st2_i, c0);
            fb.branch(cmp2, bb_merge2, bb_cold2);

            fb.switch_to_block(bb_cold2);
            fb.call(sys_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge2);

            fb.switch_to_block(bb_merge2);
            let p2_addr = fb.ptr_offset(g_ptr, c8);
            let p2 = fb.load(p2_addr, TypeId::I64, 8);
            let sum = fb.add(p1, p2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        module.data_objects[h.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_eq!(
            preserved,
            PreservedAnalyses::ALL,
            "Bug 5: storing &G into a once-env slot passed to Once::call(&H, ...) for H != G MUST disqualify G"
        );
        let f = module.defined_func(fid).unwrap();
        assert_eq!(
            f.insts[f.blocks[bb_check2.index()].last_inst.index()].op,
            Opcode::Branch
        );
        assert_eq!(
            f.block_insts(bb_merge2)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            1
        );
    }

    #[test]
    fn regression_bug5_direct_arg_passed_to_different_global_once_disqualifies() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let g = mb.add_data("GLOBAL_G_DIRECT", 8, DataSection::Bss, vec![0u8; 16]);
        let h = mb.add_data("GLOBAL_H_DIRECT", 8, DataSection::Bss, vec![0u8; 16]);
        let sys_once = mb.declare_extern(
            SYS_ONCE_CALL_SYM,
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
        );

        let fid = mb.declare_function("caller", vec![], vec![TypeId::I64], CallingConv::Rust);
        let (bb_check2, bb_merge2);
        {
            let mut fb = mb.build_function(fid);
            let bb_entry = fb.create_block();
            let bb_cold1 = fb.create_block();
            let bb_merge1 = fb.create_block();
            bb_check2 = fb.create_block();
            let bb_cold2 = fb.create_block();
            bb_merge2 = fb.create_block();

            fb.switch_to_block(bb_entry);
            let g_ptr = fb.addr_of_data(g);
            let h_ptr = fb.addr_of_data(h);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let st1 = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st1_i = fb.cast(Opcode::PtrToInt, st1, TypeId::I64);
            let cmp1 = fb.icmp(ICmpPred::Eq, st1_i, c0);
            fb.branch(cmp1, bb_merge1, bb_cold1);

            fb.switch_to_block(bb_cold1);
            fb.call(sys_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge1);

            fb.switch_to_block(bb_merge1);
            let p1_addr = fb.ptr_offset(g_ptr, c8);
            let p1 = fb.load(p1_addr, TypeId::I64, 8);
            // Direct arg escape: pass `&G` directly as closure env arg to `Once::call(&H, &G)`.
            fb.call(sys_once, &[h_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_check2);

            fb.switch_to_block(bb_check2);
            let st2 = fb.atomic_load(g_ptr, TypeId::PTR, 8, AtomicOrder::Acquire);
            let st2_i = fb.cast(Opcode::PtrToInt, st2, TypeId::I64);
            let cmp2 = fb.icmp(ICmpPred::Eq, st2_i, c0);
            fb.branch(cmp2, bb_merge2, bb_cold2);

            fb.switch_to_block(bb_cold2);
            fb.call(sys_once, &[g_ptr, g_ptr], TypeId::VOID, None, None);
            fb.jump(bb_merge2);

            fb.switch_to_block(bb_merge2);
            let p2_addr = fb.ptr_offset(g_ptr, c8);
            let p2 = fb.load(p2_addr, TypeId::I64, 8);
            let sum = fb.add(p1, p2);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        module.data_objects[g.index()].linkage = Linkage::Internal;
        module.data_objects[h.index()].linkage = Linkage::Internal;
        verify_module(&module).unwrap();

        let preserved = run_once_cse(&mut module, OptLevel::Aggressive);
        assert_eq!(
            preserved,
            PreservedAnalyses::ALL,
            "Bug 5: passing &G directly as env arg to Once::call(&H, &G) for H != G MUST disqualify G"
        );
        let f = module.defined_func(fid).unwrap();
        assert_eq!(
            f.insts[f.blocks[bb_check2.index()].last_inst.index()].op,
            Opcode::Branch
        );
        assert_eq!(
            f.block_insts(bb_merge2)
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
                .count(),
            1
        );
    }
}
