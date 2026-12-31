//! Rewrites direct `Opcode::Invoke` calls targeting provably `nounwind` callees
//! into plain `Opcode::Call` + `Opcode::Jump(normal_bb)`, removes dead unwind `Phi`
//! edges, prunes orphaned EH pads via [`prune_dead_blocks_and_eh_pads`], and clears
//! stale `FunctionMeta::personality` entries so `.gcc_except_tab` / compact-unwind /
//! cleanup landing pads collapse cleanly.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, Inst, InstFlags, InstId, Linkage, Module, Opcode,
    ValueId,
};
use wz_runtime::ContentCache;
use wz_target::OptLevel;

use crate::analysis::{FnEffectSummary, classify_allocator_symbol};
use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::util::remove_phi_incoming;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Rewrites `Invoke` of provably `nounwind` direct callees into `Call` + `Jump`.
#[derive(Clone, Copy, Debug, Default)]
pub struct InvokeToCallPass;

impl ModulePass for InvokeToCallPass {
    fn name(&self) -> &'static str {
        "invoke-to-call"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg.level, OptLevel::None | OptLevel::Less) || module.functions.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Elide provably no-op 1-ptr-arg void calls/invokes on known-constant non-escaping
        // stack slots first so newly exposed empty cleanup landing pads fold in the same pass.
        let (elided_fids, elided_cfg) = super::invoke_cleanup::elide_noop_const_slot_calls(module);
        for &fid in &elided_fids {
            analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        }
        if elided_cfg {
            analyses.invalidate_module(PreservedAnalyses::FUNC_CACHES_MANAGED);
        }

        // Fold empty multi-block/Rust cleanup pads (e.g. Phi-guarded or post-inline dead pads)
        // while preserving bare synthetic single-block `landingpad ptr; resume lp` pads.
        let mut empty_folded_fids: Vec<FuncId> = Vec::new();
        for func in &mut module.functions {
            if super::invoke_cleanup::fold_empty_cleanup_invokes(func, true) {
                if prune_dead_blocks_and_eh_pads(func).is_none() {
                    func.recompute_cfg();
                }
                empty_folded_fids.push(func.id);
            }
        }
        for &fid in &empty_folded_fids {
            analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        }
        if !empty_folded_fids.is_empty() {
            analyses.invalidate_module(PreservedAnalyses::FUNC_CACHES_MANAGED);
        }

        // Fast pre-scan: skip `call_graph` / `effects` computation when no function in the
        // module contains an `Invoke` terminator.
        let has_any_invoke = module.functions.iter().any(func_has_invoke);
        if !has_any_invoke {
            return Ok(if !elided_fids.is_empty() || !empty_folded_fids.is_empty() {
                PreservedAnalyses::FUNC_CACHES_MANAGED
            } else {
                PreservedAnalyses::ALL
            });
        }

        analyses.set_extern_nounwind(cfg.extern_nounwind.clone());
        let effects_arc = analyses.effects_arc(module);
        let interposable_tainted = compute_interposable_unwind_taint(module);

        // Precompute nounwind decisions while borrowing `module` immutably.
        type InvokeSite = (BlockId, InstId, BlockId, BlockId);
        let mut nounwind_cache: FxHashMap<FuncId, bool> = FxHashMap::default();
        let mut rewrites: Vec<(usize, Vec<InvokeSite>)> = Vec::new();

        for (fi, func) in module.functions.iter().enumerate() {
            let mut sites: Vec<InvokeSite> = Vec::new();
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let last_iid = func.blocks[bi].last_inst;
                if last_iid.is_invalid() {
                    continue;
                }
                let term = &func.insts[last_iid.index()];
                if term.op != Opcode::Invoke {
                    continue;
                }
                let ops = func.inst_raw_operands(term);
                if ops.len() < 2 {
                    continue;
                }
                let normal_bb = BlockId::new(ops[0]);
                let unwind_bb = BlockId::new(ops[1]);
                if !normal_bb.is_valid() || !unwind_bb.is_valid() || normal_bb == unwind_bb {
                    continue;
                }
                let Some(cd) = func.aux_calls.get(term.aux as usize) else {
                    continue;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    continue;
                };
                let is_nounwind = *nounwind_cache.entry(callee_id).or_insert_with(|| {
                    is_callee_guaranteed_nounwind(
                        module,
                        callee_id,
                        Some(&effects_arc),
                        &interposable_tainted,
                    )
                });
                if is_nounwind {
                    sites.push((bb, last_iid, normal_bb, unwind_bb));
                }
            }
            if !sites.is_empty() {
                rewrites.push((fi, sites));
            }
        }

        if rewrites.is_empty() {
            return Ok(if !elided_fids.is_empty() || !empty_folded_fids.is_empty() {
                PreservedAnalyses::FUNC_CACHES_MANAGED
            } else {
                PreservedAnalyses::ALL
            });
        }

        let mut any_blocks_pruned = false;
        let mut modified_fids: Vec<FuncId> = Vec::with_capacity(rewrites.len());

        for (fi, sites) in rewrites {
            let func = &mut module.functions[fi];
            for (bb, invoke_iid, normal_bb, unwind_bb) in sites {
                let old_inst = func.insts[invoke_iid.index()];
                let arg_words: Vec<u32> = func.inst_raw_operands(&old_inst)[2..].to_vec();
                let (call_ops_start, call_ops_len) = func.push_operands(&arg_words);

                // Convert `Invoke` -> `Call` in place so `old_inst.result`'s `def` remains valid
                // and `old_inst.aux` (`CallData`, including `target` and SEH `funclet`) is preserved.
                func.insts[invoke_iid.index()] = Inst {
                    op: Opcode::Call,
                    flags: old_inst.flags,
                    result: old_inst.result,
                    ops_start: call_ops_start,
                    ops_len: call_ops_len,
                    aux: old_inst.aux,
                };

                let (jmp_start, jmp_len) = func.push_operands(&[normal_bb.raw()]);
                func.append_inst(
                    bb,
                    Inst {
                        op: Opcode::Jump,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: jmp_start,
                        ops_len: jmp_len,
                        aux: 0,
                    },
                );

                remove_phi_incoming(func, unwind_bb, bb);
            }

            if prune_dead_blocks_and_eh_pads(func).is_some() {
                any_blocks_pruned = true;
            } else {
                func.recompute_cfg();
            }
            modified_fids.push(func.id);
        }

        for fid in modified_fids {
            analyses.func_cache(fid).invalidate(PreservedAnalyses::NONE);
        }

        if any_blocks_pruned || !elided_fids.is_empty() || !empty_folded_fids.is_empty() {
            // Dead blocks (e.g. orphaned `LandingPad`/`Resume` pads) were removed, so let
            // downstream passes lazily recompute `call_graph` and improved `nounwind` effects.
            Ok(PreservedAnalyses::FUNC_CACHES_MANAGED)
        } else {
            Ok(PreservedAnalyses::CALL_GRAPH
                .union(PreservedAnalyses::EFFECTS)
                .union(PreservedAnalyses::FUNC_CACHES_MANAGED))
        }
    }
}

/// Returns `true` for interposable symbol linkages whose definition may be replaced at link time.
#[inline]
pub fn is_interposable_linkage(linkage: Linkage) -> bool {
    matches!(
        linkage,
        Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
    )
}

/// Returns `true` for exact `core::panicking` non-unwinding symbols (plain or Rust v0/legacy mangled).
fn is_core_panicking_nounwind_symbol(name: &str) -> bool {
    let bare = name.strip_prefix('_').unwrap_or(name);
    if matches!(
        bare,
        "core::panicking::panic_in_cleanup"
            | "core::panicking::panic_nounwind"
            | "core::panicking::panic_nounwind_fmt"
            | "core::panicking::panic_cannot_unwind"
            | "std::process::abort"
            | "core::intrinsics::abort"
    ) {
        return true;
    }
    // Rust legacy (`_ZN...`) and v0 (`_R...`) mangled symbols under `core::panicking`
    // or `std::process::abort` / `core::intrinsics::abort`.
    let has_core_panicking = name.contains("4core9panicking");
    if has_core_panicking {
        return name.contains("16panic_in_cleanup")
            || name.contains("14panic_nounwind")
            || name.contains("18panic_nounwind_fmt")
            || name.contains("19panic_cannot_unwind");
    }
    (name.contains("3std7process5abort") || name.contains("4core10intrinsics5abort"))
        && !name.contains("test_")
}

/// Returns `true` for standard external C/Rust runtime symbols guaranteed never to unwind.
pub(crate) fn is_known_nounwind_symbol(name: &str) -> bool {
    if classify_allocator_symbol(name).is_some() {
        return true;
    }
    if matches!(
        name,
        "_Unwind_GetIP" | "__Unwind_GetIP" | "___chkstk_darwin" | "__chkstk_darwin"
    ) {
        return true;
    }
    let c_name = name.strip_prefix('_').unwrap_or(name);
    if matches!(
        c_name,
        "memcpy"
            | "memmove"
            | "memset"
            | "memcmp"
            | "memchr"
            | "memrchr"
            | "strchr"
            | "strrchr"
            | "strcmp"
            | "strncmp"
            | "strnlen"
            | "bcmp"
            | "bzero"
            | "bcopy"
            | "pthread_self"
            | "getpid"
            | "clock_gettime"
            | "mach_absolute_time"
            | "__rust_dealloc"
            | "__rust_alloc"
            | "__rust_realloc"
            | "__rust_alloc_zeroed"
            | "__rust_no_alloc_shim_is_unstable_v2"
            | "abort"
            | "free"
            | "malloc"
            | "calloc"
            | "realloc"
            | "strlen"
            | "panic_cannot_unwind"
            | "panic_in_cleanup"
    ) {
        return true;
    }
    is_core_panicking_nounwind_symbol(name)
}

/// Returns `true` if `fid` is provably `nounwind` for a direct call site.
///
/// Guards against interposable linkages (`WeakAny`, `LinkOnceAny`, `Common`) and
/// callers that can transitively invoke an interposable function without an `Invoke`.
/// For defined functions, relies strictly on body analysis (`effects`), never overriding
/// a negative body result via symbol-name heuristics.
pub(crate) fn is_callee_guaranteed_nounwind(
    module: &Module,
    fid: FuncId,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    interposable_tainted: &FxHashSet<FuncId>,
) -> bool {
    if let Some(callee) = module.defined_func(fid) {
        if is_interposable_linkage(callee.meta.linkage) || interposable_tainted.contains(&fid) {
            return false;
        }
        return effects.and_then(|m| m.get(&fid)).is_some_and(|s| s.nounwind);
    }
    if let Some(ext) = module.extern_func(fid) {
        if is_interposable_linkage(ext.linkage) {
            return false;
        }
        if effects.and_then(|m| m.get(&fid)).is_some_and(|s| s.nounwind) {
            return true;
        }
        return is_known_nounwind_symbol(&ext.name);
    }
    false
}

/// Computes all defined functions that are interposable or can reach an interposable
/// defined or external function via plain `Call`/`TailCall` edges (since `alias.rs`
/// initializes `nounwind = true` on interposable definitions and readonly C externs).
pub fn compute_interposable_unwind_taint(module: &Module) -> FxHashSet<FuncId> {
    let mut tainted: FxHashSet<FuncId> = FxHashSet::default();
    let mut worklist: VecDeque<FuncId> = VecDeque::new();
    for func in &module.functions {
        if is_interposable_linkage(func.meta.linkage) && tainted.insert(func.id) {
            worklist.push_back(func.id);
        }
    }
    for ext in &module.extern_funcs {
        if is_interposable_linkage(ext.linkage) && tainted.insert(ext.id) {
            worklist.push_back(ext.id);
        }
    }
    if tainted.is_empty() {
        return tainted;
    }

    let mut rev_plain_calls: FxHashMap<FuncId, Vec<FuncId>> = FxHashMap::default();
    for func in &module.functions {
        if func.aux_calls.is_empty() {
            continue;
        }
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let op = func.insts[iid.index()].op;
                if matches!(op, Opcode::Call | Opcode::TailCall)
                    && let Some(cd) = func.aux_calls.get(func.insts[iid.index()].aux as usize)
                    && let CallTarget::Direct(callee) = cd.target
                {
                    rev_plain_calls.entry(callee).or_default().push(func.id);
                }
            }
        }
    }

    while let Some(cur) = worklist.pop_front() {
        if let Some(callers) = rev_plain_calls.get(&cur) {
            for &caller in callers {
                if tainted.insert(caller) {
                    worklist.push_back(caller);
                }
            }
        }
    }
    tainted
}

#[inline]
fn func_has_invoke(func: &Function) -> bool {
    func.blocks.iter().any(|blk| {
        blk.last_inst.is_valid()
            && func
                .insts
                .get(blk.last_inst.index())
                .is_some_and(|inst| inst.op == Opcode::Invoke)
    })
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        FunctionMeta, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        Signature, TypeId, verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    use super::*;

    fn test_target() -> TargetSpec {
        TargetSpec::parse("aarch64-apple-darwin").unwrap()
    }

    fn count_op(func: &Function, op: Opcode) -> usize {
        (0..func.blocks.len())
            .map(|bi| {
                func.block_insts(BlockId::from_usize(bi))
                    .filter(|&iid| func.insts[iid.index()].op == op)
                    .count()
            })
            .sum()
    }

    #[test]
    fn rewrites_nounwind_invoke_prunes_lpad_and_clears_personality() {
        let mut mb = ModuleBuilder::new(test_target());
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let leaf = mb.declare_function(
            "nounwind_leaf",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(leaf);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r = fb.add(x, c1);
            fb.ret(&[r]);
            fb.finish();
        }
        let mut meta = FunctionMeta::new(test_target().features);
        meta.personality = Some(pers);
        let caller = mb.declare_function_with_meta(
            "caller",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let entry = fb.create_block();
            let normal = fb.create_block();
            let unwind = fb.create_block();
            fb.switch_to_block(entry);
            let (_, res) = fb.invoke(leaf, &[x], TypeId::I64, normal, unwind, None, None);
            let res = res.unwrap();
            fb.switch_to_block(normal);
            fb.ret(&[res]);
            fb.switch_to_block(unwind);
            let (_, lp) = fb.landingpad(TypeId::PTR, pers, true, Vec::new());
            fb.resume(lp);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Default, test_target());
        let mut cache = AnalysisCache::new();
        InvokeToCallPass
            .run(&mut module, &cfg, &mut cache, None)
            .unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(caller).unwrap();
        assert_eq!(count_op(f, Opcode::Invoke), 0);
        assert_eq!(count_op(f, Opcode::Call), 1);
        assert_eq!(count_op(f, Opcode::LandingPad), 0);
        assert_eq!(f.meta.personality, None);

        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let out = interp.run(caller, &[InterpValue::i64(41)]).unwrap();
        assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::i64(42)]));
    }

    #[test]
    fn rewrites_known_nounwind_runtime_externs() {
        let mut mb = ModuleBuilder::new(test_target());
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let dealloc = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let panic_cleanup = mb.declare_extern(
            "_RNvNtCs1234_4core9panicking16panic_in_cleanup",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );

        let mut meta = FunctionMeta::new(test_target().features);
        meta.personality = Some(pers);
        let caller = mb.declare_function_with_meta(
            "caller_rt",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(caller);
            let p = fb.param(0);
            let entry = fb.create_block();
            let mid = fb.create_block();
            let done = fb.create_block();
            let unwind = fb.create_block();
            fb.switch_to_block(entry);
            let sz = fb.const_int(TypeId::I64, 8);
            let al = fb.const_int(TypeId::I64, 8);
            fb.invoke(dealloc, &[p, sz, al], TypeId::VOID, mid, unwind, None, None);
            fb.switch_to_block(mid);
            fb.invoke(panic_cleanup, &[], TypeId::VOID, done, unwind, None, None);
            fb.switch_to_block(done);
            fb.ret(&[]);
            fb.switch_to_block(unwind);
            let (_, lp) = fb.landingpad(TypeId::PTR, pers, true, Vec::new());
            fb.resume(lp);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        let mut cache = AnalysisCache::new();
        InvokeToCallPass
            .run(&mut module, &cfg, &mut cache, None)
            .unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(caller).unwrap();
        assert_eq!(count_op(f, Opcode::Invoke), 0);
        assert_eq!(count_op(f, Opcode::Call), 2);
        assert_eq!(count_op(f, Opcode::LandingPad), 0);
        assert_eq!(f.meta.personality, None);
    }

    #[test]
    fn preserves_invoke_for_unwinding_and_interposable_callees() {
        let mut mb = ModuleBuilder::new(test_target());
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let may_unwind = mb.declare_extern(
            "some_external_fn",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let mut weak_meta = FunctionMeta::new(test_target().features);
        weak_meta.linkage = Linkage::WeakAny;
        let weak_callee = mb.declare_function_with_meta(
            "weak_callee",
            Signature::new(vec![], vec![], CallingConv::Rust),
            weak_meta,
        );
        {
            let mut fb = mb.build_function(weak_callee);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }
        let wrapper_calls_weak = mb.declare_function(
            "wrapper_calls_weak",
            vec![],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(wrapper_calls_weak);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(weak_callee, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let mut meta = FunctionMeta::new(test_target().features);
        meta.personality = Some(pers);
        let caller = mb.declare_function_with_meta(
            "caller_neg",
            Signature::new(vec![], vec![], CallingConv::Rust),
            meta,
        );
        {
            let mut fb = mb.build_function(caller);
            let entry = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let done = fb.create_block();
            let unwind = fb.create_block();
            fb.switch_to_block(entry);
            fb.invoke(may_unwind, &[], TypeId::VOID, b1, unwind, None, None);
            fb.switch_to_block(b1);
            fb.invoke(weak_callee, &[], TypeId::VOID, b2, unwind, None, None);
            fb.switch_to_block(b2);
            fb.invoke(wrapper_calls_weak, &[], TypeId::VOID, done, unwind, None, None);
            fb.switch_to_block(done);
            fb.ret(&[]);
            fb.switch_to_block(unwind);
            let (_, lp) = fb.landingpad(TypeId::PTR, pers, true, Vec::new());
            fb.resume(lp);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        let mut cache = AnalysisCache::new();
        InvokeToCallPass
            .run(&mut module, &cfg, &mut cache, None)
            .unwrap();
        verify_module(&module).unwrap();

        let f = module.defined_func(caller).unwrap();
        assert_eq!(count_op(f, Opcode::Invoke), 3);
        assert_eq!(count_op(f, Opcode::Call), 0);
        assert_eq!(count_op(f, Opcode::LandingPad), 1);
        assert_eq!(f.meta.personality, Some(pers));
    }

    #[test]
    fn rewrites_cross_partition_extern_nounwind_and_rejects_interposable_externs() {
        use std::sync::Arc;

        let mut mb = ModuleBuilder::new(test_target());
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let cross_nw = mb.declare_extern(
            "cross_nw_ext",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let weak_ext = mb.declare_extern(
            "weak_nw_ext",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let linkonce_ext = mb.declare_extern(
            "linkonce_any_nw_ext",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let wrapper = mb.declare_function(
            "calls_cross_nw",
            vec![],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(wrapper);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(cross_nw, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let mut meta_all = FunctionMeta::new(test_target().features);
        meta_all.personality = Some(pers);
        let caller_nw = mb.declare_function_with_meta(
            "caller_only_cross_nw",
            Signature::new(vec![], vec![], CallingConv::Rust),
            meta_all.clone(),
        );
        {
            let mut fb = mb.build_function(caller_nw);
            let entry = fb.create_block();
            let mid = fb.create_block();
            let done = fb.create_block();
            let unwind = fb.create_block();
            fb.switch_to_block(entry);
            fb.invoke(cross_nw, &[], TypeId::VOID, mid, unwind, None, None);
            fb.switch_to_block(mid);
            fb.invoke(wrapper, &[], TypeId::VOID, done, unwind, None, None);
            fb.switch_to_block(done);
            fb.ret(&[]);
            fb.switch_to_block(unwind);
            let (_, lp) = fb.landingpad(TypeId::PTR, pers, true, Vec::new());
            fb.resume(lp);
            fb.finish();
        }

        let caller_mixed = mb.declare_function_with_meta(
            "caller_mixed",
            Signature::new(vec![], vec![], CallingConv::Rust),
            meta_all,
        );
        {
            let mut fb = mb.build_function(caller_mixed);
            let entry = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let done = fb.create_block();
            let unwind = fb.create_block();
            fb.switch_to_block(entry);
            fb.invoke(cross_nw, &[], TypeId::VOID, b1, unwind, None, None);
            fb.switch_to_block(b1);
            fb.invoke(weak_ext, &[], TypeId::VOID, b2, unwind, None, None);
            fb.switch_to_block(b2);
            fb.invoke(linkonce_ext, &[], TypeId::VOID, done, unwind, None, None);
            fb.switch_to_block(done);
            fb.ret(&[]);
            fb.switch_to_block(unwind);
            let (_, lp) = fb.landingpad(TypeId::PTR, pers, true, Vec::new());
            fb.resume(lp);
            fb.finish();
        }

        let mut module = mb.finish();
        for ext in &mut module.extern_funcs {
            if ext.id == weak_ext {
                ext.linkage = Linkage::WeakAny;
            } else if ext.id == linkonce_ext {
                ext.linkage = Linkage::LinkOnceAny;
            }
        }
        verify_module(&module).unwrap();

        let mut ext_nw: FxHashSet<String> = FxHashSet::default();
        ext_nw.insert("cross_nw_ext".to_owned());
        ext_nw.insert("weak_nw_ext".to_owned());
        ext_nw.insert("linkonce_any_nw_ext".to_owned());

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        cfg.extern_nounwind = Some(Arc::new(ext_nw));
        let mut cache = AnalysisCache::new();
        InvokeToCallPass
            .run(&mut module, &cfg, &mut cache, None)
            .unwrap();
        verify_module(&module).unwrap();

        let f_nw = module.defined_func(caller_nw).unwrap();
        assert_eq!(count_op(f_nw, Opcode::Invoke), 0);
        assert_eq!(count_op(f_nw, Opcode::Call), 2);
        assert_eq!(count_op(f_nw, Opcode::LandingPad), 0);
        assert_eq!(f_nw.meta.personality, None);

        let f_mix = module.defined_func(caller_mixed).unwrap();
        assert_eq!(count_op(f_mix, Opcode::Invoke), 2);
        assert_eq!(count_op(f_mix, Opcode::Call), 1);
        assert_eq!(count_op(f_mix, Opcode::LandingPad), 1);
        assert_eq!(f_mix.meta.personality, Some(pers));
    }
}
