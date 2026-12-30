//! Closed-world post-monomorphization Rapid Type Analysis (RTA) for [`crate::test_graph`].
//!
//! Resolves `dyn Trait` virtual calls, `DropGlue(dyn Trait)`, `fn(...)` function-pointer
//! calls, and stdlib generics instantiated with `fn(...)`/`dyn Trait` against the exact
//! closed set of monomorphized functions, vtable coercions, and address-taken functions in
//! the `--test` binary. Fails closed (`opaque_hazard`) on `transmute` to `fn`/`dyn`,
//! foreign FFI calls, or non-pure inline assembly.

use rustc_ast::InlineAsmOptions;
use rustc_hash::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_middle::mir::interpret::GlobalAlloc;
use rustc_middle::mir::{CastKind, InlineAsmOperand, Rvalue, StatementKind, TerminatorKind};
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::{self, Instance, InstanceKind, Ty, TyCtxt, TypingEnv};

use crate::test_graph_crates::is_stdlib_crate;

/// Normalized erased signature key matching compatible `fn(...)` and closure targets.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FnSigKey {
    inputs: Vec<String>,
    output: String,
}

pub(crate) struct RtaIndex {
    /// Concrete monomorphized impl methods keyed by trait-item `DefId`.
    pub(crate) trait_item_impls: FxHashMap<DefId, Vec<usize>>,
    /// All concrete monomorphized impl methods keyed by trait `DefId`.
    pub(crate) trait_methods: FxHashMap<DefId, Vec<usize>>,
    /// `DropGlue(concrete_ty)` node indices coerced to `dyn Trait` (keyed by principal trait).
    pub(crate) unsize_drop_targets: FxHashMap<Option<DefId>, Vec<usize>>,
    /// Call target node indices (closures / fn-defs) coerced to `dyn Trait` (e.g. `dyn Fn`).
    pub(crate) unsize_callable_targets: FxHashMap<Option<DefId>, Vec<usize>>,
    /// Address-taken function node indices keyed by erased signature.
    pub(crate) fn_ptr_targets: FxHashMap<FnSigKey, Vec<usize>>,
    /// Set if any MIR body in the crate transmutes into a `FnPtr` or `Dynamic` type.
    pub(crate) has_transmute_indirect: bool,
}

pub(crate) fn ty_contains_dynamic<'tcx>(ty: Ty<'tcx>, depth: usize) -> bool {
    if depth > 16 {
        return true;
    }
    match *ty.kind() {
        ty::Dynamic(..) => true,
        ty::Closure(_, args) => ty_contains_dynamic(args.as_closure().tupled_upvars_ty(), depth + 1),
        ty::Coroutine(_, args) => {
            ty_contains_dynamic(args.as_coroutine().tupled_upvars_ty(), depth + 1)
        }
        ty::CoroutineClosure(_, args) => {
            ty_contains_dynamic(args.as_coroutine_closure().tupled_upvars_ty(), depth + 1)
        }
        ty::Ref(_, inner, _) | ty::RawPtr(inner, _) | ty::Slice(inner) | ty::Array(inner, _) => {
            ty_contains_dynamic(inner, depth + 1)
        }
        ty::Tuple(elems) => elems.iter().any(|t| ty_contains_dynamic(t, depth + 1)),
        ty::Adt(_, args) => args.types().any(|t| ty_contains_dynamic(t, depth + 1)),
        _ => false,
    }
}

pub(crate) fn is_pure_nomem_nostack_mir_asm<'tcx>(
    options: InlineAsmOptions,
    operands: &[InlineAsmOperand<'tcx>],
) -> bool {
    options.contains(InlineAsmOptions::PURE | InlineAsmOptions::NOMEM | InlineAsmOptions::NOSTACK)
        && operands
            .iter()
            .all(|op| !matches!(op, InlineAsmOperand::SymFn { .. } | InlineAsmOperand::SymStatic { .. }))
}

fn format_erased_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> String {
    let erased = tcx.erase_and_anonymize_regions(ty);
    rustc_middle::ty::print::with_no_trimmed_paths!(format!("{erased}"))
}

fn sig_key_from_tys<'tcx>(tcx: TyCtxt<'tcx>, inputs: &[Ty<'tcx>], output: Ty<'tcx>) -> FnSigKey {
    FnSigKey {
        inputs: inputs.iter().map(|&t| format_erased_ty(tcx, t)).collect(),
        output: format_erased_ty(tcx, output),
    }
}

fn sig_key_from_poly_sig<'tcx>(tcx: TyCtxt<'tcx>, poly: ty::PolyFnSig<'tcx>) -> FnSigKey {
    let erased = tcx.instantiate_bound_regions_with_erased(poly);
    sig_key_from_tys(tcx, erased.inputs(), erased.output())
}

fn sig_key_for_instance<'tcx>(tcx: TyCtxt<'tcx>, inst: Instance<'tcx>) -> Option<FnSigKey> {
    let env = TypingEnv::fully_monomorphized();
    match inst.def {
        InstanceKind::Item(did)
        | InstanceKind::Shim(ty::ShimKind::Reify(did, _) | ty::ShimKind::VTable(did)) => {
            match tcx.def_kind(did) {
                DefKind::Fn | DefKind::AssocFn => {
                    let raw = tcx.fn_sig(did).instantiate(tcx, inst.args);
                    let norm = tcx.normalize_erasing_regions(env, raw);
                    let erased = tcx.instantiate_bound_regions_with_erased(norm);
                    Some(sig_key_from_tys(tcx, erased.inputs(), erased.output()))
                }
                DefKind::Closure => {
                    let raw = inst.args.as_closure().sig();
                    let erased = tcx.instantiate_bound_regions_with_erased(raw);
                    let inputs = match erased.inputs().first().map(|t| t.kind()) {
                        Some(ty::Tuple(elems)) => {
                            elems.iter().map(|t| format_erased_ty(tcx, t)).collect()
                        }
                        _ => erased.inputs().iter().map(|&t| format_erased_ty(tcx, t)).collect(),
                    };
                    Some(FnSigKey {
                        inputs,
                        output: format_erased_ty(tcx, erased.output()),
                    })
                }
                _ => None,
            }
        }
        InstanceKind::Shim(ty::ShimKind::ClosureOnce { .. }) => {
            let first = inst.args.types().next()?;
            let ty::Closure(_, cargs) = *first.kind() else {
                return None;
            };
            let raw = cargs.as_closure().sig();
            let erased = tcx.instantiate_bound_regions_with_erased(raw);
            let inputs = match erased.inputs().first().map(|t| t.kind()) {
                Some(ty::Tuple(elems)) => elems.iter().map(|t| format_erased_ty(tcx, t)).collect(),
                _ => erased.inputs().iter().map(|&t| format_erased_ty(tcx, t)).collect(),
            };
            Some(FnSigKey {
                inputs,
                output: format_erased_ty(tcx, erased.output()),
            })
        }
        _ => None,
    }
}

fn peel_unsize_pair<'tcx>(mut src: Ty<'tcx>, mut dst: Ty<'tcx>, depth: usize) -> Option<(Ty<'tcx>, Option<DefId>)> {
    if depth > 8 {
        return None;
    }
    loop {
        if let ty::Dynamic(preds, ..) = *dst.kind() {
            return Some((src, preds.principal_def_id()));
        }
        match (src.kind(), dst.kind()) {
            (ty::Ref(_, s, _), ty::Ref(_, d, _)) | (ty::RawPtr(s, _), ty::RawPtr(d, _)) => {
                src = *s;
                dst = *d;
            }
            (ty::Adt(s_adt, s_args), ty::Adt(d_adt, d_args)) if s_adt.did() == d_adt.did() => {
                let mut found = None;
                for (st, dt) in s_args.types().zip(d_args.types()) {
                    if st != dt {
                        found = peel_unsize_pair(st, dt, depth + 1);
                        if found.is_some() {
                            break;
                        }
                    }
                }
                return found;
            }
            _ => return None,
        }
    }
}

fn collect_ty_indirects<'tcx>(
    ty: Ty<'tcx>,
    out_fnptrs: &mut Vec<ty::PolyFnSig<'tcx>>,
    out_dyns: &mut Vec<Option<DefId>>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    match *ty.kind() {
        ty::FnPtr(sig_tys, hdr) => out_fnptrs.push(sig_tys.with(hdr)),
        ty::Dynamic(preds, ..) => out_dyns.push(preds.principal_def_id()),
        ty::Closure(_, args) => {
            collect_ty_indirects(args.as_closure().tupled_upvars_ty(), out_fnptrs, out_dyns, depth + 1);
        }
        ty::Coroutine(_, args) => {
            collect_ty_indirects(args.as_coroutine().tupled_upvars_ty(), out_fnptrs, out_dyns, depth + 1);
        }
        ty::CoroutineClosure(_, args) => {
            collect_ty_indirects(
                args.as_coroutine_closure().tupled_upvars_ty(),
                out_fnptrs,
                out_dyns,
                depth + 1,
            );
        }
        ty::Ref(_, inner, _) | ty::RawPtr(inner, _) | ty::Slice(inner) | ty::Array(inner, _) => {
            collect_ty_indirects(inner, out_fnptrs, out_dyns, depth + 1);
        }
        ty::Tuple(elems) => {
            for t in elems {
                collect_ty_indirects(t, out_fnptrs, out_dyns, depth + 1);
            }
        }
        ty::Adt(_, args) => {
            for t in args.types() {
                collect_ty_indirects(t, out_fnptrs, out_dyns, depth + 1);
            }
        }
        _ => {}
    }
}

impl RtaIndex {
    pub(crate) fn build<'tcx>(
        tcx: TyCtxt<'tcx>,
        nodes: &[Instance<'tcx>],
        inst_to_id: &FxHashMap<Instance<'tcx>, usize>,
        by_def: &FxHashMap<DefId, Vec<usize>>,
        statics: &[DefId],
    ) -> Self {
        let mut trait_item_impls: FxHashMap<DefId, Vec<usize>> = FxHashMap::default();
        let mut trait_methods: FxHashMap<DefId, Vec<usize>> = FxHashMap::default();
        let mut unsize_drop_targets: FxHashMap<Option<DefId>, Vec<usize>> = FxHashMap::default();
        let mut unsize_callable_targets: FxHashMap<Option<DefId>, Vec<usize>> = FxHashMap::default();
        let mut fn_ptr_targets: FxHashMap<FnSigKey, Vec<usize>> = FxHashMap::default();
        let mut drop_glue_by_ty: FxHashMap<Ty<'tcx>, usize> = FxHashMap::default();
        let mut has_transmute_indirect = false;

        for (idx, &inst) in nodes.iter().enumerate() {
            match inst.def {
                InstanceKind::Shim(ty::ShimKind::DropGlue(_, Some(ty))) => {
                    drop_glue_by_ty.insert(tcx.erase_and_anonymize_regions(ty), idx);
                }
                InstanceKind::Item(did)
                | InstanceKind::Shim(ty::ShimKind::VTable(did) | ty::ShimKind::Reify(did, _)) => {
                    if let Some(trait_item) = tcx.trait_item_of(did) {
                        trait_item_impls.entry(trait_item).or_default().push(idx);
                        let trait_did = tcx.parent(trait_item);
                        trait_methods.entry(trait_did).or_default().push(idx);
                    }
                    if matches!(inst.def, InstanceKind::Shim(ty::ShimKind::Reify(..)))
                        && let Some(key) = sig_key_for_instance(tcx, inst)
                    {
                        fn_ptr_targets.entry(key).or_default().push(idx);
                    }
                }
                InstanceKind::Shim(ty::ShimKind::ClosureOnce { .. }) => {
                    if let Some(key) = sig_key_for_instance(tcx, inst) {
                        fn_ptr_targets.entry(key).or_default().push(idx);
                    }
                }
                _ => {}
            }
        }

        let env = TypingEnv::fully_monomorphized();
        let mut record_unsize = |concrete_ty: Ty<'tcx>, principal: Option<DefId>| {
            let erased = tcx.erase_and_anonymize_regions(concrete_ty);
            if let Some(&dg_idx) = drop_glue_by_ty.get(&erased) {
                unsize_drop_targets.entry(principal).or_default().push(dg_idx);
            }
            match *erased.kind() {
                ty::Closure(cid, _) | ty::FnDef(cid, _) => {
                    if let Some(ids) = by_def.get(&cid) {
                        unsize_callable_targets.entry(principal).or_default().extend(ids.iter().copied());
                    }
                }
                _ => {}
            }
        };

        // Scan MIR of monomorphized items for ReifyFnPointer, ClosureFnPointer, Unsize, and transmute.
        for &inst in nodes {
            let InstanceKind::Item(did) = inst.def else { continue };
            if !tcx.is_mir_available(did) {
                continue;
            }
            let body = tcx.instance_mir(inst.def);
            for bb in body.basic_blocks.iter() {
                for stmt in &bb.statements {
                    let StatementKind::Assign(assign) = &stmt.kind else {
                        continue;
                    };
                    let (_, Rvalue::Cast(kind, operand, dst_ty)) = &**assign else {
                        continue;
                    };
                    let Ok(norm_dst) = inst.try_instantiate_mir_and_normalize_erasing_regions(
                        tcx,
                        env,
                        ty::EarlyBinder::bind(tcx, *dst_ty),
                    ) else {
                        continue;
                    };
                    match kind {
                        CastKind::Transmute => {
                            if !is_stdlib_crate(tcx, did.krate)
                                && (ty_contains_dynamic(norm_dst, 0)
                                    || crate::test_graph::ty_contains_fnptr_or_dynamic(norm_dst, 0))
                            {
                                has_transmute_indirect = true;
                            }
                        }
                        CastKind::PointerCoercion(
                            PointerCoercion::ReifyFnPointer(_)
                            | PointerCoercion::ClosureFnPointer(_)
                            | PointerCoercion::UnsafeFnPointer,
                            _,
                        ) => {
                            let raw_src = operand.ty(&body.local_decls, tcx);
                            if let Ok(norm_src) =
                                inst.try_instantiate_mir_and_normalize_erasing_regions(
                                    tcx,
                                    env,
                                    ty::EarlyBinder::bind(tcx, raw_src),
                                )
                            {
                                match *norm_src.kind() {
                                    ty::FnDef(f_did, f_args) => {
                                        let f_args = tcx.instantiate_bound_regions_with_erased(f_args);
                                        if let Ok(Some(resolved)) =
                                            Instance::try_resolve(tcx, env, f_did, f_args)
                                            && let Some(&target_idx) = inst_to_id.get(&resolved)
                                            && let Some(key) = sig_key_for_instance(tcx, resolved)
                                        {
                                            fn_ptr_targets.entry(key).or_default().push(target_idx);
                                        }
                                    }
                                    ty::Closure(c_did, _) => {
                                        if let Some(ids) = by_def.get(&c_did) {
                                            for &cid_idx in ids {
                                                if let Some(key) = sig_key_for_instance(tcx, nodes[cid_idx]) {
                                                    fn_ptr_targets.entry(key).or_default().push(cid_idx);
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        CastKind::PointerCoercion(PointerCoercion::Unsize, _) => {
                            let raw_src = operand.ty(&body.local_decls, tcx);
                            if let Ok(norm_src) =
                                inst.try_instantiate_mir_and_normalize_erasing_regions(
                                    tcx,
                                    env,
                                    ty::EarlyBinder::bind(tcx, raw_src),
                                )
                                && let Some((concrete, principal)) =
                                    peel_unsize_pair(norm_src, norm_dst, 0)
                            {
                                record_unsize(concrete, principal);
                            }
                        }
                        _ => {}
                    }
                }
                if !is_stdlib_crate(tcx, did.krate)
                    && let TerminatorKind::Call { func, destination, .. } = &bb.terminator().kind
                {
                    let raw_func = func.ty(&body.local_decls, tcx);
                    if let Ok(ty::FnDef(callee_did, _)) = inst
                        .try_instantiate_mir_and_normalize_erasing_regions(
                            tcx,
                            env,
                            ty::EarlyBinder::bind(tcx, raw_func),
                        )
                        .map(|t| *t.kind())
                        && tcx.opt_item_name(callee_did).is_some_and(|n| {
                            matches!(n.as_str(), "transmute" | "transmute_copy")
                        })
                    {
                        let raw_dst = destination.ty(&body.local_decls, tcx).ty;
                        if let Ok(norm_dst) = inst.try_instantiate_mir_and_normalize_erasing_regions(
                            tcx,
                            env,
                            ty::EarlyBinder::bind(tcx, raw_dst),
                        ) && crate::test_graph::ty_contains_fnptr_or_dynamic(norm_dst, 0)
                        {
                            has_transmute_indirect = true;
                        }
                    }
                }
            }
        }

        // Also index functions and vtables stored in static initializers (e.g. `LazyLock`).
        let mut seen_allocs = FxHashSet::default();
        for &sdid in statics {
            if let Ok(alloc) = tcx.eval_static_initializer(sdid) {
                let mut stack = vec![alloc];
                while let Some(cur) = stack.pop() {
                    for &(_, prov) in cur.inner().provenance().ptrs().iter() {
                        let aid = prov.alloc_id();
                        if !seen_allocs.insert(aid) {
                            continue;
                        }
                        match tcx.global_alloc(aid) {
                            GlobalAlloc::Function { instance } => {
                                if let Some(&idx) = inst_to_id.get(&instance)
                                    && let Some(key) = sig_key_for_instance(tcx, instance)
                                {
                                    fn_ptr_targets.entry(key).or_default().push(idx);
                                }
                            }
                            GlobalAlloc::VTable(concrete, dyn_ty) => {
                                record_unsize(concrete, dyn_ty.principal_def_id());
                            }
                            GlobalAlloc::Memory(sub) => stack.push(sub),
                            GlobalAlloc::Static(_) | GlobalAlloc::TypeId { .. } => {}
                        }
                    }
                }
            }
        }

        for list in trait_item_impls
            .values_mut()
            .chain(trait_methods.values_mut())
            .chain(unsize_drop_targets.values_mut())
            .chain(unsize_callable_targets.values_mut())
            .chain(fn_ptr_targets.values_mut())
        {
            list.sort_unstable();
            list.dedup();
        }

        Self {
            trait_item_impls,
            trait_methods,
            unsize_drop_targets,
            unsize_callable_targets,
            fn_ptr_targets,
            has_transmute_indirect,
        }
    }

    /// Resolves indirect/virtual/drop-glue dispatch edges for `inst` into `out_fn_nodes`.
    /// Returns `true` when soundly resolved, or `false` to fail closed (`opaque_hazard`).
    pub(crate) fn resolve_node_indirects<'tcx>(
        &self,
        tcx: TyCtxt<'tcx>,
        inst: Instance<'tcx>,
        out_fn_nodes: &mut Vec<usize>,
    ) -> bool {
        let env = TypingEnv::fully_monomorphized();
        let add_fnptr_targets = |poly_sig: ty::PolyFnSig<'tcx>, out: &mut Vec<usize>| -> bool {
            if self.has_transmute_indirect {
                return false;
            }
            let key = sig_key_from_poly_sig(tcx, poly_sig);
            if let Some(targets) = self.fn_ptr_targets.get(&key) {
                out.extend(targets.iter().copied());
            }
            true
        };
        let add_virtual_targets = |trait_item_did: DefId, out: &mut Vec<usize>| -> bool {
            if self.has_transmute_indirect {
                return false;
            }
            if let Some(targets) = self.trait_item_impls.get(&trait_item_did) {
                out.extend(targets.iter().copied());
            }
            let trait_did = tcx.parent(trait_item_did);
            if let Some(targets) = self.unsize_callable_targets.get(&Some(trait_did)) {
                out.extend(targets.iter().copied());
            }
            true
        };
        let add_dyn_targets = |principal: Option<DefId>, include_drops: bool, out: &mut Vec<usize>| -> bool {
            if self.has_transmute_indirect {
                return false;
            }
            if let Some(trait_did) = principal
                && let Some(targets) = self.trait_methods.get(&trait_did)
            {
                out.extend(targets.iter().copied());
            }
            if let Some(targets) = self.unsize_callable_targets.get(&principal) {
                out.extend(targets.iter().copied());
            }
            if include_drops
                && let Some(targets) = self.unsize_drop_targets.get(&principal)
            {
                out.extend(targets.iter().copied());
            }
            true
        };

        match inst.def {
            InstanceKind::Virtual(trait_item_did, _) => {
                return add_virtual_targets(trait_item_did, out_fn_nodes);
            }
            InstanceKind::Shim(ty::ShimKind::FnPtr(_, fn_ty)) => {
                if let ty::FnPtr(sig_tys, hdr) = *fn_ty.kind() {
                    return add_fnptr_targets(sig_tys.with(hdr), out_fn_nodes);
                }
                return !crate::test_graph::ty_contains_fnptr_or_dynamic(fn_ty, 0);
            }
            InstanceKind::Shim(ty::ShimKind::DropGlue(_, Some(ty))) => {
                // Dropping a `fn(...)` pointer is a no-op; only `dyn Trait` has dynamic drop.
                if !ty_contains_dynamic(ty, 0) {
                    return true;
                }
                let mut fnptrs = Vec::new();
                let mut dyns = Vec::new();
                collect_ty_indirects(ty, &mut fnptrs, &mut dyns, 0);
                for principal in dyns {
                    if !add_dyn_targets(principal, true, out_fn_nodes) {
                        return false;
                    }
                }
                return true;
            }
            InstanceKind::Shim(..) => {
                let mut fnptrs = Vec::new();
                let mut dyns = Vec::new();
                for t in inst.args.types() {
                    collect_ty_indirects(t, &mut fnptrs, &mut dyns, 0);
                }
                for sig in fnptrs {
                    if !add_fnptr_targets(sig, out_fn_nodes) {
                        return false;
                    }
                }
                for principal in dyns {
                    if !add_dyn_targets(principal, true, out_fn_nodes) {
                        return false;
                    }
                }
                return true;
            }
            InstanceKind::Item(did) => {
                if is_stdlib_crate(tcx, did.krate) {
                    if tcx.def_kind(did) == DefKind::Closure {
                        return true;
                    }
                    let mut fnptrs = Vec::new();
                    let mut dyns = Vec::new();
                    for t in inst.args.types() {
                        collect_ty_indirects(t, &mut fnptrs, &mut dyns, 0);
                    }
                    if fnptrs.is_empty() && dyns.is_empty() {
                        return true;
                    }
                    // Zero-call stdlib helpers like `UnsafeCell::get` or `Result::is_err`
                    // do not invoke anything through `FnPtr`/`Dynamic` type args.
                    if tcx.is_mir_available(did) {
                        let body = tcx.instance_mir(inst.def);
                        let has_any_call = body.basic_blocks.iter().any(|bb| {
                            matches!(
                                bb.terminator().kind,
                                TerminatorKind::Call { .. }
                                    | TerminatorKind::TailCall { .. }
                                    | TerminatorKind::InlineAsm { .. }
                            )
                        });
                        if !has_any_call {
                            return true;
                        }
                    }
                    for sig in fnptrs {
                        if !add_fnptr_targets(sig, out_fn_nodes) {
                            return false;
                        }
                    }
                    for principal in dyns {
                        if !add_dyn_targets(principal, true, out_fn_nodes) {
                            return false;
                        }
                    }
                    return true;
                }
                if !tcx.is_mir_available(did) {
                    return true;
                }
            }
            _ => return true,
        }

        let body = tcx.instance_mir(inst.def);
        for bb in body.basic_blocks.iter() {
            match &bb.terminator().kind {
                TerminatorKind::Call { func, .. } | TerminatorKind::TailCall { func, .. } => {
                    let raw_ty = func.ty(&body.local_decls, tcx);
                    let Ok(call_ty) = inst.try_instantiate_mir_and_normalize_erasing_regions(
                        tcx,
                        env,
                        ty::EarlyBinder::bind(tcx, raw_ty),
                    ) else {
                        return false;
                    };
                    match *call_ty.kind() {
                        ty::FnPtr(sig_tys, hdr) => {
                            if !add_fnptr_targets(sig_tys.with(hdr), out_fn_nodes) {
                                return false;
                            }
                        }
                        ty::FnDef(callee_did, callee_args) => {
                            let args = tcx.instantiate_bound_regions_with_erased(callee_args);
                            if let Ok(Some(resolved)) =
                                Instance::try_resolve(tcx, env, callee_did, args)
                            {
                                match resolved.def {
                                    InstanceKind::Virtual(trait_item_did, _) => {
                                        if !add_virtual_targets(trait_item_did, out_fn_nodes) {
                                            return false;
                                        }
                                    }
                                    InstanceKind::Shim(ty::ShimKind::FnPtr(_, fn_ty)) => {
                                        if let ty::FnPtr(sig_tys, hdr) = *fn_ty.kind()
                                            && !add_fnptr_targets(sig_tys.with(hdr), out_fn_nodes)
                                        {
                                            return false;
                                        }
                                    }
                                    _ => {}
                                }
                            } else if !is_stdlib_crate(tcx, callee_did.krate) {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
                TerminatorKind::InlineAsm { options, operands, .. } => {
                    if !is_pure_nomem_nostack_mir_asm(*options, operands) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }
}
