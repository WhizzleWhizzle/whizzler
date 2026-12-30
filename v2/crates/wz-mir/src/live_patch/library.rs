//! A workspace patch is compiled in the defining crate. The archive ABI
//! authorizes the edit and the separately pinned executable authorizes use
//! of its linked dispatch entry. Never relabel an archive as an executable.
use super::*;
use crate::rustc_compat::CrateType;

fn reject(why: &str) -> DeltaFallbackReason {
    DeltaFallbackReason::EmitFailed(format!("live-patch ineligible: workspace {why}"))
}

pub(crate) fn is_live_direct_ty(tcx: TyCtxt<'_>, t: ty::Ty<'_>) -> bool {
    if t.is_unit()
        || matches!(
            t.kind(),
            ty::Int(_) | ty::Uint(_) | ty::Bool | ty::Char | ty::Float(_)
        )
    {
        return true;
    }
    if let ty::Ref(re, inner, hir::Mutability::Not) = *t.kind()
        && inner.is_str()
        && matches!(re.kind(), ty::ReStatic)
    {
        return true;
    }
    if let ty::Adt(adt, args) = *t.kind()
        && args.is_empty()
        && tcx.crate_name(adt.did().krate).as_str() == "alloc"
        && tcx
            .opt_item_name(adt.did())
            .is_some_and(|n| n.as_str() == "String")
    {
        return true;
    }
    false
}

pub(super) fn image<'tcx>(
    tcx: TyCtxt<'tcx>,
    owner: &DeltaAbiFingerprint,
    binary: &Path,
    roots: &[Instance<'tcx>],
    widened: bool,
    additions: &HashSet<LocalDefId>,
) -> Result<Option<DeltaAbiFingerprint>, DeltaFallbackReason> {
    if tcx.crate_types() == [CrateType::Executable] {
        return Ok(None);
    }
    if tcx.crate_types() != [CrateType::Rlib] || widened {
        return Err(reject("requires a direct, unchanged library interface"));
    }
    if roots.is_empty() || roots.len() > MAX_BOUNDARIES {
        return Err(reject("requires between 1 and 8 library entries"));
    }
    for &def in additions {
        if tcx.def_kind(def) != DefKind::Fn
            || tcx.visibility(def).is_public()
            || tcx.generics_of(def).requires_monomorphization(tcx)
            || tcx.is_const_fn(def)
            || tcx.asyncness(def).is_async()
        {
            return Err(reject("only private non-generic helper additions are allowed"));
        }
    }
    let [archive] = owner.artifacts.as_slice() else {
        return Err(reject("requires a single bound archive"));
    };
    if archive.path.extension().is_none_or(|ext| ext != "rlib") {
        return Err(reject("missing bound archive"));
    }
    owner.verify_artifacts().map_err(DeltaFallbackReason::BaselineUnavailable)?;
    let exe = DeltaAbiFingerprint::load_from_path(&binary.with_added_extension("whizzler-abi"))
        .map_err(DeltaFallbackReason::BaselineUnavailable)?;
    if owner.schema_version != exe.schema_version || owner.target_triple != exe.target_triple {
        return Err(reject("missing direct consumer evidence"));
    }
    let direct_syms = exe
        .inline_dependents
        .get("!live-direct")
        .ok_or_else(|| reject("missing direct consumer evidence"))?;
    for root in roots {
        let id = root.def_id();
        if !id.is_local()
            || tcx.def_kind(id) != DefKind::Fn
            || !tcx.visibility(id).is_public()
            || tcx.generics_of(id).requires_monomorphization(tcx)
            || tcx.is_const_fn(id)
            || tcx.asyncness(id).is_async()
            || !matches!(
                tcx.codegen_fn_attrs(id).inline,
                rustc_attr_ir::InlineAttr::None | rustc_attr_ir::InlineAttr::Never
            )
        {
            return Err(reject("requires non-inline, monomorphic public functions"));
        }
        let sig = tcx.fn_sig(id).instantiate_identity().skip_binder();
        if !sig
            .inputs_and_output
            .iter()
            .all(|t| is_live_direct_ty(tcx, t))
        {
            return Err(reject("requires direct ABI-fixed inputs and output"));
        }
        let name = tcx.symbol_name(*root).name;
        if !direct_syms.iter().any(|s| s == name) {
            return Err(reject("missing direct consumer evidence"));
        }
    }
    Ok(Some(exe))
}
