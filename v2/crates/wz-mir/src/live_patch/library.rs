//! A workspace patch is compiled in the defining crate. The archive ABI
//! authorizes the edit and the separately pinned executable authorizes use
//! of its linked dispatch entry. Never relabel an archive as an executable.
use super::*;
use crate::rustc_compat::CrateType;

fn reject(why: &str) -> DeltaFallbackReason {
    DeltaFallbackReason::EmitFailed(format!("live-patch ineligible: workspace {why}"))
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
    if tcx.crate_types() != [CrateType::Rlib] || widened || !additions.is_empty() {
        return Err(reject("requires a direct, unchanged library interface"));
    }
    let [root] = roots else {
        return Err(reject("requires one library entry"));
    };
    let id = root.def_id();
    if !id.is_local() || tcx.def_kind(id) != DefKind::Fn
        || !tcx.visibility(id).is_public()
        || tcx.generics_of(id).requires_monomorphization(tcx)
        || tcx.is_const_fn(id) || tcx.asyncness(id).is_async()
        || !matches!(tcx.codegen_fn_attrs(id).inline, rustc_attr_ir::InlineAttr::None | rustc_attr_ir::InlineAttr::Never)
    {
        return Err(reject("requires a non-inline, monomorphic public function"));
    }
    // Initially exclude shared layouts, captures and references, even when
    // the owner could otherwise patch such a signature in its own executable.
    let sig = tcx.fn_sig(id).instantiate_identity().skip_binder();
    if !sig.inputs_and_output.iter().all(|t| {
        matches!(t.kind(), ty::Int(_) | ty::Uint(_) | ty::Bool | ty::Char | ty::Float(_))
            || t.is_unit()
    }) {
        return Err(reject("requires scalar inputs and output"));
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
    let name = tcx.symbol_name(*root).name;
    if owner.schema_version != exe.schema_version || owner.target_triple != exe.target_triple
        || !exe.inline_dependents.get("!live-direct")
            .is_some_and(|symbols| symbols.iter().any(|s| s == name))
    {
        return Err(reject("missing direct consumer evidence"));
    }
    Ok(Some(exe))
}
