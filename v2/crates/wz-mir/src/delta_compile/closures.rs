//! Closure fingerprints and private instances for driver deltas.
use super::*;

/// CLTY already includes the inferred signature, closure kind and upvar types.
/// Bind it to the exact path and ordered captures, without hashing their HirIds.
pub(super) fn type_digest(
    tcx: TyCtxt<'_>,
    id: LocalDefId,
    key: &str,
    h: &mut blake3::Hasher,
) -> String {
    update_tagged_str(h, b"ID:", key);
    hash_codegen_fn_attrs(h, tcx, id);
    for capture in tcx.closure_captures(id) {
        update_tagged_str(h, b"PLACE:", &capture.to_string(tcx));
        hash_stable_tagged(h, b"CAP:", tcx, &capture.info.capture_kind);
    }
    hex_of(h.finalize().as_bytes())
}

fn plain(tcx: TyCtxt<'_>, id: LocalDefId) -> bool {
    tcx.def_kind(id) == DefKind::Closure
        && tcx.coroutine_kind(id).is_none()
        && matches!(tcx.type_of(id).skip_binder().kind(), ty::Closure(..))
        && tcx.generics_of(id).parent.is_none_or(|p| {
            !tcx.generics_of(p).requires_monomorphization(tcx)
        })
}

pub(super) fn allowed_new_helper(tcx: TyCtxt<'_>, id: LocalDefId) -> bool {
    if !is_delta_eligible_fn(tcx, id) {
        return plain(tcx, id);
    }
    let attrs = tcx.codegen_fn_attrs(id);
    !tcx.visibility(id).is_public()
        && !tcx.effective_visibilities(()).is_exported(id)
        && attrs.link_section.is_none()
        && attrs.symbol_name.is_none()
        && attrs.linkage.is_none()
        && !attrs.flags.contains(CodegenFnAttrFlags::USED_LINKER)
        && !attrs.flags.contains(CodegenFnAttrFlags::USED_COMPILER)
}

fn parts(digest: &str) -> Option<(&str, &str)> {
    let (class, rest) = digest.split_once(':')?;
    let (ty, body) = rest.split_once(':')?;
    let valid = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
    (class == ITEM_CLASS_MONO && valid(ty) && valid(body)).then_some((ty, body))
}

// A nested closure's lexical parent can itself be a closure. Only walk
// definition parents here so filtering untouched files never forces typeck.
fn owner(tcx: TyCtxt<'_>, id: LocalDefId) -> Option<LocalDefId> {
    let mut parent = tcx.opt_local_parent(id)?;
    while tcx.def_kind(parent) == DefKind::Closure {
        if tcx.coroutine_kind(parent).is_some() {
            return None;
        }
        parent = tcx.opt_local_parent(parent)?;
    }
    Some(parent)
}

/// A changed closure forces its owner dirty even if the owner's HIR contains
/// only a reference to the nested body. Legacy combined hashes cannot prove ABI.
pub(super) fn edited_owner(
    tcx: TyCtxt<'_>,
    baseline: &DeltaAbiFingerprint,
    id: LocalDefId,
    key: &str,
    old: &str,
    new: &str,
) -> Result<LocalDefId, DeltaFallbackReason> {
    let reject = || item_mismatch_reason(key, old, new);
    let (Some((a, before)), Some((b, after))) = (parts(old), parts(new)) else {
        return Err(reject());
    };
    if a != b || before == after || !plain(tcx, id) {
        return Err(reject());
    }
    let owner = owner(tcx, id).ok_or_else(reject)?;
    if !is_delta_eligible_fn(tcx, owner) {
        return Err(reject());
    }
    let owner_key = canonical_item_key(tcx, owner);
    if !baseline.body_hashes.contains_key(&owner_key)
        || baseline.inline_dependents.get(key).is_some_and(|users| {
            users.iter().any(|user| user != &owner_key)
        })
    {
        return Err(reject());
    }
    // An opaque result can expose the closure type to callers that were
    // compiled independently of the owner, outside our private helper set.
    let result = tcx.fn_sig(owner).instantiate_identity().skip_binder().output();
    if result.walk().filter_map(|a| a.as_type()).any(|t| {
        matches!(t.kind(), ty::Alias(..) | ty::Closure(..))
    }) {
        return Err(reject());
    }
    Ok(owner)
}

/// Seed private helpers even when inlining removed the direct call. The
/// lowering worklist deduplicates these with transitive discoveries by symbol.
/// Only the enclosing functions have to exist as graft roots in the base.
pub(super) fn private_instances<'tcx>(
    tcx: TyCtxt<'tcx>,
    roots: &[Instance<'tcx>],
    dirty_owners: &FxHashSet<LocalDefId>,
) -> Result<Vec<Instance<'tcx>>, DeltaFallbackReason> {
    let parents: FxHashSet<_> = roots.iter().filter_map(|i| i.def_id().as_local()).collect();
    if !dirty_owners.is_subset(&parents) {
        return Err(DeltaFallbackReason::NewMonoItem("missing dirty closure owner".into()));
    }
    let mut helpers = Vec::new();
    if parents.is_empty() {
        return Ok(helpers);
    }
    for id in tcx.hir_body_owners() {
        if tcx.def_kind(id) != DefKind::Closure
            || owner(tcx, id).is_none_or(|p| !parents.contains(&p))
            || !plain(tcx, id)
        {
            continue;
        }
        let ty = tcx.type_of(id).skip_binder();
        #[cfg(wz_rustc_1_101_plus)]
        let ty = ty::Unnormalized::new_wip(ty);
        let env = TypingEnv::fully_monomorphized();
        if tcx.is_mir_available(id.to_def_id())
            && let Ok(normalized) = tcx.try_normalize_erasing_regions(env, ty)
            && let ty::Closure(def, args) = *normalized.kind()
            && def == id.to_def_id()
        {
            helpers.push(Instance::new_raw(def, args));
        } else {
            return Err(DeltaFallbackReason::NewMonoItem(tcx.def_path_str(id)));
        }
    }
    Ok(helpers)
}

#[test]
fn reject_legacy_and_malformed_closure_hashes() {
    let hex = "a".repeat(64);
    assert!(parts(&format!("mono:{hex}")).is_none());
    assert!(parts(&format!("mono:{hex}:")).is_none());
    assert!(parts(&format!("sig:{hex}:{hex}")).is_none());
    assert!(parts(&format!("mono:{hex}:{hex}:extra")).is_none());
}
