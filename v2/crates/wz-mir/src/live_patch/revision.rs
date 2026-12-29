//! Only the driver owns acknowledged state. A failed attempt leaves no compiler state.
use super::*;
use std::borrow::Cow;
use std::collections::BTreeMap;

pub(super) type Bodies = BTreeMap<String, String>;

pub(super) struct Selection<'tcx> {
    pub(super) symbols: Vec<String>,
    pub(super) group: closed_group::ClosedGroup<'tcx>,
    pub(super) defs: HashSet<LocalDefId>,
    pub(super) widened: bool,
}

pub(super) fn invalid() -> DeltaFallbackReason {
    DeltaFallbackReason::EmitFailed("live-patch ineligible: invalid active bodies".into())
}

pub(super) fn select<'tcx>(
    tcx: TyCtxt<'tcx>,
    launch: &DeltaAbiFingerprint,
    changed: &HashSet<PathBuf>,
    ctx: DeltaFastContext<'_>,
    json: &str,
) -> Result<Selection<'tcx>, DeltaFallbackReason> {
    if changed.iter().any(|p| !launch.source_files.contains_key(p.to_string_lossy().as_ref())) {
        return Err(DeltaFallbackReason::NoDirtyFunctions);
    }
    let active: Bodies = serde_json::from_str(json).map_err(|_| invalid())?;
    let mut base = Cow::Borrowed(launch);
    let mut prior = std::collections::HashMap::new();
    for (key, hash) in &active {
        if hash.len() != 32 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid());
        }
        // Structural rows (including closure bodies) can only demand another
        // group proof. They must never replace the launch ABI or authorize slots.
        if let Some(item) = key.strip_prefix('@') {
            if !launch.items.contains_key(item) {
                return Err(invalid());
            }
            prior.insert(item, hash.as_str());
        } else {
            let old = base.to_mut().body_hashes.get_mut(key).ok_or_else(invalid)?;
            old.clone_from(hash);
        }
    }

    let first = collect_changed_file_delta(
        tcx, &base, changed, true, ctx.pruned_files, ctx.read_digests,
    )
    .and_then(|(roots, symbols, defs, bodies)| {
        // A helper added since launch has no slot. Even if only its body
        // changed, prove and replace its callers instead of losing the edit.
        if !prior.is_empty() || (!active.is_empty() && !defs.is_empty())
            || launch.inline_dependents.contains_key(closed_group::CLONES)
        {
            return Err(DeltaFallbackReason::NewMonoItem("live private dependencies".into()));
        }
        if active.keys().any(|k| !bodies.contains_key(k)) {
            return Err(invalid());
        }
        if roots.is_empty() {
            return Err(DeltaFallbackReason::NoDirtyFunctions);
        }
        check_live_patch_eligibility(tcx, &roots, &defs)?;
        closed_group::check_direct_roots(tcx, &roots, &defs)?;
        Ok(Selection {
            group: closed_group::ClosedGroup {
                boundaries: roots, private: vec![], independent: HashSet::new(), edges: vec![], bodies,
            },
            symbols,
            defs,
            widened: false,
        })
    });
    let mut selected = phase_one_or_widen(first, ctx.pruned_files.is_some(), || {
        let group = closed_group::analyze(tcx, &base, changed, &prior)?;
        Ok(Selection {
            symbols: group.boundaries.iter().map(|i| tcx.symbol_name(*i).name.to_owned()).collect(),
            group,
            defs: HashSet::new(),
            widened: true,
        })
    })?;
    // Never install a private addition as a launch definition on the next edit.
    selected.group.bodies.retain(|key, hash| {
        key.starts_with('@') || launch.body_hashes.get(key).is_some_and(|old| old != hash)
    });
    Ok(selected)
}
