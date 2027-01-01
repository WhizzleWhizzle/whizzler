//! Driver-only delta contract and shared object requirements.
use super::{
    ExeInfo, ObjRelocTarget, ParsedObject, PatchError, PatchOutcome, parse_object_file, patch_inner, unwind,
};
use rustc_hash::FxHashSet;
use std::path::Path;

#[cfg(unix)]
impl super::TextSlot {
    pub(super) fn indexed(
        text_addr: u64,
        text_offset: u32,
        vmaddr: u64,
        slot_size: usize,
        indexed_unique: bool,
        file_len: usize,
    ) -> Option<Self> {
        let relative = usize::try_from(vmaddr.checked_sub(text_addr)?).ok()?;
        let fileoff = (text_offset as usize).checked_add(relative)?;
        (fileoff.checked_add(slot_size)? <= file_len).then_some(Self {
            vmaddr,
            fileoff,
            slot_size,
            indexed_unique,
        })
    }
}

/// Options controlling Apple Silicon Mach-O ARM64 patching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachoArm64PatchOptions {
    /// When `true`, fail closed unless every patched/placed function carries
    /// verified unwind metadata (`__LD,__compact_unwind` / `__TEXT,__eh_frame`
    /// + `__TEXT,__gcc_except_tab`) and valid `__TEXT,__unwind_info` updates.
    pub require_unwind: bool,
}

/// Patch `binary_path` with `changed_objects` and `required_roots` under explicit
/// [`MachoArm64PatchOptions`] (enforcing sound Apple Silicon unwind slack when
/// `options.require_unwind` is `true`).
pub fn patch_macho_arm64_with_options(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
    options: MachoArm64PatchOptions,
) -> Result<PatchOutcome, PatchError> {
    patch_inner(binary_path, changed_objects, &[], required_roots, None, false, options.require_unwind)
}

/// Early rejection only. A successful parse still needs full verification
/// against the executable at patch time.
pub fn has_driver_unwind_record(object: &Path, root: &str) -> bool {
    has_driver_unwind_records(object, &[root])
}

/// Multi-root early check: returns `true` when `!roots.is_empty()` and `object`
/// carries valid Mach-O ARM64 unwind metadata covering every requested root for
/// either the in-place or `__WHIZZLER_P` unwind slack path.
pub fn has_driver_unwind_records(object: &Path, roots: &[&str]) -> bool {
    !roots.is_empty()
        && std::fs::read(object)
            .is_ok_and(|bytes| unwind::ObjUnwindTable::has_valid_unwind_for_roots(&bytes, roots))
}

/// Patch a private copy of a prepared executable with compiler-verified Whizzler
/// driver deltas. The roots must name **all** changed bodies and inline dependents.
/// General object callers do not have this guarantee and cannot reuse unwind data.
pub fn patch_driver_delta(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
    symidx_path: Option<&Path>,
    require_unwind: bool,
) -> Result<PatchOutcome, PatchError> {
    patch_driver_delta_with_demand(
        binary_path,
        changed_objects,
        &[],
        required_roots,
        symidx_path,
        require_unwind,
    )
}

/// Variant of [`patch_driver_delta`] that also accepts on-demand archive members
/// (`demand_objects`) pulled from unchanged linked `.rlib`s, keeping ONLY their
/// transitively reachable text/const subgraph for symbols absent from base `__TEXT,__text`.
pub fn patch_driver_delta_with_demand(
    binary_path: &Path,
    changed_objects: &[&Path],
    demand_objects: &[crate::DemandObject<'_>],
    required_roots: &[&str],
    symidx_path: Option<&Path>,
    require_unwind: bool,
) -> Result<PatchOutcome, PatchError> {
    if require_unwind && required_roots.iter().all(|r| r.is_empty()) {
        return Ok(PatchOutcome::Fallback(
            "unwind verification requires at least one non-empty driver root".into(),
        ));
    }
    patch_inner(
        binary_path,
        changed_objects,
        demand_objects,
        required_roots,
        symidx_path,
        true,
        require_unwind,
    )
}

pub(super) fn verify_required_roots(exe: &ExeInfo, required_roots: &[&str]) -> Result<(), String> {
    for &root in required_roots {
        if root.is_empty() {
            continue;
        }
        let found = exe.text_slots.contains_key(root)
            || exe.text_slots.contains_key(&format!("_{root}"))
            || root
                .strip_prefix('_')
                .is_some_and(|s| exe.text_slots.contains_key(s));
        if !found {
            return Err(format!(
                "required delta root `{root}` not in executable __TEXT,__text"
            ));
        }
    }
    Ok(())
}

pub(super) fn read_objects_with_demand(
    paths: &[&Path],
    demand_objects: &[crate::DemandObject<'_>],
    require_unwind: bool,
) -> Result<Vec<ParsedObject>, String> {
    if paths.is_empty() {
        return Err("no changed object files".into());
    }
    let mut out = Vec::with_capacity(paths.len() + demand_objects.len());
    for path in paths {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let obj = parse_object_file(&bytes, require_unwind)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        out.push(obj);
    }
    for dobj in demand_objects {
        let obj = super::demand::parse_demand_object_file(dobj.bytes, dobj.requested_syms, require_unwind)
            .map_err(|e| format!("{}: {e}", dobj.label))?;
        out.push(obj);
    }
    Ok(out)
}

/// Read-only bytes can be reached directly from instructions or indirectly
/// through a pointer table in __DATA,__const. Apply the same rule in both paths.
pub(super) fn required_data(
    objects: &[ParsedObject],
    placed: impl Iterator<Item = (usize, usize)>,
) -> (Vec<bool>, Vec<bool>) {
    let mut rodata = vec![false; objects.len()];
    let mut tables = vec![false; objects.len()];
    for (obj, func) in placed {
        let f = &objects[obj].funcs[func];
        rodata[obj] |= f.uses_local_rodata || f.uses_local_const_data;
        tables[obj] |= f.uses_local_const_data;
    }
    (rodata, tables)
}

pub(super) fn collect_needed_symbols<'a>(
    parsed_objs: &'a [ParsedObject],
    required_roots: &'a [&'a str],
    owned_alt: &'a [String],
) -> FxHashSet<&'a [u8]> {
    let mut set: FxHashSet<&'a [u8]> = FxHashSet::default();
    for obj in parsed_objs {
        if let Some(ut) = &obj.unwind {
            for pers in ut.personality_names() {
                set.insert(pers.as_bytes());
            }
        }
        for f in &obj.funcs {
            set.insert(f.name.as_bytes());
            for r in &f.relocs {
                match &r.target {
                    ObjRelocTarget::Symbol(s) | ObjRelocTarget::LocalText(s) => {
                        set.insert(s.as_bytes());
                    }
                    _ => {}
                }
            }
        }
        for csect in &obj.const_data_sects {
            for dr in &csect.relocs {
                match &dr.target {
                    ObjRelocTarget::Symbol(s) | ObjRelocTarget::LocalText(s) => {
                        set.insert(s.as_bytes());
                    }
                    _ => {}
                }
            }
        }
    }
    for &r in required_roots {
        if !r.is_empty() {
            set.insert(r.as_bytes());
            if let Some(stripped) = r.strip_prefix('_') {
                set.insert(stripped.as_bytes());
            }
        }
    }
    for alt in owned_alt {
        set.insert(alt.as_bytes());
    }
    set
}
