//! Phase 1 compiler-assisted live-patch compilation for unmodified dev binaries.
//!
//! Lowers edited safe-Rust synchronous functions (plus newly added private helpers,
//! closures, generic instantiations, and drop/vtable shims) into an in-memory Mach-O
//! ARM64 or ELF64 (`x86_64`/`aarch64`) object with `live_dispatch: false` and
//! `force_dwarf_unwind: true`, validates the object against the running base binary's
//! dispatch tables and symbol table via `wz_core_verify_delta` (mode 2) strictly ahead
//! of any executable-slack checks, and persists the verified bytes + JSON manifest
//! atomically for streaming to the in-process loader agent.

use std::collections::HashSet;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use rustc_hir::{
    self as hir,
    def::{DefKind, Res},
    def_id::{DefId, LocalDefId},
    intravisit::{self, Visitor},
};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::ty::{self, Instance, TyCtxt};
use wz_target::OptLevel;

use crate::core_ffi::{core_lib, encode_wz_module_wire};
use crate::delta_compile::{
    DRIVER_ABI_SUFFIX, DeltaAbiFingerprint, DeltaCompileReport, DeltaFallbackReason,
    DeltaFastContext, active_target_machine, canonicalize_changed_set,
    clear_previous_delta_output, collect_changed_file_delta, collect_module_externs,
    driver_sidecar_path, hash_file, lower_driver_delta_module, resolve_hotpatch_sidecar_path,
    save_sidecar_bytes_with,
};
use crate::driver::{EmitOptions, ObjectOptions};

/// Environment variable overriding the `.whizzler-abi` / `.wz-delta-abi.json` sidecar
/// path when `base_binary` is an immutable staged copy of the compiled executable.
pub const LIVE_ABI_SIDECAR_ENV: &str = "WHIZZLER_LIVE_ABI_SIDECAR";

/// Resolves the baseline ABI sidecar for a Phase 1 live-patch request.
pub fn resolve_live_patch_sidecar_path(
    base_binary: &Path,
    out_obj_path: &Path,
    explicit_sidecar: Option<&Path>,
) -> PathBuf {
    if let Some(p) = explicit_sidecar
        && !p.as_os_str().is_empty()
    {
        return p.to_path_buf();
    }
    if let Some(env_p) = std::env::var_os(LIVE_ABI_SIDECAR_ENV)
        && !env_p.is_empty()
    {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return p;
        }
    }
    let drv_abi = driver_sidecar_path(base_binary, DRIVER_ABI_SUFFIX);
    if drv_abi.is_file() {
        return drv_abi;
    }
    resolve_hotpatch_sidecar_path(base_binary, out_obj_path)
}

/// Returns `true` if a `DeltaFallbackReason` from live-patch mode is permanent and
/// should skip unpruned retries.
pub fn is_permanent_live_rejection(reason: Option<&DeltaFallbackReason>) -> bool {
    match reason {
        Some(DeltaFallbackReason::EmitFailed(msg)) => {
            msg.starts_with("live-patch ineligible:")
                || msg.starts_with("live-patch requires dev")
                || msg.starts_with("live-patch verification failed")
        }
        _ => false,
    }
}

/// Manifest path written alongside `out_obj_path` (`<out>.json`).
pub fn manifest_path_for(out_obj_path: &Path) -> PathBuf {
    let mut os = out_obj_path.as_os_str().to_os_string();
    os.push(".json");
    PathBuf::from(os)
}

fn verify_staged_or_built_base(
    baseline: &DeltaAbiFingerprint,
    base_binary: &Path,
) -> Result<(), String> {
    if baseline.verify_artifacts_for_base(base_binary).is_ok() {
        return Ok(());
    }
    let (base_size, base_blake3) = hash_file(base_binary)
        .map_err(|e| format!("base binary `{}` unreadable ({e})", base_binary.display()))?;
    if baseline
        .artifacts
        .iter()
        .any(|a| a.size == base_size && a.blake3 == base_blake3)
    {
        return Ok(());
    }
    Err(format!(
        "base binary `{}` (size={base_size}, blake3={}) does not match any artifact bound in baseline",
        base_binary.display(),
        &base_blake3[..base_blake3.len().min(12)]
    ))
}

/// Checks whether a signature type transfers raw pointers or async/coroutine state.
/// Safe custom ADTs, references, slices, tuples, arrays, and `std` types are allowed
/// (their layout/ABI continuity is independently enforced by `.wz-delta-abi.json`).
fn find_disallowed_sig_ty<'tcx>(ty: ty::Ty<'tcx>, depth: usize) -> Option<&'static str> {
    if depth > 24 {
        return None;
    }
    match ty.kind() {
        ty::RawPtr(..) => Some("raw pointer in function signature"),
        ty::Coroutine(..) | ty::CoroutineWitness(..) | ty::CoroutineClosure(..) => {
            Some("async/coroutine type in function signature")
        }
        ty::Ref(_, inner, _) => find_disallowed_sig_ty(*inner, depth + 1),
        ty::Slice(inner) | ty::Array(inner, _) => find_disallowed_sig_ty(*inner, depth + 1),
        ty::Tuple(elems) => elems
            .iter()
            .find_map(|elem| find_disallowed_sig_ty(elem, depth + 1)),
        ty::Adt(_, args) => args.types().find_map(|arg| find_disallowed_sig_ty(arg, depth + 1)),
        ty::FnPtr(poly_sig, _) => {
            let sig = poly_sig.skip_binder();
            sig.inputs_and_output
                .iter()
                .find_map(|t| find_disallowed_sig_ty(t, depth + 1))
        }
        _ => None,
    }
}

struct LocalBodySafetyScan<'tcx> {
    tcx: TyCtxt<'tcx>,
    owner_name: String,
    rejection: Option<String>,
}

impl<'tcx> Visitor<'tcx> for LocalBodySafetyScan<'tcx> {
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        if self.rejection.is_some() {
            return;
        }
        match expr.kind {
            hir::ExprKind::Block(block, _)
                if matches!(
                    block.rules,
                    hir::BlockCheckMode::UnsafeBlock(hir::UnsafeSource::UserProvided)
                ) =>
            {
                self.rejection = Some(format!(
                    "live-patch ineligible: user `unsafe` block in `{}`",
                    self.owner_name
                ));
                return;
            }
            hir::ExprKind::InlineAsm(..) => {
                self.rejection = Some(format!(
                    "live-patch ineligible: inline assembly in `{}`",
                    self.owner_name
                ));
                return;
            }
            _ => {}
        }
        intravisit::walk_expr(self, expr);
    }

    fn visit_path(&mut self, path: &hir::Path<'tcx>, _id: hir::HirId) {
        if self.rejection.is_some() {
            return;
        }
        if let Res::Def(DefKind::Static { .. }, sid) = path.res
            && self
                .tcx
                .codegen_fn_attrs(sid)
                .flags
                .contains(CodegenFnAttrFlags::THREAD_LOCAL)
        {
            self.rejection = Some(format!(
                "live-patch ineligible: thread-local static `{}` referenced by `{}`",
                self.tcx.def_path_str(sid),
                self.owner_name
            ));
            return;
        }
        intravisit::walk_path(self, path);
    }
}

fn check_local_def_safety<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: DefId,
    check_signature: bool,
) -> Result<(), DeltaFallbackReason> {
    let name = tcx.def_path_str(def_id);
    if tcx.coroutine_kind(def_id).is_some() {
        return Err(DeltaFallbackReason::EmitFailed(format!(
            "live-patch ineligible: async/coroutine body `{name}`"
        )));
    }
    if check_signature && matches!(tcx.def_kind(def_id), DefKind::Fn | DefKind::AssocFn) {
        let sig = tcx.fn_sig(def_id).instantiate_identity().skip_binder();
        if sig.safety() == hir::Safety::Unsafe {
            return Err(DeltaFallbackReason::EmitFailed(format!(
                "live-patch ineligible: `unsafe fn` `{name}`"
            )));
        }
        for ty in sig.inputs().iter().chain(std::iter::once(&sig.output())) {
            if let Some(why) = find_disallowed_sig_ty(*ty, 0) {
                return Err(DeltaFallbackReason::EmitFailed(format!(
                    "live-patch ineligible: {why} in `{name}`"
                )));
            }
        }
    }
    if let Some(local_def_id) = def_id.as_local()
        && let Some(body) = tcx.hir_maybe_body_owned_by(local_def_id)
    {
        let mut scan = LocalBodySafetyScan {
            tcx,
            owner_name: name,
            rejection: None,
        };
        scan.visit_body(body);
        if let Some(msg) = scan.rejection {
            return Err(DeltaFallbackReason::EmitFailed(msg));
        }
    }
    Ok(())
}

/// Validates Phase 1 safe-Rust synchronous eligibility for all dirty roots and newly
/// added local helpers before lowering and object emission.
pub fn check_live_patch_eligibility<'tcx>(
    tcx: TyCtxt<'tcx>,
    root_instances: &[Instance<'tcx>],
    new_local_defs: &HashSet<LocalDefId>,
) -> Result<(), DeltaFallbackReason> {
    for &inst in root_instances {
        check_local_def_safety(tcx, inst.def_id(), true)?;
    }
    for &local_def_id in new_local_defs {
        let is_fn = matches!(tcx.def_kind(local_def_id), DefKind::Fn | DefKind::AssocFn);
        check_local_def_safety(tcx, local_def_id.to_def_id(), is_fn)?;
    }
    Ok(())
}

/// Compiles dirty safe-Rust synchronous functions in `changed_files` into an in-memory
/// Mach-O ARM64 or ELF64 (`x86_64`/`aarch64`) object, verifies it against `base_binary`
/// using the dedicated live-image verifier (`wz_core_verify_delta` mode 2) strictly ahead
/// of executable slack checks, and atomically writes `out_obj_path` + `<out>.json`.
pub fn compile_live_patch_in_memory<'tcx>(
    tcx: TyCtxt<'tcx>,
    base_binary: &Path,
    changed_files: &[PathBuf],
    out_obj_path: &Path,
    fast_ctx: DeltaFastContext<'_>,
) -> Result<DeltaCompileReport, DeltaFallbackReason> {
    clear_previous_delta_output(out_obj_path)?;
    let manifest_path = manifest_path_for(out_obj_path);
    let _ = clear_previous_delta_output(&manifest_path);

    let changed = canonicalize_changed_set(changed_files);
    if changed.is_empty() {
        return Err(DeltaFallbackReason::NoDirtyFunctions);
    }

    let tm = active_target_machine(tcx, Some(out_obj_path.to_path_buf()));
    if tm.opt_level != OptLevel::None {
        return Err(DeltaFallbackReason::EmitFailed(
            "live-patch requires dev (-O0) build; optimized profiles escalate to True Restart"
                .to_owned(),
        ));
    }
    if !tm.emitter.produces_executable_code() {
        return Err(DeltaFallbackReason::EmitFailed(format!(
            "active emitter `{}` does not produce executable machine code",
            tm.emitter.identity()
        )));
    }

    let sidecar_path = resolve_live_patch_sidecar_path(base_binary, out_obj_path, None);
    let loaded_baseline;
    let baseline = match fast_ctx.preloaded_baseline {
        Some(b) => b,
        None => {
            loaded_baseline = DeltaAbiFingerprint::load_from_path(&sidecar_path).map_err(|e| {
                DeltaFallbackReason::BaselineUnavailable(format!(
                    "live-patch ABI sidecar unavailable ({e})"
                ))
            })?;
            &loaded_baseline
        }
    };
    verify_staged_or_built_base(baseline, base_binary).map_err(|e| {
        DeltaFallbackReason::BaselineUnavailable(format!(
            "live-patch ABI sidecar `{}` does not match running image ({e})",
            sidecar_path.display()
        ))
    })?;

    let (root_instances, root_syms, new_local_defs) = collect_changed_file_delta(
        tcx,
        baseline,
        &changed,
        true,
        fast_ctx.pruned_files,
        fast_ctx.read_digests,
    )?;
    if root_instances.is_empty() {
        return Err(DeltaFallbackReason::NoDirtyFunctions);
    }

    check_live_patch_eligibility(tcx, &root_instances, &new_local_defs)?;

    let wz_mod = lower_driver_delta_module(
        tcx,
        "wz_live_patch",
        &root_instances,
        &new_local_defs,
        fast_ctx.pruned_files,
    )?;

    let emit_opts = EmitOptions {
        opt_level: OptLevel::None,
        pic: true,
        emit_debug: false,
        object_options: ObjectOptions {
            unwind_info: true,
            emit_per_symbol_comdats: false,
            ..ObjectOptions::default()
        },
    };

    let lib = core_lib().map_err(DeltaFallbackReason::EmitFailed)?;
    let mod_bytes = encode_wz_module_wire(&wz_mod).map_err(DeltaFallbackReason::EmitFailed)?;
    let emit_req = serde_json::json!({
        "mode": "bytes",
        "emitter": tm.emitter.name(),
        "target": wz_mod.ir.target.to_string(),
        "emit_options": emit_opts.to_json(),
        "threads": 1,
        "patchable_o0": false,
        "live_dispatch": false,
        "force_dwarf_unwind": true,
    });
    let obj_bytes = lib
        .emit_object(&mod_bytes, &emit_req)
        .map_err(|e| DeltaFallbackReason::EmitFailed(format!("live-patch emit failed: {e}")))?;

    let base_bytes = fs::read(base_binary).map_err(|e| {
        DeltaFallbackReason::BaseBinaryUnreadable(format!(
            "failed to read live base binary `{}`: {e}",
            base_binary.display()
        ))
    })?;

    // Dedicated Phase 1 live-image verifier runs strictly ahead of any slack check.
    let verify_json = lib
        .verify_live_patch(&base_bytes, &obj_bytes, true)
        .map_err(|e| DeltaFallbackReason::EmitFailed(format!("live-patch verifier error: {e}")))?;
    if verify_json["ok"].as_bool() != Some(true) {
        let kind = verify_json["reject_kind"].as_str().unwrap_or("Rejected");
        let detail = verify_json["reject_detail"]
            .as_str()
            .unwrap_or("live-patch object rejected");
        return Err(DeltaFallbackReason::EmitFailed(format!(
            "live-patch verification failed ({kind}): {detail}"
        )));
    }

    if let Some(parent) = out_obj_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            DeltaFallbackReason::EmitFailed(format!(
                "failed to create live-patch output dir `{}`: {e}",
                parent.display()
            ))
        })?;
    }
    save_sidecar_bytes_with(out_obj_path, &obj_bytes, |f, b| f.write_all(b))
        .map_err(DeltaFallbackReason::EmitFailed)?;

    let manifest = serde_json::json!({
        "format": "wz-live-patch-v1",
        "object_path": out_obj_path.to_string_lossy(),
        "object_bytes": obj_bytes.len(),
        "root_symbols": root_syms,
        "defined_functions": verify_json["defined_functions"],
        "private_definitions": verify_json["private_definitions"],
        "required_externs": verify_json["required_externs"],
        "has_eh_frame": verify_json["has_eh_frame"],
    });
    let manifest_bytes = manifest.to_string();
    let _ = save_sidecar_bytes_with(&manifest_path, manifest_bytes.as_bytes(), |f, b| {
        f.write_all(b)
    });

    let required_externs = collect_module_externs(&wz_mod.ir, Some(&wz_mod.extern_data))
        .into_iter()
        .map(str::to_string)
        .collect();

    Ok(DeltaCompileReport {
        dirty_symbols: root_syms,
        required_externs,
        object_path: Some(out_obj_path.to_path_buf()),
        verify_report: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permanent_rejection_classifies_ineligible_and_verifier_failures() {
        assert!(is_permanent_live_rejection(Some(
            &DeltaFallbackReason::EmitFailed("live-patch ineligible: unsafe block".into())
        )));
        assert!(is_permanent_live_rejection(Some(
            &DeltaFallbackReason::EmitFailed("live-patch verification failed (Tls): x".into())
        )));
        assert!(!is_permanent_live_rejection(Some(
            &DeltaFallbackReason::InlineFanoutExceeded("pruned".into())
        )));
    }

    #[test]
    fn manifest_path_appends_json_suffix() {
        assert_eq!(
            manifest_path_for(Path::new("/tmp/patch-rev2.o")),
            PathBuf::from("/tmp/patch-rev2.o.json")
        );
    }
}
