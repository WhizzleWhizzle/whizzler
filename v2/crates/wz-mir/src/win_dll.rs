//! Windows PE/COFF `dllimport` and `dllexport` symbol storage-class policy and
//! optimizer metadata preservation helpers.

use std::collections::HashSet;

use rustc_hash::FxHashMap;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LOCAL_CRATE};
use rustc_middle::ty::TyCtxt;
use rustc_target::spec::Env as RustcEnv;
use wz_ir::{DataId, FuncId, Linkage, Module as IrModule, Visibility};
use wz_target::{Os, TargetSpec};

use crate::cx::{ModuleState, WzCodegenCx, WzModule};
use crate::rustc_compat::CrateType;

/// Returns `true` if any output crate type produces a Windows PE DLL
/// (`cdylib`, `dylib`, or `proc-macro`).
#[inline]
pub(crate) fn is_windows_dll_crate(crate_types: &[CrateType]) -> bool {
    crate_types.iter().any(|ct| {
        matches!(
            ct,
            CrateType::Cdylib | CrateType::Dylib | CrateType::ProcMacro
        )
    })
}

/// Returns `true` when a locally defined function or non-TLS static should be
/// exported from a Windows PE DLL (`dllexport` / `.drectve` `/EXPORT:`).
///
/// Mirrors `rustc_monomorphize::partitioning` + `rustc_codegen_llvm`:
/// exported symbols in Windows DLL crates (`cdylib`, `dylib`, `proc-macro`)
/// carry externally-visible linkage (`External`, `WeakOdr`, `LinkOnceOdr`, or
/// `WeakAny`) and `Visibility::Default`, while non-exported items,
/// `compiler-builtins`, internal helpers, and `AvailableExternally`
/// declarations stay hidden/non-exported.
#[inline]
pub(crate) fn should_dllexport_symbol(
    target: &TargetSpec,
    crate_types: &[CrateType],
    is_compiler_builtins: bool,
    linkage: Linkage,
    visibility: Visibility,
    is_defined_locally: bool,
) -> bool {
    target.os == Os::Windows
        && is_defined_locally
        && !is_compiler_builtins
        && is_windows_dll_crate(crate_types)
        && matches!(
            linkage,
            Linkage::External | Linkage::WeakOdr | Linkage::LinkOnceOdr | Linkage::WeakAny
        )
        && visibility == Visibility::Default
}

/// Returns `true` when an external function reference should be marked
/// `dllimport` on Windows.
///
/// Matches `rustc_codegen_llvm::callee::get_fn`: on MSVC Windows targets,
/// foreign functions originating from a `#[link(kind = "dylib" | "raw-dylib")]`
/// (or unspecified dynamic) native library are marked `dllimport`; MinGW GNU
/// targets rely on linker import thunks for functions for backwards
/// compatibility with static `.a` archives.
pub(crate) fn should_dllimport_fn(tcx: TyCtxt<'_>, target: &TargetSpec, def_id: DefId) -> bool {
    target.os == Os::Windows
        && tcx.is_foreign_item(def_id)
        && !matches!(tcx.sess.target.env, RustcEnv::Gnu | RustcEnv::Uclibc)
        && tcx
            .native_library(def_id)
            .is_some_and(|lib| lib.kind.is_dllimport())
}

/// Returns `true` when an external static reference should be marked
/// `dllimport` on Windows.
///
/// Covers:
/// 1. Foreign (native) non-TLS statics declared inside a dynamic native library
///    (`#[link(kind = "dylib" | "raw-dylib")]` or unspecified `#[link]`), on
///    both MSVC and MinGW (linkers cannot synthesize jump thunks for data).
/// 2. Upstream non-foreign Rust non-TLS statics whose defining crate is linked
///    purely dynamically (`.dll` without `.rlib`) and not codegened locally.
pub(crate) fn should_dllimport_static(tcx: TyCtxt<'_>, target: &TargetSpec, def_id: DefId) -> bool {
    if target.os != Os::Windows {
        return false;
    }
    if matches!(tcx.def_kind(def_id), DefKind::Static { nested: true, .. })
        || tcx.is_thread_local_static(def_id)
    {
        return false;
    }
    if tcx.is_foreign_item(def_id) {
        return tcx
            .native_library(def_id)
            .is_some_and(|lib| lib.kind.is_dllimport());
    }
    if !def_id.is_local() && !tcx.is_codegened_item(def_id) {
        let src = tcx.used_crate_source(def_id.krate);
        if src.dylib.is_some() && src.rlib.is_none() {
            return true;
        }
    }
    false
}

/// Records `dllexport` for a locally predefined function (or EII function alias)
/// when targeting a Windows DLL crate.
#[inline]
pub(crate) fn record_predefined_fn_dllexport(
    cx: &WzCodegenCx<'_>,
    st: &mut ModuleState,
    fid: FuncId,
    linkage: Linkage,
    visibility: Visibility,
) {
    if should_dllexport_symbol(
        &cx.target,
        cx.tcx.crate_types(),
        cx.tcx.is_compiler_builtins(LOCAL_CRATE),
        linkage,
        visibility,
        true,
    ) {
        st.dllexport_funcs.insert(fid);
    }
}

/// Records `dllimport` or `dllexport` metadata for a static processed in
/// `PreDefineCodegenMethods::predefine_static`.
pub(crate) fn record_predefined_static_dll_attrs(
    cx: &WzCodegenCx<'_>,
    st: &mut ModuleState,
    def_id: DefId,
    did: DataId,
    binding: (Linkage, Visibility),
    is_extern_only: bool,
    is_tls: bool,
) {
    if cx.target.os != Os::Windows {
        return;
    }
    let (linkage, visibility) = binding;
    if is_extern_only {
        if !is_tls && should_dllimport_static(cx.tcx, &cx.target, def_id) {
            st.dllimport_data.insert(did);
        }
    } else {
        st.dllimport_data.remove(&did);
        // Windows PE/COFF cannot directly export TLS variables from a DLL export
        // table (`target.dll_tls_export == false`); rustc exports a TLS shim fn.
        if !is_tls
            && should_dllexport_symbol(
                &cx.target,
                cx.tcx.crate_types(),
                cx.tcx.is_compiler_builtins(LOCAL_CRATE),
                linkage,
                visibility,
                true,
            )
        {
            st.dllexport_data.insert(did);
        }
    }
}

/// Records `dllexport` for an EII static alias when targeting a Windows DLL crate.
#[inline]
pub(crate) fn record_predefined_static_alias_dllexport(
    cx: &WzCodegenCx<'_>,
    st: &mut ModuleState,
    alias_did: DataId,
    linkage: Linkage,
    visibility: Visibility,
    is_tls: bool,
) {
    if !is_tls
        && should_dllexport_symbol(
            &cx.target,
            cx.tcx.crate_types(),
            cx.tcx.is_compiler_builtins(LOCAL_CRATE),
            linkage,
            visibility,
            true,
        )
    {
        st.dllexport_data.insert(alias_did);
    }
}

/// Records `dllimport` on an external function handle resolved in `get_fn`.
#[inline]
pub(crate) fn record_extern_fn_dllimport(cx: &WzCodegenCx<'_>, def_id: DefId, fid: FuncId) {
    if !should_dllimport_fn(cx.tcx, &cx.target, def_id) {
        return;
    }
    let mut st = cx.state.borrow_mut();
    if st.module.defined_func(fid).is_none() {
        st.dllimport_funcs.insert(fid);
    }
}

/// SSA workers let the core size its own lease using the current CGU backlog.
pub(crate) fn optimize_tm_with_lease(
    tm: &crate::driver::WzTargetMachine,
    module: &mut WzModule,
    opt_level: wz_target::OptLevel,
    use_pre_lto: bool,
) -> Result<(), String> {
    if tm.optimizer_name() != "wz-opt" {
        return if use_pre_lto {
            tm.optimize_module_pre_lto_with_threads(module, opt_level, 1)
        } else {
            tm.optimize_module_with_threads(module, opt_level, 1)
        };
    }
    let stage = if use_pre_lto { "pre_lto" } else { "full" };
    let result = run_opt_preserving_fn_meta(module, |ir| {
        crate::driver::WzOptOptimizer::run_stage(
            tm.optimizer.as_ref(),
            ir,
            opt_level,
            stage,
            0,
            tm.remaining_cgus(),
        )
    });
    if use_pre_lto {
        module.pre_lto_only = true;
    }
    if !tm.optimizer.preserves_inst_ids() {
        module.debug.invalidate_ir_anchors();
    }
    result
}

/// Runs `run` over `module.ir` while pinning and remapping function-keyed
/// side-table metadata (`fn_link_sections`, `fn_aligns`, `dllexport_funcs`,
/// and `dllimport_funcs`) across any `FuncId` compaction performed by `wz-opt`.
pub(crate) fn run_opt_preserving_fn_meta(
    module: &mut WzModule,
    run: impl FnOnce(&mut IrModule) -> Result<(), String>,
) -> Result<(), String> {
    let has_def_meta = !module.used_symbols.is_empty()
        || !module.fn_link_sections.is_empty()
        || !module.fn_aligns.is_empty()
        || !module.dllexport_funcs.is_empty();
    let mut saved_sections: Vec<(String, String)> = Vec::new();
    let mut saved_aligns: Vec<(String, u32)> = Vec::new();
    let mut saved_dllexports: Vec<String> = Vec::new();
    let mut saved_dllimports: Vec<String> = Vec::new();

    if has_def_meta {
        let used_set: HashSet<&str> = module.used_symbols.iter().map(String::as_str).collect();
        for func in &mut module.ir.functions {
            let mut pin = used_set.contains(func.name.as_str());
            if let Some(sec) = module.fn_link_sections.get(&func.id) {
                saved_sections.push((func.name.clone(), sec.clone()));
                pin = true;
            }
            if let Some(&al) = module.fn_aligns.get(&func.id) {
                saved_aligns.push((func.name.clone(), al));
                pin = true;
            }
            if module.dllexport_funcs.contains(&func.id) {
                saved_dllexports.push(func.name.clone());
                pin = true;
            }
            if pin {
                func.meta.pin_identity = true;
            }
        }
    }
    if !module.dllimport_funcs.is_empty() {
        for ext in &module.ir.extern_funcs {
            if module.dllimport_funcs.contains(&ext.id) {
                saved_dllimports.push(ext.name.clone());
            }
        }
    }

    run(&mut module.ir)?;

    if !saved_sections.is_empty() || !saved_aligns.is_empty() || !saved_dllexports.is_empty() {
        let by_name: FxHashMap<&str, FuncId> = module
            .ir
            .functions
            .iter()
            .map(|f| (f.name.as_str(), f.id))
            .collect();
        if !saved_sections.is_empty() {
            module.fn_link_sections.clear();
            for (name, sec) in saved_sections {
                if let Some(&fid) = by_name.get(name.as_str()) {
                    module.fn_link_sections.insert(fid, sec);
                }
            }
        }
        if !saved_aligns.is_empty() {
            module.fn_aligns.clear();
            for (name, al) in saved_aligns {
                if let Some(&fid) = by_name.get(name.as_str()) {
                    module.fn_aligns.insert(fid, al);
                }
            }
        }
        if !saved_dllexports.is_empty() {
            module.dllexport_funcs.clear();
            for name in saved_dllexports {
                if let Some(&fid) = by_name.get(name.as_str()) {
                    module.dllexport_funcs.insert(fid);
                }
            }
        }
    }
    if !saved_dllimports.is_empty() {
        let ext_by_name: FxHashMap<&str, FuncId> = module
            .ir
            .extern_funcs
            .iter()
            .map(|e| (e.name.as_str(), e.id))
            .collect();
        module.dllimport_funcs.clear();
        for name in saved_dllimports {
            if let Some(&fid) = ext_by_name.get(name.as_str()) {
                module.dllimport_funcs.insert(fid);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_ffi::{decode_wz_module_wire, encode_wz_module_wire};
    use crate::pre_lto::WzModuleMeta;
    use wz_ir::{CallingConv, DataSection, Module as IrModule, Signature, TypeId};

    #[test]
    fn windows_dll_crate_detection_covers_all_crate_types() {
        assert!(is_windows_dll_crate(&[CrateType::Cdylib]));
        assert!(is_windows_dll_crate(&[CrateType::Dylib]));
        assert!(is_windows_dll_crate(&[CrateType::ProcMacro]));
        assert!(is_windows_dll_crate(&[CrateType::Rlib, CrateType::Dylib]));

        assert!(!is_windows_dll_crate(&[]));
        assert!(!is_windows_dll_crate(&[CrateType::Executable]));
        assert!(!is_windows_dll_crate(&[CrateType::Rlib]));
        #[cfg(wz_has_rustc_structures)]
        assert!(!is_windows_dll_crate(&[CrateType::StaticLib]));
        #[cfg(not(wz_has_rustc_structures))]
        assert!(!is_windows_dll_crate(&[CrateType::Staticlib]));
    }

    #[test]
    fn dllexport_policy_checks_os_crate_type_linkage_visibility_and_compiler_builtins() {
        let win_msvc = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let win_gnu = TargetSpec::parse("x86_64-pc-windows-gnu").unwrap();
        let lin_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        for target in [&win_msvc, &win_gnu] {
            for ct in [CrateType::Cdylib, CrateType::Dylib, CrateType::ProcMacro] {
                assert!(should_dllexport_symbol(
                    target,
                    &[ct],
                    false,
                    Linkage::External,
                    Visibility::Default,
                    true,
                ));
            }
        }

        // Non-Windows targets never mark dllexport.
        for target in [&lin_x64, &mac_arm] {
            assert!(!should_dllexport_symbol(
                target,
                &[CrateType::Cdylib],
                false,
                Linkage::External,
                Visibility::Default,
                true,
            ));
        }

        // Non-DLL crate types, compiler-builtins, non-external linkage, hidden
        // visibility, and external-only declarations are never dllexported.
        assert!(!should_dllexport_symbol(
            &win_msvc,
            &[CrateType::Rlib],
            false,
            Linkage::External,
            Visibility::Default,
            true,
        ));
        assert!(!should_dllexport_symbol(
            &win_msvc,
            &[CrateType::Executable],
            false,
            Linkage::External,
            Visibility::Default,
            true,
        ));
        assert!(!should_dllexport_symbol(
            &win_msvc,
            &[CrateType::Cdylib],
            true,
            Linkage::External,
            Visibility::Default,
            true,
        ));
        assert!(!should_dllexport_symbol(
            &win_msvc,
            &[CrateType::Cdylib],
            false,
            Linkage::Internal,
            Visibility::Default,
            true,
        ));
        assert!(!should_dllexport_symbol(
            &win_msvc,
            &[CrateType::Cdylib],
            false,
            Linkage::External,
            Visibility::Hidden,
            true,
        ));
        assert!(!should_dllexport_symbol(
            &win_msvc,
            &[CrateType::Cdylib],
            false,
            Linkage::External,
            Visibility::Default,
            false,
        ));
    }

    #[test]
    fn dllexport_policy_exports_weak_and_odr_symbols_with_default_visibility() {
        let win_msvc = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let win_arm = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
        let lin_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();

        for target in [&win_msvc, &win_arm] {
            for linkage in [Linkage::WeakOdr, Linkage::LinkOnceOdr, Linkage::WeakAny] {
                assert!(
                    should_dllexport_symbol(
                        target,
                        &[CrateType::Dylib],
                        false,
                        linkage,
                        Visibility::Default,
                        true,
                    ),
                    "{linkage:?} with Default visibility must be dllexported in Windows dylib"
                );
                assert!(
                    !should_dllexport_symbol(
                        target,
                        &[CrateType::Dylib],
                        false,
                        linkage,
                        Visibility::Hidden,
                        true,
                    ),
                    "{linkage:?} with Hidden visibility must not be dllexported"
                );
            }
        }

        // Non-exported linkage classes remain excluded even with Default visibility.
        for linkage in [
            Linkage::Internal,
            Linkage::Private,
            Linkage::LinkOnceAny,
            Linkage::Common,
            Linkage::AvailableExternally,
        ] {
            assert!(
                !should_dllexport_symbol(
                    &win_msvc,
                    &[CrateType::Dylib],
                    false,
                    linkage,
                    Visibility::Default,
                    true,
                ),
                "{linkage:?} must not be dllexported"
            );
        }

        // Non-Windows targets never dllexport weak/ODR symbols.
        assert!(!should_dllexport_symbol(
            &lin_x64,
            &[CrateType::Dylib],
            false,
            Linkage::WeakOdr,
            Visibility::Default,
            true,
        ));
    }

    #[test]
    fn wz_module_wire_and_meta_roundtrip_preserve_dllimport_and_dllexport_sets() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut ir = IrModule::new(target);
        let imp_fn = ir.declare_extern_func(
            "MessageBoxW",
            Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Win64),
        );
        let exp_fn = ir.define_function(
            "exported_api",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::Win64),
            None,
        );
        let imp_data = ir.add_data_object("ImportedGlobal", 4, DataSection::Data, Vec::new());
        let exp_data = ir.add_data_object("ExportedGlobal", 4, DataSection::Data, vec![1, 2, 3, 4]);

        // Empty DLL sets keep WZCM v1 flag bit 3 unset for wire backwards compatibility.
        let plain = WzModule::from_ir("plain_cgu".to_owned(), ir.clone());
        let plain_wire = encode_wz_module_wire(&plain).expect("encode plain");
        let plain_flags = u16::from_le_bytes([plain_wire[6], plain_wire[7]]);
        assert_eq!(plain_flags & (1 << 3), 0);
        let plain_decoded = decode_wz_module_wire(&plain_wire).expect("decode plain");
        assert!(plain_decoded.dllimport_funcs.is_empty());
        assert!(plain_decoded.dllimport_data.is_empty());
        assert!(plain_decoded.dllexport_funcs.is_empty());
        assert!(plain_decoded.dllexport_data.is_empty());

        // Populated DLL sets round-trip across both WZCM wire and WzModuleMeta.
        let mut wz = WzModule::from_ir("dll_cgu".to_owned(), ir);
        wz.extern_data.insert(imp_data);
        wz.dllimport_funcs.insert(imp_fn);
        wz.dllimport_data.insert(imp_data);
        wz.dllexport_funcs.insert(exp_fn);
        wz.dllexport_data.insert(exp_data);

        let wire = encode_wz_module_wire(&wz).expect("encode dll");
        let flags = u16::from_le_bytes([wire[6], wire[7]]);
        assert_ne!(flags & (1 << 3), 0);
        let decoded = decode_wz_module_wire(&wire).expect("decode dll");
        assert_eq!(decoded.dllimport_funcs, wz.dllimport_funcs);
        assert_eq!(decoded.dllimport_data, wz.dllimport_data);
        assert_eq!(decoded.dllexport_funcs, wz.dllexport_funcs);
        assert_eq!(decoded.dllexport_data, wz.dllexport_data);

        let meta = WzModuleMeta::from_module(&wz);
        let mut target_mod = WzModule::from_ir("meta_cgu".to_owned(), IrModule::new(target));
        meta.apply_to(&mut target_mod);
        assert_eq!(target_mod.dllimport_funcs, wz.dllimport_funcs);
        assert_eq!(target_mod.dllimport_data, wz.dllimport_data);
        assert_eq!(target_mod.dllexport_funcs, wz.dllexport_funcs);
        assert_eq!(target_mod.dllexport_data, wz.dllexport_data);
    }
}
