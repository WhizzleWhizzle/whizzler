//! Direct external call evidence for executable driver baselines only.
use super::{PendingDriverBaseline, compute_driver_baseline};
use crate::rustc_compat::CrateType;
use rustc_attr_ir::InlineAttr;
use rustc_hash::FxHashSet as Set;
use rustc_hir::{
    self as hir, def::{DefKind, Res}, def_id::DefId, intravisit::{self, Visitor},
};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mir::TerminatorKind;
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::{self, Instance, InstanceKind, TyCtxt};
use rustc_session::config::{Lto, OptLevel};
use std::path::PathBuf;

// Normal inline keys end with a DefPathHash. Only exact-key readers consult this row.
const DIRECT: &str = "!live-direct";

pub(super) fn stage(tcx: TyCtxt<'_>, artifact: PathBuf, live: bool) -> PendingDriverBaseline {
    let (mut fingerprint, inputs_record) = compute_driver_baseline(tcx);
    if live && tcx.sess.opts.optimize == OptLevel::No && tcx.sess.lto() == Lto::No
        && tcx.crate_types() == [CrateType::Executable]
        && matches!(fingerprint.target_triple.as_str(),
            "aarch64-apple-darwin" | "x86_64-unknown-linux-gnu" | "x86_64-unknown-linux-musl")
    {
        use crate::live_patch::deps;
        fingerprint.inline_dependents.insert(deps::GRAPH.into(), deps::graph(tcx));
        crate::live_patch::record_indirect_clones(tcx, &mut fingerprint);
        if let Some(names) = direct_calls(tcx) && !names.is_empty() {
            fingerprint.inline_dependents.insert(DIRECT.into(), names);
        }
    }
    let json_suffix = fingerprint.to_json_suffix_bytes();
    PendingDriverBaseline { artifact, fingerprint, json_suffix, inputs_record }
}

fn symbol(tcx: TyCtxt<'_>, id: DefId) -> Option<String> {
    if id.is_local() || tcx.def_kind(id) != DefKind::Fn || tcx.is_foreign_item(id)
        || !tcx.visibility(id).is_public() || tcx.generics_of(id).requires_monomorphization(tcx)
        || tcx.is_const_fn(id) || tcx.asyncness(id).is_async() || tcx.cross_crate_inlinable(id)
    {
        return None;
    }
    let a = tcx.codegen_fn_attrs(id);
    let sig = tcx.fn_sig(id).instantiate_identity().skip_binder();
    if !matches!(a.inline, InlineAttr::None | InlineAttr::Never)
        || a.symbol_name.is_some() || a.linkage.is_some() || a.link_section.is_some()
        || a.flags.contains(CodegenFnAttrFlags::NAKED) || sig.safety() == hir::Safety::Unsafe
        || !sig.inputs_and_output.iter().all(|t| t.is_unit() || matches!(
            t.kind(), ty::Int(_) | ty::Uint(_) | ty::Bool | ty::Char | ty::Float(_)))
    {
        return None;
    }
    let name = tcx.symbol_name(Instance::mono(tcx, id)).name;
    (name.starts_with("_R") || name.starts_with("_ZN")).then(|| name.to_owned())
}

#[derive(Default)]
struct Evidence {
    calls: Set<(DefId, DefId)>,
    seen: Set<DefId>,
    denied: Set<DefId>,
    asm: bool,
}

fn direct_calls(tcx: TyCtxt<'_>) -> Option<Vec<String>> {
    let mut proof = Evidence::default();
    let mut scanned = Set::default();
    // External calls need not be collector nodes. Require the caller to be
    // collected and the callee to be a direct MIR operand in that body.
    for cgu in tcx.collect_and_partition_mono_items(()).codegen_units {
        for item in cgu.items().keys() {
            let inst = match *item {
                MonoItem::Fn(i) => i,
                MonoItem::GlobalAsm(_) => return None,
                _ => continue,
            };
            let caller = inst.def_id();
            if !caller.is_local() {
                proof.denied.insert(caller);
                continue;
            }
            if !matches!(inst.def, InstanceKind::Item(_)) || !scanned.insert(caller) {
                continue;
            }
            let body = tcx.instance_mir(inst.def);
            for scope in body.source_scopes.iter() {
                if let Some((callee, _)) = scope.inlined {
                    proof.denied.insert(callee.def_id());
                }
            }
            for block in body.basic_blocks.iter() {
                match &block.terminator().kind {
                    TerminatorKind::Call { func, .. } => {
                        if let Some((id, args)) = func.const_fn_def()
                            && !id.is_local() && args.is_empty()
                        {
                            proof.calls.insert((caller, id));
                        }
                    }
                    TerminatorKind::InlineAsm { .. } => return None,
                    TerminatorKind::TailCall { func, .. } => {
                        if let Some((id, _)) = func.const_fn_def() {
                            proof.denied.insert(id);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if proof.calls.is_empty() {
        return None;
    }
    // Reification may disappear in MIR, or live in a static or unused body.
    // Check all HIR bodies once, including closures and constant initializers.
    for local in tcx.hir_body_owners() {
        let owner = local.to_def_id();
        let unsafe_context = matches!(tcx.def_kind(owner), DefKind::Fn | DefKind::AssocFn)
            && tcx.fn_sig(owner).instantiate_identity().skip_binder().safety() == hir::Safety::Unsafe;
        let mut uses = Uses { proof: &mut proof, owner, unsafe_context, callee: None };
        uses.visit_body(tcx.hir_maybe_body_owned_by(local)?);
    }
    if proof.asm {
        return None;
    }
    let mut names: Vec<_> = proof.seen.difference(&proof.denied)
        .filter_map(|&id| symbol(tcx, id)).collect();
    names.sort_unstable();
    names.dedup();
    Some(names)
}

struct Uses<'a> {
    proof: &'a mut Evidence,
    owner: DefId,
    unsafe_context: bool,
    callee: Option<hir::HirId>,
}

impl<'tcx> Visitor<'tcx> for Uses<'_> {
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        use hir::ExprKind as E;
        let previous = self.callee.take();
        let outer = self.unsafe_context;
        match expr.kind {
            E::Call(f, _) => self.callee = Some(f.hir_id),
            E::InlineAsm(..) => self.proof.asm = true,
            E::Block(b, _) if matches!(b.rules, hir::BlockCheckMode::UnsafeBlock(_)) => {
                self.unsafe_context = true;
            }
            E::Path(hir::QPath::Resolved(_, path)) => {
                if let Res::Def(DefKind::Fn, id) = path.res && !id.is_local() {
                    if !outer && previous == Some(expr.hir_id)
                        && self.proof.calls.contains(&(self.owner, id))
                    {
                        self.proof.seen.insert(id);
                    } else {
                        self.proof.denied.insert(id);
                    }
                }
            }
            _ => {}
        }
        intravisit::walk_expr(self, expr);
        self.unsafe_context = outer;
        self.callee = previous;
    }
}

#[cfg(all(test, any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
)))]
mod tests {
    extern crate rustc_interface;
    use super::*;
    use crate::delta_compile::{DRIVER_ABI_SUFFIX, DeltaAbiFingerprint, driver_sidecar_path};
    use rustc_driver::{Callbacks, Compilation};
    use std::{fs, process::{Command, ExitCode}};

    struct Probe(PathBuf, bool);
    impl Callbacks for Probe {
        fn after_analysis<'tcx>(
            &mut self, _: &rustc_interface::interface::Compiler, tcx: TyCtxt<'tcx>,
        ) -> Compilation {
            let off = stage(tcx, self.0.clone(), false);
            assert!(!off.fingerprint.inline_dependents.contains_key(DIRECT));
            stage(tcx, self.0.clone(), true).persist().unwrap();
            let path = driver_sidecar_path(&self.0, DRIVER_ABI_SUFFIX);
            let fp = DeltaAbiFingerprint::load_from_path(&path).unwrap();
            fp.verify_artifacts_for_base(&self.0).unwrap();
            use crate::live_patch::deps;
            assert!(!off.fingerprint.inline_dependents.contains_key(deps::GRAPH));
            assert_eq!(fp.inline_dependents[deps::GRAPH], deps::graph(tcx));
            let names = &fp.inline_dependents[DIRECT];
            assert_eq!(names.len(), 2, "{names:?}");
            assert!(names[0] < names[1]);
            for key in ["plain", "retained"] {
                assert!(names.iter().any(|s| s.contains(key)), "{names:?}");
            }
            fs::write(&self.0, "different image").unwrap();
            assert!(fp.verify_artifacts_for_base(&self.0).is_err());
            self.1 = true;
            Compilation::Stop
        }
    }

    #[test]
    fn executable_records_only_direct_library_calls() {
        let dir = std::env::temp_dir().join(format!("wz_direct_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (src, lib) = (dir.join("lib.rs"), dir.join("libdep.rlib"));
        fs::write(&src, r#"
            pub fn plain() {}
            #[inline(never)] pub fn retained() {}
            #[inline] pub fn hinted() {}
            pub fn generic<T>() {}
            pub unsafe fn unchecked() {}
            pub fn stored() {}
            pub fn mixed() {}
            pub fn indirect() {}
        "#).unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        assert!(Command::new(&rustc).args(["--crate-type=rlib", "--crate-name=dep"])
            .arg(&src).arg("-o").arg(&lib).status().unwrap().success());
        let root = Command::new(&rustc).args(["--print", "sysroot"]).output().unwrap();
        let main = dir.join("main.rs");
        fs::write(&main, r#"
            static CALLBACK: fn() = dep::stored;
            fn main() {
                dep::plain(); dep::plain(); dep::retained(); dep::hinted(); dep::generic::<u8>();
                unsafe { dep::unchecked() }
                dep::stored(); CALLBACK(); dep::mixed();
                let f: fn() = dep::mixed; f();
                let g: fn() = dep::indirect; g();
            }
        "#).unwrap();
        let args = vec![
            "rustc".into(), "--edition=2024".into(), "-Clto=off".into(), "--sysroot".into(),
            String::from_utf8(root.stdout).unwrap().trim().into(),
            format!("--extern=dep={}", lib.display()), main.display().to_string(),
            "-o".into(), dir.join("out").display().to_string(),
        ];
        let mut probe = Probe(dir.join("image"), false);
        fs::write(&probe.0, "launch").unwrap();
        let status = rustc_driver::catch_with_exit_code(|| {
            rustc_driver::compiler_entrypoint(&args, &mut probe);
        });
        assert_eq!(status, ExitCode::SUCCESS);
        assert!(probe.1);
        fs::remove_dir_all(dir).unwrap();
    }
}
