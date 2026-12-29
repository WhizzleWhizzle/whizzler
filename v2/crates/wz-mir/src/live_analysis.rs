//! Typed, pre-optimization call evidence for a single rustc invocation.
#![allow(unused_attributes)]
#![cfg_attr(not(wz_rustc_1_101_plus), feature(rustc_private))]

extern crate rustc_driver;
extern crate rustc_hir;
extern crate rustc_hir_pretty;
extern crate rustc_interface;
extern crate rustc_middle;

use self::rustc_driver::{Callbacks, Compilation};
use self::rustc_hir::{
    self as hir,
    def::{DefKind, Res},
    def_id::DefId,
    intravisit::{self, Visitor},
};
use self::rustc_interface::interface;
use self::rustc_middle::ty::{self, TyCtxt};
use std::fmt::Write as _;

#[allow(dead_code)]
fn main() {
    std::process::exit(wrapper());
}

pub fn wrapper() -> i32 {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|arg| arg == "--live-analysis") {
        args.remove(0);
    }
    if args.is_empty() {
        return 1;
    }
    // Cargo's workspace wrapper sees build scripts, procedural macros,
    // and their private helper crates too. They run on the build host
    // and may emit no library metadata at all.
    let outside = std::env::var("WZ_NATIVE_RETAINED").is_ok_and(|units| {
        !args
            .windows(2)
            .any(|pair| pair[0] == "--crate-name" && units.split(',').any(|name| name == pair[1]))
    });
    if outside
        || std::env::var_os("CARGO_MANIFEST_DIR").is_none()
        || (std::env::var_os("WZ_NATIVE_BINARY_ONLY").is_some()
            && std::env::var_os("CARGO_BIN_NAME").is_none())
        || (std::env::var_os("WZ_NATIVE_IMAGE").is_none()
            && !args.iter().any(|a| a.ends_with(".rs")))
    {
        return std::process::Command::new(&args[0])
            .args(&args[1..])
            .status()
            .ok()
            .and_then(|s| s.code())
            .unwrap_or(1);
    }
    let Ok(sysroot) = std::env::var("WZ_NATIVE_SYSROOT") else {
        return 1;
    };
    args.extend(["--sysroot".into(), sysroot]);
    run(&args)
}

pub fn run(args: &[String]) -> i32 {
    let Some(path) = std::env::var_os("WZ_NATIVE_FACTS") else {
        eprintln!("WZ_NATIVE_FACTS is required");
        return 1;
    };
    let mut collector = Collector(None);
    let status = rustc_driver::catch_with_exit_code(|| {
        rustc_driver::compiler_entrypoint(args, &mut collector);
    });
    if status != std::process::ExitCode::SUCCESS {
        return 1;
    }
    let Some((name, records)) = collector.0 else {
        return 1;
    };
    let file = if std::env::var_os("WZ_NATIVE_IMAGE").is_some() {
        "image.facts".to_owned()
    } else if let Some(suffix) = args.iter().find_map(|a| a.strip_prefix("extra-filename=")) {
        format!("lib{name}{suffix}.rmeta")
    } else {
        return 1;
    };
    let path = std::path::PathBuf::from(path).join(file);
    if let Err(err) = std::fs::write(&path, records) {
        eprintln!("cannot write {path:?}: {err}");
        return 1;
    }
    0
}

// Use the defining crate even for renamed imports and local definitions.
fn path(tcx: TyCtxt<'_>, id: DefId) -> String {
    let suffix = tcx.def_path(id).to_string_no_crate_verbose();
    format!("{}{suffix}", tcx.crate_name(id.krate))
}

struct Collector(Option<(String, String)>);

impl Callbacks for Collector {
    fn after_analysis<'tcx>(&mut self, _: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        if tcx.sess.dcx().has_errors_or_delayed_bugs().is_some() {
            return Compilation::Stop;
        }
        let mut records = String::new();
        // A macro or build-script environment change can rewrite retained
        // code while the user's source bytes stay unchanged. Only collect
        // expanded bodies for the selected application units in Cargo-backed sessions.
        let name = tcx.crate_name(hir::def_id::LOCAL_CRATE).to_string();
        let expanded = std::env::var_os("WZ_NATIVE_RETAINED").is_some();
        for id in tcx.hir_body_owners() {
            let sig = match tcx.def_kind(id) {
                DefKind::Fn | DefKind::AssocFn => {
                    Some(tcx.fn_sig(id).instantiate_identity().skip_normalization())
                }
                DefKind::Closure | DefKind::Const | DefKind::AssocConst | DefKind::AnonConst => {
                    None
                }
                _ => continue,
            };
            let caller = path(tcx, id.to_def_id());
            let signature = match sig {
                Some(sig) => ty::Ty::new_fn_ptr(tcx, sig).to_string(),
                None => "non-callable owner".to_owned(),
            };
            let signature = signature.replace(['\t', '\n', '\r'], " ");
            writeln!(records, "F\t{caller}\t{signature}").unwrap();
            let body = tcx.hir_body_owned_by(id);
            if expanded {
                let text = rustc_hir_pretty::id_to_string(&tcx, body.value.hir_id);
                writeln!(records, "B\t{caller}\t{text:?}").unwrap();
            }
            let mut scan = Scan {
                tcx,
                types: tcx.typeck(body.value.hir_id.owner.def_id),
                owner: id.to_def_id(),
                caller: &caller,
                records: &mut records,
                callee: None,
            };
            if let Some(sig) = sig {
                let sig = sig.skip_binder();
                scan.check_type(sig.output());
                for &t in sig.inputs() {
                    scan.check_type(t);
                }
            } else {
                scan.reject("non-callable owner");
            }
            // Default Visitor skips nested owners. Each closure gets its own F row.
            scan.visit_body(body);
        }
        self.0 = Some((name, records));
        Compilation::Continue
    }
}

struct Scan<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    types: &'tcx ty::TypeckResults<'tcx>,
    owner: DefId,
    caller: &'a str,
    callee: Option<hir::HirId>,
    records: &'a mut String,
}

impl<'tcx> Scan<'_, 'tcx> {
    fn reject(&mut self, why: &str) {
        writeln!(self.records, "X\t{}\t{why}", self.caller).unwrap();
    }

    fn edge(&mut self, id: DefId) {
        writeln!(self.records, "C\t{}\t{}", self.caller, path(self.tcx, id)).unwrap();
        if self.tcx.is_foreign_item(id) {
            self.reject("foreign item");
        }
    }

    fn check_type(&mut self, t: ty::Ty<'tcx>) {
        match t.peel_refs().kind() {
            // A local value can run arbitrary user code through Drop, Display
            // or an auto-deref without any explicit call in this body. Keep
            // custom types out of the action until those edges are proven.
            ty::Adt(def, _) => {
                let name = path(self.tcx, def.did());
                if !name.starts_with("core::")
                    && !name.starts_with("alloc::")
                    && !name.starts_with("std::")
                {
                    self.reject(&format!("unverified value type {name}"));
                    if !def.did().is_local() {
                        writeln!(self.records, "R\t{}\t{name}", self.caller).unwrap();
                    }
                }
            }
            ty::Closure(..) | ty::Coroutine(..) => self.reject("callback or coroutine"),
            ty::RawPtr(..) => self.reject("raw pointer"),
            ty::FnPtr(..) => self.reject("function pointer"),
            ty::Dynamic(..) => self.reject("trait object"),
            _ => {}
        }
    }
}

impl<'tcx> Visitor<'tcx> for Scan<'_, 'tcx> {
    fn visit_path(&mut self, p: &hir::Path<'tcx>, _: hir::HirId) {
        if let Res::Def(kind, id) = p.res {
            if matches!(kind, DefKind::Static { .. }) {
                self.reject(&format!("static access {}", path(self.tcx, id)));
            }
            if !id.is_local() {
                writeln!(self.records, "R\t{}\t{}", self.caller, path(self.tcx, id)).unwrap();
            }
        }
        intravisit::walk_path(self, p);
    }

    fn visit_expr(&mut self, e: &'tcx hir::Expr<'tcx>) {
        use hir::ExprKind as E;
        if let Some(t) = self.types.expr_ty_opt(e) {
            self.check_type(t);
            if let ty::FnDef(id, _) = *t.kind()
                && self.callee != Some(e.hir_id)
            {
                self.reject("function used as a value");
                writeln!(self.records, "R\t{}\t{}", self.caller, path(self.tcx, id)).unwrap();
            }
        }
        let previous = self.callee.take();
        if let E::Call(f, _) = e.kind {
            self.callee = Some(f.hir_id);
        }
        let call = match e.kind {
            E::Closure(_) => {
                self.reject("unverified callback");
                None
            }
            E::Call(f, _) => match *self.types.expr_ty(f).peel_refs().kind() {
                ty::FnDef(id, args) => Some((id, args.skip_binder())),
                ty::Closure(id, _) => {
                    self.edge(id);
                    None
                }
                _ => {
                    self.reject("indirect call");
                    None
                }
            },
            E::InlineAsm(..) => {
                self.reject("inline assembly");
                None
            }
            E::Block(b, _)
                if matches!(
                    b.rules,
                    hir::BlockCheckMode::UnsafeBlock(hir::UnsafeSource::UserProvided)
                ) =>
            {
                self.reject("unsafe block");
                None
            }
            E::Path(..) => None,
            _ => match self.types.type_dependent_def_id(e.hir_id) {
                Some(id) if self.tcx.def_kind(id) == DefKind::AssocFn => {
                    Some((id, self.types.node_args(e.hir_id)))
                }
                _ => {
                    if matches!(e.kind, E::MethodCall(..)) {
                        self.reject("unresolved method");
                    }
                    None
                }
            },
        };
        if let Some((id, args)) = call {
            if self.tcx.def_kind(id) == DefKind::AssocFn {
                let env = ty::TypingEnv::post_analysis(self.tcx, self.owner);
                match ty::Instance::try_resolve(self.tcx, env, id, args) {
                    Ok(Some(i)) if matches!(i.def, ty::InstanceKind::Item(_)) => {
                        self.edge(i.def_id());
                    }
                    _ => self.reject("indirect method call"),
                }
            } else {
                self.edge(id);
            }
        }
        intravisit::walk_expr(self, e);
        self.callee = previous;
    }
}
