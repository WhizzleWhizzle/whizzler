//! One-shot scope witness for an analysis trial. Run after expansion to
//! inspect resolved HIR, never to publish artifacts or answer diagnostics.
use rustc_driver::{Callbacks, Compilation};
use rustc_hir::{
    self as hir,
    def::DefKind,
    intravisit::{self, Visitor},
};
use rustc_interface::interface;
use rustc_middle::ty::TyCtxt;
use std::path::PathBuf;

#[path = "analysis_control.rs"]
mod analysis_control;

#[cfg(wz_rustc_1_101_plus)]
#[path = "../../live_analysis.rs"]
mod live_analysis;

pub(super) fn dispatch() {
    #[cfg(wz_rustc_1_101_plus)]
    if let Some(arg) = std::env::args_os().nth(1) {
        if arg == "--live-analysis-id" {
            println!("{} {}", rustc_interface::util::rustc_version_str().unwrap_or("unknown"),
                blake3::hash(include_bytes!("../../live_analysis.rs")));
            std::process::exit(0);
        }
        // Cargo's workspace wrapper convention passes rustc as argv[1].
        if arg == "--live-analysis" || (std::env::var_os("WZ_NATIVE_FACTS").is_some()
            && std::env::var_os("WZ_NATIVE_RUSTC").as_ref() == Some(&arg)) {
            std::process::exit(live_analysis::wrapper());
        }
    }
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--analysis-control")) {
        std::process::exit(analysis_control::run());
    }
    if std::env::args_os().nth(1).as_deref() != Some(std::ffi::OsStr::new("--analysis-local-const"))
    {
        return;
    }
    let mut args = std::env::args().skip(2);
    let mut witness = Scope {
        file: PathBuf::from(args.next().unwrap_or_default()),
        offset: args
            .next()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX),
        literal: args.next().unwrap_or_default(),
        found: false,
    };
    let argv: Vec<_> = args.collect();
    let status = rustc_driver::catch_with_exit_code(|| {
        rustc_codegen_whizzler_v2::rustc_compat::run_rustc_driver_with_callbacks(&argv, &mut witness);
    });
    if status == std::process::ExitCode::SUCCESS && witness.found {
        println!("wz-local-const-v1");
        std::process::exit(0)
    }
    std::process::exit(1)
}

struct Scope {
    file: PathBuf,
    offset: usize,
    literal: String,
    found: bool,
}

impl Callbacks for Scope {
    fn after_expansion<'tcx>(&mut self, _: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        self.found = self.check(tcx) == Some(true);
        Compilation::Stop
    }
}

impl Scope {
    fn check(&self, tcx: TyCtxt<'_>) -> Option<bool> {
        let sm = tcx.sess.source_map();
        let mut matches = tcx.hir_body_owners().filter(|&id| {
            if !matches!(tcx.def_kind(id), DefKind::Const { .. }) {
                return false;
            }
            let expr = tcx.hir_body_owned_by(id).value;
            if expr.span.from_expansion() || !matches!(expr.kind, hir::ExprKind::Lit(_)) {
                return false;
            }
            let lo = sm.lookup_byte_offset(expr.span.lo());
            lo.pos.0 as usize == self.offset
                && sm.span_to_snippet(expr.span).ok().as_ref() == Some(&self.literal)
                && std::fs::canonicalize(lo.sf.name.prefer_local_unconditionally().to_string())
                    .ok()
                    .as_ref()
                    == Some(&self.file)
        });
        let id = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        let parent = tcx.local_parent(id);
        let hir::Node::Item(item) = tcx.hir_node_by_def_id(parent) else {
            return None;
        };
        let hir::ItemKind::Fn { generics, .. } = item.kind else {
            return None;
        };
        if !item.vis_span.is_empty()
            || item.span.from_expansion()
            || generics
                .params
                .iter()
                .any(|param| !matches!(param.kind, hir::GenericParamKind::Lifetime { .. }))
            || tcx.is_const_fn(parent)
            || tcx.def_span(id).from_expansion()
        {
            return None;
        }
        // A nested function, type, closure or constant could capture the
        // value. Only allow other literal constants alongside this one.
        let items = tcx.hir_crate_items(());
        for child in items.definitions().chain(items.nested_bodies()) {
            if child.is_top_level_module() || tcx.local_parent(child) != parent {
                continue;
            }
            if !matches!(tcx.def_kind(child), DefKind::Const { .. })
                || !matches!(
                    tcx.hir_body_owned_by(child).value.kind,
                    hir::ExprKind::Lit(_)
                )
            {
                return None;
            }
        }
        let mut uses = Uses {
            target: id.to_def_id(),
            paths: 0,
            comparisons: 0,
        };
        uses.visit_body(tcx.hir_body_owned_by(parent));
        Some(uses.paths > 0 && uses.paths == uses.comparisons)
    }
}

struct Uses {
    target: hir::def_id::DefId,
    paths: usize,
    comparisons: usize,
}
impl<'tcx> Visitor<'tcx> for Uses {
    fn visit_path(&mut self, path: &hir::Path<'tcx>, _: hir::HirId) {
        if path.res.opt_def_id() == Some(self.target) {
            self.paths += 1;
        }
        intravisit::walk_path(self, path);
    }
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        if let hir::ExprKind::Binary(op, l, r) = expr.kind
            && op.node.is_comparison()
            && !expr.span.from_expansion()
        {
            for operand in [l, r] {
                if let hir::ExprKind::Path(hir::QPath::Resolved(None, path)) = operand.kind
                    && path.res.opt_def_id() == Some(self.target)
                {
                    self.comparisons += 1;
                }
            }
        }
        intravisit::walk_expr(self, expr);
    }
}
