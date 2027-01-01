use super::*;
use rustc_driver::{Callbacks, Compilation};
use rustc_interface::interface;

const BASE: &str = r#"
pub fn stale(a: i32, b: i32) -> bool {
    let check = |x: i32| {
        let positive = |y| y > 0;
        positive(x) && x > a
    };
    check(b)
}
pub fn generic<T>(_: T) -> bool {
    let compare = |n: i32| n < 1;
    compare(2)
}
pub fn leaky(a: i32) -> impl Fn(i32) -> i32 {
    move |x| x + a
}
pub async fn future() -> i32 { 7 }
"#;

#[derive(Clone, Copy)]
enum Edit {
    Baseline,
    Parent,
    Body,
    Reshape(usize),
    Reject,
}

struct Probe {
    source: PathBuf,
    base: Option<DeltaAbiFingerprint>,
    edit: Edit,
}

impl Callbacks for Probe {
    fn after_analysis<'tcx>(
        &mut self,
        _: &interface::Compiler,
        tcx: TyCtxt<'tcx>,
    ) -> Compilation {
        if matches!(self.edit, Edit::Baseline) {
            self.base = Some(compute_crate_abi_fingerprint(tcx));
            return Compilation::Stop;
        }
        let base = self.base.as_ref().unwrap();
        let changed = canonicalize_changed_set(std::slice::from_ref(&self.source));
        let mut owners = FxHashSet::default();
        let diff = diff_changed_files(tcx, base, &changed, true, None, None, Some(&mut owners));
        if matches!(self.edit, Edit::Reject) {
            assert!(matches!(diff, Err(DeltaFallbackReason::NewMonoItem(_)
                | DeltaFallbackReason::SignatureChanged(_) | DeltaFallbackReason::LayoutChanged(_))));
            return Compilation::Stop;
        }
        let (roots, symbols, new_defs, _) = diff.unwrap();
        assert_eq!(roots.len(), 1);
        assert_eq!(tcx.item_name(roots[0].def_id()).as_str(), "stale");
        assert_eq!(symbols.len(), 1);
        if !matches!(self.edit, Edit::Reshape(_)) {
            assert!(new_defs.is_empty());
        }
        if matches!(self.edit, Edit::Body) {
            assert!(owners.contains(&roots[0].def_id().expect_local()));
            assert!(collect_changed_file_delta(tcx, base, &changed, true, None, None).is_err());
        }
        let expected_private = match self.edit {
            Edit::Reshape(n) => n,
            _ => 2,
        };
        let private = closures::private_instances(tcx, &roots, &owners).unwrap();
        assert_eq!(private.len(), expected_private);
        let module = lower_driver_delta_module(
            tcx, "closure_edit", &roots, &private, &new_defs, None, |_| Ok(true),
        ).unwrap();
        for inst in private {
            let name = tcx.symbol_name(inst).name;
            assert_ne!(symbols[0], name);
            let mut defs = module.ir.functions.iter().filter(|f| f.name == name);
            assert_eq!(defs.next().unwrap().meta.linkage, Linkage::Internal);
            assert!(defs.next().is_none());
        }
        Compilation::Stop
    }
}

#[test]
fn closure_edits_rebuild_owner_and_private_instance() {
    let dir = scratch_dir("closure_edits");
    let source = dir.join("lib.rs");
    let args = vec![
        "rustc".to_string(), "--crate-type=lib".into(), "--crate-name=closure_edit".into(),
        "--edition=2024".into(), "--sysroot".into(), test_rustc_sysroot(),
        source.to_str().unwrap().into(), "-o".into(), dir.join("lib.rlib").to_str().unwrap().into(),
    ];
    let supports_reshape = cfg!(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")),
    ));
    let reshape_mode = if supports_reshape { Edit::Reshape(2) } else { Edit::Reject };
    let add_mode = if supports_reshape { Edit::Reshape(3) } else { Edit::Reject };
    let remove_mode = if supports_reshape { Edit::Reshape(1) } else { Edit::Reject };
    let mut probe = Probe { source, base: None, edit: Edit::Baseline };
    for (edit, text) in [
        (Edit::Baseline, BASE.to_owned()),
        (Edit::Parent, BASE.replace("let check", "let _pad = b;\n    let check")),
        (Edit::Parent, BASE.replace("check(b)", "!check(b)")),
        (Edit::Body, BASE.replace("x > a", "x >= a")),
        (Edit::Body, BASE.replace("y > 0", "y >= 0")),
        (reshape_mode, BASE.replace("x > a", "x > b")),
        (reshape_mode, BASE.replace("x: i32|", "x: i64|").replace("x > a", "x > a as i64")
            .replace("check(b)", "check(b as i64)")),
        (add_mode, BASE.replace("let check", "let early = |z: i32| z == a;\n    if early(b) { return true; }\n    let check")),
        (remove_mode, BASE.replace("let positive = |y| y > 0;\n        positive(x) && x > a", "x > 0 && x > a")),
        (Edit::Reject, BASE.replace("n < 1", "n < 0")),
        (Edit::Reject, BASE.replace("x + a", "x + a + 1")),
        (Edit::Reject, BASE.replace("{ 7 }", "{ 8 }")),
    ] {
        probe.edit = edit;
        fs::write(&probe.source, text).unwrap();
        let status = rustc_driver::catch_with_exit_code(|| {
            crate::rustc_compat::run_rustc_driver_with_callbacks(&args, &mut probe);
        });
        assert_eq!(status, std::process::ExitCode::SUCCESS);
    }
    fs::remove_dir_all(dir).unwrap();
}
