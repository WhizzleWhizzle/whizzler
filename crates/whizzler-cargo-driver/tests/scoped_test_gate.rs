//! Gate tests for Phase 2b-2 (`TS-1909`): call-graph-scoped test selection,
//! fail-closed fallback rules, Cargo-env-faithful direct `libtest` execution,
//! failure persistence across runs, `--all-tests` CLI stripping, and sub-50ms startup.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use serde_json::json;

use whizzler_conductor::envplan::child::ConductorEnv;
use whizzler_conductor::hotedit::recipe::SourceStamp;
use whizzler_conductor::hotedit::test_scope::failures::{FailureStore, TestRootsStore};
use whizzler_conductor::hotedit::test_scope::graph::{
    FallbackReason, GraphError, SelectionInput, TestGraph, TestSelection, demangle_legacy_path,
    demangle_v0_path, select_tests, testgraph_path,
};
use whizzler_conductor::hotedit::test_scope::runner::{
    TestExecSpec, build_cargo_test_env, build_libtest_argv, parse_test_args,
    run_test_binary_with_writers, scoped_notice,
};
use whizzler_conductor::hotedit::test_scope::{
    SCOPED_TESTS_ENV, is_subset_target_or_package_invocation, scoped_tests_enabled,
};
use whizzler_conductor::seams::RunCode;
use whizzler_conductor::surface::buildflags::strip_build_flags;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("wz-scoped-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(std::fs::canonicalize(&p).unwrap_or(p))
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn words(xs: &[&str]) -> Vec<OsString> {
    xs.iter().map(OsString::from).collect()
}

fn sample_graph(root: &Path) -> TestGraph {
    let f_a = root.join("src/a.rs").to_string_lossy().into_owned();
    let f_b = root.join("src/b.rs").to_string_lossy().into_owned();
    let mut file_to_tests = BTreeMap::new();
    file_to_tests.insert(f_a, vec!["tests::test_a1".into(), "tests::test_a2".into()]);
    file_to_tests.insert(f_b, vec!["tests::test_b1".into()]);
    let mut def_to_tests = BTreeMap::new();
    def_to_tests.insert("demo::a::fn_a1".into(), vec!["tests::test_a1".into()]);
    def_to_tests.insert("demo::b::fn_b1".into(), vec!["tests::test_b1".into()]);
    TestGraph {
        version: 1,
        crate_name: "demo".into(),
        all_tests: vec![
            "tests::test_a1".into(),
            "tests::test_a2".into(),
            "tests::test_b1".into(),
            "tests::test_c1".into(),
            "tests::test_c2".into(),
            "tests::test_c3".into(),
            "tests::test_always".into(),
        ],
        always_run: vec!["tests::test_always".into()],
        file_to_tests,
        def_to_tests,
        global_fallback_reason: None,
    }
}

#[test]
fn scoped_selection_picks_affected_always_run_and_prior_failures() {
    let tmp = TempDir::new("select");
    let g = sample_graph(&tmp.0);
    let f_a = tmp.0.join("src/a.rs");
    let f_b = tmp.0.join("src/b.rs");
    let known: BTreeSet<PathBuf> = [f_a.clone(), f_b.clone()].into_iter().collect();

    // Symbol-level precision: editing `demo::a::fn_a1` picks ONLY `test_a1`, plus
    // `always_run` (`test_always`) and prior failure (`test_c2`), NOT `test_a2` or `test_b1`.
    let sel = select_tests(
        Ok(&g),
        &SelectionInput {
            changed_files: vec![f_a.clone()],
            changed_symbols: vec!["demo::a::fn_a1".into()],
            known_files: Some(known.clone()),
            prior_failures: ["tests::test_c2".to_string()].into_iter().collect(),
            tree_top: Some(tmp.0.clone()),
            ..SelectionInput::default()
        },
    );
    assert_eq!(
        sel,
        TestSelection::Scoped {
            tests: vec![
                "tests::test_a1".into(),
                "tests::test_always".into(),
                "tests::test_c2".into(),
            ],
            total: 7,
        }
    );

    // File-level fallback when no symbol matches: editing `src/a.rs` picks `test_a1`, `test_a2`, `test_always`.
    let sel_file = select_tests(
        Ok(&g),
        &SelectionInput {
            changed_files: vec![f_a.clone()],
            known_files: Some(known.clone()),
            tree_top: Some(tmp.0.clone()),
            ..SelectionInput::default()
        },
    );
    assert_eq!(
        sel_file,
        TestSelection::Scoped {
            tests: vec![
                "tests::test_a1".into(),
                "tests::test_a2".into(),
                "tests::test_always".into(),
            ],
            total: 7,
        }
    );

    // Legacy symbol demangling works for `def_to_tests` lookup.
    assert_eq!(
        demangle_legacy_path("_ZN4demo1a5fn_a117h0123456789abcdefE").as_deref(),
        Some("demo::a::fn_a1")
    );

    // Rust v0 symbol demangling (RFC 2603, default on rustc 1.101.0) works for `def_to_tests`
    // lookup across free fns, nested modules, closures, generics, and Mach-O leading `_`.
    assert_eq!(
        demangle_v0_path("_RNvCsj3ky8wgBTLt_7corelib14compute_scalar").as_deref(),
        Some("corelib::compute_scalar")
    );
    assert_eq!(
        demangle_v0_path("__RNvNtCs7wInYKatUNe_7corelib2m04f0_0").as_deref(),
        Some("corelib::m0::f0_0")
    );
    assert_eq!(
        demangle_v0_path("__RNCNvCs7wInYKatUNe_7corelib13with_closures0B3_").as_deref(),
        Some("corelib::with_closures::{closure#0}")
    );
    assert_eq!(
        demangle_v0_path("__RNCNvCs7wInYKatUNe_7corelib13with_closuress_0B3_").as_deref(),
        Some("corelib::with_closures::{closure#1}")
    );
    assert_eq!(
        demangle_v0_path("__RINvCs7wInYKatUNe_7corelib10generic_fnxEB2_").as_deref(),
        Some("corelib::generic_fn")
    );
    // Complex/unhandled v0 forms fail closed (`None` -> file-level scoping).
    assert_eq!(demangle_v0_path("_RNvMs_Cs7wInYKatUNe_7corelibNtB4_3Foo3bar"), None);
    assert_eq!(demangle_v0_path("_R1NvCs7wInYKatUNe_7corelib3foo"), None);

    // End-to-end v0 symbol-level scoping picks ONLY `test_a1` + `test_always` (2/7), NOT `test_a2`.
    let sel_v0 = select_tests(
        Ok(&g),
        &SelectionInput {
            changed_files: vec![f_a.clone()],
            changed_symbols: vec!["_RNvNtCsj3ky8wgBTLt_4demo1a5fn_a1".into()],
            known_files: Some(known.clone()),
            tree_top: Some(tmp.0.clone()),
            ..SelectionInput::default()
        },
    );
    assert_eq!(
        sel_v0,
        TestSelection::Scoped {
            tests: vec!["tests::test_a1".into(), "tests::test_always".into()],
            total: 7,
        }
    );

    // Bare unmangled `#[no_mangle]` / `#[export_name]` symbols must NEVER prefix-collide
    // with `crate::<sym>` in `def_to_tests`; they fail closed to `file_to_tests`.
    let mut g_bare = g.clone();
    g_bare.def_to_tests.insert("demo::foo".into(), vec!["tests::test_a1".into()]);
    let sel_bare = select_tests(
        Ok(&g_bare),
        &SelectionInput {
            changed_files: vec![f_a.clone()],
            changed_symbols: vec!["foo".into()],
            known_files: Some(known.clone()),
            tree_top: Some(tmp.0.clone()),
            ..SelectionInput::default()
        },
    );
    assert_eq!(
        sel_bare,
        TestSelection::Scoped {
            tests: vec![
                "tests::test_a1".into(),
                "tests::test_a2".into(),
                "tests::test_always".into(),
            ],
            total: 7,
        },
        "bare unmangled symbol `foo` must fall back to file_to_tests instead of colliding with demo::foo"
    );
}

#[test]
fn fail_closed_rules_fall_back_to_run_all() {
    let tmp = TempDir::new("failclosed");
    let mut g = sample_graph(&tmp.0);
    let f_a = tmp.0.join("src/a.rs");

    // 1. Missing or corrupt graph.
    assert_eq!(
        select_tests(Err(&GraphError::Missing), &SelectionInput::default()),
        TestSelection::RunAll { reason: FallbackReason::MissingGraph, total: None }
    );
    assert!(matches!(
        select_tests(Err(&GraphError::Corrupt("bad".into())), &SelectionInput::default()),
        TestSelection::RunAll { reason: FallbackReason::CorruptGraph(_), .. }
    ));

    // 2. New/deleted/non-.rs file fails closed.
    assert_eq!(
        select_tests(
            Ok(&g),
            &SelectionInput {
                changed_files: vec![tmp.0.join("Cargo.toml")],
                ..SelectionInput::default()
            }
        ),
        TestSelection::RunAll { reason: FallbackReason::NewOrDeletedFile, total: Some(7) }
    );

    // 3. Stale prior failure fails closed.
    assert!(matches!(
        select_tests(
            Ok(&g),
            &SelectionInput {
                changed_files: vec![f_a.clone()],
                prior_failures: ["tests::renamed_deleted".to_string()].into_iter().collect(),
                ..SelectionInput::default()
            }
        ),
        TestSelection::RunAll { reason: FallbackReason::StalePriorFailure(_), .. }
    ));

    // 4. >80% threshold fails closed (6/7 = 85.7% > 80%).
    let sel_thresh = select_tests(
        Ok(&g),
        &SelectionInput {
            changed_files: vec![f_a.clone()],
            prior_failures: [
                "tests::test_b1",
                "tests::test_c1",
                "tests::test_c2",
                "tests::test_c3",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            ..SelectionInput::default()
        },
    );
    assert!(matches!(
        sel_thresh,
        TestSelection::RunAll { reason: FallbackReason::ThresholdExceeded { .. }, .. }
    ));

    // 5. Global fallback reason (e.g. global_asm / inventory).
    g.global_fallback_reason = Some("global_asm".into());
    assert_eq!(
        select_tests(Ok(&g), &SelectionInput { changed_files: vec![f_a], ..SelectionInput::default() }),
        TestSelection::RunAll {
            reason: FallbackReason::GlobalFallback("global_asm".into()),
            total: Some(7)
        }
    );
}

#[test]
fn cli_flag_env_and_libtest_argv_contracts() {
    let (kept, flags) = strip_build_flags(&words(&["test", "--all-tests", "--lib", "--", "--nocapture"])).unwrap();
    assert!(flags.all_tests);
    assert_eq!(kept, words(&["test", "--lib", "--", "--nocapture"]));

    let env_default = ConductorEnv::default();
    assert!(scoped_tests_enabled(&env_default, false));
    assert!(!scoped_tests_enabled(&env_default, true));
    let env_off = ConductorEnv::seeded_with([(OsString::from(SCOPED_TESTS_ENV), OsString::from("0"))]);
    assert!(!scoped_tests_enabled(&env_off, false));

    let parsed_plain = parse_test_args(&words(&["test", "--lib", "--", "--nocapture"]));
    assert!(!parsed_plain.has_user_filter && !parsed_plain.has_list);
    let argv = build_libtest_argv(
        &TestSelection::Scoped {
            tests: vec!["t1".into(), "t2".into()],
            total: 10,
        },
        &parsed_plain,
    );
    assert_eq!(argv, words(&["--nocapture", "--exact", "t1", "t2"]));

    let parsed_filter = parse_test_args(&words(&["test", "my_filter"]));
    assert!(parsed_filter.has_user_filter);
    let parsed_list = parse_test_args(&words(&["test", "--", "--list"]));
    assert!(parsed_list.has_list);
    for subset_or_terse in [
        &["test", "--", "--ignored"][..],
        &["test", "--", "--skip", "t_fail"][..],
        &["test", "--", "--exclude-should-panic"][..],
        &["test", "--", "--quiet"][..],
        &["test", "--", "-q"][..],
    ] {
        let p = parse_test_args(&words(subset_or_terse));
        assert!(p.has_user_filter, "{subset_or_terse:?} must mark has_user_filter");
    }

    assert_eq!(
        scoped_notice(2, 10),
        "[whizzler] scoped tests: running 2/10 affected tests (use --all-tests to run all)"
    );
}

#[test]
fn failure_store_persists_global_unknown_and_filtered_runs_never_wipe_failures() {
    let tmp = TempDir::new("failstore-soundness");
    let delta = tmp.0.join("delta");
    std::fs::create_dir_all(&delta).unwrap();
    let bin = tmp.0.join("bin_a");
    let bin_b = tmp.0.join("bin_b");

    // 1. Empty-bins unknown failure (cold Cargo exit 101 before hot-state exists) must persist!
    let mut store = FailureStore::load(&delta);
    store.mark_unknown_failures(&[]);
    store.save(&delta).unwrap();
    let reloaded = FailureStore::load(&delta);
    assert!(reloaded.global_unknown_failure);
    assert!(reloaded.has_unknown_failure(&bin));
    assert!(reloaded.has_unknown_failure(&bin_b));

    // Only explicit full-suite clearance drops global_unknown_failure.
    let mut cleared = reloaded;
    cleared.clear_global_unknown_failure();
    cleared.save(&delta).unwrap();
    let after_clear = FailureStore::load(&delta);
    assert!(!after_clear.has_unknown_failure(&bin));

    // 1b. Corrupt test-failures.json must NEVER be wiped by a filtered save!
    std::fs::write(delta.join("test-failures.json"), "{corrupt json").unwrap();
    let mut corrupt_store = FailureStore::load(&delta);
    assert!(corrupt_store.corrupt && corrupt_store.global_unknown_failure);
    corrupt_store.record_run(
        &bin,
        &["t_unrelated".to_string()].into_iter().collect(),
        &BTreeSet::new(),
        0,
        false,
    );
    corrupt_store.save(&delta).unwrap();
    let after_filtered = FailureStore::load(&delta);
    assert!(
        after_filtered.has_unknown_failure(&bin) && after_filtered.has_unknown_failure(&bin_b),
        "filtered save after corrupt failure store must preserve global_unknown_failure"
    );

    // 1c. Subset target/package invocations must be detected so they never clear shelf-wide failure.
    assert!(is_subset_target_or_package_invocation(&words(&["test", "--lib"])));
    assert!(is_subset_target_or_package_invocation(&words(&["test", "-p", "pkg_a"])));
    assert!(is_subset_target_or_package_invocation(&words(&["test", "-ppkg_a"])));
    assert!(is_subset_target_or_package_invocation(&words(&["test", "--manifest-path", "crates/a/Cargo.toml"])));
    assert!(is_subset_target_or_package_invocation(&words(&["test", "--manifest-path=crates/a/Cargo.toml"])));
    assert!(is_subset_target_or_package_invocation(&words(&["test", "--test=integ"])));
    assert!(!is_subset_target_or_package_invocation(&words(&["test"])));
    assert!(!is_subset_target_or_package_invocation(&words(&["test", "--workspace"])));
    assert!(!is_subset_target_or_package_invocation(&words(&["test", "--", "--nocapture"])));

    // 2. build_cargo_test_env forwards custom build.rs cargo:rustc-env=* while blocking wrappers.
    let pkg = tmp.0.join("pkg");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::write(pkg.join("Cargo.toml"), "[package]\nname = \"envdemo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
    let spec = TestExecSpec {
        binary: bin.clone(),
        package_dir: pkg,
        target_dir: tmp.0.clone(),
        profile_dir: tmp.0.clone(),
        workspace_root: None,
        cargo_bin: None,
        rustc_bin: None,
        host_triple: None,
        recipe_env: vec![
            ("MY_BUILD_RS_KEY".into(), "from_build_script".into()),
            ("RUSTC_WRAPPER".into(), "/bad/wrapper".into()),
        ],
        extra_lib_dirs: Vec::new(),
        sibling_bins: BTreeMap::new(),
        base_env: ConductorEnv::default(),
    };
    let built_env = build_cargo_test_env(&spec).unwrap();
    assert_eq!(built_env.text("MY_BUILD_RS_KEY"), Some("from_build_script"));
    assert_eq!(built_env.text("RUSTC_WRAPPER"), None);
}

#[test]
fn direct_libtest_execution_persists_failures_and_clears_on_pass() {
    let tmp = TempDir::new("exec");
    let pkg = tmp.0.join("pkg");
    let delta = tmp.0.join("delta");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::create_dir_all(&delta).unwrap();
    std::fs::write(
        pkg.join("Cargo.toml"),
        "[package]\nname = \"mini\"\nversion = \"0.2.3\"\nedition = \"2021\"\n",
    )
    .unwrap();
    let src = pkg.join("src/lib.rs");
    std::fs::write(
        &src,
        r#"
#[test]
fn t_pass() {
    assert_eq!(std::env::var("CARGO_PKG_NAME").unwrap(), "mini");
    assert_eq!(std::env::var("CARGO_PKG_VERSION").unwrap(), "0.2.3");
    assert!(std::env::var("CARGO_MANIFEST_DIR").unwrap().ends_with("pkg"));
}

#[test]
fn t_fail_when_env_set() {
    assert!(std::env::var("WZ_FORCE_FAIL").is_err(), "forced failure");
}

#[test]
fn t_unrelated() {
    assert_eq!(2 + 2, 4);
}
"#,
    )
    .unwrap();

    let bin = tmp.0.join(format!("mini_test{}", std::env::consts::EXE_SUFFIX));
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let status = Command::new(&rustc)
        .args(["--edition=2021", "--test", "-C", "opt-level=0"])
        .arg(&src)
        .arg("-o")
        .arg(&bin)
        .status()
        .expect("compile test harness");
    assert!(status.success(), "rustc --test failed");

    // Write matching v1 `.whizzler-testgraph` sidecar and verify round-trip loading.
    let tg = json!({
        "version": 1,
        "crate_name": "mini",
        "all_tests": ["t_fail_when_env_set", "t_pass", "t_unrelated"],
        "always_run": [],
        "file_to_tests": { src.to_string_lossy().as_ref(): ["t_pass", "t_fail_when_env_set"] },
        "def_to_tests": {},
        "global_fallback_reason": null
    });
    std::fs::write(testgraph_path(&bin), tg.to_string()).unwrap();
    assert_eq!(TestGraph::load_for_binary(&bin).unwrap().all_tests.len(), 3);

    let mut failing_env = ConductorEnv::inherit();
    failing_env.set("WZ_FORCE_FAIL", "1");
    let spec_fail = TestExecSpec {
        binary: bin.clone(),
        package_dir: pkg.clone(),
        target_dir: tmp.0.clone(),
        profile_dir: tmp.0.clone(),
        workspace_root: None,
        cargo_bin: None,
        rustc_bin: None,
        host_triple: None,
        recipe_env: Vec::new(),
        extra_lib_dirs: Vec::new(),
        sibling_bins: BTreeMap::new(),
        base_env: failing_env,
    };

    let sel = TestSelection::Scoped {
        tests: vec!["t_pass".into(), "t_fail_when_env_set".into()],
        total: 3,
    };
    let largs = parse_test_args(&words(&["test"]));
    let mut out_buf = Vec::new();
    let mut err_buf = Vec::new();
    let started = Instant::now();
    let res = run_test_binary_with_writers(&spec_fail, &sel, &largs, &mut out_buf, &mut err_buf).unwrap();
    let elapsed = started.elapsed();
    assert_eq!(res.code, RunCode(101), "failing test must return exit 101");
    assert!(res.parsed.passed.contains("t_pass"));
    assert!(res.parsed.failed.contains("t_fail_when_env_set"));
    assert!(!res.parsed.passed.contains("t_unrelated"), "unrelated test must NOT run in scoped mode");
    assert!(String::from_utf8_lossy(&err_buf).contains("running 2/3 affected tests"));
    assert!(elapsed < Duration::from_secs(2), "direct runner unexpectedly slow: {elapsed:?}");

    // Persist failure and verify FailureStore remembers `t_fail_when_env_set`.
    let mut store = FailureStore::load(&delta);
    store.record_run(&bin, &res.parsed.passed, &res.parsed.failed, res.code.0, res.ran_full_suite);
    store.save(&delta).unwrap();
    let reloaded = FailureStore::load(&delta);
    assert_eq!(
        reloaded.failed_for(&bin),
        ["t_fail_when_env_set".to_string()].into_iter().collect()
    );

    // Running `--list` or a filtered/skipped/quiet pass MUST NOT clear `t_fail_when_env_set`!
    for (args_slice, sel_case) in [
        (
            &["test", "--", "--list"][..],
            TestSelection::RunAll { reason: FallbackReason::ListMode, total: None },
        ),
        (
            &["test", "t_unrelated"][..],
            TestSelection::RunAll { reason: FallbackReason::UserFilter, total: None },
        ),
        (
            &["test", "--", "--skip", "t_fail_when_env_set"][..],
            TestSelection::RunAll { reason: FallbackReason::UserFilter, total: None },
        ),
        (
            &["test", "--", "--quiet", "t_unrelated"][..],
            TestSelection::RunAll { reason: FallbackReason::UserFilter, total: None },
        ),
    ] {
        let mut o = Vec::new();
        let mut e = Vec::new();
        let la = parse_test_args(&words(args_slice));
        let r = run_test_binary_with_writers(&spec_fail, &sel_case, &la, &mut o, &mut e).unwrap();
        assert!(!r.ran_full_suite, "{args_slice:?} must NOT set ran_full_suite");
        let mut st = FailureStore::load(&delta);
        st.record_run(&bin, &r.parsed.passed, &r.parsed.failed, r.code.0, r.ran_full_suite);
        st.save(&delta).unwrap();
        assert!(
            FailureStore::load(&delta).failed_for(&bin).contains("t_fail_when_env_set"),
            "{args_slice:?} must NOT wipe pinned failure"
        );
    }

    // Fix failure (remove `WZ_FORCE_FAIL`) and re-run scoped test -> clears failure store!
    let mut ok_env = ConductorEnv::inherit();
    ok_env.remove("WZ_FORCE_FAIL");
    let spec_ok = TestExecSpec { base_env: ok_env, ..spec_fail };
    let sel_retry = TestSelection::Scoped {
        tests: vec!["t_fail_when_env_set".into()],
        total: 3,
    };
    let mut out2 = Vec::new();
    let mut err2 = Vec::new();
    let res2 = run_test_binary_with_writers(&spec_ok, &sel_retry, &largs, &mut out2, &mut err2).unwrap();
    assert_eq!(res2.code, RunCode::OK);
    assert!(res2.parsed.passed.contains("t_fail_when_env_set"));
    let mut store2 = FailureStore::load(&delta);
    store2.record_run(&bin, &res2.parsed.passed, &res2.parsed.failed, res2.code.0, res2.ran_full_suite);
    store2.save(&delta).unwrap();
    assert!(FailureStore::load(&delta).failed_for(&bin).is_empty());

    // TestRootsStore isolates last-tested S1 roots from shared `.whizzler-delta.roots`
    // overwritten by interleaved `whizzler build`, and fails closed on stamp mismatch.
    let rlib = tmp.0.join("libcorelib.rlib");
    let src_f = tmp.0.join("src/lib.rs");
    let stamp_s1 = SourceStamp { len: 100, mod_ns: 1000, dev: 1, ino: 2, ctime_ns: 1000, content_hash: Some([0x11; 32]) };
    let stamp_s2 = SourceStamp { len: 105, mod_ns: 2000, dev: 1, ino: 2, ctime_ns: 2000, content_hash: Some([0x22; 32]) };
    let mut s1_map = BTreeMap::new();
    s1_map.insert(src_f.clone(), stamp_s1);
    let mut s2_map = BTreeMap::new();
    s2_map.insert(src_f.clone(), stamp_s2);

    let mut roots_store = TestRootsStore::default();
    roots_store.set(rlib.clone(), s1_map.clone(), vec!["corelib::f".into()]);
    roots_store.save(&delta).unwrap();
    // Simulate interleaved `whizzler build` overwriting shared `.whizzler-delta.roots`.
    std::fs::write(delta.join("libcorelib.rlib.whizzler-delta.roots"), "corelib::g\n").unwrap();
    let loaded = TestRootsStore::load(&delta);
    assert_eq!(loaded.roots_for_exact_stamps(&rlib, &s1_map), Some(&["corelib::f".to_string()][..]));
    assert_eq!(loaded.roots_for_exact_stamps(&rlib, &s2_map), None, "mismatched S1 stamps must fail closed");
    TestRootsStore::clear(&delta);
    assert_eq!(TestRootsStore::load(&delta).roots_for_exact_stamps(&rlib, &s1_map), None);
}
