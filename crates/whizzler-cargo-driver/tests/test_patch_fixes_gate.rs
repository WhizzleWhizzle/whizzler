//! Phase 2a-1 regression gate (`TS-1908`):
//! 1. `shelf_config_id` stays identical between `whizzler build` (`tier=dev, eh=false`)
//!    and `whizzler test` (`tier=test, eh=true`), while changing on real config/env or
//!    explicit `--landing-pads` changes.
//! 2. Alternating `whizzler build` and `whizzler test` keeps `target/debug/incremental`
//!    intact and isolates `hot-state.json` from `hot-state-test.json`.
//! 3. Linux `LinkerChoice::Auto` yields `auto:wild`/`auto:mold`/`auto:lld`, preserving
//!    ELF `splice` for dev executables while passing `-fuse-ld=<ld>` for cold/non-splice
//!    links; explicit `--linker wild|mold|lld` still disables `splice`.
//! 4. `splice::image::elf_patch_options` forwards `require_unwind` verbatim to both
//!    Linux x86-64 and AArch64 ELF patchers.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use whizzler_conductor::envplan::child::ConductorEnv;
use whizzler_conductor::envplan::names;
use whizzler_conductor::frontdesk::plan::{
    resolve_fast_linker_with_probe, shelf_config_id, sync_shelf_config_id,
};
use whizzler_conductor::hotedit::state::{
    HotState, adopt_restored_hot_shape_for, hot_state_file_for, hot_state_job_file_for,
    hot_state_lock_file_for, hot_state_pending_file_for, is_test_subcommand,
};
use whizzler_conductor::keys::{SetupFacts, setup_print};
use whizzler_conductor::rustcwrap::backend_choice::{UnitPlace, host_side, unit_target};
use whizzler_conductor::rustcwrap::inject::{DressInputs, dress_unit};
use whizzler_conductor::rustcwrap::invocation::read_rustc_line;
use whizzler_conductor::rustcwrap::remap::UnitRelocation;
use whizzler_conductor::rustcwrap::route::{Handoff, read_handoff};
use whizzler_conductor::seams::{LinkerChoice, UnitShape};
use whizzler_conductor::splice::image::elf_patch_options;
use whizzler_conductor::splice::redirect_for_with_ld64;

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("wz-p2a1-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
    ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
}

#[test]
fn shelf_config_id_survives_build_test_alternation_without_wiping_incremental() {
    let dir = ScratchDir::new("shelf-id");
    let shelf = dir.path().join("target/debug");
    let inc_marker = shelf.join("incremental/crate-a/s-1/dep-graph.bin");
    std::fs::create_dir_all(inc_marker.parent().unwrap()).unwrap();
    std::fs::write(&inc_marker, b"incremental-data").unwrap();

    let env = ConductorEnv::default();
    let build_facts = SetupFacts {
        engine_id: "whizzler-v2:abc",
        landing_pads: false,
        landing_pads_msvc: false,
        foreign: false,
        macro_epoch: Some("1"),
        macro_opt: None,
        tier: Some("dev"),
        relocate: true,
        env: &env,
    };
    let test_facts = SetupFacts {
        landing_pads: true,
        tier: Some("test"),
        ..build_facts
    };

    // Per-unit `setup_print` MUST still distinguish build vs test (so EH/test units separate cleanly).
    assert_ne!(setup_print(&build_facts), setup_print(&test_facts));

    // Shelf-level `.wz-config-id` MUST match between `whizzler build` and `whizzler test`.
    let id_build = shelf_config_id(&build_facts, false);
    let id_test = shelf_config_id(&test_facts, false);
    assert_eq!(id_build, id_test, "build and test must share shelf_config_id");

    assert!(!sync_shelf_config_id(&shelf, &id_build).unwrap());
    assert!(!sync_shelf_config_id(&shelf, &id_test).unwrap());
    assert!(inc_marker.is_file(), "alternating build <-> test must NOT wipe target/debug/incremental");

    // Explicit `--landing-pads` or engine change MUST still change shelf_config_id and purge incremental.
    let id_explicit_eh = shelf_config_id(&test_facts, true);
    assert_ne!(id_build, id_explicit_eh);
    assert!(sync_shelf_config_id(&shelf, &id_explicit_eh).unwrap());
    assert!(!inc_marker.exists(), "explicit --landing-pads change must purge stale incremental");
}

#[test]
fn hot_state_files_are_isolated_between_build_and_test() {
    let dir = ScratchDir::new("hot-state-iso");
    let shelf = dir.path();
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    std::fs::create_dir_all(&delta_dir).unwrap();

    assert!(is_test_subcommand("test"));
    assert!(is_test_subcommand("t"));
    assert!(!is_test_subcommand("build"));
    assert_ne!(hot_state_file_for(&delta_dir, false), hot_state_file_for(&delta_dir, true));
    assert_ne!(hot_state_pending_file_for(&delta_dir, false), hot_state_pending_file_for(&delta_dir, true));
    assert_ne!(hot_state_lock_file_for(&delta_dir, false), hot_state_lock_file_for(&delta_dir, true));
    assert_ne!(hot_state_job_file_for(&delta_dir, false, "tok"), hot_state_job_file_for(&delta_dir, true, "tok"));

    let make_state = |shape: &str, verb: &str| HotState {
        shape: shape.into(),
        cwd: shelf.to_path_buf(),
        cargo_words: vec![verb.into()],
        sources: Vec::new(),
        pinned: Vec::new(),
        gears: Vec::new(),
        open_packages: Vec::new(),
        open_scripts: Vec::new(),
        env_seen: Vec::new(),
        test_harnesses: Vec::new(),
        has_doctests: false,
    };

    make_state("build-shape", "build").write_for(&delta_dir, false).unwrap();
    make_state("test-shape", "test").write_for(&delta_dir, true).unwrap();
    assert_eq!(HotState::read_for(&delta_dir, false).unwrap().shape, "build-shape");
    assert_eq!(HotState::read_for(&delta_dir, true).unwrap().shape, "test-shape");

    adopt_restored_hot_shape_for(shelf, "new-test-shape", true);
    assert_eq!(HotState::read_for(&delta_dir, false).unwrap().shape, "build-shape");
    assert_eq!(HotState::read_for(&delta_dir, true).unwrap().shape, "new-test-shape");
}

#[test]
fn linux_auto_fast_linker_keeps_elf_splice_and_forwards_fuse_ld() {
    let dir = ScratchDir::new("linux-splice");
    let bin_dir = dir.path().join("bin");
    std::fs::create_dir_all(&bin_dir).unwrap();
    for tool in ["cc", "wild", "mold", "ld.lld"] {
        let p = bin_dir.join(tool);
        std::fs::write(&p, b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perm = std::fs::metadata(&p).unwrap().permissions();
            perm.set_mode(0o755);
            std::fs::set_permissions(&p, perm).unwrap();
        }
    }
    let path_var = bin_dir.as_os_str();
    let host = "x86_64-unknown-linux-gnu";

    assert_eq!(
        resolve_fast_linker_with_probe(LinkerChoice::Auto, host, &[], Some(path_var), None, |n| n == "wild"),
        Some(names::FAST_LINKER_AUTO_WILD)
    );
    assert_eq!(
        resolve_fast_linker_with_probe(LinkerChoice::Auto, host, &[], Some(path_var), None, |n| n == "mold"),
        Some(names::FAST_LINKER_AUTO_MOLD)
    );
    assert_eq!(
        resolve_fast_linker_with_probe(LinkerChoice::Auto, host, &[], Some(path_var), None, |n| n == "lld"),
        Some(names::FAST_LINKER_AUTO_LLD)
    );
    assert_eq!(
        resolve_fast_linker_with_probe(LinkerChoice::Mold, host, &[], Some(path_var), None, |_| true),
        Some("mold")
    );

    let shape = UnitShape {
        dev_exe: true,
        user_linker: false,
        opt: false,
        stripped: false,
        target: host,
        host,
    };

    for (auto_val, expected_flag) in [
        (names::FAST_LINKER_AUTO_WILD, "-Clink-arg=-fuse-ld=wild"),
        (names::FAST_LINKER_AUTO_MOLD, "-Clink-arg=-fuse-ld=mold"),
        (names::FAST_LINKER_AUTO_LLD, "-Clink-arg=-fuse-ld=lld"),
    ] {
        let env = ConductorEnv::seeded_with([
            (OsString::from(names::PATH), path_var.to_os_string()),
            (OsString::from(names::FAST_LINKER), OsString::from(auto_val)),
        ]);
        let redir = redirect_for_with_ld64(&shape, &env, None)
            .expect("Linux auto fast linker must keep ELF splice enabled for dev exes");
        assert!(
            redir.rustc_args.iter().any(|a| a == expected_flag),
            "expected {expected_flag} in {:?}",
            redir.rustc_args
        );
    }

    // Explicit `--linker mold|wild|lld` still disables splice.
    for explicit in ["wild", "mold", "lld"] {
        let env = ConductorEnv::seeded_with([
            (OsString::from(names::PATH), path_var.to_os_string()),
            (OsString::from(names::FAST_LINKER), OsString::from(explicit)),
        ]);
        assert!(
            redirect_for_with_ld64(&shape, &env, None).is_none(),
            "explicit --linker {explicit} must disable splice"
        );
    }

    // Non-splice Linux link (e.g. release bin) with `auto:mold` still receives `-fuse-ld=mold`.
    let handoff: Handoff = read_handoff(&env_of(&[
        ("__WHIZZLER_GEN_ENGINE", "whizzler-v2:aa"),
        ("__WHIZZLER_GEN_DYLIB", "/p/libplugin.so"),
        ("__WHIZZLER_TC_HOST", host),
        ("__WHIZZLER_TC_FINGERPRINT", "rustc-1.101.0"),
        ("__WHIZZLER_GEN_MACRO_EPOCH", "1"),
    ]))
    .unwrap();
    let line = read_rustc_line(
        "--crate-name app src/main.rs --crate-type bin --emit=link -C opt-level=3"
            .split_whitespace()
            .map(str::to_string)
            .collect(),
    )
    .unwrap();
    let place = UnitPlace { target: unit_target(&handoff, &line), host_side: host_side(&handoff, &line) };
    let relocation = UnitRelocation::default();
    let base = env_of(&[(names::FAST_LINKER, names::FAST_LINKER_AUTO_MOLD)]);
    let dress = dress_unit(
        &DressInputs { handoff: &handoff, line: &line, place: &place, plugin_unit: true, relocation: &relocation, timings_tag: None },
        &base,
    );
    assert!(!dress.redirected);
    assert!(dress.flags.iter().any(|f| f == "-Clink-arg=-fuse-ld=mold"), "{:?}", dress.flags);
    let _ = OsStr::new("");
}

#[test]
fn elf_patch_options_forwards_require_unwind_flag() {
    assert!(elf_patch_options(true).require_unwind);
    assert!(!elf_patch_options(false).require_unwind);
}
