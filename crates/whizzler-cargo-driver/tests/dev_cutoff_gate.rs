//! Phase 3 (`TS-1910`) gate tests for strictly dev/test-only (`-O0`) Cargo `.rmeta` early cutoff
//! and downstream `whizzler-depot` reuse.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

use whizzler_conductor::envplan::child::ConductorEnv;
use whizzler_conductor::envplan::names;
use whizzler_conductor::rustcwrap::UnitJob;
use whizzler_conductor::rustcwrap::backend_choice::{UnitPlace, host_side, unit_target};
use whizzler_conductor::rustcwrap::depot_route::{can_promote_incremental_to_depot, key_unit, reap_outputs, resolve_link_unit};
use whizzler_conductor::rustcwrap::inject::{
    DEV_EARLY_CUTOFF_FLAG, DEV_EARLY_CUTOFF_NO_META_HASH_FLAG, DressInputs, UnitDress, dress_unit,
};
use whizzler_conductor::rustcwrap::invocation::{RustcLine, read_rustc_line};
use whizzler_conductor::rustcwrap::remap::UnitRelocation;
use whizzler_conductor::rustcwrap::route::{Handoff, read_handoff};
use whizzler_conductor::rustcwrap::wzid::{iface_sidecar_path, read_wzid, write_wzid_with_iface};
use whizzler_depot::{digest_file, hash_of_bytes};

const BIN: &str = env!("CARGO_BIN_EXE_whizzler");

struct TempDir {
    root: PathBuf,
    home: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let base = if cfg!(windows) { std::env::temp_dir() } else { PathBuf::from("/tmp") };
        let root = base.join(format!("wz-cutoff-{tag}-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("home")).unwrap();
        let root = std::fs::canonicalize(&root).unwrap();
        let home = root.join("home");
        Self { root, home }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = Command::new(BIN).args(["pool", "shutdown"]).env("WHIZZLER_HOME", &self.home).output();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
    ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
}

fn make_handoff(extra: &[(&str, &str)]) -> Handoff {
    let mut pairs = vec![
        ("__WHIZZLER_GEN_ENGINE", "whizzler-v2:aa"),
        ("__WHIZZLER_GEN_DYLIB", "/p/libplugin.dylib"),
        ("__WHIZZLER_TC_HOST", "aarch64-apple-darwin"),
        ("__WHIZZLER_TC_FINGERPRINT", "rustc-1.101.0"),
        ("__WHIZZLER_GEN_MACRO_EPOCH", "1"),
        ("__WHIZZLER_TC_BOOTSTRAP", "1"),
    ];
    pairs.extend_from_slice(extra);
    read_handoff(&env_of(&pairs)).unwrap()
}

fn parse_line(args: &str) -> RustcLine {
    read_rustc_line(args.split_whitespace().map(str::to_string).collect()).unwrap()
}

fn dress_with(handoff: &Handoff, args: &str, plugin_unit: bool, base: &ConductorEnv) -> UnitDress {
    let line = parse_line(args);
    let place = UnitPlace { target: unit_target(handoff, &line), host_side: host_side(handoff, &line) };
    let relocation = UnitRelocation::default();
    dress_unit(&DressInputs { handoff, line: &line, place: &place, plugin_unit, relocation: &relocation, timings_tag: None }, base)
}

fn with_job<T>(handoff: &Handoff, args: &str, base_env: &ConductorEnv, cwd: &Path, f: impl FnOnce(&UnitJob<'_>) -> T) -> T {
    let line = parse_line(args);
    let target = unit_target(handoff, &line).to_string();
    let place = UnitPlace { target: &target, host_side: host_side(handoff, &line) };
    let relocation = UnitRelocation::default();
    let dress = dress_unit(&DressInputs { handoff, line: &line, place: &place, plugin_unit: true, relocation: &relocation, timings_tag: None }, base_env);
    let programs = [PathBuf::from("/usr/bin/rustc")];
    let job = UnitJob {
        handoff,
        line: &line,
        programs: &programs,
        cwd: cwd.to_path_buf(),
        base_env,
        dress,
        relocation,
        krate: line.crate_name.clone().unwrap_or_else(|| "demo".into()),
        engine: handoff.engine_id.clone(),
        rustc_id: "rustc-1.101.0".into(),
        target,
        plugin_unit: true,
    };
    f(&job)
}

fn run_whizzler<I: IntoIterator<Item = S>, S: AsRef<OsStr>>(cwd: &Path, home: &Path, store: &Path, extra_env: &[(&str, &OsStr)], args: I) -> Output {
    let mut cmd = Command::new(BIN);
    cmd.args(args).current_dir(cwd);
    for (k, _) in std::env::vars_os() {
        let name = k.to_string_lossy();
        if name.starts_with("WHIZZLER")
            || name.starts_with("__WHIZZLER")
            || name.starts_with("CARGO_TARGET_DIR")
            || name.starts_with("CARGO_BUILD_TARGET_DIR")
            || matches!(name.as_ref(), "CARGO_INCREMENTAL" | "RUSTC_WRAPPER" | "RUSTC_WORKSPACE_WRAPPER" | "RUSTFLAGS" | "CARGO_ENCODED_RUSTFLAGS")
        {
            cmd.env_remove(&k);
        }
    }
    for keep in ["WHIZZLER_CORE_LIB", "WHIZZLER_PIN_RUSTC", "WHIZZLER_PIN_CARGO"] {
        if let Some(val) = std::env::var_os(keep).filter(|v| !v.is_empty()) {
            cmd.env(keep, val);
        }
    }
    cmd.env("WHIZZLER_HOME", home).env("WHIZZLER_STORE", store);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().expect("whizzler executes")
}

#[test]
fn inject_layer3_isolates_release_lto_host_and_opt_out() {
    let h = make_handoff(&[]);
    let on_env = env_of(&[(names::DEV_EARLY_CUTOFF, "1")]);

    for args in [
        "--crate-name corelib src/lib.rs --crate-type lib --emit=dep-info,metadata,link",
        "--crate-name corelib src/lib.rs --crate-type rlib --emit=dep-info,metadata,link -C opt-level=0",
    ] {
        let d = dress_with(&h, args, true, &on_env);
        assert!(d.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG), "{args}: {:?}", d.flags);
        assert!(d.keyed_flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG), "{args}: {:?}", d.keyed_flags);
        assert!(d.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_NO_META_HASH_FLAG), "{args}: {:?}", d.flags);
        assert!(d.keyed_flags.iter().any(|f| f == DEV_EARLY_CUTOFF_NO_META_HASH_FLAG), "{args}: {:?}", d.keyed_flags);
        assert_eq!(d.env.get(names::DEV_EARLY_CUTOFF), None);
    }

    // Older toolchains (< 1.101) do not know `-Zmetadata-crate-hash=no`, so only
    // `-Zcross-crate-inline-threshold=never` may be injected.
    let old_tc = make_handoff(&[("__WHIZZLER_TC_RELEASE", "1.99.0")]);
    let d_old = dress_with(&old_tc, "--crate-name corelib src/lib.rs --crate-type lib --emit=dep-info,metadata,link", true, &on_env);
    assert!(d_old.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG), "{:?}", d_old.flags);
    assert!(!d_old.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_NO_META_HASH_FLAG), "{:?}", d_old.flags);
    let new_tc = make_handoff(&[("__WHIZZLER_TC_RELEASE", "1.101.0")]);
    let d_new = dress_with(&new_tc, "--crate-name corelib src/lib.rs --crate-type lib --emit=dep-info,metadata,link", true, &on_env);
    assert!(d_new.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_NO_META_HASH_FLAG), "{:?}", d_new.flags);

    // Stable non-plugin units and closed nightly gate NEVER receive `-Z` flags.
    let stable_llvm = dress_with(&h, "--crate-name a src/lib.rs --crate-type lib", false, &on_env);
    assert!(!stable_llvm.flags.iter().any(|f| f.starts_with("-Z")), "{:?}", stable_llvm.flags);
    assert_eq!(stable_llvm.env.get(names::DEV_EARLY_CUTOFF), None);
    let closed = make_handoff(&[("__WHIZZLER_TC_BOOTSTRAP", "0")]);
    assert!(!dress_with(&closed, "--crate-name a src/lib.rs --crate-type lib", true, &on_env).flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG));

    // Release opt-levels, LTO, proc-macro, build.rs, linking crates, prefer-dynamic, and host-side cross units.
    for args in [
        "--crate-name a src/lib.rs --crate-type lib -C opt-level=1",
        "--crate-name a src/lib.rs --crate-type lib -C opt-level=2",
        "--crate-name a src/lib.rs --crate-type lib -C opt-level=3",
        "--crate-name a src/lib.rs --crate-type lib -C opt-level=s",
        "--crate-name a src/lib.rs --crate-type lib -C opt-level=z",
        "--crate-name a src/lib.rs --crate-type lib -O",
        "--crate-name a src/lib.rs --crate-type lib -C lto",
        "--crate-name a src/lib.rs --crate-type lib -C lto=thin",
        "--crate-name a src/lib.rs --crate-type lib -C linker-plugin-lto",
        "--crate-name pm src/lib.rs --crate-type proc-macro --emit=link",
        "--crate-name build_script_build build.rs --crate-type bin --emit=link",
        "--crate-name app src/main.rs --crate-type bin --emit=link",
        "--crate-name tests src/lib.rs --test --emit=link",
        "--crate-name dy src/lib.rs --crate-type dylib --emit=link",
        "--crate-name cd src/lib.rs --crate-type cdylib --emit=link",
        "--crate-name a src/lib.rs --crate-type lib -C prefer-dynamic",
    ] {
        let d = dress_with(&h, args, true, &on_env);
        assert!(!d.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG), "unexpected flag for `{args}`: {:?}", d.flags);
        assert!(!d.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_NO_META_HASH_FLAG), "unexpected meta-hash flag for `{args}`: {:?}", d.flags);
        assert_eq!(d.env.get(names::DEV_EARLY_CUTOFF), None, "must strip env for `{args}`");
    }
    let d_lto = dress_with(&h, "--crate-name a src/lib.rs --crate-type lib", true, &env_of(&[(names::DEV_EARLY_CUTOFF, "1"), (names::LTO, "thin")]));
    assert!(!d_lto.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG) && d_lto.env.get(names::DEV_EARLY_CUTOFF).is_none());
    let d_host = dress_with(&make_handoff(&[("__WHIZZLER_GEN_FOREIGN", "1")]), "--crate-name a src/lib.rs --crate-type lib", true, &on_env);
    assert!(!d_host.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG) && d_host.env.get(names::DEV_EARLY_CUTOFF).is_none());

    // `WHIZZLER_PGO` env vars are hard-excluded on debug `-O0` builds (`apply_pgo_env` strips them),
    // so they must not disable dev early cutoff or perturb debug cache keys; explicit `-C profile-*`
    // rustc flags still opt out.
    for mode in ["auto", "record", "use"] {
        let pgo_env = env_of(&[(names::DEV_EARLY_CUTOFF, "1"), (names::PGO, mode)]);
        let d_pgo = dress_with(&h, "--crate-name corelib src/lib.rs --crate-type lib --emit=dep-info,metadata,link", true, &pgo_env);
        assert!(d_pgo.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG), "WHIZZLER_PGO={mode}: {:?}", d_pgo.flags);
        assert_eq!(d_pgo.env.get(names::PGO), None, "WHIZZLER_PGO={mode} must be stripped on -O0");
    }
    let d_prof = dress_with(&h, "--crate-name a src/lib.rs --crate-type lib -C profile-generate", true, &on_env);
    assert!(!d_prof.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG));

    // Explicit `WHIZZLER_DEV_EARLY_CUTOFF=0` disables flag injection and forwards `0` to the plugin.
    let off_env = env_of(&[(names::DEV_EARLY_CUTOFF, "0")]);
    let d_off = dress_with(&make_handoff(&[(names::DEV_EARLY_CUTOFF, "0")]), "--crate-name a src/lib.rs --crate-type lib", true, &off_env);
    assert!(!d_off.flags.iter().any(|f| f == DEV_EARLY_CUTOFF_FLAG));
    assert_eq!(d_off.env.text(names::DEV_EARLY_CUTOFF), Some("0"));
}

#[test]
fn downstream_dev_lib_hits_on_same_iface_while_linking_bin_relinks() {
    let tmp = TempDir::new("iface-key");
    let deps = tmp.root.join("deps");
    std::fs::create_dir_all(&deps).unwrap();
    let rmeta = deps.join("libcorelib-1.rmeta");
    let rlib = deps.join("libcorelib-1.rlib");
    std::fs::write(&rmeta, b"rmeta-body-v1").unwrap();
    std::fs::write(&rlib, b"rlib-body-v1").unwrap();

    let iface_1 = hash_of_bytes(b"corelib-iface-v1");
    let unit_1 = hash_of_bytes(b"corelib-unit-v1");
    write_wzid_with_iface(&rmeta, &digest_file(&rmeta).unwrap().0, Some(&unit_1), true, Some(&iface_1));
    write_wzid_with_iface(&rlib, &digest_file(&rlib).unwrap().0, Some(&unit_1), true, Some(&iface_1));

    let h = make_handoff(&[]);
    let env = ConductorEnv::default();
    let app_env = env_of(&[(names::SPLICE_OFF, "1")]);
    let mid_cold = format!("--crate-name midlib src/lib.rs --crate-type lib --emit=dep-info,metadata,link --out-dir out --extern corelib={}", rmeta.display());
    let mid_warm = format!("{mid_cold} -C incremental=target/debug/incremental");
    let app_args = format!("--crate-name app src/main.rs --crate-type bin --emit=dep-info,link --out-dir out --extern corelib={}", rlib.display());

    assert!(with_job(&h, &mid_warm, &env, &tmp.root, can_promote_incremental_to_depot));
    // `@response_file` unfolded into `RustcLine` must still block incremental promotion.
    let rsp_path = tmp.root.join("mid.rsp");
    std::fs::write(&rsp_path, mid_warm.split_whitespace().collect::<Vec<_>>().join("\n")).unwrap();
    let rsp_raw = vec![OsString::from(format!("@{}", rsp_path.display()))];
    let has_rsp = rsp_raw.iter().any(|w| w.to_string_lossy().starts_with('@'));
    let mut rsp_line = whizzler_conductor::rustcwrap::invocation::unfold_response_files(&rsp_raw)
        .and_then(read_rustc_line)
        .unwrap();
    rsp_line.has_response_file = has_rsp;
    assert!(rsp_line.has_response_file && rsp_line.incremental());
    let rsp_target = unit_target(&h, &rsp_line).to_string();
    let rsp_place = UnitPlace { target: &rsp_target, host_side: host_side(&h, &rsp_line) };
    let rsp_reloc = UnitRelocation::default();
    let rsp_dress = dress_unit(&DressInputs { handoff: &h, line: &rsp_line, place: &rsp_place, plugin_unit: true, relocation: &rsp_reloc, timings_tag: None }, &env);
    let rsp_progs = [PathBuf::from("/usr/bin/rustc")];
    let rsp_job = UnitJob { handoff: &h, line: &rsp_line, programs: &rsp_progs, cwd: tmp.root.clone(), base_env: &env, dress: rsp_dress, relocation: rsp_reloc, krate: "midlib".into(), engine: h.engine_id.clone(), rustc_id: "rustc-1.101.0".into(), target: rsp_target, plugin_unit: true };
    assert!(!can_promote_incremental_to_depot(&rsp_job), "@response_file must not promote incremental compile to depot");
    assert!(!with_job(&h, &app_args, &app_env, &tmp.root, can_promote_incremental_to_depot));
    let k_cold = with_job(&h, &mid_cold, &env, &tmp.root, key_unit).unwrap();
    let k_cold_pgo = with_job(&h, &mid_cold, &env_of(&[(names::PGO, "auto")]), &tmp.root, key_unit).unwrap();
    assert_eq!(k_cold.primary, k_cold_pgo.primary, "WHIZZLER_PGO=auto must preserve -O0 extern-iface depot key");
    assert!(with_job(&h, &mid_warm, &env_of(&[(names::PGO, "auto")]), &tmp.root, can_promote_incremental_to_depot));
    let k_warm_1 = with_job(&h, &mid_warm, &env, &tmp.root, key_unit).unwrap();
    assert_eq!(k_cold.primary, k_warm_1.primary, "warm -C incremental must match cold depot key");
    let variant = hash_of_bytes(b"midlib-variant");
    let link_1 = with_job(&h, &mid_warm, &env, &tmp.root, |j| resolve_link_unit(j, &k_warm_1, &variant));
    let app_k1 = with_job(&h, &app_args, &app_env, &tmp.root, key_unit).unwrap();

    // Body-only upstream edit: raw `.rmeta`/`.rlib` bytes & `unit` change, `iface` stays identical.
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(&rmeta, b"rmeta-body-v2-different-bytes").unwrap();
    std::fs::write(&rlib, b"rlib-body-v2-different-machine-code").unwrap();
    let unit_2 = hash_of_bytes(b"corelib-unit-v2");
    write_wzid_with_iface(&rmeta, &digest_file(&rmeta).unwrap().0, Some(&unit_2), true, Some(&iface_1));
    write_wzid_with_iface(&rlib, &digest_file(&rlib).unwrap().0, Some(&unit_2), true, Some(&iface_1));

    let k_warm_2 = with_job(&h, &mid_warm, &env, &tmp.root, key_unit).unwrap();
    assert_eq!(k_warm_1.primary, k_warm_2.primary, "same iface must yield downstream depot HIT");
    let link_2 = with_job(&h, &mid_warm, &env, &tmp.root, |j| resolve_link_unit(j, &k_warm_2, &variant));
    assert_ne!(link_1, link_2, "transitive link unit must still update when upstream unit changes");
    let app_k2 = with_job(&h, &app_args, &app_env, &tmp.root, key_unit).unwrap();
    assert_ne!(app_k1.primary, app_k2.primary, "linking binary must relink when upstream unit/sha changes");
}

#[test]
fn downstream_dev_lib_invalidates_on_iface_change_or_same_size_mtime_overwrite() {
    let tmp = TempDir::new("iface-inval");
    let deps = tmp.root.join("deps");
    let out = tmp.root.join("out");
    std::fs::create_dir_all(&deps).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    let rmeta = deps.join("libcorelib-1.rmeta");
    std::fs::write(&rmeta, b"meta1111").unwrap();
    let orig_mtime = std::fs::metadata(&rmeta).unwrap().modified().unwrap();
    let sha_1 = digest_file(&rmeta).unwrap().0;
    let unit_1 = hash_of_bytes(b"u1");
    let iface_1 = hash_of_bytes(b"iface-1");
    let iface_2 = hash_of_bytes(b"iface-2");
    write_wzid_with_iface(&rmeta, &sha_1, Some(&unit_1), true, Some(&iface_1));

    let h = make_handoff(&[]);
    let env = ConductorEnv::default();
    let mid_warm = format!("--crate-name midlib src/lib.rs --crate-type lib --emit=dep-info,metadata,link -C extra-filename=-1 --out-dir {} -C incremental=inc --extern corelib={}", out.display(), rmeta.display());
    let k1 = with_job(&h, &mid_warm, &env, &tmp.root, key_unit).unwrap();

    // Signature change (`iface_1` -> `iface_2`) immediately invalidates downstream key.
    write_wzid_with_iface(&rmeta, &sha_1, Some(&unit_1), true, Some(&iface_2));
    assert_ne!(k1.primary, with_job(&h, &mid_warm, &env, &tmp.root, key_unit).unwrap().primary);

    // Same-size / same-mtime overwrite invalidates `.wzid` (`chg_ns` advances) and falls back cleanly.
    write_wzid_with_iface(&rmeta, &sha_1, Some(&unit_1), true, Some(&iface_1));
    std::thread::sleep(Duration::from_millis(35));
    std::fs::write(&rmeta, b"meta2222").unwrap();
    std::fs::File::options().write(true).open(&rmeta).unwrap().set_modified(orig_mtime).unwrap();
    assert_eq!(read_wzid(&rmeta), None, "same-size/same-mtime overwrite must invalidate wzid");
    assert!(!with_job(&h, &mid_warm, &env, &tmp.root, can_promote_incremental_to_depot));
    assert_ne!(k1.primary, with_job(&h, &mid_warm, &env, &tmp.root, key_unit).unwrap().primary);

    // `reap_outputs` skips `.wz-iface` sidecars on both fast and `read_dir` scan paths.
    let started = SystemTime::now();
    let out_rlib = out.join("libmidlib-1.rlib");
    let out_rmeta = out.join("libmidlib-1.rmeta");
    std::fs::write(&out_rlib, b"rlib").unwrap();
    std::fs::write(&out_rmeta, b"rmeta").unwrap();
    std::fs::write(iface_sidecar_path(&out_rmeta), format!("wz-iface 1\niface {iface_1}\nsvh {}\n", "a".repeat(32))).unwrap();
    assert_eq!(with_job(&h, &mid_warm, &env, &tmp.root, |j| reap_outputs(j, started)).unwrap(), vec![out_rlib.clone(), out_rmeta.clone()]);
    std::fs::remove_file(&out_rmeta).unwrap();
    assert_eq!(with_job(&h, &mid_warm, &env, &tmp.root, |j| reap_outputs(j, started)).unwrap(), vec![out_rlib]);
}

#[test]
fn warm_three_crate_dev_early_cutoff_and_cli_knob_gate() {
    let tmp = TempDir::new("e2e-3crate");
    let store = tmp.root.join("depot");
    let ws = tmp.root.join("ws");
    std::fs::create_dir_all(&ws).unwrap();

    // Always verify CLI knob exposure and opt-out handling even without backend plugin.
    let help = run_whizzler(&ws, &tmp.home, &store, &[], ["help", "env"]);
    assert!(help.status.success(), "stderr: {}", String::from_utf8_lossy(&help.stderr));
    assert!(String::from_utf8_lossy(&help.stdout).contains(names::DEV_EARLY_CUTOFF));
    let ver = run_whizzler(&ws, &tmp.home, &store, &[(names::DEV_EARLY_CUTOFF, OsStr::new("0"))], ["--version"]);
    assert!(ver.status.success(), "stderr: {}", String::from_utf8_lossy(&ver.stderr));

    let Some(plugin) = std::env::var_os("WHIZZLER_BACKEND_PLUGIN").filter(|p| !p.is_empty()) else {
        return;
    };
    assert!(
        Path::new(&plugin).is_file(),
        "WHIZZLER_BACKEND_PLUGIN is set but does not exist: {}",
        Path::new(&plugin).display()
    );
    if let Some(pdir) = Path::new(&plugin).parent()
        && pdir.join("core.manifest.json").is_file()
    {
        let bdir = tmp.home.join("backend");
        std::fs::create_dir_all(&bdir).unwrap();
        for leaf in ["core.manifest.json", "libwhizzler_core.dylib", "libwhizzler_core.so", "whizzler_core.dll"] {
            if pdir.join(leaf).is_file() {
                let _ = std::fs::copy(pdir.join(leaf), bdir.join(leaf));
            }
        }
    }
    for rel in ["corelib/src", "midlib/src", "app/src"] {
        std::fs::create_dir_all(ws.join(rel)).unwrap();
    }
    std::fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"corelib\", \"midlib\", \"app\"]\nresolver = \"2\"\n").unwrap();
    std::fs::write(ws.join("corelib/Cargo.toml"), "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
    std::fs::write(ws.join("midlib/Cargo.toml"), "[package]\nname = \"midlib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\ncorelib = { path = \"../corelib\" }\n").unwrap();
    std::fs::write(ws.join("app/Cargo.toml"), "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nmidlib = { path = \"../midlib\" }\n").unwrap();
    let core_rs = ws.join("corelib/src/lib.rs");
    std::fs::write(&core_rs, "pub fn answer() -> i32 { 42 }\n").unwrap();
    std::fs::write(ws.join("midlib/src/lib.rs"), "pub fn describe() -> String { format!(\"v1:{}\", corelib::answer()) }\n").unwrap();
    std::fs::write(ws.join("app/src/main.rs"), "fn main() { println!(\"{}\", midlib::describe()); }\n").unwrap();

    let daemon = std::env::var_os("WHIZZLER_POOL_EXE").or_else(|| std::env::var_os("WHIZZLER_DAEMON_BIN")).filter(|v| !v.is_empty());
    let mut build_env: Vec<(&str, &OsStr)> = vec![
        ("WHIZZLER_V2_PLUGIN", plugin.as_os_str()),
        ("WHIZZLER_PLUGIN_ALLOW_UNTRUSTED", OsStr::new("1")),
        ("WHIZZLER_EXPLAIN", OsStr::new("1")),
        ("WHIZZLER_HOTEDIT_OFF", OsStr::new("1")),
        ("WHIZZLER_REPLAY", OsStr::new("0")),
        ("WHIZZLER_STRICT", OsStr::new("1")),
    ];
    if let Some(ref d) = daemon {
        build_env.push(("WHIZZLER_POOL_EXE", d.as_os_str()));
    } else {
        build_env.push(("WHIZZLER_POOL_OFF", OsStr::new("1")));
    }
    let app_bin = ws.join(format!("target/debug/app{}", std::env::consts::EXE_SUFFIX));
    let b1 = run_whizzler(&ws, &tmp.home, &store, &build_env, ["build"]);
    assert!(b1.status.success(), "cold build failed:\n{}", String::from_utf8_lossy(&b1.stderr));
    assert_eq!(String::from_utf8_lossy(&Command::new(&app_bin).output().unwrap().stdout).trim(), "v1:42");

    std::thread::sleep(Duration::from_millis(50));
    std::fs::write(&core_rs, "pub fn answer() -> i32 { 99 }\n").unwrap();
    let b2 = run_whizzler(&ws, &tmp.home, &store, &build_env, ["build"]);
    let b2_err = String::from_utf8_lossy(&b2.stderr);
    assert!(b2.status.success(), "warm body-edit build failed:\n{b2_err}");
    assert!(b2_err.contains("`midlib`: depot hit"), "expected midlib depot hit:\n{b2_err}");
    assert_eq!(String::from_utf8_lossy(&Command::new(&app_bin).output().unwrap().stdout).trim(), "v1:99");

    std::thread::sleep(Duration::from_millis(50));
    std::fs::write(&core_rs, "pub fn answer(x: i32) -> i32 { x + 99 }\n").unwrap();
    assert!(!run_whizzler(&ws, &tmp.home, &store, &build_env, ["build"]).status.success());
}
