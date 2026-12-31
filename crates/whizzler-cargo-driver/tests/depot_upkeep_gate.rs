//! End-to-end CLI and self-mode integration tests for:
//! - `whizzler depot cap [<SPEC>] [--format json|text]` and `WHIZZLER_STORE_MAX_SIZE`
//! - `whizzler depot sweep [--dir DIR] [--profile PROFILE] [--unused-for AGE] [--dry-run] [--format json|text]`
//! - Detached self-modes `__auto-trim` and `__sweep-target`
//! - `whizzler help env` registration for `WHIZZLER_STORE_MAX_SIZE`, `WHIZZLER_STORE_HARDLINK`, `WHIZZLER_TARGET_SWEEP`

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

static SEQ: AtomicU64 = AtomicU64::new(0);

fn whizzler_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_whizzler"))
}

struct Sandbox {
    root: PathBuf,
    home: PathBuf,
}

impl Sandbox {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "wz-upkeep-gate-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        let home = root.join("home");
        std::fs::create_dir_all(&home).unwrap();
        let root = root.canonicalize().unwrap();
        let home = root.join("home");
        Self { root, home }
    }

    fn run<I, S>(&self, args: I, envs: &[(&str, &str)]) -> Output
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut cmd = Command::new(whizzler_bin());
        cmd.args(args).current_dir(&self.root);
        cmd.env("WHIZZLER_HOME", &self.home);
        cmd.env_remove("WHIZZLER_STORE");
        cmd.env_remove("WHIZZLER_STORE_MAX_SIZE");
        cmd.env_remove("WHIZZLER_STORE_HARDLINK");
        cmd.env_remove("WHIZZLER_TARGET_SWEEP");
        for &(k, v) in envs {
            cmd.env(k, v);
        }
        cmd.output().expect("run whizzler")
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn backdate(path: &Path, age: Duration) {
    let when = SystemTime::now() - age;
    #[cfg(unix)]
    {
        let f = std::fs::OpenOptions::new().read(true).open(path).unwrap();
        f.set_modified(when).unwrap();
    }
    #[cfg(not(unix))]
    {
        let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        f.set_modified(when).unwrap();
    }
}

#[test]
fn depot_cap_cli_round_trip_env_override_and_usage_errors() {
    let sb = Sandbox::new("cap-cli");

    // Default resolves to auto (5% of volume, clamped 5-50 GiB).
    let out = sb.run(["depot", "cap", "--format", "json"], &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["policy"], "auto");
    assert_eq!(doc["origin"], "default");
    let lim = doc["limit_bytes"].as_u64().unwrap();
    assert!((whizzler_depot::AUTO_CAP_MIN_BYTES..=whizzler_depot::AUTO_CAP_MAX_BYTES).contains(&lim));

    // Persist 20G to depot-pins.json.
    let set = sb.run(["depot", "cap", "20G", "--format", "json"], &[]);
    assert!(set.status.success(), "{}", String::from_utf8_lossy(&set.stderr));
    let set_doc: serde_json::Value = serde_json::from_slice(&set.stdout).unwrap();
    assert_eq!(set_doc["policy"], "20G");
    assert_eq!(set_doc["origin"], "pinbook");
    assert_eq!(set_doc["limit_bytes"], 20 * (1u64 << 30));

    // WHIZZLER_STORE_MAX_SIZE overrides saved pinbook setting.
    let env_over = sb.run(["depot", "cap", "--format", "json"], &[("WHIZZLER_STORE_MAX_SIZE", "off")]);
    assert!(env_over.status.success());
    let env_doc: serde_json::Value = serde_json::from_slice(&env_over.stdout).unwrap();
    assert_eq!(env_doc["policy"], "off");
    assert_eq!(env_doc["origin"], "env");
    assert!(env_doc["limit_bytes"].is_null());

    // Invalid WHIZZLER_STORE_MAX_SIZE warns instead of printing a contradictory override note.
    let bad_env = sb.run(
        ["depot", "cap", "20G", "--format", "json"],
        &[("WHIZZLER_STORE_MAX_SIZE", "bogus")],
    );
    assert!(bad_env.status.success(), "{}", String::from_utf8_lossy(&bad_env.stderr));
    let bad_env_doc: serde_json::Value = serde_json::from_slice(&bad_env.stdout).unwrap();
    assert_eq!(bad_env_doc["origin"], "pinbook");
    let bad_env_err = String::from_utf8_lossy(&bad_env.stderr);
    assert!(bad_env_err.contains("ignoring invalid WHIZZLER_STORE_MAX_SIZE"), "{bad_env_err}");
    assert!(!bad_env_err.contains("overrides the saved depot cap"), "{bad_env_err}");

    // Setting back to `auto` clears max_size override and restores default.
    let reset = sb.run(["depot", "cap", "auto", "--format", "json"], &[]);
    assert!(reset.status.success());
    let reset_doc: serde_json::Value = serde_json::from_slice(&reset.stdout).unwrap();
    assert_eq!(reset_doc["policy"], "auto");
    assert_eq!(reset_doc["origin"], "default");

    // Bad cap spec and bad sweep --unused-for exit 2 (usage error).
    let bad = sb.run(["depot", "cap", "not-a-size"], &[]);
    assert_eq!(bad.status.code(), Some(2));
    let bad_sweep = sb.run(["depot", "sweep", "--unused-for", "not-an-age"], &[]);
    assert_eq!(bad_sweep.status.code(), Some(2));
}

#[test]
fn depot_sweep_cli_dry_run_real_sweep_and_detached_selfmodes() {
    let sb = Sandbox::new("sweep-cli");
    let shelf = sb.root.join("proj/target/debug");
    let deps = shelf.join("deps");
    std::fs::create_dir_all(&deps).unwrap();

    let old_bin = deps.join("app_test-1111111111111111");
    let old_d = deps.join("app_test-1111111111111111.d");
    let new_bin = deps.join("app_test-2222222222222222");
    std::fs::write(&old_bin, vec![b'X'; 4096]).unwrap();
    std::fs::write(&old_d, b"dep").unwrap();
    std::fs::write(&new_bin, vec![b'Y'; 4096]).unwrap();
    backdate(&old_bin, Duration::from_secs(7200));
    backdate(&old_d, Duration::from_secs(7200));

    // Dry-run reports 1 group without removing files.
    let dry = sb.run(
        ["depot", "sweep", "--dir", shelf.to_str().unwrap(), "--dry-run", "--format", "json"],
        &[],
    );
    assert!(dry.status.success(), "{}", String::from_utf8_lossy(&dry.stderr));
    let dry_doc: serde_json::Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(dry_doc["groups_removed"], 1);
    assert_eq!(dry_doc["dry_run"], true);
    assert!(old_bin.exists());

    // Detached self-mode `__sweep-target` actually sweeps old group and writes out-of-tree stamp.
    let bg_sweep = sb.run(["__sweep-target", shelf.to_str().unwrap()], &[]);
    assert!(bg_sweep.status.success(), "{}", String::from_utf8_lossy(&bg_sweep.stderr));
    assert!(!old_bin.exists() && !old_d.exists());
    assert!(new_bin.exists());
    assert!(whizzler_depot::sweep_stamp_path(&sb.home, &shelf).is_file());
    assert!(!shelf.join(".wz-sweep.stamp").exists());

    // Detached self-mode `__auto-trim` trims an aged depot down to configured cap and exits 0.
    let depot_root = sb.root.join("depot");
    whizzler_depot::claim_root_dir(&depot_root).unwrap();
    let depot = whizzler_depot::Depot::at(&depot_root);
    let obj_key = depot.put_bytes(&vec![b'Z'; 8192]).unwrap();
    let bare = depot.bare_path(&obj_key);
    backdate(&bare, Duration::from_secs(7200));

    let bg_trim = sb.run(
        ["__auto-trim", depot_root.to_str().unwrap(), sb.home.to_str().unwrap()],
        &[("WHIZZLER_STORE_MAX_SIZE", "1K")],
    );
    assert!(bg_trim.status.success(), "{}", String::from_utf8_lossy(&bg_trim.stderr));
    assert!(!bare.exists(), "aged unreferenced depot object must be trimmed by __auto-trim");
    assert!(depot_root.join("ed1/wz/auto-trim.stamp").is_file());
}

#[test]
fn help_env_and_depot_help_expose_new_knobs_and_subcommands() {
    let sb = Sandbox::new("help-surface");
    let env_help = sb.run(["help", "env"], &[]);
    assert!(env_help.status.success());
    let text = String::from_utf8_lossy(&env_help.stdout);
    for knob in ["WHIZZLER_STORE_MAX_SIZE", "WHIZZLER_STORE_HARDLINK", "WHIZZLER_TARGET_SWEEP"] {
        assert!(text.contains(knob), "missing {knob} from `whizzler help env`");
    }

    let depot_help = sb.run(["depot", "--help"], &[]);
    assert!(depot_help.status.success());
    let dtext = String::from_utf8_lossy(&depot_help.stdout);
    assert!(dtext.contains("cap") && dtext.contains("sweep"), "depot --help missing cap/sweep: {dtext}");
}

#[cfg(unix)]
fn find_compiled_rlib(target_debug: &Path, crate_name: &str) -> Option<PathBuf> {
    let prefix = format!("lib{crate_name}-");
    let matches_rlib = |path: &Path| {
        path.extension().and_then(|e| e.to_str()) == Some("rlib")
            && path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&prefix))
    };
    let deps = target_debug.join("deps");
    if let Ok(entries) = std::fs::read_dir(&deps)
        && let Some(found) = entries
            .flatten()
            .filter(|e| e.file_type().ok().is_some_and(|ft| ft.is_file()))
            .map(|e| e.path())
            .find(|p| matches_rlib(p))
    {
        return Some(found);
    }
    // Cargo 1.101+ build-dir layout places per-unit rustc outputs under
    // `target/<profile>/build/<crate>/<hash>/out/lib<crate>-<hash>.rlib`.
    let mut stack = vec![target_debug.join("build")];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else { continue };
            let path = entry.path();
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file()
                && path.parent().and_then(|p| p.file_name()) == Some(OsStr::new("out"))
                && matches_rlib(&path)
            {
                return Some(path);
            }
        }
    }
    None
}

#[cfg(unix)]
#[test]
fn real_rebuild_unlinks_readonly_hardlinked_rlib_without_mutating_shared_blob() {
    use std::os::unix::fs::PermissionsExt;

    let sb = Sandbox::new("rebuild-ro-rlib");
    let proj = sb.root.join("crate_ro");
    std::fs::create_dir_all(proj.join("src")).unwrap();
    std::fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"crate_ro\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    std::fs::write(proj.join("src/lib.rs"), "pub fn answer() -> u32 { 41 }\n").unwrap();

    let run_build = || {
        let mut cmd = Command::new(whizzler_bin());
        cmd.args(["build", "--codegen", "llvm"]).current_dir(&proj);
        cmd.env("WHIZZLER_HOME", &sb.home);
        cmd.env("WHIZZLER_REPLAY", "0");
        cmd.env("WHIZZLER_COLD_INCREMENTAL", "0");
        cmd.output().expect("run whizzler build")
    };

    let first = run_build();
    assert!(first.status.success(), "{}", String::from_utf8_lossy(&first.stderr));

    // Locate the compiled `.rlib` across both Cargo's legacy `deps/` layout and
    // Cargo 1.101+'s `build/<crate>/<hash>/out/` layout, hard-link it to a
    // simulated bare blob, and chmod 0o444.
    let rlib = find_compiled_rlib(&proj.join("target/debug"), "crate_ro")
        .expect("compiled .rlib in target/debug/deps or target/debug/build");
    let orig_bytes = std::fs::read(&rlib).unwrap();
    let shared_blob = sb.root.join("simulated-bare-blob");
    std::fs::hard_link(&rlib, &shared_blob).unwrap();
    std::fs::set_permissions(&shared_blob, std::fs::Permissions::from_mode(0o444)).unwrap();

    // Edit source and rebuild: rustcwrap must unlink the 0o444 hard-linked rlib before rustc runs.
    std::thread::sleep(Duration::from_millis(20));
    std::fs::write(proj.join("src/lib.rs"), "pub fn answer() -> u32 { 42 }\n").unwrap();
    let second = run_build();
    assert!(second.status.success(), "{}", String::from_utf8_lossy(&second.stderr));

    assert_eq!(
        std::fs::read(&shared_blob).unwrap(),
        orig_bytes,
        "shared bare blob must remain untouched after rebuild"
    );
    assert!(
        !whizzler_depot::same_file_identity(&rlib, &shared_blob),
        "rebuilt .rlib must occupy a fresh inode"
    );
}
