//! End-to-end integration tests for `whizzler budget` and per-crate `whizzler timeline` phases.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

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
            "wz-budget-gate-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        let home = root.join("home");
        fs::create_dir_all(&home).unwrap();
        let root = root.canonicalize().unwrap();
        let home = root.join("home");
        Self { root, home }
    }

    fn run<I, S>(&self, args: I) -> Output
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        Command::new(whizzler_bin())
            .args(args)
            .current_dir(&self.root)
            .env("WHIZZLER_HOME", &self.home)
            .output()
            .expect("run whizzler")
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let p = self.root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, content).unwrap();
        p
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn create_sample_workspace(sb: &Sandbox) -> PathBuf {
    let ws = sb.root.join("ws");
    sb.write(
        "ws/Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/*\"]\n",
    );
    sb.write(
        "ws/crates/corelib/Cargo.toml",
        "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    // Core crate has a >=20-line generic pub fn (rmeta_leak), loop format!, and todo!()
    let mut big_generic = String::from("pub fn leaky_generic<T: Copy>(x: T) -> T {\n");
    for i in 0..22 {
        big_generic.push_str(&format!("    let _v{i} = {i};\n"));
    }
    big_generic.push_str("    x\n}\n\n");
    big_generic.push_str(
        "pub fn hot_loop(n: usize) -> usize {\n\
         \tlet mut acc = 0;\n\
         \tfor i in 0..n {\n\
         \t\tlet s = format!(\"{i}\");\n\
         \t\tacc += s.len();\n\
         \t}\n\
         \tacc\n\
         }\n\n\
         pub fn stub() -> i32 {\n\
         \ttodo!()\n\
         }\n\n\
         #[cfg(test)]\n\
         mod tests {\n\
         \t#[test]\n\
         \tfn ignored_todo() { todo!(); }\n\
         }\n",
    );
    sb.write("ws/crates/corelib/src/lib.rs", &big_generic);

    sb.write(
        "ws/crates/app/Cargo.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\ncorelib = { path = \"../corelib\" }\n",
    );
    sb.write(
        "ws/crates/app/src/main.rs",
        "fn main() { let _ = corelib::leaky_generic(1); }\n",
    );
    ws
}

#[test]
fn budget_report_json_html_and_timeline_join() {
    let sb = Sandbox::new("report");
    let ws = create_sample_workspace(&sb);
    let log = sb.write(
        "timings.tsv",
        "unit\tcorelib\taarch64-apple-darwin\tlib\t0\t400000\tmiss\twhizzler\t-\tt1\n\
         phase\tcorelib\tbackend\t150000\t350000\tt1\n\
         unit\tapp\taarch64-apple-darwin\tbin\t400000\t900000\tmiss\twhizzler\t-\tt2\n\
         phase\tapp\tbackend\t500000\t700000\tt2\n\
         phase\tapp\tlink\t700000\t760000\tt2\n\
         ccid\tsrc/foo.c\t15\tmemo\n\
         build\t0\t905000\t0\n",
    );

    // 1. Timeline --render preserves tag-correlated per-crate phases and recognizes ccid.
    let tl = sb.run(["timeline", "--render", log.to_str().unwrap(), "--format", "json"]);
    assert!(tl.status.success(), "stderr: {}", String::from_utf8_lossy(&tl.stderr));
    let tl_json: serde_json::Value = serde_json::from_slice(&tl.stdout).unwrap();
    assert_eq!(tl_json["skipped_lines"], 0);
    assert_eq!(tl_json["crates"][0]["crate"], "app");
    assert_eq!(tl_json["crates"][0]["frontend_ms"], 240);
    assert_eq!(tl_json["crates"][0]["backend_ms"], 200);
    assert_eq!(tl_json["crates"][0]["link_ms"], 60);
    assert_eq!(tl_json["crates"][1]["crate"], "corelib");
    assert_eq!(tl_json["crates"][1]["frontend_ms"], 200);
    assert_eq!(tl_json["crates"][1]["backend_ms"], 200);

    // 2. Budget JSON report with --timeline join.
    let out = sb.run([
        "budget",
        "--dir",
        ws.to_str().unwrap(),
        "--timeline",
        log.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json["timeline_loaded"], true);
    assert_eq!(json["crates_total"], 2);
    let keys: Vec<&str> = json["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|f| f["key"].as_str())
        .collect();
    assert!(keys.contains(&"rmeta_leak corelib::src/lib.rs::leaky_generic"), "{keys:?}");
    assert!(keys.contains(&"alloc_in_loop corelib::src/lib.rs::hot_loop"), "{keys:?}");
    assert!(keys.contains(&"unfinished corelib::src/lib.rs::stub"), "{keys:?}");
    // #[cfg(test)] todo!() must be ignored.
    assert!(!keys.iter().any(|k| k.contains("ignored_todo")), "{keys:?}");

    let core = json["crates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["crate"] == "corelib")
        .unwrap();
    assert_eq!(core["transitive_rdeps"], 1);
    assert_eq!(core["on_critical_path"], true);
    assert_eq!(core["timing"]["ms"], 400);
    assert_eq!(core["timing"]["frontend_ms"], 200);

    // 3. Budget HTML report is self-contained with zero <script>.
    let html_out = sb.run([
        "budget",
        "--dir",
        ws.to_str().unwrap(),
        "--format",
        "html",
    ]);
    assert!(html_out.status.success());
    let html = String::from_utf8_lossy(&html_out.stdout);
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(!html.contains("<script"));
    assert!(html.contains("corelib"));
}

#[test]
fn budget_lock_check_regression_tighten_and_usage_errors() {
    let sb = Sandbox::new("lock");
    let ws = create_sample_workspace(&sb);
    let lock_file = ws.join(".whizzler/budget.lock");

    // Create lockfile.
    let init = sb.run(["budget", "lock", "--dir", ws.to_str().unwrap()]);
    assert!(init.status.success(), "stderr: {}", String::from_utf8_lossy(&init.stderr));
    assert!(lock_file.is_file());
    let initial_lock = fs::read_to_string(&lock_file).unwrap();
    assert!(initial_lock.contains("unfinished corelib::src/lib.rs::stub"));

    // Clean --check passes.
    let ok = sb.run(["budget", "lock", "--dir", ws.to_str().unwrap(), "--check"]);
    assert!(ok.status.success(), "stderr: {}", String::from_utf8_lossy(&ok.stderr));

    // Introduce a new unfinished marker -> --check fails with exit 1.
    let app_main = ws.join("crates/app/src/main.rs");
    let orig_main = fs::read_to_string(&app_main).unwrap();
    fs::write(&app_main, format!("{orig_main}\nfn extra() {{ unimplemented!() }}\n")).unwrap();
    let fail = sb.run(["budget", "lock", "--dir", ws.to_str().unwrap(), "--check"]);
    assert_eq!(fail.status.code(), Some(1));
    let fail_err = String::from_utf8_lossy(&fail.stderr);
    assert!(fail_err.contains("unfinished app::src/main.rs::extra"), "{fail_err}");

    // Fix the regression AND remove corelib's stub -> lock --update tightens automatically.
    fs::write(&app_main, &orig_main).unwrap();
    let core_lib = ws.join("crates/corelib/src/lib.rs");
    let core_src = fs::read_to_string(&core_lib).unwrap().replace("todo!()", "0");
    fs::write(&core_lib, core_src).unwrap();

    let tighten = sb.run(["budget", "lock", "--dir", ws.to_str().unwrap(), "--update", "--format", "json"]);
    assert!(tighten.status.success());
    let tjson: serde_json::Value = serde_json::from_slice(&tighten.stdout).unwrap();
    assert!(tjson["removed"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v.as_str() == Some("unfinished corelib::src/lib.rs::stub")));
    let tightened_lock = fs::read_to_string(&lock_file).unwrap();
    assert!(!tightened_lock.contains("unfinished corelib::src/lib.rs::stub"));

    // Invalid flag combination --check --update exits 2.
    let bad = sb.run(["budget", "lock", "--check", "--update"]);
    assert_eq!(bad.status.code(), Some(2));
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(bad_err.contains("[wz error]"), "{bad_err}");
    assert!(bad_err.contains("[wz hint]"), "{bad_err}");
    let _ = Path::new(&lock_file);
}

#[test]
fn budget_edge_cases_workspace_deps_cfg_test_loops_trait_impls_and_orphan_phase() {
    let sb = Sandbox::new("edges");
    let ws = sb.root.join("ws");
    sb.write(
        "ws/Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/*\"]\nexclude = [\"crates/excluded\"]\n\n\
         [workspace.dependencies]\nmy_alias = { package = \"corelib\", path = \"crates/corelib\" }\n",
    );
    sb.write(
        "ws/crates/corelib/Cargo.toml",
        "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    sb.write(
        "ws/crates/corelib/src/lib.rs",
        "pub trait Alpha { fn work(&self); }\n\
         pub trait Beta { fn work(&self); }\n\
         pub struct Thing;\n\n\
         impl Alpha for Thing {\n\
         \tfn work(&self) { todo!() }\n\
         }\n\n\
         impl Beta for Thing {\n\
         \tfn work(&self) { todo!() }\n\
         }\n\n\
         impl Thing {\n\
         \t#[cfg(test)]\n\
         \tpub fn test_only_method() { todo!() }\n\n\
         \t#[cfg(all(test, not(miri)))]\n\
         \tpub fn compound_test_only() { todo!() }\n\n\
         \t#[cfg(not(test))]\n\
         \tpub fn prod_only() { todo!() }\n\
         }\n\n\
         #[cfg(test)]\n\
         pub mod hidden_test_mod {\n\
         \tpub fn hidden() { todo!() }\n\
         }\n\n\
         pub fn iter_expr_once(v: &str) -> usize {\n\
         \tlet mut n = 0;\n\
         \tfor ch in format!(\"{v}\").chars() {\n\
         \t\tn += ch.len_utf8();\n\
         \t}\n\
         \tn\n\
         }\n",
    );
    sb.write(
        "ws/crates/app/Cargo.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\nmy_alias = { workspace = true }\n",
    );
    sb.write("ws/crates/app/src/main.rs", "fn main() {}\n");
    // Excluded workspace subtree must not be counted.
    sb.write(
        "ws/crates/excluded/sub/Cargo.toml",
        "[package]\nname = \"excluded_sub\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    sb.write("ws/crates/excluded/sub/src/lib.rs", "pub fn nope() { todo!() }\n");

    let log = sb.write(
        "timings.tsv",
        "unit\tcorelib\taarch64-apple-darwin\tlib\t0\t400000\tmiss\twhizzler\t-\tt1\n\
         phase\tcorelib\tbackend\t100000\t250000\tt1\n\
         phase\tcorelib\tbackend\t0\t90000\torphan_tag\n\
         build\t0\t410000\t0\n",
    );

    let out = sb.run([
        "budget",
        "--dir",
        ws.to_str().unwrap(),
        "--timeline",
        log.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json["crates_total"], 2);

    let core = json["crates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["crate"] == "corelib")
        .unwrap();
    // Workspace-inherited renamed dependency resolved to corelib.
    assert_eq!(core["direct_rdeps"], 1);
    assert_eq!(core["transitive_rdeps"], 1);
    // Orphan tagged phase row must not alter corelib's backend_ms (150ms) / frontend_ms (250ms).
    assert_eq!(core["timing"]["backend_ms"], 150);
    assert_eq!(core["timing"]["frontend_ms"], 250);

    let keys: Vec<&str> = json["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|f| f["key"].as_str())
        .collect();
    // Distinct trait impl keys.
    assert!(keys.contains(&"unfinished corelib::src/lib.rs::<Thing as Alpha>::work"), "{keys:?}");
    assert!(keys.contains(&"unfinished corelib::src/lib.rs::<Thing as Beta>::work"), "{keys:?}");
    // #[cfg(not(test))] is scanned; #[cfg(test)] and #[cfg(all(test, ...))] are skipped.
    assert!(keys.contains(&"unfinished corelib::src/lib.rs::Thing::prod_only"), "{keys:?}");
    assert!(!keys.iter().any(|k| k.contains("test_only_method")), "{keys:?}");
    assert!(!keys.iter().any(|k| k.contains("compound_test_only")), "{keys:?}");
    assert!(!keys.iter().any(|k| k.contains("hidden_test_mod")), "{keys:?}");
    // `for ch in format!(...).chars()` runs once before the loop, not inside loop body.
    assert!(!keys.iter().any(|k| k.contains("iter_expr_once")), "{keys:?}");
    // Excluded crate is ignored.
    assert!(!keys.iter().any(|k| k.contains("excluded_sub")), "{keys:?}");
}

#[test]
fn budget_implicit_members_from_workspace_dep_and_dev_dep_and_cache_invalidation() {
    let sb = Sandbox::new("implicit");
    let ws = sb.root.join("ws");
    // Only `crates/app` is listed in `members`; `corelib` is referenced via workspace.dependencies
    // path inheritance and `test_support` via `[dev-dependencies]`. Both are implicit Cargo members.
    sb.write(
        "ws/Cargo.toml",
        "[workspace]\nresolver = \"2\"\nmembers = [\"crates/app\"]\n\n\
         [workspace.dependencies]\ncorelib = { path = \"crates/corelib\" }\n",
    );
    sb.write(
        "ws/crates/corelib/Cargo.toml",
        "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    let core_src = sb.write("ws/crates/corelib/src/lib.rs", "pub fn a() -> i32 { todo!() }\n");
    sb.write(
        "ws/crates/test_support/Cargo.toml",
        "[package]\nname = \"test_support\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    sb.write("ws/crates/test_support/src/lib.rs", "pub fn helper() -> i32 { unimplemented!() }\n");
    sb.write(
        "ws/crates/app/Cargo.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n\
         [dependencies]\ncorelib = { workspace = true }\n\n\
         [dev-dependencies]\ntest_support = { path = \"../test_support\" }\n",
    );
    sb.write("ws/crates/app/src/main.rs", "fn main() { let _ = corelib::a(); }\n");

    // Cold run: discovers all 3 members (via cargo metadata fallback) and populates WHIZZLER_HOME cache.
    let cold = sb.run(["budget", "--dir", ws.to_str().unwrap(), "--format", "json"]);
    assert!(cold.status.success(), "stderr: {}", String::from_utf8_lossy(&cold.stderr));
    let cold_json: serde_json::Value = serde_json::from_slice(&cold.stdout).unwrap();
    assert_eq!(cold_json["crates_total"], 3, "expected app + corelib + test_support: {cold_json}");
    let cold_keys: Vec<&str> = cold_json["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|f| f["key"].as_str())
        .collect();
    assert!(cold_keys.contains(&"unfinished corelib::src/lib.rs::a"), "{cold_keys:?}");
    assert!(cold_keys.contains(&"unfinished test_support::src/lib.rs::helper"), "{cold_keys:?}");
    let ts_crate = cold_json["crates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["crate"] == "test_support")
        .unwrap();
    assert_eq!(ts_crate["direct_rdeps"], 0, "dev-dep must not add rdep edge");

    // Wait briefly so files quiesce, populate cache, then verify truncated cache fails closed.
    std::thread::sleep(std::time::Duration::from_millis(40));
    let populated = sb.run(["budget", "--dir", ws.to_str().unwrap(), "--format", "json"]);
    assert!(populated.status.success());
    assert_eq!(populated.stdout, cold.stdout);

    // Truncate the written cache file right after `F\tcorelib::src/lib.rs\t...\t1` (dropping
    // corelib's `D\t` finding row) -> strict parser must fail closed and still report all findings!
    let cache_dir = sb.home.join("cache").join("budget-ast-v1");
    let mut truncated_count = 0usize;
    for entry in fs::read_dir(&cache_dir).expect("budget cache dir must exist").flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("tsv") {
            let content = fs::read_to_string(&p).unwrap();
            let lines: Vec<&str> = content.lines().collect();
            let core_pos = lines
                .iter()
                .position(|l| l.starts_with("F\tcorelib::src/lib.rs\t"))
                .expect("expected corelib entry in budget cache");
            let truncated = lines[..=core_pos].join("\n") + "\n";
            fs::write(&p, truncated).unwrap();
            truncated_count += 1;
        }
    }
    assert!(truncated_count > 0, "must have truncated at least one cache file");
    let after_trunc = sb.run(["budget", "--dir", ws.to_str().unwrap(), "--format", "json"]);
    assert!(after_trunc.status.success());
    assert_eq!(after_trunc.stdout, cold.stdout, "truncated cache must fail closed");

    // Edit corelib/src/lib.rs -> cache invalidates immediately and drops the resolved finding.
    std::thread::sleep(std::time::Duration::from_millis(40));
    fs::write(&core_src, "pub fn a() -> i32 { 42 }\n").unwrap();
    let after = sb.run(["budget", "--dir", ws.to_str().unwrap(), "--format", "json"]);
    assert!(after.status.success());
    let after_json: serde_json::Value = serde_json::from_slice(&after.stdout).unwrap();
    let after_keys: Vec<&str> = after_json["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|f| f["key"].as_str())
        .collect();
    assert!(!after_keys.iter().any(|k| k.contains("corelib::src/lib.rs::a")), "{after_keys:?}");
    assert!(after_keys.contains(&"unfinished test_support::src/lib.rs::helper"), "{after_keys:?}");
}
