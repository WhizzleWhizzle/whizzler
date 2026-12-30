//! Synthetic slice workspace materializer, depot-backed builder, and direct runner.
//!
//! Materializes a [`SlicePlan`] into a persistent, lock-free scratch directory under
//! `<home>/cache/slices/<ws-hash>/<pkg>-<slot>/` backed by a shared `<home>/depot`
//! so cold monolith tests compile in a few seconds and warm edits hit incremental
//! / fast-patch in under a second.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use toml_edit::{Array, DocumentMut, Item, Table, Value};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::seams::{Backend, Ctx, RunCode};
use crate::test_fast::execute_standalone_harness;

use super::slicer::{render_crate_lib_rs, SlicePlan, SlicedCrate};
use super::workspace::WorkspaceInfo;

const MAX_SLICE_SLOTS: u32 = 8;

/// Error returned if the synthetic slice fails to materialize or compile (triggers fail-closed fallback).
#[derive(Debug)]
pub enum EmitError {
    Io(String),
    CompileFailed(String),
    MissingHarness,
}

impl std::fmt::Display for EmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "slice io error: {e}"),
            Self::CompileFailed(stderr) => {
                let first = stderr
                    .lines()
                    .find(|l| l.trim_start().starts_with("error"))
                    .unwrap_or("compile failed");
                write!(f, "slice compile failed ({first})")
            }
            Self::MissingHarness => write!(f, "slice produced no test harness executable"),
        }
    }
}

struct SliceSlot {
    root: PathBuf,
    target_dir: PathBuf,
    _lock: File,
}

/// Materializes `plan`, builds the tiny synthetic test crate via `whizzler` (depot-backed,
/// lock-free target dir), and executes the compiled test binary directly with the original
/// package's `cwd` and `CARGO_MANIFEST_DIR`.
#[allow(clippy::too_many_arguments)]
pub fn build_and_run_slice(
    ctx: &Ctx,
    ws: &WorkspaceInfo,
    plan: &SlicePlan,
    cargo: &Path,
    toolchain_lib_dir: &Path,
    env: &ConductorEnv,
    codegen: Option<Backend>,
    filter: &str,
    runner_args: &[OsString],
    quiet: bool,
    offline: bool,
    no_run: bool,
) -> Result<RunCode, EmitError> {
    let started = Instant::now();
    let slot = acquire_slice_slot(&ctx.home, &ws.root, &plan.orig_pkg_name)?;
    materialize_slice_workspace(&slot.root, ws, plan)?;

    let harness_exe = compile_slice_harness(ctx, &slot, env, codegen, offline)?;
    let build_ms = started.elapsed().as_millis();

    if !quiet {
        let test_count = plan.matched_tests.len();
        let crate_count = plan.crates.len();
        eprintln!(
            "[wz slice] compiled {} isolated test{} in `{}` ({} sliced crate{}, {:.2}s)",
            test_count,
            if test_count == 1 { "" } else { "s" },
            plan.orig_pkg_name,
            crate_count,
            if crate_count == 1 { "" } else { "s" },
            build_ms as f64 / 1000.0
        );
    }

    if no_run {
        return Ok(RunCode::OK);
    }

    let shelf = slot.target_dir.join("debug");
    let filter_os = (!filter.is_empty()).then(|| OsString::from(filter));
    let code = execute_standalone_harness(&crate::test_fast::runner::StandaloneHarness {
        exe: &harness_exe,
        package_dir: &plan.orig_pkg_dir,
        package_name: &plan.orig_pkg_name,
        cargo,
        shelf: &shelf,
        toolchain_lib_dir,
        filter: filter_os.as_ref(),
        runner_args,
    });
    Ok(code)
}

fn acquire_slice_slot(home: &Path, ws_root: &Path, pkg_name: &str) -> Result<SliceSlot, EmitError> {
    let canon = std::fs::canonicalize(ws_root).unwrap_or_else(|_| ws_root.to_path_buf());
    let ws_hash = &blake3::hash(canon.as_os_str().as_encoded_bytes()).to_hex()[..16];
    let pkg_slug: String = pkg_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let base = home.join("cache").join("slices").join(ws_hash);
    whizzler_depot::mint_owner_dirs(&base).map_err(|e| EmitError::Io(e.to_string()))?;

    for idx in 0..MAX_SLICE_SLOTS {
        let root = base.join(format!("{pkg_slug}-{idx}"));
        let target_dir = base.join(format!("target-{idx}"));
        whizzler_depot::mint_owner_dirs(&root).map_err(|e| EmitError::Io(e.to_string()))?;
        let lock_path = root.join(".wz-slice.lock");
        let Ok(file) = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
        else {
            continue;
        };
        if file.try_lock().is_ok() {
            return Ok(SliceSlot {
                root,
                target_dir,
                _lock: file,
            });
        }
    }
    Err(EmitError::Io("all slice slots are busy".to_string()))
}

/// Writes the synthetic Cargo workspace (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`,
/// and any recursively sliced workspace crates under `sliced_deps/`) only touching
/// files whose bytes changed so incremental compilation stays warm.
pub fn materialize_slice_workspace(root: &Path, ws: &WorkspaceInfo, plan: &SlicePlan) -> Result<(), EmitError> {
    let primary = plan
        .crates
        .get(&plan.primary_crate)
        .ok_or_else(|| EmitError::Io("primary crate missing from slice plan".into()))?;

    let sliced_dep_names: Vec<&str> = plan
        .crates
        .values()
        .filter(|c| !c.is_primary)
        .map(|c| c.crate_name.as_str())
        .collect();

    // Remove stale sliced_deps subdirs not in the current plan so Cargo workspace members match cleanly.
    let deps_dir = root.join("sliced_deps");
    if deps_dir.is_dir()
        && let Ok(entries) = std::fs::read_dir(&deps_dir)
    {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !sliced_dep_names.iter().any(|&n| n == name) {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }

    // Write each recursively sliced workspace dependency crate.
    for sliced in plan.crates.values().filter(|c| !c.is_primary) {
        let dir = deps_dir.join(&sliced.crate_name);
        let manifest = render_member_manifest(sliced, false, ws, &[]);
        write_if_changed(&dir.join("Cargo.toml"), manifest.as_bytes())?;
        let lib_rs = render_crate_lib_rs(sliced);
        write_if_changed(&dir.join("src").join("lib.rs"), lib_rs.as_bytes())?;
    }

    // Write root (primary) Cargo.toml with standalone `[workspace]` + filtered `[patch]` + fast `[profile]`.
    let root_manifest = render_member_manifest(primary, true, ws, &sliced_dep_names);
    let manifest_changed = write_if_changed(&root.join("Cargo.toml"), root_manifest.as_bytes())?;

    let primary_lib_rs = render_crate_lib_rs(primary);
    write_if_changed(&root.join("src").join("lib.rs"), primary_lib_rs.as_bytes())?;

    // Seed workspace Cargo.lock when missing or when slice Cargo.toml changed,
    // preserving exact pinned versions while avoiding churn on unchanged warm runs.
    if let Some(lock_src) = &ws.lockfile
        && let Ok(bytes) = std::fs::read(lock_src)
    {
        let lock_dst = root.join("Cargo.lock");
        if manifest_changed || !lock_dst.is_file() {
            let _ = std::fs::write(&lock_dst, &bytes);
        }
    }
    Ok(())
}

fn render_member_manifest(
    sliced: &SlicedCrate,
    is_root: bool,
    ws: &WorkspaceInfo,
    sliced_dep_members: &[&str],
) -> String {
    let mut doc = DocumentMut::new();

    if is_root {
        let mut ws_tbl = Table::new();
        let mut members = Array::new();
        members.push(".");
        for dep in sliced_dep_members {
            members.push(format!("sliced_deps/{dep}"));
        }
        ws_tbl.insert("members", Item::Value(Value::Array(members)));
        ws_tbl.insert("resolver", Item::Value(Value::from("2")));
        doc.insert("workspace", Item::Table(ws_tbl));
    }

    let mut pkg = Table::new();
    pkg.insert("name", Item::Value(Value::from(sliced.pkg_name.as_str())));
    pkg.insert("version", Item::Value(Value::from("0.1.0")));
    pkg.insert("edition", Item::Value(Value::from(sliced.edition.as_str())));
    doc.insert("package", Item::Table(pkg));

    let mut lib = Table::new();
    lib.insert("name", Item::Value(Value::from(sliced.crate_name.as_str())));
    lib.insert("path", Item::Value(Value::from("src/lib.rs")));
    doc.insert("lib", Item::Table(lib));

    let mut deps = Table::new();
    for dep_crate in &sliced.sliced_workspace_deps {
        let rel = if is_root {
            format!("sliced_deps/{dep_crate}")
        } else {
            format!("../{dep_crate}")
        };
        let mut it = toml_edit::InlineTable::new();
        it.insert("path", Value::from(rel));
        let key = ws
            .members
            .get(dep_crate)
            .map(|m| m.pkg_name.as_str())
            .unwrap_or(dep_crate.as_str());
        deps.insert(key, Item::Value(Value::InlineTable(it)));
    }
    for spec in sliced.external_deps.values() {
        if !sliced.sliced_workspace_deps.contains(&spec.rust_name) {
            deps.insert(&spec.dep_key, spec.raw_item.clone());
        }
    }
    if !deps.is_empty() {
        doc.insert("dependencies", Item::Table(deps));
    }

    let mut dev_deps = Table::new();
    for spec in sliced.external_dev_deps.values() {
        if !sliced.sliced_workspace_deps.contains(&spec.rust_name)
            && !sliced.external_deps.contains_key(&spec.rust_name)
        {
            dev_deps.insert(&spec.dep_key, spec.raw_item.clone());
        }
    }
    if !dev_deps.is_empty() {
        doc.insert("dev-dependencies", Item::Table(dev_deps));
    }

    if is_root {
        if let Some(patches) = &ws.patches {
            let filtered = filter_patches_for_slice(patches);
            if !filtered.is_empty() {
                doc.insert("patch", Item::Table(filtered));
            }
        }
        // Use fast unoptimized dev/test profiles (skipping heavy workspace `opt-level = 2`
        // overrides on deps so cold slices compile at maximum -O0 speed).
        let mut prof = Table::new();
        for name in ["dev", "test"] {
            let mut p = Table::new();
            p.insert("opt-level", Item::Value(Value::from(0)));
            p.insert("debug", Item::Value(Value::from("line-tables-only")));
            if cfg!(target_os = "macos") {
                p.insert("split-debuginfo", Item::Value(Value::from("unpacked")));
            }
            let mut pkg_star = Table::new();
            pkg_star.insert("debug", Item::Value(Value::from(0)));
            pkg_star.insert("opt-level", Item::Value(Value::from(0)));
            let mut pkg_tbl = Table::new();
            pkg_tbl.insert("*", Item::Table(pkg_star));
            p.insert("package", Item::Table(pkg_tbl));
            prof.insert(name, Item::Table(p));
        }
        doc.insert("profile", Item::Table(prof));
    }

    doc.to_string()
}

/// Drops heavy native/GUI/git-fork `[patch]` entries (e.g. `tauri`, `nsh-*`, `cef`)
/// that are never part of a pure-Rust slice so Cargo doesn't waste seconds resolving them.
fn filter_patches_for_slice(patches: &Table) -> Table {
    let mut out = Table::new();
    for (source_key, source_item) in patches.iter() {
        let Some(src_tbl) = source_item.as_table_like() else {
            continue;
        };
        let mut kept = Table::new();
        for (dep_key, dep_item) in src_tbl.iter() {
            if !super::workspace::is_heavy_crate_name(dep_key) {
                kept.insert(dep_key, dep_item.clone());
            }
        }
        if !kept.is_empty() {
            out.insert(source_key, Item::Table(kept));
        }
    }
    out
}

fn write_if_changed(path: &Path, content: &[u8]) -> Result<bool, EmitError> {
    if let Ok(existing) = std::fs::read(path)
        && existing == content
    {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| EmitError::Io(format!("{}: {e}", parent.display())))?;
    }
    std::fs::write(path, content).map_err(|e| EmitError::Io(format!("{}: {e}", path.display())))?;
    Ok(true)
}

fn compile_slice_harness(
    ctx: &Ctx,
    slot: &SliceSlot,
    env: &ConductorEnv,
    codegen: Option<Backend>,
    offline: bool,
) -> Result<PathBuf, EmitError> {
    let mut cmd = Command::new(&ctx.self_exe);
    if let Some(tc) = &ctx.toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    cmd.args(["test", "--lib", "--no-run", "--message-format=json"]);
    if let Some(backend) = codegen {
        let name = match backend {
            Backend::Whizzler => "whizzler",
            Backend::WhizzlerV2 => "whizzler-v2",
            Backend::Llvm => "llvm",
        };
        cmd.args(["--codegen", name]);
    }
    if offline {
        cmd.arg("--offline");
    }
    cmd.current_dir(&slot.root);
    env.apply(&mut cmd);
    // Strip internal wrapper handoffs so child `whizzler` runs cleanly as a top-level driver.
    for (k, _) in env.pairs() {
        if let Some(name) = k.to_str()
            && (name.starts_with(names::HANDOFF_FAMILY)
                || name == names::RUSTC_WRAPPER
                || name == names::RUSTC_WORKSPACE_WRAPPER
                || name == names::RUSTDOC_WRAPPER)
        {
            cmd.env_remove(&k);
        }
    }
    cmd.env(names::CARGO_TARGET_DIR, &slot.target_dir);
    cmd.env("WHIZZLER_TEST_SLICE", "0");
    cmd.env("WHIZZLER_LOCK_SLOTS", "0");

    let output = cmd
        .output()
        .map_err(|e| EmitError::Io(format!("spawn slice build: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        return Err(EmitError::CompileFailed(stderr));
    }

    let meta = whizzler_depot::listed_test_metadata(&output.stdout);
    meta.harnesses
        .into_iter()
        .find(|h| h.kind == "lib" && h.exe.is_file())
        .map(|h| h.exe)
        .ok_or(EmitError::MissingHarness)
}
