//! Work after a unit compiled or restored (§2.4 step 8): dep-info `env-dep` lines, ID
//! records, build-script shims, the fast-edit note and the timing row.

use std::path::{Path, PathBuf};

use wz_runtime::conductor::env_registry::default_on_flag_is_on;
use whizzler_depot::HexKey;

use crate::envplan::names;
use crate::rustcwrap::depinfo::{add_env_deps, unremap_workspace};
use crate::rustcwrap::wzid::write_wzid;
use crate::rustcwrap::UnitJob;
use crate::seams::{ClockLog, ClockRow, UnitFacts};

/// Apple tool variables whose changes must make Cargo rerun a unit.
const APPLE_TOOL_VARS: [&str; 7] = [
    "SDKROOT",
    "DEVELOPER_DIR",
    "MACOSX_DEPLOYMENT_TARGET",
    "IPHONEOS_DEPLOYMENT_TARGET",
    "TVOS_DEPLOYMENT_TARGET",
    "WATCHOS_DEPLOYMENT_TARGET",
    "XROS_DEPLOYMENT_TARGET",
];

/// The `# env-dep:` lines the wrapper adds to every unit's dep-info (§3.9.3 use 2).
pub fn depinfo_additions(job: &UnitJob<'_>) -> Vec<(String, Option<String>)> {
    let value = |name: &str| job.base_env.get(name).map(|v| v.to_string_lossy().into_owned());
    let mut extra = vec![(names::SETUP_PRINT_ID.to_string(), job.handoff.config_id.clone())];
    if job.target.contains("-apple-") {
        for name in APPLE_TOOL_VARS {
            extra.push((name.to_string(), value(name)));
        }
    }
    if job.programs.len() > 1 {
        extra.push((names::CLIPPY_DISABLE_DOCS_LINKS.to_string(), value(names::CLIPPY_DISABLE_DOCS_LINKS)));
    }
    extra
}

/// The dep-info Cargo will read: env-deps added and `/whizzler-workspace` undone.
pub fn finish_depinfo_text(job: &UnitJob<'_>, text: &str) -> String {
    let with_deps = add_env_deps(text, &depinfo_additions(job));
    unremap_workspace(&with_deps, job.handoff.tree_top.as_deref())
}

/// Rewrites the dep-info file in place (temp sibling + rename) when it changes,
/// returning the settled dep-info text that now lives on disk.
pub fn settle_depinfo(job: &UnitJob<'_>, path: &Path, text: &str) -> String {
    let finished = finish_depinfo_text(job, text);
    if finished != text || !path.exists() {
        let _ = whizzler_depot::swap_in_owner_note(path, finished.as_bytes());
    }
    finished
}

/// Writes an ID record next to every output.
pub fn record_ids(outputs: &[(PathBuf, HexKey)], unit: Option<&HexKey>, complete: bool) {
    for (path, sha) in outputs {
        write_wzid(path, sha, unit, complete);
    }
}

/// Wraps a freshly linked build-script binary with the depot's shim (Unix, depot present).
pub fn shim_build_script(job: &UnitJob<'_>, depot_root: Option<&Path>) {
    if !cfg!(unix) || !job.line.is_setup_script() || !job.line.links_artifact() {
        return;
    }
    let Some(root) = depot_root else { return };
    if !default_on_flag_is_on(job.base_env.get(names::BUILD_SCRIPT_CACHE)) {
        return;
    }
    let (Some(dir), Some(stem)) = (job.line.out_dir.as_deref(), job.line.artifact_stem()) else { return };
    let exe = dir.join(&stem);
    if exe.is_file() {
        let _ = whizzler_depot::wrap_build_script(&exe, root);
    }
}

/// Hands a successful dev plugin unit to fast edit (skipped for optimized release units),
/// and records non-plugin compiles so the front end never mistakes a `Direct`/`PassThrough`
/// build for a zero-compile or delta-only run.
pub fn note_for_hotedit(job: &UnitJob<'_>, outputs: &[PathBuf], depinfo_text: Option<&str>) {
    if !job.plugin_unit {
        crate::hotedit::record_unit_activity(crate::hotedit::UnitActivity::Full);
        return;
    }
    if job.line.opt_level().is_some_and(|o| o != "0") {
        return;
    }
    let args: Vec<String> = job.line.words.iter().cloned().chain(job.dress.flags.iter().cloned()).collect();
    let rlib = job.line.rlib_target().filter(|p| p.exists());
    let depinfo = job.line.depinfo_path();
    let pkg_home = job.base_env.present_value(names::CARGO_MANIFEST_DIR).map(PathBuf::from);
    let facts = UnitFacts {
        rlib: rlib.as_deref(),
        depinfo: depinfo.as_deref(),
        depinfo_text,
        cwd: &job.cwd,
        rustc: job.programs.last().map(PathBuf::as_path).unwrap_or(Path::new("rustc")),
        args: &args,
        env: &job.dress.env,
        pkg_home: pkg_home.as_deref(),
        tree_top: job.handoff.tree_top.as_deref(),
        setup_print: job.handoff.config_id.as_deref().unwrap_or(""),
        crate_name: &job.krate,
        yields_exe: job.line.yields_exe(),
        outputs,
    };
    crate::hotedit::note_unit(&facts);
}

/// Appends the unit's timing row when a timing log is active.
pub fn clock_unit(job: &UnitJob<'_>, start_us: u64, hit: bool, detail: &str, tag: &str) {
    let Some(log) = ClockLog::read_from_env() else { return };
    let kinds = job.line.crate_types.join(",");
    log.append(&ClockRow::Unit {
        krate: &job.krate,
        target: &job.target,
        crate_types: &kinds,
        start_us,
        end_us: crate::session::epoch_micros(),
        hit,
        backend: job.backend_name(),
        detail,
        tag,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envplan::child::ConductorEnv;
    use crate::hotedit::recipe::recipe_path;
    use crate::rustcwrap::inject::UnitDress;
    use crate::rustcwrap::invocation::read_rustc_line;
    use crate::rustcwrap::remap::UnitRelocation;
    use crate::rustcwrap::route::read_handoff;

    #[test]
    fn note_for_hotedit_runs_for_v2_plugin_units() {
        let dir = crate::chores::burrow::scratch_den("postunit-v2-hotedit");
        let host = if cfg!(windows) { "x86_64-pc-windows-msvc" } else { "aarch64-apple-darwin" };
        let yard = dir.join("target");
        let deps = yard.join("debug/deps");
        let pkg = dir.join("pkg");
        std::fs::create_dir_all(&deps).unwrap();
        std::fs::create_dir_all(&pkg).unwrap();
        let rlib = deps.join("libdemo-1.rlib");
        std::fs::write(&rlib, b"rlib").unwrap();
        let recipe = recipe_path(&rlib);
        std::fs::create_dir_all(recipe.parent().unwrap()).unwrap();
        std::fs::write(&recipe, b"stale").unwrap();

        let env = ConductorEnv::seeded_with([
            ("__WHIZZLER_GEN_ENGINE".into(), "whizzler-v2:ab".into()),
            (names::TC_HOST.into(), host.into()),
            (names::TREE_TOP.into(), dir.as_os_str().to_os_string()),
            (names::TREE_YARD.into(), yard.as_os_str().to_os_string()),
            (names::CARGO_MANIFEST_DIR.into(), pkg.as_os_str().to_os_string()),
        ]);
        let handoff = read_handoff(&env).unwrap();
        let line = read_rustc_line(vec![
            "--crate-name".into(),
            "demo".into(),
            "src/lib.rs".into(),
            "--crate-type".into(),
            "lib".into(),
            "--emit=link".into(),
            "-C".into(),
            "extra-filename=-1".into(),
            "--out-dir".into(),
            deps.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let dress = UnitDress { env: env.clone(), ..UnitDress::default() };
        let llvm_job = UnitJob {
            handoff: &handoff,
            line: &line,
            programs: &[],
            cwd: dir.clone(),
            base_env: &env,
            dress: dress.clone(),
            relocation: UnitRelocation::default(),
            krate: "demo".into(),
            engine: "whizzler-v2:ab".into(),
            rustc_id: "r1".into(),
            target: host.into(),
            plugin_unit: false,
        };
        note_for_hotedit(&llvm_job, &[], None);
        assert!(recipe.is_file(), "non-plugin unit must skip hotedit");

        let v2_job = UnitJob { plugin_unit: true, dress, ..llvm_job };
        note_for_hotedit(&v2_job, &[], None);
        assert!(!recipe.exists(), "v2 plugin unit must enter hotedit::note_unit");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
