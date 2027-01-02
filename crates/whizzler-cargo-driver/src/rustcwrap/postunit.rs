//! Work after a unit compiled or restored (§2.4 step 8): dep-info `env-dep` lines, ID
//! records, build-script shims, the fast-edit note and the timing row.

use std::path::{Path, PathBuf};

use wz_runtime::conductor::env_registry::default_on_flag_is_on;
use whizzler_depot::HexKey;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::rustcwrap::depinfo::{add_env_deps, unremap_workspace};
use crate::rustcwrap::invocation::RustcLine;
use crate::rustcwrap::wzid::{read_wzid, write_wzid, wzid_path, WzidStamp};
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

fn path_in_out_dir(raw: &Path, cwd: &Path, out_dir_abs: &Path) -> bool {
    let abs = if raw.is_absolute() { raw.to_path_buf() } else { cwd.join(raw) };
    if abs.starts_with(out_dir_abs) {
        return true;
    }
    let Ok(canon_out) = std::fs::canonicalize(out_dir_abs) else {
        return false;
    };
    if let Ok(canon_abs) = std::fs::canonicalize(&abs) {
        return canon_abs.starts_with(&canon_out);
    }
    abs.parent()
        .and_then(|p| std::fs::canonicalize(p).ok())
        .is_some_and(|p| p.starts_with(&canon_out))
}

/// True when `OUT_DIR` is set and `line`'s `--out-dir`, input source, or any listed
/// output lives inside `OUT_DIR` (a `build.rs` `$RUSTC` probe rather than a Cargo unit).
pub(super) fn targets_build_script_out_dir(
    line: &RustcLine,
    env: &ConductorEnv,
    cwd: &Path,
    outputs: &[PathBuf],
) -> bool {
    let Some(out_dir) = env.present_value(names::OUT_DIR).map(PathBuf::from) else {
        return false;
    };
    let out_dir_abs = if out_dir.is_absolute() { out_dir } else { cwd.join(out_dir) };
    let in_out = |p: &Path| path_in_out_dir(p, cwd, &out_dir_abs);
    line.out_dir.as_deref().is_some_and(in_out)
        || line.input.as_deref().map(Path::new).is_some_and(in_out)
        || outputs.iter().any(|p| in_out(p))
}

/// Returns `true` when post-unit mutations require synchronous depot shelving before
/// returning to Cargo:
/// - `build_script_*` units (`shim_build_script` immediately renames `<exe>` to `.wz-inner`)
/// - units emitting macOS frozen-exec artifacts (`.dylib` / `build-script-*` / `build_script_*`,
///   which the depot hard-links and `chmod 0o555`s in place)
/// - `build.rs` probes writing inside `OUT_DIR` (which `build.rs` may `remove_dir_all`
///   immediately after `rustc` exits, racing with background `ShelfWorker` `.wzid` writes).
pub fn requires_sync_shelve(job: &UnitJob<'_>, outputs: &[PathBuf]) -> bool {
    job.line.is_setup_script()
        || targets_build_script_out_dir(job.line, job.base_env, &job.cwd, outputs)
        || outputs
            .iter()
            .any(|p| whizzler_depot::frozen_exec_leaf(p.file_name().unwrap_or_default()))
}

fn pre_rename_identity(path: &Path) -> Option<(u64, u64, u64, i128)> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let stamp = whizzler_depot::InodeStamp::at(path).ok()?;
    Some((stamp.dev, stamp.ino, stamp.len, stamp.mtime_ns))
}

/// Removes the stale pre-rename `<exe>.wzid` and writes `<inner>.wzid` with the exact
/// post-rename `FileStamp` only when `inner` still carries the exact `(dev, ino, len, mod_ns)`
/// observed on `exe` immediately before `wrap_build_script` renamed it.
fn transfer_wzid_to_inner(
    exe: &Path,
    inner: &Path,
    pre_identity: Option<(u64, u64, u64, i128)>,
    recorded: Option<WzidStamp>,
) {
    let _ = std::fs::remove_file(wzid_path(exe));
    let (Some(before), Some(id)) = (pre_identity, recorded) else { return };
    if pre_rename_identity(inner) == Some(before) {
        write_wzid(inner, &id.sha, id.unit.as_ref(), id.complete);
    }
}

/// Removes any leftover build-script shim sidecars (`<exe>.wz-inner`, `<exe>.wz-inner.wzid`,
/// `<exe>.wz-shim`, plus Windows `<stem>.wz-inner.exe`) when wrapping is skipped so downstream
/// checks (such as `hotedit`'s `verify_open_package_script`) can never observe a stale inner
/// executable after a `build.rs` edit.
fn remove_stale_shim_sidecars(dir: &Path, stem: &str) {
    let exe_leaf = format!("{stem}{}", std::env::consts::EXE_SUFFIX);
    let inner = dir.join(format!("{exe_leaf}.wz-inner"));
    let _ = std::fs::remove_file(&inner);
    let _ = std::fs::remove_file(wzid_path(&inner));
    let _ = std::fs::remove_file(dir.join(format!("{exe_leaf}.wz-shim")));
    #[cfg(windows)]
    {
        let alt_inner = dir.join(format!("{stem}.wz-inner{}", std::env::consts::EXE_SUFFIX));
        let _ = std::fs::remove_file(&alt_inner);
        let _ = std::fs::remove_file(wzid_path(&alt_inner));
    }
}

/// Maximum source size (bytes) of an external zero-dependency `build.rs` considered trivial
/// enough to skip shimming. Running such a script directly takes < 1 ms, whereas shimming and
/// probing the yields cache adds ~20 ms of fork/exec/hash overhead.
const TRIVIAL_BUILD_SCRIPT_MAX_BYTES: u64 = 8192;

/// True when `job` compiles a tiny, zero-external-dep `build.rs` belonging strictly to an
/// external dependency outside `job.handoff.tree_top` (`--cap-lints allow`), that cannot
/// invoke external tools (`Command` / `std::process`) or pull in sibling modules (`mod ` /
/// `include!`). Skipping `wrap_build_script` is always sound because Cargo executes the
/// real binary directly in < 1 ms.
///
/// All workspace/in-repo scripts (or when `tree_top` is unknown) return `false` so they
/// always stay eligible for caching and `hotedit`'s `.wz-open-script.json` receipts.
fn is_trivial_build_script(job: &UnitJob<'_>) -> bool {
    if job.line.cap_lints.as_deref() != Some("allow") || !job.line.externs.is_empty() {
        return false;
    }
    let Some(tree_top) = job.handoff.tree_top.as_deref() else { return false };
    let Some(input) = job.line.input.as_deref() else { return false };
    let src_path = job.cwd.join(input);
    let Ok(meta) = std::fs::symlink_metadata(&src_path) else { return false };
    if !meta.file_type().is_file() || meta.len() > TRIVIAL_BUILD_SCRIPT_MAX_BYTES {
        return false;
    }
    let (Ok(canon_src), Ok(canon_top)) = (std::fs::canonicalize(&src_path), std::fs::canonicalize(tree_top)) else {
        return false;
    };
    if canon_src.starts_with(&canon_top) {
        return false;
    }
    let Ok(bytes) = std::fs::read(&canon_src) else { return false };
    if bytes.len() as u64 > TRIVIAL_BUILD_SCRIPT_MAX_BYTES {
        return false;
    }
    let Ok(text) = std::str::from_utf8(&bytes) else { return false };
    !(text.contains("Command")
        || text.contains("std::process")
        || text.contains("mod ")
        || text.contains("include!"))
}

/// Wraps a freshly linked build-script binary with the depot's shim (when a depot is present).
pub fn shim_build_script(job: &UnitJob<'_>, depot_root: Option<&Path>) {
    if !job.line.is_setup_script() || !job.line.links_artifact() {
        return;
    }
    let (Some(dir), Some(stem)) = (job.line.out_dir.as_deref(), job.line.artifact_stem()) else { return };
    let Some(root) = depot_root else {
        remove_stale_shim_sidecars(dir, &stem);
        return;
    };
    if !default_on_flag_is_on(job.base_env.get(names::BUILD_SCRIPT_CACHE)) || is_trivial_build_script(job) {
        remove_stale_shim_sidecars(dir, &stem);
        return;
    }
    let exe_leaf = format!("{stem}{}", std::env::consts::EXE_SUFFIX);
    let exe = dir.join(&exe_leaf);
    if exe.is_file() {
        let pre_identity = pre_rename_identity(&exe);
        let recorded = read_wzid(&exe);
        if whizzler_depot::wrap_build_script(&exe, root) == whizzler_depot::ShimOutcome::Wrapped {
            let inner = whizzler_depot::read_build_script_shim(&exe)
                .map(|(real, _)| real)
                .unwrap_or_else(|| dir.join(format!("{exe_leaf}.wz-inner")));
            transfer_wzid_to_inner(&exe, &inner, pre_identity, recorded);
        }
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

    #[test]
    fn transfer_wzid_to_inner_removes_stale_pre_rename_wzid_and_checks_identity() {
        let dir = crate::chores::burrow::scratch_den("postunit-transfer-wzid");
        let exe = dir.join("build_script_build-1");
        let inner = dir.join("build_script_build-1.wz-inner");
        std::fs::write(&exe, b"script binary").unwrap();
        let sha = whizzler_depot::digest_file(&exe).unwrap().0;
        let unit = whizzler_depot::hash_of_bytes(b"unit");
        write_wzid(&exe, &sha, Some(&unit), true);

        let pre_id = pre_rename_identity(&exe);
        let recorded = read_wzid(&exe);
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::rename(&exe, &inner).unwrap();
        transfer_wzid_to_inner(&exe, &inner, pre_id, recorded.clone());

        assert!(!wzid_path(&exe).exists(), "stale pre-rename <exe>.wzid must be removed");
        assert_eq!(read_wzid(&inner), recorded, "post-rename <inner>.wzid must match inner's exact stamp");

        // Mismatched inner file (different inode/content) must NOT inherit the old SHA.
        let other_exe = dir.join("build_script_build-2");
        let other_inner = dir.join("build_script_build-2.wz-inner");
        std::fs::write(&other_exe, b"orig").unwrap();
        let pre2 = pre_rename_identity(&other_exe);
        write_wzid(&other_exe, &sha, Some(&unit), true);
        let rec2 = read_wzid(&other_exe);
        std::fs::write(&other_inner, b"different file").unwrap();
        transfer_wzid_to_inner(&other_exe, &other_inner, pre2, rec2);
        assert!(!wzid_path(&other_exe).exists());
        assert!(!wzid_path(&other_inner).exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shim_build_script_skips_trivial_zero_dep_scripts_and_keeps_nontrivial_ones() {
        let dir = crate::chores::burrow::scratch_den("postunit-trivial-build-script");
        let workspace = dir.join("workspace");
        let registry = dir.join("registry");
        let out_dir = workspace.join("target/debug/build/demo-1");
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::create_dir_all(&registry).unwrap();

        let env = ConductorEnv::seeded_with([
            ("__WHIZZLER_GEN_ENGINE".into(), "llvm".into()),
            (names::TREE_TOP.into(), workspace.as_os_str().to_os_string()),
        ]);
        let handoff = read_handoff(&env).unwrap();

        let env_no_top = ConductorEnv::seeded_with([("__WHIZZLER_GEN_ENGINE".into(), "llvm".into())]);
        let handoff_no_top = read_handoff(&env_no_top).unwrap();

        let check_trivial = |parent: &Path, stem: &str, src_body: &str, extra_args: &[&str], use_top: bool| -> bool {
            let src = parent.join(format!("{stem}.rs"));
            std::fs::write(&src, src_body).unwrap();
            let mut words = vec![
                "--crate-name".into(),
                "build_script_build".into(),
                src.to_string_lossy().into_owned(),
                "--crate-type".into(),
                "bin".into(),
                "--emit=dep-info,link".into(),
                "-C".into(),
                format!("extra-filename=-{stem}"),
                "--out-dir".into(),
                out_dir.to_string_lossy().into_owned(),
            ];
            words.extend(extra_args.iter().map(|s| s.to_string()));
            let line = read_rustc_line(words).unwrap();
            let (ho, be) = if use_top { (&handoff, &env) } else { (&handoff_no_top, &env_no_top) };
            let job = UnitJob {
                handoff: ho,
                line: &line,
                programs: &[],
                cwd: workspace.clone(),
                base_env: be,
                dress: UnitDress::default(),
                relocation: UnitRelocation::default(),
                krate: "build_script_build".into(),
                engine: "llvm".into(),
                rustc_id: "r1".into(),
                target: "aarch64-apple-darwin".into(),
                plugin_unit: false,
            };
            is_trivial_build_script(&job)
        };

        // 1. Trivial external registry crate (`windows_*_gnu` style: outside `tree_top`, `--cap-lints allow`, zero `--extern`, no Command).
        assert!(
            check_trivial(
                &registry,
                "win",
                "fn main() { let d = std::env::var(\"CARGO_MANIFEST_DIR\").unwrap(); println!(\"cargo:rustc-link-search=native={d}/lib\"); }\n",
                &["--cap-lints", "allow"],
                true,
            ),
            "trivial external registry build.rs must be classified trivial"
        );

        // 2. Missing `tree_top` must fail closed even for an otherwise trivial `--cap-lints allow` script.
        assert!(
            !check_trivial(
                &registry,
                "no_top",
                "fn main() { println!(\"cargo:rustc-cfg=fast\"); }\n",
                &["--cap-lints", "allow"],
                false,
            ),
            "unknown tree_top must fail closed"
        );

        // 3. Any in-workspace script (even with `rerun-if-changed` AND `--cap-lints allow`) must NOT be skipped.
        assert!(
            !check_trivial(
                &workspace,
                "ws_rerun",
                "fn main() { println!(\"cargo:rerun-if-changed=build.rs\"); println!(\"cargo:rustc-cfg=fast\"); }\n",
                &["--cap-lints", "allow"],
                true,
            ),
            "in-workspace build.rs must NOT be skipped"
        );

        // 4. In-workspace open script stays shimmed for `hotedit`.
        assert!(
            !check_trivial(
                &workspace,
                "ws_open",
                "fn main() { println!(\"cargo:rustc-cfg=open\"); }\n",
                &[],
                true,
            ),
            "workspace open build.rs must NOT be skipped"
        );

        // 5. External script without `--cap-lints allow` (e.g. `warn` or omitted) must NOT be skipped.
        assert!(
            !check_trivial(
                &registry,
                "cap_warn",
                "fn main() { println!(\"cargo:rustc-cfg=fast\"); }\n",
                &["--cap-lints", "warn"],
                true,
            ),
            "non-allow --cap-lints must NOT be skipped"
        );

        // 6. External script using `Command` stays shimmed even when small and zero-dep.
        assert!(
            !check_trivial(
                &registry,
                "cmd",
                "fn main() { let _ = std::process::Command::new(\"rustc\").arg(\"-vV\").output(); }\n",
                &["--cap-lints", "allow"],
                true,
            ),
            "build.rs spawning Command must NOT be skipped"
        );

        // 7. External script with an `--extern` crate dep stays shimmed.
        assert!(
            !check_trivial(
                &registry,
                "dep",
                "fn main() { println!(\"cargo:rerun-if-changed=build.rs\"); }\n",
                &["--cap-lints", "allow", "--extern", "cc=deps/libcc.rlib"],
                true,
            ),
            "build.rs with --extern must NOT be skipped"
        );

        // 8. External script larger than TRIVIAL_BUILD_SCRIPT_MAX_BYTES stays shimmed.
        let huge_src = format!("fn main() {{ /* {} */ }}\n", "x".repeat(TRIVIAL_BUILD_SCRIPT_MAX_BYTES as usize));
        assert!(
            !check_trivial(&registry, "huge", &huge_src, &["--cap-lints", "allow"], true),
            "oversized build.rs must NOT be skipped"
        );

        // 9. External script pulling in a sibling module (`mod `) or `include!` stays shimmed.
        assert!(
            !check_trivial(
                &registry,
                "mod",
                "mod helper;\nfn main() { helper::run(); }\n",
                &["--cap-lints", "allow"],
                true,
            ),
            "multi-file build.rs with `mod ` must NOT be skipped"
        );
        assert!(
            !check_trivial(
                &registry,
                "inc",
                "fn main() { include!(\"extra.rs\"); }\n",
                &["--cap-lints", "allow"],
                true,
            ),
            "multi-file build.rs with `include!` must NOT be skipped"
        );

        // 10. Symlinked build.rs fails closed (not skipped).
        #[cfg(unix)]
        {
            let target_rs = registry.join("real_trivial.rs");
            let link_rs = registry.join("link_trivial.rs");
            std::fs::write(&target_rs, "fn main() { println!(\"cargo:rustc-cfg=ok\"); }\n").unwrap();
            std::os::unix::fs::symlink(&target_rs, &link_rs).unwrap();
            let line = read_rustc_line(vec![
                "--crate-name".into(),
                "build_script_build".into(),
                link_rs.to_string_lossy().into_owned(),
                "--crate-type".into(),
                "bin".into(),
                "--emit=dep-info,link".into(),
                "--cap-lints".into(),
                "allow".into(),
                "--out-dir".into(),
                out_dir.to_string_lossy().into_owned(),
            ])
            .unwrap();
            let link_job = UnitJob {
                handoff: &handoff,
                line: &line,
                programs: &[],
                cwd: workspace.clone(),
                base_env: &env,
                dress: UnitDress::default(),
                relocation: UnitRelocation::default(),
                krate: "build_script_build".into(),
                engine: "llvm".into(),
                rustc_id: "r1".into(),
                target: "aarch64-apple-darwin".into(),
                plugin_unit: false,
            };
            assert!(!is_trivial_build_script(&link_job), "symlinked build.rs must fail closed");
        }

        // 11. Skipping shimming (trivial script OR cache disabled) removes stale `.wz-inner`,
        // `.wz-inner.wzid`, and `.wz-shim` sidecars while preserving the freshly linked executable.
        let depot_root = dir.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        for (case, disable_cache, src_dir) in [
            ("stale_trivial", false, &registry),
            ("stale_disabled", true, &workspace),
        ] {
            let src = src_dir.join(format!("{case}.rs"));
            std::fs::write(&src, "fn main() { println!(\"cargo:rustc-cfg=ok\"); }\n").unwrap();
            let stem = format!("build_script_build-{case}");
            let exe_leaf = format!("{stem}{}", std::env::consts::EXE_SUFFIX);
            let exe = out_dir.join(&exe_leaf);
            let inner = out_dir.join(format!("{exe_leaf}.wz-inner"));
            let inner_wzid = wzid_path(&inner);
            let shim_sidecar = out_dir.join(format!("{exe_leaf}.wz-shim"));
            std::fs::write(&exe, b"fresh exe").unwrap();
            std::fs::write(&inner, b"stale inner").unwrap();
            std::fs::write(&inner_wzid, b"stale wzid").unwrap();
            std::fs::write(&shim_sidecar, b"stale shim").unwrap();

            let mut case_env = env.clone();
            if disable_cache {
                case_env.set(names::BUILD_SCRIPT_CACHE, "0");
            }
            let case_line = read_rustc_line(vec![
                "--crate-name".into(),
                "build_script_build".into(),
                src.to_string_lossy().into_owned(),
                "--crate-type".into(),
                "bin".into(),
                "--emit=dep-info,link".into(),
                "-C".into(),
                format!("extra-filename=-{case}"),
                "--cap-lints".into(),
                "allow".into(),
                "--out-dir".into(),
                out_dir.to_string_lossy().into_owned(),
            ])
            .unwrap();
            let case_job = UnitJob {
                handoff: &handoff,
                line: &case_line,
                programs: &[],
                cwd: workspace.clone(),
                base_env: &case_env,
                dress: UnitDress::default(),
                relocation: UnitRelocation::default(),
                krate: "build_script_build".into(),
                engine: "llvm".into(),
                rustc_id: "r1".into(),
                target: "aarch64-apple-darwin".into(),
                plugin_unit: false,
            };
            shim_build_script(&case_job, Some(&depot_root));
            assert!(exe.is_file(), "{case}: fresh exe must remain");
            assert!(!inner.exists(), "{case}: stale .wz-inner must be removed");
            assert!(!inner_wzid.exists(), "{case}: stale .wz-inner.wzid must be removed");
            assert!(!shim_sidecar.exists(), "{case}: stale .wz-shim must be removed");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn requires_sync_shelve_guards_build_script_out_dir_probes_only() {
        let env = ConductorEnv::seeded_with([
            ("__WHIZZLER_GEN_ENGINE".into(), "whizzler-v2:ab".into()),
            (names::TC_HOST.into(), "aarch64-apple-darwin".into()),
            (names::CARGO_PKG_NAME.into(), "proc-macro2".into()),
            (names::OUT_DIR.into(), "/t/debug/build/proc-macro2/f8b51deb65e502e8/out".into()),
        ]);
        let handoff = read_handoff(&env).unwrap();
        let make_job = |line: &'static RustcLine| UnitJob {
            handoff: &handoff,
            line,
            programs: &[],
            cwd: PathBuf::from("/w/pkg"),
            base_env: &env,
            dress: UnitDress::default(),
            relocation: UnitRelocation::default(),
            krate: "proc_macro2".into(),
            engine: "llvm".into(),
            rustc_id: "r1".into(),
            target: "aarch64-apple-darwin".into(),
            plugin_unit: false,
        };
        let probe_line = Box::leak(Box::new(
            read_rustc_line(
                "--crate-name proc_macro2 --crate-type lib --emit=dep-info,link --out-dir /t/debug/build/proc-macro2/f8b51deb65e502e8/out/probe src/probe/span.rs"
                    .split_whitespace()
                    .map(str::to_string)
                    .collect(),
            )
            .unwrap(),
        ));
        let cargo_unit_line = Box::leak(Box::new(
            read_rustc_line(
                "--crate-name proc_macro2 --crate-type lib --emit=dep-info,metadata,link --out-dir /t/debug/build/proc-macro2/0fbf24f4b94e6d27/out src/lib.rs"
                    .split_whitespace()
                    .map(str::to_string)
                    .collect(),
            )
            .unwrap(),
        ));
        assert!(requires_sync_shelve(&make_job(probe_line), &[]));
        assert!(!requires_sync_shelve(&make_job(cargo_unit_line), &[]));
    }
}
