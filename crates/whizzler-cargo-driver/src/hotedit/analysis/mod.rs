//! Targeted `whizzler check` (`whizzlerd-v2`) and dirty-crate `whizzler clippy`
//! (`clippy-driver`) fast path across stable and nightly toolchains, including
//! multi-target workspaces. Cargo owns the baseline and all of its outputs.
mod classify;
#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
pub(crate) use classify::isolated_literal;
mod clippy;
mod daemon;
mod queries;

use super::{
    HotCue, HotState, PreflightStop, canonical_or_same, list_gears,
    recipe::{SourceStamp, hex_decode_32, hex_encode_32, meta_changed_at_or_after},
    source_stamp_from_meta,
    state::{GearRole, HotGear, words_without_jobs},
    validate_hot_state,
};
use crate::envplan::names;
use crate::pool::berth::inode_stamp;
use crate::rustcwrap::UnitJob;
use crate::seams::{BuildPlan, Ctx, RunCode};
use crate::toolfacts::cargo_layout::{canonical_clean, path_starts_with};
use classify::FileInterface;
use daemon::{CheckOutcome, RecordedWarning};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub(crate) const SHELF: &str = "__WHIZZLER_ANALYSIS_SHELF";
const BASELINE_FORMAT: u64 = 2;
const MAX_DIRTY_TARGETS: usize = 8;

pub(crate) fn eligible(ctx: &Ctx, plan: &BuildPlan) -> bool {
    !ctx.knobs.hotedit_off
        && plan.depot.is_some()
        && [
            "CARGO_BUILD_TARGET",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_BUILD_RUSTFLAGS",
            "RUSTC_WORKSPACE_WRAPPER",
            "CLIPPY_CONF_DIR",
            "CARGO_TERM_VERBOSE",
            "RUSTC_LOG",
        ]
        .iter()
        .all(|k| plan.env.present_value(k).is_none())
        && simple_command(&plan.cargo_words)
}

// The layout selector inserts one private --config immediately after the
// subcommand. Never take over commands requesting other output or effects.
fn simple_command(words: &[std::ffi::OsString]) -> bool {
    let [verb, config, layout, args @ ..] = words else {
        return false;
    };
    let Some(verb) = verb.to_str() else {
        return false;
    };
    if !matches!(verb, "check" | "c" | "clippy")
        || config != "--config"
        || !layout
            .to_str()
            .is_some_and(|v| v.starts_with("build.build-dir="))
    {
        return false;
    }
    let non_flag = |s: &std::ffi::OsString| s.to_str().is_some_and(|x| !x.is_empty() && !x.starts_with('-'));
    let mut args = args.iter();
    while let Some(w) = args.next() {
        match w.to_str() {
            Some(
                "--lib" | "--bins" | "--tests" | "--examples" | "--benches" | "--all-targets"
                | "--workspace" | "--all" | "--all-features" | "--no-default-features"
                | "--locked" | "--offline" | "--frozen",
            ) => {}
            Some(
                "-p" | "--package" | "--exclude" | "--bin" | "--test" | "--example" | "--bench"
                | "-F" | "--features" | "--manifest-path",
            ) if args.next().is_some_and(non_flag) => {}
            Some(w)
                if ["--package=", "--exclude=", "--bin=", "--test=", "--example=", "--bench=", "--features=", "--manifest-path="]
                    .iter()
                    .any(|p| w.strip_prefix(p).is_some_and(|v| !v.is_empty())) => {}
            Some("-j" | "--jobs")
                if args
                    .next()
                    .is_some_and(|s| s.to_str().is_some_and(positive)) => {}
            Some(w)
                if w.strip_prefix("-j")
                    .or_else(|| w.strip_prefix("--jobs="))
                    .is_some_and(positive) => {}
            Some("--") if verb == "clippy" => return clippy_lint_args(args),
            _ => return false,
        }
    }
    true
}

fn clippy_lint_args(mut args: std::slice::Iter<'_, std::ffi::OsString>) -> bool {
    let val = |s: &str| !s.is_empty() && !s.starts_with('-');
    while let Some(w) = args.next() {
        let Some(s) = w.to_str() else { return false };
        match s {
            "--no-deps" => {}
            "-W" | "-A" | "-D" | "-F" | "--warn" | "--allow" | "--deny" | "--forbid"
            | "--force-warn" | "--cap-lints" => {
                if !args.next().and_then(|v| v.to_str()).is_some_and(val) {
                    return false;
                }
            }
            _ if ["-W", "-A", "-D", "-F", "--warn=", "--allow=", "--deny=", "--forbid=", "--force-warn=", "--cap-lints="]
                .iter()
                .any(|p| s.strip_prefix(p).is_some_and(val)) => {}
            _ => return false,
        }
    }
    true
}

fn positive(s: &str) -> bool {
    s.parse::<usize>().is_ok_and(|n| n > 0)
}

fn metadata_path(job: &UnitJob<'_>) -> Option<PathBuf> {
    let line = job.line;
    let out = line.out_dir.as_ref()?;
    let shelf = Path::new(job.base_env.present_value(SHELF)?);
    let out_abs = if out.is_absolute() { out.clone() } else { job.cwd.join(out) };
    let emits_meta_only = line.emits.len() == 2
        && line.emits.iter().any(|e| e == "dep-info")
        && line.emits.iter().any(|e| e == "metadata");
    if !path_starts_with(&out_abs, shelf)
        || line.asks_only()
        || line.makes_macro_lib()
        || line.is_setup_script()
        || line.out_file.is_some()
        || !emits_meta_only
        || job.plugin_unit
        || !job.dress.os_flags.is_empty()
        || !path_starts_with(&job.cwd.join(line.input.as_ref()?), job.handoff.tree_top.as_deref()?)
    {
        return None;
    }
    Some(out_abs.join(format!("lib{}.rmeta", line.artifact_stem()?)))
}

pub(crate) fn prepare(job: &UnitJob<'_>, _flags: &mut Vec<String>) -> Option<PathBuf> {
    metadata_path(job)
}

fn tool_bin_name(stem: &str) -> String {
    format!("{stem}{}", std::env::consts::EXE_SUFFIX)
}

fn recipe_env(key: &str) -> bool {
    key.starts_with("CARGO_PKG_")
        || key.starts_with("CARGO_MANIFEST_")
        || key.starts_with("CARGO_BIN_EXE_")
        || matches!(
            key,
            "OUT_DIR"
                | "CARGO"
                | "CARGO_CRATE_NAME"
                | "CARGO_PRIMARY_PACKAGE"
                | "CARGO_BIN_NAME"
                | "CARGO_TARGET_TMPDIR"
                | "CLIPPY_ARGS"
                | "__CLIPPY_INTERNAL_ARGS"
                | "CLIPPY_CONF_DIR"
                | "DYLD_FALLBACK_LIBRARY_PATH"
                | "LD_LIBRARY_PATH"
                | "PATH"
        )
        || (cfg!(windows)
            && (key.eq_ignore_ascii_case("PATH")
                || key.eq_ignore_ascii_case("SystemRoot")))
}

pub(super) fn is_forbidden_recorded_env(key: &str) -> bool {
    key.starts_with(names::HANDOFF_FAMILY)
        || key.starts_with("WHIZZLER_")
        || matches!(
            key,
            "RUSTC_WRAPPER"
                | "RUSTC_WORKSPACE_WRAPPER"
                | "RUSTDOC_WRAPPER"
                | "CARGO_MAKEFLAGS"
                | "CARGO_ENCODED_RUSTFLAGS"
        )
}

fn keep_recorded_env(key: &str, val: &std::ffi::OsStr) -> bool {
    if is_forbidden_recorded_env(key) {
        return false;
    }
    recipe_env(key)
        || key.starts_with("CARGO_")
        || key.starts_with("DEP_")
        || std::env::var_os(key).as_deref() != Some(val)
}

pub(crate) fn record_unit(job: &UnitJob<'_>, flags: &[String], meta: &Path) {
    let target = if meta.is_file() {
        meta.to_path_buf()
    } else if let Some(alt) = job
        .line
        .artifact_stem()
        .and_then(|s| meta.parent().map(|p| p.join(format!("{s}.rmeta"))))
        && alt.is_file()
    {
        alt
    } else {
        return;
    };
    let env: serde_json::Map<_, _> = job
        .dress
        .env
        .as_pairs()
        .iter()
        .filter_map(|(k, v)| {
            let k_str = k.to_str()?;
            keep_recorded_env(k_str, v).then_some((k_str.to_owned(), Value::from(v.to_str()?)))
        })
        .collect();
    let externs: Vec<Value> = job
        .line
        .externs
        .iter()
        .filter_map(|(name, path)| {
            let p = path.as_deref()?;
            let abs = if p.is_absolute() { p.to_path_buf() } else { job.cwd.join(p) };
            Some(json!([name, abs.to_string_lossy(), inode_stamp(&abs)]))
        })
        .collect();
    let Ok((digest, _)) = whizzler_depot::digest_file(&target) else {
        return;
    };
    let record = json!({
        "meta": digest.as_str(),
        "cwd": job.cwd,
        "crate_name": job.krate,
        "args": job.line.words,
        "flags": flags,
        "tools": job.programs,
        "env": env,
        "extra": crate::rustcwrap::postunit::depinfo_additions(job),
        "externs": externs,
    });
    let _ = whizzler_depot::swap_in_owner_note(
        &target.with_extension("wz-analysis"),
        record.to_string().as_bytes(),
    );
}

pub(crate) struct Analysis {
    dir: PathBuf,
    cue: HotCue,
    pub(crate) can_verify: bool,
}

fn trace(ctx: &Ctx, why: &str) {
    if ctx.knobs.hotedit_explain {
        eprintln!("[wz note] analysis: {why}");
    }
}

impl Analysis {
    pub(crate) fn new(plan: &BuildPlan, shape: String) -> Self {
        Self {
            dir: plan.shelf.join(".wz-analysis").join(&shape),
            can_verify: true,
            cue: HotCue {
                shape: Some(shape),
                started: SystemTime::now(),
            },
        }
    }

    pub(crate) fn record(&self, ctx: &Ctx, plan: &BuildPlan) {
        if self.capture(ctx, plan).is_none() {
            let _ = fs::remove_file(self.dir.join("baseline.json"));
            trace(ctx, "not recorded");
        }
    }

    fn capture(&self, ctx: &Ctx, plan: &BuildPlan) -> Option<()> {
        let listing = list_gears(ctx, plan).or_else(|| {
            trace(ctx, "no cargo listing");
            None
        })?;
        let tree_top = Path::new(plan.env.present_value(names::TREE_TOP)?);
        let mut warnings = Vec::new();
        let mut artifact_keys = Vec::new();
        let mut build_script_envs: HashMap<String, Vec<(String, String)>> = HashMap::new();
        let mut seen_warn = HashSet::new();
        let mut success = false;
        for line in listing.split(|c| *c == b'\n').filter(|s| !s.is_empty()) {
            let v: Value = serde_json::from_slice(line).ok()?;
            match v["reason"].as_str()? {
                "compiler-message" if v["message"]["level"] == "warning" => {
                    let msg = &v["message"];
                    if is_warning_summary(msg) {
                        continue;
                    }
                    let unit_key = json_unit_key(&v)?;
                    let rendered = msg["rendered"].as_str()?.to_owned();
                    if seen_warn.insert((unit_key.clone(), rendered.clone())) {
                        warnings.push(RecordedWarning {
                            unit_key,
                            file: single_span_file(msg, tree_top),
                            rendered,
                        });
                    }
                }
                "compiler-artifact" if v["fresh"] == true && v["manifest_path"].is_string() => {
                    artifact_keys.push(json_unit_key(&v)?);
                }
                "build-script-executed" => {
                    if let Some(pkg_id) = v.get("package_id").and_then(Value::as_str) {
                        let entry = build_script_envs.entry(pkg_id.to_owned()).or_default();
                        if let Some(out_dir) = v.get("out_dir").and_then(Value::as_str) {
                            entry.push(("OUT_DIR".to_owned(), out_dir.to_owned()));
                        }
                        if let Some(envs) = v.get("env").and_then(Value::as_array) {
                            for pair in envs {
                                if let Some(arr) = pair.as_array()
                                    && arr.len() == 2
                                    && let (Some(k), Some(val)) = (arr[0].as_str(), arr[1].as_str())
                                    && !is_forbidden_recorded_env(k)
                                {
                                    entry.push((k.to_owned(), val.to_owned()));
                                }
                            }
                        }
                    }
                }
                "build-finished" => success = v["success"] == true,
                _ => return None,
            }
        }
        if !success {
            return None;
        }
        let listed = whizzler_depot::listed_units(&listing);
        if listed.len() != artifact_keys.len() {
            return None;
        }
        let (state, mut units, pkg_dirs) =
            self.capture_check_state(ctx, plan, &listing, &listed, &artifact_keys, &build_script_envs)?;
        if units.is_empty() || state.sources.is_empty() || !state.open_packages.is_empty() {
            return None;
        }
        let interfaces = capture_interfaces(&mut units, |idx| {
            let path = &state.sources[idx].0;
            if path.extension().is_none_or(|e| e != "rs") {
                return Ok(None);
            }
            let src = fs::read_to_string(path).map_err(|_| ())?;
            FileInterface::analyze(&src).map(Some).ok_or(())
        });
        let mut files = std::collections::BTreeMap::new();
        for file in [
            plan.rustc.clone(),
            plan.cargo.clone(),
            plan.rustc.with_file_name(tool_bin_name("clippy-driver")),
            plan.rustc.with_file_name(tool_bin_name("cargo-clippy")),
        ] {
            files.insert(file.clone(), inode_stamp(&file));
        }
        let tree = Path::new(plan.env.present_value(crate::envplan::names::TREE_TOP)?);
        for unit in whizzler_depot::listed_units(&listing) {
            for file in &unit.filenames {
                if !file.is_file() {
                    return None;
                }
                files.insert(file.clone(), inode_stamp(file));
            }
            if unit.local {
                let dep = unit.dep_info?;
                // gather_state_with excludes generated files under target.
                // An include! from OUT_DIR is still an input.
                for input in whizzler_depot::dep_info_inputs(&dep).ok()? {
                    let path = tree.join(input);
                    if path.starts_with(&plan.yard) {
                        if !path.is_file() {
                            return None;
                        }
                        files
                            .entry(path.clone())
                            .or_insert_with(|| inode_stamp(&path));
                    }
                }
                for file in &unit.filenames {
                    if file.extension().is_some_and(|ext| ext == "rmeta") {
                        let note = file.with_extension("wz-analysis");
                        files.insert(note.clone(), inode_stamp(&note));
                    }
                }
                files.insert(dep.clone(), inode_stamp(&dep));
                if plan.subcommand == "clippy" {
                    for dir in unit.package_dir.ancestors() {
                        for name in [".clippy.toml", "clippy.toml"] {
                            let path = dir.join(name);
                            files
                                .entry(path.clone())
                                .or_insert_with(|| inode_stamp(&path));
                        }
                    }
                }
            }
        }
        let watched_dirs = collect_watched_dirs(&pkg_dirs, tree);
        let baseline = AnalysisBaseline {
            state,
            units,
            interfaces,
            cargo_stamps: BTreeMap::new(),
            warnings,
            files,
            watched_dirs,
        };
        whizzler_depot::mint_owner_dirs(&self.dir).ok()?;
        baseline.write(&self.dir)?;
        trace(ctx, &format!("recorded {} units", baseline.units.len()));
        Some(())
    }

    fn capture_check_state(
        &self,
        ctx: &Ctx,
        plan: &BuildPlan,
        listing: &[u8],
        listed: &[whizzler_depot::ListedUnit],
        keys: &[String],
        build_script_envs: &HashMap<String, Vec<(String, String)>>,
    ) -> Option<(HotState, Vec<AnalysisUnit>, BTreeSet<PathBuf>)> {
        use whizzler_depot::UnitRole;
        let tree = Path::new(plan.env.present_value(names::TREE_TOP)?);
        let handed = plan.env.pairs();
        let frozen = whizzler_depot::frozen_roots(&handed);
        let yard = canonical_or_same(&plan.yard);
        let outside = |p: &Path| {
            if p.starts_with(&plan.yard) || p.starts_with(&yard) || frozen.iter().any(|f| p.starts_with(f)) {
                return true;
            }
            let c = canonical_or_same(p);
            c.starts_with(&plan.yard) || c.starts_with(&yard) || frozen.iter().any(|f| c.starts_with(f))
        };
        let (mut sources, mut index, mut gears, mut units) = (Vec::new(), HashMap::new(), Vec::new(), Vec::new());
        let (mut pkg_dirs, mut manifests) = (BTreeSet::new(), BTreeSet::new());
        for (unit, unit_key) in listed.iter().zip(keys.iter()) {
            if !unit.local {
                continue;
            }
            pkg_dirs.insert(unit.package_dir.clone());
            manifests.insert(unit.package_dir.join("Cargo.toml"));
            let rmeta = unit.filenames.iter().find(|p| p.extension().is_some_and(|e| e == "rmeta")).cloned();
            let (role, fixed) = match unit.role {
                UnitRole::Lib if rmeta.is_some() => (GearRole::Lib, false),
                UnitRole::Bin | UnitRole::Example | UnitRole::Harness if rmeta.is_some() => (GearRole::Bin, false),
                _ => (GearRole::Fixed, true),
            };
            let dep_info = unit.dep_info.as_deref()?;
            let mut inputs = Vec::new();
            for given in whizzler_depot::dep_info_inputs(dep_info).ok()? {
                let path = tree.join(&given);
                if outside(&path) {
                    continue;
                }
                let at = match index.get(&path) {
                    Some(&at) => at,
                    None => {
                        let meta = fs::metadata(&path).ok()?;
                        let modified = meta.modified().ok()?;
                        if meta_changed_at_or_after(&path, &meta, self.cue.started) {
                            return None;
                        }
                        let stamp = source_stamp_from_meta(&path, &meta, modified, None);
                        let at = sources.len();
                        sources.push((path.clone(), stamp));
                        index.insert(path, at);
                        at
                    }
                };
                inputs.push(at);
            }
            inputs.sort_unstable();
            inputs.dedup();
            let pkg_id = unit_key.split('|').next().unwrap_or("");
            let extra_env = build_script_envs.get(pkg_id).cloned().unwrap_or_default();
            gears.push(HotGear { role, name: unit.name.clone(), outputs: unit.filenames.clone(), inputs: inputs.clone() });
            units.push(AnalysisUnit { unit_key: unit_key.clone(), rmeta, fixed, inputs, extra_env });
        }
        let mut pinned = vec![tree.join("Cargo.lock"), tree.join("Cargo.toml"), ctx.cwd.join("Cargo.toml")];
        pinned.extend(manifests);
        for pkg in &pkg_dirs {
            pinned.push(pkg.join("build.rs"));
            for rel in ["src/lib.rs", "src/main.rs"] {
                let p = pkg.join(rel);
                if !p.exists() {
                    pinned.push(p);
                }
            }
        }
        let mut open_packages = Vec::new();
        let (watches, feeds) = whizzler_depot::ScriptWatch::collect_with_feeds(listing, tree, &plan.yard, &frozen).ok()?;
        for watch in watches {
            match watch.watched {
                Some(paths) => pinned.extend(paths),
                None if !outside(&watch.package_dir) => open_packages.push(watch.package_dir),
                None => {}
            }
        }
        if let Ok(feeds) = feeds {
            pinned.extend(feeds);
        }
        pinned.sort();
        pinned.dedup();
        let env_seen = whizzler_depot::build_env_names(&plan.shelf)
            .ok()?
            .into_iter()
            .map(|n| {
                let v = plan.env.text(&n).map(str::to_string);
                (n, v)
            })
            .collect();
        let state = HotState {
            shape: self.cue.shape.clone()?,
            cwd: ctx.cwd.clone(),
            cargo_words: words_without_jobs(&plan.cargo_words),
            sources,
            pinned: pinned.into_iter().map(|p| { let s = SourceStamp::of(&p); (p, s) }).collect(),
            gears,
            open_packages,
            open_scripts: Vec::new(),
            env_seen,
            test_harnesses: Vec::new(),
            has_doctests: false,
        };
        Some((state, units, pkg_dirs))
    }

    pub fn try_fast(&self, ctx: &Ctx, plan: &BuildPlan) -> Option<RunCode> {
        self.try_fast_inner(ctx, plan, true)
    }

    #[allow(dead_code)]
    pub fn hit(&self, ctx: &Ctx, plan: &BuildPlan) -> bool {
        self.try_fast_inner(ctx, plan, false) == Some(RunCode::OK)
    }

    fn try_fast_inner(&self, ctx: &Ctx, plan: &BuildPlan, allow_fast_fail: bool) -> Option<RunCode> {
        let path = self.dir.join("baseline.json");
        let Some(mut baseline) = fs::read(&path).ok().and_then(|b| AnalysisBaseline::parse(&b)) else {
            if let Some(old) = HotState::read(&self.dir) {
                super::invalidate_spoofed_fingerprints_with(&plan.shelf, &self.dir, Some(&old));
                let _ = fs::remove_file(super::state::hot_state_file(&self.dir));
            }
            let _ = fs::remove_file(&path);
            return None;
        };
        match self.evaluate(ctx, plan, &mut baseline, allow_fast_fail) {
            FastOutcome::Done(code) => Some(code),
            FastOutcome::Fallback(reason) => {
                if !reason.is_empty() {
                    trace(ctx, &reason);
                }
                self.invalidate_baseline(plan, &baseline);
                None
            }
        }
    }

    fn invalidate_baseline(&self, plan: &BuildPlan, baseline: &AnalysisBaseline) {
        super::invalidate_spoofed_fingerprints_with(&plan.shelf, &self.dir, Some(&baseline.state));
        if !baseline.cargo_stamps.is_empty() {
            let mut cargo_state = baseline.state.clone();
            for (&idx, &stamp) in &baseline.cargo_stamps {
                if let Some(slot) = cargo_state.sources.get_mut(idx) {
                    slot.1 = Some(stamp);
                }
            }
            super::invalidate_spoofed_fingerprints_with(&plan.shelf, &self.dir, Some(&cargo_state));
        }
        let _ = fs::remove_file(self.dir.join("baseline.json"));
    }

    fn evaluate(&self, ctx: &Ctx, plan: &BuildPlan, baseline: &mut AnalysisBaseline, allow_fast_fail: bool) -> FastOutcome {
        if !files_intact(&baseline.files) {
            return FastOutcome::Fallback("outputs changed".into());
        }
        if !watched_dirs_intact(&baseline.watched_dirs) {
            return FastOutcome::Fallback("watched target directory changed".into());
        }
        let changed = match validate_hot_state(ctx, plan, &self.cue, &self.dir, &baseline.state) {
            Ok((changed, _)) => changed,
            Err(PreflightStop::Unchanged) => Vec::new(),
            Err(PreflightStop::Holdback(reason)) => {
                super::explain(ctx, &reason);
                return FastOutcome::Fallback(String::new());
            }
        };
        if changed.is_empty() {
            replay_rendered(baseline.warnings.iter().map(|w| w.rendered.as_str()));
            trace(ctx, &format!("verified unchanged, {} local units", baseline.units.len()));
            return FastOutcome::Done(RunCode::OK);
        }
        let Some(tree_top) = plan.env.present_value(names::TREE_TOP).map(PathBuf::from) else {
            return FastOutcome::Fallback("missing tree top".into());
        };
        let mut dirty_units: BTreeMap<usize, Vec<PathBuf>> = BTreeMap::new();
        for &idx in &changed {
            let path = &baseline.state.sources[idx].0;
            let Some(iface) = baseline.interfaces.get(&idx) else {
                return FastOutcome::Fallback("no interface baseline for edited file".into());
            };
            if !classify::is_body_only_edit(path, iface) {
                return FastOutcome::Fallback("non-body edit requires full cargo".into());
            }
            let mut owned = false;
            for (u_idx, unit) in baseline.units.iter().enumerate() {
                if unit.inputs.contains(&idx) {
                    let has_include = unit.inputs.iter().any(|i| {
                        baseline.state.sources[*i]
                            .0
                            .extension()
                            .is_some_and(|e| e == "rs")
                            && baseline.interfaces.get(i).is_none_or(|f| f.has_include_code)
                    });
                    if unit.fixed || unit.rmeta.is_none() || has_include {
                        return FastOutcome::Fallback("edited file belongs to proc-macro, include!, or fixed unit".into());
                    }
                    dirty_units.entry(u_idx).or_default().push(path.clone());
                    owned = true;
                }
            }
            if !owned {
                return FastOutcome::Fallback("edited file untracked by any unit".into());
            }
        }
        if dirty_units.len() > MAX_DIRTY_TARGETS {
            return FastOutcome::Fallback("too many dirty targets".into());
        }
        let dirty_keys: BTreeSet<String> = dirty_units.keys().map(|&u| baseline.units[u].unit_key.clone()).collect();
        if baseline.units.iter().enumerate().any(|(i, u)| {
            !dirty_units.contains_key(&i)
                && dirty_keys.contains(&u.unit_key)
                && baseline.warnings.iter().any(|w| w.unit_key == u.unit_key)
        }) {
            return FastOutcome::Fallback("shared target warning requires full cargo".into());
        }
        if plan.subcommand != "clippy"
            && baseline
                .warnings
                .iter()
                .any(|w| dirty_keys.contains(&w.unit_key) && w.file.is_none())
        {
            return FastOutcome::Fallback("ambiguous multi-span baseline warning requires full cargo".into());
        }
        let mut pre_stamps = Vec::with_capacity(changed.len());
        for &idx in &changed {
            let Some(stamp) = SourceStamp::of(&baseline.state.sources[idx].0) else {
                return FastOutcome::Fallback("edited source vanished".into());
            };
            pre_stamps.push((idx, stamp));
        }
        let (mut fresh_warnings, mut failed_code, mut failed_rendered) = (Vec::new(), None, Vec::new());
        let (mut total_ms, mut seed_trace) = (0.0f64, false);
        for (&u_idx, files) in &dirty_units {
            let unit = &baseline.units[u_idx];
            let Some(rmeta) = unit.rmeta.as_deref() else {
                return FastOutcome::Fallback("missing unit rmeta".into());
            };
            let outcome = if plan.subcommand == "clippy" {
                clippy::run_dirty_clippy(plan, &self.dir, rmeta, &unit.unit_key, &unit.extra_env, &tree_top, &mut seed_trace)
            } else {
                daemon::run_targeted_check(ctx, plan, rmeta, &unit.unit_key, &unit.extra_env, files, &tree_top)
            };
            match outcome {
                CheckOutcome::Passed { warnings, compile_ms } => {
                    fresh_warnings.extend(warnings);
                    total_ms += compile_ms;
                }
                CheckOutcome::Failed { exit_code, rendered, compile_ms } => {
                    let code = exit_code.max(1);
                    failed_code = Some(failed_code.map_or(code, |c: i32| c.max(code)));
                    failed_rendered.extend(rendered);
                    total_ms += compile_ms;
                }
                CheckOutcome::Fallback(why) => return FastOutcome::Fallback(why),
            }
        }
        if let Some(code) = failed_code {
            if !allow_fast_fail {
                return FastOutcome::Fallback("fast-fail disabled".into());
            }
            replay_rendered(failed_rendered.iter().map(String::as_str));
            trace(ctx, &format!("caught error in {} dirty target(s) ({total_ms:.1} ms)", dirty_units.len()));
            return FastOutcome::Done(RunCode(code));
        }
        let stable = pre_stamps.iter().all(|(idx, s)| s.matches(&baseline.state.sources[*idx].0))
            && files_intact(&baseline.files)
            && watched_dirs_intact(&baseline.watched_dirs)
            && matches!(validate_hot_state(ctx, plan, &self.cue, &self.dir, &baseline.state), Ok((again, _)) if again == changed);
        if !stable {
            return FastOutcome::Fallback("workspace changed during verification".into());
        }
        for (idx, stamp) in pre_stamps {
            if let Some(orig) = baseline.state.sources[idx].1 {
                baseline.cargo_stamps.entry(idx).or_insert(orig);
            }
            baseline.state.sources[idx].1 = Some(stamp);
        }
        if plan.subcommand == "clippy" {
            baseline.warnings.retain(|w| !dirty_keys.contains(&w.unit_key));
        } else {
            let edited_canon: BTreeSet<PathBuf> = changed
                .iter()
                .map(|&idx| canonical_clean(&baseline.state.sources[idx].0))
                .collect();
            baseline.warnings.retain(|w| {
                if !dirty_keys.contains(&w.unit_key) {
                    return true;
                }
                w.file.as_deref().is_some_and(|f| {
                    let p = Path::new(f);
                    let abs = if p.is_absolute() { p.to_path_buf() } else { tree_top.join(p) };
                    !edited_canon.contains(&canonical_clean(&abs))
                })
            });
        }
        baseline.warnings.extend(fresh_warnings);
        if baseline.write(&self.dir).is_none() {
            return FastOutcome::Fallback("failed to persist analysis baseline".into());
        }
        replay_rendered(baseline.warnings.iter().map(|w| w.rendered.as_str()));
        if seed_trace {
            trace(ctx, "seeded private compiler queries");
        }
        let target_names: Vec<&str> = dirty_units
            .keys()
            .filter_map(|&u| baseline.units[u].unit_key.split('/').next_back())
            .collect();
        if target_names.len() == 1 {
            trace(ctx, &format!("verified {}, comparing compiler reference ({total_ms:.1} ms)", target_names[0]));
        } else {
            trace(ctx, &format!("verified {} dirty target(s) ({total_ms:.1} ms)", dirty_units.len()));
        }
        FastOutcome::Done(RunCode::OK)
    }
}

enum FastOutcome {
    Done(RunCode),
    Fallback(String),
}

struct AnalysisUnit {
    unit_key: String,
    rmeta: Option<PathBuf>,
    fixed: bool,
    inputs: Vec<usize>,
    extra_env: Vec<(String, String)>,
}

// A single unclassifiable Rust input already disqualifies the whole unit in
// evaluate(). Stop parsing its remaining inputs, but still track every source
// stamp and let other units sharing those files make their own decision.
fn capture_interfaces(
    units: &mut [AnalysisUnit],
    mut classify: impl FnMut(usize) -> Result<Option<FileInterface>, ()>,
) -> BTreeMap<usize, FileInterface> {
    let mut interfaces = BTreeMap::new();
    let mut blocked = BTreeSet::new();
    for unit in units {
        if unit.fixed || unit.rmeta.is_none() {
            continue;
        }
        for &idx in &unit.inputs {
            if blocked.contains(&idx) {
                unit.fixed = true;
                break;
            }
            if let std::collections::btree_map::Entry::Vacant(slot) = interfaces.entry(idx) {
                match classify(idx) {
                    Ok(None) => continue,
                    Ok(Some(iface)) if !iface.has_include_code => {
                        slot.insert(iface);
                    }
                    _ => {
                        blocked.insert(idx);
                        unit.fixed = true;
                        break;
                    }
                }
            }
        }
    }
    interfaces
}

struct AnalysisBaseline {
    state: HotState,
    units: Vec<AnalysisUnit>,
    interfaces: BTreeMap<usize, FileInterface>,
    cargo_stamps: BTreeMap<usize, SourceStamp>,
    warnings: Vec<RecordedWarning>,
    files: BTreeMap<PathBuf, String>,
    watched_dirs: BTreeMap<String, String>,
}

impl AnalysisBaseline {
    fn write(&self, dir: &Path) -> Option<()> {
        let files: serde_json::Map<_, _> = self.files.iter().map(|(p, s)| (p.to_string_lossy().into_owned(), Value::from(s.as_str()))).collect();
        let interfaces: serde_json::Map<_, _> = self
            .interfaces
            .iter()
            .map(|(i, f)| (i.to_string(), json!([hex_encode_32(f.fingerprint), f.has_include_code, f.has_include_data])))
            .collect();
        let cargo_stamps: serde_json::Map<_, _> = self
            .cargo_stamps
            .iter()
            .map(|(i, s)| (i.to_string(), json!([s.len, s.mod_ns.to_string(), s.dev, s.ino, s.ctime_ns.to_string(), s.content_hash.map(hex_encode_32)])))
            .collect();
        let snapshot = json!({
            "version": BASELINE_FORMAT,
            "state": self.state.render(),
            "units": self.units.iter().map(|u| json!({"unit_key": u.unit_key, "rmeta": u.rmeta.as_ref().map(|p| p.to_string_lossy().into_owned()), "fixed": u.fixed, "inputs": u.inputs, "extra_env": u.extra_env})).collect::<Vec<_>>(),
            "interfaces": interfaces,
            "cargo_stamps": cargo_stamps,
            "warnings": self.warnings.iter().map(|w| json!({"unit_key": w.unit_key, "file": w.file.as_ref().map(|p| p.to_string_lossy().into_owned()), "rendered": w.rendered})).collect::<Vec<_>>(),
            "files": files,
            "watched_dirs": self.watched_dirs,
        });
        whizzler_depot::swap_in_owner_note(&dir.join("baseline.json"), snapshot.to_string().as_bytes()).ok()
    }

    fn parse(bytes: &[u8]) -> Option<Self> {
        let v: Value = serde_json::from_slice(bytes).ok()?;
        (v.get("version")?.as_u64()? == BASELINE_FORMAT).then_some(())?;
        let state = v.get("state")?.as_str().and_then(HotState::parse)?;
        let units = v.get("units")?.as_array()?.iter().map(|u| {
            let inputs: Vec<usize> = u.get("inputs")?.as_array()?.iter().map(|i| i.as_u64().map(|n| n as usize)).collect::<Option<_>>()?;
            inputs.iter().all(|i| *i < state.sources.len()).then_some(())?;
            let extra_env: Vec<(String, String)> = match u.get("extra_env") {
                Some(arr) => serde_json::from_value(arr.clone()).ok()?,
                None => Vec::new(),
            };
            Some(AnalysisUnit {
                unit_key: u.get("unit_key")?.as_str()?.to_owned(),
                rmeta: match u.get("rmeta") { Some(Value::String(s)) => Some(PathBuf::from(s)), Some(Value::Null) | None => None, _ => return None },
                fixed: u.get("fixed")?.as_bool()?,
                inputs,
                extra_env,
            })
        }).collect::<Option<Vec<_>>>()?;
        let mut interfaces = BTreeMap::new();
        for (k, val) in v.get("interfaces")?.as_object()? {
            let idx = k.parse::<usize>().ok().filter(|i| *i < state.sources.len())?;
            let arr = val.as_array()?;
            interfaces.insert(idx, FileInterface {
                fingerprint: hex_decode_32(arr.first()?.as_str()?)?,
                has_include_code: arr.get(1)?.as_bool()?,
                has_include_data: arr.get(2)?.as_bool()?,
            });
        }
        let mut cargo_stamps = BTreeMap::new();
        if let Some(obj) = v.get("cargo_stamps").and_then(Value::as_object) {
            for (k, val) in obj {
                let idx = k.parse::<usize>().ok().filter(|i| *i < state.sources.len())?;
                let arr = val.as_array()?;
                let content_hash = match arr.get(5) { Some(Value::String(h)) => Some(hex_decode_32(h)?), Some(Value::Null) | None => None, _ => return None };
                cargo_stamps.insert(idx, SourceStamp {
                    len: arr.first()?.as_u64()?,
                    mod_ns: arr.get(1)?.as_str()?.parse().ok()?,
                    dev: arr.get(2)?.as_u64()?,
                    ino: arr.get(3)?.as_u64()?,
                    ctime_ns: arr.get(4)?.as_str()?.parse().ok()?,
                    content_hash,
                });
            }
        }
        let warnings = v.get("warnings")?.as_array()?.iter().map(|w| {
            Some(RecordedWarning {
                unit_key: w.get("unit_key")?.as_str()?.to_owned(),
                file: match w.get("file") { Some(Value::String(s)) => Some(PathBuf::from(s)), Some(Value::Null) | None => None, _ => return None },
                rendered: w.get("rendered")?.as_str()?.to_owned(),
            })
        }).collect::<Option<Vec<_>>>()?;
        let files = v.get("files")?.as_object()?.iter().map(|(k, val)| Some((PathBuf::from(k), val.as_str()?.to_owned()))).collect::<Option<_>>()?;
        let watched_dirs = v.get("watched_dirs")?.as_object()?.iter().map(|(k, val)| Some((k.clone(), val.as_str()?.to_owned()))).collect::<Option<_>>()?;
        Some(Self { state, units, interfaces, cargo_stamps, warnings, files, watched_dirs })
    }
}

fn files_intact(files: &BTreeMap<PathBuf, String>) -> bool {
    files.iter().all(|(file, stamp)| inode_stamp(file) == *stamp)
}

fn target_dir_fingerprint(dir: &Path) -> String {
    if !dir.is_dir() {
        return "missing".into();
    }
    let Ok(rd) = fs::read_dir(dir) else { return "err".into() };
    let mut entries: Vec<(Vec<u8>, bool, bool)> = rd
        .flatten()
        .map(|e| {
            let is_dir = e.file_type().is_ok_and(|t| t.is_dir());
            let has_main = is_dir && e.path().join("main.rs").is_file();
            (e.file_name().as_encoded_bytes().to_vec(), is_dir, has_main)
        })
        .collect();
    entries.sort();
    let mut h = blake3::Hasher::new();
    h.update(b"wz-tdir/1");
    for (name, is_dir, has_main) in entries {
        h.update(&(name.len() as u64).to_le_bytes());
        h.update(&name);
        h.update(&[u8::from(is_dir), u8::from(has_main)]);
    }
    h.finalize().to_hex().to_string()
}

fn member_dir_fingerprint(dir: &Path) -> String {
    if !dir.is_dir() {
        return "missing".into();
    }
    let Ok(rd) = fs::read_dir(dir) else { return "err".into() };
    let mut members: Vec<Vec<u8>> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()) && e.path().join("Cargo.toml").is_file())
        .map(|e| e.file_name().as_encoded_bytes().to_vec())
        .collect();
    members.sort();
    let mut h = blake3::Hasher::new();
    h.update(b"wz-mdir/1");
    for name in members {
        h.update(&(name.len() as u64).to_le_bytes());
        h.update(&name);
    }
    h.finalize().to_hex().to_string()
}

fn collect_watched_dirs(pkg_dirs: &BTreeSet<PathBuf>, tree: &Path) -> BTreeMap<String, String> {
    let mut watched = BTreeMap::new();
    for pkg in pkg_dirs {
        for sub in ["src/bin", "tests", "examples", "benches"] {
            let d = pkg.join(sub);
            watched.insert(format!("target:{}", d.to_string_lossy()), target_dir_fingerprint(&d));
        }
        if let Some(parent) = pkg.parent()
            && path_starts_with(parent, tree)
        {
            watched.insert(format!("members:{}", parent.to_string_lossy()), member_dir_fingerprint(parent));
        }
    }
    watched
}

fn watched_dirs_intact(watched: &BTreeMap<String, String>) -> bool {
    watched.iter().all(|(k, expected)| {
        let actual = if let Some(d) = k.strip_prefix("target:") {
            target_dir_fingerprint(Path::new(d))
        } else if let Some(d) = k.strip_prefix("members:") {
            member_dir_fingerprint(Path::new(d))
        } else {
            return false;
        };
        actual == *expected
    })
}

fn json_unit_key(v: &Value) -> Option<String> {
    let pkg = v.get("package_id")?.as_str()?;
    let target = v.get("target")?;
    let name = target.get("name")?.as_str()?;
    let mut kinds: Vec<&str> = target.get("kind")?.as_array()?.iter().filter_map(Value::as_str).collect();
    kinds.sort_unstable();
    Some(format!("{pkg}|{name}|{}", kinds.join(",")))
}

fn is_warning_summary(msg: &Value) -> bool {
    let text = msg.get("message").and_then(Value::as_str).unwrap_or("");
    msg.get("spans").and_then(Value::as_array).is_none_or(Vec::is_empty)
        && msg.get("code").is_none_or(Value::is_null)
        && (text.ends_with("warning emitted") || text.ends_with("warnings emitted"))
}

fn single_span_file(msg: &Value, tree: &Path) -> Option<PathBuf> {
    let spans = msg.get("spans")?.as_array()?;
    if spans.is_empty() {
        return None;
    }
    let mut resolved: Option<PathBuf> = None;
    for span in spans {
        let path = canonical_clean(&tree.join(span.get("file_name")?.as_str()?));
        match &resolved {
            None => resolved = Some(path),
            Some(prev) if *prev == path => {}
            Some(_) => return None,
        }
    }
    resolved
}

fn replay_rendered<'a>(msgs: impl IntoIterator<Item = &'a str>) {
    let mut seen = HashSet::new();
    for msg in msgs {
        if seen.insert(msg) {
            eprint!("{msg}");
        }
    }
}

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::{eligible, recipe_env, simple_command, tool_bin_name};
    use crate::envplan::child::ConductorEnv;
    use crate::envplan::knobs::Knobs;
    use crate::seams::{BuildPlan, Ctx};
    use crate::voice::Voice;
    use std::path::PathBuf;

    #[test]
    fn capture_interfaces_stops_parsing_blocked_unit_but_keeps_other_units() {
        use super::{AnalysisUnit, FileInterface, capture_interfaces};
        let tait = "type Alias = impl Copy;";
        let unit = |inputs| AnalysisUnit {
            unit_key: String::new(),
            fixed: false,
            rmeta: Some(PathBuf::from("unit.rmeta")),
            inputs,
            extra_env: vec![],
        };
        let mut units = [unit(vec![0, 1, 2]), unit(vec![1, 3]), unit(vec![0, 2])];
        let mut visited = Vec::new();
        let map = capture_interfaces(&mut units, |idx| {
            visited.push(idx);
            let text = if idx == 1 { tait } else { "pub fn f() {}" };
            FileInterface::analyze(text).map(Some).ok_or(())
        });
        assert_eq!(visited, [0, 1, 2]);
        assert!(units[0].fixed && units[1].fixed && !units[2].fixed);
        assert_eq!(map.len(), 2);
    }

    #[test]
    fn only_plain_library_analysis_has_replayable_output() {
        let eligible_cmd =
            |v: &str| simple_command(&v.split_whitespace().map(Into::into).collect::<Vec<_>>());
        let base = "clippy --config build.build-dir=private --locked -p package --lib";
        assert!(eligible_cmd(base));
        for ok in [
            "check --config build.build-dir=private",
            "check --config build.build-dir=private --workspace --all-targets",
            "check --config build.build-dir=private --bin app --tests --examples",
            "check --config build.build-dir=private --test smoke --bins",
            "clippy --config build.build-dir=private --workspace -- -D warnings -W clippy::pedantic",
            &format!("{base} -j 10 -- --cap-lints=warn -Dwarnings --no-deps"),
        ] {
            assert!(eligible_cmd(ok), "{ok}");
        }
        for arg in [
            "-v",
            "--fix",
            "--quiet",
            "--timings",
            "--release",
            "--message-format=json",
            "-- --emit=mir",
            "-j 0",
        ] {
            assert!(!eligible_cmd(&format!("{base} {arg}")), "{arg}");
        }
        assert!(!eligible_cmd("check --config build.build-dir=private -- -Dwarnings"));
    }

    #[test]
    fn analysis_is_eligible_cross_platform_and_preserves_loader_env() {
        let make_ctx = |knobs: Knobs| Ctx {
            voice: Voice::for_stderr(),
            knobs,
            home: PathBuf::from("/home"),
            cwd: PathBuf::from("/ws"),
            self_exe: PathBuf::from("/bin/whizzler"),
            toolchain_arg: None,
        };
        let make_plan = || BuildPlan {
            ctx_cwd: PathBuf::from("/ws"),
            cargo: PathBuf::from("cargo"),
            rustc: PathBuf::from("rustc"),
            toolchain: "nightly".into(),
            compiler_banner: String::new(),
            host: "x86_64-pc-windows-msvc".into(),
            targets: vec![],
            profile: "dev".into(),
            yard: PathBuf::from("/ws/target"),
            shelf: PathBuf::from("/ws/target/.whizzler-check/debug"),
            yard_is_scratch: false,
            setup_print: "cfg".into(),
            engine_id: "whizzler-v2:1".into(),
            plugin: Some(PathBuf::from("plugin")),
            nightly_ok: true,
            cargo_words: vec![
                "check".into(),
                "--config".into(),
                "build.build-dir=\"private\"".into(),
                "--lib".into(),
            ],
            subcommand: "check".into(),
            env: ConductorEnv::default(),
            depot: Some(whizzler_depot::Depot::at(PathBuf::from("/depot"))),
        };
        let ok_ctx = make_ctx(Knobs::default());
        let off_ctx = make_ctx(Knobs { hotedit_off: true, ..Knobs::default() });
        let plan = make_plan();
        assert!(eligible(&ok_ctx, &plan), "speculative check/clippy must be eligible on Windows and Unix");
        assert!(!eligible(&off_ctx, &plan));

        let mut no_depot = make_plan();
        no_depot.depot = None;
        assert!(!eligible(&ok_ctx, &no_depot));

        let mut custom_flags = make_plan();
        custom_flags.env.set("RUSTFLAGS", "-Cdebuginfo=0");
        assert!(!eligible(&ok_ctx, &custom_flags));

        assert!(recipe_env("PATH"));
        if cfg!(windows) {
            assert!(recipe_env("Path"));
            assert!(recipe_env("SystemRoot"));
            assert!(recipe_env("SYSTEMROOT"));
            assert_eq!(tool_bin_name("clippy-driver"), "clippy-driver.exe");
            assert_eq!(tool_bin_name("cargo-clippy"), "cargo-clippy.exe");
        } else {
            assert_eq!(tool_bin_name("clippy-driver"), "clippy-driver");
            assert_eq!(tool_bin_name("cargo-clippy"), "cargo-clippy");
        }
    }
}
