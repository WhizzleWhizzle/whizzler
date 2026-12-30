//! Default-on call-graph-scoped `whizzler test` orchestration (TS-1909 Phase 2b-2).
//!
//! Composes directly with `test_fast`'s zero-Cargo harness execution after a warm
//! `HotOutcome::Patched` / `unchanged_clean` hit: loads `<exe>.whizzler-testgraph` +
//! `test-failures.json`, selects only affected tests (plus `always_run` and prior
//! failures), runs `libtest` with `--exact <tests...>`, and persists pass/fail deltas.

pub mod failures;
pub mod graph;
pub mod runner;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use wz_runtime::conductor::driver_contract::DELTA_DIR_NAME;
use wz_runtime::conductor::env_registry::default_on_flag_is_on;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::frontdesk::config_layers::ConfigLayers;
use crate::hotedit::recipe::{Recipe, SourceStamp};
use crate::hotedit::state::{GearRole, HotHarness, HotState};
use crate::seams::{BuildPlan, RunCode};
use crate::splice::image::pending_delta;
use crate::toolfacts::cargo_layout::canonical_clean;

use failures::{FailureStore, TestRootsStore};
use graph::{FallbackReason, SelectionInput, TestGraph, TestSelection, select_tests};
use runner::{TestExecSpec, is_valued_cargo_test_flag, parse_test_args, run_test_binary};

pub const SCOPED_TESTS_ENV: &str = "WHIZZLER_SCOPED_TESTS";

pub fn scoped_tests_enabled(env: &ConductorEnv, all_tests_flag: bool) -> bool {
    !all_tests_flag && default_on_flag_is_on(env.get(SCOPED_TESTS_ENV))
}

pub fn is_plain_test_command(subcommand: &str, cargo_words: &[OsString]) -> bool {
    if !matches!(subcommand, "test" | "t") {
        return false;
    }
    let split = cargo_words
        .iter()
        .position(|w| w == "--")
        .unwrap_or(cargo_words.len());
    !cargo_words[..split]
        .iter()
        .any(|w| matches!(w.to_str(), Some("--no-run" | "--doc")))
}

pub fn normalize_test_build_words(cargo_words: &[OsString]) -> Vec<OsString> {
    let mut out = vec![OsString::from("test"), OsString::from("--no-run")];
    let start = usize::from(
        cargo_words
            .first()
            .is_some_and(|w| matches!(w.to_str(), Some("test" | "t"))),
    );
    let split = cargo_words
        .iter()
        .position(|w| w == "--")
        .unwrap_or(cargo_words.len());
    let mut i = start;
    while i < split {
        let Some(s) = cargo_words[i].to_str() else {
            i += 1;
            continue;
        };
        if matches!(s, "-j" | "--jobs") {
            i += 2;
            continue;
        }
        if (s.starts_with("-j") && s.len() > 2 && !s.starts_with("-j-"))
            || s.starts_with("--jobs=")
            || matches!(s, "--no-run" | "--no-fail-fast")
        {
            i += 1;
            continue;
        }
        if is_valued_cargo_test_flag(s) {
            out.push(cargo_words[i].clone());
            if let Some(v) = cargo_words.get(i + 1)
                && i + 1 < split
            {
                out.push(v.clone());
            }
            i += 2;
            continue;
        }
        if s.starts_with('-') {
            out.push(cargo_words[i].clone());
        }
        i += 1;
    }
    out
}

/// Snapshot of which source files changed before `attempt_and_capture_fast` advances
/// `hot-state-test.json`'s stamps, along with the test-scope-owned `TestRootsStore`
/// (isolated from shared `.whizzler-delta.roots` sidecars overwritten by `whizzler build`).
#[derive(Clone, Debug)]
pub struct PrePatchChanges {
    pub changed_indices: Vec<usize>,
    pub changed_files: Vec<PathBuf>,
    pub all_stamps: BTreeMap<PathBuf, Option<SourceStamp>>,
    pub known_files: BTreeSet<PathBuf>,
    pub tested_roots: TestRootsStore,
}

impl PrePatchChanges {
    pub fn capture(state: &HotState, delta_dir: &Path) -> Self {
        let changed_indices = state.changed_sources_in(delta_dir);
        let changed_files = changed_indices
            .iter()
            .map(|&i| state.sources[i].0.clone())
            .collect();
        let known_files = state.sources.iter().map(|(p, _)| p.clone()).collect();
        let (all_stamps, tested_roots) = if changed_indices.is_empty() {
            (BTreeMap::new(), TestRootsStore::default())
        } else {
            let stamps = state
                .sources
                .iter()
                .map(|(p, s)| (canonical_clean(p), *s))
                .collect();
            (stamps, TestRootsStore::load(delta_dir))
        };
        Self {
            changed_indices,
            changed_files,
            all_stamps,
            known_files,
            tested_roots,
        }
    }
}

/// Returns `true` when `cargo_words` restricts test execution to a subset of targets
/// or packages (`-p`, `--package`, `--lib`, `--bin`, `--test`, `--example`, `--bench`,
/// `--exclude`), so passing that subset must NOT clear shelf-wide `global_unknown_failure`.
pub fn is_subset_target_or_package_invocation(cargo_words: &[OsString]) -> bool {
    let split = cargo_words
        .iter()
        .position(|w| w == "--")
        .unwrap_or(cargo_words.len());
    cargo_words[..split].iter().any(|w| {
        w.to_str().is_some_and(|s| {
            matches!(
                s,
                "-p" | "--package"
                    | "--exclude"
                    | "--lib"
                    | "--bin"
                    | "--bins"
                    | "--test"
                    | "--tests"
                    | "--example"
                    | "--examples"
                    | "--bench"
                    | "--benches"
                    | "--manifest-path"
            ) || (s.starts_with("-p") && s.len() > 2)
                || s.starts_with("--package=")
                || s.starts_with("--exclude=")
                || s.starts_with("--bin=")
                || s.starts_with("--test=")
                || s.starts_with("--example=")
                || s.starts_with("--bench=")
                || s.starts_with("--manifest-path=")
        })
    })
}

fn auto_discovers_tests(words: &[OsString]) -> bool {
    let head = &words[..words.iter().position(|w| w == "--").unwrap_or(words.len())];
    head.iter()
        .any(|w| matches!(w.to_str(), Some("--tests" | "--all-targets")))
        || !head.iter().any(|w| {
            w.to_str().is_some_and(|s| {
                matches!(
                    s,
                    "--lib" | "--bin" | "--bins" | "--example" | "--examples" | "--test" | "--bench" | "--benches"
                ) || s.starts_with("--bin=")
                    || s.starts_with("--example=")
                    || s.starts_with("--test=")
                    || s.starts_with("--bench=")
            })
        })
}

fn has_new_int_test(recipes: &[Recipe], known: &BTreeSet<PathBuf>) -> bool {
    let norm: BTreeSet<PathBuf> = known.iter().map(|p| canonical_clean(p)).collect();
    let mut seen = BTreeSet::new();
    for r in recipes {
        let Some(pkg) = &r.pkg_home else { continue };
        let dir = pkg.join("tests");
        if !seen.insert(dir.clone()) || !dir.is_dir() {
            continue;
        }
        let Ok(es) = std::fs::read_dir(&dir) else {
            return true;
        };
        for e in es.flatten() {
            let p = e.path();
            if p.is_file()
                && p.extension().is_some_and(|x| x == "rs")
                && !norm.contains(&canonical_clean(&p))
            {
                return true;
            }
            if p.is_dir()
                && p.join("main.rs").is_file()
                && !norm.contains(&canonical_clean(&p.join("main.rs")))
            {
                return true;
            }
        }
    }
    false
}

/// Records an unknown test failure after a cold Cargo `whizzler test` exits 101,
/// ensuring the next warm scoped run fails closed to the full suite.
pub fn note_cargo_test_failure(shelf: &Path) {
    let delta_dir = shelf.join(DELTA_DIR_NAME);
    let mut fstore = FailureStore::load(&delta_dir);
    let bins: Vec<PathBuf> = HotState::read_for(&delta_dir, true)
        .map(|s| s.test_harnesses.into_iter().map(|h| h.exe).collect())
        .unwrap_or_default();
    fstore.mark_unknown_failures(&bins);
    let _ = fstore.save(&delta_dir);
}

fn kind_rank(kind: &str) -> u8 {
    match kind {
        "lib" => 0,
        "bin" => 1,
        "test" => 2,
        "example" => 3,
        "bench" => 4,
        _ => 5,
    }
}

/// Executes recorded/patched test harnesses on a warm `HotOutcome::Patched` or
/// `unchanged_clean` hit, applying compiler-`tcx` call-graph scoping by default
/// (unless `--all-tests`, `WHIZZLER_SCOPED_TESTS=0`, a user filter, or `--list`
/// is given) and persisting per-test pass/fail deltas.
pub fn finish_hot_hit_scoped(
    plan: &BuildPlan,
    state: Option<&HotState>,
    layers: Option<&ConfigLayers>,
    toolchain_lib_dir: &Path,
    all_tests_flag: bool,
    changes: Option<&PrePatchChanges>,
) -> Option<RunCode> {
    if !matches!(plan.subcommand.as_str(), "test" | "t") {
        return crate::test_fast::finish_hot_hit(plan, state, layers, toolchain_lib_dir);
    }
    let inv = crate::test_fast::parse_test_invocation(&plan.cargo_words, true)?;
    let has_changes = changes.is_some_and(|c| !c.changed_files.is_empty());
    if inv.no_run || crate::test_fast::fast_test_disabled(&plan.env) {
        if has_changes {
            let delta_dir = plan.shelf.join(DELTA_DIR_NAME);
            let mut fstore = FailureStore::load(&delta_dir);
            let bins: Vec<PathBuf> = state
                .map(|s| s.test_harnesses.iter().map(|h| h.exe.clone()).collect())
                .unwrap_or_default();
            fstore.mark_unknown_failures(&bins);
            let _ = fstore.save(&delta_dir);
            TestRootsStore::clear(&delta_dir);
        }
        return crate::test_fast::finish_hot_hit(plan, state, layers, toolchain_lib_dir);
    }
    let state = state?;
    if crate::test_fast::can_direct_run_tests(plan, &inv, state, layers).is_err() {
        return None;
    }

    let delta_dir = plan.shelf.join(DELTA_DIR_NAME);
    let recipes = Recipe::read_all(&delta_dir);
    if let Some(ch) = changes
        && auto_discovers_tests(&plan.cargo_words)
        && has_new_int_test(&recipes, &ch.known_files)
    {
        return None;
    }

    let changed_indices = changes.map(|c| c.changed_indices.as_slice()).unwrap_or(&[]);
    let changed_files = changes.map(|c| c.changed_files.as_slice()).unwrap_or(&[]);
    let known_files = changes.map(|c| c.known_files.clone());

    let shelf_canon = canonical_clean(&plan.shelf);
    let mut bin_gears: Vec<(String, PathBuf, PathBuf, bool)> = Vec::new();
    for gear in state.gears.iter().filter(|g| g.role == GearRole::Bin) {
        let is_dirty = gear.inputs.iter().any(|i| changed_indices.contains(i));
        for exe in &gear.outputs {
            if state.test_harnesses.iter().any(|h| h.exe == *exe) {
                continue;
            }
            // Exclude `examples/` artifacts (which also carry `GearRole::Bin` in `hotedit`)
            // so examples never overwrite or masquerade as package `[[bin]]` targets.
            if exe
                .parent()
                .and_then(Path::file_name)
                .is_some_and(|p| p == "examples")
            {
                continue;
            }
            bin_gears.push((gear.name.clone(), exe.clone(), canonical_clean(exe), is_dirty));
        }
    }

    let recipe_dirty_stamps = |r: &Recipe, stamps: &BTreeMap<PathBuf, Option<SourceStamp>>| -> Option<BTreeMap<PathBuf, SourceStamp>> {
        let mut dirty = BTreeMap::new();
        for (k, base_s) in &r.base_stamps {
            let c = canonical_clean(k);
            let recorded = stamps.get(&c).and_then(|s| *s)?;
            if recorded != *base_s {
                dirty.insert(c, recorded);
            }
        }
        Some(dirty)
    };

    let changed_canon: BTreeSet<PathBuf> = changed_files.iter().map(|p| canonical_clean(p)).collect();
    let mut changed_symbols = Vec::new();
    let mut post_updates: Vec<(PathBuf, &Recipe, Option<Vec<String>>)> = Vec::new();
    if !changed_canon.is_empty() {
        let current_libs: BTreeSet<PathBuf> = state
            .gears
            .iter()
            .filter(|g| g.role == GearRole::Lib)
            .flat_map(|g| g.outputs.iter().map(|p| canonical_clean(p)))
            .collect();
        let current_exes: BTreeSet<PathBuf> = state
            .gears
            .iter()
            .filter(|g| g.role == GearRole::Bin)
            .flat_map(|g| g.outputs.iter().map(|p| canonical_clean(p)))
            .collect();
        let recorded_bins = crate::splice::image::SpliceTicket::read_all(&delta_dir);
        let mut covered_files: BTreeSet<PathBuf> = BTreeSet::new();
        let mut sym_set: BTreeSet<String> = BTreeSet::new();
        let mut all_recipes_clean_delta = true;
        for r in &recipes {
            let r_canon = canonical_clean(&r.rlib);
            let is_current = if r.exe {
                current_exes.contains(&r_canon)
                    || recorded_bins.iter().any(|b| {
                        canonical_clean(&b.output) == r_canon
                            && crate::hotedit::uplift_path(b)
                                .is_some_and(|u| current_exes.contains(&canonical_clean(&u)))
                    })
            } else {
                current_libs.contains(&r_canon)
            };
            if !is_current {
                continue;
            }
            let matched_files: Vec<(PathBuf, SourceStamp)> = r
                .base_stamps
                .iter()
                .filter_map(|(k, base_s)| {
                    let c = canonical_clean(k);
                    changed_canon.contains(&c).then_some((c, *base_s))
                })
                .collect();
            if matched_files.is_empty() {
                continue;
            }
            let s1_dirty = changes.and_then(|ch| recipe_dirty_stamps(r, &ch.all_stamps));
            let any_prior_dirty = s1_dirty.as_ref().is_none_or(|m| !m.is_empty());
            // Soundness theorem: any function whose body differs between S1 (prior test
            // state) and S2 (current state) must differ from baseline B in at least one of
            // S1 or S2. `B Δ S1` is read strictly from our test-scope-owned `TestRootsStore`
            // bound to the exact S1 source stamps (never from shared `.whizzler-delta.roots`
            // that interleaved `whizzler build` runs can overwrite).
            let mut prior_ok = true;
            if any_prior_dirty {
                if let Some(dirty_map) = s1_dirty.as_ref()
                    && let Some(prev) = changes.and_then(|ch| {
                        ch.tested_roots.roots_for_exact_stamps(&r_canon, dirty_map)
                    })
                {
                    sym_set.extend(prev.iter().cloned());
                } else {
                    all_recipes_clean_delta = false;
                    prior_ok = false;
                }
            }
            if let Some((_, roots)) = pending_delta(&r.rlib, (!r.exe).then_some(r.rlib.as_path()))
                && !roots.is_empty()
            {
                if prior_ok {
                    sym_set.extend(roots.iter().cloned());
                    covered_files.extend(matched_files.into_iter().map(|(c, _)| c));
                }
                post_updates.push((r_canon, r, Some(roots)));
            } else if any_prior_dirty
                && r.base_stamps
                    .iter()
                    .all(|(k, base_s)| base_s.content_matches_file(k))
            {
                // Exact revert of the whole recipe to baseline B: `hotedit::apply` dropped
                // delta sidecars and `tested_roots` above already recorded every S1 symbol.
                if prior_ok {
                    covered_files.extend(matched_files.into_iter().map(|(c, _)| c));
                }
                post_updates.push((r_canon, r, None));
            } else {
                all_recipes_clean_delta = false;
                post_updates.push((r_canon, r, None));
            }
        }
        if all_recipes_clean_delta && changed_canon.iter().all(|c| covered_files.contains(c)) {
            changed_symbols.extend(sym_set);
        }
        if !post_updates.is_empty() {
            let post_stamps: BTreeMap<PathBuf, Option<SourceStamp>> =
                HotState::read_for(&delta_dir, true)
                    .map(|st| {
                        st.sources
                            .into_iter()
                            .map(|(p, s)| (canonical_clean(&p), s))
                            .collect()
                    })
                    .unwrap_or_default();
            let mut roots_store = TestRootsStore::load(&delta_dir);
            for (r_canon, r, maybe_roots) in post_updates {
                match (recipe_dirty_stamps(r, &post_stamps), maybe_roots) {
                    (Some(m), _) if m.is_empty() => roots_store.remove(&r_canon),
                    (Some(m), Some(roots)) if !roots.is_empty() => {
                        roots_store.set(r_canon, m, roots);
                    }
                    _ => roots_store.remove(&r_canon),
                }
            }
            let _ = roots_store.save(&delta_dir);
        }
    }

    let mut ordered: Vec<&HotHarness> = state.test_harnesses.iter().collect();
    ordered.sort_by_key(|h| (kind_rank(&h.kind), h.name.as_str(), h.exe.as_os_str()));

    let largs = parse_test_args(&plan.cargo_words);
    let scoping_on = scoped_tests_enabled(&plan.env, all_tests_flag);
    let tree_top = plan.env.present_value(names::TREE_TOP).map(PathBuf::from);
    let clean_env = crate::envplan::user_child_env();
    let mut fstore = FailureStore::load(&delta_dir);

    let mut first_fail: Option<RunCode> = None;
    let mut ran_any = false;
    let mut all_ran_full_ok = !ordered.is_empty();
    let mut pkg_bins_cache: BTreeMap<PathBuf, BTreeSet<String>> = BTreeMap::new();
    for (idx, &harness) in ordered.iter().enumerate() {
        let harness_pkg = canonical_clean(&harness.package_dir);
        let own_bin_names = pkg_bins_cache
            .entry(harness_pkg)
            .or_insert_with(|| runner::package_bin_names(&harness.package_dir));
        let mut harness_sib_bins: BTreeMap<String, PathBuf> = BTreeMap::new();
        let mut sib_dirty = false;
        for (bname, bexe, bexe_canon, is_dirty) in &bin_gears {
            let env_match = harness.env.iter().any(|(k, v)| {
                k.strip_prefix("CARGO_BIN_EXE_") == Some(bname.as_str())
                    && canonical_clean(Path::new(v)) == *bexe_canon
            });
            let expected_uplift =
                shelf_canon.join(format!("{bname}{}", std::env::consts::EXE_SUFFIX));
            let same_pkg_bin = own_bin_names.contains(bname) && *bexe_canon == expected_uplift;
            if same_pkg_bin || env_match {
                harness_sib_bins.insert(bname.clone(), bexe.clone());
                if *is_dirty {
                    sib_dirty = true;
                }
            }
        }
        let prior = fstore.failed_for(&harness.exe);
        let sel = if all_tests_flag {
            TestSelection::RunAll {
                reason: FallbackReason::ExplicitAllTests,
                total: None,
            }
        } else if !scoping_on {
            TestSelection::RunAll {
                reason: FallbackReason::EnvDisabled,
                total: None,
            }
        } else if largs.has_list {
            TestSelection::RunAll {
                reason: FallbackReason::ListMode,
                total: None,
            }
        } else if largs.has_user_filter {
            TestSelection::RunAll {
                reason: FallbackReason::UserFilter,
                total: None,
            }
        } else if fstore.has_unknown_failure(&harness.exe) {
            TestSelection::RunAll {
                reason: FallbackReason::UnknownPriorFailure,
                total: None,
            }
        } else if sib_dirty {
            TestSelection::RunAll {
                reason: FallbackReason::SiblingBinChanged,
                total: None,
            }
        } else if changed_files.is_empty() && prior.is_empty() {
            TestSelection::RunAll {
                reason: FallbackReason::ExplicitAllTests,
                total: None,
            }
        } else {
            let g = TestGraph::load_for_selection(&harness.exe, &changed_symbols);
            select_tests(
                g.as_ref(),
                &SelectionInput {
                    changed_files: changed_files.to_vec(),
                    changed_symbols: changed_symbols.clone(),
                    known_files: known_files.clone(),
                    new_files: Vec::new(),
                    deleted_files: Vec::new(),
                    prior_failures: prior,
                    tree_top: tree_top.clone(),
                },
            )
        };

        let mut extra_lib_dirs = harness.dylib_paths.clone();
        if toolchain_lib_dir.is_dir() && !extra_lib_dirs.contains(&toolchain_lib_dir.to_path_buf()) {
            extra_lib_dirs.push(toolchain_lib_dir.to_path_buf());
        }
        let spec = TestExecSpec {
            binary: harness.exe.clone(),
            package_dir: harness.package_dir.clone(),
            target_dir: plan.yard.clone(),
            profile_dir: plan.shelf.clone(),
            workspace_root: tree_top.clone(),
            cargo_bin: Some(plan.cargo.clone()),
            rustc_bin: Some(plan.rustc.clone()),
            host_triple: Some(plan.host.clone()),
            recipe_env: harness.env.clone(),
            extra_lib_dirs,
            sibling_bins: harness_sib_bins,
            base_env: clean_env.clone(),
        };
        if let Some(tmp_dir) = &harness.tmp_dir {
            let _ = std::fs::create_dir_all(tmp_dir);
        }
        match run_test_binary(&spec, &sel, &largs) {
            Ok(res) => {
                ran_any = true;
                if !res.ran_full_suite || res.code != RunCode::OK {
                    all_ran_full_ok = false;
                }
                if !largs.has_list {
                    fstore.record_run(
                        &harness.exe,
                        &res.parsed.passed,
                        &res.parsed.failed,
                        res.code.0,
                        res.ran_full_suite,
                    );
                    let _ = fstore.save(&delta_dir);
                }
                if has_changes && (largs.has_list || largs.has_user_filter) {
                    fstore.mark_unknown_failures(std::slice::from_ref(&harness.exe));
                    let _ = fstore.save(&delta_dir);
                }
                if res.code != RunCode::OK {
                    first_fail.get_or_insert(res.code);
                    if !largs.no_fail_fast && !inv.no_fail_fast {
                        if has_changes {
                            let skipped: Vec<PathBuf> =
                                ordered[idx + 1..].iter().map(|h| h.exe.clone()).collect();
                            if !skipped.is_empty() {
                                fstore.mark_unknown_failures(&skipped);
                                let _ = fstore.save(&delta_dir);
                            }
                        }
                        all_ran_full_ok = false;
                        break;
                    }
                }
            }
            Err(_) if !ran_any => return None,
            Err(_) => {
                if has_changes {
                    let unexecuted: Vec<PathBuf> =
                        ordered[idx..].iter().map(|h| h.exe.clone()).collect();
                    fstore.mark_unknown_failures(&unexecuted);
                    let _ = fstore.save(&delta_dir);
                }
                all_ran_full_ok = false;
                first_fail.get_or_insert(RunCode(101));
                break;
            }
        }
    }
    let runs_whole_workspace = plan
        .cargo_words
        .iter()
        .any(|w| matches!(w.to_str(), Some("--workspace" | "--all")))
        || tree_top.as_deref().is_some_and(|top| {
            canonical_clean(&plan.ctx_cwd) == canonical_clean(top)
                && std::fs::read_to_string(top.join("Cargo.toml"))
                    .ok()
                    .and_then(|s| s.parse::<toml_edit::DocumentMut>().ok())
                    .is_some_and(|doc| {
                        doc.get("workspace").is_none_or(|w| {
                            w.get("default-members").is_none() && doc.get("package").is_none()
                        })
                    })
        });
    if ran_any
        && all_ran_full_ok
        && first_fail.is_none()
        && runs_whole_workspace
        && !is_subset_target_or_package_invocation(&plan.cargo_words)
    {
        fstore.clear_global_unknown_failure();
        let _ = fstore.save(&delta_dir);
    }
    Some(first_fail.unwrap_or(RunCode::OK))
}
