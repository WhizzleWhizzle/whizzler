//! The fast-edit state record (D5): `<P>/.whizzler-delta/hot-state.json`, the last
//! successful `build` as Cargo saw it: the shaping print (the whole-tree key's fields
//! without Git), cwd, Cargo words (without `-j`), every local unit of the build with the
//! sources its dep-info names, the files that always mean a full build (manifests, the
//! lock file, build-script watches and feeds), the packages whose build script reruns
//! on any change, and every environment variable the build read.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use wz_runtime::conductor::driver_contract::delta_dir_for;

use super::recipe::{SourceStamp, hex_decode_32, hex_encode_32};

const STATE_LEAF: &str = "hot-state.json";
const TEST_STATE_LEAF: &str = "hot-state-test.json";
const PENDING_LEAF: &str = "hot-state.pending";
const TEST_PENDING_LEAF: &str = "hot-state-test.pending";
const LOCK_LEAF: &str = "hot-state.lock";
const TEST_LOCK_LEAF: &str = "hot-state-test.lock";
const STATE_FORMAT: u64 = 2;

/// What a local unit of the recorded build is (the listing's view).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GearRole {
    Lib,
    Bin,
    /// Anything fast edit never recompiles: proc macros, build scripts, harnesses.
    Fixed,
    /// Rendered diagnostic for the linked image, with no inputs or outputs.
    LinkWarning,
}

impl GearRole {
    fn word(self) -> &'static str {
        match self {
            GearRole::Lib => "lib",
            GearRole::Bin => "bin",
            GearRole::Fixed => "fixed",
            GearRole::LinkWarning => "link-warning",
        }
    }

    fn from_word(word: &str) -> Option<GearRole> {
        Some(match word {
            "lib" => GearRole::Lib,
            "bin" => GearRole::Bin,
            "fixed" => GearRole::Fixed,
            "link-warning" => GearRole::LinkWarning,
            _ => return None,
        })
    }
}

/// One local unit of the recorded build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotGear {
    pub role: GearRole,
    pub name: String,
    /// Cargo's outputs: the rlib (libraries) or the uplifted executable (binaries).
    pub outputs: Vec<PathBuf>,
    /// Indices into [`HotState::sources`].
    pub inputs: Vec<usize>,
}

/// Replay receipt for an open-package build script (`rerun-if-*`-free, empty `OUT_DIR`)
/// so fast-edit can re-run the compiled script directly (~3 ms) and verify byte-identical
/// stdout without spawning Cargo.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenScript {
    pub package_dir: PathBuf,
    pub exe: PathBuf,
    pub cwd: PathBuf,
    pub out_dir: PathBuf,
    pub env: Vec<(String, String)>,
    pub stdout: String,
}

/// Runnable test harness metadata recorded for zero-Cargo direct test execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotHarness {
    pub exe: PathBuf,
    pub name: String,
    pub kind: String,
    pub src_path: Option<PathBuf>,
    pub package_dir: PathBuf,
    pub env: Vec<(String, String)>,
    pub dylib_paths: Vec<PathBuf>,
    pub tmp_dir: Option<PathBuf>,
    pub custom_harness: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotState {
    pub shape: String,
    pub cwd: PathBuf,
    pub cargo_words: Vec<String>,
    /// Every local source a unit's dep-info names. `None`: the file did not exist.
    pub sources: Vec<(PathBuf, Option<SourceStamp>)>,
    /// Files whose change always means a full Cargo build.
    pub pinned: Vec<(PathBuf, Option<SourceStamp>)>,
    pub gears: Vec<HotGear>,
    /// Packages whose build script names no `rerun-if-*` directive.
    pub open_packages: Vec<PathBuf>,
    /// Optional direct-verification receipts for `open_packages` with empty `OUT_DIR`.
    pub open_scripts: Vec<OpenScript>,
    /// Every variable the build read (`env!`, `rerun-if-env-changed`), as it was.
    pub env_seen: Vec<(String, Option<String>)>,
    /// Runnable test harnesses recorded by `test`/`t` commands (optional, backwards-compatible).
    pub test_harnesses: Vec<HotHarness>,
    /// True when any selected local library target enables doctests.
    pub has_doctests: bool,
}

/// Returns `true` when `subcommand` is Cargo's `test` / `t` verb, which isolates
/// fast-edit state into `hot-state-test.json` on the shared `target/debug` shelf.
pub fn is_test_subcommand(subcommand: &str) -> bool {
    matches!(subcommand, "test" | "t")
}

pub fn hot_state_file(delta_dir: &Path) -> PathBuf {
    hot_state_file_for(delta_dir, false)
}

pub fn hot_state_file_for(delta_dir: &Path, is_test: bool) -> PathBuf {
    delta_dir.join(if is_test { TEST_STATE_LEAF } else { STATE_LEAF })
}

pub fn hot_state_pending_file_for(delta_dir: &Path, is_test: bool) -> PathBuf {
    delta_dir.join(if is_test { TEST_PENDING_LEAF } else { PENDING_LEAF })
}

pub fn hot_state_lock_file_for(delta_dir: &Path, is_test: bool) -> PathBuf {
    delta_dir.join(if is_test { TEST_LOCK_LEAF } else { LOCK_LEAF })
}

pub fn hot_state_job_file_for(delta_dir: &Path, is_test: bool, token: &str) -> PathBuf {
    let prefix = if is_test { "hot-state-test.job." } else { "hot-state.job." };
    delta_dir.join(format!("{prefix}{token}.json"))
}

/// The Cargo words with every job-count option removed (`-j N`, `-jN`, `--jobs[=]N`).
pub fn words_without_jobs(words: &[OsString]) -> Vec<String> {
    let mut out = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        let w = words[i].to_string_lossy();
        if w == "--" {
            out.extend(words[i..].iter().map(|w| w.to_string_lossy().into_owned()));
            break;
        }
        if w == "-j" || w == "--jobs" {
            i += 2;
            continue;
        }
        if (w.starts_with("-j") && w.len() > 2 && !w.starts_with("-j-")) || w.starts_with("--jobs=") {
            i += 1;
            continue;
        }
        out.push(w.into_owned());
        i += 1;
    }
    out
}

fn render_stamps(stamps: &[(PathBuf, Option<SourceStamp>)]) -> Vec<Value> {
    stamps
        .iter()
        .map(|(p, s)| match s {
            Some(s) => json!([
                p.to_string_lossy(),
                s.len,
                s.mod_ns.to_string(),
                s.dev,
                s.ino,
                s.ctime_ns.to_string(),
                s.content_hash.map(hex_encode_32),
            ]),
            None => json!([p.to_string_lossy(), null, null]),
        })
        .collect()
}

fn parse_stamps(v: &Value) -> Option<Vec<(PathBuf, Option<SourceStamp>)>> {
    v.as_array()?
        .iter()
        .map(|row| {
            let path = PathBuf::from(row.get(0)?.as_str()?);
            let stamp = match (row.get(1)?.as_u64(), row.get(2)?.as_str()) {
                (Some(len), Some(ns)) => {
                    let dev = row.get(3).and_then(Value::as_u64).unwrap_or(0);
                    let ino = row.get(4).and_then(Value::as_u64).unwrap_or(0);
                    let ctime_ns = row.get(5).and_then(Value::as_str).and_then(|s| s.parse().ok()).unwrap_or(0);
                    let content_hash = match row.get(6) {
                        Some(Value::String(hex)) => Some(hex_decode_32(hex)?),
                        Some(Value::Null) | None => None,
                        _ => return None,
                    };
                    Some(SourceStamp { len, mod_ns: ns.parse().ok()?, dev, ino, ctime_ns, content_hash })
                }
                _ => None,
            };
            Some((path, stamp))
        })
        .collect()
}

/// A JSON array of strings; anything else is unreadable.
fn texts(v: &Value) -> Option<Vec<String>> {
    serde_json::from_value(v.clone()).ok()
}

impl HotGear {
    fn as_hot_json(&self) -> Value {
        let outputs: Vec<_> = self.outputs.iter().map(|p| p.to_string_lossy()).collect();
        json!({ "role": self.role.word(), "name": self.name, "outputs": outputs, "inputs": self.inputs })
    }
}

/// True when any `.whizzler-delta.o` currently exists in `delta_dir`.
pub fn delta_dir_has_live_delta(delta_dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(delta_dir) else {
        return false;
    };
    entries.flatten().any(|e| e.file_name().to_str().is_some_and(|n| n.ends_with(".whizzler-delta.o")))
}

impl HotState {
    pub fn render(&self) -> String {
        let open_scripts: Vec<Value> = self
            .open_scripts
            .iter()
            .map(|s| {
                json!({
                    "package_dir": s.package_dir.to_string_lossy(),
                    "exe": s.exe.to_string_lossy(),
                    "cwd": s.cwd.to_string_lossy(),
                    "out_dir": s.out_dir.to_string_lossy(),
                    "env": s.env,
                    "stdout": s.stdout,
                })
            })
            .collect();
        let test_harnesses: Vec<Value> = self
            .test_harnesses
            .iter()
            .map(|h| {
                json!({
                    "exe": h.exe.to_string_lossy(),
                    "name": h.name,
                    "kind": h.kind,
                    "src_path": h.src_path.as_ref().map(|p| p.to_string_lossy()),
                    "package_dir": h.package_dir.to_string_lossy(),
                    "env": h.env,
                    "dylib_paths": h.dylib_paths.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>(),
                    "tmp_dir": h.tmp_dir.as_ref().map(|p| p.to_string_lossy()),
                    "custom_harness": h.custom_harness,
                })
            })
            .collect();
        json!({
            "hot_state": STATE_FORMAT,
            "shape": self.shape,
            "cwd": self.cwd.to_string_lossy(),
            "cargo_words": self.cargo_words,
            "sources": render_stamps(&self.sources),
            "pinned": render_stamps(&self.pinned),
            "gears": self.gears.iter().map(HotGear::as_hot_json).collect::<Vec<_>>(),
            "open_packages": self.open_packages.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>(),
            "open_scripts": open_scripts,
            "env_seen": self.env_seen,
            "test_harnesses": test_harnesses,
            "has_doctests": self.has_doctests,
        })
        .to_string()
    }

    pub fn parse(text: &str) -> Option<HotState> {
        let v: Value = serde_json::from_str(text).ok()?;
        (v.get("hot_state")?.as_u64()? == STATE_FORMAT).then_some(())?;
        let sources = parse_stamps(v.get("sources")?)?;
        let gears = v
            .get("gears")?
            .as_array()?
            .iter()
            .map(|g| {
                let inputs = g.get("inputs")?.as_array()?.iter().map(|i| i.as_u64().map(|i| i as usize)).collect::<Option<Vec<_>>>()?;
                inputs.iter().all(|i| *i < sources.len()).then_some(())?;
                Some(HotGear {
                    role: GearRole::from_word(g.get("role")?.as_str()?)?,
                    name: g.get("name")?.as_str()?.to_string(),
                    outputs: texts(g.get("outputs")?)?.into_iter().map(PathBuf::from).collect(),
                    inputs,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let env_seen = v
            .get("env_seen")?
            .as_array()?
            .iter()
            .map(|pair| Some((pair.get(0)?.as_str()?.to_string(), pair.get(1)?.as_str().map(str::to_string))))
            .collect::<Option<Vec<_>>>()?;
        let open_scripts = match v.get("open_scripts") {
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|item| {
                    let env = item
                        .get("env")?
                        .as_array()?
                        .iter()
                        .map(|pair| Some((pair.get(0)?.as_str()?.to_string(), pair.get(1)?.as_str()?.to_string())))
                        .collect::<Option<Vec<_>>>()?;
                    Some(OpenScript {
                        package_dir: PathBuf::from(item.get("package_dir")?.as_str()?),
                        exe: PathBuf::from(item.get("exe")?.as_str()?),
                        cwd: PathBuf::from(item.get("cwd")?.as_str()?),
                        out_dir: PathBuf::from(item.get("out_dir")?.as_str()?),
                        env,
                        stdout: item.get("stdout")?.as_str()?.to_string(),
                    })
                })
                .collect::<Option<Vec<_>>>()?,
            None => Vec::new(),
            _ => return None,
        };
        let test_harnesses = match v.get("test_harnesses") {
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|item| {
                    let env = item
                        .get("env")?
                        .as_array()?
                        .iter()
                        .map(|pair| Some((pair.get(0)?.as_str()?.to_string(), pair.get(1)?.as_str()?.to_string())))
                        .collect::<Option<Vec<_>>>()?;
                    let dylib_paths = texts(item.get("dylib_paths")?)?.into_iter().map(PathBuf::from).collect();
                    Some(HotHarness {
                        exe: PathBuf::from(item.get("exe")?.as_str()?),
                        name: item.get("name")?.as_str()?.to_string(),
                        kind: item.get("kind")?.as_str()?.to_string(),
                        src_path: item.get("src_path").and_then(Value::as_str).map(PathBuf::from),
                        package_dir: PathBuf::from(item.get("package_dir")?.as_str()?),
                        env,
                        dylib_paths,
                        tmp_dir: item.get("tmp_dir").and_then(Value::as_str).map(PathBuf::from),
                        custom_harness: item.get("custom_harness").and_then(Value::as_bool).unwrap_or(false),
                    })
                })
                .collect::<Option<Vec<_>>>()?,
            None => Vec::new(),
            _ => return None,
        };
        let has_doctests = v.get("has_doctests").and_then(Value::as_bool).unwrap_or(false);
        Some(HotState {
            shape: v.get("shape")?.as_str()?.to_string(),
            cwd: PathBuf::from(v.get("cwd")?.as_str()?),
            cargo_words: texts(v.get("cargo_words")?)?,
            sources,
            pinned: parse_stamps(v.get("pinned")?)?,
            gears,
            open_packages: texts(v.get("open_packages")?)?.into_iter().map(PathBuf::from).collect(),
            open_scripts,
            env_seen,
            test_harnesses,
            has_doctests,
        })
    }

    pub fn read(delta_dir: &Path) -> Option<HotState> {
        Self::read_for(delta_dir, false)
    }

    pub fn read_for(delta_dir: &Path, is_test: bool) -> Option<HotState> {
        std::fs::read_to_string(hot_state_file_for(delta_dir, is_test))
            .ok()
            .and_then(|text| HotState::parse(&text))
    }

    pub fn write(&self, delta_dir: &Path) -> std::io::Result<()> {
        self.write_for(delta_dir, false)
    }

    pub fn write_for(&self, delta_dir: &Path, is_test: bool) -> std::io::Result<()> {
        whizzler_depot::swap_in_owner_note(&hot_state_file_for(delta_dir, is_test), self.render().as_bytes())
    }

    /// True when any `.whizzler-delta.o` currently exists in this build's delta directory.
    /// Called only on the slow path when a source's inode/ctime changed while its content
    /// hash still matches the baseline (a same-size, same-mtime revert).
    fn has_live_delta(&self) -> bool {
        let Some(delta_dir) = self.gears.iter().flat_map(|g| g.outputs.iter()).next().map(|p| delta_dir_for(p)) else {
            return false;
        };
        delta_dir_has_live_delta(&delta_dir)
    }

    /// The first pinned file whose stamp changed (or that appeared or vanished).
    pub fn first_pinned_change(&self) -> Option<&Path> {
        self.pinned.iter().find(|(p, s)| !SourceStamp::matches_opt(s.as_ref(), p, || false)).map(|(p, _)| p.as_path())
    }

    /// The indices of the sources whose stamp changed, using an explicit `delta_dir`
    /// when checking for live deltas on a same-size, same-mtime revert.
    pub fn changed_sources_in(&self, delta_dir: &Path) -> Vec<usize> {
        let mut live_delta_cache: Option<bool> = None;
        self.sources
            .iter()
            .enumerate()
            .filter(|(_, (p, s))| {
                !SourceStamp::matches_opt(s.as_ref(), p, || {
                    *live_delta_cache.get_or_insert_with(|| delta_dir_has_live_delta(delta_dir))
                })
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// The indices of the sources whose stamp changed.
    pub fn changed_sources(&self) -> Vec<usize> {
        let mut live_delta_cache: Option<bool> = None;
        self.sources
            .iter()
            .enumerate()
            .filter(|(_, (p, s))| {
                !SourceStamp::matches_opt(s.as_ref(), p, || *live_delta_cache.get_or_insert_with(|| self.has_live_delta()))
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// Like [`HotState::spoofed_same_size_mtime_sources`], checking an explicit `delta_dir`.
    pub fn spoofed_same_size_mtime_sources_in(&self, delta_dir: &Path) -> Vec<usize> {
        let mut live_delta_cache: Option<bool> = None;
        self.sources
            .iter()
            .enumerate()
            .filter(|(_, (p, s))| {
                s.as_ref().is_some_and(|stamp| {
                    stamp.is_spoofed_same_size_mtime_allowing_revert(p, || {
                        *live_delta_cache.get_or_insert_with(|| delta_dir_has_live_delta(delta_dir))
                    })
                })
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// The indices of sources whose `(len, mod_ns)` still match the recorded stamp while
    /// `(dev, ino, ctime_ns)` changed and either their content hash differs or a live
    /// delta revert occurred. Cargo's `(size, mtime)` freshness check would silently miss
    /// these edits when fast edit falls back to Cargo.
    pub fn spoofed_same_size_mtime_sources(&self) -> Vec<usize> {
        let mut live_delta_cache: Option<bool> = None;
        self.sources
            .iter()
            .enumerate()
            .filter(|(_, (p, s))| {
                s.as_ref().is_some_and(|stamp| {
                    stamp.is_spoofed_same_size_mtime_allowing_revert(p, || {
                        *live_delta_cache.get_or_insert_with(|| self.has_live_delta())
                    })
                })
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// True when any pinned file (manifest, lockfile, build-script watch/feed) had a
    /// spoofed same-size, same-mtime edit that Cargo's `(size, mtime)` check would miss.
    pub fn has_spoofed_pinned(&self) -> bool {
        self.pinned
            .iter()
            .any(|(p, s)| s.as_ref().is_some_and(|stamp| stamp.is_spoofed_same_size_mtime(p)))
    }
}

/// Normalizes Cargo artifact filenames for a non-binary gear.
///
/// Cargo's `build-dir` layout (`target/<profile>/build/<pkg>/<hash>/out/`) reports
/// the uplifted `target/<profile>/lib<crate>.rlib` alongside the hashed `.rmeta`
/// under `out/`, omitting the sibling hashed `.rlib` that `rustc` wrote and
/// `Recipe::rlib` records. Include that existing sibling `.rlib` so hot-edit
/// matches library recipes cleanly across both `deps/` and `build-dir` layouts.
pub(super) fn gear_outputs(role: GearRole, filenames: &[PathBuf]) -> Vec<PathBuf> {
    let mut outputs = filenames.to_vec();
    if role == GearRole::Lib {
        for p in filenames {
            if p.extension().is_some_and(|e| e == "rmeta") {
                let sibling_rlib = p.with_extension("rlib");
                if sibling_rlib.is_file() && !outputs.contains(&sibling_rlib) {
                    outputs.push(sibling_rlib);
                }
            }
        }
    }
    outputs
}

/// Adopts the current worktree's `shape` into a restored hot-state file after a
/// whole-tree `cast` restore so the next warm edit in this worktree hits fast edit
/// instead of missing on the seed worktree's `shape` hash.
pub fn adopt_restored_hot_shape_for(shelf: &Path, new_shape: &str, is_test: bool) {
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let Some(mut state) = HotState::read_for(&delta_dir, is_test) else {
        return;
    };
    if state.shape == new_shape {
        return;
    }
    state.shape = new_shape.to_string();
    let _ = state.write_for(&delta_dir, is_test);
}

/// Updates the hot-state file's `sources` stamps for `changed` indices after a successful
/// `HotOutcome::Patched` (edit or pristine revert), so a subsequent unchanged build hits
/// `HotOutcome::Unchanged` and a subsequent revert back to baseline detects the change.
pub(crate) fn advance_hot_state_after_patch_for(
    delta_dir: &Path,
    state: &HotState,
    changed: &[usize],
    is_test: bool,
) {
    let mut updated = state.clone();
    for &idx in changed {
        let Some((path, slot)) = updated.sources.get_mut(idx) else { continue };
        let Some(stamp) = SourceStamp::of(path) else { return };
        *slot = Some(stamp);
    }
    let _ = updated.write_for(delta_dir, is_test);
}

/// Adopts an ancestor-seeded `hot-state.json` after a dirty-worktree `cast` seed so
/// `hotedit` can immediately fast-patch a body-only edit without spawning Cargo.
///
/// Updates `state.shape` to `new_shape` while preserving the ancestor `SourceStamp`s of
/// every tracked source file; returns `true` only when every dirty path in `dirty_paths`
/// corresponds to a tracked `.rs` source in `state.sources` (and none touch `state.pinned`),
/// leaving Cargo to handle manifest/lockfile/non-source edits safely.
pub fn adopt_ancestor_hot_state(
    shelf: &Path,
    checkout_top: &Path,
    new_shape: &str,
    dirty_paths: &[String],
) -> bool {
    adopt_ancestor_hot_state_for(shelf, checkout_top, new_shape, dirty_paths, false)
}

pub fn adopt_ancestor_hot_state_for(
    shelf: &Path,
    checkout_top: &Path,
    new_shape: &str,
    dirty_paths: &[String],
    is_test: bool,
) -> bool {
    let canonical_or_same = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let Some(mut state) = HotState::read_for(&delta_dir, is_test) else {
        return false;
    };
    let all_tracked_rs = !dirty_paths.is_empty()
        && dirty_paths.iter().all(|rel| {
            if !rel.ends_with(".rs") {
                return false;
            }
            let abs = checkout_top.join(rel);
            let canon = canonical_or_same(&abs);
            let in_pinned = state.pinned.iter().any(|(p, _)| *p == abs || canonical_or_same(p) == canon);
            let in_sources = state.sources.iter().any(|(p, _)| *p == abs || canonical_or_same(p) == canon);
            !in_pinned && in_sources
        });
    if !all_tracked_rs {
        // Fail closed: remove restored `hot-state.json` so `hotedit` cannot see a stale
        // ancestor state and falsely short-circuit a dirty worktree as `unchanged_clean`.
        let _ = std::fs::remove_file(hot_state_file_for(&delta_dir, is_test));
        return false;
    }
    if state.shape != new_shape {
        state.shape = new_shape.to_string();
        if state.write_for(&delta_dir, is_test).is_err() {
            let _ = std::fs::remove_file(hot_state_file_for(&delta_dir, is_test));
            return false;
        }
    }
    true
}

/// Removes orphaned `hot-state.job.*.json` files left behind if a detached indexer
/// was killed before its drop guard ran (for example by a parent Job Object on Windows).
pub(crate) fn sweep_stale_job_files(delta_dir: &Path) {
    let Ok(entries) = std::fs::read_dir(delta_dir) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(text) = name.to_str() else { continue };
        if (text.starts_with("hot-state.job.") || text.starts_with("hot-state-test.job."))
            && text.ends_with(".json")
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_state_ignores_job_counts() {
        let words: Vec<OsString> = ["build", "-j", "8", "--release", "-j4", "--jobs=2", "--jobs", "3", "--", "-j", "9"].map(OsString::from).to_vec();
        assert_eq!(words_without_jobs(&words), ["build", "--release", "--", "-j", "9"]);
    }

    #[test]
    fn hot_state_round_trips_and_sees_changes() {
        let dir: PathBuf = [std::env::temp_dir(), PathBuf::from(format!("wzhot-state-{}", std::process::id()))].iter().collect();
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        let touch = |name: &str, body: &str| {
            std::fs::create_dir_all(&dir).unwrap();
            let file = dir.join(name);
            std::fs::write(&file, body).unwrap();
            file
        };
        let manifest = touch("Cargo.toml", "[package]");
        let lib = touch("lib.rs", "pub fn a() {}");
        let missing = dir.join("build.rs");
        let state = HotState {
            shape: "ab".into(),
            cwd: dir.clone(),
            cargo_words: vec!["build".into()],
            sources: vec![(lib.clone(), SourceStamp::of(&lib))],
            pinned: [manifest.clone(), missing.clone()].iter().map(|f| (f.clone(), SourceStamp::of(f))).collect(),
            gears: vec![HotGear { role: GearRole::Lib, name: "gear".into(), outputs: vec![dir.join("libgear.rlib")], inputs: vec![0] }],
            open_packages: vec![dir.clone()],
            open_scripts: Vec::new(),
            env_seen: [("FOO", Some("1")), ("BAR", None)].map(|(k, v)| (k.to_owned(), v.map(String::from))).to_vec(),
            test_harnesses: Vec::new(),
            has_doctests: false,
        };
        state.write(&dir).unwrap();
        let read = HotState::read(&dir).expect("the state just written reads back");
        assert_eq!(read, state);
        assert_eq!((read.first_pinned_change(), read.changed_sources().len()), (None, 0));
        touch("build.rs", "fn main() {}");
        assert_eq!(read.first_pinned_change(), Some(missing.as_path()), "a new build script is a change");
        touch("lib.rs", "pub fn a() { let _ = 1; }");
        assert_eq!(read.changed_sources(), [0]);
        let mut broken = state;
        broken.gears[0].inputs[0] = 7;
        assert_eq!(HotState::parse(&broken.render()), None, "an input index out of range is refused");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn gear_outputs_includes_sibling_hashed_rlib_for_build_dir_libs() {
        let dir = std::env::temp_dir().join(format!("wzhot-gear-out-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out_dir = dir.join("build/gatelib/abc123/out");
        std::fs::create_dir_all(&out_dir).unwrap();
        let uplifted = dir.join("libgatelib.rlib");
        let rmeta = out_dir.join("libgatelib-abc123.rmeta");
        let hashed_rlib = out_dir.join("libgatelib-abc123.rlib");
        std::fs::write(&uplifted, b"rlib").unwrap();
        std::fs::write(&rmeta, b"rmeta").unwrap();
        std::fs::write(&hashed_rlib, b"rlib").unwrap();

        let lib_out = gear_outputs(GearRole::Lib, &[uplifted.clone(), rmeta.clone()]);
        assert_eq!(lib_out, vec![uplifted.clone(), rmeta.clone(), hashed_rlib.clone()]);

        let fixed_out = gear_outputs(GearRole::Fixed, &[uplifted, rmeta]);
        assert!(!fixed_out.contains(&hashed_rlib));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sweep_stale_job_files_removes_only_orphaned_job_jsons() {
        let dir = std::env::temp_dir().join(format!("wzhot-sweep-jobs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let orphan1 = dir.join("hot-state.job.abc123.json");
        let orphan2 = dir.join("hot-state.job.def456.json");
        let kept_state = dir.join("hot-state.json");
        let kept_other = dir.join("other.json");
        for p in [&orphan1, &orphan2, &kept_state, &kept_other] {
            std::fs::write(p, b"{}").unwrap();
        }
        sweep_stale_job_files(&dir);
        assert!(!orphan1.exists());
        assert!(!orphan2.exists());
        assert!(kept_state.is_file());
        assert!(kept_other.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
