//! Per-test failure persistence in `<shelf>/.whizzler-delta/test-failures.json`.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::hotedit::recipe::SourceStamp;
use crate::toolfacts::cargo_layout::canonical_clean;

pub const FAILURES_LEAF: &str = "test-failures.json";
pub const TEST_ROOTS_LEAF: &str = "test-scope-roots.json";
const VERSION: u64 = 1;

pub fn failures_path(delta_dir: &Path) -> PathBuf {
    delta_dir.join(FAILURES_LEAF)
}

fn binary_key(binary: &Path) -> String {
    canonical_clean(binary).to_string_lossy().into_owned()
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BinaryFailureState {
    pub failed: BTreeSet<String>,
    pub unknown_failure: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FailureStore {
    binaries: BTreeMap<String, BinaryFailureState>,
    pub global_unknown_failure: bool,
    pub corrupt: bool,
}

impl FailureStore {
    pub fn load(delta_dir: &Path) -> Self {
        match std::fs::read_to_string(failures_path(delta_dir)) {
            Ok(t) => Self::parse(&t).unwrap_or(Self {
                binaries: BTreeMap::new(),
                global_unknown_failure: true,
                corrupt: true,
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Self::default(),
            Err(_) => Self {
                binaries: BTreeMap::new(),
                global_unknown_failure: true,
                corrupt: true,
            },
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        let doc: Value = serde_json::from_str(text).ok()?;
        if doc.get("version")?.as_u64()? != VERSION {
            return None;
        }
        let global_unknown_failure = match doc.get("global_unknown_failure") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            _ => return None,
        };
        let mut binaries = BTreeMap::new();
        for (key, entry) in doc.get("binaries")?.as_object()? {
            let mut failed = BTreeSet::new();
            for item in entry.get("failed")?.as_array()? {
                failed.insert(item.as_str()?.to_string());
            }
            let unknown_failure = match entry.get("unknown_failure") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                _ => return None,
            };
            if !failed.is_empty() || unknown_failure {
                binaries.insert(
                    key.clone(),
                    BinaryFailureState {
                        failed,
                        unknown_failure,
                    },
                );
            }
        }
        Some(Self {
            binaries,
            global_unknown_failure,
            corrupt: false,
        })
    }

    pub fn render(&self) -> String {
        let mut map = serde_json::Map::new();
        for (k, s) in &self.binaries {
            if s.failed.is_empty() && !s.unknown_failure {
                continue;
            }
            let failed: Vec<&str> = s.failed.iter().map(String::as_str).collect();
            map.insert(
                k.clone(),
                json!({ "failed": failed, "unknown_failure": s.unknown_failure }),
            );
        }
        json!({
            "version": VERSION,
            "global_unknown_failure": self.global_unknown_failure || self.corrupt,
            "binaries": Value::Object(map),
        })
        .to_string()
    }

    pub fn save(&self, delta_dir: &Path) -> std::io::Result<()> {
        whizzler_depot::swap_in_owner_note(&failures_path(delta_dir), self.render().as_bytes())
    }

    pub fn failed_for(&self, binary: &Path) -> BTreeSet<String> {
        self.binaries
            .get(&binary_key(binary))
            .map(|s| s.failed.clone())
            .unwrap_or_default()
    }

    pub fn has_unknown_failure(&self, binary: &Path) -> bool {
        self.corrupt
            || self.global_unknown_failure
            || self
                .binaries
                .get(&binary_key(binary))
                .is_some_and(|s| s.unknown_failure)
    }

    /// Marks every harness in `binaries` as having an unknown failure AND persists
    /// `global_unknown_failure = true` (covering newly added harnesses or cold Cargo
    /// failures before `hot-state-test.json` exists), forcing the next warm run to
    /// fail closed to the full suite.
    pub fn mark_unknown_failures(&mut self, binaries: &[PathBuf]) {
        self.global_unknown_failure = true;
        for bin in binaries {
            let entry = self.binaries.entry(binary_key(bin)).or_default();
            entry.unknown_failure = true;
        }
    }

    /// Clears `global_unknown_failure` and `corrupt` only after an unfiltered,
    /// non-list full-suite run of every harness succeeds.
    pub fn clear_global_unknown_failure(&mut self) {
        self.global_unknown_failure = false;
        self.corrupt = false;
    }

    /// Clears a failing test only once explicitly confirmed in `passed`.
    pub fn record_run(
        &mut self,
        binary: &Path,
        passed: &BTreeSet<String>,
        failed: &BTreeSet<String>,
        exit_code: i32,
        ran_full_suite: bool,
    ) {
        let key = binary_key(binary);
        let entry = self.binaries.entry(key.clone()).or_default();
        for n in passed {
            entry.failed.remove(n);
        }
        for n in failed {
            entry.failed.insert(n.clone());
        }
        if exit_code != 0 && failed.is_empty() {
            entry.unknown_failure = true;
        } else if ran_full_suite {
            entry.unknown_failure = false;
            if exit_code == 0 {
                entry.failed.clear();
            }
        }
        if entry.failed.is_empty() && !entry.unknown_failure {
            self.binaries.remove(&key);
        }
    }
}

pub fn test_roots_path(delta_dir: &Path) -> PathBuf {
    delta_dir.join(TEST_ROOTS_LEAF)
}

/// Last-tested per-recipe delta roots (`B Δ S1`) bound to the exact dirty source stamps
/// of `hot-state-test.json` at `S1`, isolated from shared `.whizzler-delta.roots` sidecars
/// that interleaved `whizzler build` invocations overwrite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedRecipeRoots {
    pub dirty_stamps: BTreeMap<PathBuf, SourceStamp>,
    pub roots: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TestRootsStore {
    recipes: BTreeMap<PathBuf, RecordedRecipeRoots>,
}

impl TestRootsStore {
    pub fn load(delta_dir: &Path) -> Self {
        std::fs::read_to_string(test_roots_path(delta_dir))
            .ok()
            .and_then(|t| Self::parse(&t))
            .unwrap_or_default()
    }

    pub fn parse(text: &str) -> Option<Self> {
        let doc: Value = serde_json::from_str(text).ok()?;
        if doc.get("version")?.as_u64()? != VERSION {
            return None;
        }
        let mut recipes = BTreeMap::new();
        for (key, entry) in doc.get("recipes")?.as_object()? {
            let mut dirty_stamps = BTreeMap::new();
            for (path_s, stamp_v) in entry.get("dirty_stamps")?.as_object()? {
                dirty_stamps.insert(PathBuf::from(path_s), SourceStamp::parse(stamp_v)?);
            }
            let mut roots = Vec::new();
            for item in entry.get("roots")?.as_array()? {
                roots.push(item.as_str()?.to_string());
            }
            if !dirty_stamps.is_empty() && !roots.is_empty() {
                recipes.insert(
                    PathBuf::from(key),
                    RecordedRecipeRoots {
                        dirty_stamps,
                        roots,
                    },
                );
            }
        }
        Some(Self { recipes })
    }

    pub fn render(&self) -> String {
        let mut map = serde_json::Map::new();
        for (rlib, rec) in &self.recipes {
            if rec.dirty_stamps.is_empty() || rec.roots.is_empty() {
                continue;
            }
            let mut stamps = serde_json::Map::new();
            for (path, stamp) in &rec.dirty_stamps {
                stamps.insert(path.to_string_lossy().into_owned(), stamp.render());
            }
            let roots: Vec<&str> = rec.roots.iter().map(String::as_str).collect();
            map.insert(
                rlib.to_string_lossy().into_owned(),
                json!({ "dirty_stamps": Value::Object(stamps), "roots": roots }),
            );
        }
        json!({ "version": VERSION, "recipes": Value::Object(map) }).to_string()
    }

    pub fn save(&self, delta_dir: &Path) -> std::io::Result<()> {
        whizzler_depot::swap_in_owner_note(&test_roots_path(delta_dir), self.render().as_bytes())
    }

    pub fn clear(delta_dir: &Path) {
        let _ = std::fs::remove_file(test_roots_path(delta_dir));
    }

    /// Returns the stored `B Δ S1` roots ONLY when `expected_dirty_stamps` matches the
    /// exact per-file `SourceStamp` map recorded when `whizzler test` last ran on `S1`.
    pub fn roots_for_exact_stamps(
        &self,
        recipe_canon: &Path,
        expected_dirty_stamps: &BTreeMap<PathBuf, SourceStamp>,
    ) -> Option<&[String]> {
        let rec = self.recipes.get(recipe_canon)?;
        if rec.dirty_stamps == *expected_dirty_stamps && !rec.roots.is_empty() {
            Some(rec.roots.as_slice())
        } else {
            None
        }
    }

    pub fn set(
        &mut self,
        recipe_canon: PathBuf,
        dirty_stamps: BTreeMap<PathBuf, SourceStamp>,
        roots: Vec<String>,
    ) {
        if dirty_stamps.is_empty() || roots.is_empty() {
            self.recipes.remove(&recipe_canon);
        } else {
            self.recipes.insert(
                recipe_canon,
                RecordedRecipeRoots {
                    dirty_stamps,
                    roots,
                },
            );
        }
    }

    pub fn remove(&mut self, recipe_canon: &Path) {
        self.recipes.remove(recipe_canon);
    }
}
