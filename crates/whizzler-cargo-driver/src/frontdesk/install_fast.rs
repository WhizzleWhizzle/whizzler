//! The `install --path` fast path (§8; design D4.4 item 9).
//!
//! `whizzler install --path <dir>` builds the package with `whizzler build` (so the
//! depot and the project's own yard are used), then copies the binaries into the install
//! root and updates Cargo's two tracking files the way Cargo would: `.crates.toml` is
//! written by hand (`[v1]`, one sorted `"<pkg> <version> (<source>)" = [bins]` line per
//! package) and `.crates2.json` through `serde_json`. Anything the fast path does not
//! understand falls back to the real `cargo install`.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde_json::{Map, Value};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::frontdesk::aliases::cargo_home_of;
use crate::seams::{Ctx, RunCode};
use crate::toolfacts::run::{exe_leaf, run_bounded};
use crate::voice::lines;

/// What the fast path did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastInstall {
    /// Not an `install --path` the fast path handles: run `cargo install`.
    NotApplicable,
    /// Handled; the command's exit code.
    Done(RunCode),
}

/// How long `cargo metadata` and `rustc -vV` may take.
const PROBE_WAIT_SECS: u64 = 120;

/// Cargo's exit code for a failed command, used when the tracking files cannot be written.
const CARGO_FAILURE_CODE: i32 = 101;

/// `words` are the arguments after `install`. `cargo` and `env` are the resolved Cargo and
/// the environment it receives. `build` runs `cargo build <words>` through the full front
/// end (depot, retries, summary) and returns its exit code.
pub fn try_fast_install(
    ctx: &Ctx,
    words: &[OsString],
    cargo: &Path,
    env: &ConductorEnv,
    build: &mut dyn FnMut(&[OsString]) -> RunCode,
) -> FastInstall {
    if ctx.knobs.fast_install_off {
        return FastInstall::NotApplicable;
    }
    let Some(ask) = InstallAsk::from_words(words) else {
        return FastInstall::NotApplicable;
    };
    let Ok(pkg_home) = std::fs::canonicalize(ctx.cwd.join(&ask.path)) else {
        return FastInstall::NotApplicable;
    };
    let Some(meta) = metadata_of(cargo, env, &pkg_home) else {
        return FastInstall::NotApplicable;
    };
    let Some(pkg) = PackageFacts::pick_from(&meta, &pkg_home) else {
        return FastInstall::NotApplicable;
    };
    let Some(bins) = pkg.chosen_bins(&ask) else {
        return FastInstall::NotApplicable;
    };
    let Some(root) = install_base_of(&ask, env, &ctx.cwd) else {
        return FastInstall::NotApplicable;
    };
    let Some(ledger) = InstallLedger::load(&root) else {
        return FastInstall::NotApplicable;
    };
    let source = path_source_of(&pkg_home);
    let Some(plan) = ledger.plan(&pkg, &source, &bins, ask.force) else {
        return FastInstall::NotApplicable;
    };
    let bin_dir = root.join("bin");
    let untracked_in_the_way = bins.iter().any(|bin| {
        !plan.previous_bins.contains(bin) && !plan.taken_over.contains(bin) && bin_dir.join(exe_leaf(bin)).exists()
    });
    if untracked_in_the_way && !ask.force {
        return FastInstall::NotApplicable;
    }

    let code = build(&ask.build_words(&pkg, &bins));
    if code != RunCode::OK {
        return FastInstall::Done(code);
    }

    let shelf = pkg.yard.join(ask.shelf_name());
    let Some(staged) = stage_bins(&shelf, &bin_dir, &bins) else {
        return FastInstall::NotApplicable;
    };
    for (bin, twin) in &staged {
        let dest = bin_dir.join(exe_leaf(bin));
        if let Err(e) = put_in_place(twin, &dest) {
            for (_, left) in &staged {
                let _ = std::fs::remove_file(left);
            }
            ctx.voice.error(&format!("could not install {bin} to {}: {e}", dest.display()), None);
            return FastInstall::Done(RunCode(CARGO_FAILURE_CODE));
        }
        if !ask.quiet {
            let pair = match &plan.previous_version {
                Some(old) if plan.previous_bins.contains(bin) => {
                    lines::status_fast_replaced(bin, &dest, &pkg.name, old, &pkg.version)
                }
                _ => lines::status_fast_installed(bin, &dest, &pkg.name, &pkg.version),
            };
            ctx.voice.status_pair(pair);
        }
    }
    for bin in &plan.stale {
        let dest = bin_dir.join(exe_leaf(bin));
        if std::fs::remove_file(&dest).is_ok() && !ask.quiet {
            ctx.voice.status_pair(lines::status_fast_removed(bin, &dest, &pkg.name));
        }
    }

    let entry = plan.json_entry(&ask, &compiler_banner_of(cargo, env));
    if let Err(e) = ledger.commit(&root, &plan, entry) {
        ctx.voice.error(&format!("could not update the install records in {}: {e}", root.display()), None);
        return FastInstall::Done(RunCode(CARGO_FAILURE_CODE));
    }
    if !ask.quiet && !path_reaches(&bin_dir, env) && ctx.voice.once("fast-install-path") {
        ctx.voice.say_warn(&lines::install_path_warning(&bin_dir));
    }
    FastInstall::Done(RunCode::OK)
}

// ---------------------------------------------------------------------------------------
// The words after `install`
// ---------------------------------------------------------------------------------------

/// What `install --path` was asked to do. Only flags the fast path can honour are accepted.
#[derive(Debug, Default, PartialEq, Eq)]
struct InstallAsk {
    path: PathBuf,
    root: Option<PathBuf>,
    force: bool,
    bins: Vec<String>,
    all_bins: bool,
    features: Vec<String>,
    all_features: bool,
    no_default_features: bool,
    profile: Option<String>,
    debug: bool,
    jobs: Option<String>,
    /// Flags passed to `cargo build` unchanged (`--locked`, `--offline`, `--frozen`, `-v`, `--color X`).
    carried: Vec<String>,
    quiet: bool,
}

impl InstallAsk {
    /// `None` when the words are not an `install --path` the fast path understands.
    fn from_words(words: &[OsString]) -> Option<InstallAsk> {
        let mut ask = InstallAsk::default();
        let mut path = None;
        let mut texts = Vec::with_capacity(words.len());
        for word in words {
            texts.push(word.to_str()?.to_string());
        }
        let mut rest = texts.into_iter();
        while let Some(word) = rest.next() {
            let (flag, inline) = match word.split_once('=') {
                Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
                _ => (word.clone(), None),
            };
            let mut value = |inline: Option<String>| inline.or_else(|| rest.next());
            match flag.as_str() {
                "--path" => {
                    if path.is_some() {
                        return None;
                    }
                    path = Some(PathBuf::from(value(inline)?));
                }
                "--root" => ask.root = Some(PathBuf::from(value(inline)?)),
                "--bin" => ask.bins.push(value(inline)?),
                "--features" | "-F" => ask.features.extend(feature_list(&value(inline)?)),
                "--profile" => ask.profile = Some(value(inline)?),
                "--jobs" | "-j" => ask.jobs = Some(value(inline)?),
                "--color" => {
                    let when = value(inline)?;
                    ask.carried.extend(["--color".to_string(), when]);
                }
                _ if inline.is_some() => return None,
                "--force" | "-f" => ask.force = true,
                "--bins" => ask.all_bins = true,
                "--all-features" => ask.all_features = true,
                "--no-default-features" => ask.no_default_features = true,
                "--debug" => ask.debug = true,
                "--quiet" | "-q" => ask.quiet = true,
                "--locked" | "--offline" | "--frozen" | "--verbose" | "-v" | "-vv" => ask.carried.push(word),
                _ => match word.strip_prefix("-j") {
                    Some(n) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => ask.jobs = Some(n.to_string()),
                    _ => match word.strip_prefix("-F") {
                        Some(list) if !list.is_empty() => ask.features.extend(feature_list(list)),
                        _ => return None,
                    },
                },
            }
        }
        ask.path = path?;
        if ask.debug && ask.profile.is_some() {
            return None;
        }
        Some(ask)
    }

    /// The profile directory inside the yard that the build writes to.
    fn shelf_name(&self) -> String {
        match self.profile.as_deref() {
            _ if self.debug => "debug".to_string(),
            None | Some("release") | Some("bench") => "release".to_string(),
            Some("dev") | Some("test") => "debug".to_string(),
            Some(custom) => custom.to_string(),
        }
    }

    /// The profile name Cargo records in `.crates2.json`.
    fn profile_label(&self) -> String {
        match self.profile.as_deref() {
            _ if self.debug => "dev".to_string(),
            None => "release".to_string(),
            Some(named) => named.to_string(),
        }
    }

    /// The `cargo build` words that produce exactly the binaries `install` would.
    fn build_words(&self, pkg: &PackageFacts, bins: &[String]) -> Vec<OsString> {
        let mut out: Vec<OsString> = vec!["--manifest-path".into(), pkg.manifest.clone().into_os_string()];
        match (&self.profile, self.debug) {
            (_, true) => {}
            (Some(named), false) => out.extend(["--profile".into(), named.into()]),
            (None, false) => out.push("--release".into()),
        }
        for bin in bins {
            out.extend(["--bin".into(), bin.into()]);
        }
        if !self.features.is_empty() {
            out.extend(["--features".into(), self.features.join(",").into()]);
        }
        if self.all_features {
            out.push("--all-features".into());
        }
        if self.no_default_features {
            out.push("--no-default-features".into());
        }
        if let Some(jobs) = &self.jobs {
            out.extend(["--jobs".into(), jobs.into()]);
        }
        out.extend(self.carried.iter().map(OsString::from));
        if self.quiet {
            out.push("--quiet".into());
        }
        out
    }
}

/// `a,b c` → `["a", "b", "c"]`.
fn feature_list(text: &str) -> Vec<String> {
    text.split([',', ' ']).filter(|f| !f.is_empty()).map(str::to_string).collect()
}

// ---------------------------------------------------------------------------------------
// The package, from `cargo metadata`
// ---------------------------------------------------------------------------------------

/// `cargo metadata --no-deps` for the package at `pkg_home`, with Cargo's environment.
fn metadata_of(cargo: &Path, env: &ConductorEnv, pkg_home: &Path) -> Option<Value> {
    let mut cmd = Command::new(cargo);
    env.apply(&mut cmd);
    cmd.current_dir(pkg_home)
        .args(["metadata", "--format-version", "1", "--no-deps", "--manifest-path"])
        .arg(pkg_home.join("Cargo.toml"));
    let out = run_bounded(&mut cmd, Duration::from_secs(PROBE_WAIT_SECS)).ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice(&out.stdout).ok()
}

/// The facts about the package being installed.
#[derive(Debug, PartialEq, Eq)]
struct PackageFacts {
    name: String,
    version: String,
    manifest: PathBuf,
    /// The yard the build writes to.
    yard: PathBuf,
    /// Every binary target with its `required-features`.
    bin_targets: BTreeMap<String, Vec<String>>,
    /// The package's `[features]` table.
    feature_table: BTreeMap<String, Vec<String>>,
}

impl PackageFacts {
    /// The package whose manifest sits in `pkg_home`.
    fn pick_from(meta: &Value, pkg_home: &Path) -> Option<PackageFacts> {
        let yard = PathBuf::from(meta.get("target_directory")?.as_str()?);
        let is_pkg_home = |dir: &Path| dir == pkg_home || dir.canonicalize().is_ok_and(|real| real == pkg_home);
        let pkg = meta.get("packages")?.as_array()?.iter().find(|candidate| {
            let manifest = candidate["manifest_path"].as_str().map(Path::new);
            manifest.and_then(Path::parent).is_some_and(is_pkg_home)
        })?;
        // The string elements of an optional JSON array (anything else counts as empty).
        let strings = |v: Option<&Value>| -> Vec<String> {
            v.and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(String::from).collect()
        };
        let mut bin_targets = BTreeMap::new();
        for target in pkg.get("targets")?.as_array()? {
            if strings(target.get("kind")).iter().any(|k| k == "bin") {
                let name = target.get("name")?.as_str()?.to_string();
                bin_targets.insert(name, strings(target.get("required-features")));
            }
        }
        let feature_table = pkg
            .get("features")
            .and_then(Value::as_object)
            .map(|t| t.iter().map(|(k, v)| (k.clone(), strings(Some(v)))).collect())
            .unwrap_or_default();
        Some(PackageFacts {
            name: pkg.get("name")?.as_str()?.to_string(),
            version: pkg.get("version")?.as_str()?.to_string(),
            manifest: PathBuf::from(pkg.get("manifest_path")?.as_str()?),
            yard,
            bin_targets,
            feature_table,
        })
    }

    /// The binaries `install` would build, sorted; `None` when that cannot be told for sure.
    fn chosen_bins(&self, ask: &InstallAsk) -> Option<Vec<String>> {
        if !ask.bins.is_empty() && !ask.all_bins {
            let mut picked: Vec<String> = ask.bins.clone();
            picked.sort();
            picked.dedup();
            return picked.iter().all(|b| self.bin_targets.contains_key(b)).then_some(picked);
        }
        let enabled = self.enabled_features(ask)?;
        let mut picked = Vec::new();
        for (name, needs) in &self.bin_targets {
            if needs.iter().any(|f| f.contains('/')) {
                return None;
            }
            if needs.iter().all(|f| enabled.contains(f)) {
                picked.push(name.clone());
            }
        }
        (!picked.is_empty()).then_some(picked)
    }

    /// The package's own features that end up on.
    fn enabled_features(&self, ask: &InstallAsk) -> Option<BTreeSet<String>> {
        if ask.all_features {
            return Some(self.feature_table.keys().cloned().collect());
        }
        let own_prefix = format!("{}/", self.name);
        let mut todo: Vec<String> = Vec::new();
        for feature in &ask.features {
            let feature = feature.strip_prefix(&own_prefix).unwrap_or(feature);
            if feature.contains('/') {
                continue;
            }
            if !self.feature_table.contains_key(feature) {
                return None;
            }
            todo.push(feature.to_string());
        }
        if !ask.no_default_features && self.feature_table.contains_key("default") {
            todo.push("default".to_string());
        }
        let mut on = BTreeSet::new();
        while let Some(feature) = todo.pop() {
            if !on.insert(feature.clone()) {
                continue;
            }
            for implied in self.feature_table.get(&feature).into_iter().flatten() {
                if self.feature_table.contains_key(implied) {
                    todo.push(implied.clone());
                }
            }
        }
        Some(on)
    }
}

/// Cargo's source ID text for a path package: `path+file://<absolute path as a URL>`.
fn path_source_of(pkg_home: &Path) -> String {
    let text = pkg_home.to_string_lossy();
    let text = text.strip_prefix(r"\\?\").unwrap_or(&text).replace('\\', "/");
    let rooted = if text.starts_with('/') { text } else { format!("/{text}") };
    let mut url = String::from("path+file://");
    for byte in rooted.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~/!$&'()*+,;=:@".contains(&byte) {
            url.push(byte as char);
        } else {
            url.push_str(&format!("%{byte:02X}"));
        }
    }
    url
}

/// `rustc -vV` of the compiler Cargo uses, for `.crates2.json`; empty when it cannot be run.
fn compiler_banner_of(cargo: &Path, env: &ConductorEnv) -> String {
    let rustc = match env.present_value(names::RUSTC) {
        Some(explicit) => PathBuf::from(explicit),
        None => {
            let beside = cargo.with_file_name(exe_leaf("rustc"));
            if beside.is_file() { beside } else { PathBuf::from("rustc") }
        }
    };
    let mut cmd = Command::new(rustc);
    env.apply(&mut cmd);
    cmd.arg("-vV");
    match run_bounded(&mut cmd, Duration::from_secs(PROBE_WAIT_SECS)) {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).into_owned(),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------------------
// The install root
// ---------------------------------------------------------------------------------------

/// `--root`, then `CARGO_INSTALL_ROOT`, then `install.root` from Cargo config, then `CARGO_HOME`.
fn install_base_of(ask: &InstallAsk, env: &ConductorEnv, cwd: &Path) -> Option<PathBuf> {
    if let Some(root) = &ask.root {
        return Some(cwd.join(root));
    }
    if let Some(root) = env.present_value("CARGO_INSTALL_ROOT") {
        return Some(cwd.join(root));
    }
    let home = cargo_home_of(env);
    let mut configs = Vec::new();
    for dir in cwd.ancestors() {
        configs.push(dir.join(".cargo").join("config.toml"));
        configs.push(dir.join(".cargo").join("config"));
    }
    if let Some(home) = &home {
        configs.push(home.join("config.toml"));
        configs.push(home.join("config"));
    }
    for file in configs {
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        let doc = text.parse::<toml_edit::DocumentMut>().ok()?;
        if let Some(root) = doc.get("install").and_then(|i| i.get("root")) {
            let root = PathBuf::from(root.as_str()?);
            let base = file.parent().and_then(Path::parent).unwrap_or(cwd);
            return Some(base.join(root));
        }
    }
    home.map(|h| cwd.join(h))
}

/// True when `dir` is one of `PATH`'s entries.
fn path_reaches(dir: &Path, env: &ConductorEnv) -> bool {
    let Some(path_var) = env.get(names::PATH) else {
        return false;
    };
    let wanted = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    std::env::split_paths(path_var)
        .any(|entry| entry == dir || std::fs::canonicalize(&entry).is_ok_and(|e| e == wanted))
}

// ---------------------------------------------------------------------------------------
// Copying the binaries
// ---------------------------------------------------------------------------------------

/// Copies every binary next to its destination under a temporary name. `None` (with
/// nothing left behind) when one is missing or cannot be copied.
fn stage_bins(shelf: &Path, bin_dir: &Path, bins: &[String]) -> Option<Vec<(String, PathBuf)>> {
    std::fs::create_dir_all(bin_dir).ok()?;
    let mut staged = Vec::with_capacity(bins.len());
    for bin in bins {
        let dest = bin_dir.join(exe_leaf(bin));
        let twin = whizzler_depot::scratch_twin(&dest);
        if whizzler_depot::bytecopy_into(&shelf.join(exe_leaf(bin)), &twin).is_err() {
            for (_, left) in &staged {
                let _ = std::fs::remove_file(left);
            }
            return None;
        }
        staged.push((bin.clone(), twin));
    }
    Some(staged)
}

/// Renames `twin` over `dest`. On Windows a running `dest` cannot be replaced, but it can be
/// renamed: it is moved aside first and removed when possible.
fn put_in_place(twin: &Path, dest: &Path) -> std::io::Result<()> {
    if cfg!(windows) && dest.exists() {
        let aside = whizzler_depot::scratch_twin(dest);
        std::fs::rename(dest, &aside)?;
        if let Err(e) = std::fs::rename(twin, dest) {
            let _ = std::fs::rename(&aside, dest);
            return Err(e);
        }
        let _ = std::fs::remove_file(&aside);
        return Ok(());
    }
    std::fs::rename(twin, dest)
}

// ---------------------------------------------------------------------------------------
// Cargo's tracking files
// ---------------------------------------------------------------------------------------

const TOML_LEDGER_LEAF: &str = ".crates.toml";
const JSON_LEDGER_LEAF: &str = ".crates2.json";

/// The contents of `.crates.toml` (`[v1]`) and `.crates2.json` under an install root.
#[derive(Debug, Default, PartialEq)]
struct InstallLedger {
    /// `"<pkg> <version> (<source>)"` → installed binaries.
    listed: BTreeMap<String, Vec<String>>,
    /// The whole `.crates2.json` document.
    detail: Map<String, Value>,
}

/// What installing one package changes in the ledger.
#[derive(Debug, Default, PartialEq, Eq)]
struct LedgerPlan {
    /// The `.crates.toml` table after the install.
    listed: BTreeMap<String, Vec<String>>,
    /// This package's key.
    key: String,
    /// The version recorded before, for the same package and source.
    previous_version: Option<String>,
    /// The binaries recorded before for this package and source.
    previous_bins: BTreeSet<String>,
    /// Binaries recorded under another package and taken over (`--force`).
    taken_over: BTreeSet<String>,
    /// Binaries recorded before that the package no longer has.
    stale: Vec<String>,
}

/// Splits `"<pkg> <version> (<source>)"`.
fn split_ledger_key(key: &str) -> Option<(&str, &str, &str)> {
    let (name, rest) = key.split_once(' ')?;
    let (version, source) = rest.split_once(" (")?;
    Some((name, version, source.strip_suffix(')')?))
}

/// The `[v1]` table of a `.crates.toml` text.
fn read_toml_ledger(text: &str) -> Option<BTreeMap<String, Vec<String>>> {
    let doc = text.parse::<toml_edit::DocumentMut>().ok()?;
    let mut listed = BTreeMap::new();
    let Some(table) = doc.get("v1") else {
        return Some(listed);
    };
    for (key, item) in table.as_table_like()?.iter() {
        let bins = item.as_array()?.iter().map(|b| b.as_str().map(str::to_string)).collect::<Option<Vec<_>>>()?;
        listed.insert(key.to_string(), bins);
    }
    Some(listed)
}

/// `.crates.toml` text: `[v1]` and one line per package, keys sorted.
fn render_toml_ledger(listed: &BTreeMap<String, Vec<String>>) -> String {
    let rows = listed.iter().map(|(key, bins)| {
        let bins = bins.iter().map(|bin| toml_quoted(bin)).collect::<Vec<_>>().join(", ");
        format!("{} = [{bins}]\n", toml_quoted(key))
    });
    std::iter::once(String::from("[v1]\n")).chain(rows).collect()
}

/// Characters a TOML basic string writes as a backslash and one letter.
const TOML_SHORT_ESCAPES: [(char, char); 5] = [('"', '"'), ('\\', '\\'), ('\n', 'n'), ('\t', 't'), ('\r', 'r')];

/// A TOML basic string.
fn toml_quoted(text: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        if let Some(&(_, letter)) = TOML_SHORT_ESCAPES.iter().find(|(raw, _)| *raw == c) {
            out.push('\\');
            out.push(letter);
        } else if c.is_control() {
            let _ = write!(out, "\\u{:04X}", u32::from(c));
        } else {
            out.push(c);
        }
    }
    out.push('"');
    out
}

impl InstallLedger {
    /// Reads both files under `root`; missing files are empty. `None` when one is unreadable.
    fn load(root: &Path) -> Option<InstallLedger> {
        let listed = match std::fs::read_to_string(root.join(TOML_LEDGER_LEAF)) {
            Ok(text) => read_toml_ledger(&text)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(_) => return None,
        };
        let detail = match std::fs::read(root.join(JSON_LEDGER_LEAF)) {
            Ok(bytes) => match serde_json::from_slice::<Value>(&bytes).ok()? {
                Value::Object(map) => map,
                _ => return None,
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Map::new(),
            Err(_) => return None,
        };
        Some(InstallLedger { listed, detail })
    }

    /// Plans recording `bins` of `pkg` from `source`. `None` when a binary belongs to another
    /// package and `force` is off (Cargo refuses that).
    fn plan(&self, pkg: &PackageFacts, source: &str, bins: &[String], force: bool) -> Option<LedgerPlan> {
        let mut plan = LedgerPlan { key: format!("{} {} ({source})", pkg.name, pkg.version), ..LedgerPlan::default() };
        for (key, listed_bins) in &self.listed {
            match split_ledger_key(key) {
                Some((name, version, src)) if name == pkg.name && src == source => {
                    plan.previous_version.get_or_insert_with(|| version.to_string());
                    plan.previous_bins.extend(listed_bins.iter().cloned());
                }
                _ => {
                    let kept: Vec<String> = listed_bins.iter().filter(|b| !bins.contains(b)).cloned().collect();
                    if kept.len() != listed_bins.len() {
                        if !force {
                            return None;
                        }
                        plan.taken_over.extend(listed_bins.iter().filter(|b| bins.contains(b)).cloned());
                    }
                    if !kept.is_empty() {
                        plan.listed.insert(key.clone(), kept);
                    }
                }
            }
        }
        plan.stale = plan.previous_bins.iter().filter(|b| !pkg.bin_targets.contains_key(*b)).cloned().collect();
        let mut ours: BTreeSet<String> = bins.iter().cloned().collect();
        ours.extend(plan.previous_bins.iter().filter(|b| pkg.bin_targets.contains_key(*b)).cloned());
        plan.listed.insert(plan.key.clone(), ours.into_iter().collect());
        Some(plan)
    }

    /// Writes both files: `.crates.toml` by hand, `.crates2.json` with the other packages'
    /// entries kept (only their binary lists follow the plan) and `entry` for this package.
    fn commit(&self, root: &Path, plan: &LedgerPlan, entry: Value) -> std::io::Result<()> {
        let detail = self.merged_detail(plan, entry);
        let json = serde_json::to_vec(&Value::Object(detail)).map_err(std::io::Error::other)?;
        replace_file(&root.join(TOML_LEDGER_LEAF), render_toml_ledger(&plan.listed).as_bytes())?;
        replace_file(&root.join(JSON_LEDGER_LEAF), &json)
    }

    /// The `.crates2.json` document after the install.
    fn merged_detail(&self, plan: &LedgerPlan, entry: Value) -> Map<String, Value> {
        let mut detail = self.detail.clone();
        let old = match detail.remove("installs") {
            Some(Value::Object(map)) => map,
            _ => Map::new(),
        };
        let mut installs = Map::new();
        for (key, bins) in &plan.listed {
            let mut record = if *key == plan.key {
                entry.clone()
            } else {
                old.get(key).cloned().unwrap_or_else(|| bare_record("release", ""))
            };
            if let Value::Object(fields) = &mut record {
                fields.insert("bins".into(), Value::from(bins.clone()));
            }
            installs.insert(key.clone(), record);
        }
        detail.insert("installs".into(), Value::Object(installs));
        detail
    }
}

impl LedgerPlan {
    /// This package's `.crates2.json` record.
    fn json_entry(&self, ask: &InstallAsk, banner: &str) -> Value {
        let mut record = bare_record(&ask.profile_label(), banner);
        if let Value::Object(fields) = &mut record {
            let features: BTreeSet<&String> = ask.features.iter().collect();
            fields.insert("features".into(), Value::from(features.into_iter().cloned().collect::<Vec<_>>()));
            fields.insert("all_features".into(), Value::Bool(ask.all_features));
            fields.insert("no_default_features".into(), Value::Bool(ask.no_default_features));
            fields.insert("target".into(), Value::from(crate::toolfacts::host_triple()));
        }
        record
    }
}

/// A `.crates2.json` install record with no features.
fn bare_record(profile: &str, banner: &str) -> Value {
    let mut fields = Map::new();
    fields.insert("version_req".into(), Value::Null);
    fields.insert("bins".into(), Value::Array(Vec::new()));
    fields.insert("features".into(), Value::Array(Vec::new()));
    fields.insert("all_features".into(), Value::Bool(false));
    fields.insert("no_default_features".into(), Value::Bool(false));
    fields.insert("profile".into(), Value::from(profile));
    fields.insert("target".into(), Value::Null);
    fields.insert("rustc".into(), if banner.is_empty() { Value::Null } else { Value::from(banner) });
    Value::Object(fields)
}

/// Writes `bytes` to a temporary file next to `path` and renames it over `path`.
fn replace_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let twin = whizzler_depot::scratch_twin(path);
    let placed = write_new_synced(&twin, bytes).and_then(|()| std::fs::rename(&twin, path));
    if placed.is_err() {
        std::fs::remove_file(&twin).ok();
    }
    placed
}

/// Creates `path` (which must not exist), writes `bytes` and syncs them to disk.
fn write_new_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create_new(path)?;
    std::io::Write::write_all(&mut file, bytes)?;
    file.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(list: &[&str]) -> Vec<OsString> {
        list.iter().copied().map(OsString::from).collect()
    }

    fn scratch(tag: &str) -> PathBuf {
        crate::chores::burrow::scratch_den(&format!("fastinst-{tag}")).canonicalize().unwrap()
    }

    #[test]
    fn toml_quoting_escapes_specials_and_controls() {
        assert_eq!(toml_quoted("plain é"), "\"plain é\"");
        assert_eq!(toml_quoted("a\"b\\c\nd\te\rf"), r#""a\"b\\c\nd\te\rf""#);
        assert_eq!(toml_quoted("\u{1}\u{7f}\u{9f}"), r#""\u0001\u007F\u009F""#);
    }

    fn facts(bins: &[(&str, &[&str])], features: &[(&str, &[&str])]) -> PackageFacts {
        let owned = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        PackageFacts {
            name: "demo".into(),
            version: "0.2.0".into(),
            manifest: PathBuf::from("/w/demo/Cargo.toml"),
            yard: PathBuf::from("/w/target"),
            bin_targets: bins.iter().map(|(n, f)| (n.to_string(), owned(f))).collect(),
            feature_table: features.iter().map(|(n, f)| (n.to_string(), owned(f))).collect(),
        }
    }

    #[test]
    fn install_words_accept_only_path_installs() {
        let ask = InstallAsk::from_words(&words(&[
            "--path",
            "app",
            "--locked",
            "-F",
            "a,b",
            "--bin=tool",
            "-j8",
            "--root",
            "/r",
            "-f",
            "--profile",
            "fast",
        ]))
        .unwrap();
        assert_eq!(ask.path, PathBuf::from("app"));
        assert_eq!(ask.features, vec!["a", "b"]);
        assert_eq!(ask.bins, vec!["tool"]);
        assert_eq!(ask.jobs.as_deref(), Some("8"));
        assert_eq!(ask.root, Some(PathBuf::from("/r")));
        assert!(ask.force);
        assert_eq!(ask.carried, vec!["--locked"]);
        assert_eq!(ask.shelf_name(), "fast");

        assert_eq!(InstallAsk::from_words(&words(&["ripgrep"])), None);
        assert_eq!(InstallAsk::from_words(&words(&["--path", "a", "--target", "x"])), None);
        assert_eq!(InstallAsk::from_words(&words(&["--locked"])), None);
        assert_eq!(InstallAsk::from_words(&words(&["--path", "a", "--path", "b"])), None);
        assert_eq!(InstallAsk::from_words(&words(&["--path", "a", "--debug", "--profile", "dev"])), None);
        assert_eq!(InstallAsk::from_words(&words(&["--path"])), None);
        assert_eq!(InstallAsk::from_words(&words(&["--path", "a", "--force=yes"])), None);

        let debug = InstallAsk::from_words(&words(&["--path=a", "--debug", "-q"])).unwrap();
        assert_eq!((debug.shelf_name().as_str(), debug.profile_label().as_str()), ("debug", "dev"));
        assert!(debug.quiet);
    }

    #[test]
    fn build_words_mirror_the_install_choice() {
        let pkg = facts(&[("tool", &[])], &[]);
        let ask = InstallAsk::from_words(&words(&["--path", ".", "--features", "x y", "--offline", "-q"])).unwrap();
        let built = ask.build_words(&pkg, &["tool".to_string()]);
        assert_eq!(
            built,
            words(&[
                "--manifest-path",
                "/w/demo/Cargo.toml",
                "--release",
                "--bin",
                "tool",
                "--features",
                "x,y",
                "--offline",
                "--quiet",
            ])
        );
        let dev = InstallAsk::from_words(&words(&["--path", ".", "--debug"])).unwrap();
        assert!(!dev.build_words(&pkg, &[]).iter().any(|w| w == "--release"));
    }

    #[test]
    fn bins_follow_required_features() {
        let pkg = facts(
            &[("plain", &[]), ("fancy", &["extra"]), ("odd", &["gui"])],
            &[("default", &["base"]), ("base", &["extra"]), ("extra", &[]), ("gui", &["dep:eframe"])],
        );
        let all = |w: &[&str]| pkg.chosen_bins(&InstallAsk::from_words(&words(w)).unwrap());
        assert_eq!(all(&["--path", "."]), Some(vec!["fancy".to_string(), "plain".to_string()]));
        assert_eq!(all(&["--path", ".", "--no-default-features"]), Some(vec!["plain".to_string()]));
        assert_eq!(
            all(&["--path", ".", "--no-default-features", "-F", "demo/gui"]),
            Some(vec!["odd".into(), "plain".into()])
        );
        assert_eq!(all(&["--path", ".", "--all-features"]).map(|b| b.len()), Some(3));
        assert_eq!(all(&["--path", ".", "--bin", "odd"]), Some(vec!["odd".to_string()]));
        assert_eq!(all(&["--path", ".", "--bin", "missing"]), None);
        assert_eq!(all(&["--path", ".", "-F", "unknown"]), None);
        let scoped = facts(&[("t", &["serde/std"])], &[]);
        assert_eq!(scoped.chosen_bins(&InstallAsk::from_words(&words(&["--path", "."])).unwrap()), None);
    }

    #[test]
    fn package_facts_come_from_metadata() {
        let meta = serde_json::json!({
            "target_directory": "/w/target",
            "packages": [
                {"name": "other", "version": "1.0.0", "manifest_path": "/w/other/Cargo.toml", "targets": [], "features": {}},
                {"name": "demo", "version": "0.2.0", "manifest_path": "/w/demo/Cargo.toml",
                 "features": {"extra": []},
                 "targets": [
                    {"name": "demo", "kind": ["lib"]},
                    {"name": "tool", "kind": ["bin"]},
                    {"name": "fancy", "kind": ["bin"], "required-features": ["extra"]}
                 ]}
            ]
        });
        let pkg = PackageFacts::pick_from(&meta, Path::new("/w/demo")).unwrap();
        assert_eq!(pkg, facts(&[("tool", &[]), ("fancy", &["extra"])], &[("extra", &[])]));
        assert_eq!(PackageFacts::pick_from(&meta, Path::new("/w/none")), None);
    }

    #[test]
    fn path_sources_are_file_urls() {
        if cfg!(unix) {
            assert_eq!(path_source_of(Path::new("/home/me/my app")), "path+file:///home/me/my%20app");
        } else {
            assert_eq!(path_source_of(Path::new(r"\\?\C:\work\app")), "path+file:///C:/work/app");
        }
    }

    #[test]
    fn toml_ledger_round_trips_sorted_and_quoted() {
        let mut listed = BTreeMap::new();
        listed.insert(
            "zed 1.0.0 (registry+https://github.com/rust-lang/crates.io-index)".to_string(),
            vec!["zed".to_string()],
        );
        listed.insert("a\"b 0.1.0 (path+file:///x)".to_string(), vec!["one".to_string(), "two".to_string()]);
        let text = render_toml_ledger(&listed);
        assert_eq!(
            text,
            "[v1]\n\"a\\\"b 0.1.0 (path+file:///x)\" = [\"one\", \"two\"]\n\"zed 1.0.0 (registry+https://github.com/rust-lang/crates.io-index)\" = [\"zed\"]\n"
        );
        assert_eq!(read_toml_ledger(&text), Some(listed));
        assert_eq!(read_toml_ledger(""), Some(BTreeMap::new()));
        assert_eq!(read_toml_ledger("[v1]\nx = 3\n"), None);
    }

    #[test]
    fn ledger_plan_replaces_takes_over_and_drops_stale() {
        let src = "path+file:///w/demo";
        let pkg = facts(&[("tool", &[]), ("aux", &[]), ("kept", &[])], &[]);
        let mut ledger = InstallLedger::default();
        ledger.listed.insert(format!("demo 0.1.0 ({src})"), vec!["gone".into(), "kept".into(), "tool".into()]);
        ledger.listed.insert("rival 2.0.0 (path+file:///w/rival)".into(), vec!["aux".into(), "rival".into()]);
        ledger.listed.insert("demo 9.0.0 (path+file:///elsewhere)".into(), vec!["other-demo".into()]);
        let bins = vec!["aux".to_string(), "tool".to_string()];

        assert_eq!(ledger.plan(&pkg, src, &bins, false), None);
        let plan = ledger.plan(&pkg, src, &bins, true).unwrap();
        assert_eq!(plan.previous_version.as_deref(), Some("0.1.0"));
        assert_eq!(plan.stale, vec!["gone".to_string()]);
        assert_eq!(plan.taken_over, BTreeSet::from(["aux".to_string()]));
        let expected: BTreeMap<String, Vec<String>> = [
            (format!("demo 0.2.0 ({src})"), vec!["aux".to_string(), "kept".to_string(), "tool".to_string()]),
            ("demo 9.0.0 (path+file:///elsewhere)".to_string(), vec!["other-demo".to_string()]),
            ("rival 2.0.0 (path+file:///w/rival)".to_string(), vec!["rival".to_string()]),
        ]
        .into_iter()
        .collect();
        assert_eq!(plan.listed, expected);

        let fresh = InstallLedger::default().plan(&pkg, src, &["tool".to_string()], false).unwrap();
        assert_eq!((fresh.previous_version, fresh.stale.len()), (None, 0));
    }

    #[test]
    fn json_ledger_keeps_other_records() {
        let src = "path+file:///w/demo";
        let pkg = facts(&[("tool", &[])], &[]);
        let mut ledger = InstallLedger::default();
        ledger.listed.insert("rival 2.0.0 (x)".into(), vec!["rival".into()]);
        ledger.detail = serde_json::json!({
            "installs": {
                "rival 2.0.0 (x)": {"bins": ["rival", "dropped"], "profile": "release", "custom": 7},
                "ghost 1.0.0 (y)": {"bins": ["ghost"]}
            },
            "future": true
        })
        .as_object()
        .unwrap()
        .clone();
        let plan = ledger.plan(&pkg, src, &["tool".to_string()], false).unwrap();
        let ask = InstallAsk::from_words(&words(&["--path", ".", "-F", "b,a"])).unwrap();
        let merged = Value::Object(ledger.merged_detail(&plan, plan.json_entry(&ask, "rustc 1.0\n")));
        assert_eq!(merged["future"], Value::Bool(true));
        assert_eq!(
            merged["installs"]["rival 2.0.0 (x)"],
            serde_json::json!({"bins": ["rival"], "profile": "release", "custom": 7})
        );
        assert!(merged["installs"].get("ghost 1.0.0 (y)").is_none());
        let ours = &merged["installs"][format!("demo 0.2.0 ({src})").as_str()];
        assert_eq!(ours["bins"], serde_json::json!(["tool"]));
        assert_eq!(ours["features"], serde_json::json!(["a", "b"]));
        assert_eq!(ours["profile"], "release");
        assert_eq!(ours["rustc"], "rustc 1.0\n");
        assert_eq!(ours["version_req"], Value::Null);
    }

    #[test]
    fn install_root_precedence() {
        let dir = scratch("root");
        let home = dir.join("cargo-home");
        let env = |pairs: &[(&str, &Path)]| {
            ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), v.as_os_str().to_os_string())))
        };
        let base = InstallAsk::from_words(&words(&["--path", "."])).unwrap();
        assert_eq!(install_base_of(&base, &env(&[("CARGO_HOME", &home)]), &dir), Some(home.clone()));
        std::fs::create_dir_all(dir.join(".cargo")).unwrap();
        std::fs::write(dir.join(".cargo/config.toml"), "install.root = \"tools\"\n").unwrap();
        assert_eq!(install_base_of(&base, &env(&[("CARGO_HOME", &home)]), &dir), Some(dir.join("tools")));
        let explicit = dir.join("explicit");
        assert_eq!(
            install_base_of(&base, &env(&[("CARGO_HOME", &home), ("CARGO_INSTALL_ROOT", &explicit)]), &dir),
            Some(explicit)
        );
        let flagged = InstallAsk::from_words(&words(&["--path", ".", "--root", "r"])).unwrap();
        assert_eq!(install_base_of(&flagged, &env(&[]), &dir), Some(dir.join("r")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stage_and_place_swap_binaries_atomically() {
        let dir = scratch("swap");
        let shelf = dir.join("shelf");
        std::fs::create_dir_all(&shelf).unwrap();
        std::fs::write(shelf.join(exe_leaf("tool")), b"new").unwrap();
        let bin_dir = dir.join("root/bin");
        assert_eq!(stage_bins(&shelf, &bin_dir, &["tool".into(), "absent".into()]), None);
        assert_eq!(std::fs::read_dir(&bin_dir).unwrap().count(), 0);
        std::fs::write(bin_dir.join(exe_leaf("tool")), b"old").unwrap();
        let staged = stage_bins(&shelf, &bin_dir, &["tool".into()]).unwrap();
        put_in_place(&staged[0].1, &bin_dir.join(exe_leaf("tool"))).unwrap();
        assert_eq!(std::fs::read(bin_dir.join(exe_leaf("tool"))).unwrap(), b"new");
        assert_eq!(std::fs::read_dir(&bin_dir).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn path_install_end_to_end_with_a_stand_in_cargo() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("e2e");
        let pkg_home = dir.join("demo");
        std::fs::create_dir_all(&pkg_home).unwrap();
        std::fs::write(pkg_home.join("Cargo.toml"), "[package]\nname = \"demo\"\n").unwrap();
        let meta = serde_json::json!({
            "target_directory": dir.join("yard"),
            "packages": [{"name": "demo", "version": "0.2.0", "manifest_path": pkg_home.join("Cargo.toml"),
                "features": {}, "targets": [{"name": "tool", "kind": ["bin"]}]}]
        });
        let script = |name: &str, body: &str| {
            let path = dir.join(name);
            std::fs::write(&path, format!("#!/bin/sh\ncat <<'WZEOF'\n{body}\nWZEOF\n")).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        let cargo = script("cargo", &meta.to_string());
        let rustc = script("rustc", "rustc 9.9.9");
        let root = dir.join("root");
        let env = ConductorEnv::seeded_with([
            (OsString::from("RUSTC"), rustc.into_os_string()),
            (OsString::from("CARGO_HOME"), root.clone().into_os_string()),
            (OsString::from("PATH"), OsString::from("/usr/bin:/bin")),
        ]);
        let ctx = Ctx {
            voice: crate::voice::Voice::new(false),
            knobs: crate::envplan::knobs::Knobs::read(&ConductorEnv::seeded_with([])),
            home: dir.join("home"),
            cwd: dir.clone(),
            self_exe: dir.join("whizzler"),
            toolchain_arg: None,
        };
        let shelf = dir.join("yard/release");
        let mut seen = Vec::new();
        let mut build = |w: &[OsString]| {
            seen = w.to_vec();
            std::fs::create_dir_all(&shelf).unwrap();
            std::fs::write(shelf.join("tool"), b"built").unwrap();
            RunCode::OK
        };
        let got = try_fast_install(&ctx, &words(&["--path", "demo", "-q"]), &cargo, &env, &mut build);
        assert_eq!(got, FastInstall::Done(RunCode::OK));
        assert!(seen.iter().any(|w| w == "--release"));
        assert_eq!(std::fs::read(root.join("bin/tool")).unwrap(), b"built");
        let ledger = InstallLedger::load(&root).unwrap();
        let key = format!("demo 0.2.0 ({})", path_source_of(&pkg_home));
        assert_eq!(ledger.listed.get(&key), Some(&vec!["tool".to_string()]));
        assert_eq!(ledger.detail["installs"][key.as_str()]["rustc"], "rustc 9.9.9\n");

        let mut failing = |_: &[OsString]| RunCode(101);
        let got = try_fast_install(&ctx, &words(&["--path", "demo"]), &cargo, &env, &mut failing);
        assert_eq!(got, FastInstall::Done(RunCode(101)));
        let mut unused = |_: &[OsString]| -> RunCode { panic!("must not build") };
        let got = try_fast_install(&ctx, &words(&["--path", "demo", "--target", "x"]), &cargo, &env, &mut unused);
        assert_eq!(got, FastInstall::NotApplicable);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ledger_commit_writes_both_files() {
        let dir = scratch("commit");
        let pkg = facts(&[("tool", &[])], &[]);
        let ledger = InstallLedger::load(&dir).unwrap();
        let plan = ledger.plan(&pkg, "path+file:///w/demo", &["tool".to_string()], false).unwrap();
        let ask = InstallAsk::from_words(&words(&["--path", "."])).unwrap();
        ledger.commit(&dir, &plan, plan.json_entry(&ask, "")).unwrap();
        let again = InstallLedger::load(&dir).unwrap();
        assert_eq!(again.listed, plan.listed);
        assert_eq!(again.detail["installs"]["demo 0.2.0 (path+file:///w/demo)"]["bins"], serde_json::json!(["tool"]));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
