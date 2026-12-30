//! Cache keys (part B; §3.9, D4.4 version tags): the unit key builder with its key
//! log, the variant key, the configuration ID (`setup_print`), LLVM-only marker
//! (veto) names, eager-note (wholelib) names, unit IDs and the LTO cache ID.
//!
//! Every key is a `Sha256::field` chain that starts with a version tag, so fields can
//! never run into each other and an older depot can never answer with other semantics.

pub mod flagfiles;

use std::ffi::OsStr;
use std::path::Path;

use wz_runtime::conductor::env_registry::affects_codegen;
use wz_runtime::conductor::sha256::{Sha256, hex_of};
use whizzler_depot::HexKey;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;

/// Unit key, level 1 (known before compiling).
pub const UNIT_TAG: &str = "whizzler-unit/k1";
/// Unit key, level 2 (the variant: inputs and env-deps seen by the compile).
pub const VARIANT_TAG: &str = "whizzler-unit-variant/k1";
/// Configuration ID.
pub const SETUP_TAG: &str = "whizzler-config/k1";
/// LLVM-only marker names.
pub const VETO_TAG: &str = "whizzler-veto/k1";

/// A key under construction, optionally logging every field for `WHIZZLER_KEYLOG_DIR`.
pub struct Keyer {
    sha: Sha256,
    log: Option<Vec<String>>,
}

impl Keyer {
    pub fn new(tag: &str, logging: bool) -> Keyer {
        let mut sha = Sha256::new();
        sha.field(tag.as_bytes());
        let log = logging.then(|| vec![format!("tag\t{tag}")]);
        Keyer { sha, log }
    }

    /// Adds one labelled field: the label and the bytes are both length-delimited.
    pub fn field(&mut self, label: &str, bytes: impl AsRef<[u8]>) {
        let bytes = bytes.as_ref();
        self.sha.field(label.as_bytes());
        self.sha.field(bytes);
        if let Some(log) = &mut self.log {
            log.push(format!("{label}\t{}\t{}", hex_of(bytes), loggable(bytes)));
        }
    }

    pub fn finish(self) -> (HexKey, Vec<String>) {
        let key = HexKey::from_digest(&self.sha.finish());
        (key, self.log.unwrap_or_default())
    }
}

/// A short printable rendering of a key field for the key log.
fn loggable(bytes: &[u8]) -> String {
    const SHOWN_BYTES: usize = 160;
    let text = String::from_utf8_lossy(&bytes[..bytes.len().min(SHOWN_BYTES)]);
    let mut out: String = text.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    if bytes.len() > SHOWN_BYTES {
        out.push('…');
    }
    out
}

/// Writes one key log (`<dir>/<crate>-<first 16 hex of the key>.keylog`); errors are ignored.
pub fn write_keylog(dir: &Path, krate: &str, key: &HexKey, lines: &[String]) {
    if lines.is_empty() || whizzler_depot::mint_owner_dirs(dir).is_err() {
        return;
    }
    let leaf: String = krate.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect();
    let path = dir.join(format!("{leaf}-{}.keylog", &key.as_str()[..16]));
    let mut text = format!("key\t{key}\n");
    for line in lines {
        text.push_str(line);
        text.push('\n');
    }
    let _ = whizzler_depot::swap_in_owner_note(&path, text.as_bytes());
}

/// The variant key over the recorded inputs and env-deps of one compile.
pub fn variant_key(inputs: &[(String, String)], env: &[(String, Option<String>)]) -> HexKey {
    let mut keyer = Keyer::new(VARIANT_TAG, false);
    for (path, hash) in inputs {
        keyer.field("input", path);
        keyer.field("hash", hash);
    }
    for (name, value) in env {
        keyer.field("env", name);
        match value {
            Some(v) => keyer.field("set", v),
            None => keyer.field("unset", b""),
        }
    }
    keyer.finish().0
}

/// The ID of one cached unit (level 1 plus variant).
const UNIT_IDENT_TAG: &str = "whizzler-unit-id/k1";

/// The ID of a cached unit: level 1 and variant together.
pub fn unit_ident(primary: &HexKey, variant: &HexKey) -> HexKey {
    let mut keyer = Keyer::new(UNIT_IDENT_TAG, false);
    keyer.field("primary", primary.as_str());
    keyer.field("variant", variant.as_str());
    keyer.finish().0
}

/// The plugin's LTO cache ID (rustc identity plus backend ID).
const FUSION_ID_TAG: &str = "whizzler-fusion-id/k1";

/// The backend ID of LLVM-compiled units.
pub const LLVM_ENGINE: &str = "llvm";

/// `__WHIZZLER_LTO_CACHE_ID`: changes whenever rustc or the plugin changes.
pub fn fusion_id(rustc_id: &str, engine_id: &str) -> String {
    let mut keyer = Keyer::new(FUSION_ID_TAG, false);
    keyer.field("rustc", rustc_id);
    keyer.field("engine", engine_id);
    keyer.finish().0.as_str().to_string()
}

/// What the configuration ID is computed from (§3.9.3).
pub struct SetupFacts<'a> {
    pub engine_id: &'a str,
    pub landing_pads: bool,
    pub landing_pads_msvc: bool,
    pub foreign: bool,
    pub macro_epoch: Option<&'a str>,
    pub macro_opt: Option<&'a str>,
    pub tier: Option<&'a str>,
    pub relocate: bool,
    /// The environment Cargo receives: tracked `WHIZZLER_*` values and `*_DEPLOYMENT_TARGET`.
    pub env: &'a ConductorEnv,
}

/// The configuration ID (`__WHIZZLER_CONFIG_ID`). It reads only the facts above, so the
/// cold-target hint, tracing, pruning, the session, scheduler and native-wrapper paths
/// and `PATH` never change it.
pub fn setup_print(facts: &SetupFacts<'_>) -> String {
    let flag = |on: bool| if on { "1" } else { "0" };
    let mut keyer = Keyer::new(SETUP_TAG, false);
    keyer.field("engine", facts.engine_id);
    keyer.field("eh", flag(facts.landing_pads));
    keyer.field("eh-msvc", flag(facts.landing_pads_msvc));
    keyer.field("foreign", flag(facts.foreign));
    keyer.field("macro-epoch", facts.macro_epoch.unwrap_or("-"));
    keyer.field("macro-opt", facts.macro_opt.unwrap_or("-"));
    keyer.field("tier", facts.tier.unwrap_or("-"));
    keyer.field("relocate", flag(facts.relocate));
    for (name, value) in setup_shaping_env(facts.env) {
        keyer.field("env", name);
        keyer.field("value", value);
    }
    keyer.finish().0.as_str().to_string()
}

/// The tracked environment of the configuration ID, sorted by name: registered
/// `AffectsCodegen` `WHIZZLER_*` variables and every `*_DEPLOYMENT_TARGET`.
fn setup_shaping_env(env: &ConductorEnv) -> Vec<(&str, &[u8])> {
    let mut out: Vec<(&str, &[u8])> = env
        .as_pairs()
        .iter()
        .filter_map(|(name, value)| {
            let name = name.to_str()?;
            let keyed = (name.starts_with("WHIZZLER_") && affects_codegen(name))
                || (name.ends_with(names::DEPLOYMENT_TARGET_SUFFIX) && !name.starts_with("__"));
            keyed.then_some((name, value.as_encoded_bytes()))
        })
        .collect();
    out.sort();
    out
}

/// The LLVM-only marker name of one unit: rustc identity, backend ID and the hashed arguments.
pub fn veto_name(rustc_id: &str, engine_id: &str, hashed_args: &[String]) -> HexKey {
    let mut keyer = Keyer::new(VETO_TAG, false);
    keyer.field("rustc", rustc_id);
    keyer.field("engine", engine_id);
    for arg in hashed_args {
        keyer.field("arg", arg);
    }
    keyer.finish().0
}

/// Eager-library note names.
pub const WHOLELIB_TAG: &str = "whizzler-wholelib/k1";

/// The eager-library note name of one project: backend ID and workspace root.
pub fn wholelib_name(engine_id: &str, tree_top: &Path) -> HexKey {
    let mut keyer = Keyer::new(WHOLELIB_TAG, false);
    keyer.field("engine", engine_id);
    keyer.field("tree-top", tree_top.as_os_str().as_encoded_bytes());
    keyer.finish().0
}

// Tags of keys and note names built outside this module.

/// Host-macro note names (D4 file table: `<P>/.wz-hostmacro/<crate>-<hash>.note`).
pub const MACRO_NOTE_TAG: &str = "whizzler-hostmacro/k1";
/// Probe-answer cache keys.
pub const PROBE_MEMO_TAG: &str = "whizzler-probe/k1";

/// The bytes of an OS string for key fields (lossless on every platform).
pub fn os_field(value: &OsStr) -> &[u8] {
    value.as_encoded_bytes()
}

/// One parsed field row from a `.keylog` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeylogField {
    pub label: String,
    pub value_hex: String,
    pub display: String,
}

/// Parsed contents of a `<crate>-<key16>.keylog` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeylogFile {
    pub krate: String,
    pub key: String,
    pub tag: String,
    pub fields: Vec<KeylogField>,
}

/// Root-cause category assigned to a keylog mismatch (`--explain-misses` / `depot explain`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyDiffCategory {
    MovedToolchain,
    RustcUpgrade,
    Rustflags,
    DepChanged,
    SourceEdit,
    EnvChanged,
    ConfigChanged,
    Other,
}

impl KeyDiffCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MovedToolchain => "moved-toolchain",
            Self::RustcUpgrade => "rustc-upgrade",
            Self::Rustflags => "rustflags",
            Self::DepChanged => "dep-changed",
            Self::SourceEdit => "source-edit",
            Self::EnvChanged => "env-changed",
            Self::ConfigChanged => "config-changed",
            Self::Other => "other",
        }
    }
}

/// One field difference between two key logs for the same crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyFieldDiff {
    pub category: KeyDiffCategory,
    pub label: String,
    pub before: Option<String>,
    pub after: Option<String>,
}

/// Structured comparison of two key logs for a crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyDiffReport {
    pub krate: String,
    pub before_key: String,
    pub after_key: String,
    pub primary_reason: KeyDiffCategory,
    pub categories: Vec<KeyDiffCategory>,
    pub diffs: Vec<KeyFieldDiff>,
}

/// Parses a `.keylog` file written by [`write_keylog`].
pub fn parse_keylog(krate: &str, text: &str) -> Option<KeylogFile> {
    let mut lines = text.lines();
    let first = lines.next()?;
    let key = first.strip_prefix("key\t")?.trim().to_string();
    let second = lines.next()?;
    let tag = second.strip_prefix("tag\t")?.trim().to_string();
    let mut fields = Vec::new();
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let mut parts = line.splitn(3, '\t');
        let label = parts.next()?.to_string();
        let value_hex = parts.next()?.to_string();
        let display = parts.next().unwrap_or("").to_string();
        fields.push(KeylogField { label, value_hex, display });
    }
    Some(KeylogFile { krate: krate.to_string(), key, tag, fields })
}

fn looks_like_rustflag_arg(display: &str) -> bool {
    display.starts_with("-C")
        || display.starts_with("--cfg")
        || display.starts_with("-Z")
        || display.starts_with("-W")
        || display.starts_with("-A")
        || display.starts_with("-D")
        || display.starts_with("-F")
        || display.starts_with("--cap-lints")
        || display.starts_with("--remap-path-prefix")
}

fn looks_like_source_arg(display: &str) -> bool {
    display.ends_with(".rs") || display.contains("/src/") || display.contains("\\src\\")
}

fn looks_like_toolchain_path(display: &str) -> bool {
    display.contains("/toolchains/")
        || display.contains("\\toolchains\\")
        || display.contains("rustup")
        || display.contains("sysroot")
        || display.contains("rustc")
}

/// Classifies a single keylog field mismatch into a root-cause category.
fn classify_field_diff(label: &str, before: Option<&str>, after: Option<&str>) -> KeyDiffCategory {
    match label {
        "rustc" => {
            // Distinguish `moved-toolchain` (path-only difference in legacy/k1 logs or sysroot)
            // from an actual `rustc-upgrade` (version/binary digest change).
            match (before, after) {
                (Some(b), Some(a)) if looks_like_toolchain_path(b) && looks_like_toolchain_path(a) => {
                    KeyDiffCategory::MovedToolchain
                }
                _ => KeyDiffCategory::RustcUpgrade,
            }
        }
        "clippy-driver" | "clippy-stamp" => KeyDiffCategory::RustcUpgrade,
        "extern" | "extern-leaf" | "extern-unit" | "extern-sha" | "extern-iface" | "search-archives" | "search-tree" => {
            KeyDiffCategory::DepChanged
        }
        "input" | "hash" => KeyDiffCategory::SourceEdit,
        "injected" | "arg-file" | "arg-file-sha" | "explicit-linker" => KeyDiffCategory::Rustflags,
        "engine" | "tag" | "clippy-config" => KeyDiffCategory::ConfigChanged,
        "env" | "value" | "build-output" | "out-dir-tree" => KeyDiffCategory::EnvChanged,
        "arg" => {
            let sample = after.or(before).unwrap_or("");
            if looks_like_toolchain_path(sample) {
                KeyDiffCategory::MovedToolchain
            } else if looks_like_source_arg(sample) {
                KeyDiffCategory::SourceEdit
            } else if looks_like_rustflag_arg(sample) {
                KeyDiffCategory::Rustflags
            } else {
                KeyDiffCategory::ConfigChanged
            }
        }
        "search" | "cwd" => {
            let sample = after.or(before).unwrap_or("");
            if looks_like_toolchain_path(sample) {
                KeyDiffCategory::MovedToolchain
            } else {
                KeyDiffCategory::ConfigChanged
            }
        }
        _ => KeyDiffCategory::Other,
    }
}

/// Diffs two key logs field-by-field and computes the root-cause miss explanation.
pub fn diff_keylogs(before: &KeylogFile, after: &KeylogFile) -> KeyDiffReport {
    let mut diffs = Vec::new();
    let max_len = before.fields.len().max(after.fields.len());
    // Group occurrences by label so reordering or insertions still produce clean field diffs.
    let mut before_by_label: std::collections::BTreeMap<&str, Vec<&KeylogField>> = std::collections::BTreeMap::new();
    let mut after_by_label: std::collections::BTreeMap<&str, Vec<&KeylogField>> = std::collections::BTreeMap::new();
    for f in &before.fields {
        before_by_label.entry(f.label.as_str()).or_default().push(f);
    }
    for f in &after.fields {
        after_by_label.entry(f.label.as_str()).or_default().push(f);
    }
    let mut labels: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    labels.extend(before_by_label.keys().copied());
    labels.extend(after_by_label.keys().copied());

    for label in labels {
        let b_list = before_by_label.get(label).map(Vec::as_slice).unwrap_or(&[]);
        let a_list = after_by_label.get(label).map(Vec::as_slice).unwrap_or(&[]);
        let b_vals: Vec<(&str, &str)> = b_list.iter().map(|f| (f.value_hex.as_str(), f.display.as_str())).collect();
        let a_vals: Vec<(&str, &str)> = a_list.iter().map(|f| (f.value_hex.as_str(), f.display.as_str())).collect();
        if b_vals == a_vals {
            continue;
        }
        let pair_len = b_list.len().max(a_list.len()).min(max_len.max(1));
        for i in 0..pair_len {
            let b_item = b_list.get(i);
            let a_item = a_list.get(i);
            if b_item.map(|x| x.value_hex.as_str()) == a_item.map(|x| x.value_hex.as_str()) {
                continue;
            }
            let b_disp = b_item.map(|x| x.display.as_str());
            let a_disp = a_item.map(|x| x.display.as_str());
            let category = classify_field_diff(label, b_disp, a_disp);
            diffs.push(KeyFieldDiff {
                category,
                label: label.to_string(),
                before: b_disp.map(str::to_string),
                after: a_disp.map(str::to_string),
            });
        }
    }

    // Detect moved-toolchain when `rustc` key stayed equal (path-free k2) or changed alongside
    // a sysroot/toolchain path shift, while keeping `rustc-upgrade` for genuine rustc changes.
    let mut categories: Vec<KeyDiffCategory> = diffs.iter().map(|d| d.category).collect();
    categories.sort();
    categories.dedup();
    let primary_reason = categories.first().copied().unwrap_or(KeyDiffCategory::Other);
    KeyDiffReport {
        krate: after.krate.clone(),
        before_key: before.key.clone(),
        after_key: after.key.clone(),
        primary_reason,
        categories,
        diffs,
    }
}

/// Reads `<crate>-<16hex>.keylog` files from `dir`, returning the newest file per crate.
pub fn load_keylogs_from_dir(dir: &Path) -> std::collections::BTreeMap<String, KeylogFile> {
    let mut out: std::collections::BTreeMap<String, (std::time::SystemTime, KeylogFile)> =
        std::collections::BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return std::collections::BTreeMap::new();
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some(stem) = name.strip_suffix(".keylog") else { continue };
        let Some((krate, _hex)) = stem.rsplit_once('-') else { continue };
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let Some(parsed) = parse_keylog(krate, &text) else { continue };
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        let replace = out.get(krate).is_none_or(|(prev, _)| mtime >= *prev);
        if replace {
            out.insert(krate.to_string(), (mtime, parsed));
        }
    }
    out.into_iter().map(|(k, (_, v))| (k, v)).collect()
}

/// Compares all matching crates between `before_dir` and `after_dir`, returning one
/// [`KeyDiffReport`] for every crate whose primary key changed.
pub fn diff_keylog_dirs(before_dir: &Path, after_dir: &Path) -> Vec<KeyDiffReport> {
    let before = load_keylogs_from_dir(before_dir);
    let after = load_keylogs_from_dir(after_dir);
    let mut reports = Vec::new();
    for (krate, after_log) in &after {
        if let Some(before_log) = before.get(krate)
            && before_log.key != after_log.key
        {
            reports.push(diff_keylogs(before_log, after_log));
        }
    }
    reports
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
        ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
    }

    fn facts<'a>(env: &'a ConductorEnv) -> SetupFacts<'a> {
        SetupFacts {
            engine_id: "whizzler:abc",
            landing_pads: false,
            landing_pads_msvc: false,
            foreign: false,
            macro_epoch: Some("1"),
            macro_opt: Some("1"),
            tier: Some("0"),
            relocate: true,
            env,
        }
    }

    #[test]
    fn setup_print_ignores_cold_target_trace_session_scheduler_and_path() {
        let base = env_of(&[("PATH", "/a"), ("WHIZZLER_LTO", "auto")]);
        let noisy = env_of(&[
            ("PATH", "/b:/c"),
            ("WHIZZLER_LTO", "auto"),
            ("__WHIZZLER_TREE_FRESH", "1"),
            ("WHIZZLER_REPLAY_TRACE", "1"),
            ("WHIZZLER_DELTA_TRACE", "1"),
            ("WHIZZLER_HOTEDIT_PRUNE_OFF", "1"),
            ("__WHIZZLER_SESSION", "/tmp/s/events.tsv"),
            ("__WHIZZLER_SLOT_DIR", "/h/scheduler"),
            ("__WHIZZLER_NATIVE_WRAPPERS", "/h/cache/cc-alias-x"),
            ("WHIZZLER_TIMINGS_LOG", "/tmp/t.tsv"),
        ]);
        assert_eq!(setup_print(&facts(&base)), setup_print(&facts(&noisy)));
    }

    #[test]
    fn setup_print_follows_codegen_settings() {
        let base = env_of(&[("WHIZZLER_LTO", "auto")]);
        let print = setup_print(&facts(&base));
        assert_eq!(print.len(), 64);
        assert_ne!(print, setup_print(&facts(&env_of(&[("WHIZZLER_LTO", "1")]))));
        assert_ne!(print, setup_print(&facts(&env_of(&[("WHIZZLER_LTO", "auto"), ("WHIZZLER_LAZY_LIBS", "0")]))));
        assert_ne!(print, setup_print(&facts(&env_of(&[("WHIZZLER_LTO", "auto"), ("MACOSX_DEPLOYMENT_TARGET", "12.0")]))));
        let mut other = facts(&base);
        other.engine_id = "llvm";
        assert_ne!(print, setup_print(&other));
        let mut other = facts(&base);
        other.macro_epoch = None;
        assert_ne!(print, setup_print(&other));
        let mut other = facts(&base);
        other.relocate = false;
        assert_ne!(print, setup_print(&other));
    }

    #[test]
    fn setup_print_separates_live_dispatch_from_ordinary_builds() {
        let ordinary = env_of(&[("WHIZZLER_LTO", "auto")]);
        let live = env_of(&[("WHIZZLER_LTO", "auto"), ("WHIZZLER_LIVE_DISPATCH", "1")]);
        let live_true = env_of(&[("WHIZZLER_LTO", "auto"), ("WHIZZLER_LIVE_DISPATCH", "true")]);
        let explicit_off = env_of(&[("WHIZZLER_LTO", "auto"), ("WHIZZLER_LIVE_DISPATCH", "0")]);

        let ordinary_print = setup_print(&facts(&ordinary));
        let live_print = setup_print(&facts(&live));
        let live_true_print = setup_print(&facts(&live_true));
        let off_print = setup_print(&facts(&explicit_off));

        assert_ne!(ordinary_print, live_print);
        assert_ne!(ordinary_print, live_true_print);
        assert_ne!(off_print, live_print);
        assert_ne!(off_print, live_true_print);
        assert_eq!(live_print, setup_print(&facts(&live)));
    }

    #[test]
    fn keyer_fields_are_length_delimited_and_logged() {
        let mut a = Keyer::new(UNIT_TAG, true);
        a.field("arg", "ab");
        a.field("arg", "c");
        let mut b = Keyer::new(UNIT_TAG, false);
        b.field("arg", "a");
        b.field("arg", "bc");
        let (ka, log) = a.finish();
        assert_ne!(ka, b.finish().0);
        assert_eq!(log.len(), 3);
        assert!(log[1].starts_with("arg\t"), "{log:?}");
        let mut c = Keyer::new(VARIANT_TAG, false);
        c.field("arg", "ab");
        c.field("arg", "c");
        assert_ne!(ka, c.finish().0, "the tag is part of the key");
    }

    #[test]
    fn variant_key_distinguishes_unset_from_empty() {
        let inputs = vec![("@@wz:ws@@/src/lib.rs".to_string(), "aa".to_string())];
        let unset = variant_key(&inputs, &[("FOO".to_string(), None)]);
        let empty = variant_key(&inputs, &[("FOO".to_string(), Some(String::new()))]);
        assert_ne!(unset, empty);
        assert_eq!(unset, variant_key(&inputs, &[("FOO".to_string(), None)]));
    }

    #[test]
    fn veto_and_wholelib_names_depend_on_the_backend() {
        let args = vec!["--crate-name".to_string(), "foo".to_string()];
        assert_ne!(veto_name("r", "whizzler:a", &args), veto_name("r", "whizzler:b", &args));
        assert_ne!(veto_name("r", "whizzler:a", &args), veto_name("r2", "whizzler:a", &args));
        assert_ne!(wholelib_name("whizzler:a", Path::new("/w")), wholelib_name("whizzler:b", Path::new("/w")));
        assert_ne!(wholelib_name("whizzler:a", Path::new("/w")), wholelib_name("whizzler:a", Path::new("/v")));
        assert_eq!(fusion_id("r", "e").len(), 64);
    }

    #[test]
    fn keylog_diff_classifies_toolchain_rustflags_deps_and_sources() {
        let make = |fields: &[(&str, &str)]| {
            let mut k = Keyer::new(UNIT_TAG, true);
            for (label, val) in fields {
                k.field(label, val);
            }
            let (hex, lines) = k.finish();
            let mut text = format!("key\t{hex}\n");
            for l in lines {
                text.push_str(&l);
                text.push('\n');
            }
            parse_keylog("demo", &text).unwrap()
        };

        let base = make(&[
            ("rustc", "aaaa1111"),
            ("arg", "-Copt-level=0"),
            ("extern-sha", "1111"),
            ("input", "src/lib.rs"),
        ]);
        let upgraded = make(&[
            ("rustc", "bbbb2222"),
            ("arg", "-Copt-level=0"),
            ("extern-sha", "1111"),
            ("input", "src/lib.rs"),
        ]);
        assert_eq!(diff_keylogs(&base, &upgraded).primary_reason, KeyDiffCategory::RustcUpgrade);

        let moved_a = make(&[("arg", "--sysroot=/opt/rustup/toolchains/stable")]);
        let moved_b = make(&[("arg", "--sysroot=/opt/rustup/toolchains/1.100.1")]);
        assert_eq!(diff_keylogs(&moved_a, &moved_b).primary_reason, KeyDiffCategory::MovedToolchain);

        let flags = make(&[
            ("rustc", "aaaa1111"),
            ("arg", "-Copt-level=3"),
            ("extern-sha", "1111"),
            ("input", "src/lib.rs"),
        ]);
        assert_eq!(diff_keylogs(&base, &flags).primary_reason, KeyDiffCategory::Rustflags);

        let dep = make(&[
            ("rustc", "aaaa1111"),
            ("arg", "-Copt-level=0"),
            ("extern-sha", "2222"),
            ("input", "src/lib.rs"),
        ]);
        assert_eq!(diff_keylogs(&base, &dep).primary_reason, KeyDiffCategory::DepChanged);

        let src = make(&[
            ("rustc", "aaaa1111"),
            ("arg", "-Copt-level=0"),
            ("extern-sha", "1111"),
            ("input", "src/other.rs"),
        ]);
        assert_eq!(diff_keylogs(&base, &src).primary_reason, KeyDiffCategory::SourceEdit);
    }
}
