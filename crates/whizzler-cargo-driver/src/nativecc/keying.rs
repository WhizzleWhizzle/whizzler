//! The two C/C++ keys (§2.2 item 3): **shared**, with the target dir (from
//! `OUT_DIR`) and the working directory templated so checkouts can share entries,
//! and **exact**, with raw paths. Lookup tries shared first; a result whose object,
//! stderr or depfile names a templated path is stored under exact only.

use std::path::{Path, PathBuf};

use memchr::memmem;
use whizzler_depot::HexKey;

use crate::keys::Keyer;
use crate::nativecc::argscan::CcLine;

/// Version tag of the shared key (D4.4).
pub const SHARED_TAG: &str = "whizzler-cc-shared/k1";
/// Version tag of the exact key (D4.4).
pub const EXACT_TAG: &str = "whizzler-cc-exact/k1";
/// Template of the Cargo target dir.
pub const TARGET_MASK: &str = "@@wz:cc-target@@";
/// Template of the working directory.
pub const CWD_MASK: &str = "@@wz:cc-cwd@@";
/// Text that is never templated: a path holding it makes the call uncacheable.
pub const MASK_MARK: &str = "@@wz";

/// The target dir of a build-script `OUT_DIR` (`<target>[/<triple>]/<profile>/build/<pkg>/out`).
pub fn yard_of_out_dir(out_dir: &Path) -> Option<PathBuf> {
    let mut parts = out_dir.ancestors();
    let out = parts.next()?;
    let _pkg = parts.next()?;
    let build = parts.next()?;
    let profile = parts.next()?;
    let yard = parts.next()?;
    let shaped = out.file_name()? == "out" && build.file_name()? == "build" && profile.file_name().is_some();
    (shaped && out_dir.is_absolute() && yard.parent().is_some()).then(|| yard.to_path_buf())
}

/// The raw directories behind the two templates.
#[derive(Clone, Debug)]
pub struct PathMasks {
    /// (template, raw), longest raw first.
    pairs: Vec<(&'static str, String)>,
    /// Every spelling of the templated directories (for the exact-only decision).
    marks: Vec<String>,
}

fn maskable(raw: &str) -> bool {
    raw.len() > 1 && raw.starts_with('/') && !raw.contains(MASK_MARK)
}

impl PathMasks {
    /// `cwd` is the working directory, `pwd` the `PWD` variable, `out_dir` the `OUT_DIR` variable.
    pub fn new(cwd: &Path, pwd: Option<&str>, out_dir: Option<&str>) -> PathMasks {
        let mut pairs = Vec::new();
        let mut marks = Vec::new();
        let mut spellings = |p: &Path| {
            let raw = p.to_string_lossy().trim_end_matches('/').to_string();
            if raw.len() > 1 {
                marks.push(raw);
            }
            if let Ok(real) = std::fs::canonicalize(p) {
                let real = real.to_string_lossy().to_string();
                if real.len() > 1 {
                    marks.push(real);
                }
            }
        };
        let cwd_raw = cwd.to_string_lossy().trim_end_matches('/').to_string();
        spellings(cwd);
        if let Some(pwd) = pwd.filter(|p| p.starts_with('/')) {
            let mut cwd_trimmed = cwd.as_os_str().as_encoded_bytes();
            while let Some(rest) = cwd_trimmed.strip_suffix(b"/") {
                cwd_trimmed = rest;
            }
            if pwd.trim_end_matches('/').as_bytes() != cwd_trimmed {
                spellings(Path::new(pwd));
            }
        }
        if let Some(yard) = out_dir.and_then(|d| yard_of_out_dir(Path::new(d))) {
            spellings(&yard);
            let yard_raw = yard.to_string_lossy().trim_end_matches('/').to_string();
            if maskable(&yard_raw) {
                pairs.push((TARGET_MASK, yard_raw));
            }
        }
        if maskable(&cwd_raw) {
            pairs.push((CWD_MASK, cwd_raw));
        }
        pairs.sort_by_key(|p| std::cmp::Reverse(p.1.len()));
        marks.sort();
        marks.dedup();
        PathMasks { pairs, marks }
    }

    /// The templated text. `Err` when it already holds `@@wz` (never templated).
    pub fn mask(&self, text: &str) -> Result<String, String> {
        if text.contains(MASK_MARK) {
            return Err(format!("{text} contains {MASK_MARK}"));
        }
        let mut out = text.to_string();
        for (mask, raw) in &self.pairs {
            out = out.replace(raw.as_str(), mask);
        }
        Ok(out)
    }

    /// The raw text of a templated one.
    pub fn unmask(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (mask, raw) in &self.pairs {
            out = out.replace(mask, raw);
        }
        out
    }

    /// True when the bytes name a templated directory (any spelling).
    pub fn mentioned_in(&self, bytes: &[u8]) -> bool {
        self.marks.iter().any(|m| memmem::find(bytes, m.as_bytes()).is_some())
    }

    /// Raw spellings of the templated directories (for streaming needle scans).
    pub fn marks(&self) -> &[String] {
        &self.marks
    }
}

/// Which key an entry lives under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShelfKind {
    Shared,
    Exact,
}

impl ShelfKind {
    pub fn label(self) -> &'static str {
        match self {
            ShelfKind::Shared => "shared",
            ShelfKind::Exact => "exact",
        }
    }
}

/// Shared unless the object, stderr or stored depfile names a templated directory.
pub fn pick_shelf(masks: &PathMasks, object: &[u8], stderr: &[u8], depfile: Option<&[u8]>) -> ShelfKind {
    if masks.mentioned_in(object) || masks.mentioned_in(stderr) || depfile.is_some_and(|d| masks.mentioned_in(d)) {
        ShelfKind::Exact
    } else {
        ShelfKind::Shared
    }
}

/// Everything the keys are made of besides the line itself.
pub struct KeyFacts<'a> {
    pub tool_print: &'a str,
    pub driver: &'a str,
    pub line: &'a CcLine,
    pub env_rows: &'a [(String, Option<String>)],
    pub cwd: &'a str,
    pub source_sha: &'a str,
}

/// The two keys of one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CcKeys {
    pub shared: HexKey,
    pub exact: HexKey,
}

impl CcKeys {
    /// Lookup order: shared, then exact.
    pub fn in_lookup_order(&self) -> [(ShelfKind, HexKey); 2] {
        [(ShelfKind::Shared, self.shared), (ShelfKind::Exact, self.exact)]
    }

    pub fn of(&self, kind: ShelfKind) -> HexKey {
        match kind {
            ShelfKind::Shared => self.shared,
            ShelfKind::Exact => self.exact,
        }
    }
}

fn one_key(facts: &KeyFacts<'_>, masks: Option<&PathMasks>) -> Result<HexKey, String> {
    let shape = |text: &str| -> Result<String, String> {
        match masks {
            Some(m) => m.mask(text),
            None if text.contains(MASK_MARK) => Err(format!("{text} contains {MASK_MARK}")),
            None => Ok(text.to_string()),
        }
    };
    let line = facts.line;
    let mut keyer = Keyer::new(if masks.is_some() { SHARED_TAG } else { EXACT_TAG }, false);
    keyer.field("tool", facts.tool_print);
    keyer.field("driver", facts.driver);
    keyer.field("lang", line.lang.x_word());
    keyer.field("debug", if line.debug { "1" } else { "0" });
    keyer.field("plain-asm", if line.lang == crate::nativecc::argscan::CcLang::Asm { "1" } else { "0" });
    keyer.field("depfile", if line.depfile.is_some() { "1" } else { "0" });
    for (name, value) in facts.env_rows {
        keyer.field("env", name);
        match value {
            Some(v) => keyer.field("set", v),
            None => keyer.field("unset", b""),
        }
    }
    // The exact key always carries the raw working directory (stricter than §2.2).
    if line.debug || masks.is_none() {
        keyer.field("cwd", shape(facts.cwd)?);
    }
    for token in &line.tokens {
        keyer.field("token", shape(token)?);
    }
    if line.depfile.is_some() {
        // The caller's depfile names the object and its targets: key them too.
        keyer.field("dep-object", shape(&line.object)?);
        for word in &line.dep_shape {
            keyer.field("dep-shape", shape(word)?);
        }
    }
    keyer.field("source-sha", facts.source_sha);
    Ok(keyer.finish().0)
}

/// Both keys. `Err` when a keyed path cannot be templated.
pub fn forge_keys(facts: &KeyFacts<'_>, masks: &PathMasks) -> Result<CcKeys, String> {
    Ok(CcKeys { shared: one_key(facts, Some(masks))?, exact: one_key(facts, None)? })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nativecc::argscan::read_cc_line;
    use std::ffi::OsString;

    fn keys_in(checkout: &str, extra: &str) -> CcKeys {
        let words = format!("-g -I{checkout}/inc -I{checkout}/target/debug/build/p-1/out -c {checkout}/src/a.c -o {checkout}/target/debug/build/p-1/out/a.o {extra}");
        let args: Vec<OsString> = words.split_whitespace().map(OsString::from).collect();
        let line = read_cc_line("cc", &args).unwrap();
        let out_dir = format!("{checkout}/target/debug/build/p-1/out");
        let masks = PathMasks::new(Path::new(checkout), None, Some(&out_dir));
        let facts = KeyFacts { tool_print: "tool", driver: "cc", line: &line, env_rows: &[], cwd: checkout, source_sha: "abc" };
        forge_keys(&facts, &masks).unwrap()
    }

    #[test]
    fn nativecc_shared_key_is_shared_across_checkouts_and_exact_is_not() {
        let a = keys_in("/work/one", "");
        let b = keys_in("/elsewhere/two", "");
        assert_eq!(a.shared, b.shared);
        assert_ne!(a.exact, b.exact);
        assert_ne!(a.shared, a.exact);
        assert_ne!(a.shared, keys_in("/work/one", "-O2").shared);
    }

    #[test]
    fn nativecc_shared_vs_exact_choice_follows_the_outputs() {
        let masks = PathMasks::new(Path::new("/work/one"), Some("/link/one"), Some("/work/one/target/debug/build/p-1/out"));
        assert_eq!(pick_shelf(&masks, b"\x7fELF plain code", b"", None), ShelfKind::Shared);
        assert_eq!(pick_shelf(&masks, b"comp_dir=/work/one\0", b"", None), ShelfKind::Exact);
        assert_eq!(pick_shelf(&masks, b"obj", b"/link/one/src/a.c:3: warning", None), ShelfKind::Exact);
        assert_eq!(pick_shelf(&masks, b"obj", b"", Some(b"a.o: /work/one/target/x.h")), ShelfKind::Exact);
        assert_eq!(pick_shelf(&masks, b"obj", b"src/a.c:3: warning", Some(b"a.o: src/a.c inc/x.h")), ShelfKind::Shared);
    }

    #[test]
    fn nativecc_masks_round_trip_and_refuse_marked_paths() {
        let masks = PathMasks::new(Path::new("/w"), None, Some("/w/target/release/build/p-1/out"));
        let masked = masks.mask("-I/w/target/release/build/p-1/out/inc -I/w/inc").unwrap();
        assert_eq!(masked, format!("-I{TARGET_MASK}/release/build/p-1/out/inc -I{CWD_MASK}/inc"));
        assert_eq!(masks.unmask(&masked), "-I/w/target/release/build/p-1/out/inc -I/w/inc");
        assert!(masks.mask("/w/@@wz:odd").is_err());
        assert_eq!(yard_of_out_dir(Path::new("/w/target/x86_64-unknown-linux-gnu/debug/build/p-1/out")), Some(PathBuf::from("/w/target/x86_64-unknown-linux-gnu")));
        assert_eq!(yard_of_out_dir(Path::new("/w/elsewhere")), None);
        let root = PathMasks::new(Path::new("/"), None, None);
        assert_eq!(root.mask("/usr/include").unwrap(), "/usr/include", "the root directory is never templated");
    }
}
