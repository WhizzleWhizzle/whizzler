//! The two C/C++ keys (§2.2 item 3): **shared**, with the target dir (from
//! `OUT_DIR`) and the working directory templated so checkouts can share entries,
//! and **exact**, with raw paths. Lookup tries shared first; a result whose object,
//! stderr or depfile names a templated path is stored under exact only.

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use memchr::memmem;
use whizzler_depot::HexKey;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::keys::Keyer;
use crate::nativecc::argscan::{CcLang, CcLine};
use crate::nativecc::toolid::ToolPrint;

/// Version tag of the shared key (D4.4).
pub const SHARED_TAG: &str = "whizzler-cc-shared/k1";
/// Version tag of the exact key (D4.4).
pub const EXACT_TAG: &str = "whizzler-cc-exact/k1";
/// Template of the Cargo target dir.
pub const TARGET_MASK: &str = "@@wz:cc-target@@";
/// Template of the working directory.
pub const CWD_MASK: &str = "@@wz:cc-cwd@@";
/// Template of `CARGO_MANIFEST_DIR` when distinct from `cwd` and target dir.
pub const MANIFEST_MASK: &str = "@@wz:cc-manifest@@";
/// Text that is never templated: a path holding it makes the call uncacheable.
pub const MASK_MARK: &str = "@@wz";

/// The target dir of a build-script `OUT_DIR`, supporting both Cargo layouts:
/// - classic: `<target>[/<triple>]/<profile>/build/<pkg-hash>/out`
/// - new layout (`build-dir-new-layout`): `<target>[/<triple>]/<profile>/build/<pkg>/<hash>/out`
pub fn yard_of_out_dir(out_dir: &Path) -> Option<PathBuf> {
    if !out_dir.is_absolute() {
        return None;
    }
    let mut parts = out_dir.ancestors();
    let out = parts.next()?;
    if out.file_name()? != "out" {
        return None;
    }
    let up1 = parts.next()?;
    let up2 = parts.next()?;
    let profile = if up2.file_name()? == "build" {
        // Classic: .../<yard>/<profile>/build/<pkg-hash>/out
        let _ = up1;
        parts.next()?
    } else {
        // New layout: .../<yard>/<profile>/build/<pkg>/<hash>/out
        let up3 = parts.next()?;
        if up3.file_name()? != "build" {
            return None;
        }
        parts.next()?
    };
    let yard = parts.next()?;
    (profile.file_name().is_some() && yard.parent().is_some()).then(|| yard.to_path_buf())
}

/// The raw directories behind the templates.
#[derive(Clone, Debug)]
pub struct PathMasks {
    /// (template, raw), longest raw first (may include symlink aliases for masking).
    pairs: Vec<(&'static str, String)>,
    /// Primary (template, raw) entries used for 1-to-1 unmasking.
    unmask_pairs: Vec<(&'static str, String)>,
    /// Every spelling of the templated directories (for the exact-only decision).
    marks: Vec<String>,
}

fn trim_trailing_seps(raw: &str) -> &str {
    #[cfg(windows)]
    {
        let trimmed = raw.trim_end_matches(['/', '\\']);
        if trimmed.ends_with(':') { raw } else { trimmed }
    }
    #[cfg(not(windows))]
    {
        raw.trim_end_matches('/')
    }
}

#[cfg(windows)]
fn strip_verbatim_drive(raw: &str) -> &str {
    if let Some(rest) = raw.strip_prefix(r"\\?\") {
        let b = rest.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            return rest;
        }
    }
    raw
}

fn is_abs_prefix(raw: &str) -> bool {
    #[cfg(windows)]
    {
        let p = Path::new(raw);
        p.is_absolute() && p.parent().is_some()
    }
    #[cfg(not(windows))]
    {
        raw.len() > 1 && raw.starts_with('/')
    }
}

fn maskable(raw: &str) -> bool {
    is_abs_prefix(raw) && !raw.contains(MASK_MARK)
}

#[cfg(windows)]
fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() || haystack.len() < needle.len() {
        return haystack.to_string();
    }
    let h_lower = haystack.to_ascii_lowercase();
    let n_lower = needle.to_ascii_lowercase();
    if h_lower.len() != haystack.len() || n_lower.len() != needle.len() {
        return haystack.replace(needle, replacement);
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0;
    while let Some(rel) = h_lower[cursor..].find(&n_lower) {
        let start = cursor + rel;
        let end = start + needle.len();
        if haystack.is_char_boundary(start) && haystack.is_char_boundary(end) {
            out.push_str(&haystack[cursor..start]);
            out.push_str(replacement);
            cursor = end;
        } else {
            let next = haystack[start..].chars().next().map_or(haystack.len(), |c| start + c.len_utf8());
            out.push_str(&haystack[cursor..next]);
            cursor = next;
        }
    }
    out.push_str(&haystack[cursor..]);
    out
}

/// Per-compile `canonicalize` cache avoiding 6–16 redundant `realpath` walks
/// across `PathMasks::with_manifest` and `plan_debug_remaps`.
#[derive(Default)]
struct CanonCache {
    entries: HashMap<PathBuf, Option<PathBuf>>,
}

impl CanonCache {
    fn get(&mut self, p: &Path) -> Option<PathBuf> {
        if let Some(cached) = self.entries.get(p) {
            return cached.clone();
        }
        let resolved = std::fs::canonicalize(p).ok();
        self.entries.insert(p.to_path_buf(), resolved.clone());
        resolved
    }

    fn same_dir(&mut self, a: &Path, b: &Path) -> bool {
        a == b
            || match (self.get(a), self.get(b)) {
                (Some(ca), Some(cb)) => ca == cb,
                _ => false,
            }
    }
}

impl PathMasks {
    /// `cwd` is the working directory, `pwd` the `PWD` variable, `out_dir` the `OUT_DIR` variable.
    pub fn new(cwd: &Path, pwd: Option<&str>, out_dir: Option<&str>) -> PathMasks {
        Self::with_manifest(cwd, pwd, out_dir, None)
    }

    /// Like [`PathMasks::new`], also templating `CARGO_MANIFEST_DIR` when distinct from
    /// `cwd` and the target yard (or aliasing it to `CWD_MASK` when it resolves to `cwd`).
    pub fn with_manifest(cwd: &Path, pwd: Option<&str>, out_dir: Option<&str>, manifest_dir: Option<&str>) -> PathMasks {
        let mut canon = CanonCache::default();
        Self::with_manifest_cached(cwd, pwd, out_dir, manifest_dir, &mut canon)
    }

    fn with_manifest_cached(
        cwd: &Path,
        pwd: Option<&str>,
        out_dir: Option<&str>,
        manifest_dir: Option<&str>,
        canon: &mut CanonCache,
    ) -> PathMasks {
        let mut pairs: Vec<(&'static str, String)> = Vec::new();
        let mut unmask_pairs: Vec<(&'static str, String)> = Vec::new();
        let mut marks = Vec::new();
        let push_alias = |pairs: &mut Vec<(&'static str, String)>, mask: &'static str, raw: String| {
            let mut push_one = |candidate: String| {
                let exists = pairs.iter().any(|(_, existing)| {
                    if cfg!(windows) { existing.eq_ignore_ascii_case(&candidate) } else { existing == &candidate }
                });
                if maskable(&candidate) && !exists {
                    pairs.push((mask, candidate));
                }
            };
            #[cfg(windows)]
            {
                let trimmed = trim_trailing_seps(&raw).to_string();
                let stripped = strip_verbatim_drive(&trimmed).to_string();
                let fwd = stripped.replace('\\', "/");
                push_one(stripped);
                push_one(fwd);
                push_one(trimmed);
            }
            #[cfg(not(windows))]
            {
                push_one(raw);
            }
        };
        let mut push_mark_variants = |raw: &str| {
            let trimmed = trim_trailing_seps(raw);
            if !is_abs_prefix(trimmed) {
                return;
            }
            #[cfg(windows)]
            {
                let stripped = strip_verbatim_drive(trimmed);
                for variant in [trimmed, stripped] {
                    marks.push(variant.to_string());
                    let fwd = variant.replace('\\', "/");
                    marks.push(fwd.clone());
                    marks.push(variant.to_ascii_lowercase());
                    marks.push(fwd.to_ascii_lowercase());
                    // MSVC CodeView commonly lowercases only the drive letter (`c:\Work\One`).
                    let bytes = variant.as_bytes();
                    if bytes.len() >= 2 && bytes[0].is_ascii_uppercase() && bytes[1] == b':' {
                        let mut drv_lower = variant.to_string();
                        drv_lower.replace_range(0..1, &(bytes[0].to_ascii_lowercase() as char).to_string());
                        marks.push(drv_lower.replace('\\', "/"));
                        marks.push(drv_lower);
                    }
                }
            }
            #[cfg(not(windows))]
            {
                marks.push(trimmed.to_string());
            }
        };
        let mut add_spellings = |p: &Path, canon: &mut CanonCache| {
            let raw = p.to_string_lossy();
            push_mark_variants(&raw);
            if let Some(real) = canon.get(p) {
                let real = real.to_string_lossy();
                push_mark_variants(&real);
            }
        };
        let cwd_raw_owned = trim_trailing_seps(&cwd.to_string_lossy()).to_string();
        #[cfg(windows)]
        let cwd_raw = strip_verbatim_drive(&cwd_raw_owned).to_string();
        #[cfg(not(windows))]
        let cwd_raw = cwd_raw_owned;
        add_spellings(cwd, canon);
        if let Some(pwd) = pwd.filter(|p| is_abs_prefix(p)) {
            let pwd_raw = trim_trailing_seps(pwd);
            let same_text = if cfg!(windows) {
                pwd_raw.replace('/', "\\").eq_ignore_ascii_case(&cwd_raw.replace('/', "\\"))
            } else {
                let mut cwd_trimmed = cwd.as_os_str().as_encoded_bytes();
                while let Some(rest) = cwd_trimmed.strip_suffix(b"/") {
                    cwd_trimmed = rest;
                }
                pwd_raw.as_bytes() == cwd_trimmed
            };
            if !same_text {
                let pwd_path = Path::new(pwd);
                add_spellings(pwd_path, canon);
                if maskable(&cwd_raw) && canon.same_dir(pwd_path, cwd) {
                    push_alias(&mut pairs, CWD_MASK, pwd_raw.to_string());
                }
            }
        }
        if let Some(yard) = out_dir.and_then(|d| yard_of_out_dir(Path::new(d))) {
            add_spellings(&yard, canon);
            let yard_owned = trim_trailing_seps(&yard.to_string_lossy()).to_string();
            #[cfg(windows)]
            let yard_raw = strip_verbatim_drive(&yard_owned).to_string();
            #[cfg(not(windows))]
            let yard_raw = yard_owned;
            if maskable(&yard_raw) {
                unmask_pairs.push((TARGET_MASK, yard_raw.clone()));
                push_alias(&mut pairs, TARGET_MASK, yard_raw);
                if let Some(real_yard) = canon.get(&yard) {
                    push_alias(&mut pairs, TARGET_MASK, real_yard.to_string_lossy().to_string());
                }
            }
        }
        if maskable(&cwd_raw) {
            unmask_pairs.push((CWD_MASK, cwd_raw.clone()));
            push_alias(&mut pairs, CWD_MASK, cwd_raw.clone());
            if let Some(real_cwd) = canon.get(cwd) {
                push_alias(&mut pairs, CWD_MASK, real_cwd.to_string_lossy().to_string());
            }
        }
        if let Some(manifest) = manifest_dir.filter(|m| is_abs_prefix(m)) {
            let manifest_path = Path::new(manifest);
            let manifest_owned = trim_trailing_seps(manifest).to_string();
            #[cfg(windows)]
            let manifest_raw = strip_verbatim_drive(&manifest_owned).to_string();
            #[cfg(not(windows))]
            let manifest_raw = manifest_owned;
            if maskable(&manifest_raw) {
                add_spellings(manifest_path, canon);
                let already_present = pairs.iter().any(|(_, existing)| {
                    if cfg!(windows) { existing.eq_ignore_ascii_case(&manifest_raw) } else { existing == &manifest_raw }
                });
                if maskable(&cwd_raw) && canon.same_dir(manifest_path, cwd) {
                    push_alias(&mut pairs, CWD_MASK, manifest_raw);
                } else if !already_present {
                    unmask_pairs.push((MANIFEST_MASK, manifest_raw.clone()));
                    push_alias(&mut pairs, MANIFEST_MASK, manifest_raw);
                    if let Some(real_manifest) = canon.get(manifest_path) {
                        push_alias(&mut pairs, MANIFEST_MASK, real_manifest.to_string_lossy().to_string());
                    }
                }
            }
        }
        pairs.sort_by_key(|p| std::cmp::Reverse(p.1.len()));
        marks.sort();
        marks.dedup();
        PathMasks { pairs, unmask_pairs, marks }
    }

    /// The templated text. `Err` when it already holds `@@wz` (never templated).
    pub fn mask(&self, text: &str) -> Result<String, String> {
        if text.contains(MASK_MARK) {
            return Err(format!("{text} contains {MASK_MARK}"));
        }
        let mut out = text.to_string();
        for (mask, raw) in &self.pairs {
            #[cfg(windows)]
            {
                out = replace_ascii_case_insensitive(&out, raw.as_str(), mask);
            }
            #[cfg(not(windows))]
            {
                out = out.replace(raw.as_str(), mask);
            }
        }
        Ok(out)
    }

    /// The raw text of a templated one.
    pub fn unmask(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (mask, raw) in &self.unmask_pairs {
            out = out.replace(mask, raw);
        }
        out
    }

    /// True when the bytes name a templated directory (any spelling).
    pub fn mentioned_in(&self, bytes: &[u8]) -> bool {
        #[cfg(windows)]
        {
            if self.marks.is_empty() || bytes.is_empty() {
                return false;
            }
            let lower = bytes.to_ascii_lowercase();
            self.marks.iter().any(|m| {
                let needle = m.to_ascii_lowercase();
                memmem::find(&lower, needle.as_bytes()).is_some()
            })
        }
        #[cfg(not(windows))]
        {
            self.marks.iter().any(|m| memmem::find(bytes, m.as_bytes()).is_some())
        }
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

/// True when `line` requests debug info without a prefix-map/comp-dir override, so
/// `DW_AT_comp_dir` embeds `cwd` in the object file and `Shared` storage would always fail.
pub(crate) fn embeds_debug_comp_dir(line: &CcLine) -> bool {
    if !line.debug || line.lang == CcLang::Asm {
        return false;
    }
    let mut debug_on = false;
    for tok in &line.tokens {
        if tok == "-g0" || tok == "-ggdb0" {
            debug_on = false;
        } else if tok == "-g"
            || tok.starts_with("-gdwarf")
            || tok.starts_with("-ggdb")
            || tok.starts_with("-gline-tables-only")
            || tok.starts_with("-gline-directives-only")
            || matches!(
                tok.as_str(),
                "-g1" | "-g2" | "-g3" | "-gfull" | "-gused" | "-glldb" | "-gmlt" | "-gsce" | "-gdbx"
            )
        {
            debug_on = true;
        } else if tok.starts_with("-fdebug-prefix-map=")
            || tok.starts_with("-ffile-prefix-map=")
            || tok.starts_with("-fdebug-compilation-dir")
            || tok.starts_with("-ffile-compilation-dir")
            || (line.lang == CcLang::AsmCpp && tok.starts_with("-Wa,--debug-prefix-map="))
        {
            return false;
        }
    }
    debug_on
}

/// Planned `-fdebug-prefix-map=old=new` flags injected for an unremapped Clang/GCC
/// debug compile so DWARF paths become relocatable and qualify for `ShelfKind::Shared`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DebugRemapPlan {
    /// Extra compiler flags to pass after the caller's arguments.
    pub flags: Vec<OsString>,
    /// Deterministic key descriptor of active virtual targets (empty when no flags are injected).
    pub key_tag: String,
}

fn remap_disabled(env: &ConductorEnv) -> bool {
    wz_runtime::conductor::env_registry::flag_is_on(env.get(names::REMAP_OFF))
        || env.text(names::TREE_REMAP) == Some("0")
}

fn supports_debug_prefix_map(tool: &ToolPrint, line: &CcLine) -> bool {
    match line.lang {
        CcLang::C | CcLang::Cxx => tool.is_gcc_or_clang(),
        CcLang::AsmCpp => tool.is_clang() && !line.tokens.iter().any(|t| t == "-no-integrated-as"),
        CcLang::Asm => false,
    }
}

fn remappable_prefix(raw: &str) -> bool {
    maskable(raw) && !raw.contains('=')
}

/// Computes both [`PathMasks`] and [`DebugRemapPlan`] while sharing one `canonicalize` cache.
#[cfg(unix)]
pub(crate) fn plan_masks_and_remaps(
    line: &CcLine,
    tool: &ToolPrint,
    env: &ConductorEnv,
    cwd: &Path,
) -> (PathMasks, DebugRemapPlan) {
    let mut canon = CanonCache::default();
    let masks = PathMasks::with_manifest_cached(
        cwd,
        env.text("PWD"),
        env.text(names::OUT_DIR),
        env.text(names::CARGO_MANIFEST_DIR),
        &mut canon,
    );
    let remaps = plan_debug_remaps_cached(line, tool, env, cwd, &mut canon);
    (masks, remaps)
}

/// Plans relocatable `-fdebug-prefix-map=` injections for a Clang/GCC debug (`-g`) compile
/// that did not specify its own prefix-map/compilation-dir and did not opt out via
/// `WHIZZLER_REMAP_OFF=1` (`__WHIZZLER_TREE_REMAP=0`).
pub fn plan_debug_remaps(line: &CcLine, tool: &ToolPrint, env: &ConductorEnv, cwd: &Path) -> DebugRemapPlan {
    let mut canon = CanonCache::default();
    plan_debug_remaps_cached(line, tool, env, cwd, &mut canon)
}

fn plan_debug_remaps_cached(
    line: &CcLine,
    tool: &ToolPrint,
    env: &ConductorEnv,
    cwd: &Path,
    canon: &mut CanonCache,
) -> DebugRemapPlan {
    if remap_disabled(env) || !embeds_debug_comp_dir(line) || !supports_debug_prefix_map(tool, line) {
        return DebugRemapPlan::default();
    }
    let cwd_raw = cwd.to_string_lossy().trim_end_matches('/').to_string();
    if !remappable_prefix(&cwd_raw) {
        return DebugRemapPlan::default();
    }
    let mut entries: Vec<(String, &'static str)> = Vec::new();
    let mut push = |raw: String, virt: &'static str| {
        if remappable_prefix(&raw) && !entries.iter().any(|(existing, _)| existing == &raw) {
            entries.push((raw, virt));
        }
    };
    push(cwd_raw.clone(), "/wz-cwd");
    if let Some(real_cwd) = canon.get(cwd) {
        push(real_cwd.to_string_lossy().to_string(), "/wz-cwd");
    }
    if let Some(pwd) = env.text("PWD").filter(|p| p.starts_with('/')) {
        let pwd_path = Path::new(pwd);
        if canon.same_dir(pwd_path, cwd) {
            push(pwd.trim_end_matches('/').to_string(), "/wz-cwd");
        }
    }
    if let Some(manifest) = env.text(names::CARGO_MANIFEST_DIR).filter(|m| m.starts_with('/')) {
        let manifest_path = Path::new(manifest);
        let manifest_raw = manifest.trim_end_matches('/').to_string();
        let virt = if canon.same_dir(manifest_path, cwd) { "/wz-cwd" } else { "/wz-src" };
        push(manifest_raw, virt);
        if let Some(real_manifest) = canon.get(manifest_path) {
            push(real_manifest.to_string_lossy().to_string(), virt);
        }
    }
    if let Some(out_dir) = env.text(names::OUT_DIR).filter(|d| d.starts_with('/')) {
        let out_path = Path::new(out_dir);
        let out_raw = out_dir.trim_end_matches('/').to_string();
        push(out_raw, "/wz-out");
        if let Some(real_out) = canon.get(out_path) {
            push(real_out.to_string_lossy().to_string(), "/wz-out");
        }
        if let Some(yard) = yard_of_out_dir(out_path) {
            let yard_raw = yard.to_string_lossy().trim_end_matches('/').to_string();
            push(yard_raw, "/wz-target");
            if let Some(real_yard) = canon.get(&yard) {
                push(real_yard.to_string_lossy().to_string(), "/wz-target");
            }
        }
    }
    // Both GCC and Clang apply last-match-wins for `-fdebug-prefix-map=`: emit shorter
    // ancestor prefixes first so longer, more specific prefixes (e.g. `OUT_DIR`, `cwd`) win.
    entries.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
    let flags = entries
        .iter()
        .map(|(raw, virt)| OsString::from(format!("-fdebug-prefix-map={raw}={virt}")))
        .collect();
    let mut targets: Vec<&'static str> = entries.iter().map(|(_, virt)| *virt).collect();
    targets.sort_unstable();
    targets.dedup();
    DebugRemapPlan { flags, key_tag: targets.join(",") }
}

/// Everything the keys are made of besides the line itself.
pub struct KeyFacts<'a> {
    pub tool_print: &'a str,
    pub driver: &'a str,
    pub line: &'a CcLine,
    pub env_rows: &'a [(String, Option<String>)],
    pub cwd: &'a str,
    pub source_sha: &'a str,
    pub debug_remap: &'a str,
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
    if !facts.debug_remap.is_empty() {
        keyer.field("debug-remap", facts.debug_remap);
    }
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

#[cfg(all(test, unix))]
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
        let facts = KeyFacts {
            tool_print: "tool",
            driver: "cc",
            line: &line,
            env_rows: &[],
            cwd: checkout,
            source_sha: "abc",
            debug_remap: "",
        };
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
        assert_eq!(yard_of_out_dir(Path::new("/w/target/debug/build/jemalloc-sys/dd3686fb34c842ab/out")), Some(PathBuf::from("/w/target")));
        assert_eq!(yard_of_out_dir(Path::new("/w/target/x86_64-unknown-linux-gnu/debug/build/jemalloc-sys/dd3686fb34c842ab/out")), Some(PathBuf::from("/w/target/x86_64-unknown-linux-gnu")));
        assert_eq!(yard_of_out_dir(Path::new("/w/elsewhere")), None);
        let root = PathMasks::new(Path::new("/"), None, None);
        assert_eq!(root.mask("/usr/include").unwrap(), "/usr/include", "the root directory is never templated");
    }

    #[test]
    fn nativecc_wa_debug_prefix_map_normalizes_against_cwd_and_manifest_dir() {
        let keys_for = |checkout: &str, cwd_sub: &str| {
            let cwd = format!("{checkout}/{cwd_sub}");
            let manifest = format!("{checkout}/aws-lc-sys");
            let out_dir = format!("{checkout}/target/release/build/aws-lc-sys-1/out");
            let words = format!(
                "-O2 -Wa,--debug-prefix-map={manifest}= -I{manifest}/include -c {manifest}/asm/sha.S -o {out_dir}/sha.o"
            );
            let args: Vec<OsString> = words.split_whitespace().map(OsString::from).collect();
            let line = read_cc_line("cc", &args).unwrap();
            let masks = PathMasks::with_manifest(Path::new(&cwd), None, Some(&out_dir), Some(&manifest));
            let facts = KeyFacts {
                tool_print: "gcc",
                driver: "cc",
                line: &line,
                env_rows: &[],
                cwd: &cwd,
                source_sha: "deadbeef",
                debug_remap: "",
            };
            (forge_keys(&facts, &masks).unwrap(), masks)
        };
        let (a, masks_a) = keys_for("/work/one", "target/release/build/aws-lc-sys-1/out/build");
        let (b, _) = keys_for("/elsewhere/two", "target/release/build/aws-lc-sys-1/out/build");
        assert_eq!(a.shared, b.shared, "shared key must match across checkouts for -Wa,--debug-prefix-map=<manifest>=");
        assert_ne!(a.exact, b.exact);
        assert_eq!(
            masks_a.mask("-Wa,--debug-prefix-map=/work/one/aws-lc-sys=").unwrap(),
            format!("-Wa,--debug-prefix-map={MANIFEST_MASK}=")
        );
        assert_eq!(
            masks_a.unmask(&format!("{MANIFEST_MASK}/include/a.h")),
            "/work/one/aws-lc-sys/include/a.h"
        );
    }

    #[test]
    fn nativecc_plan_debug_remaps_guards_compiler_lang_user_flags_and_opt_out() {
        let parse = |words: &str| {
            let args: Vec<OsString> = words.split_whitespace().map(OsString::from).collect();
            read_cc_line("cc", &args).unwrap()
        };
        let clang = ToolPrint {
            text: "invoked /usr/bin/clang\nresolved /usr/bin/clang\nstat 0\nbanner\nApple clang version 17.0.0\n".into(),
            sdk_roots: Vec::new(),
            gnu: false,
        };
        let gcc = ToolPrint {
            text: "invoked /usr/bin/gcc\nresolved /usr/bin/gcc\nstat 0\nbanner\ngcc version 13.2.0\n".into(),
            sdk_roots: Vec::new(),
            gnu: true,
        };
        let unknown = ToolPrint {
            text: "invoked /bin/cc\nresolved /bin/cc\nstat 0\nbanner\nfake cc version 1.0\n".into(),
            sdk_roots: Vec::new(),
            gnu: false,
        };
        let env = ConductorEnv::seeded_with([
            (OsString::from(names::CARGO_MANIFEST_DIR), OsString::from("/work/one/crates/sys")),
            (OsString::from(names::OUT_DIR), OsString::from("/work/one/target/debug/build/sys-1/out")),
        ]);
        let cwd = Path::new("/work/one/target/debug/build/sys-1/out/build");

        let dbg_c = parse("-O0 -g -c a.c -o a.o");
        let plan = plan_debug_remaps(&dbg_c, &clang, &env, cwd);
        assert_eq!(plan.key_tag, "/wz-cwd,/wz-out,/wz-src,/wz-target");
        let flags: Vec<String> = plan.flags.iter().map(|f| f.to_string_lossy().into_owned()).collect();
        assert_eq!(
            flags,
            vec![
                "-fdebug-prefix-map=/work/one/target=/wz-target",
                "-fdebug-prefix-map=/work/one/crates/sys=/wz-src",
                "-fdebug-prefix-map=/work/one/target/debug/build/sys-1/out=/wz-out",
                "-fdebug-prefix-map=/work/one/target/debug/build/sys-1/out/build=/wz-cwd",
            ]
        );
        // GCC C compile gets the same plan.
        assert_eq!(plan_debug_remaps(&dbg_c, &gcc, &env, cwd), plan);

        // Unknown / non-GCC-or-Clang compiler gets no injection.
        assert!(plan_debug_remaps(&dbg_c, &unknown, &env, cwd).flags.is_empty());

        // Plain `.s` gets no injection; `.S` injects on Clang unless `-no-integrated-as`, never on GCC.
        assert!(plan_debug_remaps(&parse("-g -c a.s -o a.o"), &clang, &env, cwd).flags.is_empty());
        assert!(!plan_debug_remaps(&parse("-g -c a.S -o a.o"), &clang, &env, cwd).flags.is_empty());
        assert!(plan_debug_remaps(&parse("-g -no-integrated-as -c a.S -o a.o"), &clang, &env, cwd).flags.is_empty());
        assert!(plan_debug_remaps(&parse("-g -c a.S -o a.o"), &gcc, &env, cwd).flags.is_empty());
        // `.S` with explicit `-Wa,--debug-prefix-map=` is already remapped.
        assert!(plan_debug_remaps(&parse("-g -Wa,--debug-prefix-map=/work=. -c a.S -o a.o"), &clang, &env, cwd).flags.is_empty());

        // User-supplied remap flags suppress injection.
        for user in [
            "-g -fdebug-prefix-map=/work=. -c a.c -o a.o",
            "-g -ffile-prefix-map=/work=. -c a.c -o a.o",
            "-g -fdebug-compilation-dir=. -c a.c -o a.o",
        ] {
            assert!(plan_debug_remaps(&parse(user), &clang, &env, cwd).flags.is_empty(), "{user}");
        }

        // `WHIZZLER_REMAP_OFF=1` and `__WHIZZLER_TREE_REMAP=0` suppress injection.
        let mut opt_out = env.clone();
        opt_out.set(names::REMAP_OFF, "1");
        assert!(plan_debug_remaps(&dbg_c, &clang, &opt_out, cwd).flags.is_empty());

        let mut tree_off = env.clone();
        tree_off.set(names::TREE_REMAP, "0");
        assert!(plan_debug_remaps(&dbg_c, &clang, &tree_off, cwd).flags.is_empty());

        // Remapped and unremapped keys must never collide.
        let masks = PathMasks::with_manifest(cwd, None, env.text(names::OUT_DIR), env.text(names::CARGO_MANIFEST_DIR));
        let k_remapped = forge_keys(
            &KeyFacts { tool_print: "clang", driver: "cc", line: &dbg_c, env_rows: &[], cwd: cwd.to_str().unwrap(), source_sha: "abc", debug_remap: &plan.key_tag },
            &masks,
        )
        .unwrap();
        let k_plain = forge_keys(
            &KeyFacts { tool_print: "clang", driver: "cc", line: &dbg_c, env_rows: &[], cwd: cwd.to_str().unwrap(), source_sha: "abc", debug_remap: "" },
            &masks,
        )
        .unwrap();
        assert_ne!(k_remapped.shared, k_plain.shared);
        assert_ne!(k_remapped.exact, k_plain.exact);
    }

    #[test]
    fn nativecc_embeds_debug_comp_dir_recognizes_gfull_and_debug_aliases() {
        let parse = |words: &str| {
            let args: Vec<OsString> = words.split_whitespace().map(OsString::from).collect();
            read_cc_line("cc", &args).unwrap()
        };
        let clang = ToolPrint {
            text: "invoked /usr/bin/clang\nresolved /usr/bin/clang\nstat 0\nbanner\nApple clang version 17.0.0\n".into(),
            sdk_roots: Vec::new(),
            gnu: false,
        };
        let env = ConductorEnv::seeded_with([
            (OsString::from(names::CARGO_MANIFEST_DIR), OsString::from("/work/cargo-home/ring-0.17.14")),
            (OsString::from(names::OUT_DIR), OsString::from("/work/target/debug/build/ring-1/out")),
        ]);
        let cwd = Path::new("/work/cargo-home/ring-0.17.14");

        for flag in ["-gfull", "-gused", "-glldb", "-gmlt", "-gline-directives-only", "-gsce", "-gdbx"] {
            let c_line = parse(&format!("-O2 {flag} -c crypto/montgomery.c -o out/montgomery.o"));
            assert!(embeds_debug_comp_dir(&c_line), "{flag} should mark C compile as embedding comp_dir");
            assert!(
                !plan_debug_remaps(&c_line, &clang, &env, cwd).flags.is_empty(),
                "{flag} should trigger -fdebug-prefix-map injection"
            );
            assert!(
                !embeds_debug_comp_dir(&parse(&format!("-O2 {flag} -g0 -c crypto/montgomery.c -o out/montgomery.o"))),
                "{flag} overridden by -g0 should not embed comp_dir"
            );
        }

        // Preprocessed assembly (.S) with Darwin's `-gfull` (e.g. `ring` under `CARGO_PROFILE_DEV_DEBUG=0`).
        let asm_line = parse("-O2 -gfull -c pregenerated/aesv8-armx-ios64.S -o out/aesv8.o");
        assert!(embeds_debug_comp_dir(&asm_line));
        assert!(!plan_debug_remaps(&asm_line, &clang, &env, cwd).flags.is_empty());
    }
}
