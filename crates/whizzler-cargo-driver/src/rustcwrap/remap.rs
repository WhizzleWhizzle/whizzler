//! Relocation of one unit (§3.9.2): remap flags and the path templates of its key,
//! dep-info and stderr. The same inputs give byte-identical flags on every route.

use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::rustcwrap::depinfo::{PathTemplates, TemplateRoot, WORKSPACE_ALIAS};
use crate::rustcwrap::invocation::RustcLine;
use crate::rustcwrap::route::Handoff;
use crate::toolfacts::cargo_layout::{path_starts_with, strip_verbatim_prefix};

/// Where Cargo's sysroot sources are remapped to (`/rustc/<commit>`).
const SYSROOT_SOURCE_ALIAS: &str = "/rustc";
/// Where a unit's `OUT_DIR` is remapped to (`/whizzler-out-dir/<crate>`).
const OUT_DIR_ALIAS: &str = "/whizzler-out-dir";

/// The relocation decision for one unit.
#[derive(Clone, Debug, Default)]
pub struct UnitRelocation {
    pub relocated: bool,
    pub remaps: Vec<String>,
    pub templates: PathTemplates,
    /// Spellings of the workspace root and target dir that must not appear in stored outputs.
    pub leak_marks: Vec<String>,
}

/// The paths a unit may mention.
pub struct UnitRoots {
    pub tree_top: Option<PathBuf>,
    pub yard: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub cargo_home: Option<PathBuf>,
    pub sysroot: Option<PathBuf>,
}

impl UnitRoots {
    pub fn gather(handoff: &Handoff, env: &ConductorEnv, rustc: &Path) -> UnitRoots {
        let cargo_home = env
            .present_value(names::CARGO_HOME)
            .map(PathBuf::from)
            .or_else(|| env.present_value(names::USER_HOME).map(|h| Path::new(h).join(".cargo")))
            .or_else(|| env.present_value(names::USERPROFILE).map(|h| Path::new(h).join(".cargo")));
        UnitRoots {
            tree_top: handoff.tree_top.clone(),
            yard: handoff.yard.clone(),
            out_dir: env.present_value(names::OUT_DIR).map(PathBuf::from),
            cargo_home,
            sysroot: rust_sysroot(rustc),
        }
    }
}

/// `<sysroot>` for `<sysroot>/bin/rustc`, when it looks like a toolchain.
pub fn rust_sysroot(rustc: &Path) -> Option<PathBuf> {
    let root = rustc.parent()?.parent()?;
    root.join("lib").join("rustlib").is_dir().then(|| root.to_path_buf())
}

fn push_unique(out: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !out.contains(&candidate) {
        out.push(candidate);
    }
}

/// The non-verbatim spelling first (so template expansion never emits `\\?\`),
/// plus the raw spelling when verbatim and canonical spellings (non-verbatim and raw).
fn spellings_of(path: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    push_unique(&mut out, strip_verbatim_prefix(path.to_path_buf()));
    push_unique(&mut out, path.to_path_buf());
    if let Ok(real) = std::fs::canonicalize(path) {
        push_unique(&mut out, strip_verbatim_prefix(real.clone()));
        push_unique(&mut out, real);
    }
    out
}

fn flag(from: &Path, to: &str) -> Option<(usize, String)> {
    let from = from.to_str()?.trim_end_matches(['/', '\\']);
    Some((from.len(), format!("--remap-path-prefix={from}={to}")))
}

/// Drops empty marks, exact duplicates, and any mark that contains a shorter mark:
/// any byte slice containing superstring `a` already contains substring `b`, so leak
/// detection is mathematically identical with fewer `memmem` scans.
fn dedupe_leak_marks(marks: &mut Vec<String>) {
    marks.retain(|m| !m.is_empty());
    marks.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    marks.dedup();
    let mut minimal: Vec<String> = Vec::with_capacity(marks.len());
    for mark in marks.drain(..) {
        if !minimal.iter().any(|shorter| mark.contains(shorter.as_str())) {
            minimal.push(mark);
        }
    }
    *marks = minimal;
}

/// Decides relocation for a unit. Off when the front end turned it off, the user remaps
/// paths, the package lives under the target dir, or a root cannot be templated.
pub fn plan_relocation(handoff: &Handoff, line: &RustcLine, env: &ConductorEnv, roots: &UnitRoots) -> UnitRelocation {
    let off = UnitRelocation::default();
    let Some(top) = roots.tree_top.as_deref() else { return off };
    if !handoff.remap || line.user_remap {
        return off;
    }
    if let (Some(yard), Some(manifest)) = (roots.yard.as_deref(), env.present_value(names::CARGO_MANIFEST_DIR))
        && path_starts_with(Path::new(manifest), yard)
    {
        return off;
    }
    let mut leak_marks: Vec<String> = spellings_of(top).iter().filter_map(|p| p.to_str().map(str::to_string)).collect();
    if let Some(yard) = &roots.yard {
        leak_marks.extend(spellings_of(yard).iter().filter_map(|p| p.to_str().map(str::to_string)));
    }
    dedupe_leak_marks(&mut leak_marks);
    let mut named: Vec<TemplateRoot> = vec![TemplateRoot { name: "ws", spellings: spellings_of(top) }];
    if let Some(yard) = &roots.yard {
        named.push(TemplateRoot { name: "target", spellings: spellings_of(yard) });
    }
    if let Some(out) = &roots.out_dir {
        named.push(TemplateRoot { name: "outdir", spellings: spellings_of(out) });
    }
    if let Some(home) = &roots.cargo_home {
        named.push(TemplateRoot { name: "cargo-home", spellings: spellings_of(home) });
    }
    if let Some(sysroot) = &roots.sysroot {
        named.push(TemplateRoot { name: "sysroot", spellings: spellings_of(sysroot) });
    }
    let Some(templates) = PathTemplates::from_roots(&named) else { return off };

    let mut flags: Vec<(usize, String)> = Vec::new();
    for spelling in spellings_of(top) {
        flags.extend(flag(&spelling, WORKSPACE_ALIAS));
    }
    if let (Some(out), Some(krate)) = (&roots.out_dir, line.crate_name.as_deref()) {
        let to = format!("{OUT_DIR_ALIAS}/{krate}");
        for spelling in spellings_of(out) {
            flags.extend(flag(&spelling, &to));
        }
    }
    if let (Some(sysroot), Some(commit)) = (&roots.sysroot, handoff.commit.as_deref()) {
        let src = sysroot.join("lib").join("rustlib").join("src").join("rust");
        flags.extend(flag(&src, &format!("{SYSROOT_SOURCE_ALIAS}/{commit}")));
    }
    // rustc applies the last matching remap: the most specific prefix goes last.
    flags.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    flags.dedup();
    UnitRelocation { relocated: true, remaps: flags.into_iter().map(|(_, f)| f).collect(), templates, leak_marks }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rustcwrap::invocation::read_rustc_line;
    use crate::rustcwrap::route::read_handoff;
    use std::ffi::OsString;

    fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
        ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
    }

    fn roots() -> UnitRoots {
        UnitRoots {
            tree_top: Some(PathBuf::from("/nonexistent-wz/w")),
            yard: Some(PathBuf::from("/nonexistent-wz/w/target")),
            out_dir: Some(PathBuf::from("/nonexistent-wz/w/target/debug/build/x-1/out")),
            cargo_home: Some(PathBuf::from("/nonexistent-wz/cargo")),
            sysroot: Some(PathBuf::from("/nonexistent-wz/tc")),
        }
    }

    fn handoff(remap: &str) -> Handoff {
        read_handoff(&env_of(&[
            ("__WHIZZLER_GEN_ENGINE", "llvm"),
            ("__WHIZZLER_TREE_REMAP", remap),
            ("__WHIZZLER_TC_COMMIT", "abc123"),
        ]))
        .unwrap()
    }

    #[test]
    fn remap_flags_are_byte_identical_on_the_depot_and_direct_routes() {
        let env = env_of(&[("CARGO_MANIFEST_DIR", "/nonexistent-wz/w/x")]);
        let store = read_rustc_line(vec!["--crate-name".into(), "x".into(), "src/lib.rs".into()]).unwrap();
        let direct = read_rustc_line(vec!["--crate-name".into(), "x".into(), "src/lib.rs".into(), "-Cincremental=/i".into()]).unwrap();
        let a = plan_relocation(&handoff("1"), &store, &env, &roots());
        let b = plan_relocation(&handoff("1"), &direct, &env, &roots());
        assert!(a.relocated);
        assert_eq!(a.remaps, b.remaps);
        let rust_src = Path::new("/nonexistent-wz/tc").join("lib").join("rustlib").join("src").join("rust");
        assert_eq!(
            a.remaps,
            vec![
                "--remap-path-prefix=/nonexistent-wz/w=/whizzler-workspace".to_string(),
                format!("--remap-path-prefix={}={}", rust_src.display(), "/rustc/abc123"),
                "--remap-path-prefix=/nonexistent-wz/w/target/debug/build/x-1/out=/whizzler-out-dir/x".to_string(),
            ]
        );
    }

    #[test]
    fn relocation_is_off_for_user_remaps_packages_in_the_target_dir_and_when_disabled() {
        let env = env_of(&[]);
        let line = read_rustc_line(vec!["--crate-name".into(), "x".into(), "a.rs".into()]).unwrap();
        assert!(!plan_relocation(&handoff("0"), &line, &env, &roots()).relocated);
        let user = read_rustc_line(vec!["a.rs".into(), "--remap-path-prefix=/a=/b".into()]).unwrap();
        assert!(!plan_relocation(&handoff("1"), &user, &env, &roots()).relocated);
        let packaged = env_of(&[("CARGO_MANIFEST_DIR", "/nonexistent-wz/w/target/package/x-0.1.0")]);
        assert!(!plan_relocation(&handoff("1"), &line, &packaged, &roots()).relocated);
        let mut spaced = roots();
        spaced.tree_top = Some(PathBuf::from("/nonexistent-wz/my w"));
        assert!(!plan_relocation(&handoff("1"), &line, &env, &spaced).relocated);
    }

    #[test]
    fn leak_marks_dedupe_drops_superstrings_and_preserves_exact_coverage() {
        let env = env_of(&[("CARGO_MANIFEST_DIR", "/nonexistent-wz/w/x")]);
        let line = read_rustc_line(vec!["--crate-name".into(), "x".into(), "src/lib.rs".into()]).unwrap();
        let rel = plan_relocation(&handoff("1"), &line, &env, &roots());
        assert_eq!(rel.leak_marks, vec!["/nonexistent-wz/w".to_string()]);

        // Separate target dir outside workspace root keeps both distinct marks.
        let mut separate = roots();
        separate.yard = Some(PathBuf::from("/other-disk/target"));
        let rel_sep = plan_relocation(&handoff("1"), &line, &env, &separate);
        assert_eq!(
            rel_sep.leak_marks,
            vec!["/nonexistent-wz/w".to_string(), "/other-disk/target".to_string()]
        );

        // Exhaustive check: deduped marks match the exact same haystacks as the raw set.
        let raw = vec![
            "".to_string(),
            "/var/w".to_string(),
            "/var/w/target".to_string(),
            "/private/var/w".to_string(),
            "/private/var/w/target".to_string(),
            "/var/w".to_string(),
            "/ext/out".to_string(),
            "/ext/out/debug".to_string(),
        ];
        let mut deduped = raw.clone();
        dedupe_leak_marks(&mut deduped);
        assert_eq!(deduped, vec!["/var/w".to_string(), "/ext/out".to_string()]);

        let samples = [
            "clean binary bytes",
            "leaks /var/w/src/lib.rs",
            "leaks /var/w/target/debug/deps/libx.rlib",
            "leaks /private/var/w/target/debug/x",
            "leaks /ext/out/debug/build/a",
            "leaks /var/other/path",
            "leaks /ext/other",
        ];
        for sample in samples {
            let raw_hit = raw.iter().any(|m| !m.is_empty() && sample.contains(m.as_str()));
            let deduped_hit = deduped.iter().any(|m| sample.contains(m.as_str()));
            assert_eq!(raw_hit, deduped_hit, "mismatch on {sample:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_verbatim_spellings_include_non_verbatim_first() {
        let verbatim = Path::new(r"\\?\D:\nonexistent-wz\w");
        let spellings = spellings_of(verbatim);
        assert_eq!(spellings[0], PathBuf::from(r"D:\nonexistent-wz\w"));
        assert!(spellings.contains(&PathBuf::from(r"\\?\D:\nonexistent-wz\w")));

        let line = read_rustc_line(vec!["--crate-name".into(), "x".into(), "src/lib.rs".into()]).unwrap();
        let win_roots = UnitRoots {
            tree_top: Some(PathBuf::from(r"\\?\D:\nonexistent-wz\w")),
            yard: Some(PathBuf::from(r"\\?\D:\nonexistent-wz\w\target")),
            out_dir: None,
            cargo_home: None,
            sysroot: None,
        };
        let env = env_of(&[("CARGO_MANIFEST_DIR", r"D:\nonexistent-wz\w\x")]);
        let rel = plan_relocation(&handoff("1"), &line, &env, &win_roots);
        assert!(rel.relocated);
        assert!(rel.remaps.iter().any(|f| f == r"--remap-path-prefix=D:\nonexistent-wz\w=/whizzler-workspace"));

        let packaged = env_of(&[("CARGO_MANIFEST_DIR", r"D:\nonexistent-wz\w\target\package\x-0.1.0")]);
        assert!(!plan_relocation(&handoff("1"), &line, &packaged, &win_roots).relocated);
    }
}
