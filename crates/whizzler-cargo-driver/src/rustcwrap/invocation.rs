//! Reading one rustc command line (§2.4 steps 2–3): `@file` expansion and the facts the
//! wrapper needs. Anything it cannot read makes the caller run rustc unchanged.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

/// One-letter options that take a value, as the next argument or glued (`-Ldir`).
const VALUED_SHORT: &[&str] = &["-A", "-C", "-D", "-F", "-L", "-W", "-Z", "-l", "-o"];

/// Long options that take a value, as the next argument or after `=` (space-separated).
const VALUED_LONG: &str = "--allow --cap-lints --cfg --check-cfg --codegen --color --crate-attr --crate-name --crate-type \
     --deny --diagnostic-width --edition --emit --env-set --error-format --explain --extern \
     --extern-location --forbid --force-warn --json --out-dir --pretty --print --remap-path-prefix \
     --remap-path-scope --sysroot --target --unpretty --warn";

/// Options without a value.
const BARE_OPTIONS: &[&str] = &["-g", "-O", "--test", "-v", "--verbose", "-V", "--version", "-h", "--help", "-vV"];

/// Every fact the wrapper reads from a rustc command line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RustcLine {
    /// The analysed arguments (after `@file` expansion), in order.
    pub words: Vec<String>,
    pub crate_name: Option<String>,
    pub crate_types: Vec<String>,
    pub emits: Vec<String>,
    pub out_dir: Option<PathBuf>,
    pub out_file: Option<PathBuf>,
    pub input: Option<String>,
    pub externs: Vec<(String, Option<PathBuf>)>,
    pub search: Vec<(String, PathBuf)>,
    pub native_libs: Vec<(String, String)>,
    pub target: Option<String>,
    pub codegen: Vec<(String, Option<String>)>,
    pub unstable: Vec<String>,
    pub prints: Vec<String>,
    pub version_probe: bool,
    pub user_remap: bool,
    pub cap_lints: Option<String>,
    pub test_harness: bool,
    pub lints: Vec<String>,
    pub has_force_warn: bool,
    pub has_force_warn_unused_crate_deps: bool,
    pub json_unused_externs_silent: bool,
    pub has_response_file: bool,
}

impl RustcLine {
    /// True when any `--force-warn` lint requires running the full lint pass.
    /// Cargo 1.101+ passes `--json=...,unused-externs-silent --force-warn=unused_crate_dependencies`
    /// on every crate (checked in `rustc_metadata::creader`, independent of `lint_mod`);
    /// that silent pair alone does not block `fast_deps_skip`.
    pub fn has_blocking_force_warn(&self) -> bool {
        self.has_force_warn
            || (self.has_force_warn_unused_crate_deps && !self.json_unused_externs_silent)
    }
    pub fn knob(&self, name: &str) -> Option<&str> {
        self.codegen.iter().rev().find(|(k, _)| k == name).and_then(|(_, v)| v.as_deref())
    }

    pub fn has_knob(&self, name: &str) -> bool {
        self.codegen.iter().any(|(k, _)| k == name)
    }

    pub fn has_unstable(&self, prefix: &str) -> bool {
        let want = prefix.replace('_', "-");
        self.unstable.iter().any(|z| {
            let norm = z.replace('_', "-");
            norm == want || norm.starts_with(&format!("{want}="))
        })
    }

    /// A probe: no source input to compile (`-vV`, `--print …` reading stdin or nothing).
    pub fn asks_only(&self) -> bool {
        self.version_probe || matches!(self.input.as_deref(), None | Some("-"))
    }

    pub fn emits_link(&self) -> bool {
        self.emits.is_empty() || self.emits.iter().any(|e| e == "link")
    }

    /// Crate types that produce something a linker writes. A test harness (`--test`,
    /// which Cargo passes without `--crate-type`) is an executable too.
    pub fn links_artifact(&self) -> bool {
        self.emits_link() && (self.test_harness || self.crate_types.iter().any(|t| t != "rlib" && t != "lib"))
    }

    pub fn only_rlib(&self) -> bool {
        !self.crate_types.is_empty() && self.crate_types.iter().all(|t| t == "rlib" || t == "lib")
    }

    pub fn makes_macro_lib(&self) -> bool {
        self.crate_types.iter().any(|t| t == "proc-macro")
    }

    pub fn yields_exe(&self) -> bool {
        self.crate_types.iter().any(|t| t == "bin") || self.test_harness
    }

    pub fn is_setup_script(&self) -> bool {
        self.crate_name.as_deref().is_some_and(|n| n.starts_with("build_script_"))
    }

    pub fn panic_flavour(&self) -> &str {
        self.knob("panic").unwrap_or("unwind")
    }

    pub fn opt_level(&self) -> Option<&str> {
        self.knob("opt-level")
    }

    pub fn extra_filename(&self) -> &str {
        self.knob("extra-filename").unwrap_or("")
    }

    pub fn incremental(&self) -> bool {
        self.has_knob("incremental")
    }

    pub fn pulls_native_static(&self) -> bool {
        self.native_libs.iter().any(|(kind, _)| kind == "static" || kind.starts_with("static:"))
    }

    pub fn user_linker(&self) -> bool {
        self.has_knob("linker")
    }

    pub fn wants_whole_lto(&self) -> bool {
        self.knob("lto").is_some_and(|v| v != "off" && v != "no" && v != "n" && v != "false")
            || (self.has_knob("lto") && self.knob("lto").is_none())
            || self.has_knob("linker-plugin-lto")
    }

    /// The stem every output of this unit starts with (`<crate><extra>`).
    pub fn artifact_stem(&self) -> Option<String> {
        Some(format!("{}{}", self.crate_name.as_deref()?, self.extra_filename()))
    }

    /// The dep-info file rustc writes for this unit.
    pub fn depinfo_path(&self) -> Option<PathBuf> {
        if !self.emits.iter().any(|e| e == "dep-info" || e.starts_with("dep-info=")) {
            return None;
        }
        if let Some(explicit) = self.emits.iter().find_map(|e| e.strip_prefix("dep-info=")) {
            return Some(PathBuf::from(explicit));
        }
        Some(self.out_dir.as_ref()?.join(format!("{}.d", self.artifact_stem()?)))
    }

    /// The rlib this unit writes, if any.
    pub fn rlib_target(&self) -> Option<PathBuf> {
        if !self.crate_types.iter().any(|t| t == "rlib" || t == "lib") || !self.emits_link() {
            return None;
        }
        Some(self.out_dir.as_ref()?.join(format!("lib{}.rlib", self.artifact_stem()?)))
    }
}

/// Expands every `@file` argument (newline-separated, as Cargo writes it), in order.
/// Returns `None` when any argument is not UTF-8 or a response file cannot be read as UTF-8.
pub fn unfold_response_files(args: &[OsString]) -> Option<Vec<String>> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        let text = arg.to_str()?;
        if let Some(file) = text.strip_prefix('@') {
            let body = std::fs::read_to_string(file).ok()?;
            out.extend(body.lines().filter(|l| !l.is_empty()).map(str::to_string));
        } else {
            out.push(text.to_string());
        }
    }
    Some(out)
}

/// Splits one option into (name, glued value) when it is a known valued option.
fn split_option(word: &str) -> Option<(&'static str, Option<String>)> {
    fn known<'t>(mut table: impl Iterator<Item = &'t str>, name: &str) -> Option<&'t str> {
        table.find(|option| *option == name)
    }
    if word.starts_with("--") {
        return match word.split_once('=') {
            Some((name, value)) => known(VALUED_LONG.split_ascii_whitespace(), name).map(|n| (n, Some(value.to_owned()))),
            None => known(VALUED_LONG.split_ascii_whitespace(), word).map(|n| (n, None)),
        };
    }
    let name = word.get(..2).and_then(|head| known(VALUED_SHORT.iter().copied(), head))?;
    let glued = (word.len() > 2).then(|| word[2..].to_owned());
    Some((name, glued))
}

/// The words without `-C incremental=…` (either spelling).
pub fn drop_incremental(words: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(words.len());
    let mut i = 0;
    while i < words.len() {
        if words[i] == "-C" && words.get(i + 1).is_some_and(|v| v.starts_with("incremental=")) {
            i += 2;
            continue;
        }
        if !words[i].starts_with("-Cincremental=") {
            out.push(words[i].clone());
        }
        i += 1;
    }
    out
}

/// Reads the facts of a rustc command line; `None` when anything is unrecognised.
pub fn read_rustc_line(words: Vec<String>) -> Option<RustcLine> {
    let mut line = RustcLine::default();
    let mut i = 0;
    while i < words.len() {
        let word = words[i].as_str();
        i += 1;
        if word == "-" || !word.starts_with('-') {
            if line.input.is_some() {
                return None;
            }
            line.input = Some(word.to_string());
            continue;
        }
        if BARE_OPTIONS.contains(&word) {
            match word {
                "-V" | "--version" | "-vV" => line.version_probe = true,
                "--test" => line.test_harness = true,
                "-O" => line.codegen.push(("opt-level".into(), Some("2".into()))),
                "-g" => line.codegen.push(("debuginfo".into(), Some("2".into()))),
                "-h" | "--help" => line.version_probe = true,
                _ => {}
            }
            continue;
        }
        let (name, glued) = split_option(word)?;
        let value = match glued {
            Some(v) => v,
            None => {
                let v = words.get(i)?.clone();
                i += 1;
                v
            }
        };
        take_option(&mut line, name, value)?;
    }
    line.words = words;
    Some(line)
}

fn take_option(line: &mut RustcLine, name: &str, value: String) -> Option<()> {
    match name {
        "--crate-name" => line.crate_name = Some(value),
        "--crate-type" => line.crate_types.extend(value.split(',').map(str::to_string)),
        "--emit" => line.emits.extend(value.split(',').map(str::to_string)),
        "--out-dir" => line.out_dir = Some(PathBuf::from(value)),
        "-o" => line.out_file = Some(PathBuf::from(value)),
        "--target" => line.target = Some(value),
        "--print" => line.prints.push(value),
        "--cap-lints" => line.cap_lints = Some(value),
        "--json" => {
            for item in value.split(',') {
                match item {
                    "unused-externs-silent" => line.json_unused_externs_silent = true,
                    "unused-externs" => line.json_unused_externs_silent = false,
                    _ => {}
                }
            }
        }
        "--remap-path-prefix" | "--remap-path-scope" => line.user_remap = true,
        "-A" | "-W" | "-D" | "-F" | "--allow" | "--warn" | "--deny" | "--forbid" | "--force-warn" => {
            if name == "--force-warn" {
                if value.replace('-', "_") == "unused_crate_dependencies" {
                    line.has_force_warn_unused_crate_deps = true;
                } else {
                    line.has_force_warn = true;
                }
            }
            line.lints.push(value);
        }
        "--extern" => {
            let (spec, path) = value.split_once('=').map_or((value.as_str(), None), |(n, p)| (n, Some(PathBuf::from(p))));
            // `noprelude:core` and friends: the crate name is after the last colon.
            let name = spec.rsplit(':').next().unwrap_or_default().to_owned();
            line.externs.push((name, path));
        }
        "-L" => {
            let kinded = value.split_once('=').filter(|(k, _)| matches!(*k, "dependency" | "crate" | "native" | "framework" | "all"));
            let (kind, path) = kinded.unwrap_or(("all", value.as_str()));
            line.search.push((kind.to_owned(), PathBuf::from(path)));
        }
        "-l" => {
            let (kind, lib) = value.split_once('=').unwrap_or(("dylib", value.as_str()));
            line.native_libs.push((kind.to_owned(), lib.to_owned()));
        }
        "-C" | "--codegen" => {
            let (k, v) = match value.split_once('=') {
                Some((k, v)) => (k.to_string(), Some(v.to_string())),
                None => (value, None),
            };
            line.codegen.push((k.replace('_', "-"), v));
        }
        "-Z" => {
            if value.starts_with("remap-cwd-prefix") || value.starts_with("remap-path-scope") {
                line.user_remap = true;
            }
            line.unstable.push(value);
        }
        _ => {}
    }
    Some(())
}

/// The program words of a wrapper call: `rustc` alone, or `clippy-driver rustc`.
pub struct ProgramWords {
    pub programs: Vec<PathBuf>,
    pub rest: Vec<OsString>,
}

/// Splits `<rustc> args…` or `<clippy-driver> <rustc> args…`.
pub fn split_programs(args: Vec<OsString>) -> Option<ProgramWords> {
    let mut words = args.into_iter();
    let first = PathBuf::from(words.next()?);
    let mut programs = vec![first.clone()];
    let rest: Vec<OsString> = words.collect();
    if program_is(&first, "clippy-driver")
        && let Some(second) = rest.first()
        && program_is(Path::new(second), "rustc")
    {
        programs.push(PathBuf::from(second));
        return Some(ProgramWords { programs, rest: rest[1..].to_vec() });
    }
    Some(ProgramWords { programs, rest })
}

pub fn program_is(path: &Path, stem: &str) -> bool {
    let leaf = path.file_name().map(|l| l.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let leaf = leaf.strip_suffix(".exe").unwrap_or(&leaf);
    leaf == stem
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn rustc_line_reads_a_cargo_unit() {
        let line = read_rustc_line(words(
            "--crate-name foo --edition=2021 src/lib.rs --error-format=json --json=diagnostic-rendered-ansi,artifacts \
             --crate-type lib --emit=dep-info,metadata,link -C embed-bitcode=no -C debuginfo=2 -C metadata=abc \
             -C extra-filename=-abc --out-dir /w/target/debug/deps -L dependency=/w/target/debug/deps \
             --extern bar=/w/target/debug/deps/libbar-1.rmeta --extern noprelude:core -lstatic=z -Zthreads=8 \
             --target aarch64-apple-darwin -Cpanic=abort --cap-lints allow",
        ))
        .unwrap();
        let texts = [&line.crate_name, &line.input, &line.target, &line.cap_lints].map(|t| t.as_deref());
        assert_eq!(texts, [Some("foo"), Some("src/lib.rs"), Some("aarch64-apple-darwin"), Some("allow")]);
        assert_eq!((line.crate_types.join(","), line.emits.join(",")), ("lib".to_owned(), "dep-info,metadata,link".to_owned()));
        let rmeta = PathBuf::from("/w/target/debug/deps/libbar-1.rmeta");
        assert_eq!(line.externs, [("bar".to_owned(), Some(rmeta)), ("core".to_owned(), None)]);
        assert_eq!(line.search, [("dependency".to_owned(), PathBuf::from("/w/target/debug/deps"))]);
        assert_eq!((line.panic_flavour(), line.extra_filename()), ("abort", "-abc"));
        let deps = Path::new("/w/target/debug/deps");
        assert_eq!(line.depinfo_path(), Some(deps.join("foo-abc.d")));
        assert_eq!(line.rlib_target(), Some(deps.join("libfoo-abc.rlib")));
        let flags = [line.pulls_native_static(), line.has_unstable("threads"), line.only_rlib()];
        assert_eq!(flags, [true; 3]);
        assert!(!line.asks_only() && !line.links_artifact() && !line.user_remap);
    }

    #[test]
    fn valued_options_split_in_every_spelling() {
        assert_eq!(VALUED_LONG.split_ascii_whitespace().count(), 30);
        assert_eq!(split_option("--cfg=a=b"), Some(("--cfg", Some("a=b".into()))));
        assert_eq!(split_option("--cfg"), Some(("--cfg", None)));
        assert_eq!(split_option("--cfgx"), None);
        assert_eq!(split_option("--x=y"), None);
        assert_eq!(split_option("-L"), Some(("-L", None)));
        assert_eq!(split_option("-Lx=y"), Some(("-L", Some("x=y".into()))));
        assert_eq!(split_option("-q"), None);
    }

    #[test]
    fn rustc_line_counts_a_test_harness_as_linked() {
        let harness = read_rustc_line(words("--crate-name tests tests/t.rs --emit=dep-info,link --test -C debuginfo=2")).unwrap();
        assert!(harness.yields_exe() && harness.links_artifact(), "the patch-linker and link flags apply to test executables");
        let checked = read_rustc_line(words("--crate-name tests tests/t.rs --emit=dep-info,metadata --test")).unwrap();
        assert!(!checked.links_artifact(), "a check build of a harness links nothing");
    }

    #[test]
    fn rustc_line_recognises_probes_and_rejects_the_unknown() {
        assert!(read_rustc_line(words("-vV")).unwrap().asks_only());
        let probe = read_rustc_line(words("- --crate-name ___ --print=file-names --crate-type bin -Wwarnings")).unwrap();
        assert!(probe.asks_only());
        assert_eq!(probe.prints, vec!["file-names"]);
        assert!(read_rustc_line(words("--crate-name a src/a.rs --frobnicate")).is_none(), "unknown option");
        assert!(read_rustc_line(words("a.rs b.rs")).is_none(), "two inputs");
        assert!(read_rustc_line(words("--crate-name")).is_none(), "missing value");
        let remap = read_rustc_line(words("a.rs --remap-path-prefix=/a=/b")).unwrap();
        assert!(remap.user_remap);
        assert!(read_rustc_line(words("a.rs -Zremap-cwd-prefix=.")).unwrap().user_remap);
    }

    #[test]
    fn response_files_expand_multiple_in_order_and_fail_closed() {
        let dir = crate::chores::burrow::scratch_den("rsp-multi");
        let file1 = dir.join("first.args");
        let file2 = dir.join("second.args");
        std::fs::write(&file1, "--crate-name\nfoo\r\n").unwrap();
        std::fs::write(&file2, "--edition=2021\nsrc/lib.rs\n").unwrap();
        let mut at1 = OsString::from("@");
        at1.push(&file1);
        let mut at2 = OsString::from("@");
        at2.push(&file2);

        let single = unfold_response_files(&[OsString::from("-v"), at1.clone()]);
        assert_eq!(single.as_deref(), Some(&["-v", "--crate-name", "foo"].map(String::from)[..]));

        let multi = unfold_response_files(&[
            at1.clone(),
            OsString::from("--crate-type"),
            OsString::from("lib"),
            at2.clone(),
            OsString::from("-v"),
        ]);
        assert_eq!(
            multi.as_deref(),
            Some(&["--crate-name", "foo", "--crate-type", "lib", "--edition=2021", "src/lib.rs", "-v"].map(String::from)[..])
        );

        let repeated = unfold_response_files(&[at1.clone(), at1]);
        assert_eq!(
            repeated.as_deref(),
            Some(&["--crate-name", "foo", "--crate-name", "foo"].map(String::from)[..])
        );

        // Missing response file anywhere in the arg list fails closed.
        assert_eq!(unfold_response_files(&[at2, OsString::from("@/no/such/file")]), None);
        assert_eq!(unfold_response_files(&[OsString::from("@/no/such/file")]), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_arguments_are_unreadable() {
        use std::os::unix::ffi::OsStringExt;
        assert!(unfold_response_files(&[OsString::from_vec(vec![b'a', 0xff])]).is_none());
    }

    #[test]
    fn programs_split_clippy_from_rustc() {
        let os = |w: &str| OsString::from(w);
        let both = split_programs(vec![os("/t/clippy-driver"), os("/t/rustc"), os("-vV")]).unwrap();
        assert_eq!((both.programs.len(), both.rest), (2, vec![os("-vV")]));
        let plain = split_programs(vec![os("/t/rustc"), os("-vV")]).unwrap();
        assert_eq!(plain.programs, [PathBuf::from("/t/rustc")]);
    }

    #[test]
    fn rustc_line_tracks_force_warn_separately_from_other_lints() {
        let normal = read_rustc_line(words("--crate-name a src/lib.rs -W warnings --deny unused")).unwrap();
        assert!(!normal.has_blocking_force_warn());
        let eq = read_rustc_line(words("--crate-name a src/lib.rs --force-warn=warnings")).unwrap();
        assert!(eq.has_blocking_force_warn());
        assert_eq!(eq.lints, vec!["warnings"]);
        let sep = read_rustc_line(words("--crate-name a src/lib.rs --force-warn dead_code")).unwrap();
        assert!(sep.has_blocking_force_warn());
        assert_eq!(sep.lints, vec!["dead_code"]);
        let cargo_silent = read_rustc_line(words(
            "--crate-name a src/lib.rs --json=artifacts,unused-externs-silent --force-warn=unused_crate_dependencies",
        ))
        .unwrap();
        assert!(!cargo_silent.has_blocking_force_warn());
        let loud_unused = read_rustc_line(words(
            "--crate-name a src/lib.rs --force-warn=unused_crate_dependencies",
        ))
        .unwrap();
        assert!(loud_unused.has_blocking_force_warn());
        let loud_override = read_rustc_line(words(
            "--crate-name a src/lib.rs --json=unused-externs-silent --json=unused-externs --force-warn=unused_crate_dependencies",
        ))
        .unwrap();
        assert!(loud_override.has_blocking_force_warn());
    }
}
