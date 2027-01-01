//! Role detection from the raw OS arguments (§2.1), before any UTF-8 decoding.
//!
//! The order of the checks is a contract: earlier rules guard against markers that
//! leak into child processes. Arguments stay `OsString` throughout, so row 4
//! (non-UTF-8 argv) never needs a role of its own: such arguments are routed by the
//! remaining rows and handed on byte for byte.

use std::{
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
};

use crate::envplan::names;

/// The first argument of the build-script shim mode (§2.7, contract).
pub const MODE_BUILD_SCRIPT: &str = "--whizzler-build-script";
/// The first argument of the whole-tree recorder mode (§2.8, contract).
pub const MODE_RECORD_CAST: &str = "__record-replay";
/// The first argument of the prepare-base mode (Appendix A §4).
pub const MODE_STAGE_BASE: &str = "__stage-base";
/// The first argument of the detached fast-edit indexer mode.
pub const MODE_NOTE_HOTEDIT: &str = "__note-hotedit";
/// The first argument of the detached warm-pool prewarm mode.
pub const MODE_PREWARM_POOL: &str = "__prewarm-pool";
/// The first argument of the detached automatic depot-cap trim mode.
pub const MODE_AUTO_TRIM: &str = "__auto-trim";
/// The first argument of the detached target-profile sweep mode.
pub const MODE_SWEEP_TARGET: &str = "__sweep-target";
/// The first argument of the detached staged-unit depot shelving mode.
pub const MODE_SHELVE_STAGED: &str = "__shelve-staged";
/// The ccache compiler-check probe alias (Appendix A §4).
pub const IDENTITY_PROBE_ALIAS: &str = "whizzler-cc-id";
/// Internal handoff carrying the intercepted compiler alias when a thin wrapper
/// (`whizzler-cc.exe` on Windows) delegates to `whizzler.exe` without `exec`/`arg0`.
pub const CC_ARGV0_HANDOFF: &str = "__WHIZZLER_CC_ARGV0";
/// argv[0] names that make the binary a C/C++ compiler (§2.1 row 1).
pub const CC_ALIAS_LEAVES: [&str; 8] = ["cc", "c++", "clang", "clang++", "gcc", "g++", "cl", "clang-cl"];

/// What this process is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Row 1: argv[0] is a C/C++ compiler alias.
    NativeCompiler,
    /// Row 2: argv[0] is `whizzler-cc-id` and the native-wrapper marker is set.
    CompilerIdentity,
    /// Row 3: rustdoc marker set and a flag or response file outside a linker redirect.
    RustdocWrapper,
    /// Row 5: `--whizzler-build-script <real> <root> [args…]`.
    BuildScriptShim,
    /// Symlinked build-script shim (`argv[0]` paired with `<argv[0]>.wz-shim`).
    BuildScriptSymlink,
    /// Row 5: `__record-replay <job>`.
    CastRecorder,
    /// Row 5: `__stage-base <prev> <prepared>`.
    StageBase,
    /// Row 5: `__note-hotedit <job>`.
    NoteHotedit,
    /// Row 5: `__prewarm-pool <job>`.
    PrewarmPool,
    /// Row 5: `__auto-trim <depot_root> <home>`.
    AutoTrim,
    /// Row 5: `__sweep-target <shelf>`.
    SweepTarget,
    /// Row 5: `__shelve-staged <job>`.
    ShelveStaged,
    /// Row 6: linker marker set outside an explicit compiler or internal invocation.
    Linker,
    /// Row 7: wrapper marker set and the first argument names rustc or clippy-driver, or
    /// the second does (Cargo put a user workspace wrapper first).
    RustcWrapper,
    /// Row 8: anything else.
    UserCommand,
}

/// Resolves the path of a build-script shim paired with `<exe>.wz-shim` from `argv[0]`.
/// On Windows, also checks `<argv[0]>.exe` and (when `argv[0]` lacks a directory or `.exe`
/// extension) `std::env::current_exe()` when its file stem matches `argv[0]`.
pub(crate) fn resolve_build_script_shim_path(argv0: &OsStr) -> Option<PathBuf> {
    let leaf = program_leaf(argv0);
    if leaf.is_empty() || leaf_is(&leaf, "whizzler") {
        return None;
    }
    let direct = Path::new(argv0);
    #[cfg(windows)]
    {
        let has_exe_ext = direct
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"));
        if !has_exe_ext {
            let mut with_exe = argv0.to_os_string();
            with_exe.push(".exe");
            let cand = PathBuf::from(with_exe);
            if whizzler_depot::read_build_script_shim(&cand).is_some() {
                return Some(cand);
            }
        }
    }
    if whizzler_depot::read_build_script_shim(direct).is_some() {
        return Some(direct.to_path_buf());
    }
    #[cfg(windows)]
    {
        let has_exe_ext = direct
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"));
        let has_dir = direct.parent().is_some_and(|p| !p.as_os_str().is_empty());
        if (!has_dir || !has_exe_ext)
            && let Ok(exe) = std::env::current_exe()
            && program_leaf(exe.as_os_str()) == leaf
            && whizzler_depot::read_build_script_shim(&exe).is_some()
        {
            return Some(exe);
        }
    }
    None
}

/// Classifies the process from `argv` and an environment lookup.
pub fn classify_role(argv: &[OsString], env: &dyn Fn(&str) -> Option<OsString>) -> Role {
    let marker = |name: &str| env(name).is_some_and(|v| !v.is_empty());
    let argv0_leaf = argv.first().map(|a| program_leaf(a)).unwrap_or_default();
    if CC_ALIAS_LEAVES.iter().any(|name| leaf_is(&argv0_leaf, name)) {
        return Role::NativeCompiler;
    }
    if leaf_is(&argv0_leaf, IDENTITY_PROBE_ALIAS) && marker(names::ROLE_CC) {
        return Role::CompilerIdentity;
    }
    if leaf_is(&argv0_leaf, "whizzler")
        && let Some(handed) = env(CC_ARGV0_HANDOFF).filter(|v| !v.is_empty())
    {
        let handed_leaf = program_leaf(&handed);
        if CC_ALIAS_LEAVES.iter().any(|name| leaf_is(&handed_leaf, name)) {
            return Role::NativeCompiler;
        }
        if leaf_is(&handed_leaf, IDENTITY_PROBE_ALIAS) && marker(names::ROLE_CC) {
            return Role::CompilerIdentity;
        }
    }
    if !argv0_leaf.is_empty()
        && !leaf_is(&argv0_leaf, "whizzler")
        && let Some(argv0) = argv.first()
        && resolve_build_script_shim_path(argv0).is_some()
    {
        return Role::BuildScriptSymlink;
    }
    let first = argv.get(1).map(OsString::as_os_str);
    if let Some(mode) = first.and_then(internal_mode_of) {
        return mode;
    }
    // Tests set ROLE_RUSTDOC for all of Cargo. Direct rustc inherits it
    // alongside the unit's ROLE_LINK. Both tools accept flags and @response files.
    let link = marker(names::ROLE_LINK);
    if first.is_some_and(starts_with_dash_or_at) {
        if link {
            return Role::Linker;
        }
        if marker(names::ROLE_RUSTDOC) {
            return Role::RustdocWrapper;
        }
    }
    let first_is_rustc = first.is_some_and(names_rustc);
    let first_is_rustdoc = first.is_some_and(names_rustdoc);
    if marker(names::ROLE_RUSTDOC)
        && first_is_rustdoc
        && (reads_as_rustc(&argv[2..]) || is_version_probe(&argv[2..]) || is_target_info_probe(&argv[2..]))
    {
        return Role::RustdocWrapper;
    }
    let layered = argv.get(2).is_some_and(|second| names_rustc(second));
    if marker(names::ROLE_WRAPPER) && (first_is_rustc || layered) {
        return Role::RustcWrapper;
    }
    if link && !first_is_rustc && !first_is_rustdoc {
        return Role::Linker;
    }
    // Ruling on §2.1 vs §2.4: argv shape wins. A hand-set `RUSTC_WRAPPER=whizzler` makes
    // Cargo run `whizzler <path to rustc> …` without the marker; that is wrapper mode too.
    if first.is_some_and(is_rustc_path) {
        return Role::RustcWrapper;
    }
    // With RUSTC unset too, Cargo runs `whizzler rustc -vV` (or `rustc.exe` on Windows):
    // a bare `rustc` / `rustc.exe` is wrapper mode inside Cargo, outside a whizzler session,
    // when the rest reads as a compiler command line. Otherwise it is `whizzler rustc` (cargo rustc).
    let bare_rustc = first.is_some_and(|f| is_bare_program(f, "rustc") || is_bare_program(f, "clippy-driver"))
        && !marker(names::SESSION);
    if bare_rustc && env(names::CARGO).is_some() && reads_as_rustc(&argv[2..]) {
        return Role::RustcWrapper;
    }
    // Cargo's version (`rustc -vV`) and target-info (`rustc - --crate-name ___ --print=…`)
    // probes run without `CARGO` set on stable Cargo; their shape alone marks a compiler call.
    if bare_rustc && (is_version_probe(&argv[2..]) || is_target_info_probe(&argv[2..])) {
        return Role::RustcWrapper;
    }
    // Hand-set `RUSTDOC_WRAPPER=whizzler`: `<path to rustdoc[.exe]> …` or bare `rustdoc[.exe]`.
    if first.is_some_and(is_rustdoc_path) {
        return Role::RustdocWrapper;
    }
    let bare_rustdoc = first.is_some_and(|f| is_bare_program(f, "rustdoc")) && !marker(names::SESSION);
    if bare_rustdoc && env(names::CARGO).is_some() && reads_as_rustc(&argv[2..]) {
        return Role::RustdocWrapper;
    }
    if bare_rustdoc && (is_version_probe(&argv[2..]) || is_target_info_probe(&argv[2..])) {
        return Role::RustdocWrapper;
    }
    Role::UserCommand
}

/// Cargo's version probe (`rustc -vV`). `cargo rustc -vV` is never valid Cargo syntax.
fn is_version_probe(rest: &[OsString]) -> bool {
    rest.len() == 1 && rest[0] == "-vV"
}

/// The arguments hold both `--crate-name ___` and a `--print` form (before `--`).
fn is_target_info_probe(rest: &[OsString]) -> bool {
    let words: Vec<_> = rest.iter().map(|a| a.to_string_lossy()).take_while(|a| a != "--").collect();
    let probe_name = words.iter().any(|w| w == "--crate-name=___") || words.windows(2).any(|p| p[0] == "--crate-name" && p[1] == "___");
    let prints = words.iter().any(|w| w == "--print" || w.starts_with("--print="));
    probe_name && prints
}

/// Some argument before `--` is one only a compiler command line has: `-vV`, `--print`,
/// `--crate-name`, `-` (stdin), an `@file` or a `.rs` path.
fn reads_as_rustc(rest: &[OsString]) -> bool {
    rest.iter().map(|a| a.to_string_lossy()).take_while(|a| a != "--").any(|a| {
        a == "-vV"
            || a == "-"
            || a == "--print"
            || a.starts_with("--print=")
            || a == "--crate-name"
            || a.starts_with("--crate-name=")
            || (a.starts_with('@') && a.len() > 1)
            || a.ends_with(".rs")
    })
}

/// A path (not a bare word) to an existing rustc or clippy-driver executable.
fn is_rustc_path(arg: &OsStr) -> bool {
    let path = std::path::Path::new(arg);
    names_rustc(arg) && path.parent().is_some_and(|p| !p.as_os_str().is_empty()) && path.is_file()
}

/// A path (not a bare word) to an existing rustdoc executable.
fn is_rustdoc_path(arg: &OsStr) -> bool {
    let path = std::path::Path::new(arg);
    names_rustdoc(arg) && path.parent().is_some_and(|p| !p.as_os_str().is_empty()) && path.is_file()
}

/// True when `arg` is a bare program name (no directory separator) matching `stem`,
/// accepting a case-insensitive `.exe` suffix (e.g. `rustc`, `rustc.exe`, `RUSTC.EXE`).
fn is_bare_program(arg: &OsStr, stem: &str) -> bool {
    let Some(text) = arg.to_str() else {
        return false;
    };
    if text.contains(['/', '\\']) {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    let stripped = lower.strip_suffix(".exe").unwrap_or(&lower);
    stripped == stem
}

fn internal_mode_of(arg: &OsStr) -> Option<Role> {
    if arg == MODE_BUILD_SCRIPT {
        Some(Role::BuildScriptShim)
    } else if arg == MODE_RECORD_CAST {
        Some(Role::CastRecorder)
    } else if arg == MODE_STAGE_BASE {
        Some(Role::StageBase)
    } else if arg == MODE_NOTE_HOTEDIT {
        Some(Role::NoteHotedit)
    } else if arg == MODE_PREWARM_POOL {
        Some(Role::PrewarmPool)
    } else if arg == MODE_AUTO_TRIM {
        Some(Role::AutoTrim)
    } else if arg == MODE_SWEEP_TARGET {
        Some(Role::SweepTarget)
    } else if arg == MODE_SHELVE_STAGED {
        Some(Role::ShelveStaged)
    } else {
        None
    }
}

fn starts_with_dash_or_at(arg: &OsStr) -> bool {
    let bytes = arg.as_encoded_bytes();
    bytes.first() == Some(&b'-') || (bytes.first() == Some(&b'@') && bytes.len() > 1)
}

/// The file name of a program path as lossy text, without `.exe` on Windows.
fn program_leaf(arg: &OsStr) -> String {
    let leaf = Path::new(arg).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if cfg!(windows) {
        let lower = leaf.to_ascii_lowercase();
        if let Some(stem) = lower.strip_suffix(".exe") {
            return stem.to_string();
        }
        return lower;
    }
    leaf
}

fn leaf_is(leaf: &str, name: &str) -> bool {
    if cfg!(windows) { leaf.eq_ignore_ascii_case(name) } else { leaf == name }
}

/// True when the argument's file name is `rustc` or `clippy-driver`
/// (case-insensitive, with optional `.exe`).
pub fn names_rustc(arg: &OsStr) -> bool {
    let leaf = Path::new(arg).file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let stem = leaf.strip_suffix(".exe").unwrap_or(&leaf);
    stem == "rustc" || stem == "clippy-driver"
}

/// True when the argument's file name is `rustdoc` (case-insensitive, with optional `.exe`).
pub fn names_rustdoc(arg: &OsStr) -> bool {
    let leaf = Path::new(arg).file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let stem = leaf.strip_suffix(".exe").unwrap_or(&leaf);
    stem == "rustdoc"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(parts: &[&str]) -> Vec<OsString> {
        parts.iter().map(OsString::from).collect()
    }

    fn with_env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<OsString> {
        move |name| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| OsString::from(v))
    }

    #[test]
    fn routing_row1_native_compiler_by_argv0_needs_no_environment() {
        let none = with_env(&[]);
        for name in CC_ALIAS_LEAVES {
            let path = format!("/alias/{name}");
            assert_eq!(classify_role(&argv(&[&path, "-c", "a.c"]), &none), Role::NativeCompiler, "{name}");
        }
        assert_eq!(classify_role(&argv(&["/x/ccx", "build"]), &none), Role::UserCommand);
        // Thin wrapper handoff (`whizzler-cc.exe` -> `whizzler.exe` on Windows).
        let handed_cl = with_env(&[(CC_ARGV0_HANDOFF, "cl")]);
        assert_eq!(classify_role(&argv(&["whizzler", "/c", "a.c"]), &handed_cl), Role::NativeCompiler);
        let handed_id = with_env(&[(CC_ARGV0_HANDOFF, IDENTITY_PROBE_ALIAS), ("__WHIZZLER_ROLE_CC", "1")]);
        assert_eq!(classify_role(&argv(&["whizzler", "/usr/bin/cl"]), &handed_id), Role::CompilerIdentity);
        #[cfg(windows)]
        {
            for win_leaf in [
                r"C:\alias\cl.exe",
                r"C:\alias\CL.EXE",
                r"C:\alias\Cl.Exe",
                r"C:\alias\clang-cl.exe",
                r"C:\alias\CLANG-CL.EXE",
            ] {
                assert_eq!(classify_role(&argv(&[win_leaf, "/c", "a.c"]), &none), Role::NativeCompiler, "{win_leaf}");
            }
            let handed_win = with_env(&[(CC_ARGV0_HANDOFF, r"C:\alias\CL.EXE")]);
            assert_eq!(classify_role(&argv(&[r"C:\bin\whizzler.exe", "/c", "a.c"]), &handed_win), Role::NativeCompiler);
        }
    }

    #[test]
    fn routing_row2_identity_probe_needs_the_marker() {
        let marked = with_env(&[("__WHIZZLER_ROLE_CC", "1")]);
        let none = with_env(&[]);
        let args = argv(&["/a/whizzler-cc-id", "/usr/bin/cc"]);
        assert_eq!(classify_role(&args, &marked), Role::CompilerIdentity);
        assert_eq!(classify_role(&args, &none), Role::UserCommand);
    }

    #[test]
    fn routing_row3_rustdoc_only_for_flags_and_never_for_internal_modes() {
        let doc = with_env(&[("__WHIZZLER_RUSTDOC", "1")]);
        assert_eq!(classify_role(&argv(&["whizzler", "--test", "src/lib.rs"]), &doc), Role::RustdocWrapper);
        assert_eq!(classify_role(&argv(&["whizzler", "--whizzler-build-script", "a", "b"]), &doc), Role::BuildScriptShim);
        assert_eq!(classify_role(&argv(&["whizzler", "__record-replay", "j"]), &doc), Role::CastRecorder);
        assert_eq!(classify_role(&argv(&["whizzler", "__stage-base", "a", "b"]), &doc), Role::StageBase);
        assert_eq!(classify_role(&argv(&["whizzler", "__note-hotedit", "j"]), &doc), Role::NoteHotedit);
        assert_eq!(classify_role(&argv(&["whizzler", "__prewarm-pool", "j"]), &doc), Role::PrewarmPool);
        assert_eq!(classify_role(&argv(&["whizzler", "build"]), &doc), Role::UserCommand);
    }

    #[cfg(unix)]
    #[test]
    fn routing_row4_non_utf8_arguments_route_by_the_later_rows() {
        use std::os::unix::ffi::OsStringExt;
        let bad = OsString::from_vec(vec![b'x', 0xff, b'y']);
        let wrapper = with_env(&[("__WHIZZLER_WRAPPER", "1")]);
        let args = vec![OsString::from("whizzler"), OsString::from("/tc/bin/rustc"), bad.clone()];
        assert_eq!(classify_role(&args, &wrapper), Role::RustcWrapper);
        let none = with_env(&[]);
        let args = vec![OsString::from("whizzler"), OsString::from("build"), bad];
        assert_eq!(classify_role(&args, &none), Role::UserCommand);
    }

    #[test]
    fn routing_row5_internal_modes() {
        let none = with_env(&[]);
        assert_eq!(classify_role(&argv(&["w", "--whizzler-build-script", "r", "d"]), &none), Role::BuildScriptShim);
        assert_eq!(classify_role(&argv(&["w", "__record-replay", "job"]), &none), Role::CastRecorder);
        assert_eq!(classify_role(&argv(&["w", "__stage-base", "p", "q"]), &none), Role::StageBase);
        assert_eq!(classify_role(&argv(&["w", "__note-hotedit", "job"]), &none), Role::NoteHotedit);
        assert_eq!(classify_role(&argv(&["w", "__prewarm-pool", "job"]), &none), Role::PrewarmPool);
        assert_eq!(classify_role(&argv(&["w", "__auto-trim", "/d", "/h"]), &none), Role::AutoTrim);
        assert_eq!(classify_role(&argv(&["w", "__sweep-target", "/t/debug"]), &none), Role::SweepTarget);
    }

    #[test]
    fn routing_row6_linker_unless_the_first_argument_is_rustc() {
        let link = with_env(&[("__WHIZZLER_ROLE_LINK", "1"), ("__WHIZZLER_WRAPPER", "1")]);
        assert_eq!(classify_role(&argv(&["w", "-o", "out", "a.o"]), &link), Role::Linker);
        assert_eq!(classify_role(&argv(&["w", "/tc/rustc", "-vV"]), &link), Role::RustcWrapper);
    }

    #[test]
    fn routing_direct_test_link_overrides_inherited_rustdoc() {
        let cargo = with_env(&[(names::ROLE_WRAPPER, "1"), (names::ROLE_RUSTDOC, "1")]);
        let role = |args: &[&str]| classify_role(&argv(args), &cargo);
        assert_eq!(role(&["whizzler", "/tc/rustc", "--test", "src/main.rs"]), Role::RustcWrapper);
        assert_eq!(role(&["whizzler", "--test", "src/lib.rs"]), Role::RustdocWrapper);
        assert_eq!(role(&["whizzler", "test", "--no-run"]), Role::UserCommand);

        for value in ["1", "capture"] {
            let child = |key: &str| match key {
                names::ROLE_LINK => Some(OsString::from(value)),
                names::REAL_LINKER => Some(OsString::from("/usr/bin/cc")),
                _ => cargo(key),
            };
            let role = |args: &[&str]| classify_role(&argv(args), &child);
            assert_eq!(role(&["whizzler", "-m64", "symbols.o", "-o", "probe"]), Role::Linker);
            assert_eq!(role(&["whizzler", "-arch", "arm64", "main.o"]), Role::Linker);
            assert_eq!(role(&["whizzler", "@/tmp/linker-arguments"]), Role::Linker);
            assert_eq!(role(&["whizzler", "-o", "rustc", "main.o"]), Role::Linker);
            assert_eq!(role(&["whizzler", "/tc/rustc", "-vV"]), Role::RustcWrapper);
            assert_eq!(role(&["whizzler", "/u/ws-wrap", "/tc/rustc", "-vV"]), Role::RustcWrapper);
            assert_eq!(role(&["whizzler", "/tc/rustdoc", "-vV"]), Role::RustdocWrapper);
            assert_eq!(role(&["whizzler", MODE_BUILD_SCRIPT, "real", "root"]), Role::BuildScriptShim);
            assert_eq!(role(&["whizzler", MODE_STAGE_BASE, "a", "b"]), Role::StageBase);
        }
    }

    #[test]
    fn routing_row7_wrapper_for_rustc_and_clippy_driver() {
        let wrapper = with_env(&[("__WHIZZLER_WRAPPER", "1")]);
        assert_eq!(classify_role(&argv(&["w", "/tc/bin/rustc", "-vV"]), &wrapper), Role::RustcWrapper);
        assert_eq!(classify_role(&argv(&["w", "clippy-driver", "x.rs"]), &wrapper), Role::RustcWrapper);
        // A hand-set RUSTC_WRAPPER: no marker, but a path to a real rustc comes first.
        let tc = std::env::temp_dir().join(format!("wz-routing-{}", std::process::id()));
        std::fs::create_dir_all(&tc).unwrap();
        let real = tc.join(if cfg!(windows) { "rustc.exe" } else { "rustc" });
        std::fs::write(&real, b"").unwrap();
        let none = with_env(&[]);
        let by_hand = vec![OsString::from("w"), real.clone().into_os_string(), OsString::from("-vV")];
        assert_eq!(classify_role(&by_hand, &none), Role::RustcWrapper);
        assert_eq!(classify_role(&argv(&["w", "rustc", "--lib"]), &none), Role::UserCommand, "a bare word is `whizzler rustc`");
        assert_eq!(classify_role(&argv(&["w", "/no/such/rustc", "-vV"]), &none), Role::UserCommand);
        let _ = std::fs::remove_dir_all(&tc);
        // A user workspace wrapper first: `<wrapper> <rustc> args…`.
        assert_eq!(classify_role(&argv(&["w", "/u/ws-wrap", "/tc/bin/rustc", "-vV"]), &wrapper), Role::RustcWrapper);
        assert_eq!(classify_role(&argv(&["w", "RUSTC", "x.rs"]), &wrapper), Role::RustcWrapper);
        assert_eq!(classify_role(&argv(&["w", "build"]), &wrapper), Role::UserCommand);
    }

    #[test]
    fn routing_bare_rustc_is_the_wrapper_only_inside_cargo_and_outside_a_session() {
        let cargo = with_env(&[("CARGO", "/tc/bin/cargo")]);
        for shape in [&["w", "rustc", "-vV"][..], &["w", "rustc", "-", "--crate-name", "___", "--print=file-names"], &["w", "rustc", "--crate-name", "a", "src/lib.rs"], &["w", "rustc", "@args"]] {
            assert_eq!(classify_role(&argv(shape), &cargo), Role::RustcWrapper, "{shape:?}");
        }
        // `whizzler rustc` as `cargo rustc`: no compiler-shaped argument, outside Cargo,
        // or inside a whizzler session.
        assert_eq!(classify_role(&argv(&["w", "rustc", "--lib", "--", "-vV"]), &cargo), Role::UserCommand);
        assert_eq!(classify_role(&argv(&["w", "rustc"]), &cargo), Role::UserCommand);
        assert_eq!(classify_role(&argv(&["w", "rustc", "--crate-name", "a", "src/lib.rs"]), &with_env(&[])), Role::UserCommand);
        let session = with_env(&[("CARGO", "/tc/bin/cargo"), ("__WHIZZLER_SESSION", "s")]);
        assert_eq!(classify_role(&argv(&["w", "rustc", "-vV"]), &session), Role::UserCommand);
    }

    #[test]
    fn routing_target_info_probe_is_the_wrapper_even_without_cargo() {
        let none = with_env(&[]);
        assert_eq!(classify_role(&argv(&["w", "rustc", "-vV"]), &none), Role::RustcWrapper);
        assert_eq!(classify_role(&argv(&["w", "rustc", "--", "-vV"]), &none), Role::UserCommand);
        assert_eq!(classify_role(&argv(&["w", "rustc", "-vV"]), &with_env(&[("__WHIZZLER_SESSION", "s")])), Role::UserCommand);
        let probe = ["w", "rustc", "-", "--crate-name", "___", "--print=file-names", "--crate-type", "bin"];
        assert_eq!(classify_role(&argv(&probe), &none), Role::RustcWrapper);
        assert_eq!(classify_role(&argv(&["w", "rustc", "-", "--crate-name=___", "--print", "cfg"]), &none), Role::RustcWrapper);
        // Both parts are needed, before `--`, and never inside a session.
        assert_eq!(classify_role(&argv(&["w", "rustc", "-", "--crate-name", "___"]), &none), Role::UserCommand);
        assert_eq!(classify_role(&argv(&["w", "rustc", "--crate-name", "app", "--print=cfg"]), &none), Role::UserCommand);
        assert_eq!(classify_role(&argv(&["w", "rustc", "--", "--crate-name", "___", "--print=cfg"]), &none), Role::UserCommand);
        assert_eq!(classify_role(&argv(&probe), &with_env(&[("__WHIZZLER_SESSION", "s")])), Role::UserCommand);
    }

    #[test]
    fn routing_row8_user_command_and_empty_markers() {
        let empty = with_env(&[("__WHIZZLER_WRAPPER", ""), ("__WHIZZLER_ROLE_LINK", "")]);
        assert_eq!(classify_role(&argv(&["w", "rustc"]), &empty), Role::UserCommand);
        assert_eq!(classify_role(&argv(&["w"]), &empty), Role::UserCommand);
        assert_eq!(classify_role(&[], &empty), Role::UserCommand);
    }

    #[test]
    fn routing_matches_windows_exe_variants_for_rustc_and_rustdoc() {
        let none = with_env(&[]);
        let cargo = with_env(&[("CARGO", r"C:\tc\bin\cargo.exe")]);
        let session = with_env(&[("CARGO", r"C:\tc\bin\cargo.exe"), ("__WHIZZLER_SESSION", "s")]);
        let doc_marker = with_env(&[("__WHIZZLER_RUSTDOC", "1")]);

        // Bare `rustc.exe` / `RUSTC.EXE` / `clippy-driver.exe` as `RUSTC_WRAPPER`.
        for exe in ["rustc.exe", "RUSTC.EXE", "Rustc.Exe", "clippy-driver.exe"] {
            assert_eq!(classify_role(&argv(&["w", exe, "-vV"]), &none), Role::RustcWrapper, "{exe} -vV");
            assert_eq!(
                classify_role(&argv(&["w", exe, "-", "--crate-name", "___", "--print=cfg"]), &none),
                Role::RustcWrapper,
                "{exe} target-info probe"
            );
            assert_eq!(
                classify_role(&argv(&["w", exe, "--crate-name", "app", "src/lib.rs"]), &cargo),
                Role::RustcWrapper,
                "{exe} compile inside Cargo"
            );
            assert_eq!(
                classify_role(&argv(&["w", exe, "-vV"]), &session),
                Role::UserCommand,
                "{exe} stays UserCommand inside a session"
            );
        }
        assert_eq!(classify_role(&argv(&["w", "rustc.exe", "--lib"]), &cargo), Role::UserCommand);
        assert_eq!(classify_role(&argv(&["w", "/no/such/rustc.exe", "-vV"]), &none), Role::UserCommand);

        // `rustdoc.exe` / `RUSTDOC.EXE` wrapper invocations and `@rsp` with `ROLE_RUSTDOC`.
        assert_eq!(classify_role(&argv(&["w", "@doc-args.rsp"]), &doc_marker), Role::RustdocWrapper);
        for exe in ["rustdoc", "rustdoc.exe", "RUSTDOC.EXE"] {
            assert_eq!(classify_role(&argv(&["w", exe, "-vV"]), &none), Role::RustdocWrapper, "{exe} -vV");
            assert_eq!(
                classify_role(&argv(&["w", exe, "--test", "src/lib.rs"]), &cargo),
                Role::RustdocWrapper,
                "{exe} doctest inside Cargo"
            );
            assert_eq!(
                classify_role(&argv(&["w", exe, "--test", "src/lib.rs"]), &doc_marker),
                Role::RustdocWrapper,
                "{exe} doctest with marker"
            );
            assert_eq!(
                classify_role(&argv(&["w", exe, "--lib"]), &cargo),
                Role::UserCommand,
                "`whizzler {exe} --lib` stays UserCommand"
            );
            assert_eq!(
                classify_role(&argv(&["w", exe, "--lib"]), &doc_marker),
                Role::UserCommand,
                "`whizzler {exe} --lib` with leaked marker stays UserCommand"
            );
        }

        // Existing path to `rustdoc.exe` routes to `Role::RustdocWrapper`.
        let tc = crate::chores::burrow::scratch_den("routing-rustdoc-exe");
        let real_doc = tc.join("rustdoc.exe");
        std::fs::write(&real_doc, b"").unwrap();
        assert_eq!(
            classify_role(&[OsString::from("w"), real_doc.into_os_string(), OsString::from("-vV")], &none),
            Role::RustdocWrapper
        );
        assert_eq!(classify_role(&argv(&["w", "/no/such/rustdoc.exe", "-vV"]), &none), Role::UserCommand);
        let _ = std::fs::remove_dir_all(&tc);
    }

    #[test]
    fn routing_build_script_symlink_shim_detects_sidecar_only_off_whizzler_leaf() {
        let dir = crate::chores::burrow::scratch_den("routing-bs-symlink");
        let payload = b"whizzler-build-script-shim 1\n/tmp/real\n/tmp/depot\n";
        let bs_leaf = format!("build-script-build{}", std::env::consts::EXE_SUFFIX);
        let wz_leaf = format!("whizzler{}", std::env::consts::EXE_SUFFIX);
        let shim = dir.join(&bs_leaf);
        let wz = dir.join(&wz_leaf);
        let bs_sidecar = format!("{bs_leaf}.wz-shim");
        let wz_sidecar = format!("{wz_leaf}.wz-shim");
        crate::chores::burrow::plant_files(
            &dir,
            &[(&bs_sidecar, payload), (&wz_sidecar, payload)],
        );
        let none = with_env(&[]);
        assert_eq!(resolve_build_script_shim_path(shim.as_os_str()), Some(shim.clone()));
        assert_eq!(classify_role(&[shim.into_os_string()], &none), Role::BuildScriptSymlink);
        assert_eq!(classify_role(&[wz.into_os_string(), OsString::from("build")], &none), Role::UserCommand);
        #[cfg(windows)]
        {
            // On Windows, `argv[0]` without `.exe` still resolves `<path>.exe.wz-shim`.
            let no_ext = dir.join("build-script-build");
            assert_eq!(resolve_build_script_shim_path(no_ext.as_os_str()), Some(dir.join(&bs_leaf)));
            assert_eq!(classify_role(&[no_ext.into_os_string()], &none), Role::BuildScriptSymlink);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
