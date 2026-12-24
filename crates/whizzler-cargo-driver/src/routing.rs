//! Role detection from the raw OS arguments (§2.1), before any UTF-8 decoding.
//!
//! The order of the checks is a contract: earlier rules guard against markers that
//! leak into child processes. Arguments stay `OsString` throughout, so row 4
//! (non-UTF-8 argv) never needs a role of its own: such arguments are routed by the
//! remaining rows and handed on byte for byte.

use std::{
    ffi::{OsStr, OsString},
    path::Path,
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
/// The ccache compiler-check probe alias (Appendix A §4).
pub const IDENTITY_PROBE_ALIAS: &str = "whizzler-cc-id";
/// argv[0] names that make the binary a C/C++ compiler (§2.1 row 1).
pub const CC_ALIAS_LEAVES: [&str; 6] = ["cc", "c++", "clang", "clang++", "gcc", "g++"];

/// What this process is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Row 1: argv[0] is a C/C++ compiler alias.
    NativeCompiler,
    /// Row 2: argv[0] is `whizzler-cc-id` and the native-wrapper marker is set.
    CompilerIdentity,
    /// Row 3: rustdoc marker set and the first argument is a flag.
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
    /// Row 6: linker marker set and the first argument is not rustc.
    Linker,
    /// Row 7: wrapper marker set and the first argument names rustc or clippy-driver, or
    /// the second does (Cargo put a user workspace wrapper first).
    RustcWrapper,
    /// Row 8: anything else.
    UserCommand,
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
    if cfg!(unix)
        && !argv0_leaf.is_empty()
        && !leaf_is(&argv0_leaf, "whizzler")
        && let Some(argv0) = argv.first()
        && whizzler_depot::read_build_script_shim(Path::new(argv0)).is_some()
    {
        return Role::BuildScriptSymlink;
    }
    let first = argv.get(1).map(OsString::as_os_str);
    let internal_mode = first.and_then(internal_mode_of);
    if marker(names::ROLE_RUSTDOC) && internal_mode.is_none() && first.is_some_and(starts_with_dash) {
        return Role::RustdocWrapper;
    }
    if let Some(mode) = internal_mode {
        return mode;
    }
    let first_is_rustc = first.is_some_and(names_rustc);
    if marker(names::ROLE_LINK) && !first_is_rustc {
        return Role::Linker;
    }
    let layered = argv.get(2).is_some_and(|second| names_rustc(second));
    if marker(names::ROLE_WRAPPER) && (first_is_rustc || layered) {
        return Role::RustcWrapper;
    }
    // Ruling on §2.1 vs §2.4: argv shape wins. A hand-set `RUSTC_WRAPPER=whizzler` makes
    // Cargo run `whizzler <path to rustc> …` without the marker; that is wrapper mode too.
    if first.is_some_and(is_rustc_path) {
        return Role::RustcWrapper;
    }
    // With RUSTC unset too, Cargo runs `whizzler rustc -vV` (and compiles the same way):
    // a bare `rustc` is wrapper mode inside Cargo, outside a whizzler session, when the
    // rest reads as a compiler command line. Otherwise it is `whizzler rustc` (cargo rustc).
    let bare_rustc = first.is_some_and(|f| f == "rustc") && !marker(names::SESSION);
    if bare_rustc && env(names::CARGO).is_some() && reads_as_rustc(&argv[2..]) {
        return Role::RustcWrapper;
    }
    // Cargo's target-info probe (`rustc - --crate-name ___ --print=…`) runs without
    // `CARGO` set; its shape alone marks it as a compiler call.
    if bare_rustc && is_target_info_probe(&argv[2..]) {
        return Role::RustcWrapper;
    }
    Role::UserCommand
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
    } else {
        None
    }
}

fn starts_with_dash(arg: &OsStr) -> bool {
    arg.as_encoded_bytes().first() == Some(&b'-')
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
/// (case-insensitive, with `.exe` on Windows).
pub fn names_rustc(arg: &OsStr) -> bool {
    let leaf = Path::new(arg).file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let stem = if cfg!(windows) { leaf.strip_suffix(".exe").unwrap_or(&leaf) } else { leaf.as_str() };
    stem == "rustc" || stem == "clippy-driver"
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
    }

    #[test]
    fn routing_row6_linker_unless_the_first_argument_is_rustc() {
        let link = with_env(&[("__WHIZZLER_ROLE_LINK", "1"), ("__WHIZZLER_WRAPPER", "1")]);
        assert_eq!(classify_role(&argv(&["w", "-o", "out", "a.o"]), &link), Role::Linker);
        assert_eq!(classify_role(&argv(&["w", "/tc/rustc", "-vV"]), &link), Role::RustcWrapper);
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
        assert_eq!(classify_role(&argv(&["w", "rustc", "-vV"]), &none), Role::UserCommand, "a bare word is `whizzler rustc`");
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
        assert_eq!(classify_role(&argv(&["w", "rustc", "-vV"]), &with_env(&[])), Role::UserCommand);
        let session = with_env(&[("CARGO", "/tc/bin/cargo"), ("__WHIZZLER_SESSION", "s")]);
        assert_eq!(classify_role(&argv(&["w", "rustc", "-vV"]), &session), Role::UserCommand);
    }

    #[test]
    fn routing_target_info_probe_is_the_wrapper_even_without_cargo() {
        let none = with_env(&[]);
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

    #[cfg(unix)]
    #[test]
    fn routing_build_script_symlink_shim_detects_sidecar_only_off_whizzler_leaf() {
        let dir = crate::chores::burrow::scratch_den("routing-bs-symlink");
        let payload = b"whizzler-build-script-shim 1\n/tmp/real\n/tmp/depot\n";
        let shim = dir.join("build-script-build");
        let wz = dir.join("whizzler");
        crate::chores::burrow::plant_files(
            &dir,
            &[("build-script-build.wz-shim", payload), ("whizzler.wz-shim", payload)],
        );
        let none = with_env(&[]);
        assert_eq!(classify_role(&[shim.into_os_string()], &none), Role::BuildScriptSymlink);
        assert_eq!(classify_role(&[wz.into_os_string(), OsString::from("build")], &none), Role::UserCommand);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
