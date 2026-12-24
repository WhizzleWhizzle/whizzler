//! The C/C++ compiler wrapper and object cache (part C, §2.2).
//!
//! The front end calls [`prepare`] before Cargo runs: it picks the mode (off,
//! ccache, built-in), creates the alias directory and puts it first on `PATH`.
//! [`run`] is the compiler role (argv[0] is an alias), [`run_identity_probe`] the
//! `whizzler-cc-id` probe ccache calls through `CCACHE_COMPILERCHECK`.

pub mod alias;
#[cfg(unix)]
pub mod answerbook;
#[cfg(unix)]
pub mod argscan;
#[cfg(unix)]
pub mod ccache;
#[cfg(unix)]
pub mod headers;
#[cfg(unix)]
pub mod keying;
#[cfg(unix)]
pub mod screen;
#[cfg(unix)]
pub mod toolid;
#[cfg(unix)]
pub mod workbench;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::envplan::child::ConductorEnv;
#[cfg(unix)]
use crate::envplan::names;
use crate::seams::{Ctx, RunCode};
use crate::voice::{Voice, lines};

/// The alias leaf of argv[0] (`/x/cc-alias-…/c++` → `c++`).
fn driver_leaf(argv0: &OsString) -> String {
    Path::new(argv0).file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_else(|| "cc".into())
}

fn own_exe() -> PathBuf {
    std::env::current_exe().and_then(std::fs::canonicalize).unwrap_or_default()
}

/// Replaces this process with `program pre… args…` (Unix), or runs it and returns its code.
fn hand_over(program: &Path, pre: &[OsString], args: &[OsString], env: &ConductorEnv) -> RunCode {
    let mut cmd = Command::new(program);
    cmd.args(pre).args(args);
    env.apply(&mut cmd);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        Voice::for_stderr().say_error(&lines::compiler_unrunnable(program, &err.to_string()));
        RunCode::TOOL_MISSING
    }
    #[cfg(not(unix))]
    {
        match cmd.status() {
            Ok(status) => RunCode::from_child_exit(status),
            Err(err) => {
                Voice::for_stderr().say_error(&lines::compiler_unrunnable(program, &err.to_string()));
                RunCode::TOOL_MISSING
            }
        }
    }
}

/// True when `args` contains the standalone `-c` compile-to-object flag.
/// True for standalone compiler flags that take the next argv word as their value.
#[cfg(unix)]
fn takes_next_arg(flag: &str) -> bool {
    matches!(
        flag,
        "-o" | "-MF"
            | "-MT"
            | "-MQ"
            | "-x"
            | "-I"
            | "-F"
            | "-D"
            | "-U"
            | "-include"
            | "-imacros"
            | "-isystem"
            | "-iquote"
            | "-idirafter"
            | "-isysroot"
            | "-iframework"
            | "--sysroot"
            | "-target"
            | "-arch"
            | "--param"
            | "-Xclang"
            | "-B"
    )
}

/// True when an `-o` destination path is a non-cacheable probe/throwaway output
/// (stdout `-`, `/dev/null`, `a.out`, or autoconf `conftest*`).
#[cfg(unix)]
fn is_probe_output(out: &str) -> bool {
    if out == "-" || out == "/dev/null" {
        return true;
    }
    let path = Path::new(out);
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && (name == "a.out" || name == "conftest" || name.starts_with("conftest."))
    {
        return true;
    }
    false
}

/// True when an invocation must bypass the C/C++ object cache before SDK pinning,
/// depot setup, or `ready_call`: non-`-c` calls, probe/preprocess/asm-only flags
/// (`-v`, `--version`, `-E`, `-S`, `-M`, `-MM`, `-dumpversion`, `-dumpmachine`,
/// `-dumpspecs`, `-fsyntax-only`, `-print-*`), throwaway outputs (`-o -`,
/// `-o /dev/null`, `-o a.out`, `-o conftest*`), stdin (`-`) or `/dev/null` inputs,
/// autoconf probes (`conftest`, `conftest.*`), and CMake probes (`testCCompiler.*`,
/// `testCXXCompiler.*`, `CMakeTmp`, `CMakeScratch`).
#[cfg(unix)]
fn should_bypass_cache(args: &[OsString]) -> bool {
    let mut saw_compile = false;
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-" || arg == "/dev/null" {
            return true;
        }
        if let Some(word) = arg.to_str() {
            if word == "-c" {
                saw_compile = true;
                i += 1;
                continue;
            }
            if let Some(out) = word.strip_prefix("-o") {
                if !out.is_empty() {
                    if is_probe_output(out) {
                        return true;
                    }
                    i += 1;
                    continue;
                }
                if args.get(i + 1).and_then(|v| v.to_str()).is_some_and(is_probe_output) {
                    return true;
                }
                i += 2;
                continue;
            }
            if takes_next_arg(word) {
                i += 2;
                continue;
            }
            if matches!(
                word,
                "-v" | "--version"
                    | "-E"
                    | "-S"
                    | "-M"
                    | "-MM"
                    | "-dumpversion"
                    | "-dumpmachine"
                    | "-dumpspecs"
                    | "-fsyntax-only"
            ) || word.starts_with("-print-")
            {
                return true;
            }
            if word.starts_with('-') {
                i += 1;
                continue;
            }
        } else if arg.as_encoded_bytes().starts_with(b"-") {
            i += 1;
            continue;
        }
        let path = Path::new(arg);
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && (name == "conftest"
                || name.starts_with("conftest.")
                || name.starts_with("testCCompiler.")
                || name.starts_with("testCXXCompiler."))
        {
            return true;
        }
        if path.components().any(|c| {
            matches!(
                c,
                std::path::Component::Normal(n) if n == "CMakeTmp" || n == "CMakeScratch"
            )
        }) {
            return true;
        }
        i += 1;
    }
    !saw_compile
}

/// Attempts to serve a cacheable C/C++ compile call through `root` (lazily pinning
/// the macOS SDK first). Returns `None` when the call should bypass caching and run
/// the real compiler directly.
#[cfg(unix)]
fn try_serve_cached(
    call: &mut workbench::CcCall,
    root: &Path,
    streams: &mut workbench::CcStreams<'_>,
) -> Option<RunCode> {
    if should_bypass_cache(&call.args) {
        return None;
    }
    // Resolve and cache the macOS SDK lazily only when a cacheable C/C++ compile
    // actually runs, avoiding `xcrun` startup overhead on pure-Rust builds and
    // probe/configure calls, and skipping cache checks when already pinned in `env`.
    if !sdk_already_pinned(&call.env) {
        let home = call
            .env
            .present_value(names::HOME)
            .map(PathBuf::from)
            .unwrap_or_else(whizzler_depot::home_base);
        pin_sdk_cached(&home, &mut call.env);
    }
    let depot = whizzler_depot::Depot::natives_at(root);
    serve_cached(call, &depot, streams)
}

/// The compiler role: find the real compiler, then ccache, the built-in cache, or
/// the real compiler unchanged.
pub fn run(argv0: OsString, args: Vec<OsString>) -> RunCode {
    let driver = driver_leaf(&argv0);
    let mut env = ConductorEnv::inherit();
    let me = own_exe();
    let Some(real) = alias::seek_real_tool(&driver, &env, &me) else {
        Voice::for_stderr().say_error(&lines::real_tool_missing(&driver));
        return RunCode::TOOL_MISSING;
    };
    // The real compiler (and any shim standing in for it) never sees the aliases.
    if let Some(path) = alias::path_past_shim_dens(&env) {
        env.set(crate::envplan::names::PATH, path);
    }
    #[cfg(unix)]
    {
        // Non-`-c` calls, probes, stdin/devnull, throwaway outputs (`a.out`, `/dev/null`),
        // and autoconf/CMake probes pass straight through to the real compiler without
        // ccache, SDK pinning, depot open, or cache-line parsing.
        if should_bypass_cache(&args) {
            return hand_over(&real, &[], &args, &env);
        }
        if let Some(ccache) = env.present_value(names::CC_CCACHE).map(PathBuf::from) {
            let same = std::fs::canonicalize(&real).ok() == std::fs::canonicalize(&ccache).ok();
            if !same && ccache.is_file() {
                return hand_over(&ccache, &[real.into_os_string()], &args, &env);
            }
            return hand_over(&real, &[], &args, &env);
        }
        if let Some(root) = env.present_value(names::CC_OBJDIR).map(PathBuf::from) {
            let mut call = workbench::CcCall {
                driver,
                real: real.clone(),
                args: args.clone(),
                env,
                cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
                stderr_tty: std::io::IsTerminal::is_terminal(&std::io::stderr()),
            };
            let (mut out, mut err) = (std::io::stdout(), std::io::stderr());
            if let Some(code) = try_serve_cached(&mut call, &root, &mut workbench::CcStreams { out: &mut out, err: &mut err }) {
                return code;
            }
            return hand_over(&real, &[], &args, &call.env);
        }
    }
    hand_over(&real, &[], &args, &env)
}

/// One call through the built-in cache: `Some(exit code)` when it was served, `None`
/// when the real compiler must run unchanged. `streams` get the compiler's own
/// output and nothing else.
#[cfg(unix)]
fn serve_cached(call: &workbench::CcCall, depot: &whizzler_depot::Depot, streams: &mut workbench::CcStreams<'_>) -> Option<RunCode> {
    match workbench::drive_cached(call, depot, streams) {
        workbench::CcOutcome::Passthrough(why) => {
            let file = call.args.iter().rev().map(|a| a.to_string_lossy()).find(|a| !a.starts_with('-')).unwrap_or_default();
            murmur_to_session(&call.env, &file, &format!("uncacheable ({why})"));
            None
        }
        outcome => Some(log_outcome(&call.env, outcome)),
    }
}

/// The session log named by the call's environment (absolute paths only).
#[cfg(unix)]
fn session_journal_of(env: &ConductorEnv) -> Option<crate::seams::RunJournal> {
    let path = PathBuf::from(env.present_value(names::SESSION)?);
    path.is_absolute().then_some(crate::seams::RunJournal { path })
}

/// A `WHIZZLER_EXPLAIN` note for a call. It goes to the session log, which the front
/// end echoes after the build, and never to stderr: inside a compiler call stderr is
/// the compiler's, and build scripts read it (the `cc` crate's flag checks do).
/// Outside a whizzler build there is no session log and the note is dropped.
#[cfg(unix)]
fn murmur_to_session(env: &ConductorEnv, file: &str, outcome: &str) {
    if !wz_runtime::conductor::env_registry::flag_is_on(env.get(names::EXPLAIN)) {
        return;
    }
    if let Some(journal) = session_journal_of(env) {
        let said = lines::explain_native(file, outcome);
        let line = crate::voice::tagged("note", &said.text, None);
        journal.append(&crate::seams::JournalEntry::Echo { line: line.trim_end() });
    }
}

/// Session-log and timing-log rows (§3.7, §3.8) and the exit code of a cached call.
#[cfg(unix)]
fn log_outcome(env: &ConductorEnv, outcome: workbench::CcOutcome) -> RunCode {
    use crate::seams::{ClockLog, ClockRow, JournalEntry};
    let (file, hit, start_us, end_us, code, said, identity) = match outcome {
        workbench::CcOutcome::Hit { file, kind, start_us, end_us, identity } => {
            (file, true, start_us, end_us, RunCode::OK, format!("hit ({})", kind.label()), identity)
        }
        workbench::CcOutcome::Compiled { file, code, stored, start_us, end_us, identity } => {
            let said = match stored {
                Ok(kind) => format!("miss (stored, {})", kind.label()),
                Err(why) => format!("miss (not stored: {why})"),
            };
            (file, false, start_us, end_us, code, said, identity)
        }
        workbench::CcOutcome::Passthrough(_) => return RunCode::FAILED,
    };
    if let Some(journal) = session_journal_of(env) {
        journal.append(&JournalEntry::Cc { hit, file: &file });
    }
    let clock = env.present_value(names::TIMINGS_LOG).map(|p| ClockLog { path: PathBuf::from(p) });
    if let Some(clock) = clock {
        clock.append(&ClockRow::Cc { file: &file, start_us, end_us, hit });
        clock.append(&ClockRow::CcIdentity { file: &file, spent_us: identity.spent_us, recalled: identity.recalled });
    }
    murmur_to_session(env, &file, &said);
    code
}

/// The `whizzler-cc-id <compiler>` probe: prints the compiler identity, exit 0 or 1.
pub fn run_identity_probe(args: Vec<OsString>) -> RunCode {
    let Some(compiler) = args.first().map(PathBuf::from) else {
        Voice::for_stderr().say_error(&lines::compiler_unidentified("", "no compiler path was given"));
        return RunCode::FAILED;
    };
    #[cfg(unix)]
    {
        let env = ConductorEnv::inherit();
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match toolid::sight_tool_print(&compiler, &env, None, &cwd) {
            Ok(sighting) => {
                crate::voice::put_out(&sighting.print.text);
                RunCode::OK
            }
            Err(why) => {
                Voice::for_stderr().say_error(&lines::compiler_unidentified(&compiler.display().to_string(), &why));
                RunCode::FAILED
            }
        }
    }
    #[cfg(not(unix))]
    {
        Voice::for_stderr().say_error(&lines::compiler_unidentified(&compiler.display().to_string(), "the C/C++ cache is Unix only"));
        RunCode::FAILED
    }
}

/// Bound on the front end's own probes (`ccache -p`, `xcrun`).
#[cfg(unix)]
const FRONT_PROBE_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// What ccache says about itself, if it is on `PATH`. Cached in `<home>/cache/ccache-settings.v1`
/// keyed by the ccache binary's inode stamp, `CCACHE_*`/`HOME`/`XDG_CONFIG_HOME` environment,
/// and config file stamps so pure-Rust and repeated builds avoid spawning `ccache -p`.
#[cfg(unix)]
fn look_at_ccache(home: &Path, env: &ConductorEnv, me: &Path) -> ccache::CcacheView {
    let Some(path) = alias::seek_real_tool("ccache", env, me) else { return ccache::CcacheView::Absent };
    let reprobe = wz_runtime::conductor::env_registry::flag_is_on(env.get(names::REPROBE));
    let cache_key = {
        let mut h = wz_runtime::conductor::sha256::Sha256::new();
        h.field(path.as_os_str().as_encoded_bytes());
        h.field(crate::pool::berth::inode_stamp(&path));
        for var in ["HOME", "XDG_CONFIG_HOME"] {
            h.field(var);
            h.field(env.get(var).map(|v| v.to_string_lossy().into_owned()).unwrap_or_default());
        }
        let mut cc_vars: Vec<(String, String)> = env
            .pairs()
            .into_iter()
            .filter_map(|(k, v)| {
                let ks = k.into_string().ok()?;
                ks.starts_with("CCACHE_").then(|| (ks, v.to_string_lossy().into_owned()))
            })
            .collect();
        cc_vars.sort();
        for (k, v) in cc_vars {
            h.field(&k);
            h.field(&v);
        }
        // Fold config file stamps so editing `ccache.conf` invalidates the cached `-p` view.
        let mut conf_paths = vec![PathBuf::from("/etc/ccache.conf")];
        if let Some(cfg) = env.present_value("CCACHE_CONFIGPATH") {
            conf_paths.push(PathBuf::from(cfg));
        }
        if let Some(xdg) = env.present_value("XDG_CONFIG_HOME") {
            conf_paths.push(Path::new(xdg).join("ccache").join("ccache.conf"));
        } else if let Some(user_home) = env.present_value("HOME") {
            conf_paths.push(Path::new(user_home).join(".config").join("ccache").join("ccache.conf"));
        }
        if let Some(ccache_dir) = env.present_value("CCACHE_DIR") {
            conf_paths.push(Path::new(ccache_dir).join("ccache.conf"));
        } else if let Some(user_home) = env.present_value("HOME") {
            conf_paths.push(Path::new(user_home).join(".ccache").join("ccache.conf"));
        }
        for conf in conf_paths {
            h.field(conf.as_os_str().as_encoded_bytes());
            h.field(crate::pool::berth::inode_stamp(&conf));
        }
        h.hex()
    };
    let cache_path = home.join("cache").join("ccache-settings.v1");
    if !reprobe
        && let Ok(text) = std::fs::read_to_string(&cache_path)
        && let Some((key_line, rest)) = text.split_once('\n')
        && key_line == cache_key
    {
        return ccache::CcacheView::Settings(path, rest.to_string());
    }
    let mut cmd = Command::new(&path);
    cmd.arg("-p");
    env.apply(&mut cmd);
    match crate::toolfacts::run::run_bounded(&mut cmd, FRONT_PROBE_WAIT) {
        Ok(out) if out.status.success() => {
            let settings = String::from_utf8_lossy(&out.stdout).into_owned();
            let payload = format!("{cache_key}\n{settings}");
            if let Some(parent) = cache_path.parent() {
                let _ = whizzler_depot::mint_owner_dirs(parent);
                let _ = whizzler_depot::swap_in_owner_note(&cache_path, payload.as_bytes());
            }
            ccache::CcacheView::Settings(path, settings)
        }
        _ => ccache::CcacheView::Unreadable(path),
    }
}

/// True when both `__WHIZZLER_CC_SDK` (non-empty) and `__WHIZZLER_CC_DEVDIR` (present,
/// possibly empty when `DEVELOPER_DIR` is unset) are already pinned in `env`.
#[cfg(unix)]
fn sdk_already_pinned(env: &ConductorEnv) -> bool {
    env.present_value(names::CC_SDK).is_some() && env.get(names::CC_DEVDIR).is_some()
}

/// Resolves and caches `xcrun --show-sdk-path` on macOS under `<home>/cache/sdk-pin.v1`
/// keyed by `DEVELOPER_DIR` (and `/var/db/xcode_select_link` when `DEVELOPER_DIR` is
/// unset so `xcode-select -s` invalidates immediately). Skips reading/writing the cache
/// when `TOOLCHAINS` is set, falling back to a live `xcrun` lookup. Only invoked lazily
/// inside `nativecc::run` when a C/C++ compiler wrapper actually runs.
#[cfg(unix)]
fn pin_sdk_cached(home: &Path, env: &mut ConductorEnv) {
    if sdk_already_pinned(env)
        || !cfg!(target_os = "macos")
        || env.present_value(names::SDKROOT).is_some()
        || env.present_value(names::CC_SDK).is_some()
    {
        return;
    }
    let devdir = env.get(names::DEVELOPER_DIR).map(OsString::from).unwrap_or_default();
    let cache_key = env.present_value("TOOLCHAINS").is_none().then(|| {
        let mut h = wz_runtime::conductor::sha256::Sha256::new();
        h.field(devdir.as_encoded_bytes());
        if devdir.is_empty() {
            let link = Path::new("/var/db/xcode_select_link");
            match std::fs::read_link(link) {
                Ok(target) => h.field(target.as_os_str().as_encoded_bytes()),
                Err(_) => h.field("no-xcode-select-link"),
            }
            h.field(crate::pool::berth::inode_stamp(link));
        }
        h.hex()
    });
    let reprobe = wz_runtime::conductor::env_registry::flag_is_on(env.get(names::REPROBE));
    let cache_path = home.join("cache").join("sdk-pin.v1");
    if !reprobe
        && let Some(expected_key) = cache_key.as_deref()
        && let Ok(text) = std::fs::read_to_string(&cache_path)
        && let Some((cached_key, cached_sdk)) = text.split_once('\n')
    {
        let cached_sdk = cached_sdk.trim();
        if cached_key == expected_key && cached_sdk.starts_with('/') && Path::new(cached_sdk).is_dir() {
            env.set(names::CC_SDK, cached_sdk);
            env.set(names::CC_DEVDIR, devdir);
            return;
        }
    }
    let mut cmd = Command::new("xcrun");
    cmd.arg("--show-sdk-path");
    env.apply(&mut cmd);
    let Ok(out) = crate::toolfacts::run::run_bounded(&mut cmd, FRONT_PROBE_WAIT) else { return };
    let sdk = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if out.status.success() && sdk.starts_with('/') {
        if let Some(cache_key) = cache_key {
            let payload = format!("{cache_key}\n{sdk}\n");
            if let Some(parent) = cache_path.parent() {
                let _ = whizzler_depot::mint_owner_dirs(parent);
                let _ = whizzler_depot::swap_in_owner_note(&cache_path, payload.as_bytes());
            }
        }
        env.set(names::CC_SDK, sdk);
        env.set(names::CC_DEVDIR, devdir);
    }
}

/// Sets up the C/C++ aliases for a Cargo-driving build (§2.2, §3.2.5).
pub fn prepare(ctx: &Ctx, depot: Option<&whizzler_depot::Depot>, env: &mut ConductorEnv) {
    #[cfg(unix)]
    {
        if ctx.knobs.cc_off {
            return;
        }
        let Some(depot) = depot else { return };
        let Ok(aliases) = alias::ready_alias_dir(&ctx.home, &ctx.self_exe) else { return };
        let probe = aliases.join(crate::routing::IDENTITY_PROBE_ALIAS);
        let view = if ctx.knobs.cc_builtin { ccache::CcacheView::Absent } else { look_at_ccache(&ctx.home, env, &ctx.self_exe) };
        let env_steers = ["CCACHE_COMPILER", "CCACHE_PATH"].iter().any(|n| env.present_value(n).is_some());
        let facts = ccache::CcModeFacts {
            unix: true,
            cc_off: ctx.knobs.cc_off,
            depot: true,
            builtin_forced: ctx.knobs.cc_builtin,
            ccache: &view,
            env_steers,
            probe_alias: &probe,
        };
        let mode = ccache::choose_cc_mode(&facts);
        if mode == ccache::CcMode::Off {
            return;
        }
        let mut dirs = vec![aliases.clone()];
        if let Some(path) = env.get(names::PATH) {
            dirs.extend(std::env::split_paths(path).filter(|d| *d != aliases));
        }
        let Ok(path) = std::env::join_paths(dirs) else { return };
        env.set(names::PATH, path);
        env.set(names::NATIVE_WRAPPERS, aliases.as_os_str());
        env.set(names::ROLE_CC, "1");
        let root = std::fs::canonicalize(depot.root()).unwrap_or_else(|_| depot.root().to_path_buf());
        env.set(names::CC_OBJDIR, root.as_os_str());
        env.remove(names::CC_SDK);
        env.remove(names::CC_DEVDIR);
        match mode {
            ccache::CcMode::Ccache(path) => {
                env.set(names::CC_CCACHE, path.as_os_str());
                env.set("CCACHE_NODIRECT", "1");
                env.set("CCACHE_COMPILERCHECK", format!("{} %compiler%", probe.display()));
            }
            _ => env.remove(names::CC_CCACHE),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (ctx, depot, env);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::{os::unix::fs::PermissionsExt as _, time::Duration};

    use super::*;

    /// A stand-in compiler: logs every call, answers `-v`, `-print-search-dirs` and
    /// `-E -v`, and "compiles" by writing the object, the depfile and one warning.
    const FAKE_CC_SCRIPT: &str = r#"#!/bin/sh
printf '%s\n' "$*" >> "$WZ_FAKE_CC_LOG"
case " $* " in
  *" -E "*) printf 'fake -cc1\n#include "..." search starts here:\n#include <...> search starts here:\n %s\nEnd of search list.\n' "$WZ_FAKE_CC_SYS" >&2; exit 0 ;;
esac
if [ "$*" = "-v" ]; then printf 'fake cc version 1.0\nTarget: wz-fake\n' >&2; exit 0; fi
if [ "$*" = "-print-search-dirs" ]; then printf 'install: /nonexistent-wz/\nprograms: =/nonexistent-wz/bin\n'; exit 0; fi
out=""; dep=""; prev=""; src=""
for word in "$@"; do
  case "$prev" in -o) out="$word" ;; -MF) dep="$word" ;; esac
  case "$word" in *.c) src="$word" ;; esac
  prev="$word"
done
printf 'object of %s\n' "$src" > "$out"
if [ -n "$dep" ]; then printf '%s: %s\n' "$out" "$src" > "$dep"; fi
printf '%s:1:1: warning: fake diagnostic\n' "$src" >&2
exit 0
"#;

    struct FakeBench {
        dir: PathBuf,
        cc: PathBuf,
        log: PathBuf,
        env: ConductorEnv,
        depot: whizzler_depot::Depot,
    }

    fn place_fake_cc(path: &Path, extra: &str) {
        let twin = path.with_extension("new");
        std::fs::write(&twin, format!("{FAKE_CC_SCRIPT}{extra}")).unwrap();
        std::fs::set_permissions(&twin, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&twin, path).unwrap();
    }

    fn fake_bench(tag: &str) -> FakeBench {
        let dir = std::env::temp_dir().join(format!("wz-cc-fake-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for sub in ["bin", "sys", "src", "out", "home"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let dir = std::fs::canonicalize(&dir).unwrap();
        let cc = dir.join("bin/cc");
        place_fake_cc(&cc, "");
        for name in ["a", "b", "c", "d"] {
            std::fs::write(dir.join(format!("src/{name}.c")), format!("int wz_{name}(void) {{ return 1; }}\n")).unwrap();
        }
        let depot_root = dir.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let log = dir.join("calls.log");
        let env = ConductorEnv::seeded_with(
            [
                ("PATH", OsString::from("/usr/bin:/bin")),
                (names::HOME, dir.join("home").into_os_string()),
                ("WZ_FAKE_CC_LOG", log.clone().into_os_string()),
                ("WZ_FAKE_CC_SYS", dir.join("sys").into_os_string()),
                (names::SESSION, dir.join("events").into_os_string()),
                (names::TIMINGS_LOG, dir.join("clock.tsv").into_os_string()),
            ]
            .map(|(k, v)| (OsString::from(k), v)),
        );
        // Inputs and the compiler must have settled before a call starts.
        std::thread::sleep(Duration::from_millis(1100));
        FakeBench { dir, cc, log, env, depot: whizzler_depot::Depot::natives_at(depot_root) }
    }

    impl FakeBench {
        fn call(&self, env: &ConductorEnv, name: &str) -> workbench::CcCall {
            workbench::CcCall {
                driver: "cc".into(),
                real: self.cc.clone(),
                args: format!("-O1 -c src/{name}.c -o out/{name}.o").split_whitespace().map(OsString::from).collect(),
                env: env.clone(),
                cwd: self.dir.clone(),
                stderr_tty: false,
            }
        }

        /// (exit code, stdout, stderr) of one call through the cache.
        fn serve(&self, env: &ConductorEnv, name: &str) -> (Option<RunCode>, Vec<u8>, Vec<u8>) {
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let code = serve_cached(&self.call(env, name), &self.depot, &mut workbench::CcStreams { out: &mut out, err: &mut err });
            (code, out, err)
        }

        /// How often the compiler ran as the identity probe and as the search-list probe.
        fn probe_counts(&self) -> (usize, usize) {
            let text = std::fs::read_to_string(&self.log).unwrap_or_default();
            (text.lines().filter(|l| *l == "-v").count(), text.lines().filter(|l| l.contains("-E -v")).count())
        }

        fn read(&self, leaf: &str) -> String {
            std::fs::read_to_string(self.dir.join(leaf)).unwrap_or_default()
        }
    }

    #[test]
    fn nativecc_explain_notes_never_reach_the_compiler_stderr() {
        let bench = fake_bench("explain");
        let mut env = bench.env.clone();
        env.set(names::EXPLAIN, "1");
        let own = b"src/a.c:1:1: warning: fake diagnostic\n".to_vec();
        let (code, out, err) = bench.serve(&env, "a");
        assert_eq!(code, Some(RunCode::OK));
        assert!(out.is_empty());
        assert_eq!(err, own, "a miss passes the compiler's stderr through byte for byte");
        std::fs::remove_file(bench.dir.join("out/a.o")).unwrap();
        let (code, _, err) = bench.serve(&env, "a");
        assert_eq!(code, Some(RunCode::OK));
        assert_eq!(err, own, "a hit replays exactly the recorded stderr");
        assert!(bench.read("clock.tsv").contains("cc\tsrc/a.c\t"), "{}", bench.read("clock.tsv"));
        assert!(bench.read("clock.tsv").lines().any(|l| l.starts_with("cc\t") && l.ends_with("\thit")));
        // Uncacheable calls write nothing at all before the real compiler takes over.
        let mut pre = bench.call(&env, "b");
        pre.args = ["-E", "src/b.c"].map(OsString::from).to_vec();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        assert_eq!(serve_cached(&pre, &bench.depot, &mut workbench::CcStreams { out: &mut out, err: &mut err }), None);
        assert!(out.is_empty() && err.is_empty());
        // The notes went to the session log, which the front end echoes after the build.
        let journal = bench.read("events");
        assert!(journal.contains("echo\t[wz note] `src/a.c`: c/c++ cache miss (stored"), "{journal}");
        assert!(journal.contains("echo\t[wz note] `src/a.c`: c/c++ cache hit"), "{journal}");
        assert!(journal.contains("echo\t[wz note] `src/b.c`: c/c++ cache uncacheable"), "{journal}");
        let _ = std::fs::remove_dir_all(&bench.dir);
    }

    #[test]
    fn nativecc_probe_answers_are_reused_across_calls() {
        let bench = fake_bench("reuse");
        assert_eq!(bench.serve(&bench.env, "a").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts(), (1, 1), "the first call probes once each");
        let answers = bench.dir.join("home/cache").join(answerbook::ANSWER_SHELF_LEAF);
        let filed: Vec<String> = std::fs::read_dir(&answers).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert!(filed.iter().any(|f| f.ends_with(".tool")) && filed.iter().any(|f| f.ends_with(".ladder")), "{filed:?}");
        // Another file with the same flags: no probe spawns at all.
        assert_eq!(bench.serve(&bench.env, "b").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts(), (1, 1), "{}", bench.read("calls.log"));
        let clock = bench.read("clock.tsv");
        assert!(clock.lines().any(|l| l.starts_with("ccid\tsrc/a.c\t") && l.ends_with("\tfresh")), "{clock}");
        assert!(clock.lines().any(|l| l.starts_with("ccid\tsrc/b.c\t") && l.ends_with("\tmemo")), "{clock}");
        // WHIZZLER_REPROBE asks the compiler again.
        let mut fresh = bench.env.clone();
        fresh.set(names::REPROBE, "1");
        assert_eq!(bench.serve(&fresh, "c").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts(), (2, 2));
        let _ = std::fs::remove_dir_all(&bench.dir);
    }

    #[test]
    fn nativecc_probe_answers_are_voided_by_compiler_and_env_changes() {
        let bench = fake_bench("void");
        assert_eq!(bench.serve(&bench.env, "a").0, Some(RunCode::OK));
        assert_eq!(bench.serve(&bench.env, "b").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts(), (1, 1));
        // A keyed environment variable changes: probe again.
        let mut moved = bench.env.clone();
        moved.set("TOOLCHAINS", "wz.fake.toolchain");
        assert_eq!(bench.serve(&moved, "c").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts(), (2, 2), "{}", bench.read("calls.log"));
        // Cargo's per-unit variables do not.
        let mut unit = bench.env.clone();
        unit.set("CARGO_PKG_NAME", "other");
        unit.set("NUM_JOBS", "3");
        assert_eq!(bench.serve(&unit, "c").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts(), (2, 2));
        // A new file next to the compiler (a config file, say): probe again.
        std::fs::write(bench.dir.join("bin/cc.cfg"), b"-O2\n").unwrap();
        assert_eq!(bench.serve(&bench.env, "d").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts().0, 3);
        // The compiler is replaced (new stat): probe again.
        std::thread::sleep(Duration::from_millis(1100));
        place_fake_cc(&bench.cc, "# a newer build\n");
        std::fs::remove_file(bench.dir.join("out/a.o")).unwrap();
        assert_eq!(bench.serve(&bench.env, "a").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts().0, 4, "{}", bench.read("calls.log"));
        // A search-list directory disappears: the list is probed again.
        let ladders = bench.probe_counts().1;
        std::fs::remove_file(bench.dir.join("out/a.o")).unwrap();
        assert_eq!(bench.serve(&bench.env, "a").0, Some(RunCode::OK), "a hit needs no list");
        std::fs::remove_dir(bench.dir.join("sys")).unwrap();
        std::fs::write(bench.dir.join("src/a.c"), b"int wz_a(void) { return 2; }\n").unwrap();
        std::thread::sleep(Duration::from_millis(1100));
        assert_eq!(bench.serve(&bench.env, "a").0, Some(RunCode::OK));
        assert_eq!(bench.probe_counts().1, ladders + 1, "{}", bench.read("calls.log"));
        let _ = std::fs::remove_dir_all(&bench.dir);
    }

    #[test]
    fn nativecc_has_compile_flag_detects_only_standalone_c_flag() {
        let os = |words: &[&str]| -> Vec<OsString> { words.iter().map(OsString::from).collect() };
        for passthrough in [
            &[][..],
            &["--version"],
            &["-v"],
            &["-dumpversion"],
            &["-E", "src/a.c"],
            &["-S", "src/a.c", "-o", "src/a.s"],
            &["conftest.c", "-o", "conftest", "-lfoo"],
            &["-csrc/a.c", "-o", "out/a.o"],
            &["--compile", "src/a.c"],
            &["-o", "-c", "src/a.c"],
            &["-c", "testCXXCompiler.cxx", "-o", "testCXXCompiler.cxx.o"],
            &["-c", "/tmp/build/CMakeFiles/CMakeScratch/TryCompile-1/src.c", "-o", "/tmp/build/src.o"],
        ] {
            assert!(should_bypass_cache(&os(passthrough)), "expected bypass for {passthrough:?}");
        }
        assert!(!should_bypass_cache(&os(&["-c", "src/a.c", "-o", "out/a.o"])));
        assert!(!should_bypass_cache(&os(&["-O2", "-Iinc", "-c", "src/a.c"])));
    }

    #[test]
    fn nativecc_pin_sdk_short_circuits_when_sdk_and_devdir_present() {
        let dir = std::env::temp_dir().join(format!("wz-sdk-pin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut env = ConductorEnv::seeded_with([
            (OsString::from(names::CC_SDK), OsString::from("/pinned/sdk")),
            (OsString::from(names::CC_DEVDIR), OsString::from("")),
        ]);
        assert!(sdk_already_pinned(&env));
        pin_sdk_cached(&dir, &mut env);
        assert_eq!(env.text(names::CC_SDK), Some("/pinned/sdk"));
        assert_eq!(env.get(names::CC_DEVDIR), Some(std::ffi::OsStr::new("")));
        assert!(!dir.join("cache/sdk-pin.v1").exists());

        env.set(names::CC_DEVDIR, "/Applications/Xcode.app/Contents/Developer");
        assert!(sdk_already_pinned(&env));
        pin_sdk_cached(&dir, &mut env);
        assert_eq!(env.text(names::CC_DEVDIR), Some("/Applications/Xcode.app/Contents/Developer"));

        let missing_devdir = ConductorEnv::seeded_with([
            (OsString::from(names::CC_SDK), OsString::from("/pinned/sdk")),
        ]);
        assert!(!sdk_already_pinned(&missing_devdir));
    }

    #[test]
    fn nativecc_should_bypass_cache_filters_probes_conftest_cmake_and_stdin() {
        let os = |words: &[&str]| -> Vec<OsString> { words.iter().map(OsString::from).collect() };
        for bypassed in [
            &[][..],
            &["--version"],
            &["-v"],
            &["-dumpversion"],
            &["-dumpmachine"],
            &["-E", "src/a.c"],
            &["conftest.c", "-o", "conftest"],
            &["-c", "-v", "src/a.c", "-o", "out/a.o"],
            &["-c", "--version", "src/a.c"],
            &["-c", "-E", "src/a.c", "-o", "out/a.i"],
            &["-c", "-S", "src/a.c", "-o", "out/a.s"],
            &["-c", "-M", "src/a.c"],
            &["-c", "-MM", "src/a.c"],
            &["-c", "-dumpversion"],
            &["-c", "-dumpmachine"],
            &["-c", "-dumpspecs"],
            &["-c", "-fsyntax-only", "src/a.c"],
            &["-c", "-print-search-dirs"],
            &["-c", "-print-libgcc-file-name"],
            &["-c", "-o", "-", "src/a.c"],
            &["-c", "-o-", "src/a.c"],
            &["-c", "-o", "/dev/null", "src/a.c"],
            &["-c", "-o/dev/null", "src/a.c"],
            &["-c", "-o", "a.out", "src/a.c"],
            &["-c", "-oa.out", "src/a.c"],
            &["-c", "-o", "/tmp/work/a.out", "src/a.c"],
            &["-c", "-o", "conftest.o", "src/a.c"],
            &["-c", "-oconftest.o", "src/a.c"],
            &["-c", "-x", "c", "/dev/null", "-o", "out/a.o"],
            &["-c", "-x", "c", "-", "-o", "out/a.o"],
            &["-c", "conftest.c", "-o", "conftest.o"],
            &["-c", "/tmp/work/conftest.cpp", "-o", "/tmp/work/conftest.o"],
            &["-c", "testCCompiler.c", "-o", "testCCompiler.c.o"],
            &["-c", "/tmp/build/CMakeFiles/CMakeTmp/src.c", "-o", "/tmp/build/src.o"],
        ] {
            assert!(should_bypass_cache(&os(bypassed)), "expected bypass for {bypassed:?}");
        }
        for cacheable in [
            &["-c", "src/a.c", "-o", "out/a.o"][..],
            &["-O2", "-Iinc", "-c", "/tmp/wz-scratch/src/a.c", "-o", "/tmp/wz-scratch/out/a.o"],
            &["-c", "-D", "conftest.c", "src/a.c", "-o", "out/a.o"],
            &["-c", "-x", "c", "src/a.c", "-o", "out/a.o"],
        ] {
            assert!(!should_bypass_cache(&os(cacheable)), "expected cacheable for {cacheable:?}");
        }
    }

    #[test]
    fn nativecc_try_serve_cached_bypasses_conftest_and_probes_without_depot_records() {
        let bench = fake_bench("bypass");
        let fresh_depot = bench.dir.join("empty-depot");
        std::fs::create_dir_all(&fresh_depot).unwrap();
        std::fs::write(bench.dir.join("src/conftest.c"), b"int main(void){return 0;}\n").unwrap();
        std::fs::write(bench.dir.join("src/testCCompiler.c"), b"int main(void){return 0;}\n").unwrap();
        let cmake_dir = bench.dir.join("CMakeFiles/CMakeTmp");
        std::fs::create_dir_all(&cmake_dir).unwrap();
        std::fs::write(cmake_dir.join("probe.c"), b"int main(void){return 0;}\n").unwrap();
        std::thread::sleep(Duration::from_millis(1100));

        for case in [
            vec!["--version"],
            vec!["-c", "-dumpmachine"],
            vec!["-c", "-print-search-dirs"],
            vec!["-c", "-E", "src/a.c", "-o", "out/a.i"],
            vec!["-c", "-", "-o", "out/stdin.o"],
            vec!["-c", "src/conftest.c", "-o", "out/conftest.o"],
            vec!["-c", "src/testCCompiler.c", "-o", "out/testCCompiler.o"],
            vec!["-c", "CMakeFiles/CMakeTmp/probe.c", "-o", "out/probe.o"],
        ] {
            let mut call = workbench::CcCall {
                driver: "cc".into(),
                real: bench.cc.clone(),
                args: case.into_iter().map(OsString::from).collect(),
                env: bench.env.clone(),
                cwd: bench.dir.clone(),
                stderr_tty: false,
            };
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let verdict = try_serve_cached(&mut call, &fresh_depot, &mut workbench::CcStreams { out: &mut out, err: &mut err });
            assert_eq!(verdict, None, "expected bypass for {:?}", call.args);
            assert!(out.is_empty() && err.is_empty());
        }
        assert!(
            std::fs::read_dir(&fresh_depot).unwrap().next().is_none(),
            "bypassed probes and conftest files must not create depot records"
        );
        assert!(
            !bench.dir.join("home/cache/sdk-pin.v1").exists(),
            "bypassed calls must not trigger pin_sdk_cached"
        );

        // A normal `.c` file still misses, stores into the depot, and hits on replay.
        let mut normal_call = bench.call(&bench.env, "a");
        let (mut out, mut err) = (Vec::new(), Vec::new());
        assert_eq!(
            try_serve_cached(&mut normal_call, bench.depot.root(), &mut workbench::CcStreams { out: &mut out, err: &mut err }),
            Some(RunCode::OK)
        );
        std::fs::remove_file(bench.dir.join("out/a.o")).unwrap();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        assert_eq!(
            try_serve_cached(&mut normal_call, bench.depot.root(), &mut workbench::CcStreams { out: &mut out, err: &mut err }),
            Some(RunCode::OK)
        );
        assert!(bench.read("clock.tsv").lines().any(|l| l.starts_with("cc\tsrc/a.c\t") && l.ends_with("\thit")));
        let _ = std::fs::remove_dir_all(&bench.dir);
    }
}
