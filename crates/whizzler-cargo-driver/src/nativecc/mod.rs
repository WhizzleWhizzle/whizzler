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
/// depot setup, or `ready_call`: non-`-c` calls, probe/preprocess/asm-only/codegen-only
/// flags (`-v`, `-V`, `--version`, `-qversion`, `-E`, `-S`, `-M`, `-MM`, `-MMD`,
/// `-dumpversion`, `-dumpfullversion`, `-dumpmachine`, `-dumpspecs`, `-fsyntax-only`,
/// `-print-*`, `--print-*`, `-Wp,*`, `-Wl,*`, `-Wa,*`, `-save-temps*`, `-flto`, `-flto=*`,
/// `-fsanitize=*`, `-fprofile-*`, `-include-pch`, `-march=native`), throwaway outputs
/// (`-o -`, `-o /dev/null`, `-o a.out`, `-o conftest*`), stdin (`-`) or `/dev/null`
/// inputs, autoconf/cc-rs probes (`conftest`, `conftest.*`, `probe.{c,cc,cpp,cxx,m,mm}`,
/// `flag_check.c`), and CMake probes (`testCCompiler.*`, `testCXXCompiler.*`, `CMakeTmp`,
/// `CMakeScratch`).
#[cfg(all(test, unix))]
fn should_bypass_cache(args: &[OsString]) -> bool {
    should_bypass_cache_for(args, false)
}

/// When `ccache_active` is true, only bypass invocations that `ccache` itself cannot cache
/// (non-`-c`, info/preprocess/asm probes, throwaway outputs, stdin/`/dev/null`, autoconf/CMake
/// probes). Built-in-only exclusions (`-MMD`, `-Wp,*`, `-Wl,*`, `-Wa,*`, `-save-temps*`,
/// `-flto*`, `-fsanitize=*`, `-fprofile-*`, `-include-pch*`, `-march=native`, `probe.*`,
/// `flag_check.c`) are bypassed only when the built-in cache handles the call.
#[cfg(unix)]
fn should_bypass_cache_for(args: &[OsString], ccache_active: bool) -> bool {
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
                "-v" | "-V"
                    | "--version"
                    | "-qversion"
                    | "-E"
                    | "-S"
                    | "-M"
                    | "-MM"
                    | "-dumpversion"
                    | "-dumpfullversion"
                    | "-dumpmachine"
                    | "-dumpspecs"
                    | "-fsyntax-only"
            ) || word.starts_with("-print-")
                || word.starts_with("--print-")
            {
                return true;
            }
            if !ccache_active
                && (matches!(word, "-MMD" | "-flto" | "-include-pch" | "-march=native")
                    || word.starts_with("-Wp,")
                    || word.starts_with("-Wl,")
                    || word.starts_with("-Wa,")
                    || word.starts_with("-save-temps")
                    || word.starts_with("-flto=")
                    || word.starts_with("-fsanitize=")
                    || word.starts_with("-fprofile-")
                    || word.starts_with("-include-pch="))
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
                || name.starts_with("testCXXCompiler.")
                || (!ccache_active
                    && matches!(
                        name,
                        "probe.c"
                            | "probe.cc"
                            | "probe.cpp"
                            | "probe.cxx"
                            | "probe.m"
                            | "probe.mm"
                            | "flag_check.c"
                    )))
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

/// Classification of sysroot/response-file flags for macOS `/usr/bin/cc` bypass safety.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SysrootArgKind {
    /// No `-isysroot`, `--sysroot`, or `@response-file` in `args`.
    None,
    /// Explicit `-isysroot` (standalone or glued) and no `--sysroot` or `@response-file`.
    Isysroot,
    /// `--sysroot` or `@response-file` present: never bypass `/usr/bin/cc`.
    UnsafeToBypass,
}

/// Scans `args` for `-isysroot`, `--sysroot`, and `@response-file` arguments.
/// Response files (`@...`) are checked before flag parsing because Clang expands them
/// before option processing; unrelated flag values (e.g. `-o -isysroot`) are skipped.
#[cfg(unix)]
fn scan_sysroot_args(args: &[OsString]) -> SysrootArgKind {
    if args.iter().any(|a| a.as_encoded_bytes().starts_with(b"@")) {
        return SysrootArgKind::UnsafeToBypass;
    }
    let mut saw_isysroot = false;
    let mut i = 0usize;
    while i < args.len() {
        if let Some(word) = args[i].to_str() {
            if word == "--sysroot" || word.starts_with("--sysroot=") {
                return SysrootArgKind::UnsafeToBypass;
            }
            if word == "-isysroot" {
                saw_isysroot = true;
                i += 2;
                continue;
            }
            if word.starts_with("-isysroot") {
                saw_isysroot = true;
                i += 1;
                continue;
            }
            if takes_next_arg(word) {
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    if saw_isysroot { SysrootArgKind::Isysroot } else { SysrootArgKind::None }
}

#[cfg(target_os = "macos")]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.is_absolute()
        && std::fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
}

#[cfg(target_os = "macos")]
fn is_valid_macos_sdk_dir(path: &Path) -> bool {
    path.is_absolute()
        && path.is_dir()
        && (path.join("SDKSettings.json").is_file() || path.join("SDKSettings.plist").is_file())
}

#[cfg(target_os = "macos")]
fn linker_matches_xcode_select(linker: &Path, xcode_select_link: Option<&Path>) -> bool {
    let Some(link_path) = xcode_select_link else {
        return true;
    };
    match std::fs::read_link(link_path) {
        Ok(target) => linker.starts_with(&target),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            linker.starts_with("/Applications/Xcode.app/Contents/Developer/")
                || linker.starts_with("/Library/Developer/CommandLineTools/")
        }
        Err(_) => false,
    }
}

/// On macOS, resolves `/usr/bin/{cc,clang,c++,clang++}` directly to the cached
/// Xcode/CLT `clang` / `clang++` binary from `__WHIZZLER_MACOS_LINKER` to bypass
/// `/usr/bin/cc` (`xcrun`) shim overhead (~5 ms/call).
///
/// Safety guards:
/// - Only applies when `DEVELOPER_DIR`, `TOOLCHAINS`, and `__WHIZZLER_CC_DEVDIR` are unset/empty.
/// - Rejects `--sysroot` and `@response-file` arguments.
/// - Verifies `linker` matches the active default `xcode-select` prefix and is executable
///   (or sibling `clang++` for C++).
/// - Validates any explicit `SDKROOT` is an absolute SDK directory containing `SDKSettings.{json,plist}`;
///   symbolic names like `SDKROOT=macosx` or missing paths fall back to `/usr/bin/cc`.
/// - When neither valid `SDKROOT` nor `-isysroot` is present, switches only when
///   `usr_local_include` does not exist and `__WHIZZLER_CC_SDK` is a valid SDK directory,
///   setting `SDKROOT` in `env`.
#[cfg(target_os = "macos")]
fn maybe_bypass_apple_cc_shim(
    driver: &str,
    real: &mut PathBuf,
    args: &[OsString],
    env: &mut ConductorEnv,
    usr_local_include: &Path,
    xcode_select_link: Option<&Path>,
) -> bool {
    let is_c_shim = matches!(driver, "cc" | "clang")
        && matches!(real.to_str(), Some("/usr/bin/cc" | "/usr/bin/clang"));
    let is_cxx_shim = matches!(driver, "c++" | "clang++")
        && matches!(real.to_str(), Some("/usr/bin/c++" | "/usr/bin/clang++"));
    if !is_c_shim && !is_cxx_shim {
        return false;
    }
    if env.present_value(names::DEVELOPER_DIR).is_some()
        || env.present_value("TOOLCHAINS").is_some()
        || env.present_value(names::CC_DEVDIR).is_some()
    {
        return false;
    }
    let arg_kind = scan_sysroot_args(args);
    if arg_kind == SysrootArgKind::UnsafeToBypass {
        return false;
    }
    let has_valid_sdkroot = match env.present_value(names::SDKROOT) {
        Some(sdk) => {
            if !is_valid_macos_sdk_dir(Path::new(sdk)) {
                return false;
            }
            true
        }
        None => false,
    };
    let Some(linker) = env.present_value(names::MACOS_LINKER).map(PathBuf::from) else {
        return false;
    };
    if !linker_matches_xcode_select(&linker, xcode_select_link) {
        return false;
    }
    let candidate = if is_cxx_shim {
        let Some(dir) = linker.parent() else { return false };
        dir.join("clang++")
    } else {
        linker
    };
    if !is_executable_file(&candidate) {
        return false;
    }
    let has_sdk = has_valid_sdkroot || arg_kind == SysrootArgKind::Isysroot;
    if !has_sdk {
        if usr_local_include.exists() {
            return false;
        }
        let Some(sdk) = env.present_value(names::CC_SDK).map(OsString::from) else {
            return false;
        };
        if !is_valid_macos_sdk_dir(Path::new(&sdk)) {
            return false;
        }
        env.set(names::SDKROOT, sdk);
    }
    *real = candidate;
    true
}

#[cfg(target_os = "macos")]
fn bypass_apple_cc_shim_if_safe(
    driver: &str,
    real: &mut PathBuf,
    args: &[OsString],
    env: &mut ConductorEnv,
) -> bool {
    maybe_bypass_apple_cc_shim(
        driver,
        real,
        args,
        env,
        Path::new("/usr/local/include"),
        Some(Path::new("/var/db/xcode_select_link")),
    )
}

/// Records an uncacheable passthrough note when `WHIZZLER_EXPLAIN=1` is set.
#[cfg(unix)]
fn murmur_passthrough(env: &ConductorEnv, args: &[OsString], why: &str) {
    if !wz_runtime::conductor::env_registry::flag_is_on(env.get(names::EXPLAIN)) {
        return;
    }
    let file = args
        .iter()
        .rev()
        .map(|a| a.to_string_lossy())
        .find(|a| !a.starts_with('-'))
        .unwrap_or_default();
    murmur_to_session(env, &file, &format!("uncacheable ({why})"));
}

/// Checks pure in-memory cacheability before SDK pinning, depot setup, or `ready_call`.
/// Immediately rejects uncacheable flags (`-flto`, `-flto=thin`, unsupported `-Wa,`,
/// `.pch`/`.gch`, opaque env vars, tty stderr) so direct compiler exec pays near-zero overhead.
#[cfg(unix)]
fn precheck_cacheable(
    driver: &str,
    args: &[OsString],
    env: &ConductorEnv,
    stderr_tty: bool,
) -> Option<argscan::CcLine> {
    let line = match argscan::read_cc_line(driver, args) {
        Ok(line) => line,
        Err(why) => {
            murmur_passthrough(env, args, &why);
            return None;
        }
    };
    if stderr_tty {
        murmur_passthrough(env, args, "stderr is a terminal");
        return None;
    }
    if let Some(name) = screen::opaque_env_hit(env) {
        murmur_passthrough(env, args, &format!("{name} is set"));
        return None;
    }
    Some(line)
}

/// Attempts to serve a cacheable C/C++ compile call through `root` (lazily pinning
/// the macOS SDK first if not already pre-resolved by `nativecc::prepare`). Returns
/// `None` when the call should bypass caching and run the real compiler directly.
#[cfg(all(test, unix))]
fn try_serve_cached(
    call: &mut workbench::CcCall,
    root: &Path,
    streams: &mut workbench::CcStreams<'_>,
) -> Option<RunCode> {
    if should_bypass_cache(&call.args) {
        return None;
    }
    let line = precheck_cacheable(&call.driver, &call.args, &call.env, call.stderr_tty)?;
    try_serve_cached_line(call, line, root, streams)
}

#[cfg(unix)]
fn try_serve_cached_line(
    call: &mut workbench::CcCall,
    line: argscan::CcLine,
    root: &Path,
    streams: &mut workbench::CcStreams<'_>,
) -> Option<RunCode> {
    // Resolve and cache the macOS SDK lazily only when a cacheable C/C++ compile
    // actually runs, `TOOLCHAINS` is unset, and `nativecc::prepare` did not already
    // pin it in `env`.
    if call.env.present_value("TOOLCHAINS").is_none() && !sdk_already_pinned(&call.env) {
        let home = call
            .env
            .present_value(names::HOME)
            .map(PathBuf::from)
            .unwrap_or_else(whizzler_depot::home_base);
        pin_sdk_cached(&home, &mut call.env);
    }
    #[cfg(target_os = "macos")]
    bypass_apple_cc_shim_if_safe(&call.driver, &mut call.real, &call.args, &mut call.env);
    let depot = whizzler_depot::Depot::natives_at(root);
    serve_cached_with_line(call, Some(line), &depot, streams)
}

#[cfg(target_os = "macos")]
fn is_apple_cc_shim(driver: &str, real: &Path) -> bool {
    (matches!(driver, "cc" | "clang") && matches!(real.to_str(), Some("/usr/bin/cc" | "/usr/bin/clang")))
        || (matches!(driver, "c++" | "clang++") && matches!(real.to_str(), Some("/usr/bin/c++" | "/usr/bin/clang++")))
}

/// Replaces this process directly while inheriting the parent environment and applying
/// only optional `PATH`/`SDKROOT` overrides (zero full-env clone for bypassed probes).
#[cfg(unix)]
fn hand_over_with_overrides(
    program: &Path,
    args: &[OsString],
    path_override: Option<&std::ffi::OsStr>,
    sdkroot_override: Option<&std::ffi::OsStr>,
) -> RunCode {
    use std::os::unix::process::CommandExt;
    let mut cmd = Command::new(program);
    cmd.args(args);
    if let Some(path) = path_override {
        cmd.env(names::PATH, path);
    }
    if let Some(sdk) = sdkroot_override {
        cmd.env(names::SDKROOT, sdk);
    }
    let err = cmd.exec();
    Voice::for_stderr().say_error(&lines::compiler_unrunnable(program, &err.to_string()));
    RunCode::TOOL_MISSING
}

/// The compiler role: find the real compiler, then ccache, the built-in cache, or
/// the real compiler unchanged.
pub fn run(argv0: OsString, args: Vec<OsString>) -> RunCode {
    let driver = driver_leaf(&argv0);
    let me = std::env::current_exe().unwrap_or_default();
    #[cfg(unix)]
    if should_bypass_cache_for(
        &args,
        std::env::var_os(names::CC_CCACHE).as_deref().is_some_and(|v| !v.is_empty()),
    ) {
        // Non-`-c` calls, probes, stdin/devnull, throwaway outputs (`a.out`, `/dev/null`),
        // and autoconf/cc-rs/CMake probes bypass `ConductorEnv::inherit()`, ccache, SDK
        // pinning, depot open, and cache-line parsing—still bypassing the macOS `/usr/bin/cc`
        // (`xcrun`) shim whenever safe so `./configure` probes hit direct Xcode `clang`.
        let path_var = std::env::var_os(names::PATH);
        let native_wrappers = std::env::var_os(names::NATIVE_WRAPPERS);
        let Some(real) = alias::seek_real_tool_in(
            &driver,
            path_var.as_deref(),
            None,
            native_wrappers.as_deref(),
            &me,
        ) else {
            Voice::for_stderr().say_error(&lines::real_tool_missing(&driver));
            return RunCode::TOOL_MISSING;
        };
        let past_path = alias::path_past_shim_dens_in(path_var.as_deref(), native_wrappers.as_deref());
        let path_override = past_path.as_deref().filter(|p| path_var.as_deref() != Some(*p));
        #[cfg(target_os = "macos")]
        let (real, sdkroot_override): (PathBuf, Option<OsString>) = if is_apple_cc_shim(&driver, &real) {
            let mut real = real;
            let orig_sdkroot = std::env::var_os(names::SDKROOT);
            let mut mini_env = ConductorEnv::seeded_with(
                [
                    names::DEVELOPER_DIR,
                    "TOOLCHAINS",
                    names::CC_DEVDIR,
                    names::SDKROOT,
                    names::MACOS_LINKER,
                    names::CC_SDK,
                ]
                .into_iter()
                .filter_map(|k| std::env::var_os(k).map(|v| (OsString::from(k), v))),
            );
            let sdkroot = if bypass_apple_cc_shim_if_safe(&driver, &mut real, &args, &mut mini_env)
                && orig_sdkroot.as_deref().is_none_or(std::ffi::OsStr::is_empty)
            {
                mini_env.present_value(names::SDKROOT).map(OsString::from)
            } else {
                None
            };
            (real, sdkroot)
        } else {
            (real, None)
        };
        #[cfg(not(target_os = "macos"))]
        let sdkroot_override: Option<OsString> = None;
        return hand_over_with_overrides(&real, &args, path_override, sdkroot_override.as_deref());
    }
    let mut env = ConductorEnv::inherit();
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
        if let Some(ccache) = env.present_value(names::CC_CCACHE).map(PathBuf::from) {
            let same = std::fs::canonicalize(&real).ok() == std::fs::canonicalize(&ccache).ok();
            if !same && ccache.is_file() {
                return hand_over(&ccache, &[real.into_os_string()], &args, &env);
            }
            return hand_over(&real, &[], &args, &env);
        }
        if let Some(root) = env.present_value(names::CC_OBJDIR).map(PathBuf::from) {
            let stderr_tty = std::io::IsTerminal::is_terminal(&std::io::stderr());
            let Some(line) = precheck_cacheable(&driver, &args, &env, stderr_tty) else {
                #[cfg(target_os = "macos")]
                {
                    let mut real = real;
                    bypass_apple_cc_shim_if_safe(&driver, &mut real, &args, &mut env);
                    return hand_over(&real, &[], &args, &env);
                }
                #[cfg(not(target_os = "macos"))]
                return hand_over(&real, &[], &args, &env);
            };
            let mut call = workbench::CcCall {
                driver,
                real: real.clone(),
                args: args.clone(),
                env,
                cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
                stderr_tty,
            };
            let (mut out, mut err) = (std::io::stdout(), std::io::stderr());
            if let Some(code) =
                try_serve_cached_line(&mut call, line, &root, &mut workbench::CcStreams { out: &mut out, err: &mut err })
            {
                return code;
            }
            return hand_over(&call.real, &[], &call.args, &call.env);
        }
    }
    hand_over(&real, &[], &args, &env)
}

/// One call through the built-in cache: `Some(exit code)` when it was served, `None`
/// when the real compiler must run unchanged. `streams` get the compiler's own
/// output and nothing else.
#[cfg(all(test, unix))]
fn serve_cached(call: &workbench::CcCall, depot: &whizzler_depot::Depot, streams: &mut workbench::CcStreams<'_>) -> Option<RunCode> {
    serve_cached_with_line(call, None, depot, streams)
}

#[cfg(unix)]
fn serve_cached_with_line(
    call: &workbench::CcCall,
    line: Option<argscan::CcLine>,
    depot: &whizzler_depot::Depot,
    streams: &mut workbench::CcStreams<'_>,
) -> Option<RunCode> {
    match workbench::drive_cached_with_line(call, line, depot, streams) {
        workbench::CcOutcome::Passthrough(why) => {
            murmur_passthrough(&call.env, &call.args, &why);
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

/// Cache key for `<home>/cache/sdk-pin.v1` (`None` when `TOOLCHAINS` is set).
#[cfg(unix)]
fn sdk_pin_cache_key(env: &ConductorEnv) -> Option<String> {
    if env.present_value("TOOLCHAINS").is_some() {
        return None;
    }
    let devdir = env.get(names::DEVELOPER_DIR).map(OsString::from).unwrap_or_default();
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
    Some(h.hex())
}

/// Resolves and caches `xcrun --show-sdk-path` on macOS under `<home>/cache/sdk-pin.v1`
/// keyed by `DEVELOPER_DIR` (and `/var/db/xcode_select_link` when `DEVELOPER_DIR` is
/// unset so `xcode-select -s` invalidates immediately). Skips reading/writing the cache
/// when `TOOLCHAINS` is set, falling back to a live `xcrun` lookup. Pre-resolved once in
/// `nativecc::prepare` so child `cc` processes never race on `xcrun` or `xcode-select`.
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
    let cache_key = sdk_pin_cache_key(env);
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
    let mut cmd = Command::new(if cfg!(target_os = "macos") { "/usr/bin/xcrun" } else { "xcrun" });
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

/// Known external C/C++ caching or distributed compiler wrappers.
#[cfg(unix)]
const EXTERNAL_CC_WRAPPERS: &[&str] = &["kache", "sccache", "ccache", "distcc", "icecc"];

/// True when `env` (or Cargo's `[env]` config layers) already configures an external
/// C/C++ caching wrapper via `CC_KNOWN_WRAPPER_CUSTOM` or the leading token of
/// `CC`/`HOST_CC`/`CXX`/`HOST_CXX`/`TARGET_CC`/`TARGET_CXX`, so installing `cc-alias`
/// would double-wrap (`kache cc -> whizzler-cc -> clang`).
#[cfg(all(unix, test))]
pub(crate) fn external_cc_wrapper_configured(env: &ConductorEnv) -> bool {
    external_cc_wrapper_configured_with_layers(env, None)
}

#[cfg(unix)]
pub(crate) fn external_cc_wrapper_configured_with_layers(
    env: &ConductorEnv,
    layers: Option<&crate::frontdesk::config_layers::ConfigLayers>,
) -> bool {
    let lookup = |name: &str| -> Option<String> {
        if let Some(layers) = layers {
            layers.effective_env_value(name, env)
        } else {
            env.get(name).map(|v| v.to_string_lossy().into_owned())
        }
    };
    if lookup("CC_KNOWN_WRAPPER_CUSTOM").is_some_and(|s| !s.trim().is_empty()) {
        return true;
    }
    ["CC", "HOST_CC", "CXX", "HOST_CXX", "TARGET_CC", "TARGET_CXX"].iter().any(|name| {
        lookup(name).is_some_and(|val| {
            val.split_whitespace().next().is_some_and(|first| {
                Path::new(first)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|leaf| EXTERNAL_CC_WRAPPERS.contains(&leaf))
            })
        })
    })
}

/// Sets up the C/C++ aliases for a Cargo-driving build (§2.2, §3.2.5).
pub fn prepare(ctx: &Ctx, depot: Option<&whizzler_depot::Depot>, env: &mut ConductorEnv) {
    prepare_with_layers(ctx, depot, env, None);
}

/// Like [`prepare`], also honouring `[env]` entries declared in Cargo configuration layers.
pub(crate) fn prepare_with_layers(
    ctx: &Ctx,
    depot: Option<&whizzler_depot::Depot>,
    env: &mut ConductorEnv,
    layers: Option<&crate::frontdesk::config_layers::ConfigLayers>,
) {
    #[cfg(unix)]
    {
        if ctx.knobs.cc_off
            || (!ctx.knobs.cc_builtin && external_cc_wrapper_configured_with_layers(env, layers))
        {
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
        #[cfg(target_os = "macos")]
        if env.present_value("TOOLCHAINS").is_none() {
            if env.present_value(names::MACOS_LINKER).is_none()
                && let Some(clang) = crate::frontdesk::resolve_macos_linker_cached(&ctx.home, env, &ctx.self_exe)
            {
                env.set(names::MACOS_LINKER, clang);
            }
            pin_sdk_cached(&ctx.home, env);
        }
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

    #[test]
    fn nativecc_scan_sysroot_args_handles_isysroot_sysroot_rsp_and_value_skip() {
        let os = |words: &[&str]| -> Vec<OsString> { words.iter().map(OsString::from).collect() };
        assert_eq!(scan_sysroot_args(&os(&["-isysroot", "/sdk", "-c", "a.c"])), SysrootArgKind::Isysroot);
        assert_eq!(scan_sysroot_args(&os(&["-isysroot/sdk", "-c", "a.c"])), SysrootArgKind::Isysroot);
        assert_eq!(scan_sysroot_args(&os(&["--sysroot", "/sdk", "-c", "a.c"])), SysrootArgKind::UnsafeToBypass);
        assert_eq!(scan_sysroot_args(&os(&["--sysroot=/sdk", "-c", "a.c"])), SysrootArgKind::UnsafeToBypass);
        assert_eq!(scan_sysroot_args(&os(&["-isysroot", "/sdk", "--sysroot=/other", "-c", "a.c"])), SysrootArgKind::UnsafeToBypass);
        assert_eq!(scan_sysroot_args(&os(&["@flags.rsp", "-c", "a.c"])), SysrootArgKind::UnsafeToBypass);
        assert_eq!(scan_sysroot_args(&os(&["-isysroot", "/sdk", "@flags.rsp", "-c", "a.c"])), SysrootArgKind::UnsafeToBypass);
        assert_eq!(scan_sysroot_args(&os(&["-O2", "-c", "a.c", "-o", "a.o"])), SysrootArgKind::None);
        assert_eq!(scan_sysroot_args(&os(&["-c", "a.c", "-o", "-isysroot"])), SysrootArgKind::None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn nativecc_macos_direct_xcode_clang_bypass_guards_and_real_c_cxx_compiles() {
        let dir = std::env::temp_dir().join(format!("wz-xcode-bypass-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let fake_dev = dir.join("xcode");
        let fake_bin = fake_dev.join("bin");
        let fake_sdk = dir.join("MacOSX.sdk");
        let fake_usr_local = dir.join("usr_local_include");
        let absent_usr_local = dir.join("no_usr_local_include");
        for d in [&fake_bin, &fake_sdk, &fake_usr_local] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(fake_sdk.join("SDKSettings.json"), b"{\"Version\":\"1\"}").unwrap();
        let fake_clang = fake_bin.join("clang");
        let fake_clangxx = fake_bin.join("clang++");
        std::fs::write(&fake_clang, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&fake_clang, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink(&fake_clang, &fake_clangxx).unwrap();
        let good_xcode_link = dir.join("xcode_select_good");
        let stale_xcode_link = dir.join("xcode_select_stale");
        std::os::unix::fs::symlink(&fake_dev, &good_xcode_link).unwrap();
        std::os::unix::fs::symlink(dir.join("other_xcode"), &stale_xcode_link).unwrap();

        let os = |words: &[&str]| -> Vec<OsString> { words.iter().map(OsString::from).collect() };
        let base_env = ConductorEnv::seeded_with([
            (OsString::from(names::MACOS_LINKER), fake_clang.clone().into_os_string()),
            (OsString::from(names::CC_SDK), fake_sdk.clone().into_os_string()),
            (OsString::from(names::CC_DEVDIR), OsString::from("")),
        ]);

        // C shim with CC_SDK + absent /usr/local/include -> switches to direct clang and sets SDKROOT.
        let mut real = PathBuf::from("/usr/bin/cc");
        let mut env = base_env.clone();
        assert!(maybe_bypass_apple_cc_shim("cc", &mut real, &os(&["-c", "a.c"]), &mut env, &absent_usr_local, Some(&good_xcode_link)));
        assert_eq!(real, fake_clang);
        assert_eq!(env.text(names::SDKROOT), fake_sdk.to_str());

        // C++ shim with sibling clang++ -> switches to direct clang++.
        let mut real = PathBuf::from("/usr/bin/c++");
        let mut env = base_env.clone();
        assert!(maybe_bypass_apple_cc_shim("c++", &mut real, &os(&["-c", "a.cpp"]), &mut env, &absent_usr_local, Some(&good_xcode_link)));
        assert_eq!(real, fake_clangxx);
        assert_eq!(env.text(names::SDKROOT), fake_sdk.to_str());

        // Symbolic/missing/non-SDK SDKROOT (e.g. `SDKROOT=macosx` or `/nonexistent`) -> keeps /usr/bin/cc.
        let empty_dir = dir.join("not_an_sdk");
        std::fs::create_dir_all(&empty_dir).unwrap();
        for bad_sdk in ["macosx", "/nonexistent/sdk", empty_dir.to_str().unwrap()] {
            let mut real = PathBuf::from("/usr/bin/cc");
            let mut env = base_env.clone();
            env.set(names::SDKROOT, bad_sdk);
            assert!(
                !maybe_bypass_apple_cc_shim("cc", &mut real, &os(&["-c", "a.c"]), &mut env, &absent_usr_local, Some(&good_xcode_link)),
                "must reject SDKROOT={bad_sdk}"
            );
            assert_eq!(real, PathBuf::from("/usr/bin/cc"));
        }

        // Valid absolute SDKROOT containing SDKSettings.json -> bypasses directly.
        let mut real = PathBuf::from("/usr/bin/cc");
        let mut env = base_env.clone();
        env.set(names::SDKROOT, &fake_sdk);
        assert!(maybe_bypass_apple_cc_shim("cc", &mut real, &os(&["-c", "a.c"]), &mut env, &fake_usr_local, Some(&good_xcode_link)));
        assert_eq!(real, fake_clang);

        // `--sysroot` and `@response-file` -> never bypasses /usr/bin/cc.
        for unsafe_args in [&["--sysroot=/sdk", "-c", "a.c"][..], &["--sysroot", "/sdk", "-c", "a.c"][..], &["@args.rsp", "-c", "a.c"][..]] {
            let mut real = PathBuf::from("/usr/bin/cc");
            let mut env = base_env.clone();
            assert!(!maybe_bypass_apple_cc_shim("cc", &mut real, &os(unsafe_args), &mut env, &absent_usr_local, Some(&good_xcode_link)));
            assert_eq!(real, PathBuf::from("/usr/bin/cc"));
        }

        // Non-empty CC_DEVDIR or mismatched xcode-select link -> never bypasses (even with -isysroot).
        let mut real = PathBuf::from("/usr/bin/cc");
        let mut env = base_env.clone();
        env.set(names::CC_DEVDIR, "/Applications/Xcode-beta.app/Contents/Developer");
        assert!(!maybe_bypass_apple_cc_shim("cc", &mut real, &os(&["-isysroot", "/custom", "-c", "a.c"]), &mut env, &absent_usr_local, Some(&good_xcode_link)));
        assert_eq!(real, PathBuf::from("/usr/bin/cc"));

        let mut real = PathBuf::from("/usr/bin/cc");
        let mut env = base_env.clone();
        assert!(!maybe_bypass_apple_cc_shim("cc", &mut real, &os(&["-isysroot", "/custom", "-c", "a.c"]), &mut env, &absent_usr_local, Some(&stale_xcode_link)));
        assert_eq!(real, PathBuf::from("/usr/bin/cc"));

        // When /usr/local/include exists and neither SDKROOT nor -isysroot is set -> keeps /usr/bin/cc.
        let mut real = PathBuf::from("/usr/bin/cc");
        let mut env = base_env.clone();
        assert!(!maybe_bypass_apple_cc_shim("cc", &mut real, &os(&["-c", "a.c"]), &mut env, &fake_usr_local, Some(&good_xcode_link)));
        assert_eq!(real, PathBuf::from("/usr/bin/cc"));
        assert_eq!(env.text(names::SDKROOT), None);

        // When -isysroot is already in args -> switches even if /usr/local/include exists, without mutating SDKROOT.
        let mut real = PathBuf::from("/usr/bin/cc");
        let mut env = base_env.clone();
        assert!(maybe_bypass_apple_cc_shim("cc", &mut real, &os(&["-isysroot", "/custom", "-c", "a.c"]), &mut env, &fake_usr_local, Some(&good_xcode_link)));
        assert_eq!(real, fake_clang);
        assert_eq!(env.text(names::SDKROOT), None);

        // DEVELOPER_DIR or TOOLCHAINS set -> never bypasses /usr/bin/cc.
        for var in [names::DEVELOPER_DIR, "TOOLCHAINS"] {
            let mut real = PathBuf::from("/usr/bin/cc");
            let mut env = base_env.clone();
            env.set(var, "/custom");
            assert!(!maybe_bypass_apple_cc_shim("cc", &mut real, &os(&["-c", "a.c"]), &mut env, &absent_usr_local, Some(&good_xcode_link)));
            assert_eq!(real, PathBuf::from("/usr/bin/cc"));
        }

        // Real host Apple Clang C and C++ compiles via try_serve_cached bypassing /usr/bin/cc and /usr/bin/c++.
        let mut probe_env = ConductorEnv::inherit();
        for name in crate::nativecc::screen::UNSEEN_COMPILER_VARS {
            probe_env.remove(name);
        }
        probe_env.remove(names::SDKROOT);
        probe_env.remove(names::DEVELOPER_DIR);
        probe_env.remove("TOOLCHAINS");
        probe_env.remove(names::OUT_DIR);
        let xcrun_clang = Command::new("/usr/bin/xcrun").args(["--find", "clang"]).output().ok();
        if let Some(out) = xcrun_clang
            && out.status.success()
            && let Some(host_clang) = String::from_utf8(out.stdout).ok().map(|s| PathBuf::from(s.trim())).filter(|p| is_executable_file(p))
            && !Path::new("/usr/local/include").exists()
        {
            let work = std::fs::canonicalize(&dir).unwrap();
            let src_dir = work.join("src");
            let out_dir = work.join("out");
            let home_dir = work.join("home");
            for d in [&src_dir, &out_dir, &home_dir] {
                std::fs::create_dir_all(d).unwrap();
            }
            std::fs::write(src_dir.join("hello.c"), b"#include <stdio.h>\nint wz_c(void) { return (int)sizeof(FILE *); }\n").unwrap();
            std::fs::write(src_dir.join("hello.cpp"), b"#include <vector>\nint wz_cpp() { std::vector<int> v{1, 2}; return (int)v.size(); }\n").unwrap();
            std::thread::sleep(Duration::from_millis(1100));
            let depot_root = work.join("depot");
            whizzler_depot::claim_root_dir(&depot_root).unwrap();
            probe_env.set(names::HOME, home_dir.into_os_string());
            probe_env.set(names::MACOS_LINKER, host_clang.clone().into_os_string());

            for (driver, shim, expected_bin, src_file, obj_file) in [
                ("cc", "/usr/bin/cc", host_clang.clone(), "src/hello.c", "out/hello_c.o"),
                ("c++", "/usr/bin/c++", host_clang.parent().unwrap().join("clang++"), "src/hello.cpp", "out/hello_cpp.o"),
            ] {
                let mut call = workbench::CcCall {
                    driver: driver.into(),
                    real: PathBuf::from(shim),
                    args: ["-O1", "-c", src_file, "-o", obj_file].map(OsString::from).to_vec(),
                    env: probe_env.clone(),
                    cwd: work.clone(),
                    stderr_tty: false,
                };
                let (mut out_buf, mut err_buf) = (Vec::new(), Vec::new());
                let rc = try_serve_cached(&mut call, &depot_root, &mut workbench::CcStreams { out: &mut out_buf, err: &mut err_buf });
                assert_eq!(rc, Some(RunCode::OK), "{driver} stderr: {}", String::from_utf8_lossy(&err_buf));
                assert_eq!(call.real, expected_bin, "{driver} should bypass {shim} directly to Xcode binary");
                assert!(work.join(obj_file).is_file());
                // Second call hits cache with the same direct Xcode binary.
                std::fs::remove_file(work.join(obj_file)).unwrap();
                let mut call2 = workbench::CcCall {
                    driver: driver.into(),
                    real: PathBuf::from(shim),
                    args: ["-O1", "-c", src_file, "-o", obj_file].map(OsString::from).to_vec(),
                    env: probe_env.clone(),
                    cwd: work.clone(),
                    stderr_tty: false,
                };
                let (mut out2, mut err2) = (Vec::new(), Vec::new());
                let rc2 = try_serve_cached(&mut call2, &depot_root, &mut workbench::CcStreams { out: &mut out2, err: &mut err2 });
                assert_eq!(rc2, Some(RunCode::OK));
                assert_eq!(call2.real, expected_bin);
                assert!(work.join(obj_file).is_file());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_try_serve_cached_short_circuits_uncacheable_flags_before_sdk_and_depot() {
        let bench = fake_bench("shortcircuit");
        let fresh_depot = bench.dir.join("empty-depot");
        std::fs::create_dir_all(&fresh_depot).unwrap();

        for case in [
            vec!["-O3", "-flto", "-c", "src/a.c", "-o", "out/a.o"],
            vec!["-O3", "-flto=thin", "-c", "src/a.c", "-o", "out/a.o"],
            vec!["-O2", "-Wa,-alh", "-c", "src/a.c", "-o", "out/a.o"],
            vec!["-include-pch", "foo.pch", "-c", "src/a.c", "-o", "out/a.o"],
            vec!["-c", "src/a.c", "-o", "out/a.pch"],
            vec!["-c", "src/a.c", "-o", "out/a.gch"],
            vec!["-fsanitize=address", "-c", "src/a.c", "-o", "out/a.o"],
            vec!["-march=native", "-c", "src/a.c", "-o", "out/a.o"],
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
            assert_eq!(verdict, None, "expected immediate bypass for {:?}", call.args);
            assert!(out.is_empty() && err.is_empty());
        }
        assert!(
            std::fs::read_dir(&fresh_depot).unwrap().next().is_none(),
            "uncacheable invocations must not touch or initialize depot"
        );
        assert!(
            !bench.dir.join("home/cache/sdk-pin.v1").exists(),
            "uncacheable invocations must short-circuit before pin_sdk_cached"
        );
        assert!(
            !bench.log.exists(),
            "uncacheable invocations must not invoke compiler probes before passthrough"
        );
        let _ = std::fs::remove_dir_all(&bench.dir);
    }

    #[test]
    fn nativecc_debug_compile_remaps_to_shared_shelf_and_respects_remap_off() {
        let dir = std::env::temp_dir().join(format!("wz-cc-dbg-remap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir = {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::canonicalize(&dir).unwrap()
        };
        let bin = dir.join("bin");
        let sys = dir.join("sys");
        let home = dir.join("home");
        let depot_root = dir.join("depot");
        let tree_a = dir.join("tree-a");
        let tree_b = dir.join("tree-b");
        for d in [&bin, &sys, &home, &tree_a.join("src"), &tree_a.join("out"), &tree_b.join("src"), &tree_b.join("out")] {
            std::fs::create_dir_all(d).unwrap();
        }
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = whizzler_depot::Depot::natives_at(&depot_root);

        // Fake Clang that embeds `DW_AT_comp_dir=<cwd>` unless `-fdebug-prefix-map=<cwd>=<to>` remaps it.
        let cc = bin.join("clang");
        let script = format!(
            "#!/bin/sh\n\
case \" $* \" in\n\
  *\" -E \"*) printf 'clang -cc1\\n#include \"...\" search starts here:\\n#include <...> search starts here:\\n {}\\nEnd of search list.\\n' >&2; exit 0 ;;\n\
esac\n\
if [ \"$*\" = \"-v\" ]; then printf 'clang version 17.0.0\\nTarget: wz-fake\\n' >&2; exit 0; fi\n\
if [ \"$*\" = \"-print-search-dirs\" ]; then printf 'install: /nonexistent-wz/\\nprograms: =/nonexistent-wz/bin\\n'; exit 0; fi\n\
if [ \"$*\" = \"-print-resource-dir\" ]; then printf '/nonexistent-wz/res\\n'; exit 0; fi\n\
out=\"\"; dep=\"\"; prev=\"\"; src=\"\"; comp_dir=\"$(pwd)\"\n\
for word in \"$@\"; do\n\
  case \"$prev\" in -o) out=\"$word\" ;; -MF) dep=\"$word\" ;; esac\n\
  case \"$word\" in\n\
    *.c) src=\"$word\" ;;\n\
    -fdebug-prefix-map=*)\n\
      rest=\"${{word#-fdebug-prefix-map=}}\"\n\
      from=\"${{rest%%=*}}\"\n\
      to=\"${{rest#*=}}\"\n\
      if [ \"$from\" = \"$comp_dir\" ]; then comp_dir=\"$to\"; fi\n\
      ;;\n\
  esac\n\
  prev=\"$word\"\n\
done\n\
printf 'DW_AT_comp_dir=%s\\n' \"$comp_dir\" > \"$out\"\n\
if [ -n \"$dep\" ]; then printf '%s: %s\\n' \"$out\" \"$src\" > \"$dep\"; fi\n\
exit 0\n",
            sys.display()
        );
        std::fs::write(&cc, script).unwrap();
        std::fs::set_permissions(&cc, std::fs::Permissions::from_mode(0o755)).unwrap();
        for tree in [&tree_a, &tree_b] {
            std::fs::write(tree.join("src/a.c"), b"int wz_dbg(void) { return 42; }\n").unwrap();
        }
        std::thread::sleep(Duration::from_millis(1100));

        let env = ConductorEnv::seeded_with([
            (OsString::from("PATH"), OsString::from("/usr/bin:/bin")),
            (OsString::from(names::HOME), home.clone().into_os_string()),
        ]);
        let make_call = |cwd: &Path, env: &ConductorEnv| workbench::CcCall {
            driver: "cc".into(),
            real: cc.clone(),
            args: ["-O0", "-g", "-c", "src/a.c", "-o", "out/a.o"].map(OsString::from).to_vec(),
            env: env.clone(),
            cwd: cwd.to_path_buf(),
            stderr_tty: false,
        };

        // 1. Default: `-g` without user `-fdebug-prefix-map` gets remapped and lands on Shared shelf.
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let first = workbench::drive_cached(&make_call(&tree_a, &env), &depot, &mut workbench::CcStreams { out: &mut out, err: &mut err });
        assert!(
            matches!(first, workbench::CcOutcome::Compiled { code: RunCode::OK, stored: Ok(keying::ShelfKind::Shared), .. }),
            "expected Shared store for remapped -g compile, got: {first:?}"
        );
        assert_eq!(std::fs::read_to_string(tree_a.join("out/a.o")).unwrap(), "DW_AT_comp_dir=/wz-cwd\n");

        // 2. A second checkout in a different directory hits the Shared shelf cleanly!
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let second = workbench::drive_cached(&make_call(&tree_b, &env), &depot, &mut workbench::CcStreams { out: &mut out, err: &mut err });
        assert!(
            matches!(second, workbench::CcOutcome::Hit { kind: keying::ShelfKind::Shared, .. }),
            "expected cross-checkout Shared hit, got: {second:?}"
        );

        // 3. `WHIZZLER_REMAP_OFF=1` disables injection: raw cwd is embedded and unit lands on Exact shelf.
        let mut opt_out_env = env.clone();
        opt_out_env.set(names::REMAP_OFF, "1");
        std::fs::remove_file(tree_a.join("out/a.o")).unwrap();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let third = workbench::drive_cached(&make_call(&tree_a, &opt_out_env), &depot, &mut workbench::CcStreams { out: &mut out, err: &mut err });
        assert!(
            matches!(third, workbench::CcOutcome::Compiled { code: RunCode::OK, stored: Ok(keying::ShelfKind::Exact), .. }),
            "expected Exact store with WHIZZLER_REMAP_OFF=1, got: {third:?}"
        );
        assert_eq!(
            std::fs::read_to_string(tree_a.join("out/a.o")).unwrap(),
            format!("DW_AT_comp_dir={}\n", tree_a.display())
        );

        // 4. Real host compiler verification (when Clang/GCC is installed): `-O0 -g` lands on Shared shelf
        //    and passes `put_file_digest_with_clean_check` byte scan across two distinct checkout directories.
        let mut host_env = ConductorEnv::inherit();
        for name in screen::UNSEEN_COMPILER_VARS {
            host_env.remove(name);
        }
        host_env.remove(names::OUT_DIR);
        host_env.remove(names::CARGO_MANIFEST_DIR);
        host_env.remove(names::REMAP_OFF);
        host_env.remove(names::TREE_REMAP);
        host_env.set(names::HOME, home.into_os_string());
        if let Some(real_cc) = std::env::current_exe().ok().and_then(|me| alias::seek_real_tool("cc", &host_env, &me))
            && let Ok(sight) = toolid::sight_tool_print(&real_cc, &host_env, None, &tree_a)
            && sight.print.is_gcc_or_clang()
        {
            let real_depot_root = dir.join("real-depot");
            whizzler_depot::claim_root_dir(&real_depot_root).unwrap();
            let real_depot = whizzler_depot::Depot::natives_at(&real_depot_root);
            let real_call = |cwd: &Path, env: &ConductorEnv| workbench::CcCall {
                driver: "cc".into(),
                real: real_cc.clone(),
                args: ["-O0", "-g", "-c", "src/a.c", "-o", "out/real.o"].map(OsString::from).to_vec(),
                env: env.clone(),
                cwd: cwd.to_path_buf(),
                stderr_tty: false,
            };
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let r1 = workbench::drive_cached(&real_call(&tree_a, &host_env), &real_depot, &mut workbench::CcStreams { out: &mut out, err: &mut err });
            assert!(
                matches!(r1, workbench::CcOutcome::Compiled { code: RunCode::OK, stored: Ok(keying::ShelfKind::Shared), .. }),
                "real host -O0 -g compile should land on Shared shelf: {r1:?}, stderr={}",
                String::from_utf8_lossy(&err)
            );
            let (mut out, mut err) = (Vec::new(), Vec::new());
            let r2 = workbench::drive_cached(&real_call(&tree_b, &host_env), &real_depot, &mut workbench::CcStreams { out: &mut out, err: &mut err });
            assert!(
                matches!(r2, workbench::CcOutcome::Hit { kind: keying::ShelfKind::Shared, .. }),
                "real host -O0 -g compile in tree-b should hit Shared shelf: {r2:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn nativecc_bypass_cache_probes_and_sdk_pin_pre_resolution() {
        let dir = std::env::temp_dir().join(format!("wz-bypass-pin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let fake_dev = dir.join("xcode");
        let fake_bin = fake_dev.join("bin");
        let fake_sdk = dir.join("MacOSX.sdk");
        let absent_usr_local = dir.join("no_usr_local_include");
        let home = dir.join("home");
        for d in [&fake_bin, &fake_sdk, &home] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(fake_sdk.join("SDKSettings.json"), b"{\"Version\":\"1\"}").unwrap();
        let fake_clang = fake_bin.join("clang");
        let fake_clangxx = fake_bin.join("clang++");
        std::fs::write(&fake_clang, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&fake_clang, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink(&fake_clang, &fake_clangxx).unwrap();
        let xcode_link = dir.join("xcode_select_link");
        std::os::unix::fs::symlink(&fake_dev, &xcode_link).unwrap();

        // `sdk_pin_cache_key` invalidates on `DEVELOPER_DIR` change and disables caching on `TOOLCHAINS`.
        let mut dev_a = ConductorEnv::seeded_with([(OsString::from(names::DEVELOPER_DIR), OsString::from("/dev/a"))]);
        let key_a = sdk_pin_cache_key(&dev_a).expect("key for dev_a");
        let mut dev_b = ConductorEnv::seeded_with([(OsString::from(names::DEVELOPER_DIR), OsString::from("/dev/b"))]);
        assert_ne!(Some(key_a.as_str()), sdk_pin_cache_key(&dev_b).as_deref());
        dev_b.set("TOOLCHAINS", "custom");
        assert_eq!(sdk_pin_cache_key(&dev_b), None);

        // Pre-seeded `sdk-pin.v1` populates `CC_SDK` and `CC_DEVDIR` without invoking `xcrun`.
        let cache_file = home.join("cache/sdk-pin.v1");
        std::fs::create_dir_all(cache_file.parent().unwrap()).unwrap();
        std::fs::write(&cache_file, format!("{key_a}\n{}\n", fake_sdk.display())).unwrap();
        pin_sdk_cached(&home, &mut dev_a);
        assert_eq!(dev_a.text(names::CC_SDK), fake_sdk.to_str());
        assert_eq!(dev_a.text(names::CC_DEVDIR), Some("/dev/a"));
        assert!(sdk_already_pinned(&dev_a));

        // `./configure` probe invocations that hit `should_bypass_cache` also bypass `/usr/bin/cc`
        // directly to Xcode `clang` while preserving all safety guards.
        let os = |words: &[&str]| -> Vec<OsString> { words.iter().map(OsString::from).collect() };
        let base_env = ConductorEnv::seeded_with([
            (OsString::from(names::MACOS_LINKER), fake_clang.clone().into_os_string()),
            (OsString::from(names::CC_SDK), fake_sdk.clone().into_os_string()),
            (OsString::from(names::CC_DEVDIR), OsString::from("")),
        ]);
        for probe in [
            &["conftest.c", "-o", "conftest"][..],
            &["-c", "conftest.c", "-o", "a.out"],
            &["-E", "conftest.c"],
            &["-v"],
            &["-M", "src/a.c"],
            &["-dumpversion"],
        ] {
            let probe_args = os(probe);
            assert!(should_bypass_cache(&probe_args), "expected bypass for {probe:?}");
            let mut real = PathBuf::from("/usr/bin/cc");
            let mut env = base_env.clone();
            assert!(maybe_bypass_apple_cc_shim("cc", &mut real, &probe_args, &mut env, &absent_usr_local, Some(&xcode_link)));
            assert_eq!(real, fake_clang, "probe {probe:?} must bypass /usr/bin/cc");
            assert_eq!(env.text(names::SDKROOT), fake_sdk.to_str());
        }
        // C++ (`c++`/`clang++`) probe calls select sibling `clang++` on `should_bypass_cache`.
        for (driver, shim, probe) in [
            ("c++", "/usr/bin/c++", &["-E", "conftest.cpp"][..]),
            ("clang++", "/usr/bin/clang++", &["-dumpversion"][..]),
        ] {
            let probe_args = os(probe);
            assert!(should_bypass_cache(&probe_args), "expected bypass for {driver} {probe:?}");
            let mut real = PathBuf::from(shim);
            let mut env = base_env.clone();
            assert!(maybe_bypass_apple_cc_shim(driver, &mut real, &probe_args, &mut env, &absent_usr_local, Some(&xcode_link)));
            assert_eq!(real, fake_clangxx, "{driver} probe {probe:?} must select sibling clang++");
            assert_eq!(env.text(names::SDKROOT), fake_sdk.to_str());
        }
        // Non-Xcode compilers and unsafe flags still refuse the bypass on probe calls.
        let mut custom_real = PathBuf::from("/opt/homebrew/bin/gcc");
        let mut env = base_env.clone();
        assert!(!maybe_bypass_apple_cc_shim("cc", &mut custom_real, &os(&["-dumpversion"]), &mut env, &absent_usr_local, Some(&xcode_link)));
        assert_eq!(custom_real, PathBuf::from("/opt/homebrew/bin/gcc"));
        let mut shim_real = PathBuf::from("/usr/bin/cc");
        let mut bad_sdk_env = base_env.clone();
        bad_sdk_env.set(names::SDKROOT, "macosx");
        assert!(!maybe_bypass_apple_cc_shim("cc", &mut shim_real, &os(&["-E", "conftest.c"]), &mut bad_sdk_env, &absent_usr_local, Some(&xcode_link)));
        assert_eq!(shim_real, PathBuf::from("/usr/bin/cc"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn nativecc_prepare_skips_sdk_pin_when_toolchains_is_set() {
        let dir = std::env::temp_dir().join(format!("wz-prepare-tc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let home = dir.join("home");
        let depot_root = dir.join("depot");
        let self_exe = dir.join("bin/whizzler");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(self_exe.parent().unwrap()).unwrap();
        std::fs::write(&self_exe, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&self_exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = whizzler_depot::Depot::natives_at(&depot_root);
        let ctx = Ctx {
            voice: Voice::for_stderr(),
            knobs: crate::envplan::knobs::Knobs { cc_builtin: true, ..crate::envplan::knobs::Knobs::default() },
            home: home.clone(),
            cwd: dir.clone(),
            self_exe,
            toolchain_arg: None,
        };
        let mut env = ConductorEnv::seeded_with([
            (OsString::from(names::PATH), OsString::from("/usr/bin:/bin")),
            (OsString::from("TOOLCHAINS"), OsString::from("custom.toolchain")),
            (OsString::from(names::CC_SDK), OsString::from("/stale/sdk")),
            (OsString::from(names::CC_DEVDIR), OsString::from("/stale/devdir")),
        ]);
        prepare(&ctx, Some(&depot), &mut env);
        assert_eq!(env.get(names::CC_SDK), None, "TOOLCHAINS must prevent CC_SDK pinning in prepare");
        assert_eq!(env.get(names::CC_DEVDIR), None, "TOOLCHAINS must clear stale CC_DEVDIR in prepare");
        assert_eq!(env.get(names::MACOS_LINKER), None, "TOOLCHAINS must prevent MACOS_LINKER pinning in prepare");
        assert!(!home.join("cache/sdk-pin.v1").exists(), "TOOLCHAINS must not write sdk-pin.v1");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_should_bypass_cache_catches_cc_rs_probes_and_non_cacheable_flags() {
        let os = |words: &[&str]| -> Vec<OsString> { words.iter().map(OsString::from).collect() };
        for bypassed in [
            &["-c", "probe.c", "-o", "probe.o"][..],
            &["-c", "/tmp/cc/probe.cc", "-o", "/tmp/cc/probe.o"],
            &["-c", "/tmp/cc/probe.cpp", "-o", "/tmp/cc/probe.o"],
            &["-c", "/tmp/cc/probe.cxx", "-o", "/tmp/cc/probe.o"],
            &["-c", "/tmp/cc/probe.m", "-o", "/tmp/cc/probe.o"],
            &["-c", "/tmp/cc/probe.mm", "-o", "/tmp/cc/probe.o"],
            &["-c", "/tmp/cc/flag_check.c", "-o", "/tmp/cc/flag_check.o"],
            &["-c", "-MMD", "src/a.c", "-o", "out/a.o"],
            &["-c", "-V", "src/a.c", "-o", "out/a.o"],
            &["-c", "-qversion", "src/a.c", "-o", "out/a.o"],
            &["-c", "-dumpfullversion", "src/a.c", "-o", "out/a.o"],
            &["-c", "--print-search-dirs", "src/a.c", "-o", "out/a.o"],
            &["-c", "-Wp,-MD,out/a.d", "src/a.c", "-o", "out/a.o"],
            &["-c", "-Wl,--as-needed", "src/a.c", "-o", "out/a.o"],
            &["-c", "-Wa,--noexecstack", "src/a.c", "-o", "out/a.o"],
            &["-c", "-save-temps", "src/a.c", "-o", "out/a.o"],
            &["-c", "-save-temps=obj", "src/a.c", "-o", "out/a.o"],
            &["-c", "-flto", "src/a.c", "-o", "out/a.o"],
            &["-c", "-flto=thin", "src/a.c", "-o", "out/a.o"],
            &["-c", "-fsanitize=address", "src/a.c", "-o", "out/a.o"],
            &["-c", "-fprofile-generate", "src/a.c", "-o", "out/a.o"],
            &["-c", "-include-pch", "pre.pch", "src/a.c", "-o", "out/a.o"],
            &["-c", "-include-pch=pre.pch", "src/a.c", "-o", "out/a.o"],
            &["-c", "-march=native", "src/a.c", "-o", "out/a.o"],
        ] {
            assert!(should_bypass_cache(&os(bypassed)), "expected bypass for {bypassed:?}");
        }
        for cacheable in [
            &["-c", "foo.c", "-o", "foo.o"][..],
            &["-O2", "-Iinc", "-c", "src/parser.c", "-o", "out/parser.o"],
            &["-c", "-D", "-MMD", "foo.c", "-o", "foo.o"],
        ] {
            assert!(!should_bypass_cache(&os(cacheable)), "expected cacheable for {cacheable:?}");
        }
    }

    #[test]
    fn nativecc_prepare_skips_alias_install_when_external_wrapper_is_configured() {
        let env_of = |pairs: &[(&str, &str)]| {
            ConductorEnv::seeded_with(pairs.iter().map(|&(k, v)| (OsString::from(k), OsString::from(v))))
        };
        for wrapped in [
            &[("CC_KNOWN_WRAPPER_CUSTOM", "kache")][..],
            &[("HOST_CC", "kache cc")],
            &[("CC", "/opt/homebrew/bin/sccache clang")],
            &[("CXX", "ccache clang++")],
            &[("HOST_CXX", "distcc g++")],
            &[("CC", "icecc cc")],
        ] {
            assert!(external_cc_wrapper_configured(&env_of(wrapped)), "expected wrapper detection for {wrapped:?}");
        }
        for unwrapped in [
            &[][..],
            &[("CC_KNOWN_WRAPPER_CUSTOM", "")],
            &[("CC_KNOWN_WRAPPER_CUSTOM", "   ")],
            &[("CC", "clang")],
            &[("HOST_CC", "/usr/bin/cc")],
            &[("CC", "my-ccache cc")],
        ] {
            assert!(!external_cc_wrapper_configured(&env_of(unwrapped)), "unexpected wrapper detection for {unwrapped:?}");
        }

        let dir = std::env::temp_dir().join(format!("wz-prepare-extwrap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let home = dir.join("home");
        let depot_root = dir.join("depot");
        let self_exe = dir.join("bin/whizzler");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(self_exe.parent().unwrap()).unwrap();
        std::fs::write(&self_exe, b"#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&self_exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = whizzler_depot::Depot::natives_at(&depot_root);

        let default_ctx = Ctx {
            voice: Voice::for_stderr(),
            knobs: crate::envplan::knobs::Knobs::default(),
            home: home.clone(),
            cwd: dir.clone(),
            self_exe: self_exe.clone(),
            toolchain_arg: None,
        };
        let mut env = env_of(&[
            (names::PATH, "/usr/bin:/bin"),
            ("TOOLCHAINS", "test"),
            ("CC_KNOWN_WRAPPER_CUSTOM", "kache"),
            ("HOST_CC", "kache cc"),
        ]);
        prepare(&default_ctx, Some(&depot), &mut env);
        assert_eq!(env.text(names::PATH), Some("/usr/bin:/bin"), "must not prepend cc-alias when external wrapper is active");
        assert_eq!(env.get(names::ROLE_CC), None);
        assert_eq!(env.get(names::NATIVE_WRAPPERS), None);
        assert_eq!(env.get(names::CC_OBJDIR), None);

        // Cargo `[env]` config layer (e.g. `$CARGO_HOME/config.toml` setting `HOST_CC = "kache cc"`)
        // must also skip `cc-alias` unless overridden by process env.
        let cfg_home = dir.join("cargo-home");
        std::fs::create_dir_all(&cfg_home).unwrap();
        std::fs::write(
            cfg_home.join("config.toml"),
            "[env]\nHOST_CC = \"kache cc\"\nCC_KNOWN_WRAPPER_CUSTOM = \"kache\"\n",
        )
        .unwrap();
        let layers = crate::frontdesk::config_layers::ConfigLayers::gather(&dir, Some(&cfg_home), &[]);
        let mut cfg_env = env_of(&[(names::PATH, "/usr/bin:/bin"), ("TOOLCHAINS", "test")]);
        assert!(external_cc_wrapper_configured_with_layers(&cfg_env, Some(&layers)));
        prepare_with_layers(&default_ctx, Some(&depot), &mut cfg_env, Some(&layers));
        assert_eq!(cfg_env.text(names::PATH), Some("/usr/bin:/bin"));
        assert_eq!(cfg_env.get(names::ROLE_CC), None);
        // Process env overriding both keys clears the external wrapper.
        let cleared_env = env_of(&[("HOST_CC", "cc"), ("CC_KNOWN_WRAPPER_CUSTOM", "")]);
        assert!(!external_cc_wrapper_configured_with_layers(&cleared_env, Some(&layers)));

        // Explicit WHIZZLER_CC_BUILTIN=1 overrides the external wrapper guard.
        let forced_ctx = Ctx {
            knobs: crate::envplan::knobs::Knobs { cc_builtin: true, ..crate::envplan::knobs::Knobs::default() },
            ..default_ctx
        };
        prepare(&forced_ctx, Some(&depot), &mut env);
        assert_eq!(env.text(names::ROLE_CC), Some("1"));
        assert!(env.get(names::NATIVE_WRAPPERS).is_some());
        assert!(env.text(names::PATH).is_some_and(|p| p.contains(alias::ALIAS_DIR_PREFIX)));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
