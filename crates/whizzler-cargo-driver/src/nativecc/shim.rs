//! Fast-path bypass screening, macOS Apple `xcrun` shim bypass, and throwaway
//! configure-probe `dsymutil` suppression for the C/C++ compiler wrapper.

#[cfg(unix)]
use std::ffi::OsString;
#[cfg(unix)]
use std::path::Path;
#[cfg(target_os = "macos")]
use std::path::PathBuf;

#[cfg(target_os = "macos")]
use crate::envplan::child::ConductorEnv;
#[cfg(target_os = "macos")]
use crate::envplan::names;

/// True for standalone compiler flags that take the next argv word as their value.
#[cfg(unix)]
pub(super) fn takes_next_arg(flag: &str) -> bool {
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

/// True when a file leaf belongs to an autoconf, mklove, or CMake throwaway probe.
#[cfg(unix)]
fn is_throwaway_probe_leaf(name: &str) -> bool {
    name == "conftest"
        || name.starts_with("conftest.")
        || name.starts_with("_mkltmp")
        || name.starts_with("testCCompiler.")
        || name.starts_with("testCXXCompiler.")
}

/// True when an `-o` destination path is a non-cacheable probe/throwaway output
/// (stdout `-`, `/dev/null`, `a.out`, autoconf `conftest*`, or mklove `_mkltmp*`).
#[cfg(unix)]
pub(super) fn is_probe_output(out: &str) -> bool {
    if out == "-" || out == "/dev/null" {
        return true;
    }
    let path = Path::new(out);
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && (name == "a.out" || is_throwaway_probe_leaf(name))
    {
        return true;
    }
    false
}

/// True when an invocation must bypass the built-in C/C++ object cache before SDK pinning,
/// depot setup, or `ready_call`.
#[cfg(all(test, unix))]
pub(super) fn should_bypass_cache(args: &[OsString]) -> bool {
    should_bypass_cache_for(args, false)
}

/// When `ccache_active` is true, only bypass invocations that `ccache` itself cannot cache
/// (non-`-c`, info/preprocess/asm probes, throwaway outputs, stdin/`/dev/null`, autoconf/mklove/CMake
/// probes). Built-in-only exclusions (`-MMD`, `-Wp,*`, `-Wl,*`, non-allowlisted `-Wa,*`,
/// `-save-temps*`, `-flto*`, `-fsanitize=*`, `-fprofile-*`, `-include-pch*`, `-march=native`,
/// `probe.*`, `flag_check.c`) are bypassed only when the built-in cache handles the call.
#[cfg(unix)]
pub(super) fn should_bypass_cache_for(args: &[OsString], ccache_active: bool) -> bool {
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
                    || (word.starts_with("-Wa,") && !super::argscan::wa_flag_allowed(word))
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
            && (is_throwaway_probe_leaf(name)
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

/// True when an Apple Clang compile+link invocation is a throwaway autoconf/mklove/CMake
/// probe carrying active `-g*` debug flags (where Apple Clang otherwise spawns `dsymutil`
/// for ~30 ms per probe to build a throwaway `conftest.dSYM` bundle).
///
/// Appending `-g0` suppresses `dsymutil` while preserving Clang option validation of all
/// preceding `-g*` flags (including under `-Werror=unused-command-line-argument`).
#[cfg(any(target_os = "macos", all(unix, test)))]
pub(super) fn should_skip_probe_dsymutil(args: &[OsString]) -> bool {
    let mut has_source = false;
    let mut is_probe = false;
    let mut debug_active = false;
    let mut i = 0usize;
    while i < args.len() {
        let Some(word) = args[i].to_str() else {
            return false;
        };
        if matches!(
            word,
            "-c" | "-S"
                | "-E"
                | "-M"
                | "-MM"
                | "-v"
                | "-V"
                | "-###"
                | "--version"
                | "-fsyntax-only"
                | "-flto"
                | "-Xclang"
        ) || word.starts_with("-save-temps")
            || word.starts_with("-flto=")
        {
            return false;
        }
        if let Some(out) = word.strip_prefix("-o") {
            let target = if !out.is_empty() {
                i += 1;
                Some(out)
            } else {
                let next = args.get(i + 1).and_then(|v| v.to_str());
                i += 2;
                next
            };
            if let Some(t) = target {
                if t == "-" || t == "/dev/null" {
                    return false;
                }
                if let Some(leaf) = Path::new(t).file_name().and_then(|n| n.to_str())
                    && (leaf == "a.out" || is_throwaway_probe_leaf(leaf))
                {
                    is_probe = true;
                }
            }
            continue;
        }
        if takes_next_arg(word) {
            i += 2;
            continue;
        }
        if word == "-g0" || word == "-ggdb0" {
            debug_active = false;
            i += 1;
            continue;
        }
        if word == "-g"
            || word.starts_with("-gdwarf")
            || word.starts_with("-ggdb")
            || word.starts_with("-gfull")
            || word.starts_with("-gstrict-dwarf")
            || word.starts_with("-gline-tables-only")
            || matches!(word, "-g1" | "-g2" | "-g3")
        {
            debug_active = true;
            i += 1;
            continue;
        }
        if word.starts_with('-') {
            i += 1;
            continue;
        }
        let path = Path::new(word);
        if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("c" | "cc" | "cpp" | "cxx" | "C" | "m" | "mm")
        ) {
            has_source = true;
        }
        if let Some(leaf) = path.file_name().and_then(|n| n.to_str())
            && is_throwaway_probe_leaf(leaf)
        {
            is_probe = true;
        }
        if path.components().any(|c| {
            matches!(
                c,
                std::path::Component::Normal(n) if n == "CMakeTmp" || n == "CMakeScratch"
            )
        }) {
            is_probe = true;
        }
        i += 1;
    }
    has_source && is_probe && debug_active
}

/// Classification of sysroot/response-file flags for macOS `/usr/bin/cc` bypass safety.
#[cfg(any(target_os = "macos", all(unix, test)))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SysrootArgKind {
    /// No `-isysroot`, `--sysroot`, or `@response-file` in `args`.
    None,
    /// Explicit `-isysroot` (standalone or glued) and no `--sysroot` or `@response-file`.
    Isysroot,
    /// `--sysroot` or `@response-file` present: never bypass `/usr/bin/cc`.
    UnsafeToBypass,
}

/// Scans `args` for `-isysroot`, `--sysroot`, and `@response-file` arguments.
#[cfg(any(target_os = "macos", all(unix, test)))]
pub(super) fn scan_sysroot_args(args: &[OsString]) -> SysrootArgKind {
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
pub(super) fn is_executable_file(path: &Path) -> bool {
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

#[cfg(target_os = "macos")]
pub(super) fn is_apple_cc_shim(driver: &str, real: &Path) -> bool {
    (matches!(driver, "cc" | "clang" | "gcc")
        && matches!(real.to_str(), Some("/usr/bin/cc" | "/usr/bin/clang" | "/usr/bin/gcc")))
        || (matches!(driver, "c++" | "clang++" | "g++")
            && matches!(real.to_str(), Some("/usr/bin/c++" | "/usr/bin/clang++" | "/usr/bin/g++")))
}

/// On macOS, resolves `/usr/bin/{cc,clang,gcc,c++,clang++,g++}` directly to the cached
/// Xcode/CLT `clang` / `clang++` binary from `__WHIZZLER_MACOS_LINKER` to bypass
/// Apple `xcrun` shim overhead (~4–5 ms/call).
#[cfg(target_os = "macos")]
pub(super) fn maybe_bypass_apple_cc_shim(
    driver: &str,
    real: &mut PathBuf,
    args: &[OsString],
    env: &mut ConductorEnv,
    usr_local_include: &Path,
    xcode_select_link: Option<&Path>,
) -> bool {
    let is_c_shim = matches!(driver, "cc" | "clang" | "gcc")
        && matches!(real.to_str(), Some("/usr/bin/cc" | "/usr/bin/clang" | "/usr/bin/gcc"));
    let is_cxx_shim = matches!(driver, "c++" | "clang++" | "g++")
        && matches!(real.to_str(), Some("/usr/bin/c++" | "/usr/bin/clang++" | "/usr/bin/g++"));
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
        Some(sdk) if is_valid_macos_sdk_dir(Path::new(sdk)) => true,
        Some(_) => return false,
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
pub(super) fn bypass_apple_cc_shim_if_safe(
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn os_args(words: &[&str]) -> Vec<OsString> {
        words.iter().map(OsString::from).collect()
    }

    #[test]
    fn probe_dsymutil_skip_matches_throwaway_link_probes_only() {
        assert!(should_skip_probe_dsymutil(&os_args(&[
            "-o", "conftest", "-O0", "-g", "-gdwarf-2", "conftest.c"
        ])));
        assert!(should_skip_probe_dsymutil(&os_args(&[
            "-Wall", "-Werror", "-gstrict-dwarf", "_mkltmp123.c", "-o", "_mkltmp123"
        ])));
        assert!(should_skip_probe_dsymutil(&os_args(&[
            "-g", "CMakeTmp/src.c", "-o", "CMakeTmp/a.out"
        ])));
        // Must NOT fire for real compilations (-c), non-probes, or already-disabled -g0.
        assert!(!should_skip_probe_dsymutil(&os_args(&["-c", "-g", "conftest.c", "-o", "conftest.o"])));
        assert!(!should_skip_probe_dsymutil(&os_args(&["-g", "app.c", "-o", "my_tool"])));
        assert!(!should_skip_probe_dsymutil(&os_args(&["-o", "conftest", "conftest.c"])));
        assert!(!should_skip_probe_dsymutil(&os_args(&["-g", "-g0", "conftest.c", "-o", "conftest"])));
        assert!(!should_skip_probe_dsymutil(&os_args(&["-v", "-g", "conftest.c", "-o", "conftest"])));
    }

    #[test]
    fn bypass_allows_cacheable_wa_flags_and_catches_mkltmp() {
        assert!(!should_bypass_cache(&os_args(&[
            "-c", "-Wa,--noexecstack", "-Wa,--debug-prefix-map=/src=.", "foo.S", "-o", "foo.o"
        ])));
        assert!(should_bypass_cache(&os_args(&["-c", "-Wa,--unknown", "foo.S", "-o", "foo.o"])));
        assert!(should_bypass_cache(&os_args(&["-c", "_mkltmp99.c", "-o", "_mkltmp99.o"])));
    }
}
