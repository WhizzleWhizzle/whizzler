//! Tiny zero-dependency C/C++ compiler wrapper shim for Whizzler.
//!
//! Fast-paths non-cacheable probes/links (including macOS Apple `xcrun` shim bypass,
//! throwaway probe `dsymutil` skip, and Windows MSVC `cl.exe` / `clang-cl` bypasses)
//! and `ccache` dispatch, delegating only cacheable built-in compile calls to the
//! `whizzler` driver binary.

#[cfg(all(unix, any(target_os = "macos", test)))]
mod apple_shim;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal_tscc;

use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

const ALIAS_DIR_PREFIX: &str = "cc-alias-";
const ENV_PATH: &str = "PATH";
const ENV_NATIVE_WRAPPERS: &str = "__WHIZZLER_NATIVE_WRAPPERS";
const ENV_CC_DRIVER: &str = "__WHIZZLER_CC_DRIVER";
#[cfg(not(unix))]
const ENV_CC_ARGV0_HANDOFF: &str = "__WHIZZLER_CC_ARGV0";

fn main() {
    let mut argv = std::env::args_os();
    let argv0 = argv.next().unwrap_or_else(|| OsString::from("cc"));
    let args: Vec<OsString> = argv.collect();
    #[cfg(unix)]
    unix::run(argv0, args);
    #[cfg(not(unix))]
    non_unix::run(argv0, args);
}

fn find_driver_exe(self_exe: &Path) -> Option<PathBuf> {
    if let Some(val) = std::env::var_os(ENV_CC_DRIVER).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(val));
    }
    let bin = if cfg!(windows) { "whizzler.exe" } else { "whizzler" };
    self_exe.parent().map(|dir| dir.join(bin))
}

fn normalize_driver_leaf(argv0: &OsStr) -> String {
    let raw = Path::new(argv0)
        .file_name()
        .map(|l| l.to_string_lossy().into_owned())
        .unwrap_or_else(|| "cc".into());
    let lower = raw.to_ascii_lowercase();
    let stripped = lower.strip_suffix(".exe").unwrap_or(&lower);
    if matches!(
        stripped,
        "cc" | "c++" | "clang" | "clang++" | "gcc" | "g++" | "cl" | "clang-cl" | "whizzler-cc-id"
    ) || cfg!(windows)
    {
        stripped.to_string()
    } else {
        raw
    }
}

fn is_msvc_driver(driver: &str) -> bool {
    matches!(driver, "cl" | "clang-cl")
}

#[cfg(windows)]
fn normalize_win_dir_key(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    let unified = stripped.replace('/', "\\");
    let trimmed = unified.trim_end_matches('\\');
    if trimmed.is_empty() {
        unified.to_ascii_lowercase()
    } else {
        trimmed.to_ascii_lowercase()
    }
}

#[cfg(windows)]
mod win_id {
    use std::ffi::c_void;
    use std::fs::OpenOptions;
    use std::os::windows::fs::OpenOptionsExt as _;
    use std::os::windows::io::AsRawHandle as _;
    use std::path::Path;

    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const FILE_SHARE_ALL: u32 = 0x0000_0007;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;

    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandle(handle: *mut c_void, info: *mut ByHandleFileInformation) -> i32;
    }

    pub(crate) fn file_id(path: &Path) -> Option<(u64, u64)> {
        let file = OpenOptions::new()
            .access_mode(FILE_READ_ATTRIBUTES)
            .share_mode(FILE_SHARE_ALL)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
            .ok()?;
        let mut info = ByHandleFileInformation::default();
        // SAFETY: `file` is a valid open Win32 handle and `info` is an aligned output buffer.
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle().cast(), &mut info) };
        if ok == 0 {
            return None;
        }
        let vol = u64::from(info.volume_serial_number);
        let idx = (u64::from(info.file_index_high) << 32) | u64::from(info.file_index_low);
        (vol != 0 || idx != 0).then_some((vol, idx))
    }
}

fn is_shim_den_with(dir: &Path, native_wrappers: Option<&OsStr>) -> bool {
    if dir.file_name().and_then(OsStr::to_str).is_some_and(|n| {
        if cfg!(windows) {
            n.len() >= ALIAS_DIR_PREFIX.len()
                && n[..ALIAS_DIR_PREFIX.len()].eq_ignore_ascii_case(ALIAS_DIR_PREFIX)
        } else {
            n.starts_with(ALIAS_DIR_PREFIX)
        }
    }) {
        return true;
    }
    native_wrappers.filter(|v| !v.is_empty()).is_some_and(|m| {
        let mp = Path::new(m);
        if mp == dir {
            return true;
        }
        #[cfg(windows)]
        {
            if normalize_win_dir_key(mp) == normalize_win_dir_key(dir) {
                return true;
            }
            if let (Some(a), Some(b)) = (win_id::file_id(mp), win_id::file_id(dir))
                && a == b
            {
                return true;
            }
        }
        false
    })
}

pub(crate) fn path_past_shim_dens_in(path_var: Option<&OsStr>, native_wrappers: Option<&OsStr>) -> Option<OsString> {
    std::env::join_paths(
        std::env::split_paths(path_var?)
            .filter(|dir| dir.as_os_str().is_empty() || !is_shim_den_with(dir, native_wrappers)),
    )
    .ok()
}

pub(crate) fn takes_next_arg(flag: &str) -> bool {
    matches!(
        flag,
        "-o" | "-MF" | "-MT" | "-MQ" | "-x" | "-I" | "-F" | "-D" | "-U" | "-include" | "-imacros"
            | "-isystem" | "-iquote" | "-idirafter" | "-isysroot" | "-iframework" | "--sysroot"
            | "-target" | "-arch" | "--param" | "-Xclang" | "-B"
    )
}

pub(crate) fn has_cmake_probe_dir(path: &Path) -> bool {
    path.components().any(|c| {
        matches!(
            c,
            Component::Normal(n)
                if n.to_str().is_some_and(|s| s.eq_ignore_ascii_case("CMakeTmp") || s.eq_ignore_ascii_case("CMakeScratch"))
        )
    })
}

pub(crate) fn is_probe_output_leaf(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "a.out"
        || lower == "conftest"
        || lower.starts_with("conftest.")
        || lower.starts_with("_mkltmp")
        || lower.starts_with("testccompiler")
        || lower.starts_with("testcxxcompiler")
        || lower.starts_with("compileridc")
        || lower.starts_with("compileridcxx")
}

fn is_probe_output(out: &str) -> bool {
    if out == "-" || out == "/dev/null" {
        return true;
    }
    let path = Path::new(out);
    has_cmake_probe_dir(path) || path.file_name().and_then(OsStr::to_str).is_some_and(is_probe_output_leaf)
}

fn is_cacheable_wa_flag(word: &str) -> bool {
    if word == "-Wa,--noexecstack" {
        return true;
    }
    let Some(mapping) = word.strip_prefix("-Wa,--debug-prefix-map=") else {
        return false;
    };
    !mapping.contains(',') && matches!(mapping.split_once('='), Some((from, _)) if !from.is_empty())
}

pub(crate) fn should_bypass_cache_for(args: &[OsString], ccache_active: bool) -> bool {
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
                "-v" | "-V" | "--version" | "-qversion" | "-E" | "-S" | "-M" | "-MM"
                    | "-dumpversion" | "-dumpfullversion" | "-dumpmachine" | "-dumpspecs"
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
                    || (word.starts_with("-Wa,") && !is_cacheable_wa_flag(word))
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
        if let Some(name) = path.file_name().and_then(OsStr::to_str)
            && (name == "conftest"
                || name.starts_with("conftest.")
                || name.starts_with("_mkltmp")
                || name.starts_with("testCCompiler.")
                || name.starts_with("testCXXCompiler.")
                || (!ccache_active
                    && matches!(
                        name,
                        "probe.c" | "probe.cc" | "probe.cpp" | "probe.cxx"
                            | "probe.m" | "probe.mm" | "flag_check.c"
                    )))
        {
            return true;
        }
        if has_cmake_probe_dir(path) {
            return true;
        }
        i += 1;
    }
    !saw_compile
}

fn is_msvc_probe_input(raw: &str) -> bool {
    let path = Path::new(raw);
    if has_cmake_probe_dir(path) {
        return true;
    }
    path.file_name().and_then(OsStr::to_str).is_some_and(|name| {
        let lower = name.to_ascii_lowercase();
        is_probe_output_leaf(name)
            || matches!(
                lower.as_str(),
                "probe.c" | "probe.cc" | "probe.cpp" | "probe.cxx" | "flag_check.c"
            )
    })
}

fn is_unix_source_path(word: &str) -> bool {
    !cfg!(windows)
        && word.starts_with('/')
        && word[1..].contains('/')
        && Path::new(word)
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "c" | "cc" | "cpp" | "cxx" | "c++" | "cp"))
}

pub(crate) fn should_bypass_msvc_cache(args: &[OsString]) -> bool {
    if args.is_empty() {
        return true;
    }
    let mut saw_compile = false;
    let mut saw_rsp = false;
    let mut i = 0usize;
    while i < args.len() {
        let Some(word) = args[i].to_str() else {
            return true;
        };
        if word.starts_with('@') {
            if word.len() == 1 {
                return true;
            }
            saw_rsp = true;
            i += 1;
            continue;
        }
        let flag = word
            .strip_prefix('-')
            .or_else(|| word.strip_prefix('/').filter(|_| !is_unix_source_path(word)));
        if let Some(flag) = flag {
            if flag == "c" {
                saw_compile = true;
                i += 1;
                continue;
            }
            if matches!(
                flag,
                "P" | "E" | "EP" | "?" | "help" | "-help" | "-version" | "version"
                    | "link" | "Zi" | "ZI" | "Gm" | "Zs" | "Zg" | "translateInclude"
            ) || flag.starts_with("Fd")
                || flag.starts_with("Yc")
                || flag.starts_with("Yu")
                || flag.starts_with("Fp")
                || flag.starts_with("FA")
                || flag.starts_with("Fa")
                || flag.starts_with("Fe")
                || flag.starts_with("Fi")
                || flag.starts_with("Fm")
                || flag.starts_with("FR")
                || flag.starts_with("Fr")
                || flag.starts_with("Fs")
                || flag.starts_with("Fx")
                || flag.starts_with("MP")
                || flag.starts_with("doc")
                || flag.starts_with("showIncludes:")
                || flag.starts_with("sourceDependencies")
                || flag.starts_with("scanDependencies")
                || flag.starts_with("exportHeader")
                || flag.starts_with("headerUnit")
                || flag.starts_with("reference")
                || flag.starts_with("ifcOutput")
                || flag.starts_with("ifcSearchDir")
                || flag.starts_with("experimental:module")
                || flag.starts_with("analyze")
            {
                return true;
            }
            if let Some(out) = flag.strip_prefix("Fo") {
                if !out.is_empty() {
                    if is_msvc_probe_input(out) {
                        return true;
                    }
                    i += 1;
                    continue;
                }
                if args.get(i + 1).and_then(|v| v.to_str()).is_some_and(is_msvc_probe_input) {
                    return true;
                }
                i += 2;
                continue;
            }
            if word == "-o" {
                if args.get(i + 1).and_then(|v| v.to_str()).is_some_and(is_msvc_probe_input) {
                    return true;
                }
                i += 2;
                continue;
            }
            if let Some(out) = word.strip_prefix("-o")
                && !out.is_empty()
            {
                if is_msvc_probe_input(out) {
                    return true;
                }
                i += 1;
                continue;
            }
            if matches!(
                flag,
                "I" | "D" | "U" | "FI" | "Tc" | "Tp" | "imsvc" | "external:I" | "isystem" | "include" | "target"
            ) {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if is_msvc_probe_input(word) {
            return true;
        }
        i += 1;
    }
    !saw_compile && !saw_rsp
}

pub(crate) fn should_bypass_cache_for_driver(driver: &str, args: &[OsString], ccache_active: bool) -> bool {
    if is_msvc_driver(driver) {
        should_bypass_msvc_cache(args)
    } else {
        should_bypass_cache_for(args, ccache_active)
    }
}

#[cfg(not(unix))]
mod non_unix {
    use std::ffi::{OsStr, OsString};
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use super::{
        ENV_CC_ARGV0_HANDOFF, ENV_CC_DRIVER, ENV_NATIVE_WRAPPERS, ENV_PATH, find_driver_exe, is_shim_den_with,
        normalize_driver_leaf, path_past_shim_dens_in, should_bypass_cache_for_driver,
    };

    const ENV_PATHEXT: &str = "PATHEXT";

    pub fn run(argv0: OsString, args: Vec<OsString>) -> ! {
        let driver = normalize_driver_leaf(&argv0);
        let me = std::env::current_exe().unwrap_or_default();

        if driver == "whizzler-cc-id" {
            run_driver(&me, &argv0, &args);
        }

        if should_bypass_cache_for_driver(&driver, &args, false) {
            let path_var = std::env::var_os(ENV_PATH);
            let pathext = std::env::var_os(ENV_PATHEXT);
            let native_wrappers = std::env::var_os(ENV_NATIVE_WRAPPERS);
            let driver_exe = std::env::var_os(ENV_CC_DRIVER).filter(|v| !v.is_empty()).map(PathBuf::from);
            let Some(real) = seek_real_tool_in(
                &driver,
                path_var.as_deref(),
                pathext.as_deref(),
                native_wrappers.as_deref(),
                &me,
                driver_exe.as_deref(),
            ) else {
                eprintln!("whizzler-cc: could not find real `{driver}` on PATH");
                std::process::exit(127);
            };
            let past_path = path_past_shim_dens_in(path_var.as_deref(), native_wrappers.as_deref());
            let mut cmd = Command::new(&real);
            cmd.args(&args).env_remove(ENV_CC_ARGV0_HANDOFF);
            if let Some(p) = past_path.filter(|p| path_var.as_deref() != Some(p.as_os_str())) {
                cmd.env(ENV_PATH, p);
            }
            match cmd.status() {
                Ok(status) => std::process::exit(status.code().unwrap_or(1)),
                Err(err) => {
                    eprintln!("whizzler-cc: failed to run {}: {err}", real.display());
                    std::process::exit(127);
                }
            }
        }

        run_driver(&me, &argv0, &args);
    }

    fn run_driver(self_exe: &Path, argv0: &OsStr, args: &[OsString]) -> ! {
        let Some(driver_exe) = find_driver_exe(self_exe) else {
            eprintln!("whizzler-cc: unable to locate whizzler driver binary");
            std::process::exit(127);
        };
        match Command::new(&driver_exe)
            .env(ENV_CC_ARGV0_HANDOFF, argv0)
            .args(args)
            .status()
        {
            Ok(status) => std::process::exit(status.code().unwrap_or(1)),
            Err(err) => {
                eprintln!("whizzler-cc: failed to run {}: {err}", driver_exe.display());
                std::process::exit(127);
            }
        }
    }

    fn path_extensions(pathext: Option<&OsStr>) -> Vec<String> {
        let raw = pathext
            .and_then(OsStr::to_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(".COM;.EXE;.BAT;.CMD");
        let mut exts: Vec<String> = raw
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                let lower = s.to_ascii_lowercase();
                if lower.starts_with('.') { lower } else { format!(".{lower}") }
            })
            .collect();
        if exts.is_empty() {
            exts = [".com", ".exe", ".bat", ".cmd"].into_iter().map(String::from).collect();
        }
        exts
    }

    struct SelfLookup<'a> {
        self_exe: &'a Path,
        driver_exe: Option<&'a Path>,
        #[cfg(windows)]
        self_id: Option<Option<(u64, u64)>>,
        #[cfg(windows)]
        driver_id: Option<Option<(u64, u64)>>,
        self_canon: Option<Option<PathBuf>>,
        driver_canon: Option<Option<PathBuf>>,
    }

    impl<'a> SelfLookup<'a> {
        fn new(self_exe: &'a Path, driver_exe: Option<&'a Path>) -> Self {
            Self {
                self_exe,
                driver_exe,
                #[cfg(windows)]
                self_id: None,
                #[cfg(windows)]
                driver_id: None,
                self_canon: None,
                driver_canon: None,
            }
        }

        fn matches(&mut self, cand: &Path) -> bool {
            #[cfg(windows)]
            {
                if let Some(cid) = super::win_id::file_id(cand) {
                    if *self.self_id.get_or_insert_with(|| super::win_id::file_id(self.self_exe)) == Some(cid) {
                        return true;
                    }
                    if let Some(drv) = self.driver_exe
                        && *self.driver_id.get_or_insert_with(|| super::win_id::file_id(drv)) == Some(cid)
                    {
                        return true;
                    }
                }
            }
            let Some(cand_canon) = std::fs::canonicalize(cand).ok() else {
                return false;
            };
            if self.self_canon.get_or_insert_with(|| std::fs::canonicalize(self.self_exe).ok()).as_ref()
                == Some(&cand_canon)
            {
                return true;
            }
            if let Some(drv) = self.driver_exe
                && self.driver_canon.get_or_insert_with(|| std::fs::canonicalize(drv).ok()).as_ref()
                    == Some(&cand_canon)
            {
                return true;
            }
            false
        }
    }

    pub(crate) fn seek_real_tool_in(
        name: &str,
        path_var: Option<&OsStr>,
        pathext: Option<&OsStr>,
        native_wrappers: Option<&OsStr>,
        self_exe: &Path,
        driver_exe: Option<&Path>,
    ) -> Option<PathBuf> {
        let path_var = path_var?;
        let exts = path_extensions(pathext);
        let lower_name = name.to_ascii_lowercase();
        let has_exec_ext = exts.iter().any(|ext| lower_name.ends_with(ext));
        let mut lookup = SelfLookup::new(self_exe, driver_exe);

        for dir in std::env::split_paths(path_var) {
            if dir.as_os_str().is_empty() || is_shim_den_with(&dir, native_wrappers) {
                continue;
            }
            let candidates: Vec<PathBuf> = if has_exec_ext {
                vec![dir.join(name)]
            } else {
                let mut list = Vec::with_capacity(exts.len() + 1);
                for ext in &exts {
                    list.push(dir.join(format!("{name}{ext}")));
                }
                list.push(dir.join(name));
                list
            };
            for candidate in candidates {
                if !std::fs::metadata(&candidate).is_ok_and(|m| m.is_file()) {
                    continue;
                }
                if lookup.matches(&candidate) {
                    continue;
                }
                return Some(candidate);
            }
        }
        None
    }
}

#[cfg(unix)]
mod unix {
    use std::ffi::{OsStr, OsString};
    use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
    use std::os::unix::process::CommandExt as _;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    #[cfg(target_os = "macos")]
    use crate::apple_shim::{
        AppleShimEnv, is_apple_cc_shim, maybe_bypass_apple_cc_shim, should_skip_probe_dsymutil,
    };
    #[cfg(any(target_os = "macos", test))]
    pub(crate) use super::{has_cmake_probe_dir, is_probe_output_leaf, takes_next_arg};
    use super::{
        ENV_CC_DRIVER, ENV_NATIVE_WRAPPERS, ENV_PATH, find_driver_exe, is_shim_den_with, normalize_driver_leaf,
        path_past_shim_dens_in, should_bypass_cache_for_driver,
    };

    const ENV_CC_CCACHE: &str = "__WHIZZLER_CC_CCACHE";
    const ENV_CC_OBJDIR: &str = "__WHIZZLER_CC_OBJDIR";
    const ENV_SDKROOT: &str = "SDKROOT";

    pub fn run(argv0: OsString, args: Vec<OsString>) -> ! {
        let driver = normalize_driver_leaf(&argv0);
        let me = std::env::current_exe().unwrap_or_default();

        if driver == "whizzler-cc-id" {
            exec_driver(&me, &argv0, &args);
        }

        let ccache_env = std::env::var_os(ENV_CC_CCACHE).filter(|v| !v.is_empty());
        let has_objdir = std::env::var_os(ENV_CC_OBJDIR).is_some_and(|v| !v.is_empty());

        // Direct Apple Silicon Metal tree-sitter fast path when running uncached (`--uncached`).
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if !has_objdir && ccache_env.is_none() && crate::metal_tscc::try_direct_metal_tscc(&driver, &args) {
            std::process::exit(0);
        }

        // Fast bypass path (probes, links, non-`-c`, uncacheable flags, or uncached miss).
        if (!has_objdir && ccache_env.is_none())
            || should_bypass_cache_for_driver(&driver, &args, ccache_env.is_some())
        {
            let (real, path_override) = resolve_real_and_path(&driver, &me);
            #[cfg(target_os = "macos")]
            let (real, sdkroot_override, exec_args) = if is_apple_cc_shim(&driver, &real) {
                let shim_env = AppleShimEnv::from_process();
                if let Some((candidate, sdkroot)) = maybe_bypass_apple_cc_shim(
                    &driver,
                    &real,
                    &args,
                    &shim_env,
                    Path::new("/usr/local/include"),
                    Some(Path::new("/var/db/xcode_select_link")),
                ) {
                    let mut final_args = args;
                    if should_skip_probe_dsymutil(&final_args) {
                        final_args.push(OsString::from("-g0"));
                    }
                    (candidate, sdkroot, final_args)
                } else {
                    (real, None, args)
                }
            } else {
                (real, None, args)
            };
            #[cfg(not(target_os = "macos"))]
            let (sdkroot_override, exec_args): (Option<OsString>, Vec<OsString>) = (None, args);

            // Helix-style `-shared ... parser.c -o grammar.so` Metal GPU fast path.
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(code) = crate::metal_tscc::try_shared_metal_tscc(
                &real,
                &exec_args,
                path_override.as_deref(),
                sdkroot_override.as_deref(),
            ) {
                std::process::exit(code);
            }

            exec_program(&real, &[], &exec_args, path_override.as_deref(), sdkroot_override.as_deref());
        }

        // Fast ccache path.
        if let Some(ccache_os) = ccache_env {
            let (real, path_override) = resolve_real_and_path(&driver, &me);
            let ccache = PathBuf::from(ccache_os);
            let same = std::fs::canonicalize(&real).ok() == std::fs::canonicalize(&ccache).ok();
            if !same && ccache.is_file() {
                exec_program(&ccache, &[real.into_os_string()], &args, path_override.as_deref(), None);
            }
            exec_program(&real, &[], &args, path_override.as_deref(), None);
        }

        // Cacheable built-in path -> exec whizzler driver preserving argv[0].
        exec_driver(&me, &argv0, &args);
    }

    fn resolve_real_and_path(driver: &str, self_exe: &Path) -> (PathBuf, Option<OsString>) {
        let path_var = std::env::var_os(ENV_PATH);
        let native_wrappers = std::env::var_os(ENV_NATIVE_WRAPPERS);
        let driver_exe = std::env::var_os(ENV_CC_DRIVER).filter(|v| !v.is_empty()).map(PathBuf::from);
        let Some(real) = seek_real_tool_in(
            driver,
            path_var.as_deref(),
            native_wrappers.as_deref(),
            self_exe,
            driver_exe.as_deref(),
        ) else {
            eprintln!("whizzler-cc: could not find real `{driver}` on PATH");
            std::process::exit(127);
        };
        let past_path = path_past_shim_dens_in(path_var.as_deref(), native_wrappers.as_deref());
        let path_override = past_path.filter(|p| path_var.as_deref() != Some(p.as_os_str()));
        (real, path_override)
    }

    fn exec_program(
        program: &Path,
        pre: &[OsString],
        args: &[OsString],
        path_override: Option<&OsStr>,
        sdkroot_override: Option<&OsStr>,
    ) -> ! {
        let mut cmd = Command::new(program);
        cmd.args(pre).args(args);
        if let Some(path) = path_override {
            cmd.env(ENV_PATH, path);
        }
        if let Some(sdk) = sdkroot_override {
            cmd.env(ENV_SDKROOT, sdk);
        }
        let err = cmd.exec();
        eprintln!("whizzler-cc: failed to exec {}: {err}", program.display());
        std::process::exit(127);
    }

    fn exec_driver(self_exe: &Path, argv0: &OsStr, args: &[OsString]) -> ! {
        let Some(driver_exe) = find_driver_exe(self_exe) else {
            eprintln!("whizzler-cc: unable to locate whizzler driver binary");
            std::process::exit(127);
        };
        let err = Command::new(&driver_exe).arg0(argv0).args(args).exec();
        eprintln!("whizzler-cc: failed to exec {}: {err}", driver_exe.display());
        std::process::exit(127);
    }

    fn file_id(path: &Path) -> Option<(u64, u64)> {
        std::fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
    }

    pub(crate) fn seek_real_tool_in(
        name: &str,
        path_var: Option<&OsStr>,
        native_wrappers: Option<&OsStr>,
        self_exe: &Path,
        driver_exe: Option<&Path>,
    ) -> Option<PathBuf> {
        let path_var = path_var?;
        let mut self_id: Option<Option<(u64, u64)>> = None;
        let mut driver_id: Option<Option<(u64, u64)>> = None;
        for dir in std::env::split_paths(path_var) {
            if dir.as_os_str().is_empty() || is_shim_den_with(&dir, native_wrappers) {
                continue;
            }
            let candidate = dir.join(name);
            let Ok(m) = std::fs::metadata(&candidate) else { continue };
            if !m.is_file() || (m.permissions().mode() & 0o111 == 0) {
                continue;
            }
            let cand_id = (m.dev(), m.ino());
            if *self_id.get_or_insert_with(|| file_id(self_exe)) == Some(cand_id) {
                continue;
            }
            if let Some(drv) = driver_exe
                && *driver_id.get_or_insert_with(|| file_id(drv)) == Some(cand_id)
            {
                continue;
            }
            return Some(candidate);
        }
        None
    }
}

#[cfg(test)]
mod common_tests {
    use std::ffi::{OsStr, OsString};

    use super::{
        normalize_driver_leaf, should_bypass_cache_for, should_bypass_cache_for_driver, should_bypass_msvc_cache,
    };

    fn os(words: &[&str]) -> Vec<OsString> {
        words.iter().map(OsString::from).collect()
    }

    #[test]
    fn msvc_driver_normalization_and_bypass_rules() {
        assert_eq!(normalize_driver_leaf(OsStr::new("CL.EXE")), "cl");
        assert_eq!(normalize_driver_leaf(OsStr::new("clang-cl.exe")), "clang-cl");
        assert_eq!(normalize_driver_leaf(OsStr::new("/shadow/clang-cl.exe")), "clang-cl");
        #[cfg(windows)]
        assert_eq!(normalize_driver_leaf(OsStr::new(r"C:\shadow\CLANG-CL.EXE")), "clang-cl");
        assert_eq!(normalize_driver_leaf(OsStr::new("whizzler-cc-id.exe")), "whizzler-cc-id");

        assert!(!should_bypass_msvc_cache(&os(&["/c", "/O2", "/Z7", "src/a.c", "/Foout/a.obj"])));
        assert!(!should_bypass_msvc_cache(&os(&["-c", "-MD", "-Z7", "src/a.c", "-Foout/a.obj"])));
        assert!(!should_bypass_msvc_cache(&os(&["@flags.rsp"])));
        assert!(should_bypass_msvc_cache(&os(&["@flags.rsp", "/Zi"])));
        assert!(should_bypass_msvc_cache(&os(&[])));
        assert!(should_bypass_msvc_cache(&os(&["/O2", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "/Zi", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "/ZI", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "/Fdvc140.pdb", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "/Ycstdafx.h", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "/P", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "conftest.c", "/Foconftest.obj"])));
        assert!(!should_bypass_cache_for_driver("cl", &os(&["/c", "/Z7", "a.c"]), false));
        assert!(should_bypass_cache_for_driver("cl", &os(&["/c", "/Zi", "a.c"]), false));
        assert!(!should_bypass_cache_for(&os(&["-c", "a.c", "-o", "a.o"]), false));
    }
}

#[cfg(all(test, not(unix)))]
mod non_unix_tests {
    use std::ffi::OsStr;

    use super::{non_unix::seek_real_tool_in, path_past_shim_dens_in};

    #[test]
    fn windows_seek_real_tool_skips_aliases_self_and_driver() {
        let base = std::env::temp_dir().join(format!("wz-cc-win-seek-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let (alias_dir, wrap_dir, self_dir, link_dir, drv_dir, real_dir) = (
            base.join("cc-alias-deadbeef"),
            base.join("custom-wrap"),
            base.join("self-bin"),
            base.join("hardlink-bin"),
            base.join("drv-bin"),
            base.join("real-bin"),
        );
        for d in [&alias_dir, &wrap_dir, &self_dir, &link_dir, &drv_dir, &real_dir] {
            std::fs::create_dir_all(d).unwrap();
        }
        for d in [&alias_dir, &wrap_dir, &self_dir, &drv_dir, &real_dir] {
            std::fs::write(d.join("cl.exe"), b"stub").unwrap();
        }
        std::fs::hard_link(self_dir.join("cl.exe"), link_dir.join("cl.exe")).unwrap();
        let path_var =
            std::env::join_paths([&alias_dir, &wrap_dir, &self_dir, &link_dir, &drv_dir, &real_dir]).unwrap();
        let found = seek_real_tool_in(
            "cl",
            Some(&path_var),
            Some(OsStr::new(".EXE;.CMD")),
            Some(wrap_dir.as_os_str()),
            &self_dir.join("cl.exe"),
            Some(&drv_dir.join("cl.exe")),
        );
        assert_eq!(found, Some(real_dir.join("cl.exe")));
        let stripped = path_past_shim_dens_in(Some(&path_var), Some(wrap_dir.as_os_str())).unwrap();
        let kept: Vec<_> = std::env::split_paths(&stripped).collect();
        assert_eq!(kept, vec![self_dir, link_dir, drv_dir, real_dir]);
        let _ = std::fs::remove_dir_all(&base);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::ffi::OsString;
    use std::os::unix::fs::PermissionsExt as _;
    use std::path::Path;

    use crate::apple_shim::{
        AppleShimEnv, is_apple_cc_shim, maybe_bypass_apple_cc_shim, should_skip_probe_dsymutil,
    };
    use crate::{path_past_shim_dens_in, should_bypass_cache_for, unix::seek_real_tool_in};

    fn os(words: &[&str]) -> Vec<OsString> {
        words.iter().map(OsString::from).collect()
    }

    fn mk_exec(path: &Path) {
        std::fs::write(path, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn bypass_cache_basic_and_ccache_modes() {
        let b = |w: &[&str], cc: bool| should_bypass_cache_for(&os(w), cc);
        assert!(!b(&["-c", "-O2", "foo.c", "-o", "foo.o"], false));
        assert!(b(&["foo.c", "-o", "foo"], false));
        assert!(b(&["--version"], false));
        assert!(b(&["-c", "-E", "foo.c"], false));
        assert!(b(&["-c", "foo.c", "-o", "/dev/null"], false));
        assert!(b(&["-c", "-"], false));
        assert!(b(&["-c", "-MMD", "foo.c", "-o", "foo.o"], false));
        assert!(!b(&["-c", "-MMD", "foo.c", "-o", "foo.o"], true));
        assert!(b(&["-c", "-flto=thin", "foo.c", "-o", "foo.o"], false));
        assert!(!b(&["-c", "-flto=thin", "foo.c", "-o", "foo.o"], true));
        assert!(b(&["-c", "probe.c", "-o", "probe.o"], false));
        assert!(!b(&["-c", "probe.c", "-o", "probe.o"], true));
    }

    #[test]
    fn bypass_cache_wa_flags() {
        let b = |w: &[&str], cc: bool| should_bypass_cache_for(&os(w), cc);
        assert!(!b(&["-c", "-Wa,--noexecstack", "foo.c", "-o", "foo.o"], false));
        assert!(!b(&["-c", "-Wa,--debug-prefix-map=/src=/dst", "foo.c", "-o", "foo.o"], false));
        assert!(!b(&["-c", "-Wa,--debug-prefix-map=/src=", "foo.c", "-o", "foo.o"], false));
        assert!(b(&["-c", "-Wa,--fatal-warnings", "foo.c", "-o", "foo.o"], false));
        assert!(b(&["-c", "-Wa,--debug-prefix-map==/dst", "foo.c", "-o", "foo.o"], false));
        assert!(b(&["-c", "-Wa,--debug-prefix-map=/src=/dst,--noexecstack", "foo.c", "-o", "foo.o"], false));
        assert!(b(&["-c", "-Wa,--debug-prefix-map=/src", "foo.c", "-o", "foo.o"], false));
        assert!(!b(&["-c", "-Wa,--fatal-warnings", "foo.c", "-o", "foo.o"], true));
    }

    #[test]
    fn bypass_cache_probe_names_including_mkltmp() {
        for probe in [
            "conftest.c", "_mkltmp1234.c", "testCCompiler.c", "testCXXCompiler.cxx",
            "CMakeFiles/CMakeTmp/src.c", "CMakeFiles/CMakeScratch/try_compile/src.c",
        ] {
            assert!(should_bypass_cache_for(&os(&["-c", probe, "-o", "out.o"]), false), "{probe}");
            assert!(should_bypass_cache_for(&os(&["-c", probe, "-o", "out.o"]), true), "{probe}");
        }
        for out in ["a.out", "conftest", "conftest.o", "_mkltmp9a8b", "testCCompiler.o", "testCXXCompiler.o"] {
            assert!(should_bypass_cache_for(&os(&["-c", "real.c", "-o", out]), false), "-o {out}");
            assert!(should_bypass_cache_for(&os(&["-c", "real.c", &format!("-o{out}")]), false), "-o{out}");
        }
    }

    #[test]
    fn apple_cc_shim_detection_includes_gcc_and_gxx() {
        for (drv, real) in [
            ("cc", "/usr/bin/cc"), ("clang", "/usr/bin/clang"), ("gcc", "/usr/bin/gcc"),
            ("c++", "/usr/bin/c++"), ("clang++", "/usr/bin/clang++"), ("g++", "/usr/bin/g++"),
        ] {
            assert!(is_apple_cc_shim(drv, Path::new(real)), "{drv} -> {real}");
        }
        assert!(!is_apple_cc_shim("cc", Path::new("/opt/homebrew/bin/gcc")));
        assert!(!is_apple_cc_shim("gcc", Path::new("/usr/bin/g++")));
        assert!(!is_apple_cc_shim("g++", Path::new("/usr/bin/gcc")));
        assert!(!is_apple_cc_shim("cc", Path::new("/usr/bin/c++")));
    }

    #[test]
    fn apple_shim_bypass_guards() {
        let base = std::env::temp_dir().join(format!("wz-cc-shim-{}", std::process::id()));
        let (dev, bin, sdk) = (base.join("Developer"), base.join("Developer/usr/bin"), base.join("Developer/MacOSX.sdk"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&sdk).unwrap();
        std::fs::write(sdk.join("SDKSettings.json"), "{}").unwrap();
        mk_exec(&bin.join("clang"));
        mk_exec(&bin.join("clang++"));
        let link = base.join("xcode_select_link");
        std::os::unix::fs::symlink(&dev, &link).unwrap();
        let no_local_inc = base.join("missing_usr_local_include");
        let clang = bin.join("clang");

        let mk_env = || AppleShimEnv {
            developer_dir: None, toolchains: None, cc_devdir: None, sdkroot: None,
            macos_linker: Some(clang.clone().into_os_string()),
            cc_sdk: Some(sdk.clone().into_os_string()),
        };
        let try_shim = |d, r, a: &[&str], e: &AppleShimEnv| {
            maybe_bypass_apple_cc_shim(d, Path::new(r), &os(a), e, &no_local_inc, Some(&link))
        };

        let (cand, sdk_ovr) = try_shim("gcc", "/usr/bin/gcc", &["-g", "-o", "conftest", "conftest.c"], &mk_env()).unwrap();
        assert_eq!((cand, sdk_ovr), (clang.clone(), Some(sdk.clone().into_os_string())));
        let (cand, sdk_ovr) = try_shim("g++", "/usr/bin/g++", &["-isysroot", "/fake", "conftest.cpp"], &mk_env()).unwrap();
        assert_eq!((cand, sdk_ovr), (bin.join("clang++"), None));
        assert!(try_shim("cc", "/usr/bin/cc", &["@args.rsp", "conftest.c"], &mk_env()).is_none());
        assert!(try_shim("cc", "/usr/bin/cc", &["--sysroot=/foo", "conftest.c"], &mk_env()).is_none());
        let mut env_dev = mk_env();
        env_dev.developer_dir = Some(OsString::from("/custom/dev"));
        assert!(try_shim("cc", "/usr/bin/cc", &["conftest.c"], &env_dev).is_none());
        let mut env_bad_sdk = mk_env();
        env_bad_sdk.sdkroot = Some(OsString::from("macosx"));
        assert!(try_shim("cc", "/usr/bin/cc", &["conftest.c"], &env_bad_sdk).is_none());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn skip_probe_dsymutil_rules() {
        let skip = |w: &[&str]| should_skip_probe_dsymutil(&os(w));
        assert!(skip(&["-g", "-O2", "-o", "conftest", "conftest.c"]));
        assert!(skip(&["-gdwarf-4", "-o", "_mkltmp42", "_mkltmp42.c"]));
        assert!(skip(&["-ggdb3", "-o", "a.out", "main.cpp"]));
        assert!(skip(&["-gline-tables-only", "CMakeFiles/CMakeTmp/src.c"]));
        assert!(skip(&["-g0", "-g2", "-o", "testCCompiler_bin", "foo.c"]));
        assert!(skip(&["-gfull", "testCXXCompiler.cxx"]));
        assert!(skip(&["-gstrict-dwarf", "-o", "conftest.bin", "probe.m"]));
        assert!(!skip(&["-g", "-g0", "-o", "conftest", "conftest.c"]));
        assert!(!skip(&["-ggdb", "-ggdb0", "-o", "conftest", "conftest.c"]));
        assert!(!skip(&["-O2", "-o", "conftest", "conftest.c"]));
        assert!(!skip(&["-g", "-o", "myapp", "main.c"]));
        assert!(!skip(&["-g", "-o", "conftest", "conftest.o"]));
        for flag in [
            "-c", "-S", "-E", "-M", "-MM", "-v", "-###", "--version",
            "-fsyntax-only", "-save-temps", "-save-temps=obj", "-flto", "-flto=thin", "-Xclang",
        ] {
            assert!(!skip(&["-g", flag, "-o", "conftest", "conftest.c"]), "disallowed {flag}");
        }
    }

    #[test]
    fn seek_real_tool_skips_aliases_self_and_driver() {
        let base = std::env::temp_dir().join(format!("wz-cc-seek-{}", std::process::id()));
        let (alias_dir, wrap_dir, self_dir, drv_dir, real_dir) = (
            base.join("cc-alias-deadbeef"), base.join("custom-wrap"),
            base.join("self-bin"), base.join("drv-bin"), base.join("real-bin"),
        );
        let _ = std::fs::remove_dir_all(&base);
        for d in [&alias_dir, &wrap_dir, &self_dir, &drv_dir, &real_dir] {
            std::fs::create_dir_all(d).unwrap();
            mk_exec(&d.join("cc"));
        }
        let path_var = std::env::join_paths([&alias_dir, &wrap_dir, &self_dir, &drv_dir, &real_dir]).unwrap();
        let found = seek_real_tool_in(
            "cc",
            Some(&path_var),
            Some(wrap_dir.as_os_str()),
            &self_dir.join("cc"),
            Some(&drv_dir.join("cc")),
        );
        assert_eq!(found, Some(real_dir.join("cc")));
        let stripped = path_past_shim_dens_in(Some(&path_var), Some(wrap_dir.as_os_str())).unwrap();
        let kept: Vec<_> = std::env::split_paths(&stripped).collect();
        assert_eq!(kept, vec![self_dir, drv_dir, real_dir]);
        let _ = std::fs::remove_dir_all(&base);
    }
}
