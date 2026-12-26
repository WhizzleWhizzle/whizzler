//! macOS Apple `xcrun` shim bypass and throwaway probe `dsymutil` skip.

use std::ffi::{OsStr, OsString};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};

use crate::unix::{has_cmake_probe_dir, is_probe_output_leaf, takes_next_arg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SysrootArgKind {
    None,
    Isysroot,
    UnsafeToBypass,
}

pub(crate) fn scan_sysroot_args(args: &[OsString]) -> SysrootArgKind {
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

fn apple_cc_shim_kind(driver: &str, real: &Path) -> (bool, bool) {
    let is_c = matches!(driver, "cc" | "clang" | "gcc")
        && matches!(real.to_str(), Some("/usr/bin/cc" | "/usr/bin/clang" | "/usr/bin/gcc"));
    let is_cxx = matches!(driver, "c++" | "clang++" | "g++")
        && matches!(real.to_str(), Some("/usr/bin/c++" | "/usr/bin/clang++" | "/usr/bin/g++"));
    (is_c, is_cxx)
}

pub(crate) fn is_apple_cc_shim(driver: &str, real: &Path) -> bool {
    let (is_c, is_cxx) = apple_cc_shim_kind(driver, real);
    is_c || is_cxx
}

fn is_executable_file(path: &Path) -> bool {
    path.is_absolute()
        && std::fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
}

fn is_valid_macos_sdk_dir(path: &Path) -> bool {
    path.is_absolute()
        && path.is_dir()
        && (path.join("SDKSettings.json").is_file() || path.join("SDKSettings.plist").is_file())
}

fn linker_matches_xcode_select(linker: &Path, xcode_select_link: Option<&Path>) -> bool {
    let Some(link_path) = xcode_select_link else { return true };
    match std::fs::read_link(link_path) {
        Ok(target) => linker.starts_with(&target),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            linker.starts_with("/Applications/Xcode.app/Contents/Developer/")
                || linker.starts_with("/Library/Developer/CommandLineTools/")
        }
        Err(_) => false,
    }
}

pub(crate) struct AppleShimEnv {
    pub(crate) developer_dir: Option<OsString>,
    pub(crate) toolchains: Option<OsString>,
    pub(crate) cc_devdir: Option<OsString>,
    pub(crate) sdkroot: Option<OsString>,
    pub(crate) macos_linker: Option<OsString>,
    pub(crate) cc_sdk: Option<OsString>,
}

#[cfg(target_os = "macos")]
impl AppleShimEnv {
    pub(crate) fn from_process() -> Self {
        let present = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
        Self {
            developer_dir: present("DEVELOPER_DIR"),
            toolchains: present("TOOLCHAINS"),
            cc_devdir: present("__WHIZZLER_CC_DEVDIR"),
            sdkroot: present("SDKROOT"),
            macos_linker: present("__WHIZZLER_MACOS_LINKER"),
            cc_sdk: present("__WHIZZLER_CC_SDK"),
        }
    }
}

pub(crate) fn maybe_bypass_apple_cc_shim(
    driver: &str,
    real: &Path,
    args: &[OsString],
    env: &AppleShimEnv,
    usr_local_include: &Path,
    xcode_select_link: Option<&Path>,
) -> Option<(PathBuf, Option<OsString>)> {
    let (is_c_shim, is_cxx_shim) = apple_cc_shim_kind(driver, real);
    if (!is_c_shim && !is_cxx_shim)
        || env.developer_dir.is_some()
        || env.toolchains.is_some()
        || env.cc_devdir.is_some()
    {
        return None;
    }
    let arg_kind = scan_sysroot_args(args);
    if arg_kind == SysrootArgKind::UnsafeToBypass {
        return None;
    }
    let has_valid_sdkroot = match env.sdkroot.as_deref() {
        Some(sdk) if is_valid_macos_sdk_dir(Path::new(sdk)) => true,
        Some(_) => return None,
        None => false,
    };
    let linker = PathBuf::from(env.macos_linker.as_deref()?);
    if !linker_matches_xcode_select(&linker, xcode_select_link) {
        return None;
    }
    let candidate = if is_cxx_shim { linker.parent()?.join("clang++") } else { linker };
    if !is_executable_file(&candidate) {
        return None;
    }
    let sdkroot_override = if !has_valid_sdkroot && arg_kind != SysrootArgKind::Isysroot {
        if usr_local_include.exists() {
            return None;
        }
        let sdk = env.cc_sdk.as_deref()?;
        if !is_valid_macos_sdk_dir(Path::new(sdk)) {
            return None;
        }
        Some(sdk.to_os_string())
    } else {
        None
    };
    Some((candidate, sdkroot_override))
}

fn is_dsym_probe_input(path: &Path) -> bool {
    has_cmake_probe_dir(path)
        || path.file_name().and_then(OsStr::to_str).is_some_and(|name| {
            name.starts_with("conftest.")
                || name.starts_with("_mkltmp")
                || name.starts_with("testCCompiler.")
                || name.starts_with("testCXXCompiler.")
        })
}

pub(crate) fn should_skip_probe_dsymutil(args: &[OsString]) -> bool {
    let (mut has_source, mut has_probe_input, mut last_out_is_probe, mut debug_active) =
        (false, false, false, false);
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if let Some(word) = arg.to_str() {
            if matches!(
                word,
                "-c" | "-S" | "-E" | "-M" | "-MM" | "-v" | "-###" | "--version"
                    | "-fsyntax-only" | "-flto" | "-Xclang" | "--"
            ) || word.starts_with("-save-temps")
                || word.starts_with("-flto=")
            {
                return false;
            }
            if let Some(out) = word.strip_prefix("-o") {
                if !out.is_empty() {
                    last_out_is_probe =
                        Path::new(out).file_name().and_then(OsStr::to_str).is_some_and(is_probe_output_leaf);
                    i += 1;
                    continue;
                }
                let Some(next) = args.get(i + 1) else { return false };
                last_out_is_probe =
                    Path::new(next).file_name().and_then(OsStr::to_str).is_some_and(is_probe_output_leaf);
                i += 2;
                continue;
            }
            if takes_next_arg(word) {
                if i + 1 >= args.len() {
                    return false;
                }
                i += 2;
                continue;
            }
            if word == "-g0" || word == "-ggdb0" {
                debug_active = false;
                i += 1;
                continue;
            }
            if matches!(
                word,
                "-g" | "-g1" | "-g2" | "-g3" | "-gfull" | "-gstrict-dwarf" | "-gline-tables-only"
            ) || word.starts_with("-gdwarf")
                || (word.starts_with("-ggdb") && word != "-ggdb0")
            {
                debug_active = true;
                i += 1;
                continue;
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
        if matches!(
            path.extension().and_then(OsStr::to_str),
            Some("c" | "cc" | "cpp" | "cxx" | "C" | "m" | "mm")
        ) {
            has_source = true;
        }
        if is_dsym_probe_input(path) {
            has_probe_input = true;
        }
        i += 1;
    }
    has_source && (last_out_is_probe || has_probe_input) && debug_active
}
