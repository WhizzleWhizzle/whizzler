//! MSVC `cl.exe` and `clang-cl` argument scanning, `@response.rsp` unfolding,
//! `/showIncludes` header discovery, and Windows-ready built-in object caching.

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::SystemTime;

use whizzler_depot::{
    digest_file, hash_of_bytes, Depot, FoundUnit, HexKey, InodeStamp, PutReceipt, UnitOutput, UnitRecord, WriteOutcome,
};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::keys::variant_key;
use crate::nativecc::argscan::{f_flag_allowed, CcLang, CcLine, LineRoot, RungFlavor, WALLCLOCK_MACRO_NAMES};
use crate::nativecc::hdr_memo::{
    decode_probe, encode_probe, hdr_memo_path, read_hdr_memo_at, regular_quiesced_stamp, write_hdr_memo_cached,
    HeaderInodeStamp, HeaderMemo, HDR_MEMO_DIR, HDR_MEMO_MIN_BYTES,
};
use crate::nativecc::headers::{collapsed_shadow_marks, HeaderSeen, LadderDir, SearchLadder, ShadowFacts};
use crate::nativecc::keying::{forge_keys, CcKeys, KeyFacts, PathMasks, ShelfKind, MASK_MARK};
use crate::nativecc::screen::{include_probes, keyed_env_rows, opaque_env_hit, text_taint, IncludeProbe};
use crate::nativecc::toolid::{drain_pipes, sight_tool_print};
use crate::seams::RunCode;

/// Record value: the path must not exist.
const ABSENT: &str = "-";
/// Record value: the path must exist (a `__has_include` answer).
const PRESENT: &str = "+";
/// Entries checked per key before giving up.
const SCAN_LIMIT_COUNT: usize = 16;
/// More input records than this and the result is not stored.
const RECORD_LIMIT_COUNT: usize = 100_000;
/// The output's name inside an entry.
const OBJECT_LEAF: &str = "object";
/// Maximum `@response.rsp` recursion depth.
const RSP_MAX_DEPTH: usize = 8;
/// Maximum byte length of a single `@response.rsp` file (4 MiB).
const RSP_MAX_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum total unfolded argument count.
const RSP_MAX_ARGS: usize = 16_384;

/// Localized Visual Studio `cl.exe` / `clang-cl` `/showIncludes` line prefixes.
const SHOW_INCLUDES_PREFIXES: &[&str] = &[
    "Note: including file:",
    "Hinweis: Einlesen der Datei:",
    "Remarque\u{a0}: inclusion du fichier\u{a0}:",
    "Remarque : inclusion du fichier :",
    "Nota: file incluso:",
    "Nota: file incluso  ",
    "メモ: インクルード ファイル:",
    "참고: 포함 파일:",
    "Uwaga: w tym pliku:",
    "Observação: incluindo arquivo:",
    "Примечание: включение файла:",
    "Nota: inclusión del archivo:",
    "Poznámka: Včetně souboru:",
    "Not: eklenen dosya:",
    "注意: 包含文件:",
    "注意: 包含檔案:",
];

/// MSVC environment variables that alter include search paths, diagnostics, or toolchain selection.
const MSVC_KEYED_ENV: &[&str] = &[
    "INCLUDE",
    "EXTERNAL_INCLUDE",
    "VSLANG",
    "VCToolsInstallDir",
    "WindowsSdkDir",
    "WindowsSDKVersion",
    "VSCMD_ARG_TGT_ARCH",
    "VSCMD_ARG_HOST_ARCH",
];

/// One compiler invocation to serve through the built-in cache.
pub struct CcCall {
    pub driver: String,
    pub real: PathBuf,
    pub args: Vec<OsString>,
    pub env: ConductorEnv,
    pub cwd: PathBuf,
    pub stderr_tty: bool,
}

/// Time spent finding the compiler's identity (for the timing log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdentitySpend {
    pub spent_us: u64,
    pub recalled: bool,
}

/// Outcome of one call through the built-in cache.
#[derive(Debug)]
pub enum CcOutcome {
    Hit {
        file: String,
        kind: ShelfKind,
        start_us: u64,
        end_us: u64,
        identity: IdentitySpend,
    },
    Compiled {
        file: String,
        code: RunCode,
        stored: Result<ShelfKind, String>,
        start_us: u64,
        end_us: u64,
        identity: IdentitySpend,
    },
    Passthrough(String),
}

/// Where a cached call writes the compiler's stdout and stderr.
pub struct CcStreams<'a> {
    pub out: &'a mut dyn Write,
    pub err: &'a mut dyn Write,
}

/// Normalizes an argv[0] compiler leaf across Unix and Windows (stripping `.exe`
/// case-insensitively and lowercasing known compiler aliases).
pub fn normalize_driver_leaf(argv0: &OsStr) -> String {
    let raw = Path::new(argv0)
        .file_name()
        .map(|l| l.to_string_lossy().into_owned())
        .unwrap_or_else(|| "cc".into());
    let lower = raw.to_ascii_lowercase();
    let stripped = lower.strip_suffix(".exe").unwrap_or(&lower);
    if cfg!(windows)
        || crate::routing::CC_ALIAS_LEAVES.contains(&stripped)
        || stripped == crate::routing::IDENTITY_PROBE_ALIAS
    {
        stripped.to_string()
    } else {
        raw
    }
}

/// True when `driver` names MSVC `cl` or `clang-cl` (case-insensitive, with or without `.exe`).
pub fn is_msvc_driver(driver: &str) -> bool {
    let lower = driver.to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    matches!(stem, "cl" | "clang-cl")
}

/// True when `driver` names `clang-cl` (case-insensitive, with or without `.exe`).
pub fn is_clang_cl_driver(driver: &str) -> bool {
    let lower = driver.to_ascii_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    stem == "clang-cl"
}

/// Strips Windows `\\?\` verbatim drive prefix when the plain path stays safely below `MAX_PATH`.
pub fn strip_short_verbatim(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(s) = path.to_str()
            && let Some(rest) = s.strip_prefix(r"\\?\")
        {
            let bytes = rest.as_bytes();
            if bytes.len() >= 3
                && bytes.len() < 248
                && bytes[0].is_ascii_alphabetic()
                && bytes[1] == b':'
                && bytes[2] == b'\\'
            {
                return PathBuf::from(rest);
            }
        }
    }
    path
}

fn path_dedup_key(path: &str) -> String {
    if cfg!(windows) {
        path.replace('/', "\\").to_ascii_lowercase()
    } else {
        path.to_string()
    }
}

fn is_probe_leaf(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "conftest"
        || lower.starts_with("conftest.")
        || lower.starts_with("_mkltmp")
        || lower.starts_with("testccompiler")
        || lower.starts_with("testcxxcompiler")
        || lower.starts_with("compileridc")
        || lower.starts_with("compileridcxx")
        || matches!(
            lower.as_str(),
            "probe.c" | "probe.cc" | "probe.cpp" | "probe.cxx" | "flag_check.c"
        )
}

fn has_cmake_probe_dir(path: &Path) -> bool {
    path.components().any(|c| {
        matches!(
            c,
            std::path::Component::Normal(n)
                if n.to_str().is_some_and(|s| s.eq_ignore_ascii_case("CMakeTmp") || s.eq_ignore_ascii_case("CMakeScratch"))
        )
    })
}

fn is_msvc_probe_path(raw: &str) -> bool {
    let path = Path::new(raw);
    has_cmake_probe_dir(path)
        || path.file_name().and_then(OsStr::to_str).is_some_and(is_probe_leaf)
}

fn has_c_or_cxx_ext(word: &str) -> bool {
    Path::new(word)
        .extension()
        .and_then(OsStr::to_str)
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "c" | "cc" | "cpp" | "cxx" | "c++" | "cp"))
}

/// On non-Windows hosts (e.g. unit/integration tests on Unix), distinguishes an absolute
/// Unix source path like `/tmp/wz/src/a.c` from an MSVC `/flag`.
fn is_unix_source_path(word: &str) -> bool {
    !cfg!(windows) && word.starts_with('/') && word[1..].contains('/') && has_c_or_cxx_ext(word)
}

fn strip_flag_prefix(word: &str) -> Option<&str> {
    if let Some(rest) = word.strip_prefix('-') {
        Some(rest)
    } else if let Some(rest) = word.strip_prefix('/') {
        if is_unix_source_path(word) { None } else { Some(rest) }
    } else {
        None
    }
}

/// Fast in-memory bypass check for MSVC `cl.exe` / `clang-cl` invocations before depot setup.
/// Never bypasses solely for missing `/c` when an `@response.rsp` argument is present,
/// because `/c` may live inside the response file.
pub fn should_bypass_msvc_cache(args: &[OsString]) -> bool {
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
        if let Some(flag) = strip_flag_prefix(word) {
            if flag == "c" {
                saw_compile = true;
                i += 1;
                continue;
            }
            if matches!(
                flag,
                "P" | "E"
                    | "EP"
                    | "?"
                    | "help"
                    | "-help"
                    | "-version"
                    | "version"
                    | "link"
                    | "Zi"
                    | "ZI"
                    | "Gm"
                    | "Zs"
                    | "Zg"
                    | "translateInclude"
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
                    if is_msvc_probe_path(out) {
                        return true;
                    }
                    i += 1;
                    continue;
                }
                if args.get(i + 1).and_then(|v| v.to_str()).is_some_and(is_msvc_probe_path) {
                    return true;
                }
                i += 2;
                continue;
            }
            if word == "-o" {
                if args.get(i + 1).and_then(|v| v.to_str()).is_some_and(is_msvc_probe_path) {
                    return true;
                }
                i += 2;
                continue;
            }
            if let Some(out) = word.strip_prefix("-o")
                && !out.is_empty()
            {
                if is_msvc_probe_path(out) {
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
        if is_msvc_probe_path(word) {
            return true;
        }
        i += 1;
    }
    !saw_compile && !saw_rsp
}

/// Decodes an MSVC `@response.rsp` payload supporting UTF-16LE (BOM), UTF-16BE (BOM),
/// UTF-8 (with or without BOM). Non-UTF-8 / unknown encodings fail closed.
pub fn decode_response_file(bytes: &[u8]) -> Result<String, String> {
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        if !rest.len().is_multiple_of(2) {
            return Err("odd byte count in UTF-16LE response file".into());
        }
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        return String::from_utf16(&units).map_err(|_| "invalid UTF-16LE in response file".into());
    }
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        if !rest.len().is_multiple_of(2) {
            return Err("odd byte count in UTF-16BE response file".into());
        }
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes(*c))
            .collect();
        return String::from_utf16(&units).map_err(|_| "invalid UTF-16BE in response file".into());
    }
    let utf8 = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    std::str::from_utf8(utf8)
        .map(str::to_string)
        .map_err(|_| "response file is not valid UTF-8 or UTF-16".into())
}

/// Tokenizes an MSVC response file following Windows `CommandLineToArgvW` backslash/quote rules.
/// Fails closed on unterminated quotes.
pub fn tokenize_msvc_rsp(text: &str) -> Result<Vec<String>, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        while i < chars.len() && matches!(chars[i], ' ' | '\t' | '\r' | '\n') {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let mut token = String::new();
        let mut in_quotes = false;
        while i < chars.len() {
            let c = chars[i];
            if !in_quotes && matches!(c, ' ' | '\t' | '\r' | '\n') {
                break;
            }
            if c == '\\' {
                let mut slashes = 0usize;
                while i < chars.len() && chars[i] == '\\' {
                    slashes += 1;
                    i += 1;
                }
                if i < chars.len() && chars[i] == '"' {
                    for _ in 0..(slashes / 2) {
                        token.push('\\');
                    }
                    if !slashes.is_multiple_of(2) {
                        token.push('"');
                    } else {
                        in_quotes = !in_quotes;
                    }
                    i += 1;
                } else {
                    for _ in 0..slashes {
                        token.push('\\');
                    }
                }
            } else if c == '"' {
                in_quotes = !in_quotes;
                i += 1;
            } else {
                token.push(c);
                i += 1;
            }
        }
        if in_quotes {
            return Err("unterminated quote in response file".into());
        }
        out.push(token);
    }
    Ok(out)
}

/// Unfolds all `@response.rsp` arguments recursively (resolving relative paths against `cwd`).
pub fn unfold_response_files(args: &[OsString], cwd: &Path) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(args.len());
    let mut initial = Vec::with_capacity(args.len());
    for arg in args {
        let s = arg.to_str().ok_or("a compiler argument is not UTF-8")?;
        initial.push(s.to_string());
    }
    unfold_words(&initial, cwd, 0, &mut out)?;
    Ok(out)
}

fn unfold_words(words: &[String], cwd: &Path, depth: usize, out: &mut Vec<String>) -> Result<(), String> {
    for word in words {
        if let Some(rsp_raw) = word.strip_prefix('@') {
            if rsp_raw.is_empty() {
                return Err("empty @response file argument".into());
            }
            if depth >= RSP_MAX_DEPTH {
                return Err("response file nesting exceeds limit".into());
            }
            let rsp_path = if Path::new(rsp_raw).is_absolute() {
                PathBuf::from(rsp_raw)
            } else {
                cwd.join(rsp_raw)
            };
            let meta = std::fs::metadata(&rsp_path)
                .map_err(|e| format!("cannot stat response file {rsp_raw}: {e}"))?;
            if !meta.is_file() || meta.len() > RSP_MAX_BYTES {
                return Err(format!("response file {rsp_raw} is not a bounded regular file"));
            }
            let bytes = std::fs::read(&rsp_path)
                .map_err(|e| format!("cannot read response file {rsp_raw}: {e}"))?;
            let decoded = decode_response_file(&bytes)?;
            let nested = tokenize_msvc_rsp(&decoded)?;
            unfold_words(&nested, cwd, depth + 1, out)?;
        } else {
            if out.len() >= RSP_MAX_ARGS {
                return Err("unfolded argument count exceeds limit".into());
            }
            out.push(word.clone());
        }
    }
    Ok(())
}

/// A parsed, cache-eligible MSVC `cl.exe` or `clang-cl` compile invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MsvcLine {
    pub cc: CcLine,
    pub user_requested_show_includes: bool,
    pub ignore_std_include: bool,
    pub is_clang_cl: bool,
    pub external_roots: Vec<String>,
}

fn is_safe_value_token(val: &str) -> bool {
    !val.is_empty() && val.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'+' | b'.' | b',' | b':'))
}

fn is_allowed_msvc_standalone_flag(flag: &str) -> bool {
    if matches!(
        flag,
        "nologo" | "utf-8" | "Od" | "O1" | "O2" | "Ox" | "Os" | "Ot" | "Oy" | "Oy-"
            | "Oi" | "Oi-" | "Ob0" | "Ob1" | "Ob2" | "Ob3" | "Og" | "Og-" | "Op" | "Op-"
            | "MT" | "MTd" | "MD" | "MDd" | "LD" | "LDd" | "Gd" | "Gr" | "Gv" | "Gz"
            | "W0" | "W1" | "W2" | "W3" | "W4" | "Wall" | "WX" | "WX-" | "WL" | "w"
            | "GR" | "GR-" | "Gy" | "Gy-" | "Gw" | "Gw-" | "GF" | "GF-" | "GS" | "GS-"
            | "GL" | "GL-" | "Gm-" | "FS" | "FC" | "Brepro" | "bigobj" | "permissive" | "permissive-"
            | "J" | "JMC" | "JMC-" | "GT" | "GA" | "Ge" | "Gs" | "Gh" | "GH"
            | "Za" | "Ze" | "Zl" | "Zo" | "Zo-" | "sdl" | "sdl-"
            | "vmb" | "vmg" | "vmm" | "vms" | "vmv" | "volatile:iso" | "volatile:ms"
            | "await" | "await:strict" | "openmp" | "openmp-" | "openmp:llvm" | "openmp:experimental"
            | "Qspectre" | "Qspectre-load" | "Qspectre-load-cf" | "Qpar" | "QIfist"
            | "Qfast_transcendentals" | "QIntel-jcc-erratum" | "Qvec-report:1" | "Qvec-report:2"
            | "validate-charset" | "validate-charset-" | "kernel" | "kernel-"
            | "external:anglebrackets" | "external:templates-"
            | "external:W0" | "external:W1" | "external:W2" | "external:W3" | "external:W4"
            | "Zp" | "Zp1" | "Zp2" | "Zp4" | "Zp8" | "Zp16"
            | "RTC1" | "RTCc" | "RTCs" | "RTCu" | "RTCsu" | "RTCus"
            | "guard:cf" | "guard:cf-" | "guard:ehcont" | "guard:ehcont-"
            | "diagnostics:classic" | "diagnostics:column" | "diagnostics:caret"
            | "errorReport:none" | "errorReport:prompt" | "errorReport:queue" | "errorReport:send"
            | "hotpatch"
    ) {
        return true;
    }
    if let Some(rest) = flag.strip_prefix("EH") {
        return !rest.is_empty() && rest.bytes().all(|b| matches!(b, b's' | b'a' | b'c' | b'r' | b'-'));
    }
    if let Some(rest) = flag.strip_prefix("std:") {
        return is_safe_value_token(rest);
    }
    if let Some(rest) = flag.strip_prefix("arch:") {
        return is_safe_value_token(rest) && !rest.eq_ignore_ascii_case("native");
    }
    if let Some(rest) = flag.strip_prefix("favor:") {
        return matches!(rest, "blend" | "AMD64" | "INTEL64" | "ATOM");
    }
    if let Some(rest) = flag.strip_prefix("fp:") {
        return matches!(rest, "precise" | "strict" | "fast" | "except" | "except-" | "contract");
    }
    if let Some(rest) = flag.strip_prefix("Zc:") {
        return is_safe_value_token(rest);
    }
    if let Some(rest) = flag
        .strip_prefix("wd")
        .or_else(|| flag.strip_prefix("we"))
        .or_else(|| flag.strip_prefix("wo"))
        .or_else(|| flag.strip_prefix("w1"))
        .or_else(|| flag.strip_prefix("w2"))
        .or_else(|| flag.strip_prefix("w3"))
        .or_else(|| flag.strip_prefix("w4"))
    {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(rest) = flag
        .strip_prefix("Gs")
        .or_else(|| flag.strip_prefix("Zm"))
        .or_else(|| flag.strip_prefix("H"))
    {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(rest) = flag
        .strip_prefix("constexpr:depth")
        .or_else(|| flag.strip_prefix("constexpr:steps"))
        .or_else(|| flag.strip_prefix("constexpr:backtrace"))
    {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(rest) = flag
        .strip_prefix("source-charset:")
        .or_else(|| flag.strip_prefix("execution-charset:"))
    {
        return is_safe_value_token(rest);
    }
    false
}

fn is_allowed_clang_cl_flag(word: &str) -> bool {
    if word == "-Qunused-arguments" || word == "-fcolor-diagnostics" || word == "-fno-color-diagnostics" {
        return true;
    }
    if let Some(target) = word.strip_prefix("--target=") {
        return is_safe_value_token(target);
    }
    if word.starts_with("-W")
        && !word.starts_with("-Wp,")
        && !word.starts_with("-Wl,")
        && !word.starts_with("-Wa,")
    {
        return true;
    }
    if word.starts_with("-f") {
        return f_flag_allowed(word);
    }
    if word.starts_with("-m") {
        if word == "-march=native" || word == "-mtune=native" || word == "-mcpu=native" {
            return false;
        }
        return matches!(
            word,
            "-m32" | "-m64" | "-mfma" | "-mpopcnt" | "-maes" | "-msha" | "-mpclmul" | "-mcrc32"
        ) || word.starts_with("-msse")
            || word.starts_with("-mavx")
            || word.starts_with("-mbmi")
            || word.starts_with("-mno-")
            || word.starts_with("-march=")
            || word.starts_with("-mtune=")
            || word.starts_with("-mcpu=");
    }
    false
}

fn define_sets_wallclock_macro(def: &str) -> bool {
    let name = def.split('=').next().unwrap_or(def);
    WALLCLOCK_MACRO_NAMES.contains(&name)
}

fn resolve_msvc_object_path(fo_arg: Option<&str>, source: &str, cwd: &Path) -> Result<String, String> {
    let stem = Path::new(source)
        .file_stem()
        .and_then(OsStr::to_str)
        .filter(|s| !s.is_empty())
        .ok_or("source file has no valid stem")?;
    let obj = match fo_arg {
        None => format!("{stem}.obj"),
        Some(raw) => {
            if raw.is_empty() {
                return Err("empty /Fo path".into());
            }
            if raw.ends_with('\\') || raw.ends_with('/') {
                format!("{raw}{stem}.obj")
            } else if cwd.join(raw).is_dir() {
                let joined = Path::new(raw).join(format!("{stem}.obj"));
                joined.to_str().ok_or("object path is not UTF-8")?.to_string()
            } else if Path::new(raw).extension().is_none() {
                format!("{raw}.obj")
            } else {
                raw.to_string()
            }
        }
    };
    if let Some(ext) = Path::new(&obj).extension().and_then(OsStr::to_str) {
        let lower = ext.to_ascii_lowercase();
        if matches!(lower.as_str(), "pch" | "gch" | "pdb" | "idb" | "exe" | "dll" | "lib") {
            return Err(format!("non-object output `{obj}` is not cacheable"));
        }
    }
    Ok(obj)
}

/// Parses and validates an MSVC `cl.exe` or `clang-cl` command line (unfolding any `@rsp` files).
/// Fails closed on multi-source, `/Zi`/`/ZI`/`/Fd`, `/Yc`/`/Yu`/`/Fp`, `/P`/`/E`/`/EP`,
/// `/MP`, `/FA*`, `/link`, or any unrecognized flag.
pub fn read_msvc_line(driver: &str, args: &[OsString], cwd: &Path) -> Result<MsvcLine, String> {
    let is_clang_cl = is_clang_cl_driver(driver);
    let words = unfold_response_files(args, cwd)?;
    let mut tokens: Vec<String> = Vec::with_capacity(words.len());
    let mut roots: Vec<LineRoot> = Vec::new();
    let mut external_roots: Vec<String> = Vec::new();
    let mut forced: Vec<String> = Vec::new();
    let mut saw_compile = false;
    let mut user_requested_show_includes = false;
    let mut ignore_std_include = false;
    let mut debug = false;
    let mut fo_arg: Option<String> = None;
    let mut source: Option<String> = None;
    let mut forced_lang: Option<CcLang> = None;
    let mut per_file_lang: Option<CcLang> = None;

    let mut set_source = |path: String, lang: Option<CcLang>| -> Result<(), String> {
        if source.is_some() {
            return Err("multiple source files".into());
        }
        if is_msvc_probe_path(&path) {
            return Err(format!("throwaway probe source `{path}`"));
        }
        source = Some(path);
        per_file_lang = lang;
        Ok(())
    };

    let mut i = 0usize;
    while i < words.len() {
        let word = &words[i];
        if word.is_empty() {
            return Err("empty argument".into());
        }

        // Handle `/Tc<file>` and `/Tp<file>` before Unix-path heuristics.
        if let Some(raw_flag) = word.strip_prefix('/').or_else(|| word.strip_prefix('-')) {
            if let Some(rest) = raw_flag.strip_prefix("Tc") {
                let file = if !rest.is_empty() {
                    i += 1;
                    rest.to_string()
                } else {
                    let next = words.get(i + 1).ok_or("missing file after /Tc")?;
                    i += 2;
                    next.clone()
                };
                set_source(file.clone(), Some(CcLang::C))?;
                tokens.push(format!("/Tc{file}"));
                continue;
            }
            if let Some(rest) = raw_flag.strip_prefix("Tp") {
                let file = if !rest.is_empty() {
                    i += 1;
                    rest.to_string()
                } else {
                    let next = words.get(i + 1).ok_or("missing file after /Tp")?;
                    i += 2;
                    next.clone()
                };
                set_source(file.clone(), Some(CcLang::Cxx))?;
                tokens.push(format!("/Tp{file}"));
                continue;
            }
        }

        let Some(flag) = strip_flag_prefix(word) else {
            set_source(word.clone(), None)?;
            tokens.push(word.clone());
            i += 1;
            continue;
        };

        if flag == "c" {
            saw_compile = true;
            i += 1;
            continue;
        }
        if flag == "Z7" {
            debug = true;
            tokens.push("/Z7".into());
            i += 1;
            continue;
        }
        if flag == "Zi" || flag == "ZI" {
            return Err(format!("external PDB flag `/{flag}` is not cacheable"));
        }
        if flag.starts_with("Fd") {
            return Err(format!("external PDB path `{word}` is not cacheable"));
        }
        if flag.starts_with("Yc") || flag.starts_with("Yu") || flag.starts_with("Fp") {
            return Err(format!("precompiled header flag `{word}` is not cacheable"));
        }
        if matches!(flag, "P" | "E" | "EP" | "link" | "Gm" | "Zs" | "Zg" | "?" | "help" | "-help" | "-version" | "version")
            || flag.starts_with("MP")
            || flag.starts_with("FA")
            || flag.starts_with("Fa")
            || flag.starts_with("Fe")
            || flag.starts_with("Fi")
            || flag.starts_with("Fm")
            || flag.starts_with("FR")
            || flag.starts_with("Fr")
            || flag.starts_with("Fs")
            || flag.starts_with("Fx")
            || flag.starts_with("doc")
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
            return Err(format!("uncacheable MSVC flag `{word}`"));
        }

        // `/Fo<path>` or `/Fo <path>`
        if let Some(rest) = flag.strip_prefix("Fo") {
            let val = if !rest.is_empty() {
                i += 1;
                rest.to_string()
            } else {
                let next = words.get(i + 1).ok_or("missing path after /Fo")?;
                i += 2;
                next.clone()
            };
            if is_msvc_probe_path(&val) {
                return Err(format!("throwaway probe output `{val}`"));
            }
            fo_arg = Some(val);
            continue;
        }
        // `clang-cl` `-o <path>` / `-o<path>`
        if is_clang_cl && let Some(rest) = word.strip_prefix("-o") {
            let val = if !rest.is_empty() {
                i += 1;
                rest.to_string()
            } else {
                let next = words.get(i + 1).ok_or("missing path after -o")?;
                i += 2;
                next.clone()
            };
            if is_msvc_probe_path(&val) {
                return Err(format!("throwaway probe output `{val}`"));
            }
            fo_arg = Some(val);
            continue;
        }

        // `/showIncludes`
        if flag == "showIncludes" {
            user_requested_show_includes = true;
            tokens.push("/showIncludes".into());
            i += 1;
            continue;
        }
        if flag.starts_with("showIncludes:") {
            return Err(format!("unsupported `{word}` variant"));
        }

        // `/I<dir>` or `/I <dir>`
        if let Some(rest) = flag.strip_prefix('I') {
            let dir = if !rest.is_empty() {
                i += 1;
                rest.to_string()
            } else {
                let next = words.get(i + 1).ok_or("missing directory after /I")?;
                i += 2;
                next.clone()
            };
            roots.push(LineRoot { dir: dir.clone(), kind: RungFlavor::Angle });
            tokens.push(format!("/I{dir}"));
            continue;
        }
        // `/external:I<dir>` or `/external:I <dir>`
        if let Some(rest) = flag.strip_prefix("external:I") {
            let dir = if !rest.is_empty() {
                i += 1;
                rest.to_string()
            } else {
                let next = words.get(i + 1).ok_or("missing directory after /external:I")?;
                i += 2;
                next.clone()
            };
            roots.push(LineRoot { dir: dir.clone(), kind: RungFlavor::System });
            external_roots.push(dir.clone());
            tokens.push(format!("/external:I{dir}"));
            continue;
        }
        // `/imsvc<dir>` or `/imsvc <dir>` (clang-cl)
        if let Some(rest) = flag.strip_prefix("imsvc") {
            let dir = if !rest.is_empty() {
                i += 1;
                rest.to_string()
            } else {
                let next = words.get(i + 1).ok_or("missing directory after /imsvc")?;
                i += 2;
                next.clone()
            };
            roots.push(LineRoot { dir: dir.clone(), kind: RungFlavor::System });
            tokens.push(format!("/imsvc{dir}"));
            continue;
        }
        // `/FI<file>` or `/FI <file>`
        if let Some(rest) = flag.strip_prefix("FI") {
            let file = if !rest.is_empty() {
                i += 1;
                rest.to_string()
            } else {
                let next = words.get(i + 1).ok_or("missing file after /FI")?;
                i += 2;
                next.clone()
            };
            forced.push(file.clone());
            tokens.push(format!("/FI{file}"));
            continue;
        }
        // `/D<macro>` or `/D <macro>`
        if let Some(rest) = flag.strip_prefix('D') {
            let def = if !rest.is_empty() {
                i += 1;
                rest.to_string()
            } else {
                let next = words.get(i + 1).ok_or("missing macro after /D")?;
                i += 2;
                next.clone()
            };
            if define_sets_wallclock_macro(&def) {
                return Err(format!("wall-clock macro definition `{def}`"));
            }
            tokens.push(format!("/D{def}"));
            continue;
        }
        // `/U<macro>` or `/U <macro>`
        if let Some(rest) = flag.strip_prefix('U')
            && (rest.is_empty() || (!rest.contains('/') && !rest.contains('\\')))
        {
            let sym = if !rest.is_empty() {
                i += 1;
                rest.to_string()
            } else {
                let next = words.get(i + 1).ok_or("missing symbol after /U")?;
                i += 2;
                next.clone()
            };
            tokens.push(format!("/U{sym}"));
            continue;
        }
        if flag == "u" {
            tokens.push("/u".into());
            i += 1;
            continue;
        }
        if flag == "X" {
            ignore_std_include = true;
            tokens.push("/X".into());
            i += 1;
            continue;
        }
        if flag == "TC" {
            forced_lang = Some(CcLang::C);
            tokens.push("/TC".into());
            i += 1;
            continue;
        }
        if flag == "TP" {
            forced_lang = Some(CcLang::Cxx);
            tokens.push("/TP".into());
            i += 1;
            continue;
        }

        // `clang-cl` GNU-style extensions
        if is_clang_cl {
            if word == "-gcodeview" {
                debug = true;
                tokens.push("-gcodeview".into());
                i += 1;
                continue;
            }
            if word == "-target" {
                let next = words.get(i + 1).ok_or("missing target after -target")?;
                if !is_safe_value_token(next) {
                    return Err(format!("unsafe -target value `{next}`"));
                }
                tokens.push("-target".into());
                tokens.push(next.clone());
                i += 2;
                continue;
            }
            if let Some(rest) = word.strip_prefix("-isystem") {
                let dir = if !rest.is_empty() {
                    i += 1;
                    rest.to_string()
                } else {
                    let next = words.get(i + 1).ok_or("missing dir after -isystem")?;
                    i += 2;
                    next.clone()
                };
                roots.push(LineRoot { dir: dir.clone(), kind: RungFlavor::System });
                tokens.push(format!("-isystem{dir}"));
                continue;
            }
            if let Some(rest) = word.strip_prefix("-include")
                && !word.starts_with("-include-pch")
            {
                let file = if !rest.is_empty() {
                    i += 1;
                    rest.to_string()
                } else {
                    let next = words.get(i + 1).ok_or("missing file after -include")?;
                    i += 2;
                    next.clone()
                };
                forced.push(file.clone());
                tokens.push(format!("-include{file}"));
                continue;
            }
            if is_allowed_clang_cl_flag(word) {
                tokens.push(word.clone());
                i += 1;
                continue;
            }
        }

        if is_allowed_msvc_standalone_flag(flag) {
            tokens.push(format!("/{flag}"));
            i += 1;
            continue;
        }

        return Err(format!("unrecognized MSVC flag `{word}`"));
    }

    if !saw_compile {
        return Err("missing /c (compile-only)".into());
    }
    let source = source.ok_or("no source file")?;
    let lang = per_file_lang.or(forced_lang).map(Ok).unwrap_or_else(|| {
        let ext = Path::new(&source)
            .extension()
            .and_then(OsStr::to_str)
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("c") => Ok(CcLang::C),
            Some("cc" | "cpp" | "cxx" | "c++" | "cp") => Ok(CcLang::Cxx),
            _ => Err(format!("unsupported source file `{source}`")),
        }
    })?;
    let object = resolve_msvc_object_path(fo_arg.as_deref(), &source, cwd)?;
    let cc = CcLine {
        tokens,
        probe_words: Vec::new(),
        source,
        object,
        lang,
        debug,
        depfile: None,
        dep_shape: Vec::new(),
        roots,
        sysroot: None,
        forced,
    };
    Ok(MsvcLine {
        cc,
        user_requested_show_includes,
        ignore_std_include,
        is_clang_cl,
        external_roots,
    })
}

/// Result of splitting `/showIncludes` lines out of compiler output.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShowIncludesSplit {
    /// Discovered header paths in first-seen order (trimmed, non-empty).
    pub includes: Vec<String>,
    /// Output bytes to forward to the caller (stripped unless `keep_lines` was true).
    pub forwarded: Vec<u8>,
    /// True if any output line was non-UTF-8 (fail closed on caching).
    pub saw_non_utf8: bool,
}

/// Extracts the header path from a single `/showIncludes` output line (English or localized VS).
pub fn parse_show_includes_line(line: &str) -> Option<&str> {
    let trimmed_end = line.trim_end_matches(['\r', '\n']);
    for prefix in SHOW_INCLUDES_PREFIXES {
        if let Some(rest) = trimmed_end.strip_prefix(prefix) {
            let path = rest.trim();
            if !path.is_empty() {
                return Some(path);
            }
        }
    }
    None
}

/// Parses `/showIncludes` header lines from `raw` and builds the caller-visible byte stream.
/// When `keep_lines` is `false`, matched `Note: including file:` lines are removed from `forwarded`.
pub fn split_show_includes(raw: &[u8], keep_lines: bool) -> ShowIncludesSplit {
    let mut split = ShowIncludesSplit {
        includes: Vec::new(),
        forwarded: Vec::with_capacity(raw.len()),
        saw_non_utf8: false,
    };
    let mut seen: HashSet<String> = HashSet::new();
    for line_bytes in raw.split_inclusive(|&b| b == b'\n') {
        match std::str::from_utf8(line_bytes) {
            Ok(line_str) => {
                if let Some(inc) = parse_show_includes_line(line_str) {
                    if seen.insert(path_dedup_key(inc)) {
                        split.includes.push(inc.to_string());
                    }
                    if keep_lines {
                        split.forwarded.extend_from_slice(line_bytes);
                    }
                } else {
                    split.forwarded.extend_from_slice(line_bytes);
                }
            }
            Err(_) => {
                split.saw_non_utf8 = true;
                split.forwarded.extend_from_slice(line_bytes);
            }
        }
    }
    split
}

/// Returns the first opaque environment variable affecting an MSVC compile (`CL`, `_CL_`, or generic).
pub fn opaque_msvc_env_hit(env: &ConductorEnv) -> Option<&'static str> {
    if let Some(hit) = opaque_env_hit(env) {
        return Some(hit);
    }
    // `CL` and `_CL_` inject arbitrary hidden flags before/after command-line args.
    ["CL", "_CL_"].into_iter().find(|name| env.present_value(name).is_some())
}

/// Keyed environment rows for an MSVC compile (generic + `INCLUDE` / `EXTERNAL_INCLUDE` / VS vars).
pub fn msvc_keyed_env_rows(env: &ConductorEnv) -> Result<Vec<(String, Option<String>)>, String> {
    let mut rows = keyed_env_rows(env)?;
    for name in MSVC_KEYED_ENV {
        let value = match env.get(name) {
            Some(v) => Some(v.to_str().ok_or_else(|| format!("{name} is not UTF-8"))?.to_string()),
            None => None,
        };
        rows.push(((*name).to_string(), value));
    }
    rows.sort();
    rows.dedup();
    Ok(rows)
}

fn resolve_msvc_search_dir(raw: &str, cwd: &Path) -> (PathBuf, String) {
    let full = if Path::new(raw).is_absolute() {
        PathBuf::from(raw)
    } else {
        cwd.join(raw)
    };
    let normalized = strip_short_verbatim(std::fs::canonicalize(&full).unwrap_or(full));
    let text = normalized.to_str().map(str::to_string).unwrap_or_else(|| raw.to_string());
    (normalized, text)
}

fn msvc_search_ladder(line: &MsvcLine, env: &ConductorEnv, cwd: &Path) -> SearchLadder {
    let mut ladder = SearchLadder::default();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_dir = |raw: String| {
        if raw.is_empty() {
            return;
        }
        let (full, resolved) = resolve_msvc_search_dir(&raw, cwd);
        let key = path_dedup_key(&resolved);
        if !seen.insert(key) {
            return;
        }
        if full.is_dir() {
            ladder.rungs.push(LadderDir { dir: resolved, framework: false });
        } else {
            ladder.missing.push(resolved);
        }
    };
    for root in &line.cc.roots {
        push_dir(root.dir.clone());
    }
    if !line.ignore_std_include {
        for var in ["INCLUDE", "EXTERNAL_INCLUDE"] {
            if let Some(val) = env.present_value(var) {
                for dir in std::env::split_paths(OsStr::new(val)) {
                    if let Some(s) = dir.to_str()
                        && !s.is_empty()
                    {
                        push_dir(s.to_string());
                    }
                }
            }
        }
    }
    ladder
}

struct ReadiedMsvc {
    line: MsvcLine,
    masks: PathMasks,
    keys: CcKeys,
    epoch: SystemTime,
    probes: Vec<IncludeProbe>,
    identity: IdentitySpend,
}

fn ready_msvc_call(call: &CcCall) -> Result<ReadiedMsvc, String> {
    let epoch = SystemTime::now();
    let line = read_msvc_line(&call.driver, &call.args, &call.cwd)?;
    if line.is_clang_cl && call.stderr_tty {
        return Err("stderr is a terminal".into());
    }
    if let Some(name) = opaque_msvc_env_hit(&call.env) {
        return Err(format!("{name} is set"));
    }
    let env_rows = msvc_keyed_env_rows(&call.env)?;
    let source_path = call.cwd.join(&line.cc.source);
    let source_meta = std::fs::metadata(&source_path)
        .map_err(|e| format!("cannot read {}: {e}", line.cc.source))?;
    if !source_meta.is_file() {
        return Err(format!("{} is not a file", line.cc.source));
    }
    let mut source_file = std::fs::File::open(&source_path)
        .map_err(|e| format!("cannot read {}: {e}", line.cc.source))?;
    let mut source = Vec::new();
    if let Some(cap) = usize::try_from(source_meta.len()).ok().and_then(|n| n.checked_add(1)) {
        let _ = source.try_reserve_exact(cap);
    }
    source_file
        .read_to_end(&mut source)
        .map_err(|e| format!("cannot read {}: {e}", line.cc.source))?;
    if let Some(taint) = text_taint(&source, true) {
        return Err(format!("the source uses {taint}"));
    }
    let probes = include_probes(&source)?;
    let sighting = sight_tool_print(&call.real, &call.env, line.cc.sysroot.as_deref(), &call.cwd)?;
    let identity = IdentitySpend { spent_us: sighting.spent_us, recalled: sighting.recalled };
    let tool = sighting.print;
    let masks = PathMasks::with_manifest(
        &call.cwd,
        call.env.text("PWD"),
        call.env.text(names::OUT_DIR),
        call.env.text(names::CARGO_MANIFEST_DIR),
    );
    let cwd = call.cwd.to_str().ok_or("the working directory is not UTF-8")?;
    let source_sha = hash_of_bytes(&source);
    let facts = KeyFacts {
        tool_print: &tool.text,
        driver: &call.driver,
        line: &line.cc,
        env_rows: &env_rows,
        cwd,
        source_sha: source_sha.as_str(),
        debug_remap: "",
    };
    let keys = forge_keys(&facts, &masks)?;
    Ok(ReadiedMsvc { line, masks, keys, epoch, probes, identity })
}

/// Validates all recorded header hashes, absent shadow marks, and `__has_include` presence marks
/// for an MSVC cache entry, leveraging `hdr_memo` + NTFS/Unix `InodeStamp` for fast validation.
fn msvc_records_hold(
    depot_root: &Path,
    records: &[(String, String)],
    masks: &PathMasks,
    cwd: &Path,
    epoch: SystemTime,
) -> bool {
    let hdr_memo_root = depot_root.join(HDR_MEMO_DIR);
    let verify_reads = whizzler_depot::verify_on_read_requested();
    records.iter().all(|(path, want)| {
        let unmasked = masks.unmask(path);
        let real = if unmasked == "." { cwd.to_path_buf() } else { cwd.join(&unmasked) };
        match want.as_str() {
            ABSENT => std::fs::symlink_metadata(&real).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
            PRESENT => std::fs::metadata(&real).is_ok(),
            sha => {
                if !verify_reads
                    && let Some(stamp) = regular_quiesced_stamp(&real, epoch)
                    && stamp.len > HDR_MEMO_MIN_BYTES
                {
                    let memo_path = hdr_memo_path(&hdr_memo_root, &real);
                    if let Some(memo) = read_hdr_memo_at(&memo_path, stamp) {
                        return !memo.tainted && HexKey::from_digest(&memo.sha256).as_str() == sha;
                    }
                }
                digest_file(&real).is_ok_and(|(now, _)| now.as_str() == sha)
            }
        }
    })
}

fn seek_msvc_entry(depot: &Depot, ready: &ReadiedMsvc, cwd: &Path) -> Option<(ShelfKind, FoundUnit)> {
    if std::fs::symlink_metadata(depot.base().join("ledger")).is_err() {
        return None;
    }
    for (kind, key) in ready.keys.in_lookup_order() {
        let found = depot.scan_units(&key).take(SCAN_LIMIT_COUNT).find(|f| {
            f.record.outputs.len() == 1
                && msvc_records_hold(depot.root(), &f.record.inputs, &ready.masks, cwd, ready.epoch)
        });
        if let Some(found) = found {
            return Some((kind, found));
        }
    }
    None
}

fn bring_back_msvc(
    depot: &Depot,
    found: &FoundUnit,
    line: &MsvcLine,
    cwd: &Path,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let record = &found.record;
    let out = record.outputs.first().ok_or("the entry has no object")?;
    let dest = cwd.join(&line.cc.object);
    let pending = depot.ready_placement_verified(out, &dest).map_err(|e| e.to_string())?;
    let stdout = depot.read_payload(&record.stdout).map_err(|e| e.to_string())?;
    let stderr = depot.read_payload(&record.stderr).map_err(|e| e.to_string())?;
    pending.publish(false).map_err(|e| e.to_string())?;
    depot.mark_unit_used(&found.spot);
    Ok((stdout, stderr))
}

fn file_stamp(path: &Path) -> Option<InodeStamp> {
    InodeStamp::at(path).ok()
}

fn presence(path: &Path) -> Option<bool> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(false),
        Err(_) => None,
        Ok(_) => std::fs::metadata(path).is_ok().then_some(true),
    }
}

/// Streaming case-insensitive check used on Windows so arbitrary mixed-case paths embedded in
/// `.obj` (such as CodeView debug records) are never missed when selecting `Shared` vs `Exact`.
#[cfg(windows)]
fn file_mentions_marks_ci(path: &Path, marks: &[String]) -> std::io::Result<bool> {
    let lower_needles: Vec<Vec<u8>> = marks
        .iter()
        .filter(|m| !m.is_empty())
        .map(|m| m.to_ascii_lowercase().into_bytes())
        .collect();
    if lower_needles.is_empty() {
        return Ok(false);
    }
    let finders: Vec<_> = lower_needles
        .iter()
        .map(memchr::memmem::Finder::new)
        .collect();
    let overlap = lower_needles.iter().map(Vec::len).max().unwrap_or(0).saturating_sub(1);
    let mut file = std::fs::File::open(path)?;
    let mut buf = [0u8; 64 * 1024];
    let mut tail: Vec<u8> = Vec::with_capacity(overlap);
    let mut boundary: Vec<u8> = Vec::with_capacity(overlap.saturating_mul(2));
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(false);
        }
        let chunk = &mut buf[..n];
        chunk.make_ascii_lowercase();
        if !tail.is_empty() {
            let take = n.min(overlap);
            boundary.clear();
            boundary.extend_from_slice(&tail);
            boundary.extend_from_slice(&chunk[..take]);
            if finders.iter().any(|f| f.find(&boundary).is_some()) {
                return Ok(true);
            }
        }
        if finders.iter().any(|f| f.find(chunk).is_some()) {
            return Ok(true);
        }
        if overlap > 0 {
            if n >= overlap {
                tail.clear();
                tail.extend_from_slice(&chunk[n - overlap..]);
            } else {
                let total = tail.len() + n;
                if total > overlap {
                    tail.drain(..total - overlap);
                }
                tail.extend_from_slice(chunk);
            }
        }
    }
}

fn select_shelf_and_store_msvc(
    depot: &Depot,
    masks: &PathMasks,
    object_path: &Path,
    stdout: &[u8],
    stderr: &[u8],
) -> Result<(ShelfKind, PutReceipt), String> {
    if masks.mentioned_in(stdout) || masks.mentioned_in(stderr) {
        let receipt = depot.put_file_digest(object_path).map_err(|e| e.to_string())?;
        return Ok((ShelfKind::Exact, receipt));
    }
    let needles: Vec<&[u8]> = masks.marks().iter().map(String::as_bytes).collect();
    let (receipt, clean) = depot
        .put_file_digest_with_clean_check(object_path, &needles)
        .map_err(|e| e.to_string())?;
    #[cfg(windows)]
    let clean = if clean && !masks.marks().is_empty() {
        matches!(file_mentions_marks_ci(object_path, masks.marks()), Ok(false))
    } else {
        clean
    };
    let kind = if clean { ShelfKind::Shared } else { ShelfKind::Exact };
    Ok((kind, receipt))
}

fn emit(streams: &mut CcStreams<'_>, stdout: &[u8], stderr: &[u8]) {
    if !stdout.is_empty() {
        let _ = streams.out.write_all(stdout);
        let _ = streams.out.flush();
    }
    if !stderr.is_empty() {
        let _ = streams.err.write_all(stderr);
        let _ = streams.err.flush();
    }
}

struct MsvcRan {
    status: ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn spawn_msvc_compiler(call: &CcCall, extra: &[OsString]) -> std::io::Result<MsvcRan> {
    let mut cmd = Command::new(&call.real);
    cmd.args(call.args.iter().chain(extra)).current_dir(&call.cwd);
    call.env.apply(&mut cmd);
    let mut child = cmd.stderr(Stdio::piped()).stdout(Stdio::piped()).stdin(Stdio::inherit()).spawn()?;
    let (stdout, stderr) = drain_pipes(&mut child);
    Ok(MsvcRan { status: child.wait()?, stdout, stderr })
}

#[allow(clippy::too_many_arguments)]
fn shelve_msvc(
    call: &CcCall,
    ready: &ReadiedMsvc,
    depot: &Depot,
    includes: Vec<String>,
    forwarded_stdout: &[u8],
    forwarded_stderr: &[u8],
    saw_non_utf8: bool,
    before: Option<InodeStamp>,
    compile_ms: u64,
) -> Result<ShelfKind, String> {
    if saw_non_utf8 {
        return Err("non-UTF-8 output during /showIncludes scan".into());
    }
    if !ready.line.user_requested_show_includes
        && (memchr::memmem::find(forwarded_stdout, b"showIncludes").is_some()
            || memchr::memmem::find(forwarded_stderr, b"showIncludes").is_some())
    {
        return Err("compiler output mentions injected /showIncludes flag".into());
    }
    let cwd = &call.cwd;
    let object_path = cwd.join(&ready.line.cc.object);
    let obj_meta = std::fs::symlink_metadata(&object_path).map_err(|_| "the compile wrote no object".to_string())?;
    if !obj_meta.is_file() || before.is_some_and(|b| file_stamp(&object_path) == Some(b)) {
        return Err("the object did not change on disk".into());
    }
    let source_path = cwd.join(&ready.line.cc.source);
    let source_meta = std::fs::metadata(&source_path).map_err(|e| e.to_string())?;
    if !whizzler_depot::has_quiesced(&source_meta, ready.epoch) {
        return Err("the source changed during the compile".into());
    }

    let hdr_memo_root = depot.root().join(HDR_MEMO_DIR);
    let verify_reads = whizzler_depot::verify_on_read_requested();
    let mut ensured_memo_dirs: HashSet<PathBuf> = HashSet::new();
    let mut records: Vec<(String, String)> = Vec::new();
    let mut headers: Vec<HeaderSeen> = Vec::new();
    let mut probes: Vec<IncludeProbe> = ready.probes.clone();

    for input in includes {
        if input.contains(MASK_MARK) {
            return Err(format!("{input} contains {MASK_MARK}"));
        }
        let lower = input.to_ascii_lowercase();
        if [".pch", ".gch", ".pcm", ".ifc", ".bmi"].iter().any(|ext| lower.ends_with(ext)) {
            return Err(format!("{input} is a precompiled header or module"));
        }
        let real = if Path::new(&input).is_absolute() {
            PathBuf::from(&input)
        } else {
            cwd.join(&input)
        };
        if path_dedup_key(&input) == path_dedup_key(&ready.line.cc.source)
            || whizzler_depot::same_file_identity(&real, &source_path)
        {
            continue;
        }
        let before_stamp = regular_quiesced_stamp(&real, ready.epoch).filter(|st| st.len > HDR_MEMO_MIN_BYTES);
        let memo_path = before_stamp.map(|_| hdr_memo_path(&hdr_memo_root, &real));
        let memo_hit = if !verify_reads
            && let Some(stamp) = before_stamp
            && let Some(ref path) = memo_path
        {
            read_hdr_memo_at(path, stamp)
        } else {
            None
        };
        if let Some(ref memo) = memo_hit
            && !memo.tainted
            && let Some(decoded_probes) = memo.probes.iter().map(|p| decode_probe(p)).collect::<Option<Vec<_>>>()
        {
            probes.extend(decoded_probes);
            records.push((input.clone(), HexKey::from_digest(&memo.sha256).as_str().to_string()));
        } else {
            let meta_before = std::fs::metadata(&real).map_err(|e| format!("cannot stat {input}: {e}"))?;
            if !meta_before.is_file() {
                return Err(format!("{input} is not a regular file"));
            }
            if !whizzler_depot::has_quiesced(&meta_before, ready.epoch) {
                return Err(format!("{input} changed during the compile"));
            }
            let bytes = std::fs::read(&real).map_err(|e| format!("cannot read {input}: {e}"))?;
            if let Some(taint) = text_taint(&bytes, false) {
                if !memo_hit.as_ref().is_some_and(|m| m.tainted)
                    && let Some(stamp) = before_stamp
                    && let Some(ref path) = memo_path
                    && regular_quiesced_stamp(&real, ready.epoch) == Some(stamp)
                {
                    write_hdr_memo_cached(
                        path,
                        &HeaderMemo { stamp, sha256: [0u8; 32], tainted: true, probes: Vec::new() },
                        &mut ensured_memo_dirs,
                        verify_reads,
                    );
                }
                return Err(format!("{input} uses {taint}"));
            }
            let hdr_probes = include_probes(&bytes).map_err(|e| format!("{input}: {e}"))?;
            let meta_after = std::fs::metadata(&real).map_err(|e| e.to_string())?;
            if !whizzler_depot::has_quiesced(&meta_after, ready.epoch) {
                return Err(format!("{input} changed during the compile"));
            }
            let sha = hash_of_bytes(&bytes);
            if let Some(stamp) = before_stamp
                && let Some(ref path) = memo_path
                && HeaderInodeStamp::from_path(&real) == Some(stamp)
            {
                let encoded_probes = hdr_probes.iter().map(encode_probe).collect();
                write_hdr_memo_cached(
                    path,
                    &HeaderMemo { stamp, sha256: sha.digest(), tainted: false, probes: encoded_probes },
                    &mut ensured_memo_dirs,
                    verify_reads,
                );
            }
            probes.extend(hdr_probes);
            records.push((input.clone(), sha.as_str().to_string()));
        }
        let normalized_header = strip_short_verbatim(std::fs::canonicalize(&real).unwrap_or(real));
        let header_path = normalized_header.to_str().map(str::to_string).unwrap_or(input);
        headers.push(HeaderSeen { path: header_path, sealed: false });
    }

    probes.sort();
    probes.dedup();
    let ladder = msvc_search_ladder(&ready.line, &call.env, cwd);
    let resolved_roots: Vec<LineRoot> = ready
        .line
        .cc
        .roots
        .iter()
        .map(|r| {
            let (_, dir) = resolve_msvc_search_dir(&r.dir, cwd);
            LineRoot { kind: r.kind, dir }
        })
        .collect();
    let facts = ShadowFacts {
        ladder: &ladder,
        roots: &resolved_roots,
        source: &ready.line.cc.source,
        headers: &headers,
        probes: &probes,
        sealed_dirs: &[],
    };
    let collapsed = collapsed_shadow_marks(&facts, cwd);
    let mut seen_shadow_keys: HashSet<String> = HashSet::new();
    for prefix in collapsed.absent_prefixes {
        if seen_shadow_keys.insert(path_dedup_key(&prefix)) {
            records.push((prefix, ABSENT.into()));
        }
    }
    for spot in collapsed.leaf_shadows {
        if !seen_shadow_keys.insert(path_dedup_key(&spot)) {
            continue;
        }
        match presence(&cwd.join(&spot)) {
            Some(false) => records.push((spot, ABSENT.into())),
            Some(true) => {}
            None => return Err(format!("{spot} is a dangling link")),
        }
    }
    for spot in collapsed.leaf_asked {
        match presence(&cwd.join(&spot)) {
            Some(false) => records.push((spot, ABSENT.into())),
            Some(true) => records.push((spot, PRESENT.into())),
            None => return Err(format!("{spot} is a dangling link")),
        }
    }

    records.sort();
    records.dedup();
    if records.len() > RECORD_LIMIT_COUNT {
        return Err("too many input records".into());
    }
    if let Some((path, _)) = records.iter().find(|(p, _)| p.contains(MASK_MARK)) {
        return Err(format!("{path} contains {MASK_MARK}"));
    }

    let (kind, receipt) = select_shelf_and_store_msvc(
        depot,
        &ready.masks,
        &object_path,
        forwarded_stdout,
        forwarded_stderr,
    )?;
    let mut inputs = Vec::with_capacity(records.len());
    for (path, value) in records {
        let shaped = match kind {
            ShelfKind::Shared => ready.masks.mask(&path)?,
            ShelfKind::Exact => path,
        };
        inputs.push((shaped, value));
    }
    let record = UnitRecord {
        label: ready.line.cc.source.clone(),
        created_secs: whizzler_depot::unix_now(),
        compile_ms,
        inputs,
        env: Vec::new(),
        outputs: vec![UnitOutput {
            rel_path: OBJECT_LEAF.into(),
            key: receipt.key,
            size: receipt.size,
            executable: false,
        }],
        depinfo: None,
        stderr: depot.payload_from(forwarded_stderr).map_err(|e| e.to_string())?,
        stdout: depot.payload_from(forwarded_stdout).map_err(|e| e.to_string())?,
    };
    match depot
        .write_unit_unsynced(&ready.keys.of(kind), &variant_key(&record.inputs, &[]), &record)
        .map_err(|e| e.to_string())?
    {
        WriteOutcome::Written => Ok(kind),
        WriteOutcome::SkippedBusy => Err("another writer holds the entry".into()),
    }
}

/// Runs one MSVC `cl.exe` or `clang-cl` invocation through the built-in object cache.
/// On cache miss, injects `/showIncludes` (stripping those lines unless the caller requested them),
/// fingerprints all discovered headers, and stores the `.obj` + stdout/stderr in `depot`.
pub fn drive_msvc_cached(call: &CcCall, depot: &Depot, streams: &mut CcStreams<'_>) -> CcOutcome {
    let ready = match ready_msvc_call(call) {
        Ok(ready) => ready,
        Err(why) => return CcOutcome::Passthrough(why),
    };
    let file = ready.line.cc.source.clone();
    let start_us = crate::session::epoch_micros();
    if let Some((kind, found)) = seek_msvc_entry(depot, &ready, &call.cwd)
        && let Ok((stdout, stderr)) = bring_back_msvc(depot, &found, &ready.line, &call.cwd)
    {
        emit(streams, &stdout, &stderr);
        return CcOutcome::Hit {
            file,
            kind,
            start_us,
            end_us: crate::session::epoch_micros(),
            identity: ready.identity,
        };
    }

    let before = file_stamp(&call.cwd.join(&ready.line.cc.object));
    let extra = if ready.line.user_requested_show_includes {
        Vec::new()
    } else {
        vec![OsString::from("/showIncludes")]
    };
    let started = std::time::Instant::now();
    let ran = match spawn_msvc_compiler(call, &extra) {
        Ok(ran) => ran,
        Err(e) => return CcOutcome::Passthrough(format!("cannot run the compiler: {e}")),
    };
    let compile_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    let keep = ready.line.user_requested_show_includes;
    let out_split = split_show_includes(&ran.stdout, keep);
    let (includes, forwarded_stdout, forwarded_stderr, saw_non_utf8) = if ready.line.is_clang_cl {
        let err_split = split_show_includes(&ran.stderr, keep);
        let mut combined = out_split.includes;
        let mut seen: HashSet<String> = combined.iter().map(|s| path_dedup_key(s)).collect();
        for inc in err_split.includes {
            if seen.insert(path_dedup_key(&inc)) {
                combined.push(inc);
            }
        }
        (combined, out_split.forwarded, err_split.forwarded, out_split.saw_non_utf8 || err_split.saw_non_utf8)
    } else {
        (out_split.includes, out_split.forwarded, ran.stderr, out_split.saw_non_utf8)
    };

    emit(streams, &forwarded_stdout, &forwarded_stderr);
    let code = RunCode::from_child_exit(ran.status);
    let stored = if ran.status.success() {
        shelve_msvc(
            call,
            &ready,
            depot,
            includes,
            &forwarded_stdout,
            &forwarded_stderr,
            saw_non_utf8,
            before,
            compile_ms,
        )
    } else {
        Err(format!("the compiler exited with {}", code.0))
    };
    CcOutcome::Compiled {
        file,
        code,
        stored,
        start_us,
        end_us: crate::session::epoch_micros(),
        identity: ready.identity,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(words: &[&str]) -> Vec<OsString> {
        words.iter().map(OsString::from).collect()
    }

    #[test]
    fn msvc_rsp_decodes_utf8_utf16le_and_utf16be_and_tokenizes_quotes() {
        let utf8 = decode_response_file(b"/c /O2 \"src\\my file.c\" /Fo\"out\\a.obj\"\r\n").unwrap();
        assert_eq!(
            tokenize_msvc_rsp(&utf8).unwrap(),
            vec!["/c", "/O2", "src\\my file.c", "/Foout\\a.obj"]
        );

        let text = "/c /DMSG=\"hello \\\"world\\\"\" /I\"C:\\Program Files\\Inc\\\\\" src\\a.c";
        let mut le = vec![0xFF, 0xFE];
        for u in text.encode_utf16() {
            le.extend_from_slice(&u.to_le_bytes());
        }
        let decoded_le = decode_response_file(&le).unwrap();
        assert_eq!(
            tokenize_msvc_rsp(&decoded_le).unwrap(),
            vec!["/c", "/DMSG=hello \"world\"", "/IC:\\Program Files\\Inc\\", "src\\a.c"]
        );

        let mut be = vec![0xFE, 0xFF];
        for u in "/c src.c".encode_utf16() {
            be.extend_from_slice(&u.to_be_bytes());
        }
        assert_eq!(decode_response_file(&be).unwrap(), "/c src.c");

        // Unterminated quote fails closed.
        assert!(tokenize_msvc_rsp("/c \"unterminated").is_err());
    }

    #[test]
    fn msvc_read_line_supports_cacheable_flags_and_fails_closed_on_unsafe_flags() {
        let dir = std::env::temp_dir().join(format!("wz-msvc-line-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let obj_dir = dir.join("objdir");
        std::fs::create_dir_all(&obj_dir).unwrap();

        let line = read_msvc_line(
            "cl",
            &os(&["/nologo", "/MD", "/O2", "/Z7", "/W4", "/Iinc", "/external:Iext", "/DFOO=1", "/FIpre.h", "/c", "src/a.c", "/Foout/a.obj"]),
            &dir,
        )
        .unwrap();
        assert_eq!(line.cc.source, "src/a.c");
        assert_eq!(line.cc.object, "out/a.obj");
        assert_eq!(line.cc.lang, CcLang::C);
        assert!(line.cc.debug);
        assert!(!line.user_requested_show_includes);
        assert_eq!(line.cc.roots.len(), 2);
        assert_eq!(line.cc.forced, vec!["pre.h".to_string()]);

        // Directory `/Fo` with trailing separator computes `<dir>/<stem>.obj`.
        let dir_fo = read_msvc_line("cl", &os(&["/c", "src/foo.cpp", "/Foout/"]), &dir).unwrap();
        assert_eq!(dir_fo.cc.lang, CcLang::Cxx);
        assert_eq!(Path::new(&dir_fo.cc.object), Path::new("out").join("foo.obj"));

        // Existing directory `/Fo` without trailing separator computes `<dir>/<stem>.obj`.
        let exist_fo = read_msvc_line("cl", &os(&["/c", "src/bar.c", "/Fo", "objdir"]), &dir).unwrap();
        assert_eq!(Path::new(&exist_fo.cc.object), Path::new("objdir").join("bar.obj"));

        // Omitted `/Fo` defaults to `<stem>.obj`.
        let default_fo = read_msvc_line("cl", &os(&["/c", "src/baz.c"]), &dir).unwrap();
        assert_eq!(default_fo.cc.object, "baz.obj");

        // External PDB, PCH, preprocess, multiprocess, asm listing, link, multi-source fail closed.
        for bad in [
            &["/c", "/Zi", "a.c"][..],
            &["/c", "/ZI", "a.c"],
            &["/c", "/Fdvc140.pdb", "a.c"],
            &["/c", "/Ycstdafx.h", "a.c"],
            &["/c", "/Yustdafx.h", "a.c"],
            &["/c", "/P", "a.c"],
            &["/c", "/E", "a.c"],
            &["/c", "/EP", "a.c"],
            &["/c", "/MP4", "a.c"],
            &["/c", "/FAcs", "a.c"],
            &["/c", "a.c", "/link", "foo.lib"],
            &["/c", "a.c", "b.c"],
            &["/O2", "a.c"],
            &["/c", "/D__TIME__=1", "a.c"],
            &["/c", "/unknownFlag", "a.c"],
        ] {
            assert!(read_msvc_line("cl", &os(bad), &dir).is_err(), "must reject {bad:?}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn msvc_show_includes_parses_and_strips_unless_requested() {
        let raw = b"a.c\r\nNote: including file: C:\\proj\\inc\\a.h\r\nNote: including file:  C:\\proj\\inc\\b.h\r\na.c(3): warning C4101: 'x'\r\n";
        let stripped = split_show_includes(raw, false);
        assert_eq!(stripped.includes, vec!["C:\\proj\\inc\\a.h", "C:\\proj\\inc\\b.h"]);
        assert_eq!(stripped.forwarded, b"a.c\r\na.c(3): warning C4101: 'x'\r\n");
        assert!(!stripped.saw_non_utf8);

        let kept = split_show_includes(raw, true);
        assert_eq!(kept.includes, vec!["C:\\proj\\inc\\a.h", "C:\\proj\\inc\\b.h"]);
        assert_eq!(kept.forwarded, raw);

        // Localized German prefix also parses cleanly.
        let de = b"a.c\r\nHinweis: Einlesen der Datei: C:\\inc\\de.h\r\n";
        let de_split = split_show_includes(de, false);
        assert_eq!(de_split.includes, vec!["C:\\inc\\de.h"]);
        assert_eq!(de_split.forwarded, b"a.c\r\n");
    }

    #[test]
    fn msvc_bypass_respects_rsp_and_filters_unsafe_flags() {
        assert!(!should_bypass_msvc_cache(&os(&["/c", "/O2", "/Z7", "src/a.c", "/Foout/a.obj"])));
        assert!(!should_bypass_msvc_cache(&os(&["@flags.rsp"])));
        assert!(should_bypass_msvc_cache(&os(&["@flags.rsp", "/Zi"])));
        assert!(should_bypass_msvc_cache(&os(&["/O2", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "/Zi", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "/Ycstdafx.h", "src/a.c"])));
        assert!(should_bypass_msvc_cache(&os(&["/c", "conftest.c", "/Foconftest.obj"])));
    }
}
