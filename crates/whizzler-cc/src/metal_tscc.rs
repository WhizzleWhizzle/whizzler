//! Zero-dependency direct Apple Silicon `metal-tscc` daemon client for `whizzler-cc`.
//!
//! Used when Metal tree-sitter acceleration is active (default on Apple Silicon;
//! `WHIZZLER_CC_METAL=0` disables) in uncached mode (`__WHIZZLER_CC_OBJDIR` unset) or
//! combined `-shared` grammar builds (e.g. Helix) so `tree-sitter` `parser.c` compiles go
//! straight from the thin `whizzler-cc` shim to the resident `metal-tscc` Unix socket
//! without exec'ing the full driver. The daemon starts lazily on the first `parser.c` hit.
//! Any ineligible flag, non-tree-sitter file, or daemon error returns `false`/`None` so
//! `whizzler-cc` falls back seamlessly to the real host C compiler.

use std::ffi::{OsStr, OsString};
use std::io::{Read as _, Write as _};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const ENV_CC_METAL: &str = "WHIZZLER_CC_METAL";
const ENV_CC_METAL_SOCK: &str = "__WHIZZLER_CC_METAL_SOCK";
const ENV_CC_METAL_EXE: &str = "__WHIZZLER_CC_METAL_EXE";
const ENV_HOME: &str = "WHIZZLER_HOME";
const DAEMON_IDLE_SECS: &str = "300";
const PROTO_MAGIC: &str = "WZTS1";
const MAX_FRAME_BYTES: usize = 1024 * 1024;

fn metal_disabled_by_env() -> bool {
    std::env::var_os(ENV_CC_METAL).as_deref() == Some(OsStr::new("0"))
}

fn ensure_daemon_running(sock: &Path) -> bool {
    if sock.exists() && UnixStream::connect(sock).is_ok() {
        return true;
    }
    let Some(exe) = std::env::var_os(ENV_CC_METAL_EXE)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
    else {
        return false;
    };
    let Some(sock_str) = sock.to_str() else {
        return false;
    };
    let mut cmd = Command::new(&exe);
    cmd.args(["--daemon", "--socket", sock_str, "--idle-secs", DAEMON_IDLE_SECS]);
    if let Some(home) = std::env::var_os(ENV_HOME).filter(|v| !v.is_empty()) {
        let cache = PathBuf::from(&home).join("cache");
        let _ = std::fs::create_dir_all(&cache);
        if let Some(cs) = cache.to_str() {
            cmd.args(["--cache-dir", cs]);
        }
        // Record fallback /tmp sockets for `whizzler pool shutdown`.
        let run_dir = PathBuf::from(&home).join("run");
        if !sock.starts_with(&run_dir) {
            let _ = std::fs::create_dir_all(&run_dir);
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(run_dir.join("metal-tscc.active"))
            {
                let _ = writeln!(f, "{}", sock.display());
            }
        }
    }
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    if cmd.spawn().is_err() {
        return false;
    }
    let mut tok_os = sock.as_os_str().to_os_string();
    tok_os.push(".token");
    let tok_path = PathBuf::from(tok_os);
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if tok_path.is_file() && UnixStream::connect(sock).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

fn is_benign_define(def: &str) -> bool {
    let name = def.split_once('=').map_or(def, |(k, _)| k);
    matches!(
        name,
        "TREE_SITTER_HIDE_SYMBOLS"
            | "NDEBUG"
            | "_GNU_SOURCE"
            | "_DARWIN_C_SOURCE"
            | "_DEFAULT_SOURCE"
            | "_BSD_SOURCE"
            | "_POSIX_C_SOURCE"
            | "PIC"
            | "DEBUG"
    )
}

fn is_native_apple_arm64_target(triple: &str) -> bool {
    let lower = triple.to_ascii_lowercase();
    lower.starts_with("arm64-apple-darwin")
        || lower.starts_with("aarch64-apple-darwin")
        || lower.starts_with("arm64-apple-macos")
        || lower.starts_with("aarch64-apple-macos")
}

struct ParsedCall {
    source: String,
    output: String,
    depfile: String,
    dep_target: String,
    hide_symbols: bool,
    include_dirs: Vec<String>,
}

fn parse_c_compile(driver: &str, args: &[OsString]) -> Option<ParsedCall> {
    if matches!(driver, "c++" | "clang++" | "g++") {
        return None;
    }
    let mut saw_c = false;
    let mut source: Option<String> = None;
    let mut output: Option<String> = None;
    let mut depfile = String::new();
    let mut dep_target = String::new();
    let mut saw_hide_define = false;
    let mut saw_visibility_hidden = false;
    let mut include_dirs = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let word = args[i].to_str()?;
        match word {
            "-c" => {
                saw_c = true;
                i += 1;
                continue;
            }
            "-o" => {
                output = Some(args.get(i + 1)?.to_str()?.to_string());
                i += 2;
                continue;
            }
            "-I" | "-iquote" | "-isystem" => {
                include_dirs.push(args.get(i + 1)?.to_str()?.to_string());
                i += 2;
                continue;
            }
            "-MF" => {
                depfile = args.get(i + 1)?.to_str()?.to_string();
                i += 2;
                continue;
            }
            "-MT" | "-MQ" => {
                dep_target = args.get(i + 1)?.to_str()?.to_string();
                i += 2;
                continue;
            }
            "-arch" => {
                if args.get(i + 1)?.to_str()? != "arm64" {
                    return None;
                }
                i += 2;
                continue;
            }
            "-target" => {
                if !is_native_apple_arm64_target(args.get(i + 1)?.to_str()?) {
                    return None;
                }
                i += 2;
                continue;
            }
            "-D" => {
                let val = args.get(i + 1)?.to_str()?;
                if !is_benign_define(val) {
                    return None;
                }
                if val == "TREE_SITTER_HIDE_SYMBOLS" || val.starts_with("TREE_SITTER_HIDE_SYMBOLS=") {
                    saw_hide_define = true;
                }
                i += 2;
                continue;
            }
            "-x" => {
                if args.get(i + 1)?.to_str()? != "c" {
                    return None;
                }
                i += 2;
                continue;
            }
            "-E" | "-S" | "-M" | "-MM" | "-U" | "-include" | "-imacros" | "-flto" | "-Xclang"
            | "-nostdinc" | "-undef" => return None,
            "-isysroot" | "--sysroot" | "-iframework" | "-idirafter" | "--param" | "-B" => {
                i += 2;
                continue;
            }
            _ => {}
        }
        if let Some(out) = word.strip_prefix("-o")
            && !out.is_empty()
        {
            output = Some(out.to_string());
        } else if let Some(inc) = word.strip_prefix("-I")
            && !inc.is_empty()
        {
            include_dirs.push(inc.to_string());
        } else if let Some(mf) = word.strip_prefix("-MF")
            && !mf.is_empty()
        {
            depfile = mf.to_string();
        } else if let Some(triple) = word.strip_prefix("--target=") {
            if !is_native_apple_arm64_target(triple) {
                return None;
            }
        } else if let Some(def) = word.strip_prefix("-D") {
            if !is_benign_define(def) {
                return None;
            }
            if def == "TREE_SITTER_HIDE_SYMBOLS" || def.starts_with("TREE_SITTER_HIDE_SYMBOLS=") {
                saw_hide_define = true;
            }
        } else if word == "-fvisibility=hidden" {
            saw_visibility_hidden = true;
        } else if word.starts_with("-U")
            || word.starts_with("-include")
            || word.starts_with("-imacros")
            || word.starts_with("-flto=")
            || word.starts_with("-fsanitize=")
            || word.starts_with("-fprofile-")
            || word.starts_with("-save-temps")
            || word.starts_with("-Wp,")
            || word.starts_with("-Wa,")
            || word.starts_with("-m32")
            || word.starts_with("-march=")
            || word.starts_with('@')
        {
            return None;
        } else if word.starts_with('-') {
            // Other benign flags (`-O*`, `-W*`, `-fPIC`, `-gdwarf-2`, `-std=c11`, `-MD`, `-MP`, ...)
        } else {
            if source.is_some() {
                return None;
            }
            if !word.ends_with(".c") {
                return None;
            }
            source = Some(word.to_string());
        }
        i += 1;
    }

    if !saw_c {
        return None;
    }
    let source = source?;
    let output = output.unwrap_or_else(|| {
        Path::new(&source)
            .file_stem()
            .and_then(OsStr::to_str)
            .map_or_else(|| "a.o".to_string(), |s| format!("{s}.o"))
    });
    Some(ParsedCall {
        source,
        output,
        depfile,
        dep_target,
        hide_symbols: saw_hide_define && saw_visibility_hidden,
        include_dirs,
    })
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn has_tree_sitter_parser_header(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 4096];
    let Ok(n) = f.read(&mut buf) else {
        return false;
    };
    let head = &buf[..n];
    contains_bytes(head, b"tree_sitter/parser.h") && contains_bytes(head, b"LANGUAGE_VERSION")
}

struct CompileReq<'a> {
    sock_os: &'a OsStr,
    cwd_str: &'a str,
    source: &'a str,
    output: &'a str,
    depfile: &'a str,
    dep_target: &'a str,
    hide_symbols: bool,
    include_dirs: &'a [String],
}

fn send_compile_request(req: &CompileReq<'_>) -> bool {
    let sock = PathBuf::from(req.sock_os);
    if !ensure_daemon_running(&sock) {
        return false;
    }
    let mut tok_os = req.sock_os.to_os_string();
    tok_os.push(".token");
    let Ok(tok_raw) = std::fs::read_to_string(PathBuf::from(tok_os)) else {
        return false;
    };
    let token = tok_raw.trim();
    if token.is_empty() {
        return false;
    }

    let hide = if req.hide_symbols { "1" } else { "0" };
    let mut payload = Vec::with_capacity(256);
    for f in [
        PROTO_MAGIC,
        token,
        "COMPILE",
        req.cwd_str,
        req.source,
        req.output,
        req.depfile,
        req.dep_target,
        hide,
    ] {
        if f.contains('\0') {
            return false;
        }
        payload.extend_from_slice(f.as_bytes());
        payload.push(0);
    }
    for inc in req.include_dirs {
        if inc.contains('\0') {
            return false;
        }
        payload.extend_from_slice(inc.as_bytes());
        payload.push(0);
    }
    if payload.len() > MAX_FRAME_BYTES {
        return false;
    }

    let Ok(mut stream) = UnixStream::connect(&sock) else {
        return false;
    };
    let timeout = Duration::from_secs(60);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    if stream.write_all(&(payload.len() as u32).to_le_bytes()).is_err()
        || stream.write_all(&payload).is_err()
    {
        return false;
    }
    let mut rlen = [0u8; 4];
    if stream.read_exact(&mut rlen).is_err() {
        return false;
    }
    let n = u32::from_le_bytes(rlen) as usize;
    if !(3..=MAX_FRAME_BYTES).contains(&n) {
        return false;
    }
    let mut rbuf = vec![0u8; n];
    if stream.read_exact(&mut rbuf).is_err() {
        return false;
    }
    rbuf.starts_with(b"OK\0")
}

/// Attempts direct compilation through the resident `metal-tscc` Unix socket.
/// Returns `true` iff the daemon produced the `.o` cleanly (caller should exit 0).
pub(crate) fn try_direct_metal_tscc(driver: &str, args: &[OsString]) -> bool {
    if metal_disabled_by_env() {
        return false;
    }
    let Some(sock_os) = std::env::var_os(ENV_CC_METAL_SOCK).filter(|v| !v.is_empty()) else {
        return false;
    };
    let Some(parsed) = parse_c_compile(driver, args) else {
        return false;
    };
    let Ok(cwd) = std::env::current_dir() else {
        return false;
    };
    let Some(cwd_str) = cwd.to_str() else {
        return false;
    };
    if !has_tree_sitter_parser_header(&cwd.join(&parsed.source)) {
        return false;
    }
    send_compile_request(&CompileReq {
        sock_os: &sock_os,
        cwd_str,
        source: &parsed.source,
        output: &parsed.output,
        depfile: &parsed.depfile,
        dep_target: &parsed.dep_target,
        hide_symbols: parsed.hide_symbols,
        include_dirs: &parsed.include_dirs,
    })
}

/// Accelerates combined `-shared` compile+link invocations (e.g. Helix's `helix-loader`,
/// which runs `c++ -fPIC -shared ... -xc -std=c11 parser.c -o grammar.so`) by compiling
/// `parser.c` on the resident `metal-tscc` Metal GPU daemon into a temporary `.o` and
/// letting the real compiler link it (alongside any `scanner.c`/`scanner.o`).
///
/// Returns `Some(exit_code)` when handled, or `None` to fail closed to the real compiler.
pub(crate) fn try_shared_metal_tscc(
    real: &Path,
    args: &[OsString],
    path_override: Option<&OsStr>,
    sdkroot_override: Option<&OsStr>,
) -> Option<i32> {
    if metal_disabled_by_env() {
        return None;
    }
    let sock_os = std::env::var_os(ENV_CC_METAL_SOCK).filter(|v| !v.is_empty())?;
    let Ok(cwd) = std::env::current_dir() else {
        return None;
    };
    let cwd_str = cwd.to_str()?;

    let mut saw_shared = false;
    let mut saw_hide_define = false;
    let mut saw_visibility_hidden = false;
    let mut include_dirs: Vec<String> = Vec::new();
    let mut parser_idx: Option<usize> = None;

    let mut i = 0usize;
    while i < args.len() {
        let word = args[i].to_str()?;
        match word {
            "-shared" | "-dynamiclib" => {
                saw_shared = true;
                i += 1;
                continue;
            }
            "-c" | "-E" | "-S" | "-M" | "-MM" | "-U" | "-include" | "-imacros" | "-flto"
            | "-Xclang" | "-nostdinc" | "-undef" => return None,
            "-arch" => {
                if args.get(i + 1)?.to_str()? != "arm64" {
                    return None;
                }
                i += 2;
                continue;
            }
            "-target" => {
                if !is_native_apple_arm64_target(args.get(i + 1)?.to_str()?) {
                    return None;
                }
                i += 2;
                continue;
            }
            "-I" | "-iquote" | "-isystem" => {
                include_dirs.push(args.get(i + 1)?.to_str()?.to_string());
                i += 2;
                continue;
            }
            "-D" => {
                let val = args.get(i + 1)?.to_str()?;
                if !is_benign_define(val) {
                    return None;
                }
                if val == "TREE_SITTER_HIDE_SYMBOLS" || val.starts_with("TREE_SITTER_HIDE_SYMBOLS=") {
                    saw_hide_define = true;
                }
                i += 2;
                continue;
            }
            "-o" | "-x" | "-isysroot" | "--sysroot" | "-iframework" | "-idirafter" | "--param" | "-B"
            | "-MF" | "-MT" | "-MQ" => {
                i += 2;
                continue;
            }
            _ => {}
        }
        if let Some(inc) = word.strip_prefix("-I")
            && !inc.is_empty()
        {
            include_dirs.push(inc.to_string());
        } else if let Some(triple) = word.strip_prefix("--target=") {
            if !is_native_apple_arm64_target(triple) {
                return None;
            }
        } else if let Some(def) = word.strip_prefix("-D") {
            if !is_benign_define(def) {
                return None;
            }
            if def == "TREE_SITTER_HIDE_SYMBOLS" || def.starts_with("TREE_SITTER_HIDE_SYMBOLS=") {
                saw_hide_define = true;
            }
        } else if word == "-fvisibility=hidden" {
            saw_visibility_hidden = true;
        } else if word.starts_with("-U")
            || word.starts_with("-flto=")
            || word.starts_with("-fsanitize=")
            || word.starts_with("-fprofile-")
            || word.starts_with("-save-temps")
            || word.starts_with("-m32")
            || word.starts_with("-march=")
            || word.starts_with('@')
        {
            return None;
        } else if !word.starts_with('-')
            && word.ends_with(".c")
            && has_tree_sitter_parser_header(&cwd.join(word))
        {
            if parser_idx.is_some() {
                return None;
            }
            parser_idx = Some(i);
        }
        i += 1;
    }

    if !saw_shared {
        return None;
    }
    let p_idx = parser_idx?;
    let parser_src = args[p_idx].to_str()?;

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let tmp_obj = std::env::temp_dir().join(format!("wz-tscc-{}-{nanos:09}.o", std::process::id()));
    let tmp_obj_str = tmp_obj.to_str()?;

    if !send_compile_request(&CompileReq {
        sock_os: &sock_os,
        cwd_str,
        source: parser_src,
        output: tmp_obj_str,
        depfile: "",
        dep_target: "",
        hide_symbols: saw_hide_define && saw_visibility_hidden,
        include_dirs: &include_dirs,
    }) {
        let _ = std::fs::remove_file(&tmp_obj);
        return None;
    }

    // Rewrite args: replace `parser.c` (and any immediately preceding `-xc`/`-std=...`
    // that only scoped `parser.c`) with `-x none <tmp_obj>`.
    let mut link_args: Vec<OsString> = Vec::with_capacity(args.len() + 2);
    let mut j = 0usize;
    while j < args.len() {
        if j == p_idx {
            link_args.push(OsString::from("-x"));
            link_args.push(OsString::from("none"));
            link_args.push(tmp_obj.as_os_str().to_os_string());
        } else {
            link_args.push(args[j].clone());
        }
        j += 1;
    }

    let mut cmd = std::process::Command::new(real);
    cmd.args(&link_args);
    if let Some(p) = path_override {
        cmd.env("PATH", p);
    }
    if let Some(s) = sdkroot_override {
        cmd.env("SDKROOT", s);
    }
    let status = cmd.status();
    let _ = std::fs::remove_file(&tmp_obj);
    match status {
        Ok(st) => Some(st.code().unwrap_or(1)),
        Err(_) => None,
    }
}
