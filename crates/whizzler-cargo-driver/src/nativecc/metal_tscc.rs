//! Apple Silicon Metal `tree-sitter` `parser.c` acceleration hook (default on; `WHIZZLER_CC_METAL=0` disables).
//!
//! Lazily starts a resident owner-private `AF_UNIX` `metal-tscc` daemon on the first
//! eligible `tree-sitter` `parser.c` cache miss and routes compiles over the `WZTS1`
//! protocol. Any unsupported flag, non-tree-sitter source, cross-target compile, or
//! daemon failure fails closed to the real host C compiler without modifying the output file.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::nativecc::argscan::{CcLang, CcLine};
use crate::nativecc::workbench::{self, CcCall, Ran, Readied};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const PROTO_MAGIC: &str = "WZTS1";
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const MAX_FRAME_BYTES: usize = 1024 * 1024;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const DAEMON_IDLE_SECS: &str = "300";

/// True when `metal-tscc` acceleration is supported on this host and not disabled via `WHIZZLER_CC_METAL=0`.
#[inline]
pub(crate) fn is_enabled(env: &ConductorEnv) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && wz_runtime::conductor::env_registry::default_on_flag_is_on(env.get(names::CC_METAL))
}

/// Locates the `metal-tscc` binary from `WHIZZLER_CC_METAL_BIN`, a path value in
/// `WHIZZLER_CC_METAL`, a sibling of `self_exe`, or `<home>/bin/metal-tscc`.
pub(crate) fn resolve_metal_tscc_bin(
    self_exe: &Path,
    home: &Path,
    env: &ConductorEnv,
) -> Option<PathBuf> {
    if let Some(explicit) = env.present_value(names::CC_METAL_BIN) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
        return None;
    }
    if let Some(raw) = env.text(names::CC_METAL)
        && (raw.contains('/') || raw.contains('\\'))
    {
        let p = PathBuf::from(raw.trim());
        if p.is_file() {
            return Some(p);
        }
        return None;
    }
    if let Some(dir) = self_exe.parent() {
        let sibling = dir.join("metal-tscc");
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    let home_bin = home.join("bin").join("metal-tscc");
    if home_bin.is_file() {
        return Some(home_bin);
    }
    None
}

/// Extracted compile parameters validated for fail-closed `metal-tscc` dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MetalCompileSpec {
    pub(crate) hide_symbols: bool,
    pub(crate) dep_target: Option<String>,
    pub(crate) include_dirs: Vec<String>,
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

/// Validates compiler flags and extracts include dirs / visibility / dep-target.
/// Returns `None` (fail closed to host `clang`) on any unsupported or cross-target flag.
pub(crate) fn extract_metal_spec(
    args: &[OsString],
    extra: &[OsString],
    line: &CcLine,
) -> Option<MetalCompileSpec> {
    if line.lang != CcLang::C || !line.forced.is_empty() {
        return None;
    }
    let mut saw_hide_define = false;
    let mut saw_visibility_hidden = false;
    let mut dep_target: Option<String> = None;
    let mut include_dirs: Vec<String> = Vec::new();

    let combined: Vec<&OsString> = args.iter().chain(extra.iter()).collect();
    let mut i = 0usize;
    while i < combined.len() {
        let word = combined[i].to_str()?;
        match word {
            "-E" | "-S" | "-M" | "-MM" | "-flto" | "-Xclang" | "-nostdinc" | "-undef" => return None,
            "-arch" => {
                let val = combined.get(i + 1)?.to_str()?;
                if val != "arm64" {
                    return None;
                }
                i += 2;
                continue;
            }
            "-target" => {
                let val = combined.get(i + 1)?.to_str()?;
                if !is_native_apple_arm64_target(val) {
                    return None;
                }
                i += 2;
                continue;
            }
            "-I" | "-iquote" | "-isystem" => {
                let val = combined.get(i + 1)?.to_str()?;
                include_dirs.push(val.to_string());
                i += 2;
                continue;
            }
            "-D" => {
                let val = combined.get(i + 1)?.to_str()?;
                if !is_benign_define(val) {
                    return None;
                }
                if val == "TREE_SITTER_HIDE_SYMBOLS" || val.starts_with("TREE_SITTER_HIDE_SYMBOLS=") {
                    saw_hide_define = true;
                }
                i += 2;
                continue;
            }
            "-U" => return None,
            "-MT" | "-MQ" => {
                let val = combined.get(i + 1)?.to_str()?;
                dep_target = Some(val.to_string());
                i += 2;
                continue;
            }
            "-o" | "-MF" | "-isysroot" | "-x" | "-iframework" | "--sysroot" | "-idirafter" | "--param" | "-B" => {
                i += 2;
                continue;
            }
            _ => {}
        }
        if let Some(triple) = word.strip_prefix("--target=") {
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
        } else if word.starts_with("-U")
            || word.starts_with("-flto=")
            || word.starts_with("-fsanitize=")
            || word.starts_with("-fprofile-")
            || word.starts_with("-save-temps")
            || word.starts_with("-Wp,")
            || word.starts_with("-Wa,")
            || word.starts_with("-include-pch")
            || word.starts_with("-m32")
            || word.starts_with("-march=")
        {
            return None;
        } else if word == "-fvisibility=hidden" {
            saw_visibility_hidden = true;
        } else if let Some(inc) = word.strip_prefix("-I") {
            if !inc.is_empty() {
                include_dirs.push(inc.to_string());
            }
        } else if let Some(inc) = word.strip_prefix("-iquote") {
            if !inc.is_empty() {
                include_dirs.push(inc.to_string());
            }
        } else if let Some(inc) = word.strip_prefix("-isystem")
            && !inc.is_empty()
        {
            include_dirs.push(inc.to_string());
        }
        i += 1;
    }

    Some(MetalCompileSpec {
        hide_symbols: saw_hide_define && saw_visibility_hidden,
        dep_target,
        include_dirs,
    })
}

/// Fast `< 5 µs` check that `source_path` is a generated tree-sitter `parser.c`
/// (contains both `tree_sitter/parser.h` and `LANGUAGE_VERSION` in the first 4 KiB,
/// immediately skipping `scanner.c` without a daemon round-trip).
pub(crate) fn has_tree_sitter_parser_header(source_path: &Path) -> bool {
    use std::io::Read as _;
    let Ok(mut f) = std::fs::File::open(source_path) else {
        return false;
    };
    let mut buf = [0u8; 4096];
    let Ok(n) = f.read(&mut buf) else {
        return false;
    };
    let head = &buf[..n];
    memchr::memmem::find(head, b"tree_sitter/parser.h").is_some()
        && memchr::memmem::find(head, b"LANGUAGE_VERSION").is_some()
}

/// Resolves the `metal-tscc` executable and deterministic socket path without eagerly
/// spawning the daemon (lazy startup happens on the first eligible `tree-sitter` `parser.c`
/// so pure-Rust and regular C builds incur zero daemon/Metal overhead).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn prepare_env(
    home: &Path,
    self_exe: &Path,
    env: &ConductorEnv,
) -> Option<(PathBuf, PathBuf)> {
    if !is_enabled(env) {
        return None;
    }
    let exe = resolve_metal_tscc_bin(self_exe, home, env)?;
    let sock = socket_path_for(home, &exe);
    Some((sock, exe))
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn prepare_env(
    _home: &Path,
    _self_exe: &Path,
    _env: &ConductorEnv,
) -> Option<(PathBuf, PathBuf)> {
    None
}

/// Shuts down any resident `metal-tscc` daemon tracked under `home` (called by `whizzler pool shutdown`).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn shutdown_daemons(home: &Path) -> usize {
    let mut stopped = 0usize;
    let run_dir = home.join("run");
    if let Ok(entries) = std::fs::read_dir(&run_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("metal-tscc-") && n.ends_with(".sock"))
                && send_simple_op(&p, "SHUTDOWN")
            {
                stopped += 1;
            }
        }
    }
    let active_file = run_dir.join("metal-tscc.active");
    if let Ok(text) = std::fs::read_to_string(&active_file) {
        for line in text.lines() {
            let p = Path::new(line.trim());
            if !p.as_os_str().is_empty() && send_simple_op(p, "SHUTDOWN") {
                stopped += 1;
            }
        }
        let _ = std::fs::remove_file(&active_file);
    }
    stopped
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn shutdown_daemons(_home: &Path) -> usize {
    0
}

/// Compiles a C cache miss: tries the resident Apple Silicon `metal-tscc` daemon first
/// when `WHIZZLER_CC_METAL=1` and the unit is an eligible `tree-sitter` `parser.c`,
/// failing closed transparently to `spawn_true_compiler` (`clang`) on any mismatch or error.
pub(crate) fn compile_miss(
    call: &CcCall,
    ready: &Readied,
    extra: &[OsString],
    own_depfile: Option<&Path>,
) -> std::io::Result<Ran> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Some(ran) = try_compile_via_metal(call, ready, extra, own_depfile) {
        return Ok(ran);
    }
    let _ = (ready, own_depfile);
    workbench::spawn_true_compiler(call, extra)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn try_compile_via_metal(
    call: &CcCall,
    ready: &Readied,
    extra: &[OsString],
    own_depfile: Option<&Path>,
) -> Option<Ran> {
    use std::os::unix::process::ExitStatusExt as _;

    if !is_enabled(&call.env) {
        return None;
    }
    let spec = extract_metal_spec(&call.args, extra, &ready.line)?;
    let source_path = call.cwd.join(&ready.line.source);
    if !has_tree_sitter_parser_header(&source_path) {
        return None;
    }

    let sock = resolve_or_start_socket(&call.env)?;
    let depfile_str = own_depfile
        .map(|p| p.to_string_lossy().into_owned())
        .or_else(|| ready.line.depfile.clone())
        .unwrap_or_default();
    let dep_target = spec.dep_target.unwrap_or_default();
    let cwd_str = call.cwd.to_str()?;
    let hide_flag = if spec.hide_symbols { "1" } else { "0" };

    let mut fields: Vec<&str> = Vec::with_capacity(9 + spec.include_dirs.len());
    fields.push(PROTO_MAGIC);
    let token = read_token(&sock)?;
    fields.push(&token);
    fields.push("COMPILE");
    fields.push(cwd_str);
    fields.push(&ready.line.source);
    fields.push(&ready.line.object);
    fields.push(&depfile_str);
    fields.push(&dep_target);
    fields.push(hide_flag);
    for inc in &spec.include_dirs {
        fields.push(inc.as_str());
    }

    match send_frame(&sock, &fields, std::time::Duration::from_secs(60)) {
        Ok(resp) if resp.first().map(String::as_str) == Some("OK") => {
            super::murmur_to_session(&call.env, &ready.line.source, "metal-tscc GPU hit");
            Some(Ran {
                status: std::process::ExitStatus::from_raw(0),
                stdout: Vec::new(),
                stderr: Vec::new(),
            })
        }
        Ok(resp) => {
            let reason = resp.get(1).map(String::as_str).unwrap_or("fallback");
            super::murmur_to_session(&call.env, &ready.line.source, &format!("metal-tscc fallback ({reason})"));
            None
        }
        Err(err) => {
            super::murmur_to_session(&call.env, &ready.line.source, &format!("metal-tscc fallback ({err})"));
            None
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn resolve_or_start_socket(env: &ConductorEnv) -> Option<PathBuf> {
    if let Some(sock) = env.present_value(names::CC_METAL_SOCK) {
        let p = PathBuf::from(sock);
        if p.exists() && token_path(&p).is_file() {
            return Some(p);
        }
    }
    let home = env
        .present_value(names::HOME)
        .map(PathBuf::from)
        .unwrap_or_else(whizzler_depot::home_base);
    let exe = env
        .present_value(names::CC_METAL_EXE)
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let self_exe = std::env::current_exe().unwrap_or_default();
            resolve_metal_tscc_bin(&self_exe, &home, env)
        })?;
    ensure_daemon(&home, &exe)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn socket_path_for(home: &Path, exe: &Path) -> PathBuf {
    use std::os::unix::fs::MetadataExt as _;
    let canon = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let mut h = blake3::Hasher::new();
    h.update(canon.as_os_str().as_encoded_bytes());
    if let Ok(m) = std::fs::metadata(&canon) {
        h.update(&m.len().to_le_bytes());
        h.update(&m.mtime().to_le_bytes());
        h.update(&m.mtime_nsec().to_le_bytes());
    }
    let tag = &h.finalize().to_hex()[..12];
    let preferred = home.join("run").join(format!("metal-tscc-{tag}.sock"));
    // macOS sockaddr_un.sun_path is strictly 104 bytes including NUL.
    if preferred.as_os_str().as_encoded_bytes().len() < 96 {
        preferred
    } else {
        let uid = unsafe { libc::getuid() };
        let mut h2 = blake3::Hasher::new();
        h2.update(home.as_os_str().as_encoded_bytes());
        h2.update(tag.as_bytes());
        let short = &h2.finalize().to_hex()[..12];
        PathBuf::from(format!("/tmp/wz-tscc-{uid}-{short}.sock"))
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn token_path(sock: &Path) -> PathBuf {
    let mut os = sock.as_os_str().to_os_string();
    os.push(".token");
    PathBuf::from(os)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn read_token(sock: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(token_path(sock)).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn ensure_daemon(home: &Path, exe: &Path) -> Option<PathBuf> {
    use std::os::unix::io::AsRawFd as _;
    use std::os::unix::process::CommandExt as _;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let sock = socket_path_for(home, exe);
    if send_simple_op(&sock, "PING") {
        return Some(sock);
    }

    let run_dir = home.join("run");
    let _ = whizzler_depot::mint_owner_dirs(&run_dir);
    let cache_dir = home.join("cache");
    let _ = whizzler_depot::mint_owner_dirs(&cache_dir);

    let lock_path = run_dir.join("metal-tscc-start.lock");
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .ok()?;
    let _ = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX) };

    if send_simple_op(&sock, "PING") {
        return Some(sock);
    }

    let mut cmd = Command::new(exe);
    cmd.args([
        "--daemon",
        "--socket",
        sock.to_str()?,
        "--idle-secs",
        DAEMON_IDLE_SECS,
        "--cache-dir",
        cache_dir.to_str()?,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    unsafe {
        cmd.pre_exec(|| {
            let _ = libc::setsid();
            Ok(())
        });
    }
    let _child = cmd.spawn().ok()?;

    // Record fallback /tmp sockets so `whizzler pool shutdown` can stop them cleanly.
    if !sock.starts_with(&run_dir) {
        let active_file = run_dir.join("metal-tscc.active");
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(active_file)
            .and_then(|mut f| {
                use std::io::Write as _;
                writeln!(f, "{}", sock.display())
            });
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if send_simple_op(&sock, "PING") {
            return Some(sock);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    None
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn send_simple_op(sock: &Path, op: &str) -> bool {
    let Some(token) = read_token(sock) else {
        return false;
    };
    send_frame(sock, &[PROTO_MAGIC, &token, op], std::time::Duration::from_millis(200))
        .is_ok_and(|resp| resp.first().map(String::as_str) == Some("OK"))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn send_frame(sock: &Path, fields: &[&str], timeout: std::time::Duration) -> Result<Vec<String>, String> {
    use std::io::{Read as _, Write as _};
    use std::os::unix::net::UnixStream;

    let mut payload = Vec::new();
    for f in fields {
        if f.contains('\0') {
            return Err("NUL byte in request field".into());
        }
        payload.extend_from_slice(f.as_bytes());
        payload.push(0);
    }
    if payload.len() > MAX_FRAME_BYTES {
        return Err("request frame too large".into());
    }
    let mut stream = UnixStream::connect(sock).map_err(|e| format!("connect: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let len_le = (payload.len() as u32).to_le_bytes();
    stream.write_all(&len_le).map_err(|e| format!("write len: {e}"))?;
    stream.write_all(&payload).map_err(|e| format!("write body: {e}"))?;

    let mut rlen = [0u8; 4];
    stream.read_exact(&mut rlen).map_err(|e| format!("read len: {e}"))?;
    let n = u32::from_le_bytes(rlen) as usize;
    if n == 0 || n > MAX_FRAME_BYTES {
        return Err(format!("invalid response frame size {n}"));
    }
    let mut rbuf = vec![0u8; n];
    stream.read_exact(&mut rbuf).map_err(|e| format!("read body: {e}"))?;
    let mut out = Vec::new();
    for part in rbuf.split(|&b| b == 0) {
        if part.is_empty() && out.len() * 2 > rbuf.len() {
            break;
        }
        out.push(String::from_utf8_lossy(part).into_owned());
    }
    if rbuf.last() == Some(&0) {
        out.pop();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nativecc::argscan::read_cc_line;

    fn os(words: &[&str]) -> Vec<OsString> {
        words.iter().map(OsString::from).collect()
    }

    #[test]
    fn metal_spec_accepts_typical_tree_sitter_cc_rs_flags() {
        let args = os(&[
            "-O0",
            "-ffunction-sections",
            "-fdata-sections",
            "-fPIC",
            "-gdwarf-2",
            "-fno-omit-frame-pointer",
            "-arch",
            "arm64",
            "--target=arm64-apple-darwin",
            "-mmacosx-version-min=11.0",
            "-I",
            "src",
            "-Wall",
            "-Wextra",
            "-std=c11",
            "-Wno-unused-parameter",
            "-o",
            "out/parser.o",
            "-c",
            "src/parser.c",
        ]);
        let line = read_cc_line("cc", &args).unwrap();
        let spec = extract_metal_spec(&args, &[], &line).expect("eligible");
        assert!(!spec.hide_symbols);
        assert_eq!(spec.include_dirs, vec!["src"]);
    }

    #[test]
    fn metal_spec_tracks_hide_symbols_and_rejects_cross_arch_or_custom_defines() {
        let args_hide = os(&[
            "-DTREE_SITTER_HIDE_SYMBOLS",
            "-fvisibility=hidden",
            "-Isrc",
            "-c",
            "src/parser.c",
            "-o",
            "parser.o",
        ]);
        let line_hide = read_cc_line("cc", &args_hide).unwrap();
        let spec = extract_metal_spec(&args_hide, &[], &line_hide).expect("eligible");
        assert!(spec.hide_symbols);
        assert_eq!(spec.include_dirs, vec!["src"]);

        // Cross-arch must fail closed.
        let args_x86 = os(&["-arch", "x86_64", "-c", "src/parser.c", "-o", "parser.o"]);
        let line_x86 = read_cc_line("cc", &args_x86).unwrap();
        assert!(extract_metal_spec(&args_x86, &[], &line_x86).is_none());

        // Custom -D macro must fail closed.
        let args_def = os(&["-DFOO=1", "-c", "src/parser.c", "-o", "parser.o"]);
        let line_def = read_cc_line("cc", &args_def).unwrap();
        assert!(extract_metal_spec(&args_def, &[], &line_def).is_none());
    }

    #[test]
    fn metal_is_default_on_and_opt_out_with_zero() {
        let env_of = |pairs: &[(&str, &str)]| {
            ConductorEnv::seeded_with(
                pairs
                    .iter()
                    .map(|(k, v)| (OsString::from(k), OsString::from(v))),
            )
        };
        let expected_default = cfg!(all(target_os = "macos", target_arch = "aarch64"));
        assert_eq!(is_enabled(&env_of(&[])), expected_default);
        assert_eq!(is_enabled(&env_of(&[("WHIZZLER_CC_METAL", "")])), expected_default);
        assert_eq!(is_enabled(&env_of(&[("WHIZZLER_CC_METAL", "1")])), expected_default);
        assert!(!is_enabled(&env_of(&[("WHIZZLER_CC_METAL", "0")])));
    }

    #[test]
    fn tree_sitter_header_prefilter_distinguishes_parser_from_scanner() {
        let dir = std::env::temp_dir().join(format!("wz-metal-tscc-pre-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let parser = dir.join("parser.c");
        let scanner = dir.join("scanner.c");
        std::fs::write(&parser, "#include \"tree_sitter/parser.h\"\n#define LANGUAGE_VERSION 14\n").unwrap();
        std::fs::write(&scanner, "#include \"tree_sitter/parser.h\"\nvoid *create(void) { return 0; }\n").unwrap();
        assert!(has_tree_sitter_parser_header(&parser));
        assert!(!has_tree_sitter_parser_header(&scanner));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
