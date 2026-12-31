//! Single-threaded Unix `--zygote` fork-server for `whizzlerd-v2`.
//!
//! Loads `libwhizzler_core`, enables daemon mode, and warms `global_rmeta_cache()` with
//! sysroot `.rlib` `PROT_READ | MAP_SHARED` mappings while strictly single-threaded,
//! then forks `1..=32` isolated worker daemons sharing those immutable pages.

use std::ffi::OsStr;

#[cfg(any(unix, test))]
use std::collections::HashSet;
#[cfg(any(unix, test))]
use std::fs;
#[cfg(any(unix, test))]
use std::path::PathBuf;

#[cfg(any(unix, test))]
const MIN_SPAWNS: usize = 1;
#[cfg(any(unix, test))]
const MAX_SPAWNS: usize = 32;
#[cfg(any(unix, test))]
const MAX_ERR_REASON_BYTES: usize = 256;
#[cfg(any(unix, test))]
const PRELOAD_PREFIXES: &[&str] = &["libcore-", "libstd-", "liballoc-", "libproc_macro-"];

/// Dispatches `--zygote` mode when `argv[1] == "--zygote"` before any thread is spawned.
pub(super) fn maybe_run_from_args() {
    if std::env::args_os().nth(1).as_deref() != Some(OsStr::new("--zygote")) {
        return;
    }
    #[cfg(not(unix))]
    {
        eprintln!("whizzlerd-v2: --zygote is only supported on Unix");
        std::process::exit(2);
    }
    #[cfg(unix)]
    {
        let code = unix_impl::run_zygote_cli();
        std::process::exit(code);
    }
}

#[cfg(any(unix, test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct SpawnSpec {
    socket_path: PathBuf,
    idle_secs: u64,
}

#[cfg(any(unix, test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct ZygoteConfig {
    preload_dirs: Vec<PathBuf>,
    spawns: Vec<SpawnSpec>,
}

#[cfg(any(unix, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChildReport {
    Ok(usize),
    Err(usize),
}

#[cfg(any(unix, test))]
fn parse_zygote_args_from<I, S>(args: I) -> Result<ZygoteConfig, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let mut iter = args.into_iter();
    let mut preload_dirs: Vec<PathBuf> = Vec::new();
    let mut spawns: Vec<SpawnSpec> = Vec::new();

    while let Some(arg) = iter.next() {
        match arg.as_ref().to_str() {
            Some("--preload-dir") => {
                let dir = iter
                    .next()
                    .ok_or_else(|| "--preload-dir requires a directory path".to_string())?;
                if dir.as_ref().is_empty() {
                    return Err("--preload-dir requires a non-empty directory path".to_string());
                }
                let path = PathBuf::from(dir.as_ref());
                if !preload_dirs.contains(&path) {
                    preload_dirs.push(path);
                }
            }
            Some("--spawn") => {
                let sock = iter
                    .next()
                    .ok_or_else(|| "--spawn requires <socket> <idle_secs>".to_string())?;
                if sock.as_ref().is_empty() {
                    return Err("--spawn socket path must be non-empty".to_string());
                }
                let idle_os = iter
                    .next()
                    .ok_or_else(|| "--spawn requires <socket> <idle_secs>".to_string())?;
                let idle_raw = idle_os
                    .as_ref()
                    .to_str()
                    .ok_or_else(|| "invalid --spawn idle_secs: non-UTF-8 integer".to_string())?;
                let idle_secs = idle_raw
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --spawn idle_secs `{idle_raw}`: {e}"))?;
                if idle_secs < 1 {
                    return Err("invalid --spawn idle_secs `0`: must be >= 1".to_string());
                }
                spawns.push(SpawnSpec {
                    socket_path: PathBuf::from(sock.as_ref()),
                    idle_secs,
                });
            }
            _ => {
                return Err(format!(
                    "unknown --zygote argument `{}`",
                    arg.as_ref().to_string_lossy()
                ));
            }
        }
    }

    if spawns.len() < MIN_SPAWNS {
        return Err("--zygote requires at least one --spawn <socket> <idle_secs>".to_string());
    }
    if spawns.len() > MAX_SPAWNS {
        return Err(format!(
            "--zygote supports at most {MAX_SPAWNS} --spawn entries (got {})",
            spawns.len()
        ));
    }
    Ok(ZygoteConfig {
        preload_dirs,
        spawns,
    })
}

/// Computes the preload byte cap (`3/4` of `RmetaCache` budget) from `WHIZZLER_RMETA_CACHE_MB`,
/// matching `RmetaCache::new()`'s parsing and `DEFAULT_MAX_BYTES` fallback.
#[cfg(any(unix, test))]
fn compute_preload_byte_cap(raw_env: Option<&str>) -> usize {
    let max_bytes = raw_env
        .and_then(|v| v.trim().parse::<usize>().ok())
        .and_then(|mb| mb.checked_mul(1024 * 1024))
        .unwrap_or(wz_runtime::rmeta_cache::DEFAULT_MAX_BYTES);
    (max_bytes / 4).saturating_mul(3) + ((max_bytes % 4) * 3) / 4
}

/// Discovers sysroot `.rlib` candidates across `dirs` in priority order
/// (`libcore-`, `libstd-`, `liballoc-`, `libproc_macro-`), sorted deterministically
/// within each prefix.
#[cfg(any(unix, test))]
fn discover_preload_rlibs(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut buckets: [Vec<PathBuf>; PRELOAD_PREFIXES.len()] = std::array::from_fn(|_| Vec::new());
    let mut seen: HashSet<PathBuf> = HashSet::new();

    for dir in dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.ends_with(".rlib") {
                continue;
            }
            let Some(bucket_idx) = PRELOAD_PREFIXES.iter().position(|pfx| name.starts_with(pfx))
            else {
                continue;
            };
            if !fs::metadata(&path).is_ok_and(|m| m.is_file()) {
                continue;
            }
            let key = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if seen.insert(key) {
                buckets[bucket_idx].push(path);
            }
        }
    }

    let mut out = Vec::new();
    for bucket in &mut buckets {
        bucket.sort();
        out.append(bucket);
    }
    out
}

#[cfg(any(unix, test))]
fn sanitize_err_reason(reason: &str) -> String {
    let mut out = String::new();
    let mut prev_space = true;
    for ch in reason.chars() {
        let mapped = if ch == '\r' || ch == '\n' || ch == '\0' || ch.is_control() {
            ' '
        } else {
            ch
        };
        if mapped.is_whitespace() {
            if !prev_space && out.len() < MAX_ERR_REASON_BYTES {
                out.push(' ');
                prev_space = true;
            }
            continue;
        }
        if out.len() + mapped.len_utf8() > MAX_ERR_REASON_BYTES {
            break;
        }
        out.push(mapped);
        prev_space = false;
    }
    let trimmed = out.trim_end();
    if trimmed.is_empty() {
        "unknown error".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(any(unix, test))]
fn parse_child_report_line(line: &str) -> Option<ChildReport> {
    if let Some(rest) = line.strip_prefix("OK ") {
        let mut parts = rest.split_whitespace();
        let idx = parts.next()?.parse::<usize>().ok()?;
        let _pid = parts.next()?.parse::<u32>().ok()?;
        return Some(ChildReport::Ok(idx));
    }
    if let Some(rest) = line.strip_prefix("ERR ") {
        let idx = rest.split_whitespace().next()?.parse::<usize>().ok()?;
        return Some(ChildReport::Err(idx));
    }
    None
}

#[cfg(unix)]
mod unix_impl {
    use std::fs;
    use std::io::{self, Write};
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixListener;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    use super::{
        ChildReport, SpawnSpec, compute_preload_byte_cap, discover_preload_rlibs,
        parse_child_report_line, parse_zygote_args_from, sanitize_err_reason,
    };

    const CHILD_READY_TIMEOUT: Duration = Duration::from_secs(10);

    #[inline]
    fn touch_first_page(bytes: &[u8]) {
        if let Some(&first) = bytes.first() {
            std::hint::black_box(first);
        }
    }

    fn preload_sysroot_rlibs(dirs: &[PathBuf]) {
        if dirs.is_empty() {
            return;
        }
        let raw_env = std::env::var("WHIZZLER_RMETA_CACHE_MB").ok();
        let byte_cap = compute_preload_byte_cap(raw_env.as_deref());
        if byte_cap == 0 {
            return;
        }
        let candidates = discover_preload_rlibs(dirs);
        if candidates.is_empty() {
            return;
        }
        let cache = rustc_codegen_whizzler_v2::rmeta_loader::global_rmeta_cache();
        let mut preloaded_bytes = 0usize;
        for path in candidates {
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            let Ok(file_len) = usize::try_from(meta.len()) else {
                continue;
            };
            if file_len == 0 || preloaded_bytes.saturating_add(file_len) > byte_cap {
                continue;
            }
            if let Ok(slice) = cache.get_or_load(&path) {
                preloaded_bytes = preloaded_bytes.saturating_add(slice.len());
                if let Ok(rmeta) =
                    rustc_codegen_whizzler_v2::rmeta_loader::extract_rlib_metadata_slice(
                        &path,
                        slice.as_bytes(),
                    )
                {
                    touch_first_page(rmeta);
                } else {
                    touch_first_page(slice.as_bytes());
                }
            }
        }
    }

    fn set_cloexec(fd: libc::c_int) -> io::Result<()> {
        // SAFETY: `fd` is a valid open file descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a valid open file descriptor.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn set_nonblocking(fd: libc::c_int) -> io::Result<()> {
        // SAFETY: `fd` is a valid open file descriptor.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a valid open file descriptor.
        if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn ensure_fd_above_stdio(fd: &mut libc::c_int) -> io::Result<()> {
        if *fd > 2 {
            return Ok(());
        }
        // SAFETY: `*fd` is an open descriptor; `F_DUPFD` allocates the lowest free fd >= 3.
        let new_fd = unsafe { libc::fcntl(*fd, libc::F_DUPFD, 3 as libc::c_int) };
        if new_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        if let Err(err) = set_cloexec(new_fd) {
            // SAFETY: `new_fd` is owned here and failed setup.
            unsafe {
                libc::close(new_fd);
            }
            return Err(err);
        }
        // SAFETY: `*fd` was duplicated onto `new_fd` with `FD_CLOEXEC`.
        unsafe {
            libc::close(*fd);
        }
        *fd = new_fd;
        Ok(())
    }

    fn create_cloexec_pipe() -> io::Result<(libc::c_int, libc::c_int)> {
        let mut fds = [0 as libc::c_int; 2];
        // SAFETY: `fds` is a valid 2-element `c_int` array.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut rd = fds[0];
        let mut wr = fds[1];
        let setup = (|| -> io::Result<()> {
            set_cloexec(rd)?;
            set_cloexec(wr)?;
            ensure_fd_above_stdio(&mut rd)?;
            ensure_fd_above_stdio(&mut wr)?;
            set_nonblocking(rd)?;
            Ok(())
        })();
        if let Err(err) = setup {
            // SAFETY: both `rd` and `wr` are valid open descriptors.
            unsafe {
                libc::close(rd);
                libc::close(wr);
            }
            return Err(err);
        }
        Ok((rd, wr))
    }

    fn write_all_fd(fd: libc::c_int, mut buf: &[u8]) -> io::Result<()> {
        while !buf.is_empty() {
            // SAFETY: `fd` is an open descriptor and `buf` is a valid readable slice.
            let n = unsafe { libc::write(fd, buf.as_ptr().cast::<libc::c_void>(), buf.len()) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "short write to zygote pipe",
                ));
            }
            buf = &buf[n as usize..];
        }
        Ok(())
    }

    fn redirect_stdio_to_devnull() -> io::Result<()> {
        // SAFETY: `/dev/null\0` is a valid NUL-terminated C string.
        let devnull = unsafe {
            libc::open(
                b"/dev/null\0".as_ptr().cast::<libc::c_char>(),
                libc::O_RDWR,
            )
        };
        if devnull < 0 {
            return Err(io::Error::last_os_error());
        }
        for target_fd in [libc::STDIN_FILENO, libc::STDOUT_FILENO, libc::STDERR_FILENO] {
            if devnull == target_fd {
                continue;
            }
            loop {
                // SAFETY: `devnull` is open and `target_fd` is 0, 1, or 2.
                if unsafe { libc::dup2(devnull, target_fd) } >= 0 {
                    break;
                }
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                // SAFETY: `devnull` is open and owned here.
                unsafe {
                    libc::close(devnull);
                }
                return Err(err);
            }
        }
        if devnull > 2 {
            // SAFETY: `devnull` was duplicated onto 0, 1, 2 and is no longer needed.
            unsafe {
                libc::close(devnull);
            }
        }
        Ok(())
    }

    struct PipeWriter(Option<libc::c_int>);

    impl PipeWriter {
        fn send_and_close(&mut self, msg: &[u8]) -> io::Result<()> {
            let Some(fd) = self.0.take() else {
                return Ok(());
            };
            let res = write_all_fd(fd, msg);
            // SAFETY: `fd` was owned by `self` and is closed exactly once here.
            unsafe {
                libc::close(fd);
            }
            res
        }
    }

    impl Drop for PipeWriter {
        fn drop(&mut self) {
            if let Some(fd) = self.0.take() {
                // SAFETY: `fd` was owned by `self` and not yet closed.
                unsafe {
                    libc::close(fd);
                }
            }
        }
    }

    struct SocketFilesGuard {
        socket_path: PathBuf,
        sock_inode: Option<(u64, u64)>,
        token_path: PathBuf,
        token_inode: Option<(u64, u64)>,
    }

    impl Drop for SocketFilesGuard {
        fn drop(&mut self) {
            if let Some((dev, ino)) = self.sock_inode.take() {
                crate::remove_path_if_same_inode(&self.socket_path, dev, ino);
            }
            if let Some((dev, ino)) = self.token_inode.take() {
                crate::remove_path_if_same_inode(&self.token_path, dev, ino);
            }
        }
    }

    struct ForkedWorker {
        listener: UnixListener,
        shared: Arc<crate::DaemonShared>,
        _files: SocketFilesGuard,
    }

    fn setup_forked_worker(spec: &SpawnSpec) -> io::Result<ForkedWorker> {
        // SAFETY: freshly forked child detaches into its own session.
        unsafe {
            let _ = libc::setsid();
        }
        redirect_stdio_to_devnull()?;
        crate::SHUTDOWN_SIGNALLED.store(false, Ordering::SeqCst);
        crate::install_shutdown_signal_handlers()?;

        // Generate a fresh 256-bit OS CSPRNG token post-fork so no two workers share secrets.
        let token = crate::generate_csprng_token_hex()?;
        let token_path = crate::unix_token_file_path(&spec.socket_path);
        let mut token_inode = None;
        let bound = crate::bind_secure_unix_socket(&spec.socket_path, || {
            crate::write_unix_token_file(&token_path, &token)?;
            token_inode = crate::path_dev_ino(&token_path);
            Ok(())
        });
        let sock_inode = bound
            .as_ref()
            .ok()
            .and_then(|_| crate::path_dev_ino(&spec.socket_path));
        let files = SocketFilesGuard {
            socket_path: spec.socket_path.clone(),
            sock_inode,
            token_path,
            token_inode,
        };
        let listener = bound.and_then(|l| l.set_nonblocking(true).map(|()| l))?;
        let shared = Arc::new(crate::DaemonShared::new(token));
        Ok(ForkedWorker {
            listener,
            shared,
            _files: files,
        })
    }

    fn run_forked_child(idx: usize, spec: &SpawnSpec, wr: libc::c_int) -> ! {
        let mut pipe_wr = PipeWriter(Some(wr));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> i32 {
            let worker = match setup_forked_worker(spec) {
                Ok(w) => w,
                Err(err) => {
                    let reason = sanitize_err_reason(&err.to_string());
                    let msg = format!("ERR {idx} {reason}\n");
                    let _ = pipe_wr.send_and_close(msg.as_bytes());
                    return 1;
                }
            };
            let ready = format!("OK {idx} {}\n", std::process::id());
            if pipe_wr.send_and_close(ready.as_bytes()).is_err() {
                return 1;
            }
            let listen_fd = worker.listener.as_raw_fd();
            crate::run_accept_loop(
                &worker.shared,
                Duration::from_secs(spec.idle_secs),
                || {
                    let (stream, _) = worker.listener.accept()?;
                    stream.set_nonblocking(false)?;
                    stream.set_read_timeout(Some(crate::CLIENT_IO_TIMEOUT))?;
                    stream.set_write_timeout(Some(crate::CLIENT_IO_TIMEOUT))?;
                    let handle = stream.try_clone()?;
                    let close: crate::ConnCloser = Box::new(move || {
                        let _ = handle.shutdown(std::net::Shutdown::Both);
                    });
                    Ok((stream, close))
                },
                || {
                    let mut pfd = libc::pollfd {
                        fd: listen_fd,
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: `pfd` is a valid stack struct referencing `listen_fd`.
                    unsafe {
                        libc::poll(&mut pfd, 1, 50);
                    }
                },
            );
            drop(worker);
            0
        }));
        match outcome {
            Ok(code) => std::process::exit(code),
            Err(_) => {
                let msg = format!("ERR {idx} panic during worker setup\n");
                let _ = pipe_wr.send_and_close(msg.as_bytes());
                std::process::exit(1);
            }
        }
    }

    fn handle_report_line(
        line: &str,
        stdout: &mut io::Stdout,
        reported: &mut [bool],
        reported_count: &mut usize,
        ok_count: &mut usize,
        err_count: &mut usize,
    ) {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            return;
        }
        let _ = writeln!(stdout, "{trimmed}");
        let _ = stdout.flush();
        if let Some(report) = parse_child_report_line(trimmed) {
            let idx = match report {
                ChildReport::Ok(idx) => {
                    *ok_count += 1;
                    idx
                }
                ChildReport::Err(idx) => {
                    *err_count += 1;
                    idx
                }
            };
            if idx < reported.len() && !reported[idx] {
                reported[idx] = true;
                *reported_count += 1;
            }
        }
    }

    pub(super) fn run_zygote_cli() -> i32 {
        let cfg = match parse_zygote_args_from(std::env::args_os().skip(2)) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("whizzlerd-v2: {e}");
                return 2;
            }
        };

        // Defang `libwhizzler_core`'s `WZ_LIVE_AGENT_CTOR` before `dlopen` while strictly
        // single-threaded so `"wz-live-agent"` is never spawned before `fork()`.
        // SAFETY: zero background threads exist in `--zygote` mode prior to `fork()`.
        unsafe {
            std::env::remove_var("WHIZZLER_PATCH_SOCK");
        }

        if let Err(err) = rustc_codegen_whizzler_v2::core_ffi::core_lib() {
            eprintln!("whizzlerd-v2: --zygote failed to load libwhizzler_core: {err}");
            return 1;
        }

        rustc_codegen_whizzler_v2::driver::set_daemon_mode(true);
        preload_sysroot_rlibs(&cfg.preload_dirs);

        crate::release_malloc_pages();
        let _ = io::stdout().flush();
        let _ = io::stderr().flush();

        let (rd, wr) = match create_cloexec_pipe() {
            Ok(pair) => pair,
            Err(err) => {
                eprintln!("whizzlerd-v2: --zygote failed to create pipe: {err}");
                return 1;
            }
        };

        let mut stdout = io::stdout();
        let mut ok_count = 0usize;
        let mut err_count = 0usize;
        let mut forked_children = 0usize;

        for (idx, spec) in cfg.spawns.iter().enumerate() {
            // SAFETY: single-threaded parent (zero threads, mimalloc fork hook patched on
            // macOS, stdio flushed, all locks unlocked).
            let pid = unsafe { libc::fork() };
            if pid < 0 {
                let err = io::Error::last_os_error();
                let reason = sanitize_err_reason(&format!("fork failed: {err}"));
                for rem in idx..cfg.spawns.len() {
                    let _ = writeln!(stdout, "ERR {rem} {reason}");
                    err_count += 1;
                }
                let _ = stdout.flush();
                break;
            }
            if pid == 0 {
                // SAFETY: child immediately closes parent's read end of the pipe.
                unsafe {
                    libc::close(rd);
                }
                run_forked_child(idx, spec, wr);
            }
            forked_children += 1;
        }

        // SAFETY: parent closes write end so EOF is observed once all children report.
        unsafe {
            libc::close(wr);
        }

        let deadline = Instant::now() + CHILD_READY_TIMEOUT;
        let mut pending_buf: Vec<u8> = Vec::with_capacity(1024);
        let mut tmp = [0u8; 4096];
        let mut reported = vec![false; forked_children];
        let mut reported_count = 0usize;
        let mut saw_eof = false;

        while reported_count < forked_children {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let remaining_ms = deadline
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, i32::MAX as u128) as libc::c_int;
            let mut pfd = libc::pollfd {
                fd: rd,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` is a valid stack struct referencing `rd`.
            let rc = unsafe { libc::poll(&mut pfd, 1, remaining_ms) };
            if rc < 0 {
                if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if rc == 0 {
                break;
            }
            // SAFETY: `rd` is valid and `tmp` is a writable stack buffer.
            let n = unsafe { libc::read(rd, tmp.as_mut_ptr().cast::<libc::c_void>(), tmp.len()) };
            if n < 0 {
                let kind = io::Error::last_os_error().kind();
                if kind == io::ErrorKind::Interrupted || kind == io::ErrorKind::WouldBlock {
                    continue;
                }
                break;
            }
            if n == 0 {
                saw_eof = true;
                break;
            }
            pending_buf.extend_from_slice(&tmp[..n as usize]);
            while let Some(nl) = pending_buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = pending_buf.drain(..=nl).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                handle_report_line(
                    &line,
                    &mut stdout,
                    &mut reported,
                    &mut reported_count,
                    &mut ok_count,
                    &mut err_count,
                );
            }
        }

        if !pending_buf.is_empty() {
            let line = String::from_utf8_lossy(&pending_buf);
            handle_report_line(
                &line,
                &mut stdout,
                &mut reported,
                &mut reported_count,
                &mut ok_count,
                &mut err_count,
            );
        }

        // SAFETY: parent is done reading from `rd`.
        unsafe {
            libc::close(rd);
        }

        for (idx, &is_reported) in reported.iter().enumerate() {
            if !is_reported {
                let reason = if saw_eof {
                    "child exited before reporting readiness"
                } else {
                    "child readiness timed out"
                };
                let _ = writeln!(stdout, "ERR {idx} {reason}");
                let _ = stdout.flush();
                err_count += 1;
            }
        }

        let _ = writeln!(stdout, "DONE {ok_count} {err_count}");
        let _ = stdout.flush();

        // Reap any already-exited failed children without blocking or signalling ready ones.
        loop {
            let mut status: libc::c_int = 0;
            // SAFETY: `status` is a valid out-pointer; `WNOHANG` never blocks.
            if unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) } <= 0 {
                break;
            }
        }

        if ok_count > 0 { 0 } else { 1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_zygote_args_valid_single_and_multi_with_preload() {
        let cfg = parse_zygote_args_from([
            "--preload-dir",
            "/sysroot/lib",
            "--preload-dir",
            "/sysroot/lib",
            "--preload-dir",
            "/sysroot/alt",
            "--spawn",
            "/tmp/w0.sock",
            "300",
            "--spawn",
            "/tmp/w1.sock",
            "30",
        ])
        .expect("valid zygote args");
        assert_eq!(
            cfg.preload_dirs,
            vec![PathBuf::from("/sysroot/lib"), PathBuf::from("/sysroot/alt")]
        );
        assert_eq!(
            cfg.spawns,
            vec![
                SpawnSpec {
                    socket_path: PathBuf::from("/tmp/w0.sock"),
                    idle_secs: 300,
                },
                SpawnSpec {
                    socket_path: PathBuf::from("/tmp/w1.sock"),
                    idle_secs: 30,
                },
            ]
        );
    }

    #[test]
    fn parse_zygote_args_rejects_invalid_and_enforces_bounds() {
        assert!(parse_zygote_args_from(Vec::<&str>::new()).is_err());
        assert!(parse_zygote_args_from(["--spawn", "/tmp/w.sock", "0"]).is_err());
        assert!(parse_zygote_args_from(["--spawn", "/tmp/w.sock", "abc"]).is_err());
        assert!(parse_zygote_args_from(["--spawn", "/tmp/w.sock"]).is_err());
        assert!(parse_zygote_args_from(["--spawn", "", "30"]).is_err());
        assert!(parse_zygote_args_from(["--preload-dir"]).is_err());
        assert!(parse_zygote_args_from(["--preload-dir", ""]).is_err());
        assert!(parse_zygote_args_from(["--bogus", "--spawn", "/tmp/w.sock", "10"]).is_err());

        let mut exact_max: Vec<String> = Vec::new();
        for i in 0..MAX_SPAWNS {
            exact_max.push("--spawn".to_string());
            exact_max.push(format!("/tmp/w{i}.sock"));
            exact_max.push("60".to_string());
        }
        assert_eq!(parse_zygote_args_from(&exact_max).unwrap().spawns.len(), MAX_SPAWNS);

        exact_max.extend(["--spawn".into(), "/tmp/over.sock".into(), "60".into()]);
        assert!(parse_zygote_args_from(&exact_max).is_err());
    }

    #[test]
    fn compute_preload_byte_cap_uses_three_quarters_budget() {
        assert_eq!(
            compute_preload_byte_cap(None),
            (wz_runtime::rmeta_cache::DEFAULT_MAX_BYTES / 4) * 3
        );
        assert_eq!(compute_preload_byte_cap(Some("32")), 24 * 1024 * 1024);
        assert_eq!(compute_preload_byte_cap(Some("0")), 0);
        assert_eq!(
            compute_preload_byte_cap(Some("invalid")),
            (wz_runtime::rmeta_cache::DEFAULT_MAX_BYTES / 4) * 3
        );
    }

    #[test]
    fn discover_preload_rlibs_orders_by_priority_and_sorts_deterministically() {
        let dir = std::env::temp_dir().join(format!(
            "wz_zygote_discover_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        for name in [
            "libproc_macro-z.rlib",
            "liballoc-b.rlib",
            "libstd-a.rlib",
            "libcore-b.rlib",
            "libcore-a.rlib",
            "libstd-a.dylib",
            "libother-x.rlib",
        ] {
            fs::write(dir.join(name), b"rlib").expect("write fixture");
        }

        let found = discover_preload_rlibs(std::slice::from_ref(&dir));
        let names: Vec<String> = found
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "libcore-a.rlib",
                "libcore-b.rlib",
                "libstd-a.rlib",
                "liballoc-b.rlib",
                "libproc_macro-z.rlib",
            ]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sanitize_err_reason_removes_newlines_and_bounds_length() {
        assert_eq!(sanitize_err_reason("  \r\n\t "), "unknown error");
        assert_eq!(sanitize_err_reason("bind\nfailed:\r\nEACCES"), "bind failed: EACCES");
        let long = "é".repeat(200);
        let cleaned = sanitize_err_reason(&long);
        assert!(cleaned.len() <= MAX_ERR_REASON_BYTES);
        assert!(!cleaned.is_empty());
    }

    #[test]
    fn parse_child_report_line_recognizes_ok_and_err() {
        assert_eq!(parse_child_report_line("OK 0 4242"), Some(ChildReport::Ok(0)));
        assert_eq!(parse_child_report_line("ERR 3 bind failed"), Some(ChildReport::Err(3)));
        assert_eq!(parse_child_report_line("DONE 4 0"), None);
        assert_eq!(parse_child_report_line("OK bad pid"), None);
    }
}
