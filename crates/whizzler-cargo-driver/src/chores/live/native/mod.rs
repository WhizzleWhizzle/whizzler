//! Native development mode. The driver builds immutable candidates. Only
//! the cooperating process it launched can publish a generation.

#[cfg(unix)]
mod bridge;
#[cfg(unix)]
mod build;
mod elf_init;
#[cfg(unix)]
mod recipe;
mod restart;
#[cfg(unix)]
mod source;
#[cfg(all(test, unix))]
mod tests;
#[cfg(unix)]
mod timing;
#[cfg(unix)]
mod tree;
#[cfg(unix)]
mod wakeup;

use super::{Ctx, Matches, RunCode, watch};
#[cfg(unix)]
use crate::toolfacts::cargo_layout::{LAYOUT_PROBE_SPAN, cargo_metadata};
#[cfg(unix)]
use build::Build;
#[cfg(unix)]
use restart::Restarts;
use std::{
    fs,
    io::{self, Read},
    path::PathBuf,
    time::Duration,
};
#[cfg(unix)]
use std::{
    os::unix::{fs::DirBuilderExt, net::UnixListener},
    path::Path,
    process::Child,
    sync::atomic::AtomicBool,
    time::Instant,
};
#[cfg(unix)]
use tree::{Files, Workspace};

#[cfg_attr(not(unix), allow(dead_code))]
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(unix)]
#[derive(Default, Clone)]
struct Options {
    whole_crate: bool,
    pkg: Option<String>,
    bin: Option<String>,
    offline: bool,
    features: Vec<String>,
}
#[cfg(unix)]
fn options(m: &Matches) -> io::Result<Options> {
    let mut opts = Options {
        whole_crate: m.has("--whole-crate"),
        ..Options::default()
    };
    let mut args = m.forwarded.iter().map(|s| s.to_string_lossy());
    while let Some(arg) = args.next() {
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg.as_ref(), None), |(f, v)| (f, Some(v.to_string())));
        if flag == "--offline" && inline.is_none() {
            opts.offline = true;
            continue;
        }
        let dst = match flag {
            "--bin" => Some(&mut opts.bin),
            "-p" | "--package" => Some(&mut opts.pkg),
            "--features" | "-F" => None,
            _ => {
                return Err(io::Error::other(format!(
                    "unsupported native option {arg}. Use --bin, -p, --features, --offline or -- before app arguments"
                )));
            }
        };
        let value = inline
            .or_else(|| args.next().map(|v| v.into_owned()))
            .filter(|v| !v.is_empty() && !v.starts_with('-'))
            .ok_or_else(|| io::Error::other(format!("expected a name after {flag}")))?;
        if let Some(dst) = dst {
            if dst.replace(value).is_some() {
                return Err(io::Error::other("select only one native app"));
            }
        } else {
            opts.features.push(value);
        }
    }
    Ok(opts)
}

pub(super) fn run(ctx: &Ctx, m: &Matches, debounce: Duration) -> RunCode {
    if let Some(ticket) = m.text("--restart") {
        return restart::approve(ctx, ticket);
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = debounce;
        ctx.voice.error(
            "native reload requires a local macOS or Linux development build (PE dynamic image reload is not yet supported on Windows)",
            Some("use `whizzler live` for watch/restart or `whizzler live --hot` for in-process reload"),
        );
        RunCode::USAGE
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        if std::env::var_os("CARGO_BUILD_TARGET").is_some() {
            ctx.voice.error(
                "native reload requires a local macOS or Linux development build",
                None,
            );
            return RunCode::USAGE;
        }
        let opts = match options(m) {
            Ok(o) => o,
            Err(e) => {
                ctx.voice.error(&e.to_string(), None);
                return RunCode::USAGE;
            }
        };
        match launch(ctx, m, opts, debounce) {
            Ok(code) => code,
            Err(e) => {
                ctx.voice
                    .error(&format!("native reload failed ({e})"), None);
                RunCode::FAILED
            }
        }
    }
}

#[cfg(unix)]
fn launch(ctx: &Ctx, m: &Matches, opts: Options, debounce: Duration) -> io::Result<RunCode> {
    let stop = watch::install_interrupt_flag();
    let meta = cargo_metadata(&ctx.cwd, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN)
        .ok_or_else(|| io::Error::other("run from a Cargo workspace"))?;
    let workspace = Path::new(
        meta["workspace_root"]
            .as_str()
            .ok_or_else(|| io::Error::other("missing workspace root"))?,
    )
    .canonicalize()?;
    let cwd = ctx.cwd.canonicalize()?;
    let relative = cwd
        .strip_prefix(&workspace)
        .map_err(io::Error::other)?
        .to_owned();
    // Keep large private Cargo builds on the selected temporary volume. Leave
    // space for the Unix socket address and never watch our own staging tree.
    let name = format!("wz-native-{}", crate::session::mint_token_hex());
    let dir = std::env::temp_dir()
        .canonicalize()
        .ok()
        .filter(|dir| !dir.starts_with(&workspace))
        .map(|dir| dir.join(&name))
        .filter(|dir| dir.join("a/control").as_os_str().len() < 104)
        .unwrap_or_else(|| Path::new("/tmp").join(name));
    fs::DirBuilder::new().mode(0o700).create(&dir)?;
    let scratch = Scratch(dir.canonicalize()?);
    let temp = &scratch.0;
    let active = temp.join("a");
    fs::create_dir(&active)?;
    let listener = UnixListener::bind(active.join("control"))?;
    listener.set_nonblocking(true)?;
    let inputs = Workspace::new(
        &workspace,
        meta["target_directory"].as_str().map(Path::new),
        &meta,
    )?;
    let base = inputs.snapshot()?;
    ctx.voice
        .status("Preparing", "temporary native development build");
    let prepared = Build::prepare(ctx, &active, &base, &relative, &opts, stop);
    if watch::ctrl_c_seen(stop) {
        return Ok(RunCode::OK);
    }
    let (build, exe) = prepared?;
    let socket = build
        .listener()
        .then(|| std::net::TcpListener::bind("127.0.0.1:0"))
        .transpose()?;
    let mut app = restart::spawn(ctx, &exe, &m.after_dashes, socket.as_ref())?;
    let session = Session {
        ctx,
        stop,
        debounce,
        workspace,
        inputs,
        base,
        socket,
        build,
    };
    let result = std::thread::scope(|scope| {
        let mut restarts = Restarts::new(scope, ctx, &relative, &opts, temp, &m.after_dashes)?;
        session.follow(listener, &mut app, &mut restarts)
    });
    match result {
        Ok(Some(exit)) => Ok(exit),
        Ok(None) => {
            watch::end_group(app);
            Ok(RunCode::OK)
        }
        Err(e) => {
            if let Some(status) = app.try_wait()? {
                return Ok(RunCode::from_child_exit(status));
            }
            if watch::ctrl_c_seen(stop) {
                watch::end_group(app);
                return Ok(RunCode::OK);
            }
            // Do not discard user state even when the live control path fails.
            ctx.voice.warn(
                &format!("native channel failed ({e}), app still running"),
                Some("restart to reattach"),
            );
            loop {
                if let Some(status) = app.try_wait()? {
                    return Ok(RunCode::from_child_exit(status));
                }
                if watch::ctrl_c_seen(stop) {
                    watch::end_group(app);
                    return Ok(RunCode::OK);
                }
                std::thread::sleep(Duration::from_millis(40));
            }
        }
    }
}

#[cfg(unix)]
struct Session<'a> {
    ctx: &'a Ctx,
    stop: &'a AtomicBool,
    debounce: Duration,
    workspace: PathBuf,
    inputs: Workspace,
    base: Files,
    socket: Option<std::net::TcpListener>,
    build: Build,
}

fn read_byte(stream: &mut impl Read) -> io::Result<u8> {
    let mut b = [0];
    stream.read_exact(&mut b)?;
    Ok(b[0])
}

#[cfg(unix)]
impl Session<'_> {
    fn attached(&self, pid: u32) {
        let coverage = if self.build.whole_crate() {
            format!("whole-crate {}", self.build.unit_label())
        } else {
            format!("{} functions", self.build.layout.count)
        };
        self.ctx.voice.status(
            "Attached",
            &format!(
                "native PID {pid}, {coverage} in {}",
                self.workspace.display()
            ),
        );
    }
    fn follow(
        mut self,
        listener: UnixListener,
        app: &mut Child,
        restarts: &mut Restarts<'_>,
    ) -> io::Result<Option<RunCode>> {
        let mut pid = app.id();
        let mut channel = self.build.attach(listener, app, self.stop)?;
        channel.release()?;
        self.attached(pid);
        let mut seen = self.base.clone();
        let trace = timing::enabled();
        let mut scan_start = None;
        let mut changed = None;
        let mut revision = 0;
        let mut loaded = 0;
        let mut patched = false;
        let mut bytes = 0u64;
        let poll = Duration::from_millis(20);
        let mut wake = self
            .build
            .whole_crate()
            .then(|| wakeup::Wakeup::new(&self.workspace, seen.keys()))
            .flatten();
        let mut pause = poll;
        let mut scan_errors = tree::ScanErrors::default();
        let mut last_index = None;
        let mut verified = Instant::now();
        let mut check_interval = Duration::from_secs(if self.base.len() > 4096 { 30 } else { 2 });
        loop {
            if watch::ctrl_c_seen(self.stop) {
                return Ok(None);
            }
            if let Some(status) = app.try_wait()? {
                return Ok(Some(RunCode::from_child_exit(status)));
            }
            let delay = if self.build.whole_crate() && changed.is_some() {
                pause.min(self.debounce)
            } else {
                pause
            };
            if let Some(w) = &mut wake {
                w.wait(delay);
            } else {
                std::thread::sleep(delay);
            }
            if channel.poll(app, self.stop)? {
                // Start the new host's first scan on the next watch tick,
                // just as after the first attachment or an approved restart.
                continue;
            }
            let scan = Instant::now();
            let mut resaved = false;
            let sampled = self.inputs.index().and_then(|index| {
                if last_index.as_ref() == Some(&index) && verified.elapsed() < check_interval {
                    return Ok(None);
                }
                resaved = last_index.as_ref().is_some_and(|old| old != &index);
                let files = index.read()?;
                verified = Instant::now();
                last_index = Some(index);
                Ok(Some(files))
            });
            pause = (scan.elapsed() * 8).clamp(poll, Duration::from_millis(300));
            match sampled {
                Ok(now) => {
                    scan_errors = tree::ScanErrors::default();
                    if let Some(now) = now
                        && (now != seen || (resaved && restarts.pending()))
                    {
                        restarts.discard();
                        seen = now;
                        if self.build.whole_crate() {
                            // Atomic renames replace the watched inode.
                            wake = wakeup::Wakeup::new(&self.workspace, seen.keys());
                        }
                        scan_start = Some(scan);
                        changed = Some(Instant::now());
                    }
                }
                Err(e) => {
                    if restarts.pending() {
                        changed = Some(Instant::now());
                    }
                    restarts.discard();
                    // Revoke approvals and force a full scan even when a
                    // racing save gets one tick to settle before we warn.
                    last_index = None;
                    if scan_errors.should_report(&e) {
                        self.reject(e);
                    }
                    continue;
                }
            }
            match restarts.poll(&self, app, &seen, revision) {
                Ok(Some(next)) => {
                    (self.build, channel) = next.install(app)?;
                    self.base = seen.clone();
                    pid = app.id();
                    self.attached(pid);
                    patched = false;
                    loaded = 0;
                    bytes = 0;
                    last_index = None;
                    check_interval =
                        Duration::from_secs(if self.base.len() > 4096 { 30 } else { 2 });
                    continue;
                }
                Ok(None) => (),
                Err(e) => {
                    restarts.discard();
                    last_index = None;
                    self.ctx.voice.warn(
                        &format!("no restart for native revision {revision} ({e})"),
                        None,
                    );
                }
            }
            let Some(start) = changed.filter(|t| t.elapsed() >= self.debounce) else {
                continue;
            };
            changed = None;
            revision += 1;
            let mut timing = timing::Timing::start(trace, revision, scan_start.take(), start);
            let result = self.build.compile(
                &self.base,
                &seen,
                revision,
                loaded < 128 && bytes < 512 * 1024 * 1024,
                &mut timing,
            );
            timing.enter("verify_build");
            if watch::ctrl_c_seen(self.stop) {
                return Ok(None);
            }
            if !self.current(&seen) {
                timing.finish("superseded");
                last_index = None;
                changed = Some(Instant::now());
                continue;
            }
            let candidate = match result {
                Ok(x) => x,
                Err(e) if self.socket.is_some() && e.kind() == io::ErrorKind::Unsupported => {
                    timing.enter("prepare_handoff");
                    match restarts.handoff(&self, app, &seen, &mut channel, &mut timing) {
                        Ok((build, next)) => {
                            self.build = build;
                            channel = next;
                            self.base = seen.clone();
                            patched = false;
                            loaded = 0;
                            bytes = 0;
                            pid = app.id();
                            timing.finish("handoff");
                            self.ctx
                                .voice
                                .status("Transferred", &format!("native listener to PID {pid}"));
                        }
                        Err(error) => {
                            if !self.current(&seen) {
                                timing.finish("superseded");
                                last_index = None;
                                changed = Some(Instant::now());
                            } else {
                                timing.finish("rejected");
                                self.reject(error);
                            }
                        }
                    }
                    continue;
                }
                Err(e) => {
                    timing.finish("rejected");
                    self.reject(&e);
                    if e.kind() != io::ErrorKind::InvalidData {
                        restarts.prepare(&self, revision);
                    }
                    continue;
                }
            };
            let size = candidate.size;
            if size == 0 && !patched && !candidate.cached {
                timing.finish("unchanged");
                self.ctx
                    .voice
                    .status("Unchanged", "the original native code is still active");
                continue;
            }
            if size != 0 {
                if loaded >= 128 || bytes + size > 512 * 1024 * 1024 {
                    timing.finish("rejected");
                    self.reject("native image limit reached. Restart to release retained code");
                    restarts.prepare(&self, revision);
                    continue;
                }
                // Even a rejected batch can have loaded libraries and
                // registered destructors. The host never unloads these.
                loaded += 1;
                bytes += size;
            }
            timing.enter("stage");
            match channel.stage(&candidate.message, app, self.stop)? {
                b'!' => {
                    timing.finish("rejected");
                    self.reject("could not load every native entry");
                    restarts.prepare(&self, revision);
                    continue;
                }
                b'?' => (),
                _ => return Err(io::Error::other("unexpected response from host")),
            }
            timing.enter("verify_stage");
            let commit = !watch::ctrl_c_seen(self.stop) && self.current(&seen);
            timing.enter("publish");
            match channel.finish(commit)? {
                b'.' => (),
                code @ (b'B' | b'L') if commit => {
                    timing.finish("rejected");
                    self.reject(if code == b'B' {
                        "native state is busy, could not apply the edit"
                    } else {
                        "native state conversion would lose data"
                    });
                    restarts.prepare(&self, revision);
                    continue;
                }
                _ => return Err(io::Error::other("no activation acknowledgement")),
            }
            if commit {
                timing.finish(if size == 0 { "restored" } else { "reloaded" });
                self.build.published(&candidate, revision);
                patched = size != 0 || candidate.cached;
                let what = self.build.unit_label();
                self.ctx.voice.status(
                    if patched { "Reloaded" } else { "Restored" },
                    &format!(
                        "native {what} in {} ms (PID {pid})",
                        start.elapsed().as_millis()
                    ),
                );
            } else {
                timing.finish("superseded");
                last_index = None;
                changed = Some(Instant::now());
            }
        }
    }
    fn current(&self, seen: &Files) -> bool {
        self.inputs.snapshot().as_ref().ok() == Some(seen)
    }
    fn reject(&self, why: impl std::fmt::Display) {
        self.ctx
            .voice
            .warn(&format!("kept the previous version ({why})"), None)
    }
}

#[cfg(all(test, windows))]
#[allow(dead_code)]
mod loader;

#[cfg(all(test, windows))]
mod win_tests {
    use super::loader;

    #[test]
    fn windows_loader_parses_requests_and_formats_dll_filenames() {
        assert_eq!(
            loader::request("7 3,1 2 \n", 3),
            Some((7, vec![vec![3, 1], vec![2]]))
        );
        assert_eq!(loader::request("8 \n", 3), Some((8, vec![])));
        assert!(loader::request("7 1 2,1 \n", 3).is_none());
        let name = loader::image_filename(r"C:\temp\wz", 4, 2);
        assert!(
            name.ends_with("v4_2.dll"),
            "unexpected DLL image path: {name}"
        );
    }
}
