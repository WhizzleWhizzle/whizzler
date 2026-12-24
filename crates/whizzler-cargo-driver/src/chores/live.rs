//! `whizzler live`: rebuild (fast edit first, inside `whizzler build`) and restart
//! the app on every saved change. Unix only; a std-only 200 ms poller (D4.4).

use std::ffi::OsString;
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
#[cfg(unix)]
use crate::surface::values::spell_from_text;
use crate::voice::lines;

/// The scan interval of the watcher.
pub const POLL_INTERVAL: Duration = Duration::from_millis(200);
/// `--debounce` default.
pub const LIVE_QUIET_SPELL: Duration = Duration::from_millis(150);
/// Directories the watcher never enters.
const SKIPPED_DIRS: [&str; 2] = ["target", ".git"];

/// What the watcher compares between scans: path → (modified, length).
pub type TreeStamp = std::collections::BTreeMap<PathBuf, (Option<SystemTime>, u64)>;

/// Stamps every file under `dirs` (skipping `target/` and `.git/`) and every file in `files`.
pub fn stamp_tree(dirs: &[PathBuf], files: &[PathBuf]) -> TreeStamp {
    let mut stamp = TreeStamp::new();
    let mut note = |path: PathBuf, meta: &std::fs::Metadata| {
        stamp.insert(path, (meta.modified().ok(), meta.len()));
    };
    for file in files {
        if let Ok(meta) = std::fs::metadata(file) {
            note(file.clone(), &meta);
        }
    }
    let mut stack: Vec<PathBuf> = dirs.to_vec();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let path = entry.path();
            if kind.is_dir() {
                if !SKIPPED_DIRS.iter().any(|skip| entry.file_name() == *skip) {
                    stack.push(path);
                }
            } else if kind.is_file()
                && let Ok(meta) = entry.metadata()
            {
                note(path, &meta);
            }
        }
    }
    stamp
}

/// Takes the lock files' stamps from `now` into `seen`: Cargo writes `Cargo.lock` during
/// a build, which is not an edit. Every other stamp keeps its value from before the
/// build, so a source saved while it ran still counts as a change.
pub fn settle_build_writes(seen: &mut TreeStamp, now: &TreeStamp) {
    let lock = |p: &PathBuf| p.file_name().is_some_and(|n| n == "Cargo.lock");
    seen.retain(|path, _| !lock(path) || now.contains_key(path));
    for (path, stamp) in now.iter().filter(|(p, _)| lock(p)) {
        seen.insert(path.clone(), *stamp);
    }
}

/// The label of the restarted app: `--bin <name>`, else the root package name.
pub fn app_label(meta: &serde_json::Value, run_args: &[OsString]) -> String {
    let words: Vec<String> = run_args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    if let Some(bin) = picked_bin(&words) {
        return bin.to_string();
    }
    let root_name = meta["resolve"]["root"].as_str().and_then(|root| {
        let packages = meta["packages"].as_array()?;
        packages.iter().find(|p| p["id"].as_str() == Some(root))?["name"].as_str()
    });
    root_name.unwrap_or("the app").to_string()
}

/// The first `--bin NAME` / `--bin=NAME` among `words` (a `--bin` takes the next word,
/// whatever it is).
fn picked_bin(words: &[String]) -> Option<&str> {
    match words {
        [] => None,
        [flag, name, ..] if flag == "--bin" => Some(name),
        [first, rest @ ..] => first.strip_prefix("--bin=").or_else(|| picked_bin(rest)),
    }
}

#[cfg(not(unix))]
pub fn run_live(ctx: &Ctx, _m: &Matches) -> RunCode {
    ctx.voice.failure(&lines::live_needs_unix())
}

#[cfg(unix)]
pub fn run_live(ctx: &Ctx, m: &Matches) -> RunCode {
    use crate::envplan::names;
    use crate::surface::values::EXPECT_DURATION;
    use crate::toolfacts::cargo_layout::{LAYOUT_PROBE_SPAN, cargo_metadata, layout_from_metadata, member_homes};

    let debounce = match (m.text("--debounce"), ctx.knobs.live_debounce.as_deref()) {
        (Some(flag), _) => spell_from_text(flag).unwrap_or(LIVE_QUIET_SPELL),
        (None, Some(knob)) => match spell_from_text(knob) {
            Some(d) => d,
            None => return ctx.voice.usage(&lines::bad_value(knob, names::LIVE_DEBOUNCE, EXPECT_DURATION)),
        },
        (None, None) => LIVE_QUIET_SPELL,
    };
    let Some(meta) = cargo_metadata(&ctx.cwd, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN) else {
        return ctx.voice.failure(&lines::live_no_project());
    };
    let Some(layout) = layout_from_metadata(&meta) else {
        return ctx.voice.failure(&lines::live_no_project());
    };
    let watched_dirs = member_homes(&meta);
    let watched_files = vec![layout.tree_top.join("Cargo.toml"), layout.tree_top.join("Cargo.lock")];
    let label = app_label(&meta, &m.forwarded);
    let restart = !m.has("--no-restart");

    // The pool is prewarmed for the root the builds claim (none when uncached), D10.1.
    let (kept, flags) = crate::surface::buildflags::strip_build_flags(&m.forwarded).unwrap_or_default();
    let claimed_root = (!flags.uncached)
        .then(|| whizzler_depot::claim_root(&ctx.cwd).ok().map(whizzler_depot::ClaimedRoot::into_real))
        .flatten();
    let prewarm_run = crate::seams::CargoRun { subcommand: "run".into(), args: kept, flags };
    let stop = watch::install_interrupt_flag();
    ctx.voice.status_pair(lines::status_watching(&layout.tree_top));
    let mut app: Option<std::process::Child> = None;
    let mut first = true;
    let mut seen = stamp_tree(&watched_dirs, &watched_files);
    loop {
        let built = build_once(ctx, &m.forwarded);
        settle_build_writes(&mut seen, &stamp_tree(&watched_dirs, &watched_files));
        if !built {
            ctx.voice.say_warn(&lines::live_build_failed());
        } else if restart {
            if let Some(child) = app.take() {
                watch::end_group(child);
            }
            if !first {
                ctx.voice.status_pair(lines::status_restarting(&label));
            }
            app = spawn_app(ctx, &m.forwarded, &m.after_dashes);
        }
        first = false;
        crate::pool::prewarm(ctx, &prewarm_run, claimed_root.as_deref());
        // Wait for a change, then for `debounce` of quiet.
        let changed = loop {
            if watch::ctrl_c_seen(stop) {
                break false;
            }
            std::thread::sleep(POLL_INTERVAL);
            let now = stamp_tree(&watched_dirs, &watched_files);
            if now != seen {
                seen = now;
                break true;
            }
        };
        if !changed {
            break;
        }
        loop {
            std::thread::sleep(debounce.max(Duration::from_millis(1)));
            let now = stamp_tree(&watched_dirs, &watched_files);
            if now == seen {
                break;
            }
            seen = now;
        }
        if watch::ctrl_c_seen(stop) {
            break;
        }
    }
    if let Some(child) = app.take() {
        watch::end_group(child);
    }
    RunCode::OK
}

/// `whizzler [+tc] build <run-args>`; true on success.
#[cfg(unix)]
fn build_once(ctx: &Ctx, run_args: &[OsString]) -> bool {
    let mut cmd = std::process::Command::new(&ctx.self_exe);
    if let Some(tc) = &ctx.toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    cmd.arg("build").args(run_args);
    cmd.status().is_ok_and(|s| s.success())
}

/// `whizzler [+tc] run <run-args> -- <app-args>` in its own process group.
#[cfg(unix)]
fn spawn_app(ctx: &Ctx, run_args: &[OsString], app_args: &[OsString]) -> Option<std::process::Child> {
    use std::os::unix::process::CommandExt;
    let mut cmd = std::process::Command::new(&ctx.self_exe);
    if let Some(tc) = &ctx.toolchain_arg {
        cmd.arg(format!("+{tc}"));
    }
    cmd.arg("run").args(run_args);
    if !app_args.is_empty() {
        cmd.arg("--").args(app_args);
    }
    cmd.process_group(0);
    match cmd.spawn() {
        Ok(child) => Some(child),
        Err(e) => {
            ctx.voice.say_error(&lines::spawn_failed(&ctx.self_exe, &e.to_string()));
            None
        }
    }
}

#[cfg(unix)]
mod watch {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    static CTRL_C_SEEN: AtomicBool = AtomicBool::new(false);

    extern "C" fn on_interrupt(_signal: libc::c_int) {
        CTRL_C_SEEN.store(true, Ordering::SeqCst);
    }

    /// Routes SIGINT to a flag so the app's process group can be stopped cleanly.
    pub fn install_interrupt_flag() -> &'static AtomicBool {
        // SAFETY: the handler only stores to an atomic, which is async-signal-safe;
        // the sigaction struct is fully initialised before the call.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_interrupt as *const () as libc::sighandler_t;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut());
        }
        &CTRL_C_SEEN
    }

    pub fn ctrl_c_seen(flag: &AtomicBool) -> bool {
        flag.load(Ordering::SeqCst)
    }

    /// SIGTERM to the child's process group, SIGKILL after 2 s, then reap.
    pub fn end_group(mut child: std::process::Child) {
        let Ok(pgid) = libc::pid_t::try_from(child.id()) else { return };
        // SAFETY: plain syscalls on a process group we created.
        unsafe {
            libc::kill(-pgid, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        // SAFETY: as above.
        unsafe {
            libc::kill(-pgid, libc::SIGKILL);
        }
        let _ = child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_stamps_skip_target_and_git() {
        let dir = crate::chores::burrow::scratch_den("live");
        crate::chores::burrow::plant_files(
            &dir,
            &[("src/main.rs", b"fn main() {}"), ("target/debug/app", b"bin"), (".git/HEAD", b"ref")],
        );
        let stamp = stamp_tree(std::slice::from_ref(&dir), &[dir.join("Cargo.toml")]);
        assert_eq!(stamp.keys().cloned().collect::<Vec<_>>(), [dir.join("src/main.rs")]);
        std::fs::write(dir.join("src/main.rs"), b"fn main() { }").unwrap();
        assert_ne!(stamp, stamp_tree(std::slice::from_ref(&dir), &[]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_ignores_the_lock_file_a_build_writes() {
        let dir = crate::chores::burrow::scratch_den("live-lock");
        crate::chores::burrow::plant_files(&dir, &[("src/main.rs", b"fn main() {}")]);
        let files = [dir.join("Cargo.toml"), dir.join("Cargo.lock")];
        let mut seen = stamp_tree(std::slice::from_ref(&dir), &files);
        // The first build creates the lock file: no restart.
        std::fs::write(dir.join("Cargo.lock"), b"version = 4\n").unwrap();
        settle_build_writes(&mut seen, &stamp_tree(std::slice::from_ref(&dir), &files));
        assert_eq!(seen, stamp_tree(std::slice::from_ref(&dir), &files));
        // A source saved while the build ran still counts.
        let before = seen.clone();
        std::fs::write(dir.join("src/main.rs"), b"fn main() { }").unwrap();
        std::fs::write(dir.join("Cargo.lock"), b"version = 4\n\n").unwrap();
        settle_build_writes(&mut seen, &stamp_tree(std::slice::from_ref(&dir), &files));
        assert_ne!(seen, before);
        assert_ne!(seen, stamp_tree(std::slice::from_ref(&dir), &files), "the edit is still pending");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_app_label_prefers_bin_flag() {
        let meta = serde_json::json!({
            "packages": [{"id": "p 0.1.0", "name": "demo"}],
            "resolve": {"root": "p 0.1.0"},
        });
        assert_eq!(app_label(&meta, &["--bin".into(), "srv".into()]), "srv");
        assert_eq!(app_label(&meta, &["--bin=cli".into()]), "cli");
        assert_eq!(app_label(&meta, &[]), "demo");
        assert_eq!(app_label(&meta, &["-q".into(), "--bin".into()]), "demo");
        assert_eq!(app_label(&meta, &["--bin".into(), "--bin=x".into()]), "--bin=x");
        assert_eq!(app_label(&meta, &["--bin=a".into(), "--bin".into(), "b".into()]), "a");
        assert_eq!(app_label(&serde_json::json!({"resolve": {"root": "q"}, "packages": []}), &[]), "the app");
        assert_eq!(app_label(&serde_json::json!({}), &[]), "the app");
    }
}
