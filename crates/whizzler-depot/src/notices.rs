//! Every line the library prints (D6.1), once-per-process guards, and the session
//! `exdev` record (D3.12). One function per message so tests can assert exact text.

use std::io::{IsTerminal, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use crate::fault::PinFault;
use crate::layout::Depot;

/// `__WHIZZLER_SESSION`: absolute path of this build's session log.
pub(crate) const ENV_SESSION: &str = "__WHIZZLER_SESSION";

/// Session-log tag shared with the binary.
pub const EXDEV_TAG: &str = "exdev";

/// The legacy settings file name (never opened, §12.19).
pub(crate) const LEGACY_SETTINGS_LEAF: &str = "config.toml";

static PIN_WARNED: AtomicBool = AtomicBool::new(false);
static LEGACY_WARNED: AtomicBool = AtomicBool::new(false);
static DANGLING_ROOT_WARNED: AtomicBool = AtomicBool::new(false);

/// Where the library's lines go instead of stderr, once the binary sets it.
static NOTICE_SINK: OnceLock<fn(&str)> = OnceLock::new();

/// Sends every line the library prints to `sink` for the rest of the process. The binary
/// sets it inside compiler invocations, whose stderr is the compiler's (build scripts
/// read it); the first sink set stays.
pub fn route_notices(sink: fn(&str)) {
    let _ = NOTICE_SINK.set(sink);
}

fn emit(line: &str) {
    if let Some(sink) = NOTICE_SINK.get() {
        sink(line);
        return;
    }
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "{line}");
}

// ----- objects --------------------------------------------------------------------

pub(crate) fn line_quarantined(hex: &str, form: &str, sickbay_path: &Path) -> String {
    format!(
        "[wz warn] depot: object {hex} ({form} copy) failed its hash check and was moved to {}",
        sickbay_path.display()
    )
}

pub(crate) fn say_quarantined(hex: &str, form: &str, sickbay_path: &Path) {
    emit(&line_quarantined(hex, form, sickbay_path));
}

/// A damaged-looking object whose check failed with an I/O error stays in place.
pub(crate) fn line_object_unchecked(hex: &str, form: &str, err: &dyn std::fmt::Display) -> String {
    format!("[wz warn] depot: object {hex} ({form} copy) could not be checked ({err}) and was left in place")
}

pub(crate) fn say_object_unchecked(hex: &str, form: &str, err: &dyn std::fmt::Display) {
    emit(&line_object_unchecked(hex, form, err));
}

/// Trim kept unreferenced objects because a referrer area could not be fully read.
/// One line per run: the first unreadable place, plus how many more there were.
pub(crate) fn line_sweep_withheld(path: &Path, why: &str, more: usize) -> String {
    let tail = if more > 0 { format!(" ({more} more unreadable)") } else { String::new() };
    format!(
        "[wz warn] depot trim: {} could not be read ({why}){tail}, so unreferenced objects were kept this time",
        path.display()
    )
}

pub(crate) fn say_sweep_withheld(path: &Path, why: &str, more: usize) {
    emit(&line_sweep_withheld(path, why, more));
}

/// The configured root is a symlink whose target does not exist (D6.1).
pub(crate) fn line_dangling_root(link: &Path, target: &Path) -> String {
    format!(
        "[wz warn] depot: root {} points to {}, which does not exist; building uncached",
        link.display(),
        target.display()
    )
}

/// Prints [`line_dangling_root`] at most once per process.
pub(crate) fn warn_dangling_root_once(link: &Path, target: &Path) {
    if !DANGLING_ROOT_WARNED.swap(true, Ordering::Relaxed) {
        emit(&line_dangling_root(link, target));
    }
}

// ----- pin book and legacy settings -----------------------------------------------

/// The warning (and optional hint) for an unusable pin book.
pub(crate) fn lines_pin_ignored(fault: &PinFault, default_depot: &Path) -> (String, Option<String>) {
    let warn = format!(
        "[wz warn] depot: ignoring {}: {fault}; using the default depot {}",
        fault.file().display(),
        default_depot.display()
    );
    (warn, fault.fix().map(|fix| format!("[wz hint] {fix}")))
}

/// Prints the pin-book warning at most once per process (§12.12).
pub(crate) fn warn_pin_fault_once(fault: &PinFault, default_depot: &Path) {
    if PIN_WARNED.swap(true, Ordering::SeqCst) {
        return;
    }
    let (warn, hint) = lines_pin_ignored(fault, default_depot);
    emit(&warn);
    if let Some(hint) = hint {
        emit(&hint);
    }
}

pub(crate) fn lines_legacy_settings(home: &Path) -> (String, String) {
    (
        format!(
            "[wz warn] depot: {}/{LEGACY_SETTINGS_LEAF} belongs to an older whizzler and is ignored, so its depot settings and pins no longer apply",
            home.display()
        ),
        "[wz hint] set them again with whizzler depot pin <PATH> [--global]".to_string(),
    )
}

/// Also called by `checkup` paths that bypass locate_root.
pub fn warn_legacy_settings_once(home: &Path) {
    if crate::whereabouts::legacy_settings_file(home).is_none() {
        return;
    }
    if LEGACY_WARNED.swap(true, Ordering::SeqCst) {
        return;
    }
    let (warn, hint) = lines_legacy_settings(home);
    emit(&warn);
    emit(&hint);
}

// ----- sharing ----------------------------------------------------------------------

pub(crate) fn line_sharing(root: &Path, addr: &std::net::SocketAddr) -> String {
    format!("[wz note] depot: sharing {} read-only at http://{addr}", root.display())
}

pub(crate) fn say_sharing(root: &Path, addr: &std::net::SocketAddr) {
    emit(&line_sharing(root, addr));
}

pub(crate) fn line_share_refused(method: &str, path: &str, why: &str) -> String {
    format!("[wz note] depot: share refused {method} {path}: {why}")
}

pub(crate) fn say_share_refused(method: &str, path: &str, why: &str) {
    emit(&line_share_refused(method, path, why));
}

// ----- whole-tree restore -------------------------------------------------------------

/// Cargo-style status line (verb right-aligned to 12 columns), without colour.
pub(crate) fn line_cast_restored(profile: &str, secs: f64, artifacts: usize) -> String {
    format!(
        "{:>12} `{profile}` profile in {secs:.2}s (whole tree restored from the whizzler depot, {artifacts} artifact(s))",
        "Finished"
    )
}

pub(crate) fn say_cast_restored(profile: &str, secs: f64, artifacts: usize) {
    let line = line_cast_restored(profile, secs, artifacts);
    if std::io::stderr().is_terminal() {
        let verb_end = line.find("Finished").map(|i| i + "Finished".len()).unwrap_or(0);
        emit(&format!("\x1b[1;32m{}\x1b[0m{}", &line[..verb_end], &line[verb_end..]));
    } else {
        emit(&line);
    }
}

/// `[wz note] depot cast: {text}`; callers decide whether tracing is on.
pub(crate) fn line_cast_trace(text: &str) -> String {
    format!("[wz note] depot cast: {text}")
}

pub(crate) fn say_cast_trace(text: &str) {
    emit(&line_cast_trace(text));
}

pub(crate) fn cast_planned_by_index(ms: u128, hashed: usize) -> String {
    format!("planned in {ms} ms (clean by index, {hashed} file(s) hashed)")
}

pub(crate) fn cast_planned_by_status(ms: u128, status_ms: u128) -> String {
    format!("planned in {ms} ms (clean by git status, {status_ms} ms)")
}

pub(crate) fn cast_not_applicable(why: &str) -> String {
    format!("not applicable: {why}")
}

pub(crate) fn cast_refused_env(var: &str) -> String {
    format!("restore refused: {var} differs")
}

pub(crate) fn cast_refused_input(path: &str) -> String {
    format!("restore refused: {path} changed")
}

pub(crate) fn cast_refused_object(hex: &str) -> String {
    format!("restore refused: object {hex} is missing or damaged")
}

pub(crate) fn cast_refused_symlink(dir: &str) -> String {
    format!("restore refused: {dir} is a symlink")
}

pub(crate) fn cast_recorded(artifacts: usize, ms: u128) -> String {
    format!("recorded {artifacts} artifact(s) in {ms} ms")
}

pub(crate) fn cast_not_recorded(why: &str) -> String {
    format!("not recorded: {why}")
}

pub(crate) fn cast_recorder_spawned(target: &str) -> String {
    format!("recorder spawned for {target}")
}

pub(crate) fn cast_recorder_busy(target: &str) -> String {
    format!("recorder: lock busy, another recorder owns {target}")
}

/// `what` is `HEAD`, `tree` or `outputs`.
pub(crate) fn cast_recorder_aborted(what: &str) -> String {
    format!("recorder aborted: {what} changed")
}

pub(crate) fn cast_recorder_listing_failed(why: &str) -> String {
    format!("recorder: listing failed ({why})")
}

/// Recorder refuses its job (§12.24).
pub(crate) fn line_job_refused(path: &Path, why: &str) -> String {
    format!("[wz error] depot cast: refusing job {}: {why}", path.display())
}

pub(crate) fn say_job_refused(path: &Path, why: &str) {
    emit(&line_job_refused(path, why));
}

// ----- build-script cache -----------------------------------------------------------------

pub(crate) fn line_script_failed(path: &Path, err: &std::io::Error) -> String {
    format!("[wz error] depot yield: build script {} failed to start: {err}", path.display())
}

pub(crate) fn say_script_failed(path: &Path, err: &std::io::Error) {
    emit(&line_script_failed(path, err));
}

pub(crate) fn line_yield_hit(package: &str, ms: u128) -> String {
    format!("[wz note] depot yield: hit {package} ({ms} ms)")
}

pub(crate) fn line_yield_stored(package: &str, ms: u128) -> String {
    format!("[wz note] depot yield: stored {package} ({ms} ms)")
}

pub(crate) fn say_yield_line(line: &str) {
    emit(line);
}

// ----- session record ---------------------------------------------------------------------

/// The `exdev` record for a depot base directory (D3.12).
pub(crate) fn exdev_record(base: &Path) -> String {
    let dir: String = base.to_string_lossy().chars().map(|c| if c == '\t' || c == '\n' { ' ' } else { c }).collect();
    format!("{EXDEV_TAG}\t{dir}\n")
}

/// Appends the `exdev` record at most once per instance, creating the log if needed.
pub(crate) fn note_exdev(depot: &Depot) {
    if !depot.options().session_note || depot.inner.exdev_noted.swap(true, Ordering::SeqCst) {
        return;
    }
    let Some(log) = std::env::var_os(ENV_SESSION).filter(|v| !v.is_empty()) else { return };
    let record = exdev_record(&depot.base());
    let opened = crate::fsguard::guard_private(std::fs::OpenOptions::new().create(true).append(true)).open(Path::new(&log));
    if let Ok(mut file) = opened {
        file.write_all(record.as_bytes()).ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{scratch_dir, EnvGuard};

    /// Regression: one sweep-withheld line per run, naming the first place and the
    /// count of the others before the comma (D6.1).
    #[test]
    fn notices_sweep_withheld_is_one_line_with_a_count() {
        let path = Path::new("/d/ed1/ledger/abc");
        assert_eq!(
            line_sweep_withheld(path, "Permission denied", 0),
            "[wz warn] depot trim: /d/ed1/ledger/abc could not be read (Permission denied), so unreferenced objects were kept this time"
        );
        assert_eq!(
            line_sweep_withheld(path, "Permission denied", 2),
            "[wz warn] depot trim: /d/ed1/ledger/abc could not be read (Permission denied) (2 more unreadable), so unreferenced objects were kept this time"
        );
        assert!(!line_sweep_withheld(path, "x", 5).contains('\n'));
        assert_eq!(
            line_dangling_root(Path::new("/h/depot"), Path::new("/gone/depot")),
            "[wz warn] depot: root /h/depot points to /gone/depot, which does not exist; building uncached"
        );
    }

    #[test]
    fn notices_exact_texts() {
        assert_eq!(
            line_cast_restored("dev", 0.0412, 3),
            "    Finished `dev` profile in 0.04s (whole tree restored from the whizzler depot, 3 artifact(s))"
        );
        assert_eq!(
            line_share_refused("GET", "/ed1/casts/x", "not served"),
            "[wz note] depot: share refused GET /ed1/casts/x: not served"
        );
        assert_eq!(line_yield_hit("serde", 12), "[wz note] depot yield: hit serde (12 ms)");
        assert_eq!(line_cast_trace(&cast_refused_env("CC")), "[wz note] depot cast: restore refused: CC differs");
        let fault = PinFault::Untrusted {
            file: "/h/depot-pins.json".into(),
            reason: "its mode is 0666, which lets others write it".into(),
            fix: Some("chmod 600 /h/depot-pins.json".into()),
        };
        let (warn, hint) = lines_pin_ignored(&fault, Path::new("/h/depot"));
        assert_eq!(
            warn,
            "[wz warn] depot: ignoring /h/depot-pins.json: it is not trusted (its mode is 0666, which lets others write it); using the default depot /h/depot"
        );
        assert_eq!(hint.as_deref(), Some("[wz hint] chmod 600 /h/depot-pins.json"));
        assert_eq!(exdev_record(Path::new("/a\tb\nc")), "exdev\t/a b c\n");
    }

    #[test]
    fn notices_exdev_written_once_per_instance_and_creates_log() {
        let dir = scratch_dir("notices-exdev");
        let log = dir.join("session.log");
        let _guard = EnvGuard::set(ENV_SESSION, Some(log.to_str().unwrap()));
        let depot = Depot::at(dir.join("depot"));
        note_exdev(&depot);
        note_exdev(&depot);
        let text = std::fs::read_to_string(&log).unwrap();
        assert_eq!(text.matches("exdev\t").count(), 1);
        let quiet = depot.natives();
        note_exdev(&quiet);
        assert_eq!(std::fs::read_to_string(&log).unwrap(), text, "natives never notes");
    }
}
