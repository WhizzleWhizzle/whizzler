//! Output: bracket-tagged diagnostics, Cargo-style status lines, once-guards.

pub mod exit;
pub mod lines;

use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::{IsTerminal, Write};
use std::sync::Mutex;

use crate::seams::RunCode;
use lines::Said;

/// Width of the right-aligned verb of a status line (Cargo's layout).
pub const STATUS_VERB_WIDTH: usize = 12;

static ONCE_KEYS: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Where the binary's stderr diagnostics and status lines go.
#[derive(Clone, Debug)]
pub struct Voice {
    colour: bool,
}

/// Whether status lines are coloured: `NO_COLOR` (any non-empty value) turns colour
/// off; otherwise `CARGO_TERM_COLOR=always|never` decides, and `auto` (or anything
/// else, or unset) colours only a terminal.
pub fn colour_wanted(no_color: Option<&OsStr>, term_color: Option<&OsStr>, stderr_is_tty: bool) -> bool {
    if no_color.is_some_and(|v| !v.is_empty()) {
        return false;
    }
    match term_color.and_then(OsStr::to_str) {
        Some("always") => true,
        Some("never") => false,
        _ => stderr_is_tty,
    }
}

impl Voice {
    pub fn new(colour: bool) -> Voice {
        Voice { colour }
    }

    /// A voice for the real stderr, honouring `NO_COLOR` and `CARGO_TERM_COLOR`.
    pub fn for_stderr() -> Voice {
        Voice::new(colour_wanted(
            std::env::var_os("NO_COLOR").as_deref(),
            std::env::var_os("CARGO_TERM_COLOR").as_deref(),
            std::io::stderr().is_terminal(),
        ))
    }

    pub fn error(&self, msg: &str, hint: Option<&str>) {
        emit(&tagged("error", msg, hint));
    }

    pub fn warn(&self, msg: &str, hint: Option<&str>) {
        emit(&tagged("warn", msg, hint));
    }

    pub fn note(&self, msg: &str) {
        emit(&tagged("note", msg, None));
    }

    /// A Cargo-style status line: verb right-aligned to 12 columns, bold green on a TTY.
    pub fn status(&self, verb: &str, rest: &str) {
        emit(&format!("{}\n", cargo_style_row(verb, rest, self.colour)));
    }

    /// True the first time `key` is seen in this process.
    pub fn once(&self, key: &str) -> bool {
        let mut guard = ONCE_KEYS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.get_or_insert_with(HashSet::new).insert(key.to_string())
    }

    /// Prints the not-implemented error (Appendix A §6) and returns exit 1.
    pub fn unfinished_role(&self, what: &str) -> RunCode {
        self.say_error(&lines::role_not_ready(what));
        RunCode::FAILED
    }

    pub fn say_error(&self, said: &Said) {
        self.error(&said.text, said.hint.as_deref());
    }

    pub fn say_warn(&self, said: &Said) {
        self.warn(&said.text, said.hint.as_deref());
    }

    pub fn say_note(&self, said: &Said) {
        emit(&tagged("note", &said.text, said.hint.as_deref()));
    }

    /// Prints a usage error and returns exit 2.
    pub fn usage(&self, said: &Said) -> RunCode {
        self.say_error(said);
        RunCode::USAGE
    }

    /// Prints a command failure and returns exit 1.
    pub fn failure(&self, said: &Said) -> RunCode {
        self.say_error(said);
        RunCode::FAILED
    }

    pub fn status_pair(&self, pair: (&str, String)) {
        self.status(pair.0, &pair.1);
    }
}

/// The text of one diagnostic, with its hint line.
pub fn tagged(tag: &str, msg: &str, hint: Option<&str>) -> String {
    let mut out = format!("[wz {tag}] {msg}\n");
    if let Some(hint) = hint {
        out.push_str(&format!("[wz hint] {hint}\n"));
    }
    out
}

/// One status line without its newline.
pub fn cargo_style_row(verb: &str, rest: &str, colour: bool) -> String {
    let padded = format!("{verb:>STATUS_VERB_WIDTH$}");
    if colour { format!("\x1b[1;32m{padded}\x1b[0m {rest}") } else { format!("{padded} {rest}") }
}

/// Writes command output to stdout. A closed pipe (`whizzler --help | true`) ends the
/// process quietly with exit 0; other write errors are ignored.
pub fn put_out(text: &str) {
    let mut out = std::io::stdout().lock();
    let written = out.write_all(text.as_bytes()).and_then(|()| out.flush());
    if written.as_ref().is_err_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe) {
        std::process::exit(0);
    }
}

/// `put_out` with a trailing newline.
pub fn put_line(text: &str) {
    put_out(&format!("{text}\n"));
}

fn emit(text: &str) {
    // Best effort: a closed stderr is no reason to fail.
    let mut err = std::io::stderr().lock();
    err.write_all(text.as_bytes()).ok();
    err.flush().ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_status_verbs_are_right_aligned_to_twelve_columns() {
        assert_eq!(cargo_style_row("Restored", "3 of 4 units", false), "    Restored 3 of 4 units");
        assert_eq!(cargo_style_row("Fast-patched", "x", false), "Fast-patched x");
        assert_eq!(cargo_style_row("Halted", "2 pool worker(s)", false), "      Halted 2 pool worker(s)");
        assert_eq!(cargo_style_row("Installed", "x", true), "\x1b[1;32m   Installed\x1b[0m x");
    }

    #[test]
    fn voice_colour_follows_no_color_and_cargo_term_color() {
        let os = |s: &'static str| Some(OsStr::new(s));
        assert!(colour_wanted(None, None, true));
        assert!(!colour_wanted(None, None, false), "no TTY, no colour");
        assert!(!colour_wanted(os("1"), None, true));
        assert!(!colour_wanted(os("1"), os("always"), true), "NO_COLOR wins");
        assert!(colour_wanted(os(""), None, true), "empty NO_COLOR is unset");
        assert!(!colour_wanted(None, os("never"), true));
        assert!(colour_wanted(None, os("always"), false));
        assert!(!colour_wanted(None, os("auto"), false));
        assert!(colour_wanted(None, os("auto"), true));
    }

    #[test]
    fn voice_tags_errors_and_hints() {
        assert_eq!(tagged("error", "bad", Some("fix")), "[wz error] bad\n[wz hint] fix\n");
        assert_eq!(tagged("note", "n", None), "[wz note] n\n");
    }

    #[test]
    fn voice_once_guard_fires_once_per_key() {
        let voice = Voice::new(false);
        assert!(voice.once("voice-test-key"));
        assert!(!voice.once("voice-test-key"));
        assert!(voice.once("voice-test-key-2"));
    }
}
