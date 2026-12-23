//! Compiling a unit again after its worker failed part-way (§4: a worker that dies, closes
//! the stream early or breaks the protocol is a pool failure, not a compile error).
//!
//! Output keeps streaming line by line: Cargo's pipelining needs each `artifact`
//! notification as soon as rustc prints it, so buffering a whole compile is not an
//! option. Instead the second run is filtered: it prints the same lines, and every line
//! Cargo has already been shown is swallowed once, so Cargo never sees an `artifact`
//! notification or a diagnostic twice (a repeated notification would be acted on again;
//! a repeated diagnostic would be counted again). Stdout skips the prefix already shown.
//! A partial stderr line is never shown from a broken stream (see `wire::pump_frames`).

use std::collections::HashMap;

use crate::seams::DiagSink;

/// What Cargo has already been shown of one unit, consumed as a second run repeats it.
#[derive(Debug, Default)]
pub struct EncoreLedger {
    lines: HashMap<Vec<u8>, usize>,
    stdout: Vec<u8>,
    stdout_at: usize,
}

impl EncoreLedger {
    /// A ledger of `stderr` (whole lines) and `stdout` (bytes) as Cargo received them.
    pub fn from_shown(stderr: &[u8], stdout: &[u8]) -> EncoreLedger {
        let mut lines: HashMap<Vec<u8>, usize> = HashMap::new();
        for line in stderr.split_inclusive(|&b| b == b'\n') {
            *lines.entry(line.to_vec()).or_default() += 1;
        }
        EncoreLedger { lines, stdout: stdout.to_vec(), stdout_at: 0 }
    }

    /// True when `line` was shown already; it is then swallowed (each shown line
    /// swallows exactly one repeat).
    pub fn swallow_line(&mut self, line: &[u8]) -> bool {
        match self.lines.get_mut(line) {
            Some(left) if *left > 0 => {
                *left -= 1;
                true
            }
            _ => false,
        }
    }

    /// The part of `bytes` Cargo has not seen: the shown stdout prefix is skipped; once
    /// the outputs differ, everything after the common part is new.
    pub fn fresh_stdout<'b>(&mut self, bytes: &'b [u8]) -> &'b [u8] {
        let shown = &self.stdout[self.stdout_at..];
        let common = shown.iter().zip(bytes).take_while(|(a, b)| a == b).count();
        self.stdout_at += common;
        if common < bytes.len() && common < shown.len() {
            self.stdout_at = self.stdout.len();
        }
        &bytes[common..]
    }
}

/// Whether a forwarded stderr line told Cargo about an output file (rustc's JSON
/// `artifact` notification); Cargo may start dependent units on it at once.
pub fn announces_artifact(line: &[u8]) -> bool {
    memchr::memmem::find(line, b"\"$message_type\":\"artifact\"").is_some()
}

/// The pool's sink in front of the caller's: records what reached Cargo, notes artifact
/// notifications, and after [`EncoreGuard::rearm`] swallows what a new attempt repeats.
pub struct EncoreGuard<'s> {
    inner: &'s mut dyn DiagSink,
    shown_err: Vec<u8>,
    shown_out: Vec<u8>,
    ledger: EncoreLedger,
    announced: bool,
}

impl<'s> EncoreGuard<'s> {
    pub fn new(inner: &'s mut dyn DiagSink) -> EncoreGuard<'s> {
        EncoreGuard { inner, shown_err: Vec::new(), shown_out: Vec::new(), ledger: EncoreLedger::default(), announced: false }
    }

    /// Whether anything reached Cargo.
    pub fn shown_any(&self) -> bool {
        !self.shown_err.is_empty() || !self.shown_out.is_empty()
    }

    /// Whether an output file was announced to Cargo.
    pub fn announced(&self) -> bool {
        self.announced
    }

    /// Prepares for another attempt of the same compile: everything shown so far is
    /// swallowed once more.
    pub fn rearm(&mut self) {
        self.ledger = EncoreLedger::from_shown(&self.shown_err, &self.shown_out);
    }
}

impl DiagSink for EncoreGuard<'_> {
    fn stderr_line(&mut self, line: &[u8]) {
        if self.ledger.swallow_line(line) {
            return;
        }
        self.announced |= announces_artifact(line);
        self.shown_err.extend_from_slice(line);
        self.inner.stderr_line(line);
    }

    fn stdout_bytes(&mut self, bytes: &[u8]) {
        let fresh = self.ledger.fresh_stdout(bytes);
        if fresh.is_empty() {
            return;
        }
        self.shown_out.extend_from_slice(fresh);
        self.inner.stdout_bytes(fresh);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Heard {
        err: Vec<Vec<u8>>,
        out: Vec<u8>,
    }

    impl DiagSink for Heard {
        fn stderr_line(&mut self, line: &[u8]) {
            self.err.push(line.to_vec());
        }
        fn stdout_bytes(&mut self, bytes: &[u8]) {
            self.out.extend_from_slice(bytes);
        }
    }

    const META: &[u8] = b"{\"$message_type\":\"artifact\",\"artifact\":\"/t/libx.rmeta\",\"emit\":\"metadata\"}\n";

    #[test]
    fn encore_ledger_swallows_each_shown_line_once() {
        let mut ledger = EncoreLedger::from_shown(b"warning: a\nwarning: a\nnote\n", b"");
        assert!(ledger.swallow_line(b"warning: a\n"));
        assert!(ledger.swallow_line(b"note\n"));
        assert!(ledger.swallow_line(b"warning: a\n"));
        assert!(!ledger.swallow_line(b"warning: a\n"), "a third copy was never shown");
        assert!(!ledger.swallow_line(b"error: new\n"));
    }

    #[test]
    fn encore_ledger_skips_the_shown_stdout_prefix() {
        let mut ledger = EncoreLedger::from_shown(b"", b"abcdef");
        assert_eq!(ledger.fresh_stdout(b"abc"), b"");
        assert_eq!(ledger.fresh_stdout(b"defgh"), b"gh");
        assert_eq!(ledger.fresh_stdout(b"ij"), b"ij");
        let mut diverged = EncoreLedger::from_shown(b"", b"abcdef");
        assert_eq!(diverged.fresh_stdout(b"abXY"), b"XY");
        assert_eq!(diverged.fresh_stdout(b"cdef"), b"cdef", "after a difference nothing more is skipped");
    }

    #[test]
    fn encore_guard_records_announces_and_filters_a_second_attempt() {
        let mut heard = Heard::default();
        {
            let mut guard = EncoreGuard::new(&mut heard);
            assert!(!guard.shown_any());
            guard.stderr_line(b"warning: unused\n");
            assert!(!guard.announced());
            guard.stderr_line(META);
            guard.stdout_bytes(b"out1");
            assert!(guard.shown_any() && guard.announced());
            guard.rearm();
            guard.stderr_line(b"warning: unused\n");
            guard.stderr_line(META);
            guard.stdout_bytes(b"out1out2");
            guard.stderr_line(b"warning: late\n");
            guard.rearm();
            for line in [&b"warning: unused\n"[..], META, b"warning: late\n", b"done\n"] {
                guard.stderr_line(line);
            }
        }
        assert_eq!(heard.err, vec![b"warning: unused\n".to_vec(), META.to_vec(), b"warning: late\n".to_vec(), b"done\n".to_vec()]);
        assert_eq!(heard.out, b"out1out2");
        assert!(announces_artifact(META));
        assert!(!announces_artifact(b"{\"$message_type\":\"diagnostic\",\"message\":\"artifact\"}\n"));
    }
}
