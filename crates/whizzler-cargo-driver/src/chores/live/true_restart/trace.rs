//! Opt-in timings for a single live session. Zero-duration events mark outcomes.
use std::io::{self, Write};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use crate::envplan::child::ConductorEnv;

static ENABLED: LazyLock<bool> = LazyLock::new(|| enabled(&ConductorEnv::inherit()));

fn enabled(env: &ConductorEnv) -> bool {
    env.text("WHIZZLER_LIVE_TRACE") == Some("1")
}

pub(super) fn span(revision: usize, phase: &str, elapsed: Duration) {
    if *ENABLED {
        write_span(&mut io::stderr().lock(), revision, phase, elapsed);
    }
}

fn write_span(out: &mut impl Write, revision: usize, phase: &str, elapsed: Duration) {
    if !phase.starts_with(|c: char| c.is_ascii_lowercase())
        || !phase.split('_').all(|word| {
            !word.is_empty() && word.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        })
    {
        return;
    }
    let us = elapsed.as_micros();
    let line = format!("wz-live-trace rev={revision} phase={phase} us={us}\n");
    let _ = out.write_all(line.as_bytes());
}

pub(super) fn event(revision: usize, phase: &str) {
    span(revision, phase, Duration::ZERO);
}

// Emit on early returns as well, including failed builds and partial copies.
pub(super) struct Timer {
    revision: usize,
    phase: &'static str,
    start: Instant,
}

pub(super) fn timer(revision: usize, phase: &'static str) -> Option<Timer> {
    (*ENABLED).then(|| Timer {
        revision,
        phase,
        start: Instant::now(),
    })
}

impl Drop for Timer {
    fn drop(&mut self) {
        span(self.revision, self.phase, self.start.elapsed());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_literal_one_enables_tracing() {
        assert!(!enabled(&ConductorEnv::default()));
        for value in ["", "0", "true", "01", "1 ", "1"] {
            let env = ConductorEnv::from_text_pairs(&[("WHIZZLER_LIVE_TRACE", value)]);
            assert_eq!(enabled(&env), value == "1");
        }
    }

    #[test]
    fn spans_are_single_lines_in_whole_microseconds() {
        let mut out = Vec::new();
        for bad in ["", "Bad", "one__two", "a/b", "a b", "x\ny"] {
            write_span(&mut out, 9, bad, Duration::ZERO);
        }
        write_span(&mut out, 9, "stage_copy", Duration::from_nanos(42_999));
        assert_eq!(out, b"wz-live-trace rev=9 phase=stage_copy us=42\n");
    }
}
