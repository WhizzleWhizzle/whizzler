//! One opt-in record per attempted native revision. Buffer all marks until
//! after acknowledgement so the hot path never waits for a trace reader.
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::time::Instant;

pub(super) fn enabled() -> bool {
    wz_runtime::conductor::env_registry::flag_is_on(
        std::env::var_os(crate::envplan::names::TIME).as_deref(),
    )
}

pub(super) struct Timing {
    active: Option<(&'static str, Instant)>,
    phases: BTreeMap<&'static str, u128>,
    revision: usize,
}

impl Timing {
    pub fn start(enabled: bool, revision: usize, scan: Option<Instant>, detected: Instant) -> Self {
        let mut phases = BTreeMap::new();
        if enabled && let Some(scan) = scan {
            phases.insert("snapshot", detected.duration_since(scan).as_nanos());
        }
        Self {
            active: enabled.then_some(("debounce", detected)),
            phases,
            revision,
        }
    }

    // Repeated phases (e.g. a dependency and several images) accumulate
    // exclusively, including the last attempted phase on a failed build.
    pub fn enter(&mut self, name: &'static str) {
        if let Some((previous, start)) = self.active {
            let now = Instant::now();
            *self.phases.entry(previous).or_default() += now.duration_since(start).as_nanos();
            self.active = Some((name, now));
        }
    }

    pub fn finish(mut self, outcome: &str) {
        if self.active.is_none() {
            return;
        }
        self.enter("done");
        // Wall time only aligns the trace with the external probe. Phase
        // durations and the benchmark's save-to-output clock are monotonic.
        let end_us = crate::session::epoch_micros();
        let event = serde_json::json!({
            "revision": self.revision, "outcome": outcome,
            "phases_ns": self.phases, "end_us": end_us,
        });
        let _ = writeln!(io::stderr().lock(), "wz-native-timing {event}");
    }
}
