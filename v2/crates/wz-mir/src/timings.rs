//! Zero-dependency `WHIZZLER_TIMINGS_LOG` TSV appender for backend `phase`,
//! `delta`, and `snapshot` telemetry rows consumed by `whizzler timeline` and
//! `bench/edit_paths.py`.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::time::UNIX_EPOCH;

use crate::pruning_loader::VaultStats;

/// Microseconds since the Unix epoch (matches `whizzler-cargo-driver::session::epoch_micros`).
pub fn epoch_micros() -> u64 {
    UNIX_EPOCH
        .elapsed()
        .map_or(0, |d| u64::try_from(d.as_micros()).unwrap_or(u64::MAX))
}

fn timings_log_path() -> Option<PathBuf> {
    let raw = std::env::var_os("WHIZZLER_TIMINGS_LOG")?;
    if raw.is_empty() {
        return None;
    }
    Some(PathBuf::from(raw))
}

fn timings_tag() -> String {
    match std::env::var("__WHIZZLER_TIMINGS_ID") {
        Ok(v) if !v.is_empty() => flatten_field(&v),
        _ => "-".to_owned(),
    }
}

fn flatten_field(text: &str) -> String {
    text.replace(['\t', '\n', '\r'], " ")
}

fn append_row(fields: &[String]) {
    let Some(path) = timings_log_path() else {
        return;
    };
    let mut line = fields.join("\t");
    line.push('\n');
    let mut opts = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let _ = opts
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| f.write_all(line.as_bytes()));
}

/// Records `phase\t<crate>\t<phase>\t<start_us>\t<end_us>\t<tag>`.
pub fn record_phase(krate: &str, phase: &str, start_us: u64, end_us: u64) {
    if timings_log_path().is_none() {
        return;
    }
    append_row(&[
        "phase".to_owned(),
        flatten_field(krate),
        flatten_field(phase),
        start_us.to_string(),
        end_us.to_string(),
        timings_tag(),
    ]);
}

/// Records `delta\t<crate>\t<diff_us>\t<lower_us>\t<codegen_us>\t<bytes>\t<tag>`.
pub fn record_delta(krate: &str, diff_us: u64, lower_us: u64, codegen_us: u64, bytes: u64) {
    if timings_log_path().is_none() {
        return;
    }
    append_row(&[
        "delta".to_owned(),
        flatten_field(krate),
        diff_us.to_string(),
        lower_us.to_string(),
        codegen_us.to_string(),
        bytes.to_string(),
        timings_tag(),
    ]);
}

/// Records the 11-column `snapshot` row:
/// `snapshot\t<crate>\t<route>\t<pub>\t<changed>\t<copied>\t<size>\t<ns>\tram\t<ram_opens>\t<tag>`.
pub fn record_snapshot(krate: &str, route: &str, stats: VaultStats) {
    if timings_log_path().is_none() {
        return;
    }
    append_row(&[
        "snapshot".to_owned(),
        flatten_field(krate),
        flatten_field(route),
        stats.publishes.to_string(),
        stats.changed.to_string(),
        stats.copied.to_string(),
        stats.copied_bytes.to_string(),
        stats.publish_ns.to_string(),
        "ram".to_owned(),
        stats.ram_opens.to_string(),
        timings_tag(),
    ]);
}
