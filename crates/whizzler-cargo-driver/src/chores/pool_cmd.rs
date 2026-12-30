//! `whizzler pool list` and `whizzler pool shutdown`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{print_json, text_or_json};
use crate::poolmap::{HAIL_TIMEOUT, HandStatus, Lane, badge_pid, dismiss_crew, hail, sight_crew};
use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
use crate::surface::values::ReportFormat;
use crate::voice::lines;

/// One `pool list` row.
#[derive(Clone, Debug)]
pub struct CrewRow {
    pub lane: Lane,
    pub berth: u8,
    pub status: HandStatus,
    pub pid: Option<u32>,
    pub socket: PathBuf,
}

/// PINGs every socket in every rendezvous dir, in parallel, each bounded by `timeout`.
pub fn survey_crew(home: &Path, timeout: Duration) -> Vec<CrewRow> {
    let sightings = sight_crew(home);
    std::thread::scope(|scope| {
        let probes: Vec<_> = sightings
            .iter()
            .map(|s| scope.spawn(move || hail(&s.socket, timeout)))
            .collect();
        sightings
            .iter()
            .zip(probes)
            .map(|(s, probe)| {
                let status = probe.join().unwrap_or(HandStatus::Stale);
                let pid = match status {
                    HandStatus::Ready { pid } => pid.or_else(|| badge_pid(&s.badge)),
                    HandStatus::Stale => badge_pid(&s.badge),
                    HandStatus::Dead => None,
                };
                CrewRow { lane: s.lane, berth: s.berth, status, pid, socket: s.socket.clone() }
            })
            .collect()
    })
}

pub fn list_pool(ctx: &Ctx, m: &Matches) -> RunCode {
    let rows = survey_crew(&ctx.home, HAIL_TIMEOUT);
    let ready = rows.iter().filter(|r| matches!(r.status, HandStatus::Ready { .. })).count();
    match text_or_json(m) {
        ReportFormat::Json => {
            let workers: Vec<_> = rows
                .iter()
                .map(|r| {
                    serde_json::json!({
                        "lane": r.lane.shown(),
                        "slot": r.berth,
                        "state": r.status.word(),
                        "pid": r.pid,
                        "socket": r.socket.to_string_lossy(),
                    })
                })
                .collect();
            print_json(&serde_json::json!({ "workers": workers, "ready": ready }));
        }
        _ => {
            for r in &rows {
                let pid = r.pid.map_or_else(|| "-".to_string(), |p| p.to_string());
                crate::voice::put_line(&lines::pool_row(r.lane.shown(), &r.berth.to_string(), r.status.word(), &pid, &r.socket));
            }
            crate::voice::put_line(&lines::pool_ready_count(ready));
        }
    }
    RunCode::OK
}

pub fn shutdown_pool(ctx: &Ctx) -> RunCode {
    #[cfg(unix)]
    let _ = crate::nativecc::metal_tscc::shutdown_daemons(&ctx.home);
    crate::voice::put_line(&lines::pool_halted(dismiss_crew(&ctx.home, HAIL_TIMEOUT)));
    RunCode::OK
}
