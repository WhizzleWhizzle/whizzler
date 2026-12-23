//! `whizzler footprint [<DIR>]`.

use std::path::PathBuf;

use whizzler_depot::{iec_size, measure_footprint};

use super::{print_json, text_or_json};
use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
use crate::surface::values::ReportFormat;
use crate::voice::lines;

pub fn show_footprint(ctx: &Ctx, m: &Matches) -> RunCode {
    let shown = m.positionals.first().map_or_else(|| ".".to_string(), |d| d.to_string_lossy().into_owned());
    let dir = m.positionals.first().map_or_else(|| ctx.cwd.clone(), |d| ctx.cwd.join(PathBuf::from(d)));
    let figures = match measure_footprint(&dir) {
        Ok(figures) => figures,
        Err(e) => return ctx.voice.failure(&lines::footprint_failed(&shown, &e.to_string())),
    };
    match text_or_json(m) {
        ReportFormat::Json => print_json(&serde_json::json!({
            "dir": dir.to_string_lossy(),
            "on_disk_bytes": figures.on_disk,
            "apparent_bytes": figures.apparent,
            "shared_bytes": figures.shared,
            "files": figures.files,
        })),
        _ => crate::voice::put_line(&lines::footprint_result(
                &shown,
                &iec_size(figures.on_disk),
                &iec_size(figures.apparent),
                &iec_size(figures.shared)
            )
        ),
    }
    RunCode::OK
}
