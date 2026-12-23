//! What `checkup` shows about the toolchain (§8 health check). Read-only: nothing is
//! written to the caches, and every probe is bounded.

use std::path::Path;

use super::engine::{driver_fit, seek};
use super::pick::{resolve, toolchain_file_near, Remember};
use super::ToolchainPick;
use crate::chores::version::BuildStamp;
use crate::envplan::user_child_env;
use crate::seams::{Ctx, ToolchainView};
use crate::toolfacts::plugin_file::{driver_tag_of, read_vv_marker, sysroot_driver_tags, VersionMarker};
use crate::voice::lines;

const UNRESOLVED: &str = "unresolved";
const NOTHING_TO_MATCH: &str = "no plugin to match";

pub(super) fn survey(ctx: &Ctx) -> Option<ToolchainView> {
    let env = user_child_env();
    let (plugin, _) = seek(ctx, false);
    let marker = plugin.as_deref().and_then(read_vv_marker);
    let skew = marker.as_ref().and_then(|m| skew_note(m, &BuildStamp::of_this_build(&ctx.self_exe).toolchains));
    let view = match resolve(ctx, &env, plugin.as_deref(), Remember::No) {
        Ok(pick) => {
            let plugin_match = match plugin.as_deref() {
                Some(path) => match_note(path, marker.as_ref(), &pick),
                None => Ok(NOTHING_TO_MATCH.to_string()),
            };
            ToolchainView {
                active: pick.display_name(),
                source: pick.source.clone(),
                toolchain_file: pick.toolchain_file.clone(),
                plugin,
                plugin_match,
                skew,
            }
        }
        Err(said) => ToolchainView {
            active: UNRESOLVED.to_string(),
            source: said.text.clone(),
            toolchain_file: toolchain_file_near(&ctx.cwd).map(|(path, _)| path),
            plugin,
            plugin_match: Err(said.text),
            skew,
        },
    };
    Some(view)
}

fn match_note(plugin: &Path, marker: Option<&VersionMarker>, pick: &ToolchainPick) -> Result<String, String> {
    let linked_driver = driver_tag_of(plugin);
    let active = pick.display_name();
    match driver_fit(linked_driver.as_deref(), &sysroot_driver_tags(&pick.sysroot), marker, pick) {
        Ok(()) => {
            let built_for = marker.map(|m| m.toolchain.clone()).or(linked_driver).unwrap_or_else(|| "the plugin".to_string());
            Ok(format!("{built_for} matches {active}"))
        }
        Err(plugin_tc) => Err(lines::reason_mismatch(&plugin_tc, &active)),
    }
}

/// A note when the plugin's toolchain is not one this whizzler was released with.
pub(super) fn skew_note(marker: &VersionMarker, released_with: &[String]) -> Option<String> {
    if released_with.is_empty() || released_with.iter().any(|tc| tc == &marker.toolchain) {
        return None;
    }
    Some(format!("plugin was built for {}, this whizzler expects {}", marker.toolchain, released_with.join(" or ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker_for(toolchain: &str) -> VersionMarker {
        VersionMarker { banner: String::new(), release: None, commit_hash: None, host: None, toolchain: toolchain.into() }
    }

    #[test]
    fn skew_note_is_silent_when_the_toolchain_is_expected_or_unknown() {
        let marker = marker_for("nightly-2026-11-13");
        assert_eq!(skew_note(&marker, &[]), None);
        assert_eq!(skew_note(&marker, &["nightly-2026-11-13".to_string()]), None);
    }

    #[test]
    fn skew_note_names_both_sides_when_they_differ() {
        let note = skew_note(&marker_for("nightly-2026-10-01"), &["nightly-2026-11-13".to_string()]).unwrap();
        assert!(note.contains("nightly-2026-10-01") && note.contains("nightly-2026-11-13"));
    }
}
