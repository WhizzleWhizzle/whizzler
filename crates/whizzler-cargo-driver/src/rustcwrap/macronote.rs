//! Host-macro notes (spec §3.6 "host-macro records", §3.7 attribution; design file table):
//! `<P>/.wz-hostmacro/<crate>-<hash>.note`, content `<backend ID>\t<reason>\n`.
//!
//! A host-side unit (proc-macro or host library) that crashed the plugin leaves a note, so
//! later builds compile it with LLVM straight away (`note`) instead of failing and retrying
//! the whole build with macros off again. A note written for another plugin is retried with
//! whizzler (`retry`) and removed once that compile succeeds (`clear`). The hash covers the
//! rustc ID and the unit's hashed arguments; `<P>` follows the plugin's profile-directory rule.

use std::path::{Path, PathBuf};

use crate::keys::{Keyer, MACRO_NOTE_TAG};

/// Directory name of the notes under the profile directory.
const NOTE_DIR_LEAF: &str = ".wz-hostmacro";

/// `<P>` for a unit whose outputs go to `out_dir`: the nearest ancestor named `debug` or
/// `release`, otherwise the output directory itself (the rlib's parent).
pub fn profile_home(out_dir: &Path) -> PathBuf {
    out_dir
        .ancestors()
        .find(|dir| dir.file_name().is_some_and(|name| name == "debug" || name == "release"))
        .unwrap_or(out_dir)
        .to_path_buf()
}

/// The note file for this unit.
pub fn macro_note_file(profile_home: &Path, krate: &str, rustc_id: &str, hashed_args: &[String]) -> PathBuf {
    let mut keyer = Keyer::new(MACRO_NOTE_TAG, false);
    keyer.field("rustc", rustc_id);
    for arg in hashed_args {
        keyer.field("arg", arg);
    }
    let (hash, _) = keyer.finish();
    let short = &hash.as_str()[..16];
    profile_home.join(NOTE_DIR_LEAF).join(format!("{krate}-{short}.note"))
}

/// A note's backend ID and reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MacroNote {
    pub engine: String,
    pub reason: String,
}

pub fn read_macro_note(file: &Path) -> Option<MacroNote> {
    let text = std::fs::read_to_string(file).ok()?;
    let (engine, reason) = text.lines().next()?.split_once('\t')?;
    Some(MacroNote { engine: engine.to_string(), reason: reason.to_string() })
}

/// Writes the note (temp sibling + rename). Errors are ignored: a missing note only costs
/// a retry on the next build.
pub fn write_macro_note(file: &Path, engine: &str, reason: &str) {
    let Some(dir) = file.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let reason = reason.replace(['\n', '\r', '\t'], " ");
    let temp = dir.join(format!(".{}.{}", file.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(), std::process::id()));
    if std::fs::write(&temp, format!("{engine}\t{reason}\n")).is_ok() && std::fs::rename(&temp, file).is_err() {
        let _ = std::fs::remove_file(&temp);
    }
}

pub fn drop_macro_note(file: &Path) -> bool {
    std::fs::remove_file(file).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_live_under_the_profile_dir_and_round_trip() {
        assert_eq!(profile_home(Path::new("/w/target/debug/deps")), PathBuf::from("/w/target/debug"));
        assert_eq!(profile_home(Path::new("/w/target/x86_64-apple-darwin/release/deps")), PathBuf::from("/w/target/x86_64-apple-darwin/release"));
        assert_eq!(profile_home(Path::new("/w/target/custom/deps")), PathBuf::from("/w/target/custom/deps"));

        let base = std::env::temp_dir().join(format!("wz-macronote-{}", std::process::id()));
        let args = vec!["--crate-name".to_string(), "m".to_string()];
        let file = macro_note_file(&base, "m", "r1", &args);
        assert!(file.starts_with(base.join(".wz-hostmacro")));
        assert!(file.file_name().unwrap().to_string_lossy().starts_with("m-"));
        assert_ne!(file, macro_note_file(&base, "m", "r2", &args), "another rustc, another note");
        assert_eq!(read_macro_note(&file), None);
        write_macro_note(&file, "whizzler:aa", "panicked\tbadly");
        assert_eq!(read_macro_note(&file), Some(MacroNote { engine: "whizzler:aa".into(), reason: "panicked badly".into() }));
        assert!(drop_macro_note(&file));
        assert_eq!(read_macro_note(&file), None);
        let _ = std::fs::remove_dir_all(&base);
    }
}
