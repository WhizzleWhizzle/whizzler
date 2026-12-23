//! `rustc -vV`: asking it (bounded), reading its fields, and the `-vV` cache
//! `$WHIZZLER_HOME/cache/toolfacts/<sha of path+stat>.vv` (D5).

use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use wz_runtime::conductor::sha256::Sha256;

use super::pick::Remember;
use crate::envplan::child::ConductorEnv;
use crate::toolfacts::run::run_bounded;
use crate::toolfacts::rustup::RUSTUP_ASK_SPAN;

const CACHE_AREA: &str = "cache";
const VV_AREA: &str = "toolfacts";
const VV_SUFFIX: &str = "vv";
const VV_KEY_TAG: &str = "whizzler-toolfacts/k1";

/// The stat identity of a file: what a cached answer about it is keyed by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FileMark {
    pub dev: u64,
    pub ino: u64,
    pub len: u64,
    pub mod_ns: i128,
    pub chg_ns: i128,
}

impl FileMark {
    pub fn of(meta: &Metadata) -> FileMark {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let ns = |secs: i64, nanos: i64| i128::from(secs) * 1_000_000_000 + i128::from(nanos);
            FileMark {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mod_ns: ns(meta.mtime(), meta.mtime_nsec()),
                chg_ns: ns(meta.ctime(), meta.ctime_nsec()),
            }
        }
        #[cfg(not(unix))]
        {
            let since = |t: std::io::Result<SystemTime>| {
                t.ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos() as i128)
            };
            let mod_ns = since(meta.modified());
            FileMark { dev: 0, ino: 0, len: meta.len(), mod_ns, chg_ns: mod_ns }
        }
    }
}

/// The fields of a `rustc -vV` answer that the build needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BannerFacts {
    pub release: String,
    pub commit: Option<String>,
    pub host: String,
    pub nightly: bool,
}

/// Reads `release:`, `commit-hash:` and `host:`; `None` unless it is a `rustc` banner with a release.
pub(super) fn banner_facts(banner: &str) -> Option<BannerFacts> {
    if !banner.starts_with("rustc ") {
        return None;
    }
    let field = |name: &str| {
        banner
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    };
    let release = field("release:")?;
    let commit = field("commit-hash:").filter(|c| c != "unknown");
    let host = field("host:").unwrap_or_default();
    let nightly = release.contains("-nightly") || release.contains("-dev");
    Some(BannerFacts { release, commit, host, nightly })
}

/// `rustc -vV` of `rustc`, through the cache when its stat identity is unchanged.
/// A fresh answer is remembered only when the binary is settled and `remember` allows it.
pub(super) fn banner_of(rustc: &Path, env: &ConductorEnv, home: &Path, remember: Remember) -> Option<String> {
    let meta = std::fs::metadata(rustc).ok();
    let slot = meta.as_ref().map(|m| vv_slot(home, rustc, &FileMark::of(m)));
    if let Some(text) = slot.as_deref().and_then(|s| std::fs::read_to_string(s).ok())
        && banner_facts(&text).is_some()
    {
        return Some(text);
    }
    let mut cmd = Command::new(rustc);
    cmd.arg("-vV");
    env.apply(&mut cmd);
    let out = run_bounded(&mut cmd, RUSTUP_ASK_SPAN).ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    if !out.status.success() || banner_facts(&text).is_none() {
        return None;
    }
    if remember == Remember::Yes
        && let (Some(slot), Some(meta)) = (slot, meta)
        && whizzler_depot::has_quiesced(&meta, SystemTime::now())
    {
        let _ = whizzler_depot::swap_in_owner_note(&slot, text.as_bytes());
    }
    Some(text)
}

/// `<home>/cache/toolfacts/<sha of path + stat identity>.vv`.
pub(super) fn vv_slot(home: &Path, rustc: &Path, mark: &FileMark) -> PathBuf {
    let mut sha = Sha256::new();
    sha.field(VV_KEY_TAG);
    sha.field(rustc.as_os_str().as_encoded_bytes());
    for number in [mark.dev.to_string(), mark.ino.to_string(), mark.len.to_string(), mark.mod_ns.to_string(), mark.chg_ns.to_string()] {
        sha.field(number.as_bytes());
    }
    home.join(CACHE_AREA).join(VV_AREA).join(format!("{}.{VV_SUFFIX}", sha.hex()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NIGHTLY: &str = "rustc 1.94.0-nightly (0123456789 2026-11-13)\nbinary: rustc\ncommit-hash: 0123456789abcdef\ncommit-date: 2026-11-13\nhost: aarch64-apple-darwin\nrelease: 1.94.0-nightly\nLLVM version: 21.1.0\n";

    #[test]
    fn banner_facts_reads_nightly_fields() {
        let facts = banner_facts(NIGHTLY).unwrap();
        assert_eq!(facts.release, "1.94.0-nightly");
        assert_eq!(facts.commit.as_deref(), Some("0123456789abcdef"));
        assert_eq!(facts.host, "aarch64-apple-darwin");
        assert!(facts.nightly);
    }

    #[test]
    fn banner_facts_treats_unknown_commit_as_absent_and_stable_as_stable() {
        let text = "rustc 1.92.0\ncommit-hash: unknown\nhost: x86_64-unknown-linux-gnu\nrelease: 1.92.0\n";
        let facts = banner_facts(text).unwrap();
        assert_eq!(facts.commit, None);
        assert!(!facts.nightly);
    }

    #[test]
    fn banner_facts_rejects_text_that_is_not_rustc() {
        assert_eq!(banner_facts("cargo 1.92.0\nrelease: 1.92.0\n"), None);
        assert_eq!(banner_facts("rustc 1.92.0\nhost: x\n"), None);
    }

    #[test]
    fn vv_slot_changes_with_stat_identity() {
        let mark = FileMark { dev: 1, ino: 2, len: 3, mod_ns: 4, chg_ns: 5 };
        let home = Path::new("/h");
        let same = vv_slot(home, Path::new("/r/rustc"), &mark);
        assert_eq!(same, vv_slot(home, Path::new("/r/rustc"), &mark));
        assert!(same.starts_with("/h/cache/toolfacts"));
        assert_ne!(same, vv_slot(home, Path::new("/r/rustc"), &FileMark { len: 9, ..mark }));
        assert_ne!(same, vv_slot(home, Path::new("/other/rustc"), &mark));
    }
}
