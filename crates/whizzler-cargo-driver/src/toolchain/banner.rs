//! `rustc -vV`: asking it (bounded), reading its fields, and the `-vV` cache
//! `$WHIZZLER_HOME/cache/toolfacts/<sha of path+stat>.vv` (D5).

use std::ffi::OsString;
use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use wz_runtime::conductor::env_registry::flag_is_on;
use wz_runtime::conductor::sha256::Sha256;

use super::pick::Remember;
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::rustcwrap::probe_cache::{self, ProbeAnswer};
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
/// A fresh answer is remembered only when the binary is settled and `remember` allows it,
/// and also pre-seeds `$WHIZZLER_HOME/cache/probes/` so Cargo's wrapper probe does not
/// spawn `rustc -vV` a second time on cold starts.
pub(super) fn banner_of(rustc: &Path, env: &ConductorEnv, home: &Path, remember: Remember) -> Option<String> {
    banner_of_at(rustc, env, home, remember, SystemTime::now())
}

fn banner_of_at(rustc: &Path, env: &ConductorEnv, home: &Path, remember: Remember, now: SystemTime) -> Option<String> {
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
        && whizzler_depot::has_quiesced(&meta, now)
    {
        let _ = whizzler_depot::swap_in_owner_note(&slot, text.as_bytes());
        if out.stderr.is_empty() && !flag_is_on(env.get(names::REPROBE)) {
            let programs = [rustc.to_path_buf()];
            let args = [OsString::from("-vV")];
            if let Some(key) = probe_cache::probe_key_at(&programs, &args, b"", Path::new(""), env, now) {
                probe_cache::keep_probe(home, &key, &ProbeAnswer { exit: 0, stdout: out.stdout });
            }
        }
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

    #[cfg(unix)]
    #[test]
    fn banner_of_preseeds_probe_cache_for_settled_toolchain_rustc() {
        use std::os::unix::fs::PermissionsExt;

        let base = crate::chores::burrow::scratch_den("banner-probe-seed");
        let tc = base.join("tc");
        std::fs::create_dir_all(tc.join("lib/rustlib")).unwrap();
        std::fs::create_dir_all(tc.join("bin")).unwrap();
        let rustc = tc.join("bin/rustc");
        let script = format!("#!/bin/sh\nprintf '%s' '{NIGHTLY}'\n");
        std::fs::write(&rustc, script).unwrap();
        std::fs::set_permissions(&rustc, std::fs::Permissions::from_mode(0o755)).unwrap();

        let env = ConductorEnv::seeded_with([(OsString::from(names::RUSTUP_TOOLCHAIN), OsString::from("nightly-2026-11-13"))]);
        let far_later = SystemTime::now() + std::time::Duration::from_secs(3600);

        // Remember::No writes neither `.vv` nor `cache/probes`.
        let home_no = base.join("home-no");
        let got = banner_of_at(&rustc, &env, &home_no, Remember::No, far_later).unwrap();
        assert_eq!(got, NIGHTLY);
        assert!(!probe_cache::probe_dir(&home_no).exists());

        // Unsettled binary writes neither `.vv` nor `cache/probes`.
        let home_unsettled = base.join("home-unsettled");
        let got = banner_of_at(&rustc, &env, &home_unsettled, Remember::Yes, SystemTime::UNIX_EPOCH).unwrap();
        assert_eq!(got, NIGHTLY);
        assert!(!probe_cache::probe_dir(&home_unsettled).exists());

        // Settled toolchain binary with clean stderr pre-seeds `cache/probes/<key>.answer`
        // matching the exact key Cargo's wrapper computes from any cwd.
        let home_yes = base.join("home-yes");
        let got = banner_of_at(&rustc, &env, &home_yes, Remember::Yes, far_later).unwrap();
        assert_eq!(got, NIGHTLY);
        let key = probe_cache::probe_key_at(
            std::slice::from_ref(&rustc),
            &[OsString::from("-vV")],
            b"",
            &base.join("some-repo"),
            &env,
            far_later,
        )
        .expect("settled toolchain binary produces probe key");
        assert_eq!(
            probe_cache::recall_probe(&home_yes, &key),
            Some(ProbeAnswer { exit: 0, stdout: NIGHTLY.as_bytes().to_vec() }),
        );

        // Non-empty stderr must not populate `cache/probes`.
        let noisy = tc.join("bin/rustc-noisy");
        std::fs::write(&noisy, format!("#!/bin/sh\necho warn >&2\nprintf '%s' '{NIGHTLY}'\n")).unwrap();
        std::fs::set_permissions(&noisy, std::fs::Permissions::from_mode(0o755)).unwrap();
        let home_noisy = base.join("home-noisy");
        assert_eq!(banner_of_at(&noisy, &env, &home_noisy, Remember::Yes, far_later).as_deref(), Some(NIGHTLY));
        assert!(!probe_cache::probe_dir(&home_noisy).exists());

        // WHIZZLER_REPROBE=1 must not populate `cache/probes`.
        let mut reprobe_env = env.clone();
        reprobe_env.set(names::REPROBE, "1");
        let home_reprobe = base.join("home-reprobe");
        assert_eq!(banner_of_at(&rustc, &reprobe_env, &home_reprobe, Remember::Yes, far_later).as_deref(), Some(NIGHTLY));
        assert!(!probe_cache::probe_dir(&home_reprobe).exists());

        let _ = std::fs::remove_dir_all(&base);
    }
}
