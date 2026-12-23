//! `whizzler kit upgrade [<RELEASE>]` (§3.11): download, verify, check, install
//! toolchains, swap under the kit lock with rollback, then halt the pool.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use wz_runtime::conductor::sha256::Sha256;

use super::deploy::{KIT_LOCK_LEAF, adhoc_resign, hold_kit_lock, swap_into_place};
use super::kit::seek_installed_whizzlerd;
use super::version::BuildStamp;
use crate::poolmap::{HAIL_TIMEOUT, dismiss_crew};
use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
use crate::toolfacts::host_triple;
use crate::toolfacts::plugin_file::{BACKEND_DIR, vv_marker_beside};
use crate::toolfacts::run::{exe_leaf, find_program, run_bounded};
use crate::toolfacts::rustup::{RUSTUP_ASK_SPAN, compiler_banner};
use crate::toolfacts::write_vv_marker;
use crate::voice::lines;

/// `owner/repo` used when `WHIZZLER_KIT_REPO` is unset.
pub const DEFAULT_KIT_REPO: &str = "WhizzleWhizzle/whizzler";
/// The checksum list published with every release.
pub const CHECKSUM_LIST: &str = "SHA256SUMS.txt";
/// Bounds on one curl transfer: connect (TCP + TLS), stall (no bytes), and the whole run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransferLimits {
    pub connect: Duration,
    pub stall: Duration,
    pub total: Duration,
}

/// Release listings: small answers.
pub const LISTING_LIMITS: TransferLimits = TransferLimits {
    connect: Duration::from_secs(10),
    stall: Duration::from_secs(30),
    total: Duration::from_secs(60),
};
/// Archive downloads: connect within 10 s, abort after 30 s without a byte, 900 s overall.
pub const ARCHIVE_LIMITS: TransferLimits = TransferLimits {
    connect: Duration::from_secs(10),
    stall: Duration::from_secs(30),
    total: Duration::from_secs(900),
};
const KIT_TRANSFER_SPAN: Duration = Duration::from_secs(900);
const TOOLCHAIN_TIMEOUT: Duration = Duration::from_secs(1800);

/// What `<RELEASE>` asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReleaseAsk {
    Latest { nightly: bool },
    Tag(String),
}

pub fn release_ask(word: Option<&str>, installed_channel: &str) -> ReleaseAsk {
    match word.unwrap_or(installed_channel) {
        "nightly" => ReleaseAsk::Latest { nightly: true },
        "stable" | "dev" | "" => ReleaseAsk::Latest { nightly: false },
        tag => ReleaseAsk::Tag(tag.to_string()),
    }
}

/// `whizzler-<tag>-<target>.tar.gz`.
pub fn release_tarball_leaf(tag: &str, target: &str) -> String {
    format!("whizzler-{tag}-{target}.tar.gz")
}

/// Finds `name` in a `SHA256SUMS.txt` (`<hex>  <name>` or `<hex> *<name>`).
pub fn listed_digest(sums: &str, name: &str) -> Option<String> {
    sums.lines()
        .filter_map(|line| line.trim().split_once(char::is_whitespace))
        .filter(|(_, file)| file.trim_start().trim_start_matches('*') == name)
        .find_map(|(hex, _)| lowercase_sha256(hex))
}

/// `word` lowercased when it is exactly 64 hex digits.
fn lowercase_sha256(word: &str) -> Option<String> {
    let well_formed = word.len() == 64 && word.chars().all(|c| c.is_ascii_hexdigit());
    well_formed.then(|| word.to_ascii_lowercase())
}

/// Lets `io::copy` stream straight into a SHA-256 state.
struct DigestSink(Sha256);

impl io::Write for DigestSink {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn digest_of(path: &Path) -> io::Result<String> {
    let mut sink = DigestSink(Sha256::new());
    io::copy(&mut std::fs::File::open(path)?, &mut sink)?;
    Ok(sink.0.hex())
}

fn find_system_tool(name: &str) -> Option<PathBuf> {
    if let Some(found) = find_program(name) {
        return Some(found);
    }
    #[cfg(windows)]
    if let Some(sys_root) = std::env::var_os("SystemRoot") {
        let candidate = PathBuf::from(sys_root).join("System32").join(exe_leaf(name));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn curl() -> Result<PathBuf, String> {
    find_system_tool("curl").ok_or_else(|| "curl is not on PATH".to_string())
}

/// A curl command limited by `limits`: `--connect-timeout` covers TCP and TLS, and
/// `--speed-limit 1 --speed-time <stall>` aborts once no bytes arrive for `stall`.
fn bounded_curl(limits: TransferLimits) -> Result<Command, String> {
    let mut cmd = Command::new(curl()?);
    cmd.args(["-fsSL", "--proto", "=https"])
        .arg("--connect-timeout")
        .arg(limits.connect.as_secs().max(1).to_string())
        .args(["--speed-limit", "1", "--speed-time"])
        .arg(limits.stall.as_secs().max(1).to_string())
        .arg("--max-time")
        .arg(limits.total.as_secs().max(1).to_string());
    Ok(cmd)
}

fn curl_release_listing(url: &str) -> Result<String, String> {
    let mut cmd = bounded_curl(LISTING_LIMITS)?;
    cmd.args(["-H", "Accept: application/vnd.github+json", url]);
    let out = run_bounded(&mut cmd, LISTING_LIMITS.total + Duration::from_secs(5))
        .map_err(|e| format!("cannot reach {url} ({e})"))?;
    if !out.status.success() {
        return Err(format!("cannot fetch {url} ({})", String::from_utf8_lossy(&out.stderr).trim()));
    }
    String::from_utf8(out.stdout).map_err(|_| format!("{url} did not return text"))
}

fn download_release_part(url: &str, dest: &Path, limits: TransferLimits) -> Result<(), String> {
    let mut cmd = bounded_curl(limits)?;
    cmd.arg("-o").arg(dest).arg(url);
    let complaint = match run_bounded(&mut cmd, limits.total + Duration::from_secs(5)) {
        Ok(out) if out.status.success() => return Ok(()),
        Ok(out) => String::from_utf8_lossy(&out.stderr).trim().to_string(),
        Err(e) => e.to_string(),
    };
    Err(format!("cannot download {url} ({complaint})"))
}

/// The GitHub API every release question goes to.
const RELEASE_API: &str = "https://api.github.com";

/// The tag a request resolves to, from the releases API at `api`. A named tag is
/// confirmed to exist there: a release that was not seen is never reported.
fn release_tag_for(api: &str, repo: &str, ask: &ReleaseAsk) -> Result<String, String> {
    match ask {
        ReleaseAsk::Tag(tag) => {
            let text = curl_release_listing(&format!("{api}/repos/{repo}/releases/tags/{tag}"))
                .map_err(|why| format!("cannot confirm release {tag}: {why}"))?;
            let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("bad release data ({e})"))?;
            match value["tag_name"].as_str() {
                Some(seen) if seen == tag => Ok(seen.to_string()),
                _ => Err(format!("no release {tag} in {repo}")),
            }
        }
        ReleaseAsk::Latest { nightly: false } => {
            let text = curl_release_listing(&format!("{api}/repos/{repo}/releases/latest"))?;
            let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("bad release data ({e})"))?;
            value["tag_name"].as_str().map(str::to_string).ok_or_else(|| "no stable release found".to_string())
        }
        ReleaseAsk::Latest { nightly: true } => {
            let text = curl_release_listing(&format!("{api}/repos/{repo}/releases?per_page=30"))?;
            let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("bad release data ({e})"))?;
            value
                .as_array()
                .into_iter()
                .flatten()
                .find(|r| r["prerelease"].as_bool() == Some(true) && r["draft"].as_bool() != Some(true))
                .and_then(|r| r["tag_name"].as_str())
                .map(str::to_string)
                .ok_or_else(|| "no nightly release found".to_string())
        }
    }
}

/// Removes its directory when dropped.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Every file of the unpacked release, relative to its top (`bin/…`, `backend/…`, `manifest.json`, `LICENSE`).
fn release_files(top: &Path) -> io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut stack = vec![PathBuf::new()];
    while let Some(rel) = stack.pop() {
        for entry in std::fs::read_dir(top.join(&rel))? {
            let entry = entry?;
            let kind = entry.file_type()?;
            let child = rel.join(entry.file_name());
            if kind.is_dir() {
                stack.push(child);
            } else if kind.is_file() {
                out.push(child);
            }
        }
    }
    out.retain(|rel| {
        rel.starts_with("bin")
            || rel.starts_with(BACKEND_DIR)
            || rel.as_os_str() == "manifest.json"
            || rel.as_os_str() == "LICENSE"
    });
    out.sort();
    Ok(out)
}

/// Installs one toolchain through rustup (nightlies with the plugin's components).
fn rustup_add_toolchain(name: &str) -> Result<(), String> {
    let rustup = find_program("rustup").ok_or_else(|| "rustup is not on PATH".to_string())?;
    let mut cmd = Command::new(rustup);
    cmd.args(["toolchain", "install", name, "--profile", "minimal", "--no-self-update"]);
    if name.starts_with("nightly") {
        cmd.args(["-c", "rustc-dev", "-c", "rust-src", "-c", "llvm-tools"]);
    }
    let out = run_bounded(&mut cmd, TOOLCHAIN_TIMEOUT).map_err(|e| format!("rustup failed for {name} ({e})"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!("rustup could not install {name} ({})", String::from_utf8_lossy(&out.stderr).trim()))
    }
}

/// Moves the new files into the home; on failure puts every old file back.
fn swap_release(top: &Path, files: &[PathBuf], home: &Path) -> Result<(), String> {
    let rollback = home.join(format!(".kit-rollback-{}", std::process::id()));
    super::burrow::fresh_private_dir(home, &rollback).map_err(|e| format!("cannot prepare a rollback ({e})"))?;
    let _cleanup = Scratch(rollback.clone());
    let mut done: Vec<(PathBuf, bool)> = Vec::new(); // (rel, had an old copy)
    let mut result = Ok(());
    for rel in files {
        let dest = home.join(rel);
        let step = (|| -> io::Result<bool> {
            if let Some(parent) = dest.parent() {
                super::burrow::mint_private_dirs_below(home, parent)?;
            }
            super::burrow::unfollowed_below(home, &dest)?;
            let had_old = std::fs::symlink_metadata(&dest).is_ok();
            if had_old {
                let saved = rollback.join(rel);
                super::burrow::mint_private_dirs_below(&rollback, saved.parent().unwrap_or(&rollback))?;
                std::fs::rename(&dest, &saved)?;
            }
            if let Err(e) = swap_into_place(&top.join(rel), &dest) {
                if had_old {
                    let _ = std::fs::rename(rollback.join(rel), &dest);
                }
                return Err(e);
            }
            Ok(had_old)
        })();
        match step {
            Ok(had_old) => done.push((rel.clone(), had_old)),
            Err(e) => {
                result = Err(format!("cannot replace {} ({e})", dest.display()));
                break;
            }
        }
    }
    if result.is_err() {
        for (rel, had_old) in done.into_iter().rev() {
            let dest = home.join(&rel);
            let _ = std::fs::remove_file(&dest);
            if had_old {
                let _ = std::fs::rename(rollback.join(&rel), &dest);
            }
        }
    }
    result
}

pub fn upgrade_kit(ctx: &Ctx, m: &Matches) -> RunCode {
    let stamp = BuildStamp::of_this_build(&ctx.self_exe);
    let repo = ctx.knobs.kit_repo.clone().unwrap_or_else(|| DEFAULT_KIT_REPO.to_string());
    let ask = release_ask(m.positionals.first().and_then(|w| w.to_str()), &stamp.channel);
    let tag = match release_tag_for(RELEASE_API, &repo, &ask) {
        Ok(tag) => tag,
        Err(why) => return ctx.voice.failure(&lines::upgrade_refused(&why)),
    };
    let same = tag == stamp.version || tag.trim_start_matches('v') == stamp.version.trim_start_matches('v');
    if m.has("--preview") {
        let newer = (!same).then_some(tag.as_str());
        crate::voice::put_line(&lines::upgrade_news(&stamp.version, &stamp.channel, newer));
        return RunCode::OK;
    }
    if same && !m.has("--force") {
        crate::voice::put_line(&lines::upgrade_news(&stamp.version, &stamp.channel, None));
        return RunCode::OK;
    }

    if let Err(e) = whizzler_depot::mint_owner_dirs(&ctx.home) {
        return ctx.voice.failure(&lines::upgrade_refused(&format!("cannot create {} ({e})", ctx.home.display())));
    }
    let staging = ctx.home.join(format!(".kit-incoming-{}", std::process::id()));
    let _cleanup = Scratch(staging.clone());
    let prepared = (|| -> Result<(PathBuf, Vec<PathBuf>, Vec<String>), RunCode> {
        let refuse = |why: String| ctx.voice.failure(&lines::upgrade_refused(&why));
        super::burrow::fresh_private_dir(&ctx.home, &staging)
            .and_then(|_| super::burrow::mint_one_private_dir(&staging.join("unpacked")))
            .map_err(|e| refuse(format!("cannot stage ({e})")))?;
        let archive = release_tarball_leaf(&tag, host_triple());
        let base = format!("https://github.com/{repo}/releases/download/{tag}");
        let archive_path = staging.join(&archive);
        let sums_path = staging.join(CHECKSUM_LIST);
        download_release_part(&format!("{base}/{CHECKSUM_LIST}"), &sums_path, ARCHIVE_LIMITS).map_err(refuse)?;
        download_release_part(&format!("{base}/{archive}"), &archive_path, ARCHIVE_LIMITS).map_err(refuse)?;
        let sums = std::fs::read_to_string(&sums_path).map_err(|e| refuse(format!("cannot read {CHECKSUM_LIST} ({e})")))?;
        let expected = listed_digest(&sums, &archive);
        let actual = digest_of(&archive_path).map_err(|e| refuse(format!("cannot hash {archive} ({e})")))?;
        if expected.as_deref() != Some(actual.as_str()) {
            return Err(ctx.voice.failure(&lines::checksum_mismatch(&archive)));
        }
        let top = staging.join("unpacked");
        let tar = find_system_tool("tar").ok_or_else(|| refuse("tar is not on PATH".to_string()))?;
        let mut untar = Command::new(tar);
        untar.arg("-xzf").arg(&archive_path).arg("-C").arg(&top);
        match run_bounded(&mut untar, KIT_TRANSFER_SPAN) {
            Ok(out) if out.status.success() => {}
            Ok(out) => return Err(refuse(format!("cannot unpack {archive} ({})", String::from_utf8_lossy(&out.stderr).trim()))),
            Err(e) => return Err(refuse(format!("cannot unpack {archive} ({e})"))),
        }
        let new_bin = top.join("bin").join(exe_leaf("whizzler"));
        let mut probe = Command::new(&new_bin);
        probe.arg("-vV");
        match run_bounded(&mut probe, RUSTUP_ASK_SPAN) {
            Ok(out) if out.status.success() => {}
            _ => return Err(refuse(format!("the new {} does not run", new_bin.display()))),
        }
        let manifest: serde_json::Value = std::fs::read_to_string(top.join("manifest.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .ok_or_else(|| refuse("the release has no readable manifest.json".to_string()))?;
        let mut toolchains: Vec<String> = manifest["rustc_toolchains"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        if toolchains.is_empty()
            && let Some(one) = manifest["rustc_toolchain"].as_str()
        {
            toolchains.push(one.to_string());
        }
        for name in &toolchains {
            rustup_add_toolchain(name).map_err(refuse)?;
        }
        let files = release_files(&top).map_err(|e| refuse(format!("cannot list the release ({e})")))?;
        Ok((top, files, toolchains))
    })();
    let (top, files, toolchains) = match prepared {
        Ok(ready) => ready,
        Err(code) => return code,
    };

    let _hold = match hold_kit_lock(&ctx.home) {
        Ok(hold) => hold,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
            return ctx.voice.failure(&lines::kit_busy(&ctx.home.join(KIT_LOCK_LEAF)));
        }
        Err(e) => return ctx.voice.failure(&lines::upgrade_refused(&format!("cannot lock the home ({e})"))),
    };
    // Sweep any stale `.kit-rollback-*` dirs left behind by an earlier Windows self-upgrade
    // whose renamed running binary could not be unlinked until that process exited.
    sweep_stale_rollbacks(&ctx.home);

    // Halt running pool workers before swapping binaries/plugins so Windows DLLs and
    // daemons are not locked during replacement.
    let mut halted = dismiss_crew(&ctx.home, HAIL_TIMEOUT);
    if let Err(why) = swap_release(&top, &files, &ctx.home) {
        return ctx.voice.failure(&lines::upgrade_failed(&why, &stamp.version));
    }
    if let Some(daemon) = seek_installed_whizzlerd(&ctx.home) {
        adhoc_resign(&daemon);
    }
    write_missing_markers(&ctx.home, toolchains.first().map(String::as_str));

    halted += dismiss_crew(&ctx.home, HAIL_TIMEOUT);
    if halted > 0 {
        ctx.voice.status_pair(lines::status_halted(halted));
    }
    ctx.voice.status_pair(lines::status_upgraded(&stamp.version, &tag));
    RunCode::OK
}

fn sweep_stale_rollbacks(home: &Path) {
    let Ok(entries) = std::fs::read_dir(home) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if let Some(text) = name.to_str()
            && text.starts_with(".kit-rollback-")
            && entry.file_type().is_ok_and(|ft| ft.is_dir())
        {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// Writes `.rustc-version` markers for plugins the archive shipped without one.
fn write_missing_markers(home: &Path, default_toolchain: Option<&str>) {
    for (slot, plugin) in crate::toolfacts::plugin_file::home_plugin_slots(home) {
        if vv_marker_beside(&plugin).exists() {
            continue;
        }
        let toolchain = if slot == crate::toolfacts::plugin_file::DEFAULT_SLOT {
            match default_toolchain {
                Some(tc) => tc.to_string(),
                None => continue,
            }
        } else {
            slot
        };
        if let Some(banner) = compiler_banner(Some(&toolchain), RUSTUP_ASK_SPAN) {
            let _ = write_vv_marker(&plugin, &banner, &toolchain);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upgrade_release_words_and_names() {
        assert_eq!(release_ask(None, "nightly"), ReleaseAsk::Latest { nightly: true });
        assert_eq!(release_ask(None, "dev"), ReleaseAsk::Latest { nightly: false });
        assert_eq!(release_ask(Some("stable"), "nightly"), ReleaseAsk::Latest { nightly: false });
        assert_eq!(release_ask(Some("v2.0.0"), "stable"), ReleaseAsk::Tag("v2.0.0".into()));
        assert_eq!(release_tarball_leaf("v2.0.0", "aarch64-apple-darwin"), "whizzler-v2.0.0-aarch64-apple-darwin.tar.gz");
    }

    #[test]
    fn upgrade_checksum_list_forms() {
        let hex = "a".repeat(64);
        let sums = format!("{hex}  whizzler-v1-x.tar.gz\n{}  *other.tar.gz\n", "B".repeat(64));
        assert_eq!(listed_digest(&sums, "whizzler-v1-x.tar.gz"), Some(hex));
        assert_eq!(listed_digest(&sums, "other.tar.gz"), Some("b".repeat(64)));
        assert_eq!(listed_digest(&sums, "missing.tar.gz"), None);
        let mixed = format!("zz  dup.tgz\n{}  dup.tgz\n\n   \n{}\tdup.tgz\n", "c".repeat(63), "d".repeat(64));
        assert_eq!(listed_digest(&mixed, "dup.tgz"), Some("d".repeat(64)));
    }

    #[test]
    fn upgrade_file_digest_streams_whole_file() {
        let dir = crate::chores::burrow::scratch_den("digest");
        let body: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(dir.join("blob"), &body).unwrap();
        assert_eq!(digest_of(&dir.join("blob")).unwrap(), wz_runtime::conductor::sha256::hex_of(&body));
        assert!(digest_of(&dir.join("absent")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upgrade_download_gives_up_on_a_silent_server() {
        if find_program("curl").is_none() {
            eprintln!("skipping: no curl");
            return;
        }
        // Accepts connections and never sends a byte (blackholed TLS handshake).
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let mut held = Vec::new();
            for stream in listener.incoming().flatten() {
                held.push(stream);
            }
        });
        let limits = TransferLimits { connect: Duration::from_secs(1), stall: Duration::from_secs(1), total: Duration::from_secs(60) };
        let dest = std::env::temp_dir().join(format!("wz-silent-{}", std::process::id()));
        let started = std::time::Instant::now();
        let outcome = download_release_part(&format!("https://127.0.0.1:{port}/a.tar.gz"), &dest, limits);
        assert!(outcome.is_err());
        assert!(started.elapsed() < Duration::from_secs(10), "took {:?}", started.elapsed());
        let _ = std::fs::remove_file(&dest);
        assert!(ARCHIVE_LIMITS.connect <= Duration::from_secs(10) && ARCHIVE_LIMITS.stall == Duration::from_secs(30));
    }

    #[test]
    fn upgrade_named_tag_is_confirmed_not_assumed() {
        if find_program("curl").is_none() {
            eprintln!("skipping: no curl");
            return;
        }
        // Nothing listens on this port: the tag cannot be confirmed, so it is an error.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let api = format!("https://127.0.0.1:{port}");
        let outcome = release_tag_for(&api, "o/r", &ReleaseAsk::Tag("v9.9.9".into()));
        let why = outcome.unwrap_err();
        assert!(why.starts_with("cannot confirm release v9.9.9"), "{why}");
        assert!(release_tag_for(&api, "o/r", &ReleaseAsk::Latest { nightly: false }).is_err());
    }

    #[test]
    fn upgrade_swap_rolls_back_on_failure() {
        let dir = crate::chores::burrow::scratch_den("swap");
        crate::chores::burrow::plant_files(&dir, &[("new/bin/whizzler", b"new"), ("home/bin/whizzler", b"old")]);
        let (top, home) = (dir.join("new"), dir.join("home"));
        // The second file is missing from the release, so its swap fails.
        let files = vec![PathBuf::from("bin/whizzler"), PathBuf::from("bin/ghost")];
        assert!(swap_release(&top, &files, &home).is_err());
        assert_eq!(std::fs::read(home.join("bin/whizzler")).unwrap(), b"old");
        assert!(!home.join("bin/ghost").exists());
        std::fs::write(top.join("bin/whizzler"), b"new").unwrap();
        let swapped = swap_release(&top, &files[..1], &home);
        assert!(swapped.is_ok(), "{swapped:?}");
        assert_eq!(std::fs::read(home.join("bin/whizzler")).unwrap(), b"new");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upgrade_release_files_keeps_notices_and_ignores_unrelated_files() {
        let dir = crate::chores::burrow::scratch_den("release-files");
        crate::chores::burrow::plant_files(
            &dir,
            &[
                ("bin/whizzler", b"bin"),
                ("backend/plugin.so", b"so"),
                ("manifest.json", b"{}"),
                ("LICENSE", b"Apache-2.0"),
                ("README.md", b"ignore"),
                ("docs/LICENSE", b"ignore"),
                ("extra/file.txt", b"ignore"),
            ],
        );
        let files = release_files(&dir).unwrap();
        assert_eq!(
            files,
            vec![
                PathBuf::from("LICENSE"),
                PathBuf::from("backend/plugin.so"),
                PathBuf::from("bin/whizzler"),
                PathBuf::from("manifest.json"),
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upgrade_swap_installs_and_rolls_back_license() {
        let dir = crate::chores::burrow::scratch_den("swap-license");
        crate::chores::burrow::plant_files(
            &dir,
            &[
                ("new/LICENSE", b"new-license"),
                ("home/LICENSE", b"old-license"),
            ],
        );
        let (top, home) = (dir.join("new"), dir.join("home"));
        let failing = vec![
            PathBuf::from("LICENSE"),
            PathBuf::from("missing"),
        ];
        assert!(swap_release(&top, &failing, &home).is_err());
        assert_eq!(std::fs::read(home.join("LICENSE")).unwrap(), b"old-license");

        std::fs::write(top.join("LICENSE"), b"new-license").unwrap();
        let ok = swap_release(&top, &failing[..1], &home);
        assert!(ok.is_ok(), "{ok:?}");
        assert_eq!(std::fs::read(home.join("LICENSE")).unwrap(), b"new-license");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
