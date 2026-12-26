//! Build-script output caching behind a shell shim (§11.9; Unix only).

pub(crate) mod codec;

mod clamp;
mod key;
mod shim;
mod snapshot;
mod watch;

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// What [`wrap_build_script`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShimOutcome {
    Wrapped,
    Skipped(&'static str),
}

/// §11.9.1. `exe` is the linked build-script executable; `depot_root` is the handed
/// root (`__WHIZZLER_CACHE_ROOT`); wrapping is skipped unless it is `Ready`.
pub fn wrap_build_script(exe: &Path, depot_root: &Path) -> ShimOutcome {
    match std::env::current_exe() {
        Ok(me) => shim::wrap_as(&me, exe, depot_root),
        Err(_) => ShimOutcome::Skipped("cannot locate the running executable"),
    }
}

/// True when `path` is a build-script shim (recognised by its exact header or symlink sidecar).
pub fn wears_shim(path: &Path) -> bool {
    shim::wears_shim(path)
}

/// Reads `(real_inner_exe, depot_root)` for a build-script shim at `path` (either a
/// symlink sidecar or a freshly materialized regular `#!/bin/sh` shim).
pub fn read_build_script_shim(path: &Path) -> Option<(PathBuf, PathBuf)> {
    shim::read_shim(path)
}

/// Replaces a macOS symlink build-script shim with a regular `#!/bin/sh` shim carrying
/// `real`'s compile mtime so Cargo's `stat`-based freshness checks remain stable.
pub fn materialize_build_script_shim(path: &Path, real: &Path, root: &Path) {
    shim::materialize_symlink_shim(path, real, root);
}

/// `--whizzler-build-script <real> <root> [args…]`: `args` is everything after the
/// mode word. Returns the process exit code.
pub fn run_build_script_shim(args: &[OsString]) -> i32 {
    run::drive_runner(args, &mut std::io::stdout().lock())
}

/// Why a successful run is not stored (§11.9.5). The output still serves this build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// stdout is not UTF-8.
    NotUtf8,
    /// After placeholders, stdout still names a path inside a target directory.
    TargetPath,
    /// A fingerprint could not be computed or exceeded its cap.
    Fingerprint,
    /// The `OUT_DIR` snapshot exceeds its limit.
    OverSnapshot,
    /// A binary (or too large to rewrite) file mentions `OUT_DIR`.
    BinaryOutDir,
    /// A symlink points at `OUT_DIR` or into a target directory.
    LinkOutward,
    /// A name, value or text cannot be recorded faithfully.
    Unrepresentable,
    /// Something in `OUT_DIR` could not be read or copied.
    Unreadable,
}

mod run {
    use std::ffi::{OsStr, OsString};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Command, ExitStatus, Stdio};
    use std::time::{Instant, SystemTime};

    use wz_runtime::conductor::env_registry::flag_is_on;

    use super::clamp::clamp_paths;
    use super::codec::{YieldCard, CARD_LEAF, CARD_LIMIT_BYTES, OUTDIR_LEAF, PRINTOUT_LEAF};
    use super::key::yield_key;
    use super::shim::cache_switched_on;
    use super::snapshot::{capture, restore};
    use super::watch::{fingerprint_watches, parse_directives, watch_holds, Scene, TOKEN_MARK};
    use super::Refusal;
    use crate::edition::{inspect_root, RootState};
    use crate::fsguard::{mint_owner_dirs, mint_owner_file, next_seq, open_unfollowed, read_capped, erase_path};
    use crate::hexkey::{digest_file, hash_of_bytes, HexKey};
    use crate::latch::LatchKind;
    use crate::layout::{Depot, AREA_YIELDS};
    use crate::notices::{line_yield_hit, line_yield_stored, say_script_failed, say_yield_line};
    use crate::whereabouts::ROOT_HANDOFF_VAR;

    /// `WHIZZLER_BUILD_SCRIPT_CACHE_LOG`: default-off hit/store log.
    pub(super) const ENV_BUILD_SCRIPT_CACHE_LOG: &str = "WHIZZLER_BUILD_SCRIPT_CACHE_LOG";
    pub(super) const ENV_OUT_DIR: &str = "OUT_DIR";
    pub(super) const ENV_CARGO_MANIFEST_DIR: &str = "CARGO_MANIFEST_DIR";
    pub(super) const ENV_CARGO_PKG_NAME: &str = "CARGO_PKG_NAME";
    pub(super) const ENV_CARGO_TARGET_DIR: &str = "CARGO_TARGET_DIR";
    pub(super) const ENV_CARGO_BUILD_TARGET_DIR: &str = "CARGO_BUILD_TARGET_DIR";
    /// The stored stdout may not exceed this.
    const PRINTOUT_LIMIT_BYTES: u64 = 64 << 20;
    /// Open build scripts (no `rerun-if-changed` / `rerun-if-env-changed`) that finish
    /// faster than this with an empty `OUT_DIR` skip `publish()` when their manifest
    /// directory exceeds the small cap below, avoiding expensive `manifest_print()` hashing.
    const FAST_OPEN_EXEC_MAX: std::time::Duration = std::time::Duration::from_millis(250);
    const FAST_OPEN_MANIFEST_MAX_FILES: u64 = 16;
    const FAST_OPEN_MANIFEST_MAX_BYTES: u64 = 256 << 10;

    /// One cacheable invocation.
    struct Job {
        real: PathBuf,
        depot: Depot,
        key: HexKey,
        scene: Scene,
        package: String,
        log: bool,
    }

    pub(super) fn drive_runner(args: &[OsString], out: &mut dyn Write) -> i32 {
        let started = SystemTime::now();
        let clock = Instant::now();
        let [real, root, rest @ ..] = args else { return 2 };
        let real = Path::new(real);
        match prepare(real, Path::new(root)) {
            Some(job) => cached(&job, rest, out, started, clock),
            None => pass_through(real, rest),
        }
    }

    fn status_number(status: ExitStatus) -> i32 {
        status.code().unwrap_or(1)
    }

    /// Runs the real script with inherited stdio and no caching.
    fn pass_through(real: &Path, rest: &[OsString]) -> i32 {
        match Command::new(real).args(rest).status() {
            Ok(status) => status_number(status),
            Err(e) => {
                say_script_failed(real, &e);
                1
            }
        }
    }

    /// D10 item 2: a handed root different from the baked one means "run uncached".
    fn root_moved(baked: &Path) -> bool {
        let Some(handed) = std::env::var_os(ROOT_HANDOFF_VAR).filter(|v| !v.is_empty()) else { return false };
        let handed = PathBuf::from(handed);
        if handed == baked {
            return false;
        }
        match (std::fs::canonicalize(&handed), std::fs::canonicalize(baked)) {
            (Ok(a), Ok(b)) => a != b,
            _ => true,
        }
    }

    /// Maximum bytes read from `<real>.wzid`.
    #[cfg(unix)]
    const WZID_LIMIT_BYTES: u64 = 1024;
    #[cfg(unix)]
    const WZID_HEAD: &str = "wzid 1";

    /// Reuses `<real>.wzid`'s SHA-256 `HexKey` when `<real>` is a regular file and all
    /// five stat fields `(dev, ino, len, mod_ns, chg_ns)` match exactly (never following
    /// symlinks). Any mismatch—including an in-place same-size, same-mtime overwrite that
    /// advances `ctime`—returns `None` so callers fall back to `digest_file(real)`.
    #[cfg(unix)]
    fn read_wzid_sha(real: &Path) -> Option<HexKey> {
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::symlink_metadata(real).ok()?;
        if !meta.file_type().is_file() {
            return None;
        }
        let dev = meta.dev();
        let ino = meta.ino();
        let len = meta.len();
        let mod_ns = i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec());
        let chg_ns = i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec());

        let mut direct = real.as_os_str().to_os_string();
        direct.push(".wzid");
        let mut file = open_unfollowed(&PathBuf::from(direct)).ok()?;
        let wzid_meta = file.metadata().ok()?;
        if !wzid_meta.is_file() || wzid_meta.len() > WZID_LIMIT_BYTES {
            return None;
        }
        let bytes = read_capped(&mut file, WZID_LIMIT_BYTES).ok()?;
        let text = std::str::from_utf8(&bytes).ok()?;
        let mut lines = text.lines();
        if lines.next()? != WZID_HEAD {
            return None;
        }
        let sha = HexKey::parse(lines.next()?.strip_prefix("sha ")?)?;
        let _unit = lines.next()?.strip_prefix("unit ")?;
        let _complete = lines.next()?.strip_prefix("complete ")?;
        let mut fields = lines.next()?.strip_prefix("stamp ")?.split(' ');
        if lines.next().is_some() {
            return None;
        }
        let rec_dev: u64 = fields.next()?.parse().ok()?;
        let rec_ino: u64 = fields.next()?.parse().ok()?;
        let rec_len: u64 = fields.next()?.parse().ok()?;
        let rec_mod_ns: i128 = fields.next()?.parse().ok()?;
        let rec_chg_ns: i128 = fields.next()?.parse().ok()?;
        if fields.next().is_some() {
            return None;
        }
        (rec_dev == dev && rec_ino == ino && rec_len == len && rec_mod_ns == mod_ns && rec_chg_ns == chg_ns)
            .then_some(sha)
    }

    #[cfg(not(unix))]
    fn read_wzid_sha(_real: &Path) -> Option<HexKey> {
        None
    }

    fn prepare(real: &Path, root: &Path) -> Option<Job> {
        if !cfg!(unix) || !cache_switched_on() || root_moved(root) || inspect_root(root) != RootState::Ready {
            return None;
        }
        let out_dir = std::env::var_os(ENV_OUT_DIR)?;
        let manifest_dir = std::env::var_os(ENV_CARGO_MANIFEST_DIR)?;
        let real_sha = match read_wzid_sha(real) {
            Some(sha) => sha,
            None => digest_file(real).ok()?.0,
        };
        let target_envs = [std::env::var_os(ENV_CARGO_TARGET_DIR), std::env::var_os(ENV_CARGO_BUILD_TARGET_DIR)];
        let target_envs: Vec<Option<&OsStr>> = target_envs.iter().map(|v| v.as_deref()).collect();
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from(&manifest_dir));
        let scene = Scene::new(&out_dir, &manifest_dir, &target_envs, &cwd)?;
        Some(Job {
            real: real.to_path_buf(),
            depot: Depot::at(root),
            key: yield_key(&real_sha, std::env::vars_os()),
            scene,
            package: std::env::var_os(ENV_CARGO_PKG_NAME).map(|v| v.to_string_lossy().into_owned()).unwrap_or_default(),
            log: flag_is_on(std::env::var_os(ENV_BUILD_SCRIPT_CACHE_LOG).as_deref()),
        })
    }

    /// Clamp the rerun-if-changed paths inside `OUT_DIR` (§11.9.8).
    fn clamp_outputs(scene: &Scene, stdout: &str, started: SystemTime) {
        let inside: Vec<PathBuf> = parse_directives(stdout)
            .changed
            .iter()
            .map(|declared| scene.resolve(declared))
            .filter(|path| scene.inside_out_dir(path))
            .collect();
        clamp_paths(inside.iter().map(PathBuf::as_path), started);
    }

    /// Records a tiny replay receipt next to `OUT_DIR` when an open-package build script
    /// (no `rerun-if-changed` / `rerun-if-env-changed` directives) succeeds with an empty
    /// `OUT_DIR`, so `hotedit::attempt` can re-run the script directly in ~3 ms and verify
    /// byte-identical stdout without spawning Cargo.
    fn record_open_script_receipt(job: &Job, stdout: &str) {
        let directives = parse_directives(stdout);
        if !directives.changed.is_empty() || !directives.env_changed.is_empty() {
            return;
        }
        let Ok(mut entries) = std::fs::read_dir(&job.scene.out_dir) else { return };
        if entries.next().is_some() {
            return;
        }
        let Some(unit_dir) = job.scene.out_dir.parent() else { return };
        let Ok(cwd) = std::env::current_dir() else { return };
        let mut env_pairs: Vec<(String, String)> = Vec::new();
        for (k, v) in std::env::vars_os() {
            let (Ok(ks), Ok(vs)) = (k.into_string(), v.into_string()) else { continue };
            if ks.starts_with("__WHIZZLER_") || ks.starts_with("WHIZZLER_") {
                continue;
            }
            env_pairs.push((ks, vs));
        }
        env_pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let receipt = serde_json::json!({
            "exe": job.real.to_string_lossy(),
            "cwd": cwd.to_string_lossy(),
            "out_dir": job.scene.out_dir.to_string_lossy(),
            "env": env_pairs,
            "stdout": stdout,
        });
        if let Ok(bytes) = serde_json::to_vec(&receipt) {
            let _ = crate::fsguard::swap_in_owner_note(&unit_dir.join(".wz-open-script.json"), &bytes);
        }
    }

    fn should_skip_fast_open_publish_within(
        scene: &Scene,
        stdout: &str,
        exec_elapsed: std::time::Duration,
        exec_max: std::time::Duration,
    ) -> bool {
        if exec_elapsed >= exec_max {
            return false;
        }
        let directives = parse_directives(stdout);
        if !directives.changed.is_empty() || !directives.env_changed.is_empty() {
            return false;
        }
        let Ok(mut entries) = std::fs::read_dir(&scene.out_dir) else { return false };
        if entries.next().is_some() {
            return false;
        }
        scene.manifest_exceeds_small_cap(FAST_OPEN_MANIFEST_MAX_FILES, FAST_OPEN_MANIFEST_MAX_BYTES)
    }

    fn cached(job: &Job, rest: &[OsString], out: &mut dyn Write, started: SystemTime, clock: Instant) -> i32 {
        cached_with_fast_open_max(job, rest, out, started, clock, FAST_OPEN_EXEC_MAX)
    }

    fn cached_with_fast_open_max(
        job: &Job,
        rest: &[OsString],
        out: &mut dyn Write,
        started: SystemTime,
        clock: Instant,
        fast_open_max: std::time::Duration,
    ) -> i32 {
        if let Some(printout) = try_hit(job) {
            clamp_outputs(&job.scene, &printout, started);
            record_open_script_receipt(job, &printout);
            if out.write_all(printout.as_bytes()).and_then(|()| out.flush()).is_err() {
                return 1;
            }
            if job.log {
                say_yield_line(&line_yield_hit(&job.package, clock.elapsed().as_millis()));
            }
            return 0;
        }
        let exec_started = Instant::now();
        let child = Command::new(&job.real).args(rest).stdout(Stdio::piped()).spawn();
        let mut child = match child {
            Ok(child) => child,
            Err(e) => {
                say_script_failed(&job.real, &e);
                return 1;
            }
        };
        let mut stdout = Vec::new();
        let read = child.stdout.take().map(|mut pipe| pipe.read_to_end(&mut stdout));
        let Ok(status) = child.wait() else { return 1 };
        let exec_elapsed = exec_started.elapsed();
        let forwarded = out.write_all(&stdout).and_then(|()| out.flush());
        if !status.success() {
            return status_number(status);
        }
        if forwarded.is_err() {
            return 1;
        }
        if !matches!(read, Some(Ok(_))) {
            return 0;
        }
        let stdout_lossy = String::from_utf8_lossy(&stdout);
        clamp_outputs(&job.scene, &stdout_lossy, started);
        let skip_publish = match std::str::from_utf8(&stdout) {
            Ok(stdout_utf8) => {
                record_open_script_receipt(job, stdout_utf8);
                should_skip_fast_open_publish_within(&job.scene, stdout_utf8, exec_elapsed, fast_open_max)
            }
            Err(_) => false,
        };
        if !skip_publish && publish(job, &stdout) && job.log {
            say_yield_line(&line_yield_stored(&job.package, clock.elapsed().as_millis()));
        }
        0
    }

    /// The stored stdout with real paths, when the entry is a hit (§11.9.6).
    fn try_hit(job: &Job) -> Option<String> {
        let entry = job.depot.seek_dir(&[AREA_YIELDS, job.key.shard(), job.key.as_str()]).ok()??;
        let card_bytes = read_capped(&mut open_unfollowed(&entry.join(CARD_LEAF)).ok()?, CARD_LIMIT_BYTES).ok()?;
        let card = YieldCard::decode(&card_bytes)?;
        for (name, recorded) in &card.env_watches {
            let now = match std::env::var_os(name) {
                Some(value) => Some(value.into_string().ok()?),
                None => None,
            };
            if &now != recorded {
                return None;
            }
        }
        if !card.watches.iter().all(|watch| watch_holds(&job.scene, watch)) {
            return None;
        }
        if let Some(sha) = &card.watch_all
            && job.scene.manifest_print().ok().as_ref() != Some(sha)
        {
            return None;
        }
        let stored = read_capped(&mut open_unfollowed(&entry.join(PRINTOUT_LEAF)).ok()?, card.printout_size).ok()?;
        if stored.len() as u64 != card.printout_size || hash_of_bytes(&stored) != card.printout_sha {
            return None;
        }
        let printout = job.scene.expand_tokens(std::str::from_utf8(&stored).ok()?);
        if !job.scene.link_dirs_hold(&printout) {
            return None;
        }
        let outdir = entry.join(OUTDIR_LEAF);
        let meta = std::fs::symlink_metadata(&outdir).ok()?;
        if !meta.is_dir() {
            return None;
        }
        restore(&job.scene, &outdir, &card.items, job.depot.verify_reads()).ok()?;
        Some(printout)
    }

    /// Writes `printout`, `outdir/` and `card` into `staging` (§11.9.4), or says why
    /// the run is not cacheable (§11.9.5).
    pub(super) fn compose(scene: &Scene, package: &str, stdout: &[u8], staging: &Path) -> Result<(), Refusal> {
        let text = std::str::from_utf8(stdout).map_err(|_| Refusal::NotUtf8)?;
        if text.contains(TOKEN_MARK) || stdout.len() as u64 > PRINTOUT_LIMIT_BYTES {
            return Err(Refusal::Unrepresentable);
        }
        if scene.mentions_target(text) {
            return Err(Refusal::TargetPath);
        }
        let printout = scene.to_tokens(text);
        let found = parse_directives(text);
        let (watches, watch_all) = fingerprint_watches(scene, &found)?;
        let mut env_watches: Vec<(String, Option<String>)> = Vec::new();
        for name in &found.env_changed {
            if env_watches.iter().any(|(seen, _)| seen == name) {
                continue;
            }
            let value = match std::env::var_os(name) {
                Some(value) => Some(value.into_string().map_err(|_| Refusal::Unrepresentable)?),
                None => None,
            };
            env_watches.push((name.clone(), value));
        }
        let items = capture(scene, &staging.join(OUTDIR_LEAF))?;
        let write = |leaf: &str, bytes: &[u8]| -> Result<(), Refusal> {
            let mut file = mint_owner_file(&staging.join(leaf)).map_err(|_| Refusal::Unreadable)?;
            file.write_all(bytes).map_err(|_| Refusal::Unreadable)
        };
        write(PRINTOUT_LEAF, printout.as_bytes())?;
        let card = YieldCard {
            package: package.to_string(),
            watches,
            watch_all,
            env_watches,
            printout_size: printout.len() as u64,
            printout_sha: hash_of_bytes(printout.as_bytes()),
            items,
        };
        write(CARD_LEAF, card.encode().as_bytes())
    }

    /// Stores the entry under latch `yield-<key>` (D3.7). False when nothing was stored.
    fn publish(job: &Job, stdout: &[u8]) -> bool {
        let Ok(_latch) = job.depot.try_latch(LatchKind::Yield, job.key.as_str()) else { return false };
        let Ok(shard) = job.depot.ready_dir(&[AREA_YIELDS, job.key.shard()]) else { return false };
        let staging = shard.join(format!(".wz~{}.{}.{}", job.key, std::process::id(), next_seq()));
        let stored = mint_owner_dirs(&staging).is_ok()
            && compose(&job.scene, &job.package, stdout, &staging).is_ok()
            && {
                let entry = shard.join(job.key.as_str());
                let cleared = match std::fs::symlink_metadata(&entry) {
                    Ok(_) => erase_path(&entry).is_ok(),
                    Err(e) => e.kind() == std::io::ErrorKind::NotFound,
                };
                cleared && std::fs::rename(&staging, &entry).is_ok()
            };
        if std::fs::symlink_metadata(&staging).is_ok() {
            let _ = erase_path(&staging);
        }
        stored
    }

    #[cfg(all(test, unix))]
    mod tests {
        use super::*;
        use crate::fsguard::chmod_path;
        use crate::testkit::{scratch_depot, scratch_dir, EnvGuard};
        use crate::yields::shim::ENV_BUILD_SCRIPT_CACHE;
        use std::time::Duration;

        /// Clears every variable the runner reads, then sets the scene.
        fn scene_env(out_dir: &Path, manifest: &Path) -> EnvGuard {
            let mut env = EnvGuard::set(ENV_BUILD_SCRIPT_CACHE, None);
            for name in [ENV_BUILD_SCRIPT_CACHE_LOG, ROOT_HANDOFF_VAR, ENV_CARGO_TARGET_DIR, ENV_CARGO_BUILD_TARGET_DIR] {
                env.put(name, None);
            }
            env.put(ENV_OUT_DIR, Some(out_dir.to_str().unwrap()));
            env.put(ENV_CARGO_MANIFEST_DIR, Some(manifest.to_str().unwrap()));
            env.put(ENV_CARGO_PKG_NAME, Some("demo"));
            env
        }

        /// A package checkout with `build.rs` and a fresh `OUT_DIR`.
        fn checkout(base: &Path, name: &str) -> (PathBuf, PathBuf) {
            let manifest = base.join(name);
            let out = manifest.join("target/debug/build/demo-0123/out");
            std::fs::create_dir_all(&out).unwrap();
            std::fs::write(manifest.join("build.rs"), b"fn main() {}\n").unwrap();
            (manifest, out)
        }

        /// A real build script that counts its runs in `counter`.
        fn script(base: &Path, counter: &Path, body: &str) -> PathBuf {
            let path = base.join("build-script-build.wz-inner");
            let text = format!("#!/bin/sh\necho run >> '{}'\n{body}", counter.display());
            std::fs::write(&path, text).unwrap();
            chmod_path(&path, 0o755).unwrap();
            path
        }

        fn runs(counter: &Path) -> usize {
            std::fs::read_to_string(counter).map(|t| t.lines().count()).unwrap_or(0)
        }

        fn shim(real: &Path, root: &Path, out: &mut Vec<u8>) -> i32 {
            drive_runner(&[real.as_os_str().to_owned(), root.as_os_str().to_owned()], out)
        }

        fn yield_entries(root: &Path) -> usize {
            let Ok(shards) = std::fs::read_dir(root.join("ed1").join(AREA_YIELDS)) else { return 0 };
            shards
                .flatten()
                .flat_map(|shard| std::fs::read_dir(shard.path()).into_iter().flatten().flatten())
                .filter(|entry| !entry.file_name().to_string_lossy().starts_with(".wz~"))
                .count()
        }

        const BODY: &str = "printf '%s\\n' \"generated in $OUT_DIR\" > \"$OUT_DIR/gen.rs\"\n\
                            echo \"cargo:rerun-if-changed=build.rs\"\n\
                            echo \"cargo:rerun-if-changed=$OUT_DIR/gen.rs\"\n\
                            echo \"cargo:rustc-env=GEN=$OUT_DIR/gen.rs\"\n";

        #[test]
        fn yields_runner_misses_then_hits_in_another_checkout() {
            let base = scratch_dir("yields-e2e");
            let (root, _depot) = scratch_depot("yields-e2e-depot");
            let counter = base.join("runs");
            let real = script(&base, &counter, BODY);
            let (one_manifest, one_out) = checkout(&base, "one");
            let mut printed = Vec::new();
            {
                let _env = scene_env(&one_out, &one_manifest);
                let before = SystemTime::now();
                assert_eq!(shim(&real, &root, &mut printed), 0);
                let gen_mtime = std::fs::metadata(one_out.join("gen.rs")).unwrap().modified().unwrap();
                assert!(gen_mtime <= before - Duration::from_millis(1500), "clamped");
            }
            assert_eq!(runs(&counter), 1);
            assert_eq!(String::from_utf8(printed).unwrap().lines().last().unwrap(), format!("cargo:rustc-env=GEN={}/gen.rs", one_out.display()));
            assert_eq!(yield_entries(&root), 1);

            let (two_manifest, two_out) = checkout(&base, "two");
            let mut printed = Vec::new();
            {
                let _env = scene_env(&two_out, &two_manifest);
                assert_eq!(shim(&real, &root, &mut printed), 0);
            }
            assert_eq!(runs(&counter), 1, "the second checkout must hit");
            let text = String::from_utf8(printed).unwrap();
            assert!(text.contains(&format!("cargo:rustc-env=GEN={}/gen.rs", two_out.display())), "{text}");
            assert_eq!(std::fs::read_to_string(two_out.join("gen.rs")).unwrap(), format!("generated in {}\n", two_out.display()));

            std::fs::write(two_manifest.join("build.rs"), b"fn main() { changed() }\n").unwrap();
            {
                let _env = scene_env(&two_out, &two_manifest);
                assert_eq!(shim(&real, &root, &mut Vec::new()), 0);
            }
            assert_eq!(runs(&counter), 2, "a changed rerun-if-changed input must miss");
        }

        #[test]
        fn yields_runner_failed_script_is_not_stored() {
            let base = scratch_dir("yields-e2e-fail");
            let (root, _depot) = scratch_depot("yields-e2e-fail-depot");
            let counter = base.join("runs");
            let real = script(&base, &counter, "echo cargo:rerun-if-changed=build.rs\nexit 3\n");
            let (manifest, out) = checkout(&base, "pkg");
            let _env = scene_env(&out, &manifest);
            assert_eq!(shim(&real, &root, &mut Vec::new()), 3);
            assert_eq!(shim(&real, &root, &mut Vec::new()), 3);
            assert_eq!(runs(&counter), 2);
            assert_eq!(yield_entries(&root), 0);
            assert_eq!(drive_runner(&[real.as_os_str().to_owned()], &mut Vec::new()), 2);
            assert_eq!(shim(&base.join("missing-script"), &root, &mut Vec::new()), 1);
        }

        #[test]
        fn yields_runner_old_or_moved_root_runs_uncached_and_writes_nothing() {
            let base = scratch_dir("yields-e2e-old");
            let counter = base.join("runs");
            let real = script(&base, &counter, "echo cargo:rerun-if-changed=build.rs\n");
            let (manifest, out) = checkout(&base, "pkg");
            let old_root = base.join("old-store");
            std::fs::create_dir_all(old_root.join("objects")).unwrap();
            let listing = |dir: &Path| -> Vec<String> {
                let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
                names.sort();
                names
            };
            let before = listing(&old_root);
            let mut env = scene_env(&out, &manifest);
            let mut printed = Vec::new();
            assert_eq!(shim(&real, &old_root, &mut printed), 0);
            assert_eq!(shim(&real, &old_root, &mut printed), 0);
            assert_eq!(runs(&counter), 2);
            assert_eq!(listing(&old_root), before);
            assert!(printed.is_empty(), "pass-through output is inherited, not captured");

            let (root, _depot) = scratch_depot("yields-e2e-moved");
            let (other, _other_depot) = scratch_depot("yields-e2e-moved-other");
            env.put(ROOT_HANDOFF_VAR, Some(other.to_str().unwrap()));
            assert_eq!(shim(&real, &root, &mut Vec::new()), 0);
            assert_eq!(yield_entries(&root), 0);
            assert_eq!(yield_entries(&other), 0);
            env.put(ROOT_HANDOFF_VAR, Some(root.to_str().unwrap()));
            assert_eq!(shim(&real, &root, &mut Vec::new()), 0);
            assert_eq!(yield_entries(&root), 1);
            env.put(ENV_BUILD_SCRIPT_CACHE, Some("0"));
            assert_eq!(shim(&real, &root, &mut Vec::new()), 0);
            assert_eq!(runs(&counter), 5, "cache off runs the script");
        }

        #[test]
        fn yields_compose_refusals() {
            let base = scratch_dir("yields-refuse");
            let (manifest, out) = checkout(&base, "pkg");
            let _env = scene_env(&out, &manifest);
            let scene = Scene::new(out.as_os_str(), manifest.as_os_str(), &[], &base).unwrap();
            let stage = |n: usize| {
                let dir = base.join(format!("stage{n}"));
                std::fs::create_dir_all(&dir).unwrap();
                dir
            };
            assert_eq!(compose(&scene, "demo", b"cargo:warning=\xff\n", &stage(1)), Err(Refusal::NotUtf8));
            let deps = manifest.join("target/debug/deps");
            let text = format!("cargo:rerun-if-changed=build.rs\ncargo:rustc-link-search=native={}\n", deps.display());
            assert_eq!(compose(&scene, "demo", text.as_bytes(), &stage(2)), Err(Refusal::TargetPath));
            for n in 0..501 {
                std::fs::write(manifest.join(format!("f{n}.txt")), b"x").unwrap();
            }
            assert_eq!(compose(&scene, "demo", b"cargo:rustc-cfg=x\n", &stage(3)), Err(Refusal::Fingerprint));
            std::fs::write(out.join("blob.bin"), [b"\0\0".as_slice(), out.to_str().unwrap().as_bytes()].concat()).unwrap();
            assert_eq!(compose(&scene, "demo", b"cargo:rerun-if-changed=build.rs\n", &stage(4)), Err(Refusal::BinaryOutDir));
            std::fs::remove_file(out.join("blob.bin")).unwrap();
            let staged = stage(5);
            let text = format!("cargo:rerun-if-changed=build.rs\ncargo:rustc-env=G={}/g.rs\n", out.display());
            compose(&scene, "demo", text.as_bytes(), &staged).unwrap();
            let card = YieldCard::decode(&std::fs::read(staged.join(CARD_LEAF)).unwrap()).unwrap();
            assert_eq!(card.package, "demo");
            assert!(std::fs::read_to_string(staged.join(PRINTOUT_LEAF)).unwrap().contains("G=@@wz.out-dir@@/g.rs"));
        }

        #[test]
        fn yields_reuses_matching_wzid_and_rejects_same_size_same_mtime_overwrite() {
            use std::os::unix::fs::MetadataExt;

            let base = scratch_dir("yields-wzid");
            let write_wzid_text = |wzid_path: &Path, sha: &HexKey, meta: &std::fs::Metadata| {
                let mod_ns = i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec());
                let chg_ns = i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec());
                let body = format!(
                    "wzid 1\nsha {sha}\nunit -\ncomplete 0\nstamp {} {} {} {} {}\n",
                    meta.dev(),
                    meta.ino(),
                    meta.len(),
                    mod_ns,
                    chg_ns,
                );
                std::fs::write(wzid_path, body).unwrap();
            };

            // 1. Direct `<real>.wzid` matches exact 5-field stamp (sentinel SHA proves no re-hash).
            let real = base.join("build_script_build-1.wz-inner");
            std::fs::write(&real, b"#!/bin/sh\nexit 0\n").unwrap();
            let orig_meta = std::fs::symlink_metadata(&real).unwrap();
            let orig_mtime = orig_meta.modified().unwrap();
            let sentinel = HexKey::parse(&"a".repeat(64)).unwrap();
            let direct_wzid = base.join("build_script_build-1.wz-inner.wzid");
            let sibling_wzid = base.join("build_script_build-1.wzid");
            write_wzid_text(&direct_wzid, &sentinel, &orig_meta);
            write_wzid_text(&sibling_wzid, &sentinel, &orig_meta);
            assert_eq!(read_wzid_sha(&real), Some(sentinel));

            // 2. In-place same-size, same-mtime overwrite (advancing only `ctime`) must miss
            // even when both `<real>.wzid` and sibling `<base>.wzid` are present.
            std::thread::sleep(Duration::from_millis(20));
            {
                let mut f = std::fs::OpenOptions::new().write(true).open(&real).unwrap();
                f.write_all(b"#!/bin/sh\nexit 9\n").unwrap();
                f.set_modified(orig_mtime).unwrap();
            }
            let after_meta = std::fs::symlink_metadata(&real).unwrap();
            assert_eq!(after_meta.dev(), orig_meta.dev());
            assert_eq!(after_meta.ino(), orig_meta.ino());
            assert_eq!(after_meta.len(), orig_meta.len());
            assert_eq!(after_meta.mtime(), orig_meta.mtime());
            assert_eq!(after_meta.mtime_nsec(), orig_meta.mtime_nsec());
            assert_ne!(
                (after_meta.ctime(), after_meta.ctime_nsec()),
                (orig_meta.ctime(), orig_meta.ctime_nsec()),
                "in-place overwrite must advance ctime"
            );
            assert_eq!(
                read_wzid_sha(&real),
                None,
                "same-size same-mtime overwrite advancing only ctime must invalidate .wzid"
            );

            // 3. Sibling `<base>.wzid` alone (without `<real>.wzid`) must never be trusted.
            std::fs::remove_file(&direct_wzid).unwrap();
            let fresh_meta = std::fs::symlink_metadata(&real).unwrap();
            write_wzid_text(&sibling_wzid, &sentinel, &fresh_meta);
            assert_eq!(read_wzid_sha(&real), None);

            // 4. Symlink `real` must never reuse `.wzid`.
            let link = base.join("link.wz-inner");
            std::os::unix::fs::symlink(&real, &link).unwrap();
            let target_meta = std::fs::metadata(&link).unwrap();
            write_wzid_text(&base.join("link.wz-inner.wzid"), &sentinel, &target_meta);
            assert_eq!(read_wzid_sha(&link), None);
        }

        #[test]
        fn yields_runner_skips_publish_for_fast_open_script_in_large_manifest() {
            let base = scratch_dir("yields-fast-open-skip");
            let (root, _depot) = scratch_depot("yields-fast-open-skip-depot");
            let counter = base.join("runs");
            let real = script(&base, &counter, "echo cargo:rustc-cfg=fast_open\n");

            // 1. Deterministic threshold, directive, and OUT_DIR checks (no wall-clock race).
            let (big_manifest, big_out) = checkout(&base, "big_bytes");
            std::fs::write(big_manifest.join("tables.rs"), vec![b'a'; (256 << 10) + 1]).unwrap();
            let big_scene = Scene::new(
                big_out.as_os_str(),
                big_manifest.as_os_str(),
                &[],
                &big_manifest,
            )
            .unwrap();
            assert!(should_skip_fast_open_publish_within(
                &big_scene,
                "cargo:rustc-cfg=fast_open\n",
                Duration::from_millis(10),
                FAST_OPEN_EXEC_MAX,
            ));
            assert!(
                !should_skip_fast_open_publish_within(
                    &big_scene,
                    "cargo:rustc-cfg=fast_open\n",
                    FAST_OPEN_EXEC_MAX,
                    FAST_OPEN_EXEC_MAX,
                ),
                "scripts at or above FAST_OPEN_EXEC_MAX must still publish"
            );
            assert!(
                !should_skip_fast_open_publish_within(
                    &big_scene,
                    "cargo:rerun-if-changed=build.rs\n",
                    Duration::from_millis(1),
                    FAST_OPEN_EXEC_MAX,
                ),
                "explicit rerun-if-changed scripts must still publish"
            );
            assert!(
                !should_skip_fast_open_publish_within(
                    &big_scene,
                    "cargo:rerun-if-env-changed=FOO\n",
                    Duration::from_millis(1),
                    FAST_OPEN_EXEC_MAX,
                ),
                "explicit rerun-if-env-changed scripts must still publish"
            );
            std::fs::write(big_out.join("gen.rs"), b"// generated\n").unwrap();
            assert!(
                !should_skip_fast_open_publish_within(
                    &big_scene,
                    "cargo:rustc-cfg=fast_open\n",
                    Duration::from_millis(1),
                    FAST_OPEN_EXEC_MAX,
                ),
                "scripts writing to OUT_DIR must still publish"
            );
            std::fs::remove_file(big_out.join("gen.rs")).unwrap();

            // 2. End-to-end runner test with generous test budget: >256 KiB skips publish while forwarding stdout & writing receipt.
            let mut printed = Vec::new();
            {
                let _env = scene_env(&big_out, &big_manifest);
                let job = prepare(&real, &root).expect("prepare big_bytes");
                assert_eq!(
                    cached_with_fast_open_max(&job, &[], &mut printed, SystemTime::now(), Instant::now(), Duration::from_secs(30)),
                    0
                );
            }
            assert_eq!(String::from_utf8(printed).unwrap(), "cargo:rustc-cfg=fast_open\n");
            let receipt_path = big_out.parent().unwrap().join(".wz-open-script.json");
            assert!(receipt_path.is_file(), "open-script receipt must still be written");
            let receipt_text = std::fs::read_to_string(&receipt_path).unwrap();
            assert!(receipt_text.contains("cargo:rustc-cfg=fast_open"), "{receipt_text}");
            assert_eq!(yield_entries(&root), 0, "fast open script over 256 KiB manifest must skip publish");

            // 3. >16 small files in manifest dir also skips publish.
            let (many_manifest, many_out) = checkout(&base, "many_files");
            for n in 0..16 {
                std::fs::write(many_manifest.join(format!("f{n}.rs")), b"// small\n").unwrap();
            }
            // checkout() already wrote build.rs, giving 17 regular files (>16).
            let mut printed = Vec::new();
            {
                let _env = scene_env(&many_out, &many_manifest);
                let job = prepare(&real, &root).expect("prepare many_files");
                assert_eq!(
                    cached_with_fast_open_max(&job, &[], &mut printed, SystemTime::now(), Instant::now(), Duration::from_secs(30)),
                    0
                );
            }
            assert_eq!(String::from_utf8(printed).unwrap(), "cargo:rustc-cfg=fast_open\n");
            assert!(many_out.parent().unwrap().join(".wz-open-script.json").is_file());
            assert_eq!(yield_entries(&root), 0, "fast open script over 16 files must skip publish");

            // 4. Tiny manifest dir (<=16 files, <=256 KiB) still caches normally even when >256 KiB lives under target/.
            let (tiny_manifest, tiny_out) = checkout(&base, "tiny_pkg");
            std::fs::write(tiny_manifest.join("target/ignored.bin"), vec![0u8; 300 << 10]).unwrap();
            let mut printed = Vec::new();
            {
                let _env = scene_env(&tiny_out, &tiny_manifest);
                let job = prepare(&real, &root).expect("prepare tiny_pkg");
                assert_eq!(
                    cached_with_fast_open_max(&job, &[], &mut printed, SystemTime::now(), Instant::now(), Duration::from_secs(30)),
                    0
                );
            }
            assert_eq!(String::from_utf8(printed).unwrap(), "cargo:rustc-cfg=fast_open\n");
            assert_eq!(yield_entries(&root), 1, "tiny manifest dir must still publish");
        }
    }
}
