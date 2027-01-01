//! Size-sensitive frontend routing for cold dev dependencies.
//! An archive stat is a scheduling hint only. It never decides cache validity,
//! what gets compiled, or which diagnostics rustc must run.
use std::fs::File;
use std::path::Path;

use super::invocation::RustcLine;
use super::{ColdPoolKnob, UnitJob, cold_pool_knob, host_logical_cpus};
use crate::envplan::child::ConductorEnv;
use crate::envplan::names;

pub(super) const STOCK_METADATA: &str = "cold-stock-metadata-v1";
const LARGE_ARCHIVE: u64 = 256 * 1024;

/// Frontend thread count for cold `-O0` compiles (both direct `rustc` and `Lane::Many`
/// cold pool workers) when neither explicit thread overrides nor Quiet caps are active.
/// Scaling to `min(host_cpus, seats, 8)` prevents launch-time bursts of tiny leaf crates
/// from trapping critical-path libraries (`regex_syntax`, `regex_automata`, `ignore`) at
/// 2 threads for the remainder of their frontend pass.
pub(crate) fn cold_debug_zthreads(base_env: &ConductorEnv, host_cpus: usize) -> Option<u32> {
    if host_cpus < 4 || base_env.get(names::CPU_QOS).is_some() {
        return None;
    }
    let seats = base_env
        .text(names::SLOT_COUNT)
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(host_cpus);
    let budget = host_cpus.min(seats);
    (budget >= 4).then_some(budget.min(crate::budget::DYNAMIC_SOLO_ZTHREADS_LIMIT as usize) as u32)
}

/// Returns the widened `-Zthreads` width when `base_env` is a cold build (`TREE_COLD` or
/// `TREE_FRESH`) and `line` is a `-O0` debug compile; returns `None` for warm or optimized
/// units so they keep their existing thread policies untouched.
pub(crate) fn cold_debug_zthreads_for(base_env: &ConductorEnv, line: &RustcLine, host_cpus: usize) -> Option<u32> {
    let is_cold = base_env.get(names::TREE_COLD).is_some() || base_env.get(names::TREE_FRESH).is_some();
    (is_cold && line.opt_level().is_none_or(|o| o == "0"))
        .then(|| cold_debug_zthreads(base_env, host_cpus))
        .flatten()
}

fn archive_size(manifest: &Path) -> Option<u64> {
    // Cargo unpacks registry/src/<index>/<package> from the sibling cache.
    // Custom layouts, git dependencies and missing archives get normal routing.
    let index = manifest.parent()?;
    let src = index.parent()?;
    let registry = src.parent()?;
    if src.file_name()? != "src" || registry.file_name()? != "registry" {
        return None;
    }
    let mut archive = manifest.file_name()?.to_os_string();
    archive.push(".crate");
    let file = registry
        .join("cache")
        .join(index.file_name()?)
        .join(archive);
    let meta = file.symlink_metadata().ok()?;
    meta.is_file().then_some(meta.len())
}

fn width(seats: u32, jobs: u32, cpus: usize) -> Option<u32> {
    let budget = seats.min(jobs).min(cpus as u32);
    (budget >= 6).then_some((budget / 2).min(5))
}

fn reserve(session: &Path) -> Option<File> {
    let path = session.parent()?.join("cold-frontend.lock");
    let file = File::options()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
        .ok()?;
    file.try_lock().ok()?;
    Some(file)
}

/// Hold the nonblocking lease until rustc publishes metadata or exits.
/// Contention and probe failures never stall unrelated Cargo jobs.
pub(super) fn wide_frontend(job: &UnitJob<'_>) -> Option<(File, u32)> {
    if !job.dress.tags.contains(&STOCK_METADATA) {
        return None;
    }
    let env = job.base_env;
    if !matches!(cold_pool_knob(env), ColdPoolKnob::Auto)
        || job.handoff.pool_off
        || job.handoff.zthreads.unwrap_or(1) < 2
        || job.line.has_unstable("threads")
        || job.line.words.iter().any(|s| s.starts_with("--jobs"))
        || [
            names::CPU_QOS,
            names::CPU_FRONTEND,
            super::inject::RUSTC_THREADS_ENV,
            names::POOL_SIZE,
            crate::pool::berth::POOL_WORKERS_ENV,
        ]
        .iter()
        .any(|key| env.present_value(key).is_some())
    {
        return None;
    }
    let bytes = archive_size(Path::new(env.present_value(names::CARGO_MANIFEST_DIR)?))?;
    if bytes < LARGE_ARCHIVE {
        return None;
    }
    let threads = width(
        env.text(names::SLOT_COUNT)?.parse().ok()?,
        env.text(names::SLOT_JOBS)?.parse().ok()?,
        host_logical_cpus(),
    )?;
    let lease = reserve(Path::new(env.present_value(names::SESSION)?))?;
    Some((lease, threads))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_debug_zthreads_scales_to_budget_and_respects_qos_and_seats() {
        let empty = ConductorEnv::seeded_with([]);
        assert_eq!(cold_debug_zthreads(&empty, 14), Some(8));
        assert_eq!(cold_debug_zthreads(&empty, 8), Some(8));
        assert_eq!(cold_debug_zthreads(&empty, 6), Some(6));
        assert_eq!(cold_debug_zthreads(&empty, 2), None);

        let capped = ConductorEnv::from_text_pairs(&[(names::SLOT_COUNT, "5")]);
        assert_eq!(cold_debug_zthreads(&capped, 14), Some(5));

        let quiet = ConductorEnv::from_text_pairs(&[(names::CPU_QOS, "1")]);
        assert_eq!(cold_debug_zthreads(&quiet, 14), None);

        let dbg = super::super::invocation::read_rustc_line(vec!["--crate-name".into(), "demo".into(), "lib.rs".into()]).unwrap();
        let opt = super::super::invocation::read_rustc_line(vec!["--crate-name".into(), "demo".into(), "lib.rs".into(), "-Copt-level=3".into()]).unwrap();
        let cold = ConductorEnv::from_text_pairs(&[(names::TREE_COLD, "1"), (names::SLOT_COUNT, "8")]);
        assert_eq!(cold_debug_zthreads_for(&cold, &dbg, 8), Some(8));
        assert_eq!(cold_debug_zthreads_for(&cold, &opt, 8), None);
        assert_eq!(cold_debug_zthreads_for(&empty, &dbg, 8), None);
    }

    #[test]
    fn small_or_constrained_hosts_keep_normal_routing() {
        assert_eq!(width(8, 8, 8), Some(4));
        assert_eq!(width(32, 32, 32), Some(5));
        assert_eq!(width(4, 8, 8), None);
        assert_eq!(width(8, 1, 12), None);
        assert_eq!(width(8, 8, 2), None);
    }

    #[test]
    fn archive_hint_and_lease_are_local_and_optional() {
        let root = std::env::temp_dir().join(crate::session::mint_token_hex());
        let manifest = root.join("registry/src/index/example-1.2.3");
        let cache = root.join("registry/cache/index");
        std::fs::create_dir_all(&cache).unwrap();
        assert_eq!(archive_size(&manifest), None);
        std::fs::write(cache.join("example-1.2.3.crate"), b"abcd").unwrap();
        assert_eq!(archive_size(&manifest), Some(4));
        assert_eq!(
            archive_size(&root.join("git/checkouts/index/example-1.2.3")),
            None
        );
        let session = root.join("events.tsv");
        let lease = reserve(&session).unwrap();
        assert!(reserve(&session).is_none());
        drop(lease);
        assert!(reserve(&session).is_some());
        std::fs::remove_dir_all(root).unwrap();
    }
}
