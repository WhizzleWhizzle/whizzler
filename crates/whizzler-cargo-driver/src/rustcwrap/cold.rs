//! Size-sensitive frontend routing for cold dev dependencies.
//! An archive stat is a scheduling hint only. It never decides cache validity,
//! what gets compiled, or which diagnostics rustc must run.
use std::fs::File;
use std::path::Path;

use super::{ColdPoolKnob, UnitJob, cold_pool_knob, host_logical_cpus};
use crate::envplan::names;

pub(super) const STOCK_METADATA: &str = "cold-stock-metadata-v1";
const LARGE_ARCHIVE: u64 = 256 * 1024;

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
