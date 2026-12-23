//! Test-only helpers: scratch directories and serialised environment changes.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// A fresh, empty, canonical directory under the system temp dir with a pid+seq suffix.
pub(crate) fn scratch_dir(tag: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    dir.push(format!("wzdepot-{tag}-{pid}-{seq}", pid = std::process::id(), seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed)));
    // A leftover from an earlier run with the same pid is cleared; absence is fine.
    std::fs::remove_dir_all(&dir).ok();
    std::fs::DirBuilder::new().recursive(true).create(&dir).expect("create scratch dir");
    dir.canonicalize().expect("canonical scratch dir")
}

/// Lays out files under `base`: each `(relative path, contents)` is written after its
/// parent directories are made.
pub(crate) fn sow_files(base: &Path, plan: &[(&str, &[u8])]) {
    for &(rel, body) in plan {
        let at = base.join(rel);
        if let Some(parent) = at.parent() {
            std::fs::DirBuilder::new().recursive(true).create(parent).expect("sow parent dir");
        }
        std::fs::write(&at, body).expect("sow file");
    }
}

/// A claimed depot root in a scratch directory.
pub(crate) fn scratch_depot(tag: &str) -> (PathBuf, crate::Depot) {
    let root = scratch_dir(tag).join("depot");
    crate::edition::claim_root_dir(&root).expect("claim scratch depot");
    let depot = crate::Depot::at(&root);
    (root, depot)
}

/// Holds the process-wide environment lock; restores every changed variable on drop.
pub(crate) struct EnvGuard {
    saved: Vec<(String, Option<OsString>)>,
    _lock: MutexGuard<'static, ()>,
}

impl EnvGuard {
    /// Takes the lock without changing anything.
    pub(crate) fn lock() -> EnvGuard {
        let lock = ENV_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        EnvGuard { saved: Vec::new(), _lock: lock }
    }

    /// Takes the lock and sets (or removes, with `None`) one variable.
    pub(crate) fn set(name: &str, value: Option<&str>) -> EnvGuard {
        let mut guard = EnvGuard::lock();
        guard.put(name, value);
        guard
    }

    /// Sets (or removes) another variable while the lock is held.
    pub(crate) fn put(&mut self, name: &str, value: Option<&str>) {
        if !self.saved.iter().any(|(n, _)| n == name) {
            self.saved.push((name.to_string(), std::env::var_os(name)));
        }
        // SAFETY: every test that changes the environment holds ENV_LOCK.
        unsafe {
            match value {
                Some(v) => std::env::set_var(name, v),
                None => std::env::remove_var(name),
            }
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (name, value) in self.saved.drain(..).rev() {
            // SAFETY: the lock is still held here.
            unsafe {
                match value {
                    Some(v) => std::env::set_var(&name, v),
                    None => std::env::remove_var(&name),
                }
            }
        }
    }
}
