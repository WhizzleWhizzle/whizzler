//! Unit restore (§11.6): stage one output next to its destination, publish it by
//! rename after an identity re-check, and delete abandoned stages on drop.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::cow::{
    clones_switched_off, is_cross_device, reflink_or_fail, wants_hard_link, wants_readonly_dep_hard_link,
    CloneCapability, Duplication,
};
use crate::fault::{DepotError, DepotResult, IntegrityFault};
#[cfg(unix)]
use crate::fsguard::chmod_path;
use crate::fsguard::{
    refresh_mtime, refresh_mtime_if_unshared, replace_file_moving_locked_aside, scratch_twin, InodeStamp,
};
use crate::hexkey::digest_file;
use crate::layout::Depot;
use crate::ledger::UnitOutput;
use crate::notices::note_exdev;

/// A staged output. Dropping it removes the temp file.
pub struct PendingPlacement {
    temp: Option<PathBuf>,
    dest: PathBuf,
    identity: Option<InodeStamp>,
    method: Duplication,
}

/// A published output.
#[derive(Debug)]
pub struct Placed {
    pub path: PathBuf,
    pub method: Duplication,
    pub meta: Option<std::fs::Metadata>,
}

impl Depot {
    /// §11.6 "stage one output". Creates missing parents of `dest`.
    pub fn ready_placement(&self, out: &UnitOutput, dest: &Path) -> DepotResult<PendingPlacement> {
        self.ready_placement_hashed(out, dest, false)
    }

    /// [`Depot::ready_placement`] that always re-hashes the staged copy, for objects
    /// stored without a device flush (a crash can leave the right size, wrong bytes). A
    /// damaged object is quarantined so the next compile stores it again.
    pub fn ready_placement_verified(&self, out: &UnitOutput, dest: &Path) -> DepotResult<PendingPlacement> {
        self.ready_placement_hashed(out, dest, true)
    }

    fn ready_placement_hashed(&self, out: &UnitOutput, dest: &Path, always_hash: bool) -> DepotResult<PendingPlacement> {
        let temp = scratch_twin(dest);
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| DepotError::io("create", parent, e))?;
        }
        let mut pending = PendingPlacement { temp: Some(temp.clone()), dest: dest.to_path_buf(), identity: None, method: Duplication::Copied };
        pending.method = match self.fill_stage(out, dest, &temp) {
            Ok(method) => method,
            Err(e) => {
                if matches!(e, DepotError::Integrity { .. }) && (always_hash || self.verify_reads()) {
                    self.quarantine_damaged(&out.key);
                }
                return Err(e);
            }
        };
        match self.finish_stage(out, &temp, pending.method, always_hash) {
            Ok(identity) => {
                pending.identity = identity;
                Ok(pending)
            }
            Err(e) => {
                if matches!(e, DepotError::Integrity { .. }) && (always_hash || self.verify_reads()) {
                    self.quarantine_damaged(&out.key);
                }
                Err(e)
            }
        }
    }

    /// Fills the temp file: hard link (macOS rule), clone, or exclusive copy.
    fn fill_stage(&self, out: &UnitOutput, dest: &Path, temp: &Path) -> DepotResult<Duplication> {
        let leaf = dest.file_name().unwrap_or_default();
        let bare = self.bare_path(&out.key);
        let have_bare = self.holds_bare(&out.key, out.size);
        if (cfg!(unix) || cfg!(windows)) && have_bare {
            if wants_hard_link(leaf, out.executable) && std::fs::hard_link(&bare, temp).is_ok() {
                return Ok(Duplication::HardLinked);
            }
            if !clones_switched_off() && self.restore_clone_allowed(dest) {
                match reflink_or_fail(&bare, temp) {
                    Ok(()) => return Ok(Duplication::Cloned),
                    Err(e) => {
                        let _ = std::fs::remove_file(temp);
                        self.remember_restore_failure(dest, &e);
                    }
                }
            }
            if wants_readonly_dep_hard_link(leaf, out.executable)
                && self.restore_allows_same_dev_hardlink(dest)
                && std::fs::hard_link(&bare, temp).is_ok()
            {
                return Ok(Duplication::HardLinked);
            }
        }
        let bytes = self.read_object(&out.key, Some(out.size))?;
        let written = (|| {
            let mut file = crate::fsguard::mint_owner_file(temp)?;
            file.write_all(&bytes)
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(temp);
            return Err(DepotError::io("stage", temp, e));
        }
        Ok(Duplication::Copied)
    }

    /// Checks, sets the mode and a fresh mtime, hashes when required, and records the
    /// identity (Unix). The temp file stays for the caller's `PendingPlacement` to own.
    fn finish_stage(&self, out: &UnitOutput, temp: &Path, method: Duplication, always_hash: bool) -> DepotResult<Option<InodeStamp>> {
        let meta = std::fs::symlink_metadata(temp).map_err(|e| DepotError::io("inspect", temp, e))?;
        if !meta.is_file() {
            return Err(DepotError::integrity(temp, IntegrityFault::NotRegular));
        }
        if meta.len() != out.size {
            return Err(DepotError::integrity(temp, IntegrityFault::WrongSize { expected: out.size, found: meta.len() }));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = match method {
                Duplication::HardLinked if out.executable => 0o555,
                Duplication::HardLinked => 0o444,
                _ if out.executable => 0o755,
                _ => 0o644,
            };
            if meta.permissions().mode() & 0o7777 != mode {
                chmod_path(temp, mode).map_err(|e| DepotError::io("set the mode of", temp, e))?;
            }
        }
        // Restored outputs must look newer than their inputs, except hard-linked
        // executables whose inode is shared with the depot and possibly other worktrees.
        if method == Duplication::HardLinked {
            refresh_mtime_if_unshared(temp).map_err(|e| DepotError::io("stamp", temp, e))?;
        } else {
            refresh_mtime(temp).map_err(|e| DepotError::io("stamp", temp, e))?;
        }
        let before = temp_identity(temp).map_err(|e| DepotError::io("inspect", temp, e))?;
        // `Duplication::Copied` already verified `bytes` via `read_object` right before writing
        // to the exclusive temp file, so skip redundant disk read-back unless explicitly requested.
        let must_hash = always_hash || self.verify_reads();
        let identity = if must_hash {
            let (found, len) = digest_file(temp).map_err(|e| DepotError::io("verify", temp, e))?;
            if found != out.key || len != out.size {
                return Err(DepotError::integrity(temp, IntegrityFault::WrongHash));
            }
            let after = temp_identity(temp).map_err(|e| DepotError::io("inspect", temp, e))?;
            if after != before {
                return Err(DepotError::integrity(temp, IntegrityFault::ChangedUnderneath));
            }
            after
        } else {
            before
        };
        Ok(identity)
    }

    /// Whether a restore clone is worth trying for `dest`'s device (capability memo).
    fn restore_clone_allowed(&self, dest: &Path) -> bool {
        match self.restore_pair(dest) {
            Some(pair) => !matches!(
                self.inner.clone_memo.recall(pair),
                Some(CloneCapability::Unsupported) | Some(CloneCapability::CrossDevice)
            ),
            None => true,
        }
    }

    /// True when `dest` is on the same device as the depot and reflinks are unavailable
    /// (e.g. Linux `ext4`), making read-only `0o444` hard-linking safe and zero-copy.
    fn restore_allows_same_dev_hardlink(&self, dest: &Path) -> bool {
        match self.restore_pair(dest) {
            Some((a, b)) if a == b => {
                self.inner.clone_memo.recall((a, b)) == Some(CloneCapability::Unsupported)
            }
            _ => false,
        }
    }

    fn remember_restore_failure(&self, dest: &Path, err: &std::io::Error) {
        let found = if is_cross_device(err) {
            note_exdev(self);
            CloneCapability::CrossDevice
        } else {
            CloneCapability::Unsupported
        };
        if let Some(pair) = self.restore_pair(dest) {
            self.inner.clone_memo.remember(pair, found);
        }
    }

    fn restore_pair(&self, dest: &Path) -> Option<(u64, u64)> {
        #[cfg(any(unix, windows))]
        {
            Some((crate::fsguard::device_of_nearest(dest)?, crate::fsguard::device_of_nearest(&self.base())?))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = dest;
            None
        }
    }
}

impl PendingPlacement {
    pub fn dest(&self) -> &Path {
        &self.dest
    }

    pub fn method(&self) -> Duplication {
        self.method
    }

    /// §11.6 "publish": identity re-check, rename over dest (replaces a symlink, never writes through).
    pub fn publish(mut self, want_meta: bool) -> DepotResult<Placed> {
        let Some(temp) = self.temp.clone() else {
            return Err(DepotError::integrity(&self.dest, IntegrityFault::ChangedUnderneath));
        };
        let now = temp_identity(&temp).map_err(|e| DepotError::io("inspect", &temp, e))?;
        if let (Some(identity), Some(current)) = (self.identity, now)
            && current != identity
        {
            return Err(DepotError::integrity(&temp, IntegrityFault::ChangedUnderneath));
        }
        let same_inode = now.is_some_and(|b| {
            temp_identity(&self.dest)
                .ok()
                .flatten()
                .is_some_and(|a| a.dev == b.dev && a.ino == b.ino && (cfg!(unix) || a.dev != 0 || a.ino != 0))
        });
        replace_file_moving_locked_aside(&temp, &self.dest).map_err(|e| DepotError::io("publish", &self.dest, e))?;
        if same_inode {
            // rename(2) between two names of one inode does nothing: drop the temp name.
            let _ = std::fs::remove_file(&temp);
        }
        self.temp = None;
        let meta = if want_meta { std::fs::symlink_metadata(&self.dest).ok() } else { None };
        Ok(Placed { path: self.dest.clone(), method: self.method, meta })
    }
}

/// Captures file identity without following symlinks (zero-extra-syscall `Metadata` path on Unix,
/// NTFS/ReFS `InodeStamp::at` on Windows).
fn temp_identity(path: &Path) -> std::io::Result<Option<InodeStamp>> {
    #[cfg(unix)]
    {
        Ok(Some(InodeStamp::of(&std::fs::symlink_metadata(path)?)))
    }
    #[cfg(windows)]
    {
        Ok(Some(InodeStamp::at(path)?))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = std::fs::symlink_metadata(path)?;
        Ok(None)
    }
}

impl Drop for PendingPlacement {
    fn drop(&mut self) {
        if let Some(temp) = self.temp.take() {
            let _ = std::fs::remove_file(temp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hexkey::hash_of_bytes;
    use crate::testkit::{scratch_depot, scratch_dir};

    fn stored(depot: &Depot, bytes: &[u8], rel: &str, executable: bool) -> UnitOutput {
        let key = depot.put_bytes(bytes).unwrap();
        UnitOutput { rel_path: rel.into(), key, size: bytes.len() as u64, executable }
    }

    fn temp_leftovers(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".wz~"))
            .collect()
    }

    #[test]
    fn restock_sets_modes_and_fresh_mtime() {
        let (_root, depot) = scratch_depot("restock-modes");
        let target = scratch_dir("restock-modes-target");
        let lib = stored(&depot, b"rlib bytes", "deps/libx.rlib", false);
        let exe = stored(&depot, b"exe bytes", "app", true);
        let started = std::time::SystemTime::now() - std::time::Duration::from_secs(1);
        let placed_lib = depot.ready_placement(&lib, &target.join("deps/libx.rlib")).unwrap().publish(true).unwrap();
        let placed_exe = depot.ready_placement(&exe, &target.join("app")).unwrap().publish(false).unwrap();
        assert_eq!(std::fs::read(&placed_lib.path).unwrap(), b"rlib bytes");
        assert!(placed_lib.meta.as_ref().unwrap().modified().unwrap() >= started);
        assert!(placed_exe.meta.is_none());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&placed_lib.path).unwrap().permissions().mode() & 0o777, 0o644);
            assert_eq!(std::fs::metadata(&placed_exe.path).unwrap().permissions().mode() & 0o777, 0o755);
            // The object itself stays read-only (no aliasing of a writable inode).
            let object_mode = std::fs::metadata(depot.bare_path(&lib.key)).unwrap().permissions().mode() & 0o777;
            assert_eq!(object_mode, 0o444);
        }
        assert!(temp_leftovers(&target).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn restock_verified_placement_refuses_a_zero_filled_object() {
        use std::os::unix::fs::PermissionsExt;
        let (_root, depot) = scratch_depot("restock-zeroed");
        let target = scratch_dir("restock-zeroed-target");
        let out = stored(&depot, b"object bytes", "f0.o", false);
        // What a crash can leave of an unflushed write: the right size, zero bytes.
        let bare = depot.bare_path(&out.key);
        std::fs::set_permissions(&bare, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::write(&bare, vec![0u8; out.size as usize]).unwrap();
        std::fs::set_permissions(&bare, std::fs::Permissions::from_mode(0o444)).unwrap();
        let err = depot.ready_placement_verified(&out, &target.join("f0.o")).err().expect("a damaged object is never placed");
        assert!(matches!(err, DepotError::Integrity { .. }), "{err:?}");
        assert!(!target.join("f0.o").exists());
        assert!(!bare.exists(), "the damaged object is quarantined, so the next compile stores it again");
        assert!(temp_leftovers(&target).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn restock_replaces_symlink_at_dest_without_following() {
        let (_root, depot) = scratch_depot("restock-link");
        let target = scratch_dir("restock-link-target");
        let victim = target.join("victim");
        std::fs::write(&victim, b"untouched").unwrap();
        std::os::unix::fs::symlink(&victim, target.join("out")).unwrap();
        let out = stored(&depot, b"restored", "out", false);
        depot.ready_placement(&out, &target.join("out")).unwrap().publish(false).unwrap();
        assert!(!std::fs::symlink_metadata(target.join("out")).unwrap().file_type().is_symlink());
        assert_eq!(std::fs::read(target.join("out")).unwrap(), b"restored");
        assert_eq!(std::fs::read(&victim).unwrap(), b"untouched");
    }

    #[test]
    fn restock_dropped_stage_leaves_no_temp_file() {
        let (_root, depot) = scratch_depot("restock-drop");
        let target = scratch_dir("restock-drop-target");
        let out = stored(&depot, b"abandon me", "x", false);
        let pending = depot.ready_placement(&out, &target.join("sub/x")).unwrap();
        assert_eq!(pending.dest(), target.join("sub/x"));
        assert_eq!(temp_leftovers(&target.join("sub")).len(), 1);
        drop(pending);
        assert!(temp_leftovers(&target.join("sub")).is_empty());
        assert!(!target.join("sub/x").exists());
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn restock_identity_change_is_integrity_error() {
        let (_root, depot) = scratch_depot("restock-ident");
        let target = scratch_dir("restock-ident-target");
        let out = stored(&depot, b"original", "x", false);
        let pending = depot.ready_placement(&out, &target.join("x")).unwrap();
        let temp = pending.temp.clone().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        std::fs::write(&temp, b"tampered").unwrap();
        let err = pending.publish(false).unwrap_err();
        assert!(matches!(err, DepotError::Integrity { fault: IntegrityFault::ChangedUnderneath, .. }), "{err:?}");
        assert!(!target.join("x").exists());
        assert!(temp_leftovers(&target).is_empty());
    }

    #[test]
    fn restock_missing_object_is_absent() {
        let (_root, depot) = scratch_depot("restock-missing");
        let target = scratch_dir("restock-missing-target");
        let out = UnitOutput { rel_path: "x".into(), key: hash_of_bytes(b"never stored"), size: 12, executable: false };
        assert!(matches!(depot.ready_placement(&out, &target.join("x")), Err(DepotError::Absent)));
        assert!(temp_leftovers(&target).is_empty());
    }

    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    #[test]
    fn restock_hard_linked_dylib_preserves_sibling_mtime() {
        use std::time::{Duration, SystemTime};
        use crate::fsguard::{same_file_identity, set_mtime_unfollowed};

        let _env = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, None);
        let (_root, depot) = scratch_depot("restock-hardlink-mtime");
        let wt1 = scratch_dir("restock-hardlink-wt1");
        let wt2 = scratch_dir("restock-hardlink-wt2");

        let payload = b"proc-macro dylib bytes";
        let rec = depot.put_bytes_digest(payload, true).unwrap();
        let bare = depot.bare_path(&rec.key);
        let old = SystemTime::now() - Duration::from_secs(3600);
        set_mtime_unfollowed(&bare, old).unwrap();
        let bare_before = InodeStamp::at(&bare).unwrap();

        let out = UnitOutput {
            rel_path: "deps/librustversion-abc.dylib".into(),
            key: rec.key,
            size: rec.size,
            executable: true,
        };

        let placed1 = depot
            .ready_placement(&out, &wt1.join(&out.rel_path))
            .unwrap()
            .publish(true)
            .unwrap();
        assert_eq!(placed1.method, Duplication::HardLinked);
        assert!(same_file_identity(&placed1.path, &bare));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&placed1.path).unwrap().permissions().mode() & 0o777, 0o555);
        }
        let wt1_before = InodeStamp::at(&placed1.path).unwrap();
        assert_eq!(wt1_before.mtime_ns, bare_before.mtime_ns, "hard-linked restore must not bump bare mtime");

        std::thread::sleep(Duration::from_millis(20));

        let placed2 = depot
            .ready_placement(&out, &wt2.join(&out.rel_path))
            .unwrap()
            .publish(true)
            .unwrap();
        assert_eq!(placed2.method, Duplication::HardLinked);
        assert!(same_file_identity(&placed2.path, &placed1.path));
        let wt1_after = InodeStamp::at(&placed1.path).unwrap();
        assert_eq!(wt1_after.mtime_ns, wt1_before.mtime_ns, "restoring to wt2 must not mutate wt1 mtime");
    }

    #[cfg(unix)]
    #[test]
    fn restock_non_cow_hardlinks_readonly_rlib_as_0444_and_copies_executables() {
        use std::os::unix::fs::PermissionsExt;
        use crate::fsguard::same_file_identity;

        let mut env = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, None);
        env.put(crate::cow::ENV_STORE_HARDLINK, None);
        let (_root, depot) = scratch_depot("restock-ext4-ro-hl");
        let wt1 = scratch_dir("restock-ext4-wt1");
        let wt2 = scratch_dir("restock-ext4-wt2");

        let rlib_bytes = b"compiled rlib payload";
        let rec = depot.put_bytes_digest(rlib_bytes, false).unwrap();
        let bare = depot.bare_path(&rec.key);

        // Simulate same-device non-CoW (`ext4`) by memoizing `CloneCapability::Unsupported`.
        let pair1 = depot.restore_pair(&wt1.join("deps/libdemo-1.rlib")).unwrap();
        depot.inner.clone_memo.remember(pair1, CloneCapability::Unsupported);
        let pair2 = depot.restore_pair(&wt2.join("deps/libdemo-1.rlib")).unwrap();
        depot.inner.clone_memo.remember(pair2, CloneCapability::Unsupported);

        let rlib_out = UnitOutput {
            rel_path: "deps/libdemo-1.rlib".into(),
            key: rec.key,
            size: rec.size,
            executable: false,
        };
        let p1 = depot.ready_placement(&rlib_out, &wt1.join(&rlib_out.rel_path)).unwrap().publish(true).unwrap();
        let p2 = depot.ready_placement(&rlib_out, &wt2.join(&rlib_out.rel_path)).unwrap().publish(true).unwrap();
        assert_eq!(p1.method, Duplication::HardLinked);
        assert_eq!(p2.method, Duplication::HardLinked);
        assert!(same_file_identity(&p1.path, &bare));
        assert!(same_file_identity(&p2.path, &bare));
        assert_eq!(std::fs::metadata(&p1.path).unwrap().permissions().mode() & 0o777, 0o444);

        // Regular executables must NOT be hard-linked on non-CoW so hotedit/splice remain safe.
        let exe_bytes = b"elf binary bytes";
        let exe_rec = depot.put_bytes_digest(exe_bytes, true).unwrap();
        let exe_out = UnitOutput {
            rel_path: "demo".into(),
            key: exe_rec.key,
            size: exe_rec.size,
            executable: true,
        };
        let p_exe = depot.ready_placement(&exe_out, &wt1.join("demo")).unwrap().publish(true).unwrap();
        assert_eq!(p_exe.method, Duplication::Copied);
        assert!(!same_file_identity(&p_exe.path, &depot.bare_path(&exe_rec.key)));
        assert_eq!(std::fs::metadata(&p_exe.path).unwrap().permissions().mode() & 0o777, 0o755);
    }

    #[cfg(unix)]
    #[test]
    fn hoard_non_cow_hardlinks_readonly_deps_bare_as_0444_and_respects_opt_out() {
        use std::os::unix::fs::PermissionsExt;
        use crate::fsguard::same_file_identity;
        use crate::hoard::ObjectForm;

        let mut env = crate::testkit::EnvGuard::set(crate::cow::ENV_STORE_NO_CLONE, None);
        env.put(crate::cow::ENV_STORE_HARDLINK, None);
        let (_root, depot) = scratch_depot("hoard-ext4-ro-hl");
        let work = scratch_dir("hoard-ext4-work");

        // > 8 KiB compressible payloads so LZ4 packing would trigger unless hard-linking wins.
        let rlib = work.join("libdemo-1.rlib");
        let rmeta = work.join("libdemo-1.rmeta");
        let exe = work.join("demo");
        std::fs::write(&rlib, vec![b'A'; 16 * 1024]).unwrap();
        std::fs::write(&rmeta, vec![b'B'; 16 * 1024]).unwrap();
        std::fs::write(&exe, vec![b'C'; 16 * 1024]).unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();

        let pair = depot.restore_pair(&rlib).unwrap();
        depot.inner.clone_memo.remember(pair, CloneCapability::Unsupported);

        // 1. Single-pass `put_file_digest` stores `.rlib` bare via 0o444 hard-link instead of LZ4-packing.
        let rec_rlib = depot.put_file_digest(&rlib).unwrap();
        assert_eq!(rec_rlib.form, ObjectForm::Bare);
        assert_eq!(rec_rlib.method, Duplication::HardLinked);
        assert!(same_file_identity(&rlib, &depot.bare_path(&rec_rlib.key)));
        assert_eq!(std::fs::metadata(&rlib).unwrap().permissions().mode() & 0o777, 0o444);

        // 2. Explicit-hash `put_file` stores `.rmeta` bare via 0o444 hard-link.
        let rmeta_key = hash_of_bytes(&vec![b'B'; 16 * 1024]);
        let rec_rmeta = depot.put_file(&rmeta, &rmeta_key).unwrap();
        assert_eq!(rec_rmeta.form, ObjectForm::Bare);
        assert_eq!(rec_rmeta.method, Duplication::HardLinked);
        assert!(same_file_identity(&rmeta, &depot.bare_path(&rec_rmeta.key)));
        assert_eq!(std::fs::metadata(&rmeta).unwrap().permissions().mode() & 0o777, 0o444);

        // 3. Regular executables stay unshared (packed or copied, never hard-linked).
        let rec_exe = depot.put_file_digest(&exe).unwrap();
        assert_ne!(rec_exe.method, Duplication::HardLinked);
        assert!(!same_file_identity(&exe, &depot.bare_path(&rec_exe.key)));

        // 4. `WHIZZLER_STORE_HARDLINK=0` opts out and lets compressible `.rlib` pack into `squeezed/`.
        env.put(crate::cow::ENV_STORE_HARDLINK, Some("0"));
        let rlib2 = work.join("libdemo-2.rlib");
        std::fs::write(&rlib2, vec![b'D'; 16 * 1024]).unwrap();
        let rec_rlib2 = depot.put_file_digest(&rlib2).unwrap();
        assert_eq!(rec_rlib2.form, ObjectForm::Squeezed);
        assert_eq!(rec_rlib2.method, Duplication::Copied);
        assert!(!same_file_identity(&rlib2, &depot.bare_path(&rec_rlib2.key)));
    }
}
