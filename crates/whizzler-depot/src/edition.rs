//! The edition marker (D3.2): name, content, validity check and racing-safe
//! initialisation of a depot root (§12.27).

use std::io::{self, Read, Write};
use std::path::Path;

use crate::fault::{DepotError, DepotResult, DANGLING_ROOT_OP};
use crate::fsguard::{mint_owner_dirs, mint_owner_file, next_seq, open_regular_unfollowed};

pub const EDITION: u32 = 1;
pub const EDITION_MARKER: &str = ".depot-edition";
pub const EDITION_AREA: &str = "ed1";
pub const EDITION_TEXT: &str = "whizzler depot edition 1\n";

/// Larger markers are invalid without reading them.
const MARKER_LIMIT_BYTES: u64 = 256;
/// The only area that may exist before the marker (the pipeline's cache, D3.2).
const MONO_LEAF: &str = "mono";
/// Root-level writability probes (D3.10) are ignored by the emptiness check.
const ROOT_PROBE_PREFIX: &str = ".wz~probe";

/// What a candidate depot root looks like.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RootState {
    Ready,
    Missing,
    Empty,
    Foreign { why: String },
}

/// Read-only inspection: never creates anything.
pub fn inspect_root(root: &Path) -> RootState {
    let meta = match std::fs::metadata(root) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return RootState::Missing,
        Err(e) => return RootState::Foreign { why: format!("it cannot be read: {e}") },
    };
    if !meta.is_dir() {
        return RootState::Foreign { why: "it is not a directory".to_string() };
    }
    match probe_edition_file(&root.join(EDITION_MARKER)) {
        MarkerState::Valid => return RootState::Ready,
        MarkerState::Invalid(why) => return RootState::Foreign { why },
        MarkerState::Missing => {}
    }
    match holds_only_tolerated(root) {
        // A racing claimer may have published the marker while we listed.
        Ok(true) => match probe_edition_file(&root.join(EDITION_MARKER)) {
            MarkerState::Valid => RootState::Ready,
            MarkerState::Invalid(why) => RootState::Foreign { why },
            MarkerState::Missing => RootState::Empty,
        },
        Ok(false) => RootState::Foreign { why: format!("it has files but no {EDITION_MARKER} marker") },
        Err(e) => RootState::Foreign { why: format!("it cannot be listed: {e}") },
    }
}

enum MarkerState {
    Valid,
    Missing,
    Invalid(String),
}

fn probe_edition_file(path: &Path) -> MarkerState {
    let (file, meta) = match open_regular_unfollowed(path) {
        Ok(pair) => pair,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return MarkerState::Missing,
        Err(_) => return MarkerState::Invalid(format!("its {EDITION_MARKER} marker is not a regular file")),
    };
    if meta.len() > MARKER_LIMIT_BYTES {
        return MarkerState::Invalid(format!("its {EDITION_MARKER} marker is not valid"));
    }
    let mut bytes = Vec::new();
    if file.take(MARKER_LIMIT_BYTES + 1).read_to_end(&mut bytes).is_err() || bytes != EDITION_TEXT.as_bytes() {
        return MarkerState::Invalid(format!("its {EDITION_MARKER} marker is not valid"));
    }
    MarkerState::Valid
}

/// True when the root holds nothing but marker temp files, root probes, and an
/// `ed1/` that holds nothing or only `mono/`.
fn holds_only_tolerated(root: &Path) -> io::Result<bool> {
    let marker_temp = format!("{EDITION_MARKER}~");
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == EDITION_MARKER || name.starts_with(&marker_temp) || name.starts_with(ROOT_PROBE_PREFIX) {
            continue;
        }
        if name == EDITION_AREA && entry.file_type()?.is_dir() {
            for inner in std::fs::read_dir(entry.path())? {
                let inner = inner?;
                if inner.file_name() != MONO_LEAF || !inner.file_type()?.is_dir() {
                    return Ok(false);
                }
            }
            continue;
        }
        return Ok(false);
    }
    Ok(true)
}

/// Create root (0700) if missing and write the marker if missing/empty; racing callers all succeed.
/// Returns Err(NotADepot) for a Foreign root.
pub fn claim_root_dir(root: &Path) -> DepotResult<()> {
    match inspect_root(root) {
        RootState::Ready => return Ok(()),
        RootState::Foreign { why } => return Err(DepotError::NotADepot { root: root.to_path_buf(), why }),
        RootState::Missing => {
            // A symlink whose target does not exist: create nothing behind it.
            if let Ok(meta) = std::fs::symlink_metadata(root)
                && meta.file_type().is_symlink()
            {
                let target = std::fs::read_link(root).unwrap_or_default();
                let why = format!("it points to {}, which does not exist", target.display());
                return Err(DepotError::io(DANGLING_ROOT_OP, root, io::Error::new(io::ErrorKind::NotFound, why)));
            }
            mint_owner_dirs(root).map_err(|e| DepotError::io("create the depot root", root, e))?;
        }
        RootState::Empty => {}
    }
    let temp = root.join(format!("{EDITION_MARKER}~{}.{}", std::process::id(), next_seq()));
    let written = (|| {
        let mut file = mint_owner_file(&temp)?;
        file.write_all(EDITION_TEXT.as_bytes())?;
        drop(file);
        // Atomic write+rename without `F_FULLFSYNC` (`sync_all` costs ~4 ms on macOS):
        // preserves 0600 + `O_NOFOLLOW`, and `inspect_root` validates exact 25-byte
        // `EDITION_TEXT` and safely re-claims if the marker is missing.
        std::fs::rename(&temp, root.join(EDITION_MARKER))
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&temp);
        // A racer may have finished first; accept its marker.
        if inspect_root(root) == RootState::Ready {
            return Ok(());
        }
        return Err(DepotError::io("write the edition marker", &root.join(EDITION_MARKER), e));
    }
    match inspect_root(root) {
        RootState::Ready => Ok(()),
        RootState::Foreign { why } => Err(DepotError::NotADepot { root: root.to_path_buf(), why }),
        RootState::Missing | RootState::Empty => Err(DepotError::NotADepot {
            root: root.to_path_buf(),
            why: format!("its {EDITION_MARKER} marker vanished"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    #[test]
    fn edition_missing_root_initialises() {
        let root = scratch_dir("edition-missing").join("a/b/depot");
        assert_eq!(inspect_root(&root), RootState::Missing);
        claim_root_dir(&root).unwrap();
        assert_eq!(inspect_root(&root), RootState::Ready);
        assert_eq!(std::fs::read(root.join(EDITION_MARKER)).unwrap(), EDITION_TEXT.as_bytes());
        assert_eq!(EDITION_TEXT.len(), 25);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&root).unwrap().permissions().mode() & 0o777, 0o700);
            assert_eq!(
                std::fs::symlink_metadata(root.join(EDITION_MARKER)).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        // Re-claiming an already-ready root is a no-op and leaves no temp siblings.
        claim_root_dir(&root).unwrap();
        let names: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, vec![std::ffi::OsString::from(EDITION_MARKER)]);
    }

    #[test]
    fn edition_empty_and_mono_only_roots_initialise() {
        let empty = scratch_dir("edition-empty");
        std::fs::write(empty.join(".wz~probe.1.2"), b"").unwrap();
        std::fs::write(empty.join(".depot-edition~9.9"), b"junk").unwrap();
        assert_eq!(inspect_root(&empty), RootState::Empty);
        claim_root_dir(&empty).unwrap();
        assert_eq!(inspect_root(&empty), RootState::Ready);

        let mono = scratch_dir("edition-mono");
        std::fs::create_dir_all(mono.join("ed1/mono/xx")).unwrap();
        std::fs::write(mono.join("ed1/mono/xx/file"), b"generic").unwrap();
        assert_eq!(inspect_root(&mono), RootState::Empty);
        claim_root_dir(&mono).unwrap();
        assert_eq!(inspect_root(&mono), RootState::Ready);
    }

    #[test]
    fn edition_foreign_root_rejected() {
        let root = scratch_dir("edition-foreign");
        std::fs::write(root.join("Cargo.toml"), b"[package]").unwrap();
        assert!(matches!(inspect_root(&root), RootState::Foreign { .. }));
        assert!(matches!(claim_root_dir(&root), Err(DepotError::NotADepot { .. })));
        assert!(!root.join(EDITION_MARKER).exists(), "a foreign root is never written");

        let other_area = scratch_dir("edition-foreign-area");
        std::fs::create_dir_all(other_area.join("ed1/bare")).unwrap();
        assert!(matches!(inspect_root(&other_area), RootState::Foreign { .. }));

        let file_root = scratch_dir("edition-file").join("plain");
        std::fs::write(&file_root, b"x").unwrap();
        assert!(matches!(inspect_root(&file_root), RootState::Foreign { .. }));
    }

    #[test]
    fn edition_wrong_marker_bytes_invalid() {
        for bytes in [&b"whizzler depot edition 2\n"[..], b"whizzler depot edition 1", b"", b"whizzler depot edition 1\n\n"] {
            let root = scratch_dir("edition-wrong");
            std::fs::write(root.join(EDITION_MARKER), bytes).unwrap();
            assert!(matches!(inspect_root(&root), RootState::Foreign { .. }), "{bytes:?}");
        }
        let big = scratch_dir("edition-big");
        std::fs::write(big.join(EDITION_MARKER), vec![b'x'; 300]).unwrap();
        assert!(matches!(inspect_root(&big), RootState::Foreign { .. }));
        #[cfg(unix)]
        {
            let linked = scratch_dir("edition-link");
            let real = linked.join("real-marker");
            std::fs::write(&real, EDITION_TEXT).unwrap();
            std::os::unix::fs::symlink(&real, linked.join(EDITION_MARKER)).unwrap();
            assert!(matches!(inspect_root(&linked), RootState::Foreign { .. }));
        }
    }

    #[test]
    fn edition_racing_claims_all_succeed_with_one_marker() {
        let root = scratch_dir("edition-race").join("depot");
        let handles: Vec<_> = (0..16)
            .map(|_| {
                let root = root.clone();
                std::thread::spawn(move || claim_root_dir(&root))
            })
            .collect();
        for handle in handles {
            handle.join().unwrap().unwrap();
        }
        assert_eq!(inspect_root(&root), RootState::Ready);
        let names: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, vec![std::ffi::OsString::from(EDITION_MARKER)], "no temp files left behind");
    }

    /// Regression: a root that is a symlink to a missing target is never created
    /// through; claiming says so, and maintenance sees no depot.
    #[cfg(unix)]
    #[test]
    fn edition_dangling_root_symlink_creates_nothing() {
        use crate::upkeep::{AuditMode, Survey, TrimPlan};
        let dir = scratch_dir("edition-dangling");
        let target = dir.join("gone/depot");
        let link = dir.join("depot");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(inspect_root(&link), RootState::Missing);
        let err = claim_root_dir(&link).unwrap_err();
        assert!(err.is_dangling_root(), "{err}");
        assert!(err.to_string().contains("which does not exist"), "{err}");
        assert!(!dir.join("gone").exists(), "nothing is created behind the link");
        let depot = crate::Depot::at(&link);
        assert!(matches!(depot.tally(std::time::Duration::from_secs(1)), Ok(Survey::NoDepot)));
        let plan = TrimPlan { unused_for: None, shrink_to: None, everything: true, grace: std::time::Duration::ZERO };
        assert!(matches!(depot.trim(&plan), Ok(Survey::NoDepot)));
        assert!(matches!(depot.audit(AuditMode::Quarantine), Ok(Survey::NoDepot)));
        let mut env = crate::testkit::EnvGuard::set(crate::whereabouts::ENV_STORE, Some(link.to_str().unwrap()));
        env.put(crate::whereabouts::ENV_HOME, Some(dir.join("home").to_str().unwrap()));
        let (choice, err) = crate::whereabouts::claim_root(&dir).err().expect("claim fails");
        assert_eq!(choice.path, link);
        assert!(err.is_dangling_root());
        assert!(!dir.join("gone").exists());
        assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    }
}
