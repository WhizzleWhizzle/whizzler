//! Per-artifact ID records (`<artifact>.wzid`, D5): content SHA, unit ID, completeness
//! and a stat stamp, so later `--extern` hashing can skip re-reading big rlibs.

use std::fs::Metadata;
use std::path::{Path, PathBuf};

use whizzler_depot::HexKey;

const WZID_HEAD: &str = "wzid 1";
const WZID_HEAD_V2: &str = "wzid 2";
const WZID_HEAD_V3: &str = "wzid 3";
const IFACE_HEAD: &str = "wz-iface 1";
/// Suffix of the compiler-emitted interface-digest sidecar (`<artifact>.wz-iface`).
pub const IFACE_SIDECAR_SUFFIX: &str = ".wz-iface";

/// The stat identity an ID record is valid for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mod_ns: i128,
    chg_ns: i128,
}

#[cfg(windows)]
fn ntfs_stamp_followed(path: &Path) -> std::io::Result<whizzler_depot::InodeStamp> {
    let stamp = whizzler_depot::InodeStamp::at(path)?;
    if stamp.len == 0 && std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        let real = std::fs::canonicalize(path)?;
        return whizzler_depot::InodeStamp::at(&real);
    }
    Ok(stamp)
}

impl FileStamp {
    pub fn of(meta: &Metadata) -> FileStamp {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            FileStamp {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mod_ns: i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
                chg_ns: i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
            }
        }
        #[cfg(not(unix))]
        {
            fn since_epoch_ns(when: std::io::Result<std::time::SystemTime>) -> i128 {
                match when.map(|t| t.duration_since(std::time::UNIX_EPOCH)) {
                    Ok(Ok(span)) => span.as_nanos() as i128,
                    _ => 0,
                }
            }
            let mod_ns = since_epoch_ns(meta.modified());
            FileStamp { len: meta.len(), mod_ns, chg_ns: mod_ns, dev: 0, ino: 0 }
        }
    }

    /// Reads the stat identity at `path` (following symlinks), populating NTFS
    /// `(dev, ino, ChangeTime)` via `whizzler_depot::InodeStamp::at` on Windows.
    pub fn at(path: &Path) -> std::io::Result<FileStamp> {
        #[cfg(windows)]
        {
            match ntfs_stamp_followed(path) {
                Ok(s) => Ok(FileStamp { dev: s.dev, ino: s.ino, len: s.len, mod_ns: s.mtime_ns, chg_ns: s.ctime_ns }),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(e),
                Err(_) => std::fs::metadata(path).map(|m| FileStamp::of(&m)),
            }
        }
        #[cfg(not(windows))]
        {
            std::fs::metadata(path).map(|m| FileStamp::of(&m))
        }
    }

    /// Like [`FileStamp::at`], reusing an already-fetched `meta` on Unix and falling
    /// back to `meta` on Windows if the NTFS handle query fails.
    pub fn of_path(path: &Path, meta: &Metadata) -> FileStamp {
        #[cfg(windows)]
        {
            if let Ok(s) = ntfs_stamp_followed(path) {
                return FileStamp { dev: s.dev, ino: s.ino, len: s.len, mod_ns: s.mtime_ns, chg_ns: s.ctime_ns };
            }
            FileStamp::of(meta)
        }
        #[cfg(not(windows))]
        {
            let _ = path;
            FileStamp::of(meta)
        }
    }

    fn render(&self) -> String {
        format!("{} {} {} {} {}", self.dev, self.ino, self.len, self.mod_ns, self.chg_ns)
    }

    fn parse(text: &str) -> Option<FileStamp> {
        let mut f = text.split(' ');
        let stamp = FileStamp {
            dev: f.next()?.parse().ok()?,
            ino: f.next()?.parse().ok()?,
            len: f.next()?.parse().ok()?,
            mod_ns: f.next()?.parse().ok()?,
            chg_ns: f.next()?.parse().ok()?,
        };
        f.next().is_none().then_some(stamp)
    }
}

/// Deferred transitive link-unit recipe recorded when a pipelined `--extern` `.rmeta`
/// had not finished compiling yet; resolved lazily once upstream `.rmeta.wzid`s complete.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingLinkUnit {
    pub base: HexKey,
    pub probe_rmeta_iface: bool,
    pub deps: Vec<(String, String, PathBuf)>,
}

/// What an ID record says about one artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WzidStamp {
    pub sha: HexKey,
    pub unit: Option<HexKey>,
    pub complete: bool,
    /// Interface-only BLAKE3 digest for dev early-cutoff `.rmeta` artifacts (valid only with matching `FileStamp`).
    pub iface: Option<HexKey>,
    /// Deferred link-unit recipe when an upstream pipelined `.rmeta` was still provisional.
    pub pending: Option<PendingLinkUnit>,
}

pub fn wzid_path(artifact: &Path) -> PathBuf {
    let mut name = artifact.as_os_str().to_os_string();
    name.push(".wzid");
    PathBuf::from(name)
}

pub fn iface_sidecar_path(artifact: &Path) -> PathBuf {
    let mut name = artifact.as_os_str().to_os_string();
    name.push(IFACE_SIDECAR_SUFFIX);
    PathBuf::from(name)
}

pub fn is_iface_sidecar(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(IFACE_SIDECAR_SUFFIX))
}

/// Reads `<artifact>.wz-iface` written by `wz-mir`'s dev early-cutoff `crate_hash` provider.
pub fn read_iface_sidecar(artifact: &Path) -> Option<HexKey> {
    let text = std::fs::read_to_string(iface_sidecar_path(artifact)).ok()?;
    let mut lines = text.lines();
    if lines.next()? != IFACE_HEAD {
        return None;
    }
    let iface = HexKey::parse(lines.next()?.strip_prefix("iface ")?)?;
    let svh = lines.next()?.strip_prefix("svh ")?;
    if lines.next().is_some()
        || svh.len() != 32
        || !svh.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }
    Some(iface)
}

/// Writes the record for `artifact` (temp sibling + rename); errors are ignored.
pub fn write_wzid(artifact: &Path, sha: &HexKey, unit: Option<&HexKey>, complete: bool) {
    write_wzid_with_iface(artifact, sha, unit, complete, None);
}

/// Writes the record for `artifact`, encoding an optional dev early-cutoff `iface` digest (`wzid 2`).
pub fn write_wzid_with_iface(artifact: &Path, sha: &HexKey, unit: Option<&HexKey>, complete: bool, iface: Option<&HexKey>) {
    write_wzid_with_pending(artifact, sha, unit, complete, iface, None);
}

fn can_encode_pending_line(s: &str) -> bool {
    !s.is_empty() && !s.bytes().any(|b| matches!(b, b'\t' | b'\r' | b'\n' | b'\0'))
}

/// Writes the record for `artifact`, optionally encoding a deferred link-unit recipe (`wzid 3`)
/// when Cargo pipelining let this library finish before an upstream `.rmeta` unit completed.
pub fn write_wzid_with_pending(
    artifact: &Path,
    sha: &HexKey,
    unit: Option<&HexKey>,
    complete: bool,
    iface: Option<&HexKey>,
    pending: Option<&PendingLinkUnit>,
) {
    let Ok(stamp) = FileStamp::at(artifact) else { return };
    let unit_text = unit.map_or_else(|| "-".to_string(), |u| u.as_str().to_string());
    let complete_bit = u8::from(complete && unit.is_some());
    let pending = pending.filter(|p| {
        !complete
            && !p.deps.is_empty()
            && p.deps.iter().all(|(name, leaf, path)| {
                can_encode_pending_line(name)
                    && can_encode_pending_line(leaf)
                    && path.to_str().is_some_and(can_encode_pending_line)
            })
    });
    let text = if let Some(pending) = pending {
        let iface_text = iface.map_or_else(|| "-".to_string(), |i| i.as_str().to_string());
        let mut out = format!(
            "{WZID_HEAD_V3}\nsha {sha}\nunit {unit_text}\ncomplete 0\niface {iface_text}\npending-base {} {}\n",
            pending.base,
            u8::from(pending.probe_rmeta_iface),
        );
        for (name, leaf, path) in &pending.deps {
            if let Some(p) = path.to_str() {
                out.push_str("pending-dep ");
                out.push_str(name);
                out.push('\t');
                out.push_str(leaf);
                out.push('\t');
                out.push_str(p);
                out.push('\n');
            }
        }
        out.push_str("stamp ");
        out.push_str(&stamp.render());
        out.push('\n');
        out
    } else {
        match iface {
            Some(iface) => format!(
                "{WZID_HEAD_V2}\nsha {sha}\nunit {unit_text}\ncomplete {complete_bit}\niface {iface}\nstamp {}\n",
                stamp.render()
            ),
            None => format!(
                "{WZID_HEAD}\nsha {sha}\nunit {unit_text}\ncomplete {complete_bit}\nstamp {}\n",
                stamp.render()
            ),
        }
    };
    let _ = whizzler_depot::swap_in_owner_note(&wzid_path(artifact), text.as_bytes());
}

/// Reads the record (`wzid 1`, `wzid 2`, or `wzid 3`) when it still describes the artifact on disk.
pub fn read_wzid(artifact: &Path) -> Option<WzidStamp> {
    let now = FileStamp::at(artifact).ok()?;
    let text = std::fs::read_to_string(wzid_path(artifact)).ok()?;
    let mut lines = text.lines();
    let head = lines.next()?;
    let version = match head {
        WZID_HEAD => 1u8,
        WZID_HEAD_V2 => 2u8,
        WZID_HEAD_V3 => 3u8,
        _ => return None,
    };
    let sha = HexKey::parse(lines.next()?.strip_prefix("sha ")?)?;
    let unit_text = lines.next()?.strip_prefix("unit ")?;
    let unit = if unit_text == "-" { None } else { Some(HexKey::parse(unit_text)?) };
    let complete = lines.next()?.strip_prefix("complete ")? == "1";
    let iface = if version >= 2 {
        let iface_text = lines.next()?.strip_prefix("iface ")?;
        if iface_text == "-" { None } else { Some(HexKey::parse(iface_text)?) }
    } else {
        None
    };
    let mut pending = None;
    let stamp_line = if version >= 3 {
        let base_line = lines.next()?.strip_prefix("pending-base ")?;
        let (base_hex, probe_bit) = base_line.split_once(' ')?;
        let base = HexKey::parse(base_hex)?;
        let probe_rmeta_iface = match probe_bit {
            "0" => false,
            "1" => true,
            _ => return None,
        };
        let mut deps = Vec::new();
        let mut next = lines.next()?;
        while let Some(rest) = next.strip_prefix("pending-dep ") {
            let mut parts = rest.split('\t');
            let name = parts.next()?.to_string();
            let leaf = parts.next()?.to_string();
            let path = PathBuf::from(parts.next()?);
            if parts.next().is_some() || name.is_empty() || leaf.is_empty() || path.as_os_str().is_empty() {
                return None;
            }
            deps.push((name, leaf, path));
            next = lines.next()?;
        }
        if !deps.is_empty() {
            pending = Some(PendingLinkUnit { base, probe_rmeta_iface, deps });
        }
        next
    } else {
        lines.next()?
    };
    let stamp = FileStamp::parse(stamp_line.strip_prefix("stamp ")?)?;
    if lines.next().is_some() {
        return None;
    }
    (stamp == now).then_some(WzidStamp {
        sha,
        unit,
        complete: complete && unit.is_some(),
        iface,
        pending,
    })
}

/// The identity of a dependency artifact: its record when valid, else its memoized raw SHA.
pub fn artifact_identity(artifact: &Path) -> Option<WzidStamp> {
    if let Some(id) = read_wzid(artifact) {
        return Some(id);
    }
    let (sha, _) = crate::rustcwrap::depot_route::digest_file_memoized(artifact).ok()?;
    Some(WzidStamp { sha, unit: None, complete: false, iface: None, pending: None })
}

#[cfg(test)]
mod tests {
    use super::*;
    use whizzler_depot::digest_file;

    /// Removes its directory when the test ends, pass or fail.
    struct Sandbox(PathBuf);

    impl Drop for Sandbox {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn wzid_round_trips_and_goes_stale_when_the_artifact_changes() {
        let sandbox = Sandbox(std::env::temp_dir().join(format!("wz-wzid-{}", std::process::id())));
        std::fs::create_dir_all(&sandbox.0).unwrap();
        let rlib = sandbox.0.join("libx-1.rlib");
        let put = |bytes: &[u8]| -> HexKey {
            std::fs::write(&rlib, bytes).unwrap();
            digest_file(&rlib).unwrap().0
        };
        let unit = whizzler_depot::hash_of_bytes(b"unit");
        let first = put(b"one");
        write_wzid(&rlib, &first, Some(&unit), true);
        assert_eq!(read_wzid(&rlib), Some(WzidStamp { sha: first, unit: Some(unit), complete: true, iface: None, pending: None }));

        std::thread::sleep(std::time::Duration::from_millis(20));
        let second = put(b"two!");
        assert_eq!(read_wzid(&rlib), None, "a changed artifact invalidates the record");
        let raw = artifact_identity(&rlib).unwrap();
        assert_eq!((raw.sha, raw.unit, raw.complete, raw.iface), (second, None, false, None));
        write_wzid(&rlib, &raw.sha, None, true);
        assert!(!read_wzid(&rlib).unwrap().complete, "no unit ID means incomplete");
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn wzid_populates_inode_stamp_and_invalidates_on_same_size_mtime_overwrite() {
        let sandbox = Sandbox(std::env::temp_dir().join(format!("wz-wzid-ntfs-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&sandbox.0);
        std::fs::create_dir_all(&sandbox.0).unwrap();
        let rlib = sandbox.0.join("liby-1.rlib");
        std::fs::write(&rlib, b"aaaa1111").unwrap();
        let orig_mtime = std::fs::metadata(&rlib).unwrap().modified().unwrap();

        let stamp = FileStamp::at(&rlib).unwrap();
        assert_ne!(stamp.dev, 0, "dev must be populated: {stamp:?}");
        assert_ne!(stamp.ino, 0, "ino must be populated: {stamp:?}");
        assert!(stamp.chg_ns > 0, "chg_ns must be populated: {stamp:?}");

        let first = digest_file(&rlib).unwrap().0;
        let unit = whizzler_depot::hash_of_bytes(b"unit-ntfs");
        write_wzid(&rlib, &first, Some(&unit), true);
        assert_eq!(read_wzid(&rlib), Some(WzidStamp { sha: first, unit: Some(unit), complete: true, iface: None, pending: None }));

        // Overwrite in place with equal byte length and spoof mtime back: chg_ns / ChangeTime changes.
        std::thread::sleep(std::time::Duration::from_millis(35));
        std::fs::write(&rlib, b"bbbb2222").unwrap();
        std::fs::File::options().write(true).open(&rlib).unwrap().set_modified(orig_mtime).unwrap();
        let after = FileStamp::at(&rlib).unwrap();
        assert_eq!(after.len, stamp.len);
        assert_eq!(after.mod_ns, stamp.mod_ns);
        assert!(after.chg_ns > stamp.chg_ns, "chg_ns must advance on same-size/same-mtime overwrite");
        assert_eq!(read_wzid(&rlib), None, "same-size/same-mtime overwrite must invalidate wzid");
    }

    #[test]
    fn wzid_v2_iface_round_trips_and_invalidates_on_overwrite() {
        let sandbox = Sandbox(std::env::temp_dir().join(format!("wz-wzid-iface-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&sandbox.0);
        std::fs::create_dir_all(&sandbox.0).unwrap();
        let rmeta = sandbox.0.join("liba-1.rmeta");
        std::fs::write(&rmeta, b"meta1111").unwrap();
        let sha = digest_file(&rmeta).unwrap().0;
        let unit = whizzler_depot::hash_of_bytes(b"unit-v2");
        let iface = whizzler_depot::hash_of_bytes(b"iface-v2");
        write_wzid_with_iface(&rmeta, &sha, Some(&unit), true, Some(&iface));
        assert_eq!(
            read_wzid(&rmeta),
            Some(WzidStamp { sha, unit: Some(unit), complete: true, iface: Some(iface), pending: None })
        );
        std::thread::sleep(std::time::Duration::from_millis(25));
        std::fs::write(&rmeta, b"meta2222").unwrap();
        assert_eq!(read_wzid(&rmeta), None, "overwriting artifact must invalidate wzid v2");
    }

    #[test]
    fn wzid_v3_pending_round_trips_and_invalidates_on_overwrite() {
        let sandbox = Sandbox(std::env::temp_dir().join(format!("wz-wzid-v3-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&sandbox.0);
        std::fs::create_dir_all(&sandbox.0).unwrap();
        let rlib = sandbox.0.join("libb-1.rlib");
        std::fs::write(&rlib, b"rlib1111").unwrap();
        let sha = digest_file(&rlib).unwrap().0;
        let base = whizzler_depot::hash_of_bytes(b"base-b");
        let iface = whizzler_depot::hash_of_bytes(b"iface-b");
        let pending = PendingLinkUnit {
            base,
            probe_rmeta_iface: true,
            deps: vec![("syn".into(), "libsyn-1.rmeta".into(), sandbox.0.join("libsyn-1.rmeta"))],
        };
        write_wzid_with_pending(&rlib, &sha, None, false, Some(&iface), Some(&pending));
        assert_eq!(
            read_wzid(&rlib),
            Some(WzidStamp { sha, unit: None, complete: false, iface: Some(iface), pending: Some(pending) })
        );
        std::thread::sleep(std::time::Duration::from_millis(25));
        std::fs::write(&rlib, b"rlib2222").unwrap();
        assert_eq!(read_wzid(&rlib), None, "overwriting artifact must invalidate wzid v3");
    }
}
