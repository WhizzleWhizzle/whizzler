//! Per-artifact ID records (`<artifact>.wzid`, D5): content SHA, unit ID, completeness
//! and a stat stamp, so later `--extern` hashing can skip re-reading big rlibs.

use std::fs::Metadata;
use std::path::{Path, PathBuf};

use whizzler_depot::HexKey;

const WZID_HEAD: &str = "wzid 1";

/// The stat identity an ID record is valid for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mod_ns: i128,
    chg_ns: i128,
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
            FileStamp {
                len: meta.len(),
                mod_ns: since_epoch_ns(meta.modified()),
                chg_ns: since_epoch_ns(meta.created()),
                dev: 0,
                ino: 0,
            }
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

/// What an ID record says about one artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WzidStamp {
    pub sha: HexKey,
    pub unit: Option<HexKey>,
    pub complete: bool,
}

pub fn wzid_path(artifact: &Path) -> PathBuf {
    let mut name = artifact.as_os_str().to_os_string();
    name.push(".wzid");
    PathBuf::from(name)
}

/// Writes the record for `artifact` (temp sibling + rename); errors are ignored.
pub fn write_wzid(artifact: &Path, sha: &HexKey, unit: Option<&HexKey>, complete: bool) {
    let Ok(meta) = std::fs::metadata(artifact) else { return };
    let unit_text = unit.map_or_else(|| "-".to_string(), |u| u.as_str().to_string());
    let text = format!(
        "{WZID_HEAD}\nsha {sha}\nunit {unit_text}\ncomplete {}\nstamp {}\n",
        u8::from(complete && unit.is_some()),
        FileStamp::of(&meta).render()
    );
    let _ = whizzler_depot::swap_in_owner_note(&wzid_path(artifact), text.as_bytes());
}

/// Reads the record when it still describes the artifact on disk.
pub fn read_wzid(artifact: &Path) -> Option<WzidStamp> {
    let meta = std::fs::metadata(artifact).ok()?;
    let text = std::fs::read_to_string(wzid_path(artifact)).ok()?;
    let mut lines = text.lines();
    if lines.next()? != WZID_HEAD {
        return None;
    }
    let sha = HexKey::parse(lines.next()?.strip_prefix("sha ")?)?;
    let unit_text = lines.next()?.strip_prefix("unit ")?;
    let unit = if unit_text == "-" { None } else { Some(HexKey::parse(unit_text)?) };
    let complete = lines.next()?.strip_prefix("complete ")? == "1";
    let stamp = FileStamp::parse(lines.next()?.strip_prefix("stamp ")?)?;
    (stamp == FileStamp::of(&meta)).then_some(WzidStamp { sha, unit, complete: complete && unit.is_some() })
}

/// The identity of a dependency artifact: its record when valid, else its memoized raw SHA.
pub fn artifact_identity(artifact: &Path) -> Option<WzidStamp> {
    if let Some(id) = read_wzid(artifact) {
        return Some(id);
    }
    let (sha, _) = crate::rustcwrap::depot_route::digest_file_memoized(artifact).ok()?;
    Some(WzidStamp { sha, unit: None, complete: false })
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
        assert_eq!(read_wzid(&rlib), Some(WzidStamp { sha: first, unit: Some(unit), complete: true }));

        std::thread::sleep(std::time::Duration::from_millis(20));
        let second = put(b"two!");
        assert_eq!(read_wzid(&rlib), None, "a changed artifact invalidates the record");
        let raw = artifact_identity(&rlib).unwrap();
        assert_eq!((raw.sha, raw.unit, raw.complete), (second, None, false));
        write_wzid(&rlib, &raw.sha, None, true);
        assert!(!read_wzid(&rlib).unwrap().complete, "no unit ID means incomplete");
    }
}
