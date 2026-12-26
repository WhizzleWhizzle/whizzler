//! Files named inside compiler flags (§3.9.1: "file operands mentioned in `-C` / `-Z`
//! values … are hashed by content"). One collector serves both the unit key (on rustc's
//! own argument list) and the whole-tree restore key (on the flags Cargo will pass:
//! RUSTFLAGS and friends, `@argfiles`, config `rustflags`), so the two never disagree.

use std::collections::HashMap;
use std::fs::Metadata;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use whizzler_depot::{digest_file, HexKey};

/// Stat identity `(dev, ino, len, mtime_ns, ctime_ns)` for memoizing flag-referenced
/// file digests (e.g. `-Clinker=/path/to/clang`) in memory and under `$WHIZZLER_HOME/cache/flagfiles/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FlagFileStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mod_ns: i128,
    chg_ns: i128,
}

impl FlagFileStamp {
    fn of(meta: &Metadata) -> FlagFileStamp {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            FlagFileStamp {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mod_ns: i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
                chg_ns: i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
            }
        }
        #[cfg(not(unix))]
        {
            fn since_epoch_ns(when: std::io::Result<SystemTime>) -> i128 {
                match when.map(|t| t.duration_since(SystemTime::UNIX_EPOCH)) {
                    Ok(Ok(span)) => span.as_nanos() as i128,
                    _ => 0,
                }
            }
            FlagFileStamp {
                dev: 0,
                ino: 0,
                len: meta.len(),
                mod_ns: since_epoch_ns(meta.modified()),
                chg_ns: since_epoch_ns(meta.created()),
            }
        }
    }
}

#[cfg(unix)]
const FLAGFILE_MEMO_VER: &str = "v1";

fn process_memo() -> &'static Mutex<HashMap<FlagFileStamp, HexKey>> {
    static MEMO: OnceLock<Mutex<HashMap<FlagFileStamp, HexKey>>> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(HashMap::new()))
}

fn home_memo_dir() -> PathBuf {
    whizzler_depot::home_base().join("cache").join("flagfiles")
}

#[cfg(unix)]
fn disk_memo_slot(memo_dir: &Path, stamp: FlagFileStamp) -> PathBuf {
    memo_dir.join(format!("{:x}-{:x}.sha", stamp.dev, stamp.ino))
}

fn read_disk_memo(memo_dir: &Path, stamp: FlagFileStamp) -> Option<HexKey> {
    #[cfg(not(unix))]
    {
        let _ = (memo_dir, stamp);
        None
    }
    #[cfg(unix)]
    {
        let text = std::fs::read_to_string(disk_memo_slot(memo_dir, stamp)).ok()?;
        let mut parts = text.split_ascii_whitespace();
        if parts.next()? != FLAGFILE_MEMO_VER {
            return None;
        }
        let dev: u64 = parts.next()?.parse().ok()?;
        let ino: u64 = parts.next()?.parse().ok()?;
        let len: u64 = parts.next()?.parse().ok()?;
        let mod_ns: i128 = parts.next()?.parse().ok()?;
        let chg_ns: i128 = parts.next()?.parse().ok()?;
        let hex = parts.next()?;
        if parts.next().is_some()
            || dev != stamp.dev
            || ino != stamp.ino
            || len != stamp.len
            || mod_ns != stamp.mod_ns
            || chg_ns != stamp.chg_ns
        {
            return None;
        }
        HexKey::parse(hex)
    }
}

fn write_disk_memo(memo_dir: &Path, stamp: FlagFileStamp, sha: &HexKey) {
    #[cfg(not(unix))]
    {
        let _ = (memo_dir, stamp, sha);
    }
    #[cfg(unix)]
    {
        if whizzler_depot::mint_owner_dirs(memo_dir).is_err() {
            return;
        }
        let slot = disk_memo_slot(memo_dir, stamp);
        let body = format!(
            "{FLAGFILE_MEMO_VER} {} {} {} {} {} {}\n",
            stamp.dev,
            stamp.ino,
            stamp.len,
            stamp.mod_ns,
            stamp.chg_ns,
            sha.as_str(),
        );
        let _ = whizzler_depot::swap_in_owner_note(&slot, body.as_bytes());
    }
}

/// Computes `path`'s SHA-256 digest with a two-level `(dev, ino, len, mtime_ns, ctime_ns)`
/// memo (in-process map + `$WHIZZLER_HOME/cache/flagfiles/`) for quiesced regular files.
/// Symlinks and unsettled files fall straight through to `whizzler_depot::digest_file`.
fn digest_flag_file(path: &Path) -> std::io::Result<HexKey> {
    digest_flag_file_at(path, &home_memo_dir(), SystemTime::now(), true)
}

fn digest_flag_file_at(
    path: &Path,
    memo_dir: &Path,
    now: SystemTime,
    use_process_memo: bool,
) -> std::io::Result<HexKey> {
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return digest_file(path).map(|(sha, _)| sha);
    }
    let stamp = FlagFileStamp::of(&meta);
    if stamp.ino == 0 || !whizzler_depot::has_quiesced(&meta, now) {
        return digest_file(path).map(|(sha, _)| sha);
    }
    if use_process_memo
        && let Some(hit) = process_memo().lock().unwrap_or_else(|p| p.into_inner()).get(&stamp).copied()
    {
        return Ok(hit);
    }
    if let Some(hit) = read_disk_memo(memo_dir, stamp) {
        if use_process_memo {
            process_memo().lock().unwrap_or_else(|p| p.into_inner()).insert(stamp, hit);
        }
        return Ok(hit);
    }
    let (sha, len) = digest_file(path)?;
    if let Ok(after) = std::fs::symlink_metadata(path)
        && after.file_type().is_file()
        && FlagFileStamp::of(&after) == stamp
        && len == stamp.len
        && whizzler_depot::has_quiesced(&after, now)
    {
        if use_process_memo {
            process_memo().lock().unwrap_or_else(|p| p.into_inner()).insert(stamp, sha);
        }
        write_disk_memo(memo_dir, stamp, &sha);
    }
    Ok(sha)
}

/// One file a flag names: its spelling in the flag and the SHA of its contents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedFile {
    pub spelling: String,
    pub sha: String,
}

/// The value of a `-C` / `-Z` / `--codegen` option, glued (`-Cx=y`) or as the word after it.
pub fn option_value(word: &str, prev_was_option: bool) -> Option<&str> {
    if prev_was_option {
        return Some(word);
    }
    word.strip_prefix("--codegen=").or_else(|| word.strip_prefix("-C")).or_else(|| word.strip_prefix("-Z")).filter(|v| !v.is_empty())
}

/// True for the words after which the next word is an option value.
pub fn takes_value(word: &str) -> bool {
    matches!(word, "-C" | "-Z" | "--codegen")
}

/// Every `=`, `,` or whitespace separated token of an option value that names a regular
/// file under `base`, hashed. A file that exists but cannot be read is an error.
pub fn files_in_value(value: &str, base: &Path) -> Result<Vec<NamedFile>, String> {
    let mut out = Vec::new();
    for token in value.split(|c: char| c == '=' || c == ',' || c.is_whitespace()) {
        if token.is_empty() || token.starts_with('-') {
            continue;
        }
        let path = base.join(token);
        if path.is_file() {
            let sha = digest_flag_file(&path).map_err(|e| cannot_read(&path, e))?;
            out.push(NamedFile { spelling: token.to_string(), sha: sha.as_str().to_string() });
        }
    }
    Ok(out)
}

/// The files a whole flag list names, for each candidate working directory in `bases`:
/// `@argfile`s (hashed, and their lines read as more flags) and the files in option
/// values. A missing or unreadable `@argfile` is an error: the caller must not key
/// around it.
pub fn files_in_flags(words: &[String], bases: &[PathBuf]) -> Result<Vec<NamedFile>, String> {
    let mut out = Vec::new();
    walk_flags(words, bases, &mut out, 0)?;
    out.sort_by(|a, b| (&a.spelling, &a.sha).cmp(&(&b.spelling, &b.sha)));
    out.dedup();
    Ok(out)
}

fn walk_flags(words: &[String], bases: &[PathBuf], out: &mut Vec<NamedFile>, depth: u32) -> Result<(), String> {
    let mut expecting_value = false;
    for word in words {
        let argfile = if expecting_value { None } else { word.strip_prefix('@') };
        match argfile {
            Some(file) => {
                expecting_value = false;
                take_argfile(word, file, bases, out, depth)?;
            }
            None => {
                let value = option_value(word, expecting_value);
                expecting_value = takes_value(word);
                let Some(value) = value else { continue };
                for base in bases {
                    out.extend(files_in_value(value, base)?);
                }
            }
        }
    }
    Ok(())
}

/// Hashes one `@argfile` and walks the flags on its non-empty lines.
fn take_argfile(word: &str, file: &str, bases: &[PathBuf], out: &mut Vec<NamedFile>, depth: u32) -> Result<(), String> {
    if depth > 0 {
        return Err(format!("nested argument file {word}"));
    }
    let Some(path) = bases.iter().map(|b| b.join(file)).find(|p| p.is_file()) else {
        return Err(format!("cannot read the argument file {file}"));
    };
    let text = std::fs::read_to_string(&path).map_err(|e| cannot_read(&path, e))?;
    let sha = digest_flag_file(&path).map_err(|e| cannot_read(&path, e))?;
    out.push(NamedFile { spelling: word.to_string(), sha: sha.as_str().to_string() });
    let inner: Vec<String> = text.lines().filter(|l| !l.is_empty()).map(String::from).collect();
    walk_flags(&inner, bases, out, depth + 1)
}

fn cannot_read(path: &Path, err: impl std::fmt::Display) -> String {
    format!("cannot read {}: {err}", path.display())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_files_follow_values_and_argfiles() {
        let dir = std::env::temp_dir().join(format!("wz-flagfiles-{}", std::process::id()));
        if dir.is_dir() {
            std::fs::remove_dir_all(&dir).expect("clear old flagfiles scratch");
        }
        std::fs::DirBuilder::new().recursive(true).create(&dir).expect("flagfiles scratch");
        std::fs::write(dir.join("sect.bin"), b"one").unwrap();
        std::fs::write(dir.join("flags.txt"), "-C\nlink-arg=-Wl,-sectcreate,__DATA,__wz,sect.bin\n").unwrap();
        let bases = vec![dir.clone()];
        let words = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();

        let glued = files_in_flags(&words("-Clink-arg=-Wl,-sectcreate,__DATA,__wz,sect.bin"), &bases).unwrap();
        assert_eq!(glued.len(), 1);
        assert_eq!(glued[0].spelling, "sect.bin");
        assert_eq!(files_in_flags(&words("-C link-arg=sect.bin --cfg sect.bin"), &bases).unwrap(), glued, "only option values");

        let via_file = files_in_flags(&words("@flags.txt"), &bases).unwrap();
        assert_eq!(via_file.len(), 2, "the argument file and the file it names: {via_file:?}");
        std::fs::write(dir.join("sect.bin"), b"two").unwrap();
        assert_ne!(files_in_flags(&words("@flags.txt"), &bases).unwrap(), via_file, "named contents are keyed");
        std::fs::write(dir.join("flags.txt"), "-Copt-level=3\n").unwrap();
        assert_eq!(files_in_flags(&words("@flags.txt"), &bases).unwrap().len(), 1);

        assert!(files_in_flags(&words("@missing.txt"), &bases).is_err(), "never keyed around");
        assert!(files_in_flags(&words("-Clink-arg=absent.bin"), &bases).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn flagfile_memo_reuses_settled_disk_entry_and_invalidates_on_change() {
        let dir = std::env::temp_dir().join(format!("wz-flagfile-memo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let memo_dir = dir.join("memo");
        std::fs::create_dir_all(&dir).unwrap();
        let tool = dir.join("fake-clang");
        std::fs::write(&tool, b"clang binary bytes v1").unwrap();
        let expected = digest_file(&tool).unwrap().0;

        // Unsettled file must not write a disk memo.
        let unsettled = digest_flag_file_at(&tool, &memo_dir, SystemTime::UNIX_EPOCH, false).unwrap();
        assert_eq!(unsettled, expected);
        assert!(!memo_dir.exists(), "unsettled file must not populate memo dir");

        // Settled file writes `<memo_dir>/<dev>-<ino>.sha`.
        let far_later = SystemTime::now() + std::time::Duration::from_secs(3600);
        let settled = digest_flag_file_at(&tool, &memo_dir, far_later, false).unwrap();
        assert_eq!(settled, expected);
        let stamp = FlagFileStamp::of(&std::fs::symlink_metadata(&tool).unwrap());
        let slot = disk_memo_slot(&memo_dir, stamp);
        assert!(slot.is_file(), "expected memo slot {}", slot.display());

        // Plant a distinct sentinel digest in the disk memo to prove repeat lookup reuses it.
        let sentinel = HexKey::parse(&"f".repeat(64)).unwrap();
        write_disk_memo(&memo_dir, stamp, &sentinel);
        assert_eq!(digest_flag_file_at(&tool, &memo_dir, far_later, false).unwrap(), sentinel);

        // Mutating the file invalidates the disk memo and recomputes the true digest.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&tool, b"clang binary bytes v2 (different)").unwrap();
        let updated = digest_flag_file_at(&tool, &memo_dir, far_later, false).unwrap();
        assert_ne!(updated, sentinel);
        assert_eq!(updated, digest_file(&tool).unwrap().0);

        // Symlink falls through to `digest_file` (`O_NOFOLLOW` error).
        let link = dir.join("clang-link");
        std::os::unix::fs::symlink(&tool, &link).unwrap();
        assert!(digest_flag_file_at(&link, &memo_dir, far_later, false).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
