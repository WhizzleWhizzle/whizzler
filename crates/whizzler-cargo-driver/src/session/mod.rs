//! The build session: private session directory, session log and timing log
//! records, interrupt handling and crash-leftover sweep (part B; §3.5, §3.7, §3.8).

pub mod rundir;
pub mod signals;

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::seams::{ClockRow, JournalEntry};

pub use rundir::{
    RunDir, session_tmp_dir, spawn_crash_leftover_sweep, sweep_crash_leftovers, RUN_DIR_PREFIX,
};
pub use signals::InterruptGuard;

/// One parsed session-log record (owned), including the plugin's and depot's lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JournalRecord {
    Hit { krate: String, bytes: u64, ms: u64, method: String },
    Miss { krate: String, bytes: u64, ms: u64, stored: bool },
    Cc { hit: bool, file: String },
    Fail { krate: String, reason: String },
    Llvm { krate: String, reason: String },
    Eager { krate: String },
    HostMacro { what: String, krate: String },
    NoDaemon { reason: String },
    Echo { line: String },
    /// `repair\tdeferred library` (plugin).
    Repair,
    /// `exdev\t<depot dir>` (depot).
    Exdev { dir: PathBuf },
}

/// The plugin's fixed session-log tag (§3.7).
const REPAIR_TAG: &str = "repair";
/// Session logs are read with this cap: a runaway log cannot exhaust memory.
pub const JOURNAL_READ_LIMIT_BYTES: u64 = 64 << 20;

/// Reads every well-formed record of a session log (malformed lines are skipped).
pub fn read_journal(path: &Path) -> Vec<JournalRecord> {
    use std::io::Read;
    let Ok(file) = std::fs::File::open(path) else { return Vec::new() };
    let mut bytes = Vec::new();
    if file.take(JOURNAL_READ_LIMIT_BYTES).read_to_end(&mut bytes).is_err() {
        return Vec::new();
    }
    String::from_utf8_lossy(&bytes).lines().filter_map(decode_journal_line).collect()
}

/// Parses one session-log line.
pub fn decode_journal_line(line: &str) -> Option<JournalRecord> {
    let f: Vec<&str> = line.trim_end_matches(['\r', '\n']).split('\t').collect();
    let num = |i: usize| f.get(i).and_then(|v| v.parse::<u64>().ok());
    let text = |i: usize| f.get(i).map(|v| v.to_string());
    Some(match (*f.first()?, f.len()) {
        ("hit", 5) => JournalRecord::Hit { krate: text(1)?, bytes: num(2)?, ms: num(3)?, method: text(4)? },
        ("miss", 5) => JournalRecord::Miss {
            krate: text(1)?,
            bytes: num(2)?,
            ms: num(3)?,
            stored: match f[4] {
                "1" => true,
                "0" => false,
                _ => return None,
            },
        },
        ("cc", 3) => JournalRecord::Cc {
            hit: match f[1] {
                "hit" => true,
                "miss" => false,
                _ => return None,
            },
            file: text(2)?,
        },
        ("fail", 3) => JournalRecord::Fail { krate: text(1)?, reason: text(2)? },
        ("llvm", 3) => JournalRecord::Llvm { krate: text(1)?, reason: text(2)? },
        ("eager", 2) => JournalRecord::Eager { krate: text(1)? },
        ("hostmacro", 3) => JournalRecord::HostMacro { what: text(1)?, krate: text(2)? },
        ("nodaemon", 2) => JournalRecord::NoDaemon { reason: text(1)? },
        ("echo", n) if n >= 2 => JournalRecord::Echo { line: f[1..].join(" ") },
        (REPAIR_TAG, _) => JournalRecord::Repair,
        (tag, n) if tag == whizzler_depot::EXDEV_TAG && n >= 2 => JournalRecord::Exdev { dir: PathBuf::from(f[1..].join(" ")) },
        _ => return None,
    })
}

/// A field with tabs and line breaks replaced by spaces.
fn flatten_field(text: &str) -> String {
    text.replace(['\t', '\n', '\r'], " ")
}

/// One tab-separated line from already-flattened fields.
fn tab_line(fields: &[String]) -> String {
    let joined = fields.join("\t");
    format!("{joined}\n")
}

/// One session-log line (Appendix A §6 tags), tabs and newlines in fields replaced by spaces, with `\n`.
pub fn render_journal_line(entry: &JournalEntry<'_>) -> String {
    let s = |t: &str| flatten_field(t);
    let fields: Vec<String> = match entry {
        JournalEntry::Hit { krate, bytes, ms, method } => {
            vec!["hit".into(), s(krate), bytes.to_string(), ms.to_string(), s(method)]
        }
        JournalEntry::Miss { krate, bytes, ms, stored } => {
            vec!["miss".into(), s(krate), bytes.to_string(), ms.to_string(), u8::from(*stored).to_string()]
        }
        JournalEntry::Cc { hit, file } => vec!["cc".into(), (if *hit { "hit" } else { "miss" }).into(), s(file)],
        JournalEntry::Fail { krate, reason } => vec!["fail".into(), s(krate), s(reason)],
        JournalEntry::Llvm { krate, reason } => vec!["llvm".into(), s(krate), s(reason)],
        JournalEntry::Eager { krate } => vec!["eager".into(), s(krate)],
        JournalEntry::HostMacro { what, krate } => vec!["hostmacro".into(), s(what), s(krate)],
        JournalEntry::NoDaemon { reason } => vec!["nodaemon".into(), s(reason)],
        JournalEntry::Echo { line } => vec!["echo".into(), s(line)],
    };
    tab_line(&fields)
}

/// One timing-log row (Appendix A §6), with `\n`.
pub fn render_clock_row(row: &ClockRow<'_>) -> String {
    let s = |t: &str| flatten_field(t);
    let mark = |hit: bool| String::from(if hit { "hit" } else { "miss" });
    let fields: Vec<String> = match row {
        ClockRow::Unit { krate, target, crate_types, start_us, end_us, hit, backend, detail, tag } => vec![
            "unit".into(),
            s(krate),
            s(target),
            s(crate_types),
            start_us.to_string(),
            end_us.to_string(),
            mark(*hit),
            s(backend),
            s(detail),
            s(tag),
        ],
        ClockRow::Cc { file, start_us, end_us, hit } => {
            vec!["cc".into(), s(file), start_us.to_string(), end_us.to_string(), mark(*hit)]
        }
        ClockRow::CcIdentity { file, spent_us, recalled } => {
            vec!["ccid".into(), s(file), spent_us.to_string(), (if *recalled { "memo" } else { "fresh" }).into()]
        }
        ClockRow::Build { start_us, end_us, exit } => {
            vec!["build".into(), start_us.to_string(), end_us.to_string(), exit.to_string()]
        }
        ClockRow::Patch { compile_us, patch_us, roots } => {
            vec!["patch".into(), compile_us.to_string(), patch_us.to_string(), roots.to_string()]
        }
        ClockRow::Phase { krate, phase, start_us, end_us } => {
            vec!["phase".into(), s(krate), s(phase), start_us.to_string(), end_us.to_string()]
        }
    };
    tab_line(&fields)
}

/// Appends one line to a log in a single `write` (`O_APPEND|O_CREAT`, 0600 on Unix).
/// Errors are ignored: logs never fail a build.
pub fn append_log_line(path: &Path, line: &str) {
    let mut options = std::fs::OpenOptions::new();
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let opened = options.create(true).append(true).open(path);
    opened.and_then(|mut file| file.write_all(line.as_bytes())).ok();
}

/// Microseconds since the Unix epoch (timing-log clock).
pub fn epoch_micros() -> u64 {
    std::time::UNIX_EPOCH.elapsed().map_or(0, |since| since.as_micros().try_into().unwrap_or(u64::MAX))
}

/// 16 lowercase hex characters from the OS random source (time, pid and a counter
/// hashed through SHA-256 when it is unavailable).
pub fn mint_token_hex() -> String {
    use std::io::Read;
    let mut raw = [0u8; 8];
    let from_os = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut raw)).is_ok();
    if !from_os {
        raw = hashed_token_bytes();
    }
    wz_runtime::conductor::sha256::hex(&raw)
}

/// Token bytes without an OS random source: a tag, the pid, a per-process counter and
/// the clock, hashed through SHA-256.
fn hashed_token_bytes() -> [u8; 8] {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::UNIX_EPOCH.elapsed().map_or(0, |since| since.as_nanos());
    let mut sha = wz_runtime::conductor::sha256::Sha256::new();
    sha.field(b"whizzler-run-token/k1");
    sha.field(std::process::id().to_le_bytes());
    sha.field(SEQ.fetch_add(1, Ordering::Relaxed).to_le_bytes());
    sha.field(nanos.to_le_bytes());
    let digest = sha.finish();
    std::array::from_fn(|i| digest[i])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chores::timeline::tsv::{read_mark, ClockMark};

    #[test]
    fn journal_lines_round_trip_every_tag() {
        let entries = [
            JournalEntry::Hit { krate: "serde", bytes: 10, ms: 3, method: "clone" },
            JournalEntry::Miss { krate: "app", bytes: 20, ms: 4, stored: true },
            JournalEntry::Miss { krate: "app", bytes: 0, ms: 0, stored: false },
            JournalEntry::Cc { hit: true, file: "src/a.c" },
            JournalEntry::Fail { krate: "x", reason: "panicked" },
            JournalEntry::Llvm { krate: "y", reason: "marker" },
            JournalEntry::Eager { krate: "z" },
            JournalEntry::HostMacro { what: "fallback", krate: "m" },
            JournalEntry::NoDaemon { reason: "cannot listen" },
            JournalEntry::Echo { line: "ld: warning" },
        ];
        let rendered: Vec<String> = entries.iter().map(render_journal_line).collect();
        assert_eq!(rendered[0], "hit\tserde\t10\t3\tclone\n");
        assert_eq!(rendered[1], "miss\tapp\t20\t4\t1\n");
        assert_eq!(rendered[3], "cc\thit\tsrc/a.c\n");
        let decoded: Vec<JournalRecord> = rendered.iter().filter_map(|l| decode_journal_line(l)).collect();
        assert_eq!(decoded.len(), entries.len());
        assert_eq!(decoded[0], JournalRecord::Hit { krate: "serde".into(), bytes: 10, ms: 3, method: "clone".into() });
        assert_eq!(decoded[2], JournalRecord::Miss { krate: "app".into(), bytes: 0, ms: 0, stored: false });
        assert_eq!(decoded[7], JournalRecord::HostMacro { what: "fallback".into(), krate: "m".into() });
        assert_eq!(decoded[9], JournalRecord::Echo { line: "ld: warning".into() });
        assert_eq!(decode_journal_line("repair\tdeferred library"), Some(JournalRecord::Repair));
        assert_eq!(
            decode_journal_line(&format!("{}\t/d/ed1", whizzler_depot::EXDEV_TAG)),
            Some(JournalRecord::Exdev { dir: PathBuf::from("/d/ed1") })
        );
        assert_eq!(decode_journal_line("hit\tonly\t1"), None);
        assert_eq!(decode_journal_line("miss\ta\t1\t2\tyes"), None);
        assert_eq!(decode_journal_line("nonsense"), None);
    }

    #[test]
    fn journal_fields_flatten_tabs_and_newlines() {
        let line = render_journal_line(&JournalEntry::Fail { krate: "a\tb", reason: "line1\nline2\r" });
        assert_eq!(line, "fail\ta b\tline1 line2 \n");
        assert_eq!(line.matches('\n').count(), 1);
        let echo = render_journal_line(&JournalEntry::Echo { line: "x\ty" });
        assert_eq!(decode_journal_line(&echo), Some(JournalRecord::Echo { line: "x y".into() }));
    }

    #[test]
    fn journal_reads_a_session_log_and_skips_garbage() {
        let dir = crate::chores::burrow::scratch_den("journal-read");
        let log = dir.join("events.tsv");
        append_log_line(&log, &render_journal_line(&JournalEntry::Eager { krate: "k" }));
        append_log_line(&log, "garbage\n");
        append_log_line(&log, "repair\tdeferred library\n");
        assert_eq!(read_journal(&log), vec![JournalRecord::Eager { krate: "k".into() }, JournalRecord::Repair]);
        assert!(read_journal(&dir.join("missing")).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clock_rows_round_trip_through_the_timeline_parser() {
        let unit = render_clock_row(&ClockRow::Unit {
            krate: "serde",
            target: "aarch64-apple-darwin",
            crate_types: "lib",
            start_us: 5,
            end_us: 9,
            hit: true,
            backend: "whizzler",
            detail: "clone\tx",
            tag: "t1",
        });
        assert_eq!(unit, "unit\tserde\taarch64-apple-darwin\tlib\t5\t9\thit\twhizzler\tclone x\tt1\n");
        assert_eq!(
            read_mark(&unit),
            Some(ClockMark::Unit {
                krate: "serde".into(),
                target: "aarch64-apple-darwin".into(),
                crate_types: "lib".into(),
                start_us: 5,
                end_us: 9,
                hit: true,
                backend: "whizzler".into(),
                detail: "clone x".into(),
                tag: Some("t1".into()),
            })
        );
        let cc = render_clock_row(&ClockRow::Cc { file: "a.c", start_us: 1, end_us: 2, hit: false });
        assert_eq!(read_mark(&cc), Some(ClockMark::Cc { file: "a.c".into(), start_us: 1, end_us: 2, hit: false }));
        assert_eq!(render_clock_row(&ClockRow::CcIdentity { file: "a.c", spent_us: 7, recalled: true }), "ccid\ta.c\t7\tmemo\n");
        let build = render_clock_row(&ClockRow::Build { start_us: 1, end_us: 2, exit: -3 });
        assert_eq!(read_mark(&build), Some(ClockMark::Build { start_us: 1, end_us: 2, exit: -3 }));
        let phase = render_clock_row(&ClockRow::Phase { krate: "gear", phase: "inputs", start_us: 3, end_us: 9 });
        assert_eq!(phase, "phase\tgear\tinputs\t3\t9\n");
        let patch = render_clock_row(&ClockRow::Patch { compile_us: 7, patch_us: 8, roots: 2 });
        assert_eq!(patch, "patch\t7\t8\t2\n");
        assert_eq!(read_mark(&patch), Some(ClockMark::Patch { compile_us: 7, patch_us: 8, roots: 2 }));
    }

    #[test]
    fn token_hex_is_sixteen_lowercase_hex_and_varies() {
        let a = mint_token_hex();
        let b = mint_token_hex();
        assert_eq!(a.len(), 16);
        assert!(a.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)));
        assert_ne!(a, b);
        assert!(epoch_micros() > 1_600_000_000_000_000);
    }
}
