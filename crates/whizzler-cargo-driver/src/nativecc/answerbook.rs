//! Probe answers of the C/C++ cache, kept in `$WHIZZLER_HOME/cache/cc-answers/`
//! (§3.5: `cache/` holds probe answers). Two answers live here: the compiler
//! identity (`<key>.tool`) and the include search list (`<key>.ladder`).
//!
//! An answer is keyed by everything known before the probe runs (the compiler's
//! path and stat, the arguments, the working directory and the environment), and it
//! carries "witnesses": the files and directories the answer was read from, with how
//! they looked. A recalled answer is used only while every witness still looks the
//! same; anything that cannot be told for sure is not memoized at all. Files are
//! owner-only and written atomically; any read or write problem just means "probe".

use std::ffi::OsString;
use std::io::Read;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::keys::Keyer;

/// Directory under `$WHIZZLER_HOME/cache/`.
pub const ANSWER_SHELF_LEAF: &str = "cc-answers";
/// First line of every answer file (bump to drop every older answer).
const ANSWER_SHEET_HEAD: &str = "whizzler-cc-answer 1";
/// Answers bigger than this are neither written nor read.
const ANSWER_SHEET_CAP_BYTES: u64 = 4 << 20;

/// Variables that never reach a compiler probe's answer: Cargo's per-unit variables,
/// whizzler's own, the jobserver and terminal-session noise. Everything else in the
/// environment is keyed (fail safe).
const ENV_UNHEARD_EXACT: &[&str] = &[
    "OUT_DIR",
    "TARGET",
    "HOST",
    "NUM_JOBS",
    "OPT_LEVEL",
    "PROFILE",
    "DEBUG",
    "CARGO",
    "RUSTC",
    "RUSTDOC",
    "MAKEFLAGS",
    "MFLAGS",
    "MAKELEVEL",
    "PWD",
    "OLDPWD",
    "SHLVL",
    "_",
    "COLUMNS",
    "LINES",
    "TERM_SESSION_ID",
    "ITERM_SESSION_ID",
    "SECURITYSESSIONID",
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
    "SSH_CLIENT",
    "SSH_CONNECTION",
    "SSH_TTY",
    "WINDOWID",
    "TMUX",
    "TMUX_PANE",
    "STY",
    "XDG_SESSION_ID",
    "INVOCATION_ID",
    "JOURNAL_STREAM",
    "WHIZZLERD_SOCK",
];
const ENV_UNHEARD_PREFIXES: &[&str] = &["CARGO_", "DEP_", "RUSTC_", "WHIZZLER_", names::HANDOFF_FAMILY];
/// Internal variables that do feed a probe (the front end's SDK pin).
const ENV_HEARD_INTERNAL: &[&str] = &[names::CC_SDK, names::CC_DEVDIR];

/// True when a variable cannot change what a compiler probe answers.
pub(crate) fn env_unheard(name: &str) -> bool {
    if ENV_HEARD_INTERNAL.contains(&name) {
        return false;
    }
    ENV_UNHEARD_EXACT.contains(&name) || ENV_UNHEARD_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Adds the probe-relevant environment to a memo key, sorted by name.
pub fn fold_heard_env(keyer: &mut Keyer, env: &ConductorEnv) {
    let mut pairs: Vec<(OsString, OsString)> = env.pairs().into_iter().filter(|(k, _)| k.to_str().is_none_or(|k| !env_unheard(k))).collect();
    pairs.sort();
    for (name, value) in pairs {
        keyer.field("env", name.as_encoded_bytes());
        keyer.field("val", value.as_encoded_bytes());
    }
}

/// `$WHIZZLER_HOME/cache/cc-answers` for this environment.
pub fn answer_shelf_of(env: &ConductorEnv) -> PathBuf {
    whizzler_depot::home_base_with(&|name| env.get(name).map(OsString::from)).join("cache").join(ANSWER_SHELF_LEAF)
}

/// True when `WHIZZLER_REPROBE` asks for fresh probes (answers are still written).
pub fn reprobe_wanted(env: &ConductorEnv) -> bool {
    wz_runtime::conductor::env_registry::flag_is_on(env.get(names::REPROBE))
}

/// How closely a witness is compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeekGrain {
    /// Kind, device, inode, size, mtime and ctime (and a symlink's target); the file
    /// must have settled before the probe started.
    Full,
    /// Kind, device and inode only: whether the path is there and is the same object.
    Presence,
}

impl PeekGrain {
    fn letter(self) -> &'static str {
        match self {
            PeekGrain::Full => "F",
            PeekGrain::Presence => "P",
        }
    }

    fn from_letter(text: &str) -> Option<PeekGrain> {
        match text {
            "F" => Some(PeekGrain::Full),
            "P" => Some(PeekGrain::Presence),
            _ => None,
        }
    }
}

fn kind_word(meta: &std::fs::Metadata) -> &'static str {
    let ft = meta.file_type();
    if ft.is_dir() {
        "dir"
    } else if ft.is_file() {
        "file"
    } else if ft.is_symlink() {
        "link"
    } else if ft.is_fifo() || ft.is_socket() || ft.is_char_device() || ft.is_block_device() {
        "special"
    } else {
        "other"
    }
}

fn meta_words(meta: &std::fs::Metadata, grain: PeekGrain) -> String {
    match grain {
        PeekGrain::Presence => format!("{} {} {}", kind_word(meta), meta.dev(), meta.ino()),
        PeekGrain::Full => format!(
            "{} {} {} {} {}.{} {}.{}",
            kind_word(meta),
            meta.dev(),
            meta.ino(),
            meta.size(),
            meta.mtime(),
            meta.mtime_nsec(),
            meta.ctime(),
            meta.ctime_nsec()
        ),
    }
}

/// How `path` looks now. `Err` when that cannot be told, or (with `settled_by`, for
/// `Full`) when it changed at or after that time.
pub fn peek_mark(path: &Path, grain: PeekGrain, settled_by: Option<SystemTime>) -> Result<String, String> {
    let settled = |meta: &std::fs::Metadata| -> Result<(), String> {
        match settled_by {
            Some(at) if grain == PeekGrain::Full && !whizzler_depot::has_quiesced(meta, at) => Err(format!("{} changed during the probe", path.display())),
            _ => Ok(()),
        }
    };
    let link_meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok("absent".into()),
        Err(e) => return Err(format!("cannot stat {}: {e}", path.display())),
    };
    if !link_meta.file_type().is_symlink() {
        settled(&link_meta)?;
        return Ok(meta_words(&link_meta, grain));
    }
    settled(&link_meta)?;
    let target = std::fs::read_link(path).map_err(|e| format!("cannot read the link {}: {e}", path.display()))?;
    let target = target.to_str().filter(|t| !t.contains(['\t', '\n'])).ok_or_else(|| format!("{} has an odd target", path.display()))?.to_string();
    let behind = match std::fs::metadata(path) {
        Ok(meta) => {
            settled(&meta)?;
            meta_words(&meta, grain)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => "dangling".into(),
        Err(e) => return Err(format!("cannot stat {}: {e}", path.display())),
    };
    Ok(format!("link {} -> {target} = {behind}", meta_words(&link_meta, grain)))
}

/// One memoized probe answer with its witnesses and a few named notes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AnswerSheet {
    witnesses: Vec<(PeekGrain, PathBuf, String)>,
    notes: Vec<(String, String)>,
    pub body: String,
}

/// Text that fits on one tab-separated line.
fn one_line_safe(text: &str) -> bool {
    !text.contains(['\t', '\n', '\r'])
}

impl AnswerSheet {
    pub fn with_body(body: String) -> AnswerSheet {
        AnswerSheet { body, ..AnswerSheet::default() }
    }

    /// Adds a named note (names and values must fit on one line).
    pub fn note(&mut self, name: &str, value: &str) -> Result<(), String> {
        if !one_line_safe(name) || !one_line_safe(value) || name.contains(' ') {
            return Err(format!("the note {name} cannot be recorded"));
        }
        self.notes.push((name.to_string(), value.to_string()));
        Ok(())
    }

    /// Every value noted under `name`, in order.
    pub fn noted<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.notes.iter().filter(move |(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// Records how `path` looks now (see [`peek_mark`]).
    pub fn witness(&mut self, path: &Path, grain: PeekGrain, settled_by: SystemTime) -> Result<String, String> {
        let shown = path.to_str().filter(|p| one_line_safe(p)).ok_or_else(|| format!("{} cannot be recorded", path.display()))?;
        if let Some((_, _, mark)) = self.witnesses.iter().find(|(g, p, _)| *g == grain && p == path) {
            return Ok(mark.clone());
        }
        let mark = peek_mark(Path::new(shown), grain, Some(settled_by))?;
        self.witnesses.push((grain, path.to_path_buf(), mark.clone()));
        Ok(mark)
    }

    /// True while every witness looks as it did.
    pub fn still_holds(&self) -> bool {
        self.witnesses.iter().all(|(grain, path, mark)| peek_mark(path, *grain, None).is_ok_and(|now| now == *mark))
    }

    fn render(&self) -> Vec<u8> {
        let mut text = format!("{ANSWER_SHEET_HEAD}\n");
        for (grain, path, mark) in &self.witnesses {
            text.push_str(&format!("w\t{}\t{}\t{mark}\n", grain.letter(), path.display()));
        }
        for (name, value) in &self.notes {
            text.push_str(&format!("n\t{name}\t{value}\n"));
        }
        text.push_str(&format!("body\t{}\n", self.body.len()));
        text.push_str(&self.body);
        text.into_bytes()
    }

    fn parse(bytes: &[u8]) -> Option<AnswerSheet> {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut rest = text.strip_prefix(ANSWER_SHEET_HEAD)?.strip_prefix('\n')?;
        let mut sheet = AnswerSheet::default();
        loop {
            let (line, after) = rest.split_once('\n')?;
            rest = after;
            let mut fields = line.split('\t');
            match fields.next()? {
                "w" => {
                    let grain = PeekGrain::from_letter(fields.next()?)?;
                    let path = PathBuf::from(fields.next()?);
                    let mark = fields.next()?.to_string();
                    sheet.witnesses.push((grain, path, mark));
                }
                "n" => {
                    let name = fields.next()?.to_string();
                    sheet.notes.push((name, fields.next()?.to_string()));
                }
                "body" => {
                    let len: usize = fields.next()?.parse().ok()?;
                    if rest.len() != len {
                        return None;
                    }
                    sheet.body = rest.to_string();
                    return Some(sheet);
                }
                _ => return None,
            }
        }
    }
}

fn sheet_path(shelf: &Path, key: &str, kind: &str) -> PathBuf {
    shelf.join(format!("{key}.{kind}"))
}

/// The answer filed under `key`, if its witnesses still hold.
pub fn recall_answer_sheet(shelf: &Path, key: &str, kind: &str) -> Option<AnswerSheet> {
    let file = whizzler_depot::open_unfollowed(&sheet_path(shelf, key, kind)).ok()?;
    let meta = file.metadata().ok()?;
    // SAFETY: geteuid has no preconditions.
    if !meta.is_file() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 || meta.len() > ANSWER_SHEET_CAP_BYTES {
        return None;
    }
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(ANSWER_SHEET_CAP_BYTES).read_to_end(&mut bytes).ok()?;
    let sheet = AnswerSheet::parse(&bytes)?;
    sheet.still_holds().then_some(sheet)
}

/// Files an answer (owner-only, atomic); errors are ignored.
pub fn file_answer_sheet(shelf: &Path, key: &str, kind: &str, sheet: &AnswerSheet) {
    let bytes = sheet.render();
    let fits = u64::try_from(bytes.len()).is_ok_and(|len| len <= ANSWER_SHEET_CAP_BYTES);
    if fits && whizzler_depot::mint_owner_dirs(shelf).is_ok() {
        whizzler_depot::swap_in_owner_note(&sheet_path(shelf, key, kind), &bytes).ok();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh answer shelf for one test, by its canonical path.
    fn answers_dir(tag: &str) -> PathBuf {
        let mut dir = std::env::temp_dir().canonicalize().expect("canonical temp dir");
        dir.push(format!("wz-cc-answers-{}-{tag}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::DirBuilder::new().create(&dir).expect("answers dir");
        dir
    }

    #[test]
    fn nativecc_answer_sheet_round_trips_and_watches_its_witnesses() {
        let dir = answers_dir("sheet");
        std::fs::write(dir.join("cfg"), b"one").unwrap();
        std::fs::create_dir_all(dir.join("inc")).unwrap();
        std::os::unix::fs::symlink(dir.join("cfg"), dir.join("cfg-link")).unwrap();
        let later = SystemTime::now() + std::time::Duration::from_secs(5);
        let mut sheet = AnswerSheet::with_body("banner\nline two\n".into());
        sheet.note("gnu", "0").unwrap();
        sheet.witness(&dir.join("cfg"), PeekGrain::Full, later).unwrap();
        sheet.witness(&dir.join("cfg-link"), PeekGrain::Full, later).unwrap();
        sheet.witness(&dir.join("inc"), PeekGrain::Presence, later).unwrap();
        sheet.witness(&dir.join("gone"), PeekGrain::Presence, later).unwrap();
        assert!(sheet.note("bad\tname", "x").is_err());
        let shelf = dir.join("home/cache").join(ANSWER_SHELF_LEAF);
        file_answer_sheet(&shelf, "k1", "tool", &sheet);
        let back = recall_answer_sheet(&shelf, "k1", "tool").expect("recalled");
        assert_eq!(back, sheet);
        assert_eq!(back.noted("gnu").collect::<Vec<_>>(), vec!["0"]);
        let mode = std::fs::metadata(shelf.join("k1.tool")).unwrap().mode() & 0o777;
        assert_eq!(mode, 0o600, "answers are owner-only");
        // A path that appears where the answer saw none voids it.
        std::fs::create_dir_all(dir.join("gone")).unwrap();
        assert!(recall_answer_sheet(&shelf, "k1", "tool").is_none());
        std::fs::remove_dir(dir.join("gone")).unwrap();
        assert!(recall_answer_sheet(&shelf, "k1", "tool").is_some());
        // So does a rewritten witness, seen through a link too.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(dir.join("cfg"), b"two!").unwrap();
        assert!(recall_answer_sheet(&shelf, "k1", "tool").is_none());
        // A file that has not settled before the probe cannot be a witness.
        let now = SystemTime::now() - std::time::Duration::from_secs(60);
        assert!(AnswerSheet::default().witness(&dir.join("cfg"), PeekGrain::Full, now).is_err());
        // Torn or foreign files are ignored.
        std::fs::write(shelf.join("k2.tool"), b"whizzler-cc-answer 1\nbody\t9\nshort").unwrap();
        assert!(recall_answer_sheet(&shelf, "k2", "tool").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_answer_keys_skip_cargo_noise_but_keep_the_rest() {
        let key = |pairs: &[(&str, &str)]| {
            let env = ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))));
            let mut keyer = Keyer::new("t", false);
            fold_heard_env(&mut keyer, &env);
            keyer.finish().0
        };
        let base = key(&[("PATH", "/usr/bin"), ("SDKROOT", "/sdk")]);
        assert_eq!(base, key(&[("PATH", "/usr/bin"), ("SDKROOT", "/sdk"), ("CARGO_PKG_NAME", "x"), ("OUT_DIR", "/t/o"), ("__WHIZZLER_SESSION", "/s")]));
        assert_ne!(base, key(&[("PATH", "/usr/bin"), ("SDKROOT", "/sdk2")]));
        assert_ne!(base, key(&[("PATH", "/usr/bin"), ("SDKROOT", "/sdk"), ("MACOSX_DEPLOYMENT_TARGET", "11.0")]));
        assert_ne!(base, key(&[("PATH", "/usr/bin"), ("SDKROOT", "/sdk"), ("SOMETHING_NEW", "1")]), "unknown variables are keyed");
        assert_ne!(base, key(&[("PATH", "/usr/bin"), ("SDKROOT", "/sdk"), ("__WHIZZLER_CC_SDK", "/pin")]));
    }
}
