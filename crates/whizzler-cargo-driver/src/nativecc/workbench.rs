//! One cached C/C++ compile (§2.2 items 2-8): screen the call, key it, look the
//! entry up (shared, then exact), restore it, or compile and store the result. Every
//! doubt ends in "run the real compiler and store nothing".

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, SystemTime};

use whizzler_depot::{digest_file, hash_of_bytes, Depot, FoundUnit, HexKey, Payload, PutReceipt, UnitOutput, UnitRecord, WriteOutcome};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::keys::variant_key;
use crate::nativecc::argscan::{read_cc_line, CcLang, CcLine};
use crate::keys::Keyer;
use crate::nativecc::answerbook::{answer_shelf_of, file_answer_sheet, fold_heard_env, recall_answer_sheet, reprobe_wanted, AnswerSheet, PeekGrain};
use crate::nativecc::headers::{collapsed_shadow_marks, depfile_inputs, header_placed, read_ladder, HeaderSeen, SearchLadder, ShadowFacts};
use crate::nativecc::keying::{
    embeds_debug_comp_dir, forge_keys, plan_debug_remaps, CcKeys, DebugRemapPlan, KeyFacts, PathMasks, ShelfKind,
    MASK_MARK,
};
use crate::nativecc::screen::{include_probes, keyed_env_rows, opaque_env_hit, text_taint, IncludeProbe};
use crate::nativecc::toolid::{drain_pipes, sight_tool_print, tethered_output, ToolPrint};
use crate::seams::RunCode;

#[path = "shadows.rs"]
mod shadows;
use self::shadows::{
    dir_entries_digest, dir_mark_for_shadow_leaf, hash_dir_entry_names, is_sealed_dir_cached,
    is_sealed_header_cached, is_sealed_missing_dir, DIR_COLLAPSE_THRESHOLD, DIR_ENTRIES_PREFIX,
};

/// Record value: the path must not exist.
pub const ABSENT: &str = "-";
/// Record value: the path must exist (a `__has_include` answer).
pub const PRESENT: &str = "+";
/// Entries checked per key before giving up.
const SCAN_LIMIT_COUNT: usize = 16;
/// More input records than this and the result is not stored.
const RECORD_LIMIT_COUNT: usize = 100_000;
/// Bound on the search-list probe.
const LADDER_WAIT: Duration = Duration::from_secs(120);
/// Version tag of the search-list memo key.
const LADDER_MEMO_TAG: &str = "whizzler-cc-ladder-memo/k1";
/// File kind of a search-list answer.
const LADDER_SHEET_KIND: &str = "ladder";
/// On-disk header scan/hash memo directory under `<cc_objdir>`.
const HDR_MEMO_DIR: &str = "hdr-memo";
/// Magic header + format version of a binary header memo record.
const HDR_MEMO_MAGIC: &[u8; 8] = b"WZHM\x01\0\0\0";
/// Minimum age on both `mtime` and `ctime` before a header may be memoized or recalled.
const HDR_MEMO_QUIESCE_SECS: u64 = 2;
/// Maximum serialized byte size of one header memo record.
const HDR_MEMO_MAX_BYTES: u64 = 1024 * 1024;
/// Headers at or below this byte length are read, tainted, and hashed directly in memory
/// instead of touching `depot/hdr-memo` on disk. Set low enough (1 KiB) that repeated
/// crate headers such as `oniguruma`'s 4-30 KiB headers hit the memo across TUs.
const HDR_MEMO_MIN_BYTES: u64 = 1024;
/// Minimum candidate probes in one parent directory before `PresenceCache` runs `read_dir`.
const PRESENCE_CACHE_LOAD_THRESHOLD: usize = 4;
/// The output's name inside an entry.
const OBJECT_LEAF: &str = "object";
/// The caller's depfile's name inside an entry.
const DEPFILE_LEAF: &str = "depfile";

/// One compiler call as the wrapper sees it.
pub struct CcCall {
    /// The alias leaf (`cc`, `c++`, …).
    pub driver: String,
    pub real: PathBuf,
    pub args: Vec<OsString>,
    pub env: ConductorEnv,
    pub cwd: PathBuf,
    pub stderr_tty: bool,
}

/// What working out the compiler identity cost (the `ccid` timing row).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdentitySpend {
    pub spent_us: u64,
    pub recalled: bool,
}

/// What happened.
#[derive(Debug)]
pub enum CcOutcome {
    /// Not cacheable (or the cache could not be used): run the real compiler unchanged.
    Passthrough(String),
    Hit { file: String, kind: ShelfKind, start_us: u64, end_us: u64, identity: IdentitySpend },
    Compiled { file: String, code: RunCode, stored: Result<ShelfKind, String>, start_us: u64, end_us: u64, identity: IdentitySpend },
}

/// Where a cached call's stdout and stderr go: the process streams, or a test's buffers.
pub struct CcStreams<'a> {
    pub out: &'a mut dyn Write,
    pub err: &'a mut dyn Write,
}

/// Everything known before the compile.
struct Readied {
    line: CcLine,
    tool: ToolPrint,
    masks: PathMasks,
    keys: CcKeys,
    debug_remaps: DebugRemapPlan,
    /// Taken before the source was read: inputs must have settled before it.
    epoch: SystemTime,
    probes: Vec<IncludeProbe>,
    identity: IdentitySpend,
}

fn ready_call(call: &CcCall, preparsed: Option<CcLine>) -> Result<Readied, String> {
    let epoch = SystemTime::now();
    let line = match preparsed {
        Some(line) => line,
        None => read_cc_line(&call.driver, &call.args)?,
    };
    if call.stderr_tty {
        return Err("stderr is a terminal".into());
    }
    if let Some(name) = opaque_env_hit(&call.env) {
        return Err(format!("{name} is set"));
    }
    let env_rows = keyed_env_rows(&call.env)?;
    let source_path = call.cwd.join(&line.source);
    // Check `metadata` before `open` so FIFOs/process substitutions never block or break writers.
    let source_meta = std::fs::metadata(&source_path).map_err(|e| format!("cannot read {}: {e}", line.source))?;
    if !source_meta.is_file() {
        return Err(format!("{} is not a file", line.source));
    }
    let mut source_file = std::fs::File::open(&source_path).map_err(|e| format!("cannot read {}: {e}", line.source))?;
    let mut source = Vec::new();
    if let Some(cap) = usize::try_from(source_meta.len()).ok().and_then(|n| n.checked_add(1)) {
        let _ = source.try_reserve_exact(cap);
    }
    source_file.read_to_end(&mut source).map_err(|e| format!("cannot read {}: {e}", line.source))?;
    if let Some(taint) = text_taint(&source, true) {
        return Err(format!("the source uses {taint}"));
    }
    let probes = if line.lang == CcLang::Asm { Vec::new() } else { include_probes(&source)? };
    let sighting = sight_tool_print(&call.real, &call.env, line.sysroot.as_deref(), &call.cwd)?;
    let identity = IdentitySpend { spent_us: sighting.spent_us, recalled: sighting.recalled };
    let tool = sighting.print;
    let masks = PathMasks::with_manifest(
        &call.cwd,
        call.env.text("PWD"),
        call.env.text(names::OUT_DIR),
        call.env.text(names::CARGO_MANIFEST_DIR),
    );
    let debug_remaps = plan_debug_remaps(&line, &tool, &call.env, &call.cwd);
    let cwd = call.cwd.to_str().ok_or("the working directory is not UTF-8")?;
    let source_sha = hash_of_bytes(&source);
    let facts = KeyFacts {
        tool_print: &tool.text,
        driver: &call.driver,
        line: &line,
        env_rows: &env_rows,
        cwd,
        source_sha: source_sha.as_str(),
        debug_remap: &debug_remaps.key_tag,
    };
    let keys = forge_keys(&facts, &masks)?;
    Ok(Readied { line, tool, masks, keys, debug_remaps, epoch, probes, identity })
}

/// True when every recorded input still matches.
pub fn records_hold(records: &[(String, String)], masks: &PathMasks, cwd: &Path) -> bool {
    records.iter().all(|(path, want)| {
        let unmasked = masks.unmask(path);
        let real = if unmasked == "." { cwd.to_path_buf() } else { cwd.join(&unmasked) };
        if let Some(want_dir) = want.strip_prefix(DIR_ENTRIES_PREFIX) {
            return dir_entries_digest(&real).is_some_and(|now| now == want_dir);
        }
        match want.as_str() {
            ABSENT => std::fs::symlink_metadata(&real).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound),
            PRESENT => std::fs::metadata(&real).is_ok(),
            sha => digest_file(&real).is_ok_and(|(now, _)| now.as_str() == sha),
        }
    })
}

fn seek_entry(depot: &Depot, ready: &Readied, cwd: &Path) -> Option<(ShelfKind, FoundUnit)> {
    for (kind, key) in ready.keys.in_lookup_order() {
        let found = depot
            .scan_units(&key)
            .take(SCAN_LIMIT_COUNT)
            .find(|f| f.record.outputs.len() == 1 && records_hold(&f.record.inputs, &ready.masks, cwd));
        if let Some(found) = found {
            return Some((kind, found));
        }
    }
    None
}

/// Writes bytes next to `dest` and renames them over it.
fn put_beside(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let twin = whizzler_depot::scratch_twin(dest);
    let written = std::fs::write(&twin, bytes).and_then(|()| std::fs::rename(&twin, dest));
    if written.is_err() {
        let _ = std::fs::remove_file(&twin);
    }
    written
}

/// Publishes the object, writes the depfile and returns the stderr to replay.
fn bring_back(depot: &Depot, found: &FoundUnit, line: &CcLine, cwd: &Path) -> Result<Vec<u8>, String> {
    let record = &found.record;
    let out = record.outputs.first().ok_or("the entry has no object")?;
    let pending = depot.ready_placement_verified(out, &cwd.join(&line.object)).map_err(|e| e.to_string())?;
    let depfile = match (&line.depfile, &record.depinfo) {
        (Some(mf), Some((_, payload))) => Some((cwd.join(mf), depot.read_payload(payload).map_err(|e| e.to_string())?)),
        (Some(_), None) => return Err("the entry has no depfile".into()),
        (None, _) => None,
    };
    let stderr = depot.read_payload(&record.stderr).map_err(|e| e.to_string())?;
    pending.publish(false).map_err(|e| e.to_string())?;
    if let Some((path, bytes)) = depfile {
        put_beside(&path, &bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    depot.mark_unit_used(&found.spot);
    Ok(stderr)
}

/// (dev, ino, len, mtime ns) from an already-fetched metadata value.
fn meta_print(meta: &std::fs::Metadata) -> (u64, u64, u64, i64, i64) {
    (meta.dev(), meta.ino(), meta.len(), meta.mtime(), meta.mtime_nsec())
}

/// (dev, ino, len, mtime ns) of a path, without following a symlink.
fn file_print(path: &Path) -> Option<(u64, u64, u64, i64, i64)> {
    std::fs::symlink_metadata(path).ok().map(|meta| meta_print(&meta))
}

struct Ran {
    status: ExitStatus,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

fn spawn_true_compiler(call: &CcCall, extra: &[OsString]) -> std::io::Result<Ran> {
    let mut cmd = Command::new(&call.real);
    cmd.args(call.args.iter().chain(extra)).current_dir(&call.cwd);
    call.env.apply(&mut cmd);
    let mut child = cmd.stderr(Stdio::piped()).stdout(Stdio::piped()).stdin(Stdio::inherit()).spawn()?;
    let (stdout, stderr) = drain_pipes(&mut child);
    Ok(Ran { status: child.wait()?, stdout, stderr })
}

/// A private depfile path for a caller that did not ask for one.
fn spare_depfile(env: &ConductorEnv) -> PathBuf {
    let tmp = env.present_value(names::TMPDIR).map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    tmp.join(format!("wz-cc-{}-{nanos:09}.d", std::process::id()))
}

/// Conservative allowlist of `-m*` flags known to never alter include search paths.
/// Multilib/ABI/endianness/arch flags (e.g. `-m32`, `-m64`, `-m16`, `-m31`, `-mabi=*`,
/// `-mbig-endian`, `-mfloat-abi=*`, `-mthumb`, `-mmusl`, `-march=*`) are kept.
fn m_flag_inert_for_search_dirs(word: &str) -> bool {
    matches!(
        word,
        "-mfma"
            | "-mpopcnt"
            | "-maes"
            | "-msha"
            | "-mpclmul"
            | "-mred-zone"
            | "-moutline-atomics"
            | "-mgeneral-regs-only"
            | "-mllvm"
    ) || word.starts_with("-mmacosx-version-min=")
        || word.starts_with("-mmacos-version-min=")
        || word.starts_with("-mtune=")
        || word.starts_with("-msse")
        || word.starts_with("-mavx")
        || word.starts_with("-mbmi")
        || word.starts_with("-mcrc")
        || word.starts_with("-mcmodel=")
        || word.starts_with("-mno-")
        || word.starts_with("-mframe-pointer=")
        || word.starts_with("-mbranch-protection=")
        || word.starts_with("-mretpoline")
}

/// The words of the search-list probe: the call's words without the source, forced
/// includes (`-include`, `-imacros`, which never alter search directories and would
/// force `-E -v` to preprocess whole preamble headers), and flags that never move a
/// search directory (`-D`, `-U`, `-O`, `-g`, `-W`, `-f*`, allowlisted search-inert
/// `-m*`, `-std=*`, `--param`, `-Qunused-arguments`, `-pipe`, `-pthread`, `-ansi`,
/// `-pedantic*`, `-w`, `-undef`, `-integrated-as`, `-no-integrated-as`;
/// `-Wl,`/`-Wp,`/`-Wa,` are already rejected by `read_cc_line`), so the files of one
/// build share a single `.ladder` memo per language and include-flag set.
fn ladder_words(line: &CcLine) -> Vec<String> {
    let mut words: Vec<String> = Vec::with_capacity(line.probe_words.len() + 8);
    let mut skipped = false;
    let mut i = 0usize;
    while i < line.probe_words.len() {
        let w = &line.probe_words[i];
        if !skipped && *w == line.source {
            skipped = true;
            i += 1;
            continue;
        }
        if matches!(w.as_str(), "-include" | "-imacros") {
            i += if line.probe_words.get(i + 1).is_some() { 2 } else { 1 };
            continue;
        }
        if (w.starts_with("-include") && !w.starts_with("-include-pch")) || w.starts_with("-imacros") {
            i += 1;
            continue;
        }
        if matches!(
            w.as_str(),
            "-isystem"
                | "-iquote"
                | "-idirafter"
                | "-isysroot"
                | "-iframework"
                | "-x"
                | "-target"
                | "-arch"
        ) {
            words.push(w.clone());
            if let Some(val) = line.probe_words.get(i + 1) {
                words.push(val.clone());
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if w == "--param" {
            i += if line.probe_words.get(i + 1).is_some() { 2 } else { 1 };
            continue;
        }
        if w.starts_with("-D")
            || w.starts_with("-U")
            || w.starts_with("-O")
            || w.starts_with("-g")
            || w.starts_with("-W")
            || w.starts_with("-f")
            || w.starts_with("-std=")
            || w.starts_with("--param=")
            || m_flag_inert_for_search_dirs(w)
            || matches!(
                w.as_str(),
                "-Qunused-arguments"
                    | "-pipe"
                    | "-pthread"
                    | "-ansi"
                    | "-pedantic"
                    | "-pedantic-errors"
                    | "-w"
                    | "-undef"
                    | "-integrated-as"
                    | "-no-integrated-as"
            )
        {
            i += 1;
            continue;
        }
        words.push(w.clone());
        i += 1;
    }
    words.extend(["-E", "-v", "-x", line.lang.x_word(), "-o", "/dev/null", "/dev/null"].map(String::from));
    words
}

/// The memo key of a search list: the compiler identity, the probe words, the
/// working directory (relative `-I` roots) and the probe-relevant environment.
fn ladder_memo_key(call: &CcCall, tool: &ToolPrint, words: &[String]) -> String {
    let mut keyer = Keyer::new(LADDER_MEMO_TAG, false);
    keyer.field("tool", &tool.text);
    keyer.field("real", call.real.as_os_str().as_encoded_bytes());
    for word in words {
        keyer.field("word", word);
    }
    keyer.field("cwd", call.cwd.as_os_str().as_encoded_bytes());
    fold_heard_env(&mut keyer, &call.env);
    keyer.finish().0.as_str().to_string()
}

/// Directories the compiler dropped as duplicates (their identity decides that).
fn duplicate_dirs(verbose: &str) -> impl Iterator<Item = &str> {
    verbose.lines().filter_map(|l| l.strip_prefix("ignoring duplicate directory \"")).map(|rest| rest.trim_end_matches('"'))
}

/// The memo sheet of a fresh search list. Every listed directory must be there,
/// every skipped one absent; their identity is what the list was made from.
fn sheet_from_ladder(verbose: &str, ladder: &SearchLadder, cwd: &Path, probe_started: SystemTime) -> Option<AnswerSheet> {
    let mut sheet = AnswerSheet::with_body(verbose.to_string());
    for rung in &ladder.rungs {
        let mark = sheet.witness(&cwd.join(&rung.dir), PeekGrain::Presence, probe_started).ok()?;
        if mark == "absent" || mark.ends_with("dangling") {
            return None;
        }
    }
    for gone in &ladder.missing {
        if sheet.witness(&cwd.join(gone), PeekGrain::Presence, probe_started).ok()? != "absent" {
            return None;
        }
    }
    for dup in duplicate_dirs(verbose) {
        sheet.witness(&cwd.join(dup), PeekGrain::Presence, probe_started).ok()?;
    }
    Some(sheet)
}

/// The search list of this compile, from `-E -v` with the same words (memoized).
fn fetch_ladder(call: &CcCall, tool: &ToolPrint, line: &CcLine) -> Result<SearchLadder, String> {
    let words = ladder_words(line);
    let key = ladder_memo_key(call, tool, &words);
    let shelf = answer_shelf_of(&call.env);
    if !reprobe_wanted(&call.env)
        && let Some(ladder) = recall_answer_sheet(&shelf, &key, LADDER_SHEET_KIND).and_then(|sheet| read_ladder(&sheet.body))
    {
        return Ok(ladder);
    }
    let probe_started = SystemTime::now();
    let mut cmd = Command::new(&call.real);
    cmd.args(&words);
    call.env.apply(&mut cmd);
    cmd.env("LC_ALL", "C").current_dir(&call.cwd);
    let out = tethered_output(&mut cmd, LADDER_WAIT).map_err(|e| format!("the search-list probe failed: {e}"))?;
    if !out.status.success() {
        return Err("the search-list probe failed".into());
    }
    let verbose = String::from_utf8_lossy(&out.stderr);
    let ladder = read_ladder(&verbose).ok_or_else(|| "no search list".to_string())?;
    if let Some(sheet) = sheet_from_ladder(&verbose, &ladder, &call.cwd, probe_started) {
        file_answer_sheet(&shelf, &key, LADDER_SHEET_KIND, &sheet);
    }
    Ok(ladder)
}

/// The state of a candidate path: `Some(false)` absent, `Some(true)` present, `None` dangling or unreadable.
fn presence(path: &Path) -> Option<bool> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(false),
        Err(_) => None,
        Ok(_) => std::fs::metadata(path).is_ok().then_some(true),
    }
}

enum DirDigestState {
    /// Directory is a symlink (ineligible for `dir:<blake3>` collapsing).
    Ineligible,
    /// Raw child entry names captured during `read_dir`, hashed lazily only when
    /// the directory reaches `DIR_COLLAPSE_THRESHOLD` absent shadow leaves.
    Pending(Vec<Vec<u8>>),
    /// Cached canonical BLAKE3 hex digest of the sorted raw child entry names.
    Ready(String),
}

enum DirState {
    /// `read_dir` returned `NotFound`: no child path under this directory exists.
    Missing,
    /// Directory cannot be cached safely (non-`NotFound` error, non-searchable dir,
    /// unreadable entry, canonicalize failure, or non-ASCII entry); fall back to `symlink_metadata`.
    Fallback,
    /// ASCII-lowercased directory entry leaf names, safe max child filename length
    /// computed from the directory's canonical path against `PATH_MAX` and `NAME_MAX`,
    /// and lazy BLAKE3 digest state for collapsing `>= DIR_COLLAPSE_THRESHOLD` absent
    /// shadow marks in a real non-symlink directory into one `dir:<digest>` ledger row.
    Entries { entries: HashSet<Vec<u8>>, max_name_len: usize, digest: DirDigestState },
}

fn dir_entry_key(bytes: &[u8]) -> Option<Vec<u8>> {
    if !bytes.is_ascii() {
        return None;
    }
    let mut lower = bytes.to_vec();
    lower.make_ascii_lowercase();
    Some(lower)
}

fn dir_contains(entries: &HashSet<Vec<u8>>, raw: &[u8]) -> Option<bool> {
    if !raw.is_ascii() {
        return None;
    }
    if raw.iter().any(|b| b.is_ascii_uppercase()) {
        let mut lower = raw.to_vec();
        lower.make_ascii_lowercase();
        Some(entries.contains(&lower))
    } else {
        Some(entries.contains(raw))
    }
}

fn lookup_dir_state(
    state: &DirState,
    path: &Path,
    raw_path: &[u8],
    file_bytes: &[u8],
) -> (Option<bool>, bool) {
    let path_max = usize::try_from(libc::PATH_MAX).unwrap_or(1024);
    match state {
        DirState::Missing => {
            if raw_path.len() >= path_max / 2 {
                return (presence(path), false);
            }
            (Some(false), false)
        }
        DirState::Fallback => (presence(path), false),
        DirState::Entries { entries, max_name_len, digest } => {
            if file_bytes.len() > *max_name_len {
                return (presence(path), false);
            }
            match dir_contains(entries, file_bytes) {
                Some(false) => (Some(false), !matches!(digest, DirDigestState::Ineligible)),
                // Confirm hits and non-ASCII lookups via `symlink_metadata` + `metadata` so
                // case-sensitive volumes, casefold/VirtioFS mounts, and symlinks stay exact.
                Some(true) | None => (presence(path), false),
            }
        }
    }
}

/// Returns `(canonical_len, known_real_dir)` for `dir` without invoking `canonicalize(dir)`
/// when `dir` is a clean non-symlink descendant of `raw_cwd` or an already-canonical
/// `canon_cwd`. `known_real_dir` is `Some(true)` only when `dir` itself was verified via
/// `symlink_metadata` as a non-symlink directory along that walk.
fn canonical_dir_len(dir: &Path, raw_cwd: Option<&Path>, canon_cwd: Option<&Path>) -> Option<(usize, Option<bool>)> {
    if let Some(base) = canon_cwd
        && let Some(rel) = dir.strip_prefix(base).ok().or_else(|| raw_cwd.and_then(|raw| dir.strip_prefix(raw).ok()))
    {
        let mut clean = true;
        let mut saw_normal = false;
        let mut cur = base.to_path_buf();
        for comp in rel.components() {
            match comp {
                std::path::Component::Normal(part) => {
                    cur.push(part);
                    match std::fs::symlink_metadata(&cur) {
                        Ok(meta) if !meta.file_type().is_symlink() && meta.is_dir() => {
                            saw_normal = true;
                        }
                        _ => {
                            clean = false;
                            break;
                        }
                    }
                }
                std::path::Component::CurDir => {}
                _ => {
                    clean = false;
                    break;
                }
            }
        }
        if clean {
            return Some((cur.as_os_str().as_encoded_bytes().len(), saw_normal.then_some(true)));
        }
    }
    std::fs::canonicalize(dir)
        .ok()
        .map(|c| (c.as_os_str().as_encoded_bytes().len(), None))
}

/// Per-TU directory-entry cache that avoids calling `symlink_metadata` for absent shadow
/// and `__has_include` candidate paths across include directories.
#[derive(Default)]
struct PresenceCache {
    dirs: HashMap<PathBuf, DirState>,
    cwd: Option<PathBuf>,
    canon_cwd: Option<Option<PathBuf>>,
    hot_dirs: Option<HashSet<PathBuf>>,
}

impl PresenceCache {
    fn for_probes(cwd: &Path, shadows: &[String], asked: &[String]) -> Self {
        let mut counts: HashMap<&Path, usize> = HashMap::new();
        for spot in shadows.iter().chain(asked.iter()) {
            if spot.is_empty() {
                continue;
            }
            if let Some(parent) = Path::new(spot).parent() {
                *counts.entry(parent).or_insert(0) += 1;
            }
        }
        let hot_dirs: HashSet<PathBuf> = counts
            .into_iter()
            .filter_map(|(parent, n)| {
                if n < PRESENCE_CACHE_LOAD_THRESHOLD {
                    return None;
                }
                let full_parent = if parent.as_os_str().is_empty() {
                    cwd.to_path_buf()
                } else {
                    cwd.join(parent)
                };
                (!full_parent.as_os_str().is_empty()).then_some(full_parent)
            })
            .collect();
        Self { dirs: HashMap::new(), cwd: Some(cwd.to_path_buf()), canon_cwd: None, hot_dirs: Some(hot_dirs) }
    }

    fn load_dir(dir: &Path, cwd: &Option<PathBuf>, canon_cwd: &mut Option<Option<PathBuf>>) -> DirState {
        let rd = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return DirState::Missing,
            Err(_) => return DirState::Fallback,
        };
        // `read_dir` only needs `r` permission whereas `lstat(dir/child)` also needs `x`.
        if std::fs::symlink_metadata(dir.join(".")).is_err() {
            return DirState::Fallback;
        }
        let canon = canon_cwd
            .get_or_insert_with(|| cwd.as_deref().and_then(|c| std::fs::canonicalize(c).ok()))
            .as_deref();
        let Some((canon_len, known_real_dir)) = canonical_dir_len(dir, cwd.as_deref(), canon) else {
            return DirState::Fallback;
        };
        let path_max = usize::try_from(libc::PATH_MAX).unwrap_or(1024);
        let max_name_len = path_max.saturating_sub(1).saturating_sub(canon_len.saturating_add(1)).min(255);
        let real_dir = known_real_dir.unwrap_or_else(|| {
            std::fs::symlink_metadata(dir).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
        });
        let mut entries = HashSet::new();
        let mut raw_names = Vec::new();
        for entry in rd {
            let Ok(entry) = entry else {
                return DirState::Fallback;
            };
            let name = entry.file_name();
            let raw = name.as_encoded_bytes();
            let Some(key) = dir_entry_key(raw) else {
                return DirState::Fallback;
            };
            if real_dir {
                raw_names.push(raw.to_vec());
            }
            entries.insert(key);
        }
        let digest = if real_dir {
            DirDigestState::Pending(raw_names)
        } else {
            DirDigestState::Ineligible
        };
        DirState::Entries { entries, max_name_len, digest }
    }

    fn presence(&mut self, path: &Path) -> Option<bool> {
        self.presence_and_dir_eligible(path).0
    }

    /// Returns `(present, dir_eligible_for_collapse)` without eagerly sorting or
    /// BLAKE3-hashing directory entries.
    fn presence_and_dir_eligible(&mut self, path: &Path) -> (Option<bool>, bool) {
        let raw_path = path.as_os_str().as_encoded_bytes();
        let path_max = usize::try_from(libc::PATH_MAX).unwrap_or(1024);
        if raw_path.ends_with(b"/") || raw_path.len() >= path_max.saturating_sub(1) {
            return (presence(path), false);
        }
        let (Some(parent), Some(file_name)) = (path.parent(), path.file_name()) else {
            return (presence(path), false);
        };
        let file_bytes = file_name.as_encoded_bytes();
        if parent.as_os_str().is_empty() || file_bytes.len() > 255 || file_bytes.contains(&0) {
            return (presence(path), false);
        }
        if let Some(ref hot) = self.hot_dirs
            && !hot.contains(parent)
        {
            return (presence(path), false);
        }
        if let Some(state) = self.dirs.get(parent) {
            return lookup_dir_state(state, path, raw_path, file_bytes);
        }
        let loaded = Self::load_dir(parent, &self.cwd, &mut self.canon_cwd);
        let result = lookup_dir_state(&loaded, path, raw_path, file_bytes);
        self.dirs.insert(parent.to_path_buf(), loaded);
        result
    }

    /// Lazily computes and caches the canonical BLAKE3 entry digest for `dir`
    /// once it reaches `DIR_COLLAPSE_THRESHOLD` absent shadow leaves.
    fn dir_digest(&mut self, dir: &Path) -> Option<&str> {
        let Some(DirState::Entries { digest, .. }) = self.dirs.get_mut(dir) else {
            return None;
        };
        if matches!(digest, DirDigestState::Pending(_))
            && let DirDigestState::Pending(mut raw) = std::mem::replace(digest, DirDigestState::Ineligible)
        {
            *digest = DirDigestState::Ready(hash_dir_entry_names(&mut raw));
        }
        match digest {
            DirDigestState::Ready(s) => Some(s.as_str()),
            DirDigestState::Ineligible | DirDigestState::Pending(_) => None,
        }
    }
}

/// Full Unix inode stamp used to validate a memoized header scan without re-reading it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeaderInodeStamp {
    dev: u64,
    ino: u64,
    len: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

impl HeaderInodeStamp {
    fn from_meta(meta: &std::fs::Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            len: meta.len(),
            mtime_sec: meta.mtime(),
            mtime_nsec: meta.mtime_nsec(),
            ctime_sec: meta.ctime(),
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HeaderMemo {
    stamp: HeaderInodeStamp,
    sha256: [u8; 32],
    tainted: bool,
    probes: Vec<String>,
}

fn stamp_time(sec: i64, nsec: i64) -> Option<SystemTime> {
    let nsec = u32::try_from(nsec).ok().filter(|&n| n < 1_000_000_000)?;
    if sec >= 0 {
        SystemTime::UNIX_EPOCH.checked_add(Duration::new(sec as u64, nsec))
    } else {
        SystemTime::UNIX_EPOCH
            .checked_sub(Duration::from_secs(sec.unsigned_abs()))?
            .checked_add(Duration::from_nanos(u64::from(nsec)))
    }
}

fn stamp_quiesced(stamp: HeaderInodeStamp, reference: SystemTime) -> bool {
    let guard = Duration::from_secs(HDR_MEMO_QUIESCE_SECS);
    let mtime_ok = stamp_time(stamp.mtime_sec, stamp.mtime_nsec)
        .and_then(|t| t.checked_add(guard))
        .is_some_and(|settled| settled < reference);
    let ctime_ok = stamp_time(stamp.ctime_sec, stamp.ctime_nsec)
        .and_then(|t| t.checked_add(guard))
        .is_some_and(|settled| settled < reference);
    mtime_ok && ctime_ok
}

fn encode_probe(probe: &IncludeProbe) -> String {
    let tag = if probe.quoted { 'q' } else { 'a' };
    let mut out = String::with_capacity(1 + probe.name.len());
    out.push(tag);
    out.push_str(&probe.name);
    out
}

fn decode_probe(raw: &str) -> Option<IncludeProbe> {
    let (quoted, name) = if let Some(name) = raw.strip_prefix('q') {
        (true, name)
    } else {
        let name = raw.strip_prefix('a')?;
        (false, name)
    };
    (!name.is_empty()).then(|| IncludeProbe { name: name.to_string(), quoted })
}

fn take_slice<'a>(buf: &'a [u8], pos: &mut usize, len: usize) -> Option<&'a [u8]> {
    let end = pos.checked_add(len)?;
    let slice = buf.get(*pos..end)?;
    *pos = end;
    Some(slice)
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let raw: [u8; 4] = take_slice(buf, pos, 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

fn read_u64_le(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let raw: [u8; 8] = take_slice(buf, pos, 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(raw))
}

fn read_i64_le(buf: &[u8], pos: &mut usize) -> Option<i64> {
    let raw: [u8; 8] = take_slice(buf, pos, 8)?.try_into().ok()?;
    Some(i64::from_le_bytes(raw))
}

fn encode_hdr_memo(memo: &HeaderMemo) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(HDR_MEMO_MAGIC.len() + 56 + 32 + 1 + 4);
    out.extend_from_slice(HDR_MEMO_MAGIC);
    out.extend_from_slice(&memo.stamp.dev.to_le_bytes());
    out.extend_from_slice(&memo.stamp.ino.to_le_bytes());
    out.extend_from_slice(&memo.stamp.len.to_le_bytes());
    out.extend_from_slice(&memo.stamp.mtime_sec.to_le_bytes());
    out.extend_from_slice(&memo.stamp.mtime_nsec.to_le_bytes());
    out.extend_from_slice(&memo.stamp.ctime_sec.to_le_bytes());
    out.extend_from_slice(&memo.stamp.ctime_nsec.to_le_bytes());
    out.extend_from_slice(&memo.sha256);
    out.push(u8::from(memo.tainted));
    out.extend_from_slice(&u32::try_from(memo.probes.len()).ok()?.to_le_bytes());
    for probe in &memo.probes {
        decode_probe(probe)?;
        out.extend_from_slice(&u32::try_from(probe.len()).ok()?.to_le_bytes());
        out.extend_from_slice(probe.as_bytes());
        if u64::try_from(out.len()).ok()? > HDR_MEMO_MAX_BYTES {
            return None;
        }
    }
    (u64::try_from(out.len()).ok()? <= HDR_MEMO_MAX_BYTES).then_some(out)
}

fn decode_hdr_memo(bytes: &[u8]) -> Option<HeaderMemo> {
    if u64::try_from(bytes.len()).ok()? > HDR_MEMO_MAX_BYTES {
        return None;
    }
    let mut pos = 0usize;
    if take_slice(bytes, &mut pos, HDR_MEMO_MAGIC.len())? != HDR_MEMO_MAGIC {
        return None;
    }
    let stamp = HeaderInodeStamp {
        dev: read_u64_le(bytes, &mut pos)?,
        ino: read_u64_le(bytes, &mut pos)?,
        len: read_u64_le(bytes, &mut pos)?,
        mtime_sec: read_i64_le(bytes, &mut pos)?,
        mtime_nsec: read_i64_le(bytes, &mut pos)?,
        ctime_sec: read_i64_le(bytes, &mut pos)?,
        ctime_nsec: read_i64_le(bytes, &mut pos)?,
    };
    let sha256: [u8; 32] = take_slice(bytes, &mut pos, 32)?.try_into().ok()?;
    let tainted = match *take_slice(bytes, &mut pos, 1)?.first()? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let probe_count = read_u32_le(bytes, &mut pos)? as usize;
    let remaining = bytes.len().saturating_sub(pos);
    let mut probes = Vec::with_capacity(probe_count.min(remaining / 5));
    for _ in 0..probe_count {
        let len = read_u32_le(bytes, &mut pos)? as usize;
        let raw = std::str::from_utf8(take_slice(bytes, &mut pos, len)?).ok()?;
        decode_probe(raw)?;
        probes.push(raw.to_string());
    }
    (pos == bytes.len()).then_some(HeaderMemo { stamp, sha256, tainted, probes })
}

fn hdr_memo_path(memo_root: &Path, header_path: &Path) -> PathBuf {
    let key = hash_of_bytes(header_path.as_os_str().as_encoded_bytes());
    memo_root.join(&key.as_str()[..2]).join(key.as_str())
}

/// Opens a regular file without following a final symlink or blocking on a FIFO,
/// skipping the two `fcntl(F_GETFL/F_SETFL)` syscalls of `open_unfollowed` since
/// regular files never return `EAGAIN` and `fstat().is_file()` rejects non-regular files.
fn open_regular_unfollowed(path: &Path) -> std::io::Result<(std::fs::File, std::fs::Metadata)> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a regular file"));
    }
    Ok((file, meta))
}

fn read_hdr_memo_at(path: &Path, expected: HeaderInodeStamp) -> Option<HeaderMemo> {
    let (file, meta) = open_regular_unfollowed(path).ok()?;
    // SAFETY: `geteuid` has no preconditions.
    if meta.uid() != unsafe { libc::geteuid() }
        || meta.mode() & 0o077 != 0
        || meta.len() > HDR_MEMO_MAX_BYTES
    {
        return None;
    }
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(HDR_MEMO_MAX_BYTES + 1).read_to_end(&mut bytes).ok()?;
    let memo = decode_hdr_memo(&bytes)?;
    (memo.stamp == expected).then_some(memo)
}

#[cfg(test)]
fn read_hdr_memo(memo_root: &Path, header_path: &Path, expected: HeaderInodeStamp) -> Option<HeaderMemo> {
    read_hdr_memo_at(&hdr_memo_path(memo_root, header_path), expected)
}

fn existing_memo_matches(path: &Path, expected_bytes: &[u8]) -> bool {
    let Ok((file, meta)) = open_regular_unfollowed(path) else { return false };
    // SAFETY: `geteuid` has no preconditions.
    if meta.uid() != unsafe { libc::geteuid() }
        || meta.mode() & 0o077 != 0
        || meta.len() != expected_bytes.len() as u64
    {
        return false;
    }
    let mut existing = Vec::with_capacity(expected_bytes.len());
    file.take(expected_bytes.len() as u64 + 1).read_to_end(&mut existing).is_ok()
        && existing == expected_bytes
}

/// Writes `memo` to `path`, creating its shard parent only once per `ensured_dirs`
/// set. When `check_existing` is true, skips rewriting if an owner-only regular file
/// with identical bytes already exists at `path`. Returns `true` if the file was written.
fn write_hdr_memo_cached(
    path: &Path,
    memo: &HeaderMemo,
    ensured_dirs: &mut HashSet<PathBuf>,
    check_existing: bool,
) -> bool {
    let Some(bytes) = encode_hdr_memo(memo) else { return false };
    if check_existing && existing_memo_matches(path, &bytes) {
        return false;
    }
    let Some(parent) = path.parent() else { return false };
    if !ensured_dirs.contains(parent) {
        if whizzler_depot::mint_owner_dirs(parent).is_err() {
            return false;
        }
        ensured_dirs.insert(parent.to_path_buf());
    }
    whizzler_depot::swap_in_owner_note(path, &bytes).is_ok()
}

#[cfg(test)]
fn write_hdr_memo(memo_root: &Path, header_path: &Path, memo: &HeaderMemo) {
    let mut ensured = HashSet::new();
    let _ = write_hdr_memo_cached(&hdr_memo_path(memo_root, header_path), memo, &mut ensured, false);
}

fn regular_quiesced_stamp(path: &Path, epoch: SystemTime) -> Option<HeaderInodeStamp> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return None;
    }
    let stamp = HeaderInodeStamp::from_meta(&meta);
    stamp_quiesced(stamp, epoch).then_some(stamp)
}

/// Classifies an object as `Shared` or `Exact` and ingests it directly from disk in a
/// single pass via `put_file_digest_with_clean_check` / `put_file_digest` without
/// double-hashing or heap-buffering the whole `.o`.
fn select_shelf_and_store(
    depot: &Depot,
    masks: &PathMasks,
    object_path: &Path,
    stderr: &[u8],
    depfile: Option<&[u8]>,
    debug_embeds_cwd: bool,
) -> Result<(ShelfKind, PutReceipt), String> {
    if (debug_embeds_cwd && !masks.marks().is_empty())
        || masks.mentioned_in(stderr)
        || depfile.is_some_and(|d| masks.mentioned_in(d))
    {
        let receipt = depot.put_file_digest(object_path).map_err(|e| e.to_string())?;
        return Ok((ShelfKind::Exact, receipt));
    }
    let needles: Vec<&[u8]> = masks.marks().iter().map(String::as_bytes).collect();
    let (receipt, clean) = depot
        .put_file_digest_with_clean_check(object_path, &needles)
        .map_err(|e| e.to_string())?;
    let kind = if clean { ShelfKind::Shared } else { ShelfKind::Exact };
    Ok((kind, receipt))
}

/// Stores a successful compile (§2.2 items 4-5). `Err` says why nothing was stored.
fn shelve(call: &CcCall, ready: &Readied, depot: &Depot, ran: &Ran, own_depfile: Option<&Path>, before: Option<(u64, u64, u64, i64, i64)>, compile_ms: u64) -> Result<ShelfKind, String> {
    let line = &ready.line;
    let cwd = &call.cwd;
    if !ran.stdout.is_empty() {
        return Err("the compiler wrote to stdout".into());
    }
    if own_depfile.is_some() && (memchr::memmem::find(&ran.stderr, b"-MD").is_some() || memchr::memmem::find(&ran.stderr, b"-MF").is_some()) {
        return Err("stderr mentions the added depfile flags".into());
    }
    if !ready.debug_remaps.flags.is_empty() && memchr::memmem::find(&ran.stderr, b"-fdebug-prefix-map").is_some() {
        return Err("stderr mentions the added debug-prefix-map flags".into());
    }
    let object_path = cwd.join(&line.object);
    let obj_meta = std::fs::symlink_metadata(&object_path).map_err(|_| "the compile wrote no object".to_string())?;
    if !obj_meta.is_file() || before == Some(meta_print(&obj_meta)) {
        return Err("the object did not change on disk".into());
    }
    let caller_depfile = match &line.depfile {
        Some(mf) => Some(std::fs::read(cwd.join(mf)).map_err(|_| "the depfile was not written".to_string())?),
        None => None,
    };
    let own_depfile_bytes = match own_depfile {
        Some(own) => Some(std::fs::read(own).map_err(|_| "the compiler wrote no depfile".to_string())?),
        None => None,
    };
    let dep_bytes = match (own_depfile_bytes.as_deref(), caller_depfile.as_deref()) {
        (Some(bytes), _) => Some(bytes),
        (None, Some(bytes)) => Some(bytes),
        (None, None) if line.lang == CcLang::Asm => None,
        (None, None) => return Err("no depfile".into()),
    };
    let source_meta = std::fs::metadata(cwd.join(&line.source)).map_err(|e| e.to_string())?;
    if !whizzler_depot::has_quiesced(&source_meta, ready.epoch) {
        return Err("the source changed during the compile".into());
    }
    let dep_text = dep_bytes.map(|b| String::from_utf8_lossy(b).into_owned()).unwrap_or_default();
    let mut records: Vec<(String, String)> = Vec::new();
    let mut headers = Vec::new();
    let mut probes = ready.probes.clone();
    let hdr_memo_root = depot.root().join(HDR_MEMO_DIR);
    let verify_reads = whizzler_depot::verify_on_read_requested();
    let mut sealed_parent_cache: HashMap<PathBuf, bool> = HashMap::new();
    let mut ensured_memo_dirs: HashSet<PathBuf> = HashSet::new();
    for input in depfile_inputs(&dep_text) {
        if input == line.source || cwd.join(&input) == cwd.join(&line.source) {
            continue;
        }
        if [".gch", ".pch", ".pcm"].iter().any(|ext| input.ends_with(ext)) {
            return Err(format!("{input} is a precompiled header"));
        }
        let real = cwd.join(&input);
        let sealed = is_sealed_header_cached(&real, &ready.tool.sdk_roots, &mut sealed_parent_cache);
        if !sealed {
            let before_meta = std::fs::symlink_metadata(&real).ok();
            let before_regular = before_meta
                .as_ref()
                .is_some_and(|m| !m.file_type().is_symlink() && m.file_type().is_file());
            if before_regular
                && let Some(ref meta) = before_meta
                && !whizzler_depot::has_quiesced(meta, ready.epoch)
            {
                return Err(format!("{input} changed during the compile"));
            }
            let before_stamp = if before_regular
                && let Some(ref meta) = before_meta
                && meta.len() > HDR_MEMO_MIN_BYTES
            {
                let stamp = HeaderInodeStamp::from_meta(meta);
                stamp_quiesced(stamp, ready.epoch).then_some(stamp)
            } else {
                None
            };
            let memo_path = before_stamp.map(|_| hdr_memo_path(&hdr_memo_root, &real));
            let memo_hit = if !verify_reads
                && let Some(stamp) = before_stamp
                && let Some(ref path) = memo_path
            {
                read_hdr_memo_at(path, stamp)
            } else {
                None
            };
            if let Some(ref memo) = memo_hit
                && !memo.tainted
                && let Some(decoded_probes) = memo
                    .probes
                    .iter()
                    .map(|p| decode_probe(p))
                    .collect::<Option<Vec<_>>>()
            {
                probes.extend(decoded_probes);
                records.push((input.clone(), HexKey::from_digest(&memo.sha256).as_str().to_string()));
            } else {
                let memo_was_tainted = memo_hit.as_ref().is_some_and(|m| m.tainted);
                let bytes = std::fs::read(&real).map_err(|e| format!("cannot read {input}: {e}"))?;
                if let Some(taint) = text_taint(&bytes, false) {
                    if !memo_was_tainted
                        && let Some(stamp) = before_stamp
                        && let Some(ref path) = memo_path
                        && regular_quiesced_stamp(&real, ready.epoch) == Some(stamp)
                    {
                        write_hdr_memo_cached(
                            path,
                            &HeaderMemo { stamp, sha256: [0u8; 32], tainted: true, probes: Vec::new() },
                            &mut ensured_memo_dirs,
                            verify_reads,
                        );
                    }
                    return Err(format!("{input} uses {taint}"));
                }
                let hdr_probes = include_probes(&bytes).map_err(|e| format!("{input}: {e}"))?;
                let after_link_meta = std::fs::symlink_metadata(&real).map_err(|e| e.to_string())?;
                let after_regular = !after_link_meta.file_type().is_symlink() && after_link_meta.file_type().is_file();
                let after_quiesced = if after_regular {
                    whizzler_depot::has_quiesced(&after_link_meta, ready.epoch)
                } else {
                    let meta = std::fs::metadata(&real).map_err(|e| e.to_string())?;
                    whizzler_depot::has_quiesced(&meta, ready.epoch)
                };
                if !after_quiesced {
                    return Err(format!("{input} changed during the compile"));
                }
                let sha = hash_of_bytes(&bytes);
                if after_regular
                    && let Some(stamp) = before_stamp
                    && let Some(ref path) = memo_path
                    && HeaderInodeStamp::from_meta(&after_link_meta) == stamp
                {
                    let encoded_probes = hdr_probes.iter().map(encode_probe).collect();
                    write_hdr_memo_cached(
                        path,
                        &HeaderMemo { stamp, sha256: sha.digest(), tainted: false, probes: encoded_probes },
                        &mut ensured_memo_dirs,
                        verify_reads,
                    );
                }
                probes.extend(hdr_probes);
                records.push((input.clone(), sha.as_str().to_string()));
            }
        }
        headers.push(HeaderSeen { path: input, sealed });
    }
    probes.sort();
    probes.dedup();
    if line.lang != CcLang::Asm {
        let ladder = fetch_ladder(call, &ready.tool, line)?;
        if let Some(lost) = headers.iter().find(|h| !header_placed(&h.path, &ladder, &line.source)) {
            return Err(format!("cannot tell how {} was found", lost.path));
        }
        let mut sealed_dirs: Vec<String> = ladder
            .rungs
            .iter()
            .filter(|rung| is_sealed_dir_cached(Path::new(&rung.dir), &ready.tool.sdk_roots, &mut sealed_parent_cache))
            .map(|rung| rung.dir.clone())
            .collect();
        for missing_dir in &ladder.missing {
            if is_sealed_missing_dir(Path::new(missing_dir), &ready.tool.sdk_roots, &mut sealed_parent_cache) {
                sealed_dirs.push(missing_dir.clone());
            }
        }
        let facts = ShadowFacts {
            ladder: &ladder,
            roots: &line.roots,
            source: &line.source,
            headers: &headers,
            probes: &probes,
            sealed_dirs: &sealed_dirs,
        };
        let mut collapsed = collapsed_shadow_marks(&facts, cwd);
        for forced in &line.forced {
            collapsed.leaf_shadows.push(format!("{forced}.gch"));
            collapsed.leaf_shadows.push(format!("{forced}.pch"));
        }
        if ready.tool.gnu {
            collapsed.leaf_shadows.extend(headers.iter().filter(|h| !h.sealed).map(|h| format!("{}.gch", h.path)));
        }
        let mut presence_cache = PresenceCache::for_probes(cwd, &collapsed.leaf_shadows, &collapsed.leaf_asked);
        let mut dir_absent: HashMap<String, (PathBuf, Vec<String>)> = HashMap::new();
        for spot in collapsed.leaf_shadows {
            let full = cwd.join(&spot);
            let (present, eligible) = presence_cache.presence_and_dir_eligible(&full);
            match present {
                Some(false) => {
                    if !spot.contains(MASK_MARK)
                        && eligible
                        && let Some(parent) = full.parent()
                        && let Some(dir_mark) = dir_mark_for_shadow_leaf(&spot)
                        && !dir_mark.contains(MASK_MARK)
                    {
                        let entry = dir_absent
                            .entry(dir_mark)
                            .or_insert_with(|| (parent.to_path_buf(), Vec::new()));
                        if entry.1.len() < DIR_COLLAPSE_THRESHOLD && !entry.1.contains(&spot) {
                            entry.1.push(spot);
                        }
                    } else {
                        records.push((spot, ABSENT.into()));
                    }
                }
                Some(true) => {} // exists and was not used: it cannot shadow
                None => return Err(format!("{spot} is a dangling link")),
            }
        }
        let mut collapsed_dirs: HashSet<String> = HashSet::new();
        for (dir_mark, (parent, spots)) in dir_absent {
            if spots.len() >= DIR_COLLAPSE_THRESHOLD
                && let Some(digest) = presence_cache.dir_digest(&parent)
            {
                records.push((dir_mark.clone(), format!("{DIR_ENTRIES_PREFIX}{digest}")));
                collapsed_dirs.insert(dir_mark);
            } else {
                for spot in spots {
                    records.push((spot, ABSENT.into()));
                }
            }
        }
        for prefix in collapsed.absent_prefixes {
            if !prefix.contains(MASK_MARK)
                && let Some(parent_mark) = dir_mark_for_shadow_leaf(&prefix)
                && collapsed_dirs.contains(&parent_mark)
            {
                continue;
            }
            records.push((prefix, ABSENT.into()));
        }
        for spot in collapsed.leaf_asked {
            match presence_cache.presence(&cwd.join(&spot)) {
                Some(false) => records.push((spot, ABSENT.into())),
                Some(true) => records.push((spot, PRESENT.into())),
                None => return Err(format!("{spot} is a dangling link")),
            }
        }
    }
    records.sort();
    records.dedup();
    if records.len() > RECORD_LIMIT_COUNT {
        return Err("too many input records".into());
    }
    if let Some((path, _)) = records.iter().find(|(p, _)| p.contains(MASK_MARK)) {
        return Err(format!("{path} contains {MASK_MARK}"));
    }
    let (kind, receipt) = select_shelf_and_store(
        depot,
        &ready.masks,
        &object_path,
        &ran.stderr,
        caller_depfile.as_deref(),
        embeds_debug_comp_dir(line) && ready.debug_remaps.flags.is_empty(),
    )?;
    let mut inputs = Vec::with_capacity(records.len());
    for (path, value) in records {
        let shaped = match kind {
            ShelfKind::Shared => ready.masks.mask(&path)?,
            ShelfKind::Exact => path,
        };
        inputs.push((shaped, value));
    }
    let record = UnitRecord {
        label: line.source.clone(),
        created_secs: whizzler_depot::unix_now(),
        compile_ms,
        inputs,
        env: Vec::new(),
        outputs: vec![UnitOutput { rel_path: OBJECT_LEAF.into(), key: receipt.key, size: receipt.size, executable: false }],
        depinfo: match &caller_depfile {
            Some(bytes) => Some((DEPFILE_LEAF.into(), depot.payload_from(bytes).map_err(|e| e.to_string())?)),
            None => None,
        },
        stderr: depot.payload_from(&ran.stderr).map_err(|e| e.to_string())?,
        stdout: Payload::Empty,
    };
    match depot.write_unit_unsynced(&ready.keys.of(kind), &variant_key(&record.inputs, &[]), &record).map_err(|e| e.to_string())? {
        WriteOutcome::Written => Ok(kind),
        WriteOutcome::SkippedBusy => Err("another writer holds the entry".into()),
    }
}

fn emit(streams: &mut CcStreams<'_>, stdout: &[u8], stderr: &[u8]) {
    if !stdout.is_empty() {
        let _ = streams.out.write_all(stdout);
        let _ = streams.out.flush();
    }
    if !stderr.is_empty() {
        let _ = streams.err.write_all(stderr);
        let _ = streams.err.flush();
    }
}

/// Runs one call through the built-in cache. Nothing but the compiler's own output
/// (or a hit's recorded output) is written to `streams`.
pub fn drive_cached(call: &CcCall, depot: &Depot, streams: &mut CcStreams<'_>) -> CcOutcome {
    drive_cached_with_line(call, None, depot, streams)
}

/// Like [`drive_cached`], reusing a pre-parsed `CcLine` when the caller already ran `read_cc_line`.
pub(crate) fn drive_cached_with_line(
    call: &CcCall,
    preparsed: Option<CcLine>,
    depot: &Depot,
    streams: &mut CcStreams<'_>,
) -> CcOutcome {
    let ready = match ready_call(call, preparsed) {
        Ok(ready) => ready,
        Err(why) => return CcOutcome::Passthrough(why),
    };
    let file = ready.line.source.clone();
    let start_us = crate::session::epoch_micros();
    if let Some((kind, found)) = seek_entry(depot, &ready, &call.cwd)
        && let Ok(stderr) = bring_back(depot, &found, &ready.line, &call.cwd)
    {
        emit(streams, &[], &stderr);
        return CcOutcome::Hit { file, kind, start_us, end_us: crate::session::epoch_micros(), identity: ready.identity };
    }
    let before = file_print(&call.cwd.join(&ready.line.object));
    let own_depfile = (ready.line.depfile.is_none() && ready.line.lang != CcLang::Asm).then(|| spare_depfile(&call.env));
    let mut extra = ready.debug_remaps.flags.clone();
    if let Some(path) = &own_depfile {
        extra.extend(["-MD".into(), "-MF".into(), path.clone().into_os_string()]);
    }
    let started = std::time::Instant::now();
    let ran = match spawn_true_compiler(call, &extra) {
        Ok(ran) => ran,
        Err(e) => return CcOutcome::Passthrough(format!("cannot run the compiler: {e}")),
    };
    if !ran.status.success()
        && !ready.debug_remaps.flags.is_empty()
        && memchr::memmem::find(&ran.stderr, b"-fdebug-prefix-map").is_some()
    {
        if let Some(path) = &own_depfile {
            let _ = std::fs::remove_file(path);
        }
        return CcOutcome::Passthrough("compiler rejected injected -fdebug-prefix-map".into());
    }
    let compile_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    emit(streams, &ran.stdout, &ran.stderr);
    let code = RunCode::from_child_exit(ran.status);
    let stored = if ran.status.success() {
        shelve(call, &ready, depot, &ran, own_depfile.as_deref(), before, compile_ms)
    } else {
        Err(format!("the compiler exited with {}", code.0))
    };
    if let Some(path) = &own_depfile {
        let _ = std::fs::remove_file(path);
    }
    CcOutcome::Compiled { file, code, stored, start_us, end_us: crate::session::epoch_micros(), identity: ready.identity }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory for one test, by its canonical path.
    fn bench_dir(tag: &str) -> PathBuf {
        let tmp = std::env::temp_dir().canonicalize().expect("canonical temp dir");
        let dir = tmp.join(format!("wz-cc-bench-{}-{tag}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clear bench dir");
        }
        std::fs::create_dir(&dir).expect("bench dir");
        dir
    }

    #[test]
    fn nativecc_search_list_probe_ignores_macro_definitions() {
        let line = |defines: &[&str]| {
            let mut args: Vec<OsString> = ["-O2", "-Iinc", "-isystem", "sys"].iter().map(OsString::from).collect();
            args.extend(defines.iter().map(OsString::from));
            args.extend(["-c", "f0.c", "-o", "f0.o"].iter().map(OsString::from));
            read_cc_line("cc", &args).unwrap()
        };
        let plain = ladder_words(&line(&[]));
        assert_eq!(
            ladder_words(&line(&[
                "-DNCC_VAL=1",
                "-UOLD",
                "-D",
                "SPLIT=2",
                "-O3",
                "-gdwarf-4",
                "-Wall",
                "-Wno-unused",
                "-fPIC",
                "-fno-strict-aliasing",
                "-mtune=apple-m1",
                "-maes",
                "-msha",
                "-mno-red-zone",
                "-moutline-atomics",
                "-mbranch-protection=standard",
                "-mmacosx-version-min=11.0",
                "-mmacos-version-min=14.0",
                "-std=c11",
                "-pipe",
                "-pthread",
                "-ansi",
                "-pedantic",
                "-Qunused-arguments",
                "--param",
                "inline-unit-growth=100",
                "--param=max-inline-insns-single=400",
            ])),
            plain
        );
        // Non-allowlisted `-m*` (multilib/ABI/endianness/arch), `-nostdinc`, and `-stdlib=*` remain.
        let kept = ladder_words(&line(&[
            "-m32",
            "-m16",
            "-m31",
            "-mbig-endian",
            "-mfloat-abi=hard",
            "-mthumb",
            "-mmusl",
            "-march=armv8-a+crypto",
            "-nostdinc",
            "-stdlib=libc++",
        ]));
        for flag in ["-m32", "-m16", "-m31", "-mbig-endian", "-mfloat-abi=hard", "-mthumb", "-mmusl", "-march=armv8-a+crypto", "-nostdinc", "-stdlib=libc++"] {
            assert!(kept.iter().any(|w| w == flag), "{flag} missing from {kept:?}");
        }
        assert!(plain.iter().any(|w| w == "-Iinc") && plain.iter().any(|w| w == "sys"), "{plain:?}");
        assert!(!plain.iter().any(|w| w == "f0.c"));
    }

    #[test]
    fn nativecc_ladder_words_strips_include_and_imacros_separated_and_joined() {
        let parsed = read_cc_line(
            "cc",
            &["-Iinc", "-include", "preamble.h", "-imacros", "defs.h", "-includeglued.h", "-imacrosglued.h", "-c", "tu.c", "-o", "tu.o"]
                .map(OsString::from),
        )
        .unwrap();
        let stripped = ladder_words(&parsed);
        assert!(stripped.iter().any(|w| w == "-Iinc"), "{stripped:?}");
        for drop in ["-include", "preamble.h", "-imacros", "defs.h", "glued.h"] {
            assert!(!stripped.iter().any(|w| w == drop), "{drop} leaked into {stripped:?}");
        }
        // Also cover joined `-include...` / `-imacros...` spellings passed directly in `probe_words`.
        let mut joined = parsed;
        joined.probe_words = ["-Iinc", "-includepre.h", "-imacrosmac.h", "tu.c"].map(String::from).to_vec();
        let stripped_joined = ladder_words(&joined);
        assert_eq!(stripped_joined, vec!["-Iinc", "-E", "-v", "-x", "c", "-o", "/dev/null", "/dev/null"]);
    }

    #[test]
    fn nativecc_presence_cache_lazy_dir_digest_matches_eager_hash() {
        let dir = bench_dir("presence-lazy-digest");
        let real_dir = dir.join("hot");
        let link_dir = dir.join("link");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();
        for name in ["alpha.h", "MixedCase.h", "gamma.h"] {
            std::fs::write(real_dir.join(name), b"").unwrap();
        }
        let shadows = vec![
            "hot/a.h".to_string(),
            "hot/b.h".to_string(),
            "hot/c.h".to_string(),
            "hot/d.h".to_string(),
            "link/a.h".to_string(),
            "link/b.h".to_string(),
            "link/c.h".to_string(),
            "link/d.h".to_string(),
        ];
        let mut cache = PresenceCache::for_probes(&dir, &shadows, &[]);
        assert!(cache.canon_cwd.is_none(), "for_probes must not eagerly canonicalize cwd");
        assert_eq!(cache.presence_and_dir_eligible(&real_dir.join("a.h")), (Some(false), true));
        assert!(
            matches!(cache.dirs.get(&real_dir), Some(DirState::Entries { digest: DirDigestState::Pending(_), .. })),
            "load_dir must defer sorting and BLAKE3 hashing"
        );
        let eager = dir_entries_digest(&real_dir).expect("eager digest");
        let lazy = cache.dir_digest(&real_dir).expect("lazy digest").to_string();
        assert_eq!(lazy, eager);
        assert!(
            matches!(cache.dirs.get(&real_dir), Some(DirState::Entries { digest: DirDigestState::Ready(d), .. }) if d == &eager),
            "computed digest must be cached"
        );
        assert_eq!(cache.dir_digest(&real_dir), Some(eager.as_str()));
        assert_eq!(cache.presence_and_dir_eligible(&link_dir.join("a.h")), (Some(false), false));
        assert_eq!(cache.dir_digest(&link_dir), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_embeds_debug_comp_dir_detects_unremapped_debug_flags() {
        let parse = |words: &str| {
            let args: Vec<OsString> = words.split_whitespace().map(OsString::from).collect();
            read_cc_line("cc", &args).unwrap()
        };
        assert!(!embeds_debug_comp_dir(&parse("-O2 -c a.c -o a.o")));
        assert!(embeds_debug_comp_dir(&parse("-O2 -g -c a.c -o a.o")));
        assert!(embeds_debug_comp_dir(&parse("-O2 -g -gdwarf-2 -c a.c -o a.o")));
        assert!(embeds_debug_comp_dir(&parse("-O2 -gline-tables-only -c a.c -o a.o")));
        assert!(!embeds_debug_comp_dir(&parse("-O2 -g -g0 -c a.c -o a.o")));
        assert!(!embeds_debug_comp_dir(&parse("-O2 -g -ggdb0 -c a.c -o a.o")));
        assert!(!embeds_debug_comp_dir(&parse("-O2 -g -fdebug-prefix-map=/work=. -c a.c -o a.o")));
        assert!(!embeds_debug_comp_dir(&parse("-O2 -g -ffile-prefix-map=/work=. -c a.c -o a.o")));
        assert!(!embeds_debug_comp_dir(&parse("-O2 -g -fdebug-compilation-dir=. -c a.c -o a.o")));
        assert!(!embeds_debug_comp_dir(&parse("-O2 -g -ffile-compilation-dir=. -c a.c -o a.o")));
        assert!(!embeds_debug_comp_dir(&parse("-g -c a.s -o a.o")));
    }

    #[test]
    fn nativecc_records_check_hashes_absence_and_presence() {
        let dir = bench_dir("records");
        std::fs::write(dir.join("h.h"), b"int x;\n").unwrap();
        let masks = PathMasks::new(&dir, None, None);
        let sha = digest_file(&dir.join("h.h")).unwrap().0.as_str().to_string();
        let records = vec![("h.h".to_string(), sha), ("shadow/h.h".to_string(), ABSENT.into()), ("h.h".to_string(), PRESENT.into())];
        assert!(records_hold(&records, &masks, &dir));
        std::fs::create_dir_all(dir.join("shadow")).unwrap();
        std::fs::write(dir.join("shadow/h.h"), b"int y;\n").unwrap();
        assert!(!records_hold(&records, &masks, &dir), "a new shadowing header misses");
        std::fs::remove_file(dir.join("shadow/h.h")).unwrap();
        std::fs::write(dir.join("h.h"), b"int z;\n").unwrap();
        assert!(!records_hold(&records, &masks, &dir), "a changed header misses");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_presence_cache_matches_symlink_metadata() {
        let dir = bench_dir("presence-cache");
        let inc = dir.join("inc");
        let missing = dir.join("missing");
        let file_parent = dir.join("not-a-dir");
        std::fs::create_dir_all(&inc).unwrap();
        let target = inc.join("Foo.h");
        std::fs::write(&target, b"int foo;\n").unwrap();
        std::fs::write(&file_parent, b"plain file\n").unwrap();
        std::os::unix::fs::symlink(&target, inc.join("live_link.h")).unwrap();
        std::os::unix::fs::symlink(dir.join("nowhere.h"), inc.join("dangling_link.h")).unwrap();

        let non_ascii_dir = dir.join("unicode");
        std::fs::create_dir_all(&non_ascii_dir).unwrap();
        std::fs::write(non_ascii_dir.join("café.h"), b"int cafe;\n").unwrap();

        let mut trailing_slash = inc.as_os_str().to_os_string();
        trailing_slash.push("/");

        let mut cache = PresenceCache::default();
        let probes = [
            missing.join("a.h"),
            missing.join("b.h"),
            inc.join("Foo.h"),
            inc.join("foo.h"),
            inc.join("FOO.H"),
            inc.join("absent.h"),
            inc.join("live_link.h"),
            inc.join("dangling_link.h"),
            file_parent.join("child.h"),
            non_ascii_dir.join("café.h"),
            non_ascii_dir.join("CAFÉ.h"),
            non_ascii_dir.join("missing.h"),
            PathBuf::from(trailing_slash),
        ];
        for probe in &probes {
            assert_eq!(cache.presence(probe), presence(probe), "mismatch for {}", probe.display());
        }

        assert!(matches!(cache.dirs.get(&missing), Some(DirState::Missing)));
        assert!(matches!(cache.dirs.get(&inc), Some(DirState::Entries { .. })));
        assert!(matches!(cache.dirs.get(&file_parent), Some(DirState::Fallback)));
        assert!(matches!(cache.dirs.get(&non_ascii_dir), Some(DirState::Fallback)));

        if let Some(DirState::Entries { entries, .. }) = cache.dirs.get(&inc) {
            assert_eq!(dir_contains(entries, b"foo.h"), Some(true));
            assert_eq!(dir_contains(entries, b"FOO.H"), Some(true));
            assert_eq!(dir_contains(entries, b"absent.h"), Some(false));
            assert_eq!(dir_contains(entries, "café.h".as_bytes()), None);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn drive_quietly(call: &CcCall, depot: &Depot) -> CcOutcome {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        drive_cached(call, depot, &mut CcStreams { out: &mut out, err: &mut err })
    }

    /// The real compiler on this host, if any (`cc` on PATH outside alias dirs).
    fn host_cc(env: &ConductorEnv) -> Option<PathBuf> {
        let me = std::env::current_exe().ok()?;
        crate::nativecc::alias::seek_real_tool("cc", env, &me)
    }

    #[test]
    fn nativecc_real_compile_misses_then_hits() {
        let mut env = ConductorEnv::inherit();
        for name in crate::nativecc::screen::UNSEEN_COMPILER_VARS {
            env.remove(name);
        }
        env.remove(names::OUT_DIR);
        if cfg!(target_os = "macos") && env.get(names::SDKROOT).is_none() {
            let sdk = Path::new("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk");
            if sdk.is_dir() {
                env.set(names::SDKROOT, sdk.as_os_str());
            }
        }
        let Some(real) = host_cc(&env) else {
            eprintln!("skipped: no C compiler on PATH");
            return;
        };
        let dir = bench_dir("compile");
        // Probe answers go to a scratch home, never the user's.
        env.set(names::HOME, dir.join("home").as_os_str());
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("inc")).unwrap();
        std::fs::write(dir.join("inc/val.h"), b"#define WZ_VAL 41\n").unwrap();
        std::fs::write(dir.join("src/a.c"), b"#include \"val.h\"\nint wz_answer(void) { return WZ_VAL + 1; }\n").unwrap();
        // Inputs must be settled before the compile starts.
        std::thread::sleep(Duration::from_millis(1100));
        let depot_root = dir.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::natives_at(&depot_root);
        let call = |args: &str| CcCall {
            driver: "cc".into(),
            real: real.clone(),
            args: args.split_whitespace().map(OsString::from).collect(),
            env: env.clone(),
            cwd: dir.clone(),
            stderr_tty: false,
        };
        let words = "-O1 -Iinc -c src/a.c -o out/a.o";
        std::fs::create_dir_all(dir.join("out")).unwrap();
        match drive_quietly(&call(words), &depot) {
            CcOutcome::Compiled { code, stored, .. } => {
                assert_eq!(code, RunCode::OK);
                if let Err(why) = &stored {
                    eprintln!("skipped: the host compile was not stored ({why})");
                    return;
                }
            }
            other => panic!("first run: {other:?}"),
        }
        let first = std::fs::read(dir.join("out/a.o")).unwrap();
        std::fs::remove_file(dir.join("out/a.o")).unwrap();
        match drive_quietly(&call(words), &depot) {
            CcOutcome::Hit { .. } => {}
            other => panic!("second run: {other:?}"),
        }
        assert_eq!(std::fs::read(dir.join("out/a.o")).unwrap(), first);
        // An object left zero-filled at the right size (an unflushed write and a crash) is
        // never restored: the call compiles again and the object is right.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let key = whizzler_depot::hash_of_bytes(&first);
            let bare = depot.bare_path(&key);
            std::fs::set_permissions(&bare, std::fs::Permissions::from_mode(0o644)).unwrap();
            std::fs::write(&bare, vec![0u8; first.len()]).unwrap();
            std::fs::remove_file(dir.join("out/a.o")).unwrap();
            assert!(matches!(drive_quietly(&call(words), &depot), CcOutcome::Compiled { .. }), "a damaged object is not a hit");
            assert_eq!(std::fs::read(dir.join("out/a.o")).unwrap(), first);
            assert!(matches!(drive_quietly(&call(words), &depot), CcOutcome::Hit { .. }), "stored again");
            assert_eq!(std::fs::read(dir.join("out/a.o")).unwrap(), first);
        }
        // A header that would shadow inc/val.h from the source's directory makes it miss.
        std::fs::write(dir.join("src/val.h"), b"#define WZ_VAL 1\n").unwrap();
        std::thread::sleep(Duration::from_millis(1100));
        assert!(matches!(drive_quietly(&call(words), &depot), CcOutcome::Compiled { .. }));
        // Uncacheable calls are handed back untouched.
        assert!(matches!(drive_quietly(&call("-E src/a.c -o out/a.i"), &depot), CcOutcome::Passthrough(_)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_header_memo_round_trips_and_rejects_corrupt_entries() {
        let stamp = HeaderInodeStamp {
            dev: 7,
            ino: 42,
            len: 128,
            mtime_sec: 1_700_000_000,
            mtime_nsec: 123,
            ctime_sec: 1_700_000_000,
            ctime_nsec: 456,
        };
        let probes = vec![
            encode_probe(&IncludeProbe { name: "local.h".into(), quoted: true }),
            encode_probe(&IncludeProbe { name: "sys/opt.h".into(), quoted: false }),
        ];
        let memo = HeaderMemo { stamp, sha256: [0xab; 32], tainted: false, probes };
        let encoded = encode_hdr_memo(&memo).expect("encode memo");
        assert!(encoded.starts_with(b"WZHM\x01\0\0\0"));
        assert_eq!(decode_hdr_memo(&encoded), Some(memo.clone()));

        let tainted = HeaderMemo { stamp, sha256: [0; 32], tainted: true, probes: Vec::new() };
        let encoded_tainted = encode_hdr_memo(&tainted).expect("encode tainted memo");
        assert_eq!(decode_hdr_memo(&encoded_tainted), Some(tainted));

        let mut bad_magic = encoded.clone();
        bad_magic[0] = b'X';
        assert_eq!(decode_hdr_memo(&bad_magic), None);

        let mut trailing = encoded.clone();
        trailing.push(0);
        assert_eq!(decode_hdr_memo(&trailing), None);

        assert_eq!(decode_hdr_memo(&encoded[..encoded.len() - 1]), None);

        let mut bad_taint = encoded.clone();
        bad_taint[8 + 56 + 32] = 2;
        assert_eq!(decode_hdr_memo(&bad_taint), None);

        let bad_probe = HeaderMemo { stamp, sha256: [0; 32], tainted: false, probes: vec!["xbad.h".into()] };
        assert_eq!(encode_hdr_memo(&bad_probe), None);
    }

    #[test]
    fn nativecc_header_memo_hits_and_invalidates_on_change_symlink_and_quiescence() {
        use std::os::unix::fs::PermissionsExt;

        let dir = bench_dir("hdr-memo");
        let memo_root = dir.join("hdr-memo");
        let header = dir.join("foo.h");
        std::fs::write(&header, b"#if __has_include(\"opt.h\")\n#endif\n").unwrap();
        let meta = std::fs::symlink_metadata(&header).unwrap();
        let stamp = HeaderInodeStamp::from_meta(&meta);

        // Fresh header is not 2s-quiesced at `now + 500ms`.
        let too_soon = SystemTime::now() + Duration::from_millis(500);
        assert_eq!(regular_quiesced_stamp(&header, too_soon), None);

        // Once strictly past the 2s guard on both mtime and ctime, memo hits cleanly.
        let settled_epoch = SystemTime::now() + Duration::from_secs(5);
        let qstamp = regular_quiesced_stamp(&header, settled_epoch).expect("quiesced stamp");
        assert_eq!(qstamp, stamp);
        let sha = hash_of_bytes(b"memo-value").digest();
        let memo = HeaderMemo {
            stamp: qstamp,
            sha256: sha,
            tainted: false,
            probes: vec![encode_probe(&IncludeProbe { name: "opt.h".into(), quoted: true })],
        };
        write_hdr_memo(&memo_root, &header, &memo);
        let hit = read_hdr_memo(&memo_root, &header, qstamp).expect("warm memo hit");
        assert_eq!(hit, memo);

        // Modifying the header invalidates the memo (new stamp does not match).
        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&header, b"#define CHANGED 1\n").unwrap();
        let changed_stamp = regular_quiesced_stamp(&header, settled_epoch).expect("changed stamp");
        assert_ne!(changed_stamp, qstamp);
        assert_eq!(read_hdr_memo(&memo_root, &header, changed_stamp), None);

        // Symlinked headers bypass the memo completely.
        let target = dir.join("target.h");
        std::fs::write(&target, b"int target;\n").unwrap();
        let link = dir.join("link.h");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(regular_quiesced_stamp(&link, settled_epoch), None);

        // World-readable memo files are rejected.
        let path = hdr_memo_path(&memo_root, &header);
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(read_hdr_memo(&memo_root, &header, qstamp), None);

        // Symlinked memo files are rejected.
        let decoy = dir.join("decoy.memo");
        std::fs::copy(&path, &decoy).unwrap();
        std::fs::set_permissions(&decoy, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&decoy, &path).unwrap();
        assert_eq!(read_hdr_memo(&memo_root, &header, qstamp), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_hdr_memo_caches_ensured_dirs_and_skips_identical_rewrite() {
        use std::os::unix::fs::PermissionsExt;

        let dir = bench_dir("hdr-memo-dedup");
        let memo_root = dir.join("hdr-memo");
        let shard = memo_root.join("aa");
        let path = shard.join("aa00");
        let stamp = HeaderInodeStamp {
            dev: 1,
            ino: 2,
            len: 2048,
            mtime_sec: 1_700_000_000,
            mtime_nsec: 10,
            ctime_sec: 1_700_000_000,
            ctime_nsec: 20,
        };
        let memo = HeaderMemo { stamp, sha256: [0x11; 32], tainted: false, probes: Vec::new() };
        let mut ensured = HashSet::new();

        // First write creates the shard dir once and writes the memo.
        assert!(write_hdr_memo_cached(&path, &memo, &mut ensured, true));
        assert!(ensured.contains(&shard));
        assert_eq!(ensured.len(), 1);
        let first_meta = std::fs::symlink_metadata(&path).unwrap();
        let first_id = (first_meta.dev(), first_meta.ino());

        // Identical write with check_existing=true skips temp+rename completely.
        assert!(!write_hdr_memo_cached(&path, &memo, &mut ensured, true));
        let second_meta = std::fs::symlink_metadata(&path).unwrap();
        assert_eq!((second_meta.dev(), second_meta.ino()), first_id);

        // Changed content rewrites atomically.
        let updated = HeaderMemo { sha256: [0x22; 32], ..memo.clone() };
        assert!(write_hdr_memo_cached(&path, &updated, &mut ensured, true));
        assert_eq!(read_hdr_memo_at(&path, stamp), Some(updated.clone()));

        // A second memo in the same shard reuses `ensured` without adding entries.
        let sibling = shard.join("aa01");
        assert!(write_hdr_memo_cached(&sibling, &updated, &mut ensured, false));
        assert_eq!(ensured.len(), 1);
        assert_eq!(read_hdr_memo_at(&sibling, stamp), Some(updated.clone()));

        // World-readable identical file is NOT skipped; it is replaced with 0600.
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(write_hdr_memo_cached(&path, &updated, &mut ensured, true));
        assert_eq!(std::fs::symlink_metadata(&path).unwrap().mode() & 0o077, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_select_shelf_and_store_streams_object_and_classifies_marks() {
        let dir = bench_dir("shelf-stream");
        let depot_root = dir.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::natives_at(&depot_root);
        let masks = PathMasks::new(&dir, None, None);

        let clean_obj = dir.join("clean.o");
        let clean_bytes = b"\x7fELF clean object bytes".to_vec();
        std::fs::write(&clean_obj, &clean_bytes).unwrap();
        let (kind, receipt) = select_shelf_and_store(&depot, &masks, &clean_obj, b"", None, false).unwrap();
        assert_eq!(kind, ShelfKind::Shared);
        assert_eq!(receipt.key, hash_of_bytes(&clean_bytes));
        assert_eq!(receipt.size, clean_bytes.len() as u64);

        let (kind_dbg, receipt_dbg) = select_shelf_and_store(&depot, &masks, &clean_obj, b"", None, true).unwrap();
        assert_eq!(kind_dbg, ShelfKind::Exact);
        assert_eq!(receipt_dbg.key, receipt.key);
        assert_eq!(receipt_dbg.size, receipt.size);

        let (kind_err, receipt_err) = select_shelf_and_store(&depot, &masks, &clean_obj, dir.to_string_lossy().as_bytes(), None, false).unwrap();
        assert_eq!(kind_err, ShelfKind::Exact);
        assert_eq!(receipt_err.key, receipt.key);

        let (kind_dep, receipt_dep) = select_shelf_and_store(&depot, &masks, &clean_obj, b"", Some(dir.to_string_lossy().as_bytes()), false).unwrap();
        assert_eq!(kind_dep, ShelfKind::Exact);
        assert_eq!(receipt_dep.key, receipt.key);

        let marked_obj = dir.join("marked.o");
        let marked_bytes = format!("DW_AT_comp_dir={}\0", dir.display()).into_bytes();
        std::fs::write(&marked_obj, &marked_bytes).unwrap();
        let (kind_marked, receipt_marked) = select_shelf_and_store(&depot, &masks, &marked_obj, b"", None, false).unwrap();
        assert_eq!(kind_marked, ShelfKind::Exact);
        assert_eq!(receipt_marked.key, hash_of_bytes(&marked_bytes));
        assert_eq!(receipt_marked.size, marked_bytes.len() as u64);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_missing_dir_and_subdir_prefix_collapse_invalidates_on_creation() {
        use std::os::unix::fs::PermissionsExt;

        let dir = bench_dir("collapse-e2e");
        let bin_dir = dir.join("toolchain/bin");
        let res_dir = dir.join("toolchain/lib/clang/17");
        let res_inc = res_dir.join("include");
        let user_inc = dir.join("inc");
        let missing_search = dir.join("missing_inc");
        let sealed_missing = res_inc.join("missing_sdk_sub");
        let src_dir = dir.join("src");
        let out_dir = dir.join("out");
        let home = dir.join("home");
        for d in [&bin_dir, &res_inc.join("sys/_types"), &user_inc, &src_dir, &out_dir, &home] {
            std::fs::create_dir_all(d).unwrap();
        }
        let hdr_a = res_inc.join("sys/_types/a.h");
        let hdr_b = res_inc.join("sys/_types/b.h");
        std::fs::write(&hdr_a, b"typedef int wz_a;\n").unwrap();
        std::fs::write(&hdr_b, b"typedef int wz_b;\n").unwrap();
        std::fs::write(src_dir.join("a.c"), b"int f(void) { return 1; }\n").unwrap();

        let cc = bin_dir.join("clang");
        let script = format!(
            "#!/bin/sh\n\
case \" $* \" in\n\
  *\" -E \"*) printf 'clang -cc1\\nignoring nonexistent directory \"{}\"\\nignoring nonexistent directory \"{}\"\\n#include \"...\" search starts here:\\n#include <...> search starts here:\\n {}\\n {}\\nEnd of search list.\\n' >&2; exit 0 ;;\n\
esac\n\
if [ \"$*\" = \"-v\" ]; then printf 'clang version 17.0.0\\nInstalledDir: {}\\n' >&2; exit 0; fi\n\
if [ \"$*\" = \"-print-resource-dir\" ]; then printf '{}\\n'; exit 0; fi\n\
if [ \"$*\" = \"-print-search-dirs\" ]; then printf 'install: {}/\\nprograms: ={}\\n'; exit 0; fi\n\
out=\"\"; dep=\"\"; prev=\"\"\n\
for word in \"$@\"; do\n\
  case \"$prev\" in -o) out=\"$word\" ;; -MF) dep=\"$word\" ;; esac\n\
  prev=\"$word\"\n\
done\n\
printf 'obj\\n' > \"$out\"\n\
if [ -n \"$dep\" ]; then printf '%s: src/a.c %s %s\\n' \"$out\" \"{}\" \"{}\" > \"$dep\"; fi\n\
exit 0\n",
            missing_search.display(),
            sealed_missing.display(),
            user_inc.display(),
            res_inc.display(),
            bin_dir.display(),
            res_dir.display(),
            res_dir.display(),
            bin_dir.display(),
            hdr_a.display(),
            hdr_b.display(),
        );
        std::fs::write(&cc, script).unwrap();
        std::fs::set_permissions(&cc, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::thread::sleep(Duration::from_millis(1100));

        let depot_root = dir.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::natives_at(&depot_root);
        let env = ConductorEnv::seeded_with([
            (OsString::from("PATH"), OsString::from("/usr/bin:/bin")),
            (OsString::from(names::HOME), home.into_os_string()),
        ]);
        let make_call = || CcCall {
            driver: "cc".into(),
            real: cc.clone(),
            args: ["-O2", "-Iinc", "-c", "src/a.c", "-o", "out/a.o"].map(OsString::from).to_vec(),
            env: env.clone(),
            cwd: dir.clone(),
            stderr_tty: false,
        };

        let first = drive_quietly(&make_call(), &depot);
        assert!(matches!(first, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }), "{first:?}");

        let ready = ready_call(&make_call(), None).expect("ready call");
        let (_, found) = seek_entry(&depot, &ready, &dir).expect("stored unit");
        let unmasked: Vec<(String, String)> = found
            .record
            .inputs
            .iter()
            .map(|(p, v)| (ready.masks.unmask(p), v.clone()))
            .collect();

        // Sealed missing SDK dir is completely omitted.
        let sealed_missing_str = sealed_missing.to_string_lossy().into_owned();
        assert!(!unmasked.iter().any(|(p, _)| p.starts_with(&sealed_missing_str)), "{unmasked:?}");

        // Missing search dir collapses to a single `(missing_search, "-")`.
        let missing_str = missing_search.to_string_lossy().into_owned();
        assert!(unmasked.iter().any(|(p, v)| p == &missing_str && v == ABSENT), "{unmasked:?}");
        assert!(!unmasked.iter().any(|(p, _)| p.starts_with(&format!("{missing_str}/"))), "{unmasked:?}");

        // Existing `inc` with missing `inc/sys` collapses both `a.h` and `b.h` to `(inc/sys, "-")`.
        let inc_sys = user_inc.join("sys").to_string_lossy().into_owned();
        assert!(unmasked.iter().any(|(p, v)| p == &inc_sys && v == ABSENT), "{unmasked:?}");
        assert!(!unmasked.iter().any(|(p, _)| p.starts_with(&format!("{inc_sys}/"))), "{unmasked:?}");

        // While absent, `records_hold` holds and cache hits.
        assert!(records_hold(&found.record.inputs, &ready.masks, &dir));
        std::fs::remove_file(out_dir.join("a.o")).unwrap();
        assert!(matches!(drive_quietly(&make_call(), &depot), CcOutcome::Hit { .. }));

        // Creating `missing_search` immediately invalidates `records_hold`.
        std::fs::create_dir(&missing_search).unwrap();
        assert!(!records_hold(&found.record.inputs, &ready.masks, &dir));
        std::fs::remove_dir(&missing_search).unwrap();
        assert!(records_hold(&found.record.inputs, &ready.masks, &dir));

        // Creating `inc/sys` immediately invalidates `records_hold` and forces a recompile.
        std::fs::create_dir(user_inc.join("sys")).unwrap();
        assert!(!records_hold(&found.record.inputs, &ready.masks, &dir));
        assert!(matches!(drive_quietly(&make_call(), &depot), CcOutcome::Compiled { code: RunCode::OK, .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_hdr_memo_skips_small_headers_and_caches_large_headers() {
        use std::os::unix::fs::PermissionsExt;

        let dir = bench_dir("hdr-memo-threshold");
        let inc = dir.join("inc");
        let src = dir.join("src");
        let out = dir.join("out");
        let home = dir.join("home");
        for d in [&inc, &src, &out, &home] {
            std::fs::create_dir_all(d).unwrap();
        }
        let small_hdr = inc.join("small.h");
        let medium_hdr = inc.join("medium.h");
        let large_hdr = inc.join("large.h");
        std::fs::write(&small_hdr, b"#define SMALL_VAL 1\n").unwrap();
        let mut medium_body = String::from("#define MEDIUM_VAL 3\n");
        medium_body.push_str(&"// medium header padding line\n".repeat(120));
        assert!(medium_body.len() as u64 > HDR_MEMO_MIN_BYTES && (medium_body.len() as u64) < 32 * 1024);
        std::fs::write(&medium_hdr, &medium_body).unwrap();
        let mut large_body = String::from("#define LARGE_VAL 2\n");
        large_body.push_str(&"// padding line for header memo threshold\n".repeat(1000));
        assert!(large_body.len() as u64 > HDR_MEMO_MIN_BYTES);
        std::fs::write(&large_hdr, &large_body).unwrap();
        std::fs::write(
            src.join("a.c"),
            b"#include \"small.h\"\n#include \"medium.h\"\n#include \"large.h\"\nint f(void){return SMALL_VAL+MEDIUM_VAL+LARGE_VAL;}\n",
        )
        .unwrap();
        let cc = dir.join("cc");
        let script = format!(
            "#!/bin/sh\n\
case \" $* \" in\n\
  *\" -E \"*) printf 'clang -cc1\\n#include \"...\" search starts here:\\n#include <...> search starts here:\\n {}\\nEnd of search list.\\n' >&2; exit 0 ;;\n\
esac\n\
if [ \"$*\" = \"-v\" ]; then printf 'fake cc 1.0\\n' >&2; exit 0; fi\n\
if [ \"$*\" = \"-print-search-dirs\" ]; then printf 'install: /nonexistent/\\nprograms: =/nonexistent/bin\\n'; exit 0; fi\n\
out=\"\"; dep=\"\"; prev=\"\"\n\
for w in \"$@\"; do case \"$prev\" in -o) out=\"$w\" ;; -MF) dep=\"$w\" ;; esac; prev=\"$w\"; done\n\
printf 'obj\\n' > \"$out\"\n\
if [ -n \"$dep\" ]; then printf '%s: src/a.c inc/small.h inc/medium.h inc/large.h\\n' \"$out\" > \"$dep\"; fi\n\
exit 0\n",
            inc.display()
        );
        std::fs::write(&cc, script).unwrap();
        std::fs::set_permissions(&cc, std::fs::Permissions::from_mode(0o755)).unwrap();
        // Wait past HDR_MEMO_QUIESCE_SECS (2s) so eligible headers are quiesced.
        std::thread::sleep(Duration::from_millis(2200));

        let depot_root = dir.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::natives_at(&depot_root);
        let env = ConductorEnv::seeded_with([
            (OsString::from("PATH"), OsString::from("/usr/bin:/bin")),
            (OsString::from(names::HOME), home.into_os_string()),
        ]);
        let call = CcCall {
            driver: "cc".into(),
            real: cc,
            args: ["-O2", "-Iinc", "-c", "src/a.c", "-o", "out/a.o"].map(OsString::from).to_vec(),
            env,
            cwd: dir.clone(),
            stderr_tty: false,
        };
        let res = drive_quietly(&call, &depot);
        assert!(matches!(res, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }), "{res:?}");
        let memo_root = depot_root.join(HDR_MEMO_DIR);
        assert!(!hdr_memo_path(&memo_root, &small_hdr).exists(), "small header (<=1 KiB) must bypass hdr-memo on disk");
        assert!(hdr_memo_path(&memo_root, &medium_hdr).exists(), "medium header (>1 KiB) must be stored in hdr-memo");
        assert!(hdr_memo_path(&memo_root, &large_hdr).exists(), "large header (>1 KiB) must be stored in hdr-memo");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_presence_cache_for_probes_loads_only_hot_dirs() {
        let dir = bench_dir("presence-hot");
        let hot = dir.join("hot");
        let cold = dir.join("cold");
        std::fs::create_dir_all(&hot).unwrap();
        std::fs::create_dir_all(&cold).unwrap();
        std::fs::write(hot.join("a.h"), b"").unwrap();
        std::fs::write(cold.join("x.h"), b"").unwrap();

        let shadows: Vec<String> = vec![
            "hot/a.h".into(),
            "hot/b.h".into(),
            "hot/c.h".into(),
            "hot/d.h".into(),
            "cold/x.h".into(),
            "cold/y.h".into(),
            "a.h".into(),
            "b.h".into(),
            "c.h".into(),
            "d.h".into(),
        ];
        let mut cache = PresenceCache::for_probes(&dir, &shadows, &[]);
        for s in &shadows {
            let full = dir.join(s);
            assert_eq!(cache.presence(&full), presence(&full));
        }
        assert!(matches!(cache.dirs.get(&hot), Some(DirState::Entries { .. })));
        assert!(matches!(cache.dirs.get(&dir), Some(DirState::Entries { .. })), "bare leaf probes map to cwd without trailing slash");
        assert!(!cache.dirs.contains_key(&cold), "cold dir (<4 probes) should skip read_dir");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_clang_builtin_headers_are_sealed_while_user_headers_are_hashed() {
        use std::os::unix::fs::PermissionsExt;

        let dir = bench_dir("sealed-builtin-e2e");
        let bin_dir = dir.join("toolchain/bin");
        let res_dir = dir.join("toolchain/lib/clang/17");
        let res_inc = res_dir.join("include");
        let user_inc = dir.join("inc");
        let src_dir = dir.join("src");
        let out_dir = dir.join("out");
        let home = dir.join("home");
        for d in [&bin_dir, &res_inc, &user_inc, &src_dir, &out_dir, &home] {
            std::fs::create_dir_all(d).unwrap();
        }
        let builtin_stddef = res_inc.join("stddef.h");
        std::fs::write(
            &builtin_stddef,
            b"/* When clang modules are enabled, this header is a textual header */\ntypedef unsigned long size_t;\n",
        )
        .unwrap();
        let user_hdr = user_inc.join("user.h");
        std::fs::write(&user_hdr, b"#define USER_VAL 7\n").unwrap();
        std::fs::write(src_dir.join("a.c"), b"#include <stddef.h>\n#include \"user.h\"\nint f(void) { return USER_VAL; }\n").unwrap();

        let cc = bin_dir.join("clang");
        let script = format!(
            "#!/bin/sh\n\
case \" $* \" in\n\
  *\" -E \"*) printf 'clang -cc1\\n#include \"...\" search starts here:\\n#include <...> search starts here:\\n {}\\n {}\\nEnd of search list.\\n' >&2; exit 0 ;;\n\
esac\n\
if [ \"$*\" = \"-v\" ]; then printf 'clang version 17.0.0\\nInstalledDir: {}\\n' >&2; exit 0; fi\n\
if [ \"$*\" = \"-print-resource-dir\" ]; then printf '{}\\n'; exit 0; fi\n\
if [ \"$*\" = \"-print-search-dirs\" ]; then printf 'install: {}/\\nprograms: ={}\\n'; exit 0; fi\n\
out=\"\"; dep=\"\"; prev=\"\"; src=\"\"\n\
for word in \"$@\"; do\n\
  case \"$prev\" in -o) out=\"$word\" ;; -MF) dep=\"$word\" ;; esac\n\
  case \"$word\" in *.c) src=\"$word\" ;; esac\n\
  prev=\"$word\"\n\
done\n\
cat \"$src\" \"{}\" > \"$out\"\n\
if [ -n \"$dep\" ]; then printf '%s: %s %s %s\\n' \"$out\" \"$src\" \"{}\" \"inc/user.h\" > \"$dep\"; fi\n\
exit 0\n",
            user_inc.display(),
            res_inc.display(),
            bin_dir.display(),
            res_dir.display(),
            res_dir.display(),
            bin_dir.display(),
            user_hdr.display(),
            builtin_stddef.display(),
        );
        std::fs::write(&cc, script).unwrap();
        std::fs::set_permissions(&cc, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::thread::sleep(Duration::from_millis(1100));

        let depot_root = dir.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::natives_at(&depot_root);
        let env = ConductorEnv::seeded_with([
            (OsString::from("PATH"), OsString::from("/usr/bin:/bin")),
            (OsString::from(names::HOME), home.into_os_string()),
        ]);
        let make_call = || CcCall {
            driver: "cc".into(),
            real: cc.clone(),
            args: ["-O2", "-Iinc", "-c", "src/a.c", "-o", "out/a.o"].map(OsString::from).to_vec(),
            env: env.clone(),
            cwd: dir.clone(),
            stderr_tty: false,
        };

        let first = drive_quietly(&make_call(), &depot);
        assert!(matches!(first, CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }), "{first:?}");

        // Inspect stored entry: user.h is hashed, builtin stddef.h is NOT hashed, and inc/stddef.h is tracked as absent shadow.
        let ready = ready_call(&make_call(), None).expect("ready call");
        assert!(ready.tool.sdk_roots.contains(&res_inc), "sdk_roots={:?}", ready.tool.sdk_roots);
        let (_, found) = seek_entry(&depot, &ready, &dir).expect("stored unit");
        let user_sha = digest_file(&user_hdr).unwrap().0.as_str().to_string();
        assert!(
            found.record.inputs.iter().any(|(p, v)| p.ends_with("inc/user.h") && v == &user_sha),
            "user header must be hashed in inputs: {:?}",
            found.record.inputs
        );
        assert!(
            !found.record.inputs.iter().any(|(p, _)| p == &builtin_stddef.to_string_lossy()),
            "sealed builtin header must not be hashed in inputs: {:?}",
            found.record.inputs
        );
        assert!(
            found.record.inputs.iter().any(|(p, v)| p.ends_with("inc/stddef.h") && v == ABSENT),
            "project shadow spot for sealed stddef.h must still be recorded: {:?}",
            found.record.inputs
        );

        // Second compile hits the cache.
        std::fs::remove_file(out_dir.join("a.o")).unwrap();
        assert!(matches!(drive_quietly(&make_call(), &depot), CcOutcome::Hit { .. }));

        // Modifying user.h invalidates the cache (user headers are still tracked normally).
        std::fs::write(&user_hdr, b"#define USER_VAL 99\n").unwrap();
        std::thread::sleep(Duration::from_millis(1100));
        assert!(matches!(drive_quietly(&make_call(), &depot), CcOutcome::Compiled { code: RunCode::OK, stored: Ok(_), .. }));

        // Adding a shadowing inc/stddef.h invalidates the cache.
        std::fs::write(user_inc.join("stddef.h"), b"/* local override */\n").unwrap();
        std::thread::sleep(Duration::from_millis(1100));
        assert!(matches!(drive_quietly(&make_call(), &depot), CcOutcome::Compiled { code: RunCode::OK, .. }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_real_clang_compile_with_stddef_caches_and_seals_builtins() {
        let mut env = ConductorEnv::inherit();
        for name in crate::nativecc::screen::UNSEEN_COMPILER_VARS {
            env.remove(name);
        }
        env.remove(names::OUT_DIR);
        let Some(real) = host_cc(&env) else {
            eprintln!("skipped: no C compiler on PATH");
            return;
        };
        let dir = bench_dir("real-stddef");
        env.set(names::HOME, dir.join("home").as_os_str());
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("inc")).unwrap();
        std::fs::create_dir_all(dir.join("out")).unwrap();
        std::fs::write(dir.join("inc/val.h"), b"#define WZ_STDDEF_VAL 7\n").unwrap();
        std::fs::write(
            dir.join("src/a.c"),
            b"#include <stddef.h>\n#include <stdint.h>\n#include \"val.h\"\nsize_t wz_sz(void) { return sizeof(uint64_t) + WZ_STDDEF_VAL; }\n",
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(1100));
        let depot_root = dir.join("depot");
        whizzler_depot::claim_root_dir(&depot_root).unwrap();
        let depot = Depot::natives_at(&depot_root);
        let make_call = || CcCall {
            driver: "cc".into(),
            real: real.clone(),
            args: ["-O1", "-Iinc", "-c", "src/a.c", "-o", "out/a.o"].map(OsString::from).to_vec(),
            env: env.clone(),
            cwd: dir.clone(),
            stderr_tty: false,
        };

        let first = drive_quietly(&make_call(), &depot);
        match first {
            CcOutcome::Compiled { code, stored, .. } => {
                assert_eq!(code, RunCode::OK);
                assert!(stored.is_ok(), "compile including <stddef.h> must be stored, got: {stored:?}");
            }
            other => panic!("expected Compiled, got {other:?}"),
        }

        let ready = ready_call(&make_call(), None).expect("ready call");
        assert!(ready.identity.recalled, "second ready_call should recall cached ccid");
        let (_, found) = seek_entry(&depot, &ready, &dir).expect("stored unit");
        assert!(
            found.record.inputs.iter().any(|(p, _)| p.ends_with("inc/val.h")),
            "project header inc/val.h must be tracked: {:?}",
            found.record.inputs
        );
        if !ready.tool.gnu && ready.tool.text.to_ascii_lowercase().contains("clang") {
            assert!(
                ready.tool.text.contains("resource-include "),
                "clang tool print should record resource-include: {}",
                ready.tool.text
            );
            assert!(
                !found.record.inputs.iter().any(|(p, v)| v != ABSENT && p.contains("/lib/clang/") && p.ends_with("/stddef.h")),
                "clang builtin stddef.h must be sealed (not hashed in inputs): {:?}",
                found.record.inputs
            );
        }

        std::fs::remove_file(dir.join("out/a.o")).unwrap();
        assert!(matches!(drive_quietly(&make_call(), &depot), CcOutcome::Hit { .. }));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
