//! Headers (§2.2 item 4): the header set from a depfile, the compiler's include
//! search list, and the "shadow" paths that would change the compile if a file
//! appeared there later (earlier search roots, the includers' own directories, and
//! for system headers every project root). `__has_include` names get the same
//! treatment, with their present/absent state recorded.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use crate::nativecc::argscan::{LineRoot, RungFlavor};
use crate::nativecc::screen::IncludeProbe;

/// Every prerequisite of a make-style depfile, unescaped, in order, without repeats.
pub fn depfile_inputs(text: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    join_continued(text)
        .lines()
        .filter_map(prerequisites_of)
        .flat_map(|rhs| MakeWords { rest: rhs.chars().peekable() })
        .filter(|word| seen.insert(word.clone()))
        .collect()
}

/// The depfile with make's line continuations (`\` before LF or CR LF) turned into spaces.
fn join_continued(text: &str) -> String {
    let mut joined = String::with_capacity(text.len());
    let mut pieces = text.split('\n').peekable();
    while let Some(piece) = pieces.next() {
        if pieces.peek().is_none() {
            joined.push_str(piece);
            break;
        }
        match piece.strip_suffix("\\\r").or_else(|| piece.strip_suffix('\\')) {
            Some(kept) => {
                joined.push_str(kept);
                joined.push(' ');
            }
            None => {
                joined.push_str(piece);
                joined.push('\n');
            }
        }
    }
    joined
}

/// The text after a rule's target, which ends at the first ':' followed by ASCII
/// whitespace or the end of the line; `None` for a line without one.
fn prerequisites_of(rule: &str) -> Option<&str> {
    rule.match_indices(':')
        .map(|(at, _)| &rule[at + 1..])
        .find(|after| after.bytes().next().is_none_or(|b| b.is_ascii_whitespace()))
}

/// The words of a rule's right-hand side, with make's `\ `, `\#`, `\\` and `$$` escapes undone.
struct MakeWords<'a> {
    rest: std::iter::Peekable<std::str::Chars<'a>>,
}

impl Iterator for MakeWords<'_> {
    type Item = String;

    fn next(&mut self) -> Option<String> {
        let mut word = String::new();
        while let Some(c) = self.rest.next() {
            let literal = match c {
                '\\' => self.rest.next_if(|n| matches!(n, ' ' | '#' | '\\')).unwrap_or('\\'),
                '$' => {
                    self.rest.next_if_eq(&'$');
                    '$'
                }
                _ if c.is_whitespace() && word.is_empty() => continue,
                _ if c.is_whitespace() => return Some(word),
                _ => c,
            };
            word.push(literal);
        }
        (!word.is_empty()).then_some(word)
    }
}

/// One directory of the compiler's search list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LadderDir {
    pub dir: String,
    pub framework: bool,
}

/// The include search list printed by `-E -v`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SearchLadder {
    /// `#include "…"` directories, then `#include <…>` directories, in search order.
    pub rungs: Vec<LadderDir>,
    /// Directories the compiler skipped because they do not exist (position unknown).
    pub missing: Vec<String>,
}

/// Parses the `-v` search list; `None` when there is none.
pub fn read_ladder(verbose: &str) -> Option<SearchLadder> {
    let mut ladder = SearchLadder::default();
    let mut inside = false;
    let mut saw_angle = false;
    for raw in verbose.lines() {
        if let Some(rest) = raw.strip_prefix("ignoring nonexistent directory \"") {
            ladder.missing.push(rest.trim_end_matches('"').to_string());
            continue;
        }
        if raw.starts_with("#include \"...\" search starts here:") {
            inside = true;
            continue;
        }
        if raw.starts_with("#include <...> search starts here:") {
            inside = true;
            saw_angle = true;
            continue;
        }
        if raw.starts_with("End of search list.") {
            inside = false;
            continue;
        }
        if inside && raw.starts_with(' ') {
            let entry = raw.trim();
            let (dir, framework) = match entry.strip_suffix(" (framework directory)") {
                Some(dir) => (dir, true),
                None => (entry.strip_suffix(" (headermap)").unwrap_or(entry), false),
            };
            ladder.rungs.push(LadderDir { dir: dir.to_string(), framework });
        }
    }
    saw_angle.then_some(ladder)
}

/// A header the compile read.
#[derive(Clone, Debug)]
pub struct HeaderSeen {
    pub path: String,
    /// Under an immutable SDK root (not hashed; its includer directory is not a project one).
    pub sealed: bool,
}

#[cfg(windows)]
fn eq_path_bytes(a: u8, b: u8) -> bool {
    let norm = |c: u8| if c == b'/' { b'\\' } else { c.to_ascii_lowercase() };
    norm(a) == norm(b)
}

fn same_header_path(a: &str, b: &str) -> bool {
    #[cfg(windows)]
    {
        a.len() == b.len() && a.bytes().zip(b.bytes()).all(|(x, y)| eq_path_bytes(x, y))
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

fn same_dir_path(a: &str, b: &str) -> bool {
    #[cfg(windows)]
    {
        let a = a.trim_end_matches(['/', '\\']);
        let b = b.trim_end_matches(['/', '\\']);
        same_header_path(a, b)
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

/// Strips `dir` prefix from `path`, handling Windows path separators and ASCII case.
fn strip_dir_prefix<'a>(path: &'a str, dir: &str) -> Option<&'a str> {
    if let Ok(rel) = Path::new(path).strip_prefix(dir)
        && let Some(rel_str) = rel.to_str()
        && !rel_str.is_empty()
    {
        return Some(rel_str);
    }
    #[cfg(windows)]
    {
        let dir_trimmed = dir.trim_end_matches(['/', '\\']);
        if dir_trimmed.is_empty() || path.len() <= dir_trimmed.len() || !path.is_char_boundary(dir_trimmed.len()) {
            return None;
        }
        let (head, tail) = path.split_at(dir_trimmed.len());
        if !head.bytes().zip(dir_trimmed.bytes()).all(|(x, y)| eq_path_bytes(x, y)) {
            return None;
        }
        let rest = tail.strip_prefix('\\').or_else(|| tail.strip_prefix('/'))?;
        let rest = rest.trim_start_matches(['/', '\\']);
        if !rest.is_empty() {
            return Some(rest);
        }
    }
    None
}

/// The spelling an `#include` would use to find `path` in `dir`.
fn spelling_in(path: &str, dir: &LadderDir) -> Option<String> {
    let rel = strip_dir_prefix(path, &dir.dir)?;
    if !dir.framework {
        return Some(rel.to_string());
    }
    let (fw, rest) = rel.split_once('/')?;
    let name = fw.strip_suffix(".framework")?;
    let inner = rest.strip_prefix("Headers/").or_else(|| rest.strip_prefix("PrivateHeaders/"))?;
    Some(format!("{name}/{inner}"))
}

/// Where `spelling` would be looked up in `dir`.
fn spot_for(spelling: &str, dir: &LadderDir) -> Option<String> {
    let base = Path::new(&dir.dir);
    let full = if dir.framework {
        let (name, inner) = spelling.split_once('/')?;
        base.join(format!("{name}.framework")).join("Headers").join(inner)
    } else {
        base.join(spelling)
    };
    full.to_str().map(str::to_string)
}

fn plain(dir: &str) -> LadderDir {
    LadderDir { dir: dir.to_string(), framework: false }
}

/// The parent directory of a spelled path, `.` for a bare name.
fn parent_text(path: &str) -> String {
    match Path::new(path).parent().and_then(Path::to_str) {
        Some("") | None => ".".to_string(),
        Some(p) => p.to_string(),
    }
}

/// What the shadow search needs.
pub struct ShadowFacts<'a> {
    pub ladder: &'a SearchLadder,
    pub roots: &'a [LineRoot],
    pub source: &'a str,
    pub headers: &'a [HeaderSeen],
    pub probes: &'a [IncludeProbe],
    /// Immutable sealed SDK/builtin directories (verified lexically and canonically
    /// inside `sdk_roots`) that cannot gain shadowing files without changing `tool.text`.
    pub sealed_dirs: &'a [String],
}

/// True when `rel` is a relative include spelling with no `..` traversal.
fn is_clean_relative(rel: &str) -> bool {
    let p = Path::new(rel);
    !p.is_absolute() && !p.components().any(|c| matches!(c, Component::ParentDir))
}

/// Output of [`collapsed_shadow_marks`]: collapsed absent directory/prefix marks plus the
/// remaining leaf shadow and `__has_include` candidates whose parent directories exist.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CollapsedMarks {
    /// Directory or subdirectory prefix paths already proven `NotFound` via `symlink_metadata`.
    pub absent_prefixes: Vec<String>,
    /// Remaining leaf shadow candidates (parents exist, or non-clean-relative / non-dir parent).
    pub leaf_shadows: Vec<String>,
    /// Remaining leaf `__has_include` candidates (parents exist, or non-clean-relative / non-dir parent).
    pub leaf_asked: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefixState {
    /// `symlink_metadata` returned `NotFound`; already recorded in `absent_prefixes`.
    Absent,
    /// Path resolves to an existing directory (directly or via symlink).
    PresentDir,
    /// Regular file, dangling symlink, permission error, `PATH_MAX`, etc.: do not collapse.
    Other,
}

/// Strips trailing slashes so `symlink_metadata` checks the directory entry itself (never
/// following a dangling symlink via a trailing `/`). Returns `None` for `.`, `..`, `/`, empty,
/// or paths ending in `/.` or `/..`.
fn normalize_dir_mark(raw: &str) -> Option<&str> {
    let trimmed = if cfg!(windows) {
        let t = raw.trim_end_matches(['/', '\\']);
        // Never collapse drive roots (`C:\`, `\\?\C:\`) into drive-relative `C:`.
        if t.ends_with(':') {
            return None;
        }
        t
    } else if raw.len() > 1 {
        raw.trim_end_matches('/')
    } else {
        raw
    };
    if trimmed.is_empty()
        || matches!(trimmed, "/" | "\\" | "." | "..")
        || trimmed.ends_with("/.")
        || trimmed.ends_with("/..")
        || (cfg!(windows) && (trimmed.ends_with("\\.") || trimmed.ends_with("\\..")))
    {
        return None;
    }
    Some(trimmed)
}

fn probe_prefix(full: &Path) -> PrefixState {
    match std::fs::symlink_metadata(full) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => PrefixState::Absent,
        Err(_) => PrefixState::Other,
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                if std::fs::metadata(full).is_ok_and(|m| m.is_dir()) {
                    PrefixState::PresentDir
                } else {
                    PrefixState::Other
                }
            } else if meta.is_dir() {
                PrefixState::PresentDir
            } else {
                PrefixState::Other
            }
        }
    }
}

/// Joins `mark` onto `cwd` while eliding `.` components (never collapsing `..` across
/// potential symlinks) so spellings such as `./inc/sys`, `inc/sys`, and `<cwd>/inc/sys`
/// share one `PrefixCollapser` metadata cache entry.
fn join_strip_curdir(cwd: &Path, mark: &Path) -> PathBuf {
    let mut out = if mark.is_absolute() { PathBuf::new() } else { cwd.to_path_buf() };
    for comp in mark.components() {
        if !matches!(comp, Component::CurDir) {
            out.push(comp.as_os_str());
        }
    }
    out
}

struct PrefixCollapser<'a> {
    cwd: &'a Path,
    cache: HashMap<PathBuf, PrefixState>,
    full_cache: HashMap<PathBuf, PrefixState>,
    absent: BTreeSet<String>,
    #[cfg(all(test, unix))]
    probe_count: usize,
}

impl<'a> PrefixCollapser<'a> {
    fn new(cwd: &'a Path) -> Self {
        Self {
            cwd,
            cache: HashMap::new(),
            full_cache: HashMap::new(),
            absent: BTreeSet::new(),
            #[cfg(all(test, unix))]
            probe_count: 0,
        }
    }

    fn check_prefix(&mut self, mark: &Path) -> PrefixState {
        if let Some(&state) = self.cache.get(mark) {
            return state;
        }
        let full = join_strip_curdir(self.cwd, mark);
        let probed = if let Some(&state) = self.full_cache.get(&full) {
            state
        } else {
            #[cfg(all(test, unix))]
            {
                self.probe_count += 1;
            }
            let state = probe_prefix(&full);
            self.full_cache.insert(full, state);
            state
        };
        let mut state = probed;
        if state == PrefixState::Absent {
            if let Some(text) = mark.to_str() {
                self.absent.insert(text.to_string());
            } else {
                state = PrefixState::Other;
            }
        }
        self.cache.insert(mark.to_path_buf(), state);
        state
    }

    /// Attempts to collapse a clean-relative candidate `(dir, spelling)` to its highest
    /// missing directory or subdirectory prefix. Returns `true` if collapsed (so the caller
    /// skips materializing the leaf path), or `false` if all parent prefixes exist (or if
    /// the candidate cannot be collapsed safely and must be checked at the leaf).
    fn try_collapse(&mut self, dir: &LadderDir, spelling: &str, clean_rel: bool) -> bool {
        if !clean_rel || spelling.ends_with('/') || (cfg!(windows) && spelling.ends_with('\\')) {
            return false;
        }
        // For framework search dirs, spellings without `/` produce no candidate at all.
        let fw_split = if dir.framework {
            let Some((fw_name, inner)) = spelling.split_once('/') else {
                return true;
            };
            if fw_name.is_empty() {
                return false;
            }
            Some((fw_name, inner))
        } else {
            None
        };

        // 1. Check the search directory `dir` itself first.
        let base_str = if let Some(dir_mark) = normalize_dir_mark(&dir.dir) {
            match self.check_prefix(Path::new(dir_mark)) {
                PrefixState::Absent => return true,
                PrefixState::Other => return false,
                PrefixState::PresentDir => dir_mark,
            }
        } else {
            &dir.dir
        };

        // 2. Walk subdirectory prefixes top-down and collapse at the first absent prefix
        //    without allocating a component `Vec` per candidate.
        let mut cur = PathBuf::from(base_str);
        if let Some((fw_name, inner)) = fw_split {
            let mut parts = Path::new(inner).components().filter_map(|c| match c {
                Component::Normal(p) => Some(p),
                _ => None,
            });
            let Some(mut prev) = parts.next() else {
                return false;
            };
            cur.push(format!("{fw_name}.framework"));
            match self.check_prefix(&cur) {
                PrefixState::Absent => return true,
                PrefixState::Other => return false,
                PrefixState::PresentDir => {}
            }
            cur.push("Headers");
            match self.check_prefix(&cur) {
                PrefixState::Absent => return true,
                PrefixState::Other => return false,
                PrefixState::PresentDir => {}
            }
            for next in parts {
                cur.push(prev);
                match self.check_prefix(&cur) {
                    PrefixState::Absent => return true,
                    PrefixState::Other => return false,
                    PrefixState::PresentDir => {}
                }
                prev = next;
            }
        } else {
            let mut parts = Path::new(spelling).components().filter_map(|c| match c {
                Component::Normal(p) => Some(p),
                _ => None,
            });
            let Some(mut prev) = parts.next() else {
                return false;
            };
            for next in parts {
                cur.push(prev);
                match self.check_prefix(&cur) {
                    PrefixState::Absent => return true,
                    PrefixState::Other => return false,
                    PrefixState::PresentDir => {}
                }
                prev = next;
            }
        }
        false
    }
}

fn unique_includers(facts: &ShadowFacts<'_>) -> Vec<LadderDir> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |dir: String| {
        if seen.insert(dir.clone()) {
            out.push(LadderDir { dir, framework: false });
        }
    };
    push(".".to_string());
    push(parent_text(facts.source));
    for h in facts.headers.iter().filter(|h| !h.sealed) {
        push(parent_text(&h.path));
    }
    out
}

fn earlier_shadow_dirs<'a>(
    includers: &'a [LadderDir],
    missing: &'a [LadderDir],
    before: &'a [LadderDir],
    project: &'a [LadderDir],
    in_project: bool,
) -> Vec<&'a LadderDir> {
    let mut earlier: Vec<&'a LadderDir> =
        includers.iter().chain(missing).chain(before).collect();
    if !in_project {
        earlier.extend(project.iter().filter(|&p| !before.contains(p)));
    }
    earlier
}

/// Like [`shadow_marks`], but collapses clean-relative candidates under missing search
/// directories or missing subdirectory prefixes to a single absent mark at the highest
/// missing prefix before materializing full leaf paths.
pub fn collapsed_shadow_marks(facts: &ShadowFacts<'_>, cwd: &Path) -> CollapsedMarks {
    let includers = unique_includers(facts);
    let project: Vec<LadderDir> = facts
        .roots
        .iter()
        .map(|r| LadderDir { dir: r.dir.clone(), framework: r.kind == RungFlavor::Framework })
        .collect();
    let missing: Vec<LadderDir> = facts.ladder.missing.iter().map(|d| plain(d)).collect();
    let sealed_set: HashSet<&str> = facts.sealed_dirs.iter().map(String::as_str).collect();
    let seen_includers: HashSet<&str> = includers.iter().map(|d| d.dir.as_str()).collect();
    let rung_dirs: HashSet<(&str, bool)> =
        facts.ladder.rungs.iter().map(|r| (r.dir.as_str(), r.framework)).collect();
    let mut collapser = PrefixCollapser::new(cwd);
    let mut leaf_shadows = BTreeSet::new();

    for header in facts.headers {
        for (at, rung) in facts.ladder.rungs.iter().enumerate() {
            let Some(spelling) = spelling_in(&header.path, rung) else { continue };
            let clean_rel = is_clean_relative(&spelling);
            let in_project = project.iter().any(|p| same_dir_path(&p.dir, &rung.dir));
            let earlier = earlier_shadow_dirs(&includers, &missing, &facts.ladder.rungs[..at], &project, in_project);
            for dir in earlier {
                if clean_rel && sealed_set.contains(dir.dir.as_str()) {
                    continue;
                }
                if collapser.try_collapse(dir, &spelling, clean_rel) {
                    continue;
                }
                if let Some(spot) = spot_for(&spelling, dir)
                    && !same_header_path(&spot, &header.path)
                {
                    leaf_shadows.insert(spot);
                }
            }
        }
    }

    let mut leaf_asked = BTreeSet::new();
    for probe in facts.probes {
        let clean_rel = is_clean_relative(&probe.name);
        let dirs = includers.iter().chain(&missing).chain(&facts.ladder.rungs).chain(&project);
        for dir in dirs {
            if !probe.quoted
                && !dir.framework
                && seen_includers.contains(dir.dir.as_str())
                && !rung_dirs.contains(&(dir.dir.as_str(), dir.framework))
            {
                continue;
            }
            if clean_rel && sealed_set.contains(dir.dir.as_str()) {
                continue;
            }
            if collapser.try_collapse(dir, &probe.name, clean_rel) {
                continue;
            }
            if let Some(spot) = spot_for(&probe.name, dir) {
                leaf_asked.insert(spot);
            }
        }
    }

    CollapsedMarks {
        absent_prefixes: collapser.absent.into_iter().collect(),
        leaf_shadows: leaf_shadows.into_iter().collect(),
        leaf_asked: leaf_asked.into_iter().collect(),
    }
}

/// The candidate paths that must stay absent for the recorded headers to be the ones
/// found (callers drop candidates that exist now), and the candidates whose
/// existence answers a `__has_include`. Both sorted, without repeats.
pub fn shadow_marks(facts: &ShadowFacts<'_>) -> (Vec<String>, Vec<String>) {
    // Includer directories: `-include` files are found from the working directory,
    // quoted includes from the includer's directory first. Preserve first-seen order
    // while truly deduplicating (plain `Vec::dedup` leaves alternating dirs duplicated).
    let mut seen_includers: HashSet<String> = HashSet::new();
    let mut includers: Vec<LadderDir> = Vec::new();
    for dir in std::iter::once(".".to_string())
        .chain(std::iter::once(parent_text(facts.source)))
        .chain(facts.headers.iter().filter(|h| !h.sealed).map(|h| parent_text(&h.path)))
    {
        if seen_includers.insert(dir.clone()) {
            includers.push(plain(&dir));
        }
    }
    let project: Vec<LadderDir> = facts
        .roots
        .iter()
        .map(|r| LadderDir { dir: r.dir.clone(), framework: r.kind == RungFlavor::Framework })
        .collect();
    let missing: Vec<LadderDir> = facts.ladder.missing.iter().map(|d| plain(d)).collect();
    let rung_dirs: HashSet<(&str, bool)> = facts.ladder.rungs.iter().map(|r| (r.dir.as_str(), r.framework)).collect();
    let sealed_dir_set: HashSet<&str> = facts.sealed_dirs.iter().map(String::as_str).collect();
    let is_sealed_dir = |dir: &LadderDir| sealed_dir_set.contains(dir.dir.as_str());
    let mut shadows = BTreeSet::new();
    for header in facts.headers {
        for (at, rung) in facts.ladder.rungs.iter().enumerate() {
            let Some(spelling) = spelling_in(&header.path, rung) else { continue };
            let clean_rel = is_clean_relative(&spelling);
            let in_project = project.iter().any(|p| same_dir_path(&p.dir, &rung.dir));
            let mut earlier: Vec<&LadderDir> = includers.iter().chain(&missing).chain(&facts.ladder.rungs[..at]).collect();
            if !in_project {
                // A system header: every project root counts.
                earlier.extend(project.iter());
            }
            for dir in earlier {
                if clean_rel && is_sealed_dir(dir) {
                    continue;
                }
                if let Some(spot) = spot_for(&spelling, dir)
                    && !same_header_path(&spot, &header.path)
                {
                    shadows.insert(spot);
                }
            }
        }
    }
    let mut asked = BTreeSet::new();
    for probe in facts.probes {
        let clean_rel = is_clean_relative(&probe.name);
        let dirs = includers.iter().chain(&missing).chain(&facts.ladder.rungs).chain(&project);
        for dir in dirs {
            if !probe.quoted
                && !dir.framework
                && seen_includers.contains(dir.dir.as_str())
                && !rung_dirs.contains(&(dir.dir.as_str(), dir.framework))
            {
                continue;
            }
            if clean_rel && is_sealed_dir(dir) {
                continue;
            }
            if let Some(spot) = spot_for(&probe.name, dir) {
                asked.insert(spot);
            }
        }
    }
    (shadows.into_iter().collect(), asked.into_iter().collect())
}

/// True when we know how the compiler found the header: under a directory of the
/// search list, spelled relative (found from an includer), or resolved from the
/// source file's own directory (including `sub/h.h` and `../sibling/h.h` quoted
/// includes when the compiler was passed an absolute source path).
/// A header we cannot place makes the entry unsafe to store.
pub fn header_placed(path: &str, ladder: &SearchLadder, source: &str) -> bool {
    let p = Path::new(path);
    if p.is_relative() || ladder.rungs.iter().any(|r| spelling_in(path, r).is_some()) {
        return true;
    }
    if let Some(src_dir) = Path::new(source).parent().filter(|d| !d.as_os_str().is_empty()) {
        if p.parent() == Some(src_dir) {
            return true;
        }
        if src_dir.parent().is_some()
            && p.strip_prefix(src_dir).is_ok_and(|rel| !rel.as_os_str().is_empty())
        {
            return true;
        }
        #[cfg(windows)]
        if let Some(src_str) = src_dir.to_str() {
            if p.parent().and_then(Path::to_str).is_some_and(|pd| same_dir_path(pd, src_str)) {
                return true;
            }
            if src_dir.parent().is_some() && strip_dir_prefix(path, src_str).is_some() {
                return true;
            }
        }
    }
    false
}

/// `path` resolved against the working directory.
pub fn on_disk(cwd: &Path, path: &str) -> PathBuf {
    cwd.join(path)
}

#[cfg(unix)]
pub(crate) fn first_unplaced_header<'a>(
    headers: &'a [HeaderSeen],
    ladder: &SearchLadder,
    source: &str,
    sdk_roots: &[PathBuf],
) -> Option<&'a HeaderSeen> {
    headers.iter().find(|header| {
        let path = Path::new(&header.path);
        let sdk_metadata = matches!(path.file_name().and_then(|name| name.to_str()), Some("SDKSettings.json" | "SDKSettings.plist"))
            && path.parent().is_some_and(|parent| sdk_roots.iter().any(|root| root == parent));
        !sdk_metadata && !header_placed(&header.path, ladder, source)
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    const VERBOSE: &str = "clang -cc1 ...\n\
ignoring nonexistent directory \"/usr/local/include\"\n\
#include \"...\" search starts here:\n \
quoted\n\
#include <...> search starts here:\n \
inc\n \
/sys/include\n \
/sdk/System/Library/Frameworks (framework directory)\n\
End of search list.\n";

    #[test]
    fn nativecc_depfile_inputs_unescape_and_join_lines() {
        let text = "out/a.o: src/a.c inc/my\\ file.h \\\n  /sys/include/stdio.h inc/cost$$.h\ninc/my\\ file.h:\n";
        assert_eq!(depfile_inputs(text), vec!["src/a.c", "inc/my file.h", "/sys/include/stdio.h", "inc/cost$.h"]);
    }

    #[test]
    fn nativecc_ladder_reads_quote_angle_framework_and_missing_dirs() {
        let ladder = read_ladder(VERBOSE).unwrap();
        let dirs: Vec<&str> = ladder.rungs.iter().map(|r| r.dir.as_str()).collect();
        assert_eq!(dirs, vec!["quoted", "inc", "/sys/include", "/sdk/System/Library/Frameworks"]);
        assert!(ladder.rungs[3].framework);
        assert_eq!(ladder.missing, vec!["/usr/local/include".to_string()]);
        assert_eq!(read_ladder("no list here"), None);
    }

    #[test]
    fn nativecc_header_shadow_records_cover_earlier_roots() {
        let ladder = read_ladder(VERBOSE).unwrap();
        let roots = vec![
            LineRoot { dir: "quoted".into(), kind: RungFlavor::Quote },
            LineRoot { dir: "inc".into(), kind: RungFlavor::Angle },
            LineRoot { dir: "late".into(), kind: RungFlavor::After },
        ];
        let headers = vec![
            HeaderSeen { path: "inc/cfg.h".into(), sealed: false },
            HeaderSeen { path: "/sys/include/stdio.h".into(), sealed: false },
            HeaderSeen { path: "/sdk/System/Library/Frameworks/CoreFoundation.framework/Headers/CFBase.h".into(), sealed: true },
        ];
        let probes = vec![IncludeProbe { name: "opt.h".into(), quoted: false }];
        let facts = ShadowFacts { ladder: &ladder, roots: &roots, source: "src/a.c", headers: &headers, probes: &probes, sealed_dirs: &[] };
        let (shadows, asked) = shadow_marks(&facts);
        // A project header: earlier rungs, includer dirs and missing dirs.
        for want in ["quoted/cfg.h", "src/cfg.h", "./cfg.h", "/usr/local/include/cfg.h"] {
            assert!(shadows.contains(&want.to_string()), "{want} missing from {shadows:?}");
        }
        assert!(!shadows.contains(&"inc/cfg.h".to_string()), "the header itself is never a shadow");
        // A system header: every project root, even one searched after the system dirs.
        for want in ["inc/stdio.h", "quoted/stdio.h", "late/stdio.h", "src/stdio.h", "inc/stdio.h"] {
            assert!(shadows.contains(&want.to_string()), "{want} missing");
        }
        // A framework header: spelled `CoreFoundation/CFBase.h` in plain directories.
        assert!(shadows.contains(&"inc/CoreFoundation/CFBase.h".to_string()));
        assert!(shadows.contains(&"/sys/include/CoreFoundation/CFBase.h".to_string()));
        // An angle probe: every search directory, not the includer directories.
        assert!(asked.contains(&"inc/opt.h".to_string()));
        assert!(!asked.iter().any(|a| a.contains("opt.h.framework")));
        assert!(header_placed("/sys/include/stdio.h", &ladder, "src/a.c"));
        assert!(!header_placed("/opt/elsewhere/x.h", &ladder, "src/a.c"));
        // Quoted includes resolved from an absolute source directory (`sub/h.h` and `../sibling/h.h`).
        assert!(header_placed("/proj/crypto/x509/local.h", &ladder, "/proj/crypto/x509/a_sign.c"));
        assert!(header_placed("/proj/crypto/x509/sub/local.h", &ladder, "/proj/crypto/x509/a_sign.c"));
        assert!(header_placed("/proj/crypto/x509/../asn1/internal.h", &ladder, "/proj/crypto/x509/a_sign.c"));
        assert!(!header_placed("/proj/crypto/asn1/internal.h", &ladder, "/proj/crypto/x509/a_sign.c"));
        // Root source dir `/` must still allow only direct siblings, not arbitrary absolute paths.
        assert!(header_placed("/local.h", &ladder, "/a.c"));
        assert!(!header_placed("/opt/elsewhere/x.h", &ladder, "/a.c"));
        assert!(asked.contains(&"late/opt.h".to_string()));
        assert!(!asked.contains(&"src/opt.h".to_string()));
    }

    #[test]
    fn nativecc_shadow_marks_skips_sealed_sdk_dirs_but_keeps_project_and_dotdot_probes() {
        let verbose = "clang -cc1\n\
#include \"...\" search starts here:\n\
#include <...> search starts here:\n \
inc\n \
/tc/lib/clang/17/include\n \
/sdk/usr/include\n\
End of search list.\n";
        let ladder = read_ladder(verbose).unwrap();
        let roots = vec![LineRoot { dir: "inc".into(), kind: RungFlavor::Angle }];
        let headers = vec![
            HeaderSeen { path: "/sdk/usr/include/sys/types.h".into(), sealed: true },
            HeaderSeen { path: "/tc/lib/clang/17/include/stddef.h".into(), sealed: true },
        ];
        let probes = vec![
            IncludeProbe { name: "sys/random.h".into(), quoted: false },
            IncludeProbe { name: "../escape.h".into(), quoted: false },
        ];
        let sealed_dirs = vec!["/tc/lib/clang/17/include".into(), "/sdk/usr/include".into()];
        let facts = ShadowFacts {
            ladder: &ladder,
            roots: &roots,
            source: "src/a.c",
            headers: &headers,
            probes: &probes,
            sealed_dirs: &sealed_dirs,
        };
        let (shadows, asked) = shadow_marks(&facts);
        // Project `-I` dir and includer dirs still shadow sealed headers.
        assert!(shadows.contains(&"inc/sys/types.h".to_string()), "{shadows:?}");
        assert!(shadows.contains(&"inc/stddef.h".to_string()), "{shadows:?}");
        assert!(shadows.contains(&"src/sys/types.h".to_string()), "{shadows:?}");
        // Sealed earlier toolchain dir is skipped for clean relative spellings.
        assert!(!shadows.iter().any(|s| s.starts_with("/tc/lib/clang/17/include/")), "{shadows:?}");
        assert!(!shadows.iter().any(|s| s.starts_with("/sdk/usr/include/")), "{shadows:?}");
        // Clean `__has_include` skips sealed dirs but keeps project dirs.
        assert!(asked.contains(&"inc/sys/random.h".to_string()), "{asked:?}");
        assert!(!asked.contains(&"/sdk/usr/include/sys/random.h".to_string()), "{asked:?}");
        assert!(!asked.contains(&"/tc/lib/clang/17/include/sys/random.h".to_string()), "{asked:?}");
        // `..` escape probes are never skipped even under sealed dirs.
        assert!(asked.contains(&"/sdk/usr/include/../escape.h".to_string()), "{asked:?}");
    }

    fn temp_case_dir(tag: &str) -> PathBuf {
        let tmp = std::env::temp_dir().canonicalize().expect("canonical temp dir");
        let dir = tmp.join(format!("wz-cc-hdrs-{}-{tag}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clear test dir");
        }
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    #[test]
    fn nativecc_collapsed_shadow_marks_collapses_missing_dirs_and_subdir_prefixes() {
        let dir = temp_case_dir("collapse");
        let src = dir.join("src");
        let inc = dir.join("inc");
        let sys_inc = dir.join("sys_inc");
        let fw_dir = dir.join("frameworks");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&inc).unwrap();
        std::fs::create_dir_all(sys_inc.join("sys/_types")).unwrap();
        std::fs::create_dir_all(&fw_dir).unwrap();
        std::fs::write(sys_inc.join("sys/_types/_int8_t.h"), b"").unwrap();
        std::fs::write(sys_inc.join("sys/_types/_int16_t.h"), b"").unwrap();
        std::fs::write(sys_inc.join("stdio.h"), b"").unwrap();

        let missing_dir = dir.join("missing_local_inc");
        let sealed_missing = dir.join("sdk/usr/local/include");
        let ladder = SearchLadder {
            rungs: vec![
                LadderDir { dir: inc.to_string_lossy().into_owned(), framework: false },
                LadderDir { dir: fw_dir.to_string_lossy().into_owned(), framework: true },
                LadderDir { dir: sys_inc.to_string_lossy().into_owned(), framework: false },
            ],
            missing: vec![
                missing_dir.to_string_lossy().into_owned(),
                sealed_missing.to_string_lossy().into_owned(),
            ],
        };
        let roots = vec![
            LineRoot { dir: inc.to_string_lossy().into_owned(), kind: RungFlavor::Angle },
            LineRoot { dir: fw_dir.to_string_lossy().into_owned(), kind: RungFlavor::Framework },
        ];
        let headers = vec![
            HeaderSeen { path: sys_inc.join("sys/_types/_int8_t.h").to_string_lossy().into_owned(), sealed: true },
            HeaderSeen { path: sys_inc.join("sys/_types/_int16_t.h").to_string_lossy().into_owned(), sealed: true },
            HeaderSeen { path: sys_inc.join("stdio.h").to_string_lossy().into_owned(), sealed: true },
        ];
        let probes = vec![
            IncludeProbe { name: "sys/random.h".into(), quoted: false },
            IncludeProbe { name: "../escape.h".into(), quoted: false },
        ];
        let sealed_dirs = vec![sealed_missing.to_string_lossy().into_owned()];
        let facts = ShadowFacts {
            ladder: &ladder,
            roots: &roots,
            source: "src/a.c",
            headers: &headers,
            probes: &probes,
            sealed_dirs: &sealed_dirs,
        };

        let collapsed = collapsed_shadow_marks(&facts, &dir);

        // 1. Sealed missing SDK dir produces zero clean-relative absent prefixes or leaf shadows.
        let sealed_prefix = sealed_missing.to_string_lossy().into_owned();
        assert!(!collapsed.absent_prefixes.contains(&sealed_prefix), "{collapsed:?}");
        assert!(!collapsed.leaf_shadows.iter().any(|s| s.starts_with(&sealed_prefix)), "{collapsed:?}");
        // Non-clean `..` probe still tracks even under sealed missing dir.
        assert!(collapsed.leaf_asked.contains(&format!("{sealed_prefix}/../escape.h")), "{collapsed:?}");

        // 2. Non-sealed missing search dir collapses ALL shadows under it to a single mark.
        let missing_str = missing_dir.to_string_lossy().into_owned();
        assert!(collapsed.absent_prefixes.contains(&missing_str), "{collapsed:?}");
        assert!(
            !collapsed.leaf_shadows.iter().any(|s| s.starts_with(&format!("{missing_str}/"))),
            "no leaf shadows should be materialized under absent dir: {collapsed:?}"
        );

        // 3. Existing `inc` with missing `inc/sys` collapses `sys/_types/_int8_t.h`,
        //    `sys/_types/_int16_t.h`, and `sys/random.h` to a SINGLE `inc/sys` mark,
        //    while keeping top-level leaf `inc/stdio.h`.
        let inc_str = inc.to_string_lossy().into_owned();
        assert!(collapsed.absent_prefixes.contains(&format!("{inc_str}/sys")), "{collapsed:?}");
        assert!(!collapsed.absent_prefixes.contains(&format!("{inc_str}/sys/_types")), "{collapsed:?}");
        assert!(!collapsed.leaf_shadows.iter().any(|s| s.starts_with(&format!("{inc_str}/sys/"))), "{collapsed:?}");
        assert!(!collapsed.leaf_asked.iter().any(|s| s.starts_with(&format!("{inc_str}/sys/"))), "{collapsed:?}");
        assert!(collapsed.leaf_shadows.contains(&format!("{inc_str}/stdio.h")), "{collapsed:?}");

        // 4. Existing framework dir collapses `sys/...` to `frameworks/sys.framework`.
        let fw_str = fw_dir.to_string_lossy().into_owned();
        assert!(collapsed.absent_prefixes.contains(&format!("{fw_str}/sys.framework")), "{collapsed:?}");
        assert!(!collapsed.leaf_shadows.iter().any(|s| s.starts_with(&format!("{fw_str}/sys.framework/"))), "{collapsed:?}");

        // 5. Includer dir `src` collapses missing `src/sys` to a single mark and keeps `src/stdio.h`.
        assert!(collapsed.absent_prefixes.contains(&"src/sys".to_string()), "{collapsed:?}");
        assert!(collapsed.leaf_shadows.contains(&"src/stdio.h".to_string()), "{collapsed:?}");
        assert!(!collapsed.leaf_shadows.iter().any(|s| s.starts_with("src/sys/")), "{collapsed:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_collapsed_shadow_marks_does_not_collapse_dangling_symlink_or_regular_file_prefix() {
        let dir = temp_case_dir("non-collapse");
        let inc = dir.join("inc");
        let sys_inc = dir.join("sys_inc");
        std::fs::create_dir_all(&inc).unwrap();
        std::fs::create_dir_all(sys_inc.join("sys")).unwrap();
        std::fs::create_dir_all(sys_inc.join("reg")).unwrap();
        std::fs::write(sys_inc.join("sys/a.h"), b"").unwrap();
        std::fs::write(sys_inc.join("reg/b.h"), b"").unwrap();
        // `inc/sys` is a dangling symlink; `inc/reg` is a regular file. Neither is `NotFound`!
        std::os::unix::fs::symlink(dir.join("nowhere"), inc.join("sys")).unwrap();
        std::fs::write(inc.join("reg"), b"file").unwrap();

        let ladder = SearchLadder {
            rungs: vec![
                LadderDir { dir: inc.to_string_lossy().into_owned(), framework: false },
                LadderDir { dir: sys_inc.to_string_lossy().into_owned(), framework: false },
            ],
            missing: Vec::new(),
        };
        let roots = vec![LineRoot { dir: inc.to_string_lossy().into_owned(), kind: RungFlavor::Angle }];
        let headers = vec![
            HeaderSeen { path: sys_inc.join("sys/a.h").to_string_lossy().into_owned(), sealed: true },
            HeaderSeen { path: sys_inc.join("reg/b.h").to_string_lossy().into_owned(), sealed: true },
        ];
        let facts = ShadowFacts {
            ladder: &ladder,
            roots: &roots,
            source: "a.c",
            headers: &headers,
            probes: &[],
            sealed_dirs: &[],
        };
        let collapsed = collapsed_shadow_marks(&facts, &dir);
        let inc_str = inc.to_string_lossy().into_owned();
        assert!(!collapsed.absent_prefixes.contains(&format!("{inc_str}/sys")), "{collapsed:?}");
        assert!(!collapsed.absent_prefixes.contains(&format!("{inc_str}/reg")), "{collapsed:?}");
        assert!(collapsed.leaf_shadows.contains(&format!("{inc_str}/sys/a.h")), "{collapsed:?}");
        assert!(collapsed.leaf_shadows.contains(&format!("{inc_str}/reg/b.h")), "{collapsed:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_shadow_marks_deduplicates_alternating_includers_and_matches_angle_vs_quoted_rules() {
        let verbose = "clang -cc1\n\
#include \"...\" search starts here:\n\
#include <...> search starts here:\n \
inc\n \
/sys/include\n\
End of search list.\n";
        let ladder = read_ladder(verbose).unwrap();
        let roots = vec![LineRoot { dir: "inc".into(), kind: RungFlavor::Angle }];
        let headers = vec![
            HeaderSeen { path: "inc/a.h".into(), sealed: false },
            HeaderSeen { path: "src/b.h".into(), sealed: false },
            HeaderSeen { path: "inc/c.h".into(), sealed: false },
            HeaderSeen { path: "src/d.h".into(), sealed: false },
            HeaderSeen { path: "/sys/include/sys.h".into(), sealed: false },
        ];
        let probes = vec![
            IncludeProbe { name: "ang.h".into(), quoted: false },
            IncludeProbe { name: "quo.h".into(), quoted: true },
        ];
        let facts = ShadowFacts { ladder: &ladder, roots: &roots, source: "src/tu.c", headers: &headers, probes: &probes, sealed_dirs: &[] };
        let (shadows, asked) = shadow_marks(&facts);
        // No duplicates and exact angle vs quoted handling when `inc` is both an includer and a rung.
        assert_eq!(shadows.iter().filter(|s| s.as_str() == "src/sys.h").count(), 1);
        assert!(asked.contains(&"inc/ang.h".to_string()));
        assert!(!asked.contains(&"src/ang.h".to_string()));
        assert!(asked.contains(&"src/quo.h".to_string()));
        assert!(asked.contains(&"inc/quo.h".to_string()));
    }

    #[test]
    fn nativecc_sdk_metadata_needs_no_search_directory() {
        let ladder = read_ladder(VERBOSE).unwrap();
        let sdk_roots = vec![PathBuf::from("/sdk")];
        let seen = |path: &str| vec![HeaderSeen { path: path.into(), sealed: true }];
        let lost = |headers: &[HeaderSeen]| {
            first_unplaced_header(headers, &ladder, "src/a.c", &sdk_roots).map(|h| h.path.clone())
        };
        assert_eq!(lost(&seen("/sdk/SDKSettings.json")), None);
        assert_eq!(lost(&seen("/sdk/SDKSettings.plist")), None);
        for path in ["/elsewhere/SDKSettings.json", "/sdk/other.json"] {
            assert_eq!(lost(&seen(path)).as_deref(), Some(path));
        }
    }

    #[test]
    fn nativecc_earlier_shadow_dirs_skips_project_dirs_already_in_rungs_before() {
        let inc = LadderDir { dir: "inc".into(), framework: false };
        let fw_inc = LadderDir { dir: "inc".into(), framework: true };
        let late = LadderDir { dir: "late".into(), framework: false };
        let before = vec![inc.clone()];
        let project = vec![inc.clone(), fw_inc.clone(), late.clone()];
        let earlier = earlier_shadow_dirs(&[], &[], &before, &project, false);
        assert_eq!(earlier, vec![&inc, &fw_inc, &late]);
    }

    #[test]
    fn nativecc_prefix_collapser_deduplicates_equivalent_spellings() {
        let dir = temp_case_dir("prefix-dedup");
        let inc = dir.join("inc");
        std::fs::create_dir_all(&inc).unwrap();
        let abs_inc = inc.to_string_lossy().into_owned();

        let mut collapser = PrefixCollapser::new(&dir);
        assert!(collapser.try_collapse(&plain("inc"), "sys/a.h", true));
        assert_eq!(collapser.probe_count, 2, "only `inc` and `inc/sys` should be probed");

        assert!(collapser.try_collapse(&plain("./inc"), "sys/b.h", true));
        assert!(collapser.try_collapse(&plain(&abs_inc), "sys/c.h", true));
        assert_eq!(collapser.probe_count, 2, "equivalent spellings must reuse full_cache");

        assert!(collapser.absent.contains("inc/sys"));
        assert!(collapser.absent.contains("./inc/sys"));
        assert!(collapser.absent.contains(&format!("{abs_inc}/sys")));

        // `..` is never collapsed across potential symlinks.
        assert_eq!(
            join_strip_curdir(&dir, Path::new("link/../real")),
            dir.join("link").join("..").join("real")
        );

        // Framework spelling without normal inner component returns false without probing.
        let mut fw_collapser = PrefixCollapser::new(&dir);
        assert!(!fw_collapser.try_collapse(&LadderDir { dir: "inc".into(), framework: true }, "Foo/.", true));
        assert_eq!(fw_collapser.probe_count, 1, "only `inc` is probed before returning false");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
