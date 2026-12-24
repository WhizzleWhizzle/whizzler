//! Headers (§2.2 item 4): the header set from a depfile, the compiler's include
//! search list, and the "shadow" paths that would change the compile if a file
//! appeared there later (earlier search roots, the includers' own directories, and
//! for system headers every project root). `__has_include` names get the same
//! treatment, with their present/absent state recorded.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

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

/// The spelling an `#include` would use to find `path` in `dir`.
fn spelling_in(path: &str, dir: &LadderDir) -> Option<String> {
    let rel = Path::new(path).strip_prefix(&dir.dir).ok()?;
    let rel = rel.to_str()?;
    if rel.is_empty() {
        return None;
    }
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
    !p.is_absolute() && !p.components().any(|c| matches!(c, std::path::Component::ParentDir))
}

/// The candidate paths that must stay absent for the recorded headers to be the ones
/// found (callers drop candidates that exist now), and the candidates whose
/// existence answers a `__has_include`. Both sorted, without repeats.
pub fn shadow_marks(facts: &ShadowFacts<'_>) -> (Vec<String>, Vec<String>) {
    // Includer directories: `-include` files are found from the working directory,
    // quoted includes from the includer's directory first.
    let mut includers: Vec<LadderDir> = vec![plain("."), plain(&parent_text(facts.source))];
    for h in facts.headers.iter().filter(|h| !h.sealed) {
        includers.push(plain(&parent_text(&h.path)));
    }
    includers.dedup();
    let project: Vec<LadderDir> = facts
        .roots
        .iter()
        .map(|r| LadderDir { dir: r.dir.clone(), framework: r.kind == RungFlavor::Framework })
        .collect();
    let missing: Vec<LadderDir> = facts.ladder.missing.iter().map(|d| plain(d)).collect();
    let is_sealed_dir = |dir: &LadderDir| facts.sealed_dirs.iter().any(|s| s == &dir.dir);
    let mut shadows = BTreeSet::new();
    for header in facts.headers {
        for (at, rung) in facts.ladder.rungs.iter().enumerate() {
            let Some(spelling) = spelling_in(&header.path, rung) else { continue };
            let clean_rel = is_clean_relative(&spelling);
            let in_project = project.iter().any(|p| p.dir == rung.dir);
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
                    && spot != header.path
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
            if !probe.quoted && includers.contains(dir) && !facts.ladder.rungs.contains(dir) {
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
/// search list, spelled relative (found from an includer), or next to the source.
/// A header we cannot place makes the entry unsafe to store.
pub fn header_placed(path: &str, ladder: &SearchLadder, source: &str) -> bool {
    let p = Path::new(path);
    p.is_relative() || ladder.rungs.iter().any(|r| spelling_in(path, r).is_some()) || p.parent() == Path::new(source).parent()
}

/// `path` resolved against the working directory.
pub fn on_disk(cwd: &Path, path: &str) -> PathBuf {
    cwd.join(path)
}

#[cfg(test)]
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
}
