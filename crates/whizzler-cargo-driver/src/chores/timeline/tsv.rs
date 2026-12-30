//! Reads the timing log (§3.8): the plugin's `phase`, `work`, `delta`, `snapshot`
//! rows and the binary's `unit`, `cc`, `ccid`, `build`, `patch` rows (Appendix A §6).
//! Unknown or malformed lines are counted and skipped.

/// One parsed timing-log row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClockMark {
    /// Plugin or binary: `phase <crate> <phase> <start_us> <end_us> [<tag>]`.
    Phase { krate: String, phase: String, start_us: u64, end_us: u64, tag: Option<String> },
    /// Plugin: `work <crate> opt|codegen <us> <at_us> <tag>`.
    Work { krate: String, kind: String, us: u64, at_us: u64 },
    /// Plugin: `delta <crate> <diff_us> <lower_us> <codegen_us> <bytes> <tag>`.
    Delta { krate: String, diff_us: u64, lower_us: u64, codegen_us: u64, bytes: u64 },
    /// Plugin: `snapshot <crate> <route> …` (kept for counting only).
    Snapshot { krate: String },
    /// Binary: `unit <crate> <target> <types> <start_us> <end_us> <hit|miss> <backend> <detail> <tag>`.
    Unit {
        krate: String,
        target: String,
        crate_types: String,
        start_us: u64,
        end_us: u64,
        hit: bool,
        backend: String,
        detail: String,
        tag: Option<String>,
    },
    /// Binary: `cc <file> <start_us> <end_us> <hit|miss>`.
    Cc { file: String, start_us: u64, end_us: u64, hit: bool },
    /// Binary: `ccid <file> <spent_us> <memo|fresh>`.
    CcIdentity { file: String, spent_us: u64, recalled: bool },
    /// Binary: `build <start_us> <end_us> <exit>`.
    Build { start_us: u64, end_us: u64, exit: i32 },
    /// Binary: `patch <compile_us> <patch_us> <roots>`.
    Patch { compile_us: u64, patch_us: u64, roots: u32 },
}

/// A parsed log and how many lines were not understood.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClockTape {
    pub marks: Vec<ClockMark>,
    pub skipped: usize,
}

fn hit_word(word: &str) -> Option<bool> {
    match word {
        "hit" => Some(true),
        "miss" => Some(false),
        _ => None,
    }
}

fn recalled_word(word: &str) -> Option<bool> {
    match word {
        "memo" => Some(true),
        "fresh" => Some(false),
        _ => None,
    }
}

fn tag_col(fields: &[&str], index: usize) -> Option<String> {
    fields
        .get(index)
        .copied()
        .filter(|v| !v.is_empty() && *v != "-")
        .map(str::to_string)
}

/// Parses one line; `None` for anything not recognised.
pub fn read_mark(line: &str) -> Option<ClockMark> {
    let f: Vec<&str> = line.trim_end_matches(['\r', '\n']).split('\t').collect();
    let num = |i: usize| f.get(i).and_then(|v| v.parse::<u64>().ok());
    let text = |i: usize| f.get(i).map(|v| v.to_string());
    Some(match *f.first()? {
        "phase" if f.len() >= 5 => ClockMark::Phase {
            krate: text(1)?,
            phase: text(2)?,
            start_us: num(3)?,
            end_us: num(4)?,
            tag: tag_col(&f, 5),
        },
        "work" if f.len() >= 5 => ClockMark::Work { krate: text(1)?, kind: text(2)?, us: num(3)?, at_us: num(4)? },
        "delta" if f.len() >= 6 => ClockMark::Delta {
            krate: text(1)?,
            diff_us: num(2)?,
            lower_us: num(3)?,
            codegen_us: num(4)?,
            bytes: num(5)?,
        },
        "snapshot" if f.len() >= 2 => ClockMark::Snapshot { krate: text(1)? },
        "unit" if f.len() >= 9 => ClockMark::Unit {
            krate: text(1)?,
            target: text(2)?,
            crate_types: text(3)?,
            start_us: num(4)?,
            end_us: num(5)?,
            hit: hit_word(f[6])?,
            backend: text(7)?,
            detail: text(8)?,
            tag: tag_col(&f, 9),
        },
        "cc" if f.len() >= 5 => ClockMark::Cc { file: text(1)?, start_us: num(2)?, end_us: num(3)?, hit: hit_word(f[4])? },
        "ccid" if f.len() >= 4 => ClockMark::CcIdentity {
            file: text(1)?,
            spent_us: num(2)?,
            recalled: recalled_word(f[3])?,
        },
        "build" if f.len() >= 4 => ClockMark::Build { start_us: num(1)?, end_us: num(2)?, exit: f[3].parse().ok()? },
        "patch" if f.len() >= 4 => ClockMark::Patch { compile_us: num(1)?, patch_us: num(2)?, roots: f[3].parse().ok()? },
        _ => return None,
    })
}

/// Parses a whole log.
pub fn read_tape(text: &str) -> ClockTape {
    let mut tape = ClockTape::default();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        match read_mark(line) {
            Some(mark) => tape.marks.push(mark),
            None => tape.skipped += 1,
        }
    }
    tape
}

#[cfg(test)]
pub(crate) const FIXTURE_LOG: &str = "\
unit\tserde\tx86_64-unknown-linux-gnu\tlib\t1000\t401000\tmiss\twhizzler\t-\tt1
unit\tlibc\tx86_64-unknown-linux-gnu\tlib\t0\t100000\thit\tdepot\tclone\tt2
unit\tapp\tx86_64-unknown-linux-gnu\tbin\t402000\t902000\tmiss\twhizzler\t-\tt3
phase\tserde\tbackend\t1000\t300000\tt1
phase\tapp\tlink\t800000\t902000\tt3
work\tserde\topt\t50000\t200000\tt1
work\tserde\tcodegen\t120000\t300000\tt1
delta\tapp\t1000\t2000\t3000\t4096\tt3
snapshot\tapp\tcold\ta\tb\tc\td\te\tf\tg\th
cc\tsrc/zlib.c\t5000\t25000\thit
build\t0\t905000\t0
patch\t12000\t3000\t4
garbage line
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsv_reads_plugin_and_binary_rows() {
        let tape = read_tape(FIXTURE_LOG);
        assert_eq!(tape.skipped, 1);
        assert_eq!(tape.marks.len(), 12);
        assert_eq!(
            tape.marks[0],
            ClockMark::Unit {
                krate: "serde".into(),
                target: "x86_64-unknown-linux-gnu".into(),
                crate_types: "lib".into(),
                start_us: 1000,
                end_us: 401000,
                hit: false,
                backend: "whizzler".into(),
                detail: "-".into(),
                tag: Some("t1".into()),
            }
        );
        assert!(matches!(&tape.marks[3], ClockMark::Phase { phase, tag, .. } if phase == "backend" && tag.as_deref() == Some("t1")));
        assert!(matches!(&tape.marks[5], ClockMark::Work { kind, us: 50000, .. } if kind == "opt"));
        assert!(matches!(&tape.marks[7], ClockMark::Delta { bytes: 4096, .. }));
        assert!(matches!(&tape.marks[8], ClockMark::Snapshot { krate } if krate == "app"));
        assert!(matches!(&tape.marks[9], ClockMark::Cc { hit: true, .. }));
        assert_eq!(tape.marks[10], ClockMark::Build { start_us: 0, end_us: 905000, exit: 0 });
        assert_eq!(tape.marks[11], ClockMark::Patch { compile_us: 12000, patch_us: 3000, roots: 4 });
        assert_eq!(read_mark("unit\ta\tb\tc\t1\t2\tmaybe\tw\t-\tt"), None);
    }

    #[test]
    fn tsv_reads_ccid_and_optional_tags() {
        let log = "\
ccid\tsrc/a.c\t12\tfresh
ccid\tsrc/b.c\t3\tmemo
phase\tgear\tinputs\t3\t9
phase\tserde\tbackend\t1\t2\t-
unit\tfoo\tx86_64\tlib\t0\t1000\tmiss\twhizzler\t-
";
        let tape = read_tape(log);
        assert_eq!(tape.skipped, 0);
        assert_eq!(tape.marks[0], ClockMark::CcIdentity { file: "src/a.c".into(), spent_us: 12, recalled: false });
        assert_eq!(tape.marks[1], ClockMark::CcIdentity { file: "src/b.c".into(), spent_us: 3, recalled: true });
        assert!(matches!(&tape.marks[2], ClockMark::Phase { tag: None, .. }));
        assert!(matches!(&tape.marks[3], ClockMark::Phase { tag: None, .. }));
        assert!(matches!(&tape.marks[4], ClockMark::Unit { tag: None, .. }));
        assert_eq!(read_mark("ccid\tsrc/a.c\t12\tbad"), None);
    }
}
