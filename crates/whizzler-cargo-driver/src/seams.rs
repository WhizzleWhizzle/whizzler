//! Every data type that crosses a part boundary (design D4.3).
//!
//! Part A defines these; parts B and C fill in the hooks that use them and never
//! change their shape. The B-owned recorders (`RunDirLayout`, `RunJournal`,
//! `ClockLog`) ship here with no-op bodies until part B replaces them.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::envplan::knobs::Knobs;
use crate::voice::Voice;

pub use crate::doctool::{prepare as doctool_prepare, run as doctool_run};
pub use crate::frontdesk::drive as frontdesk_drive;
pub use crate::hotedit::{attempt as hotedit_attempt, note_build as hotedit_note_build, note_unit as hotedit_note_unit};
pub use crate::nativecc::{
    prepare as nativecc_prepare, run as nativecc_run, run_identity_probe as nativecc_run_identity_probe,
};
pub use crate::pool::{compile as pool_compile, prewarm as pool_prewarm};
pub use crate::rustcwrap::run as rustcwrap_run;
pub use crate::selfmodes::stage_base;
pub use crate::splice::{redirect_for as splice_redirect_for, run as splice_run};
pub use crate::toolchain::checkup_view as toolchain_checkup_view;

/// The process exit status a role or command finished with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunCode(pub i32);

/// What every user command gets: output, knobs, home, cwd and identity.
pub struct Ctx {
    pub voice: Voice,
    pub knobs: Knobs,
    pub home: PathBuf,                 // whizzler_depot::home_base()
    pub cwd: PathBuf,
    pub self_exe: PathBuf,             // canonical current_exe
    pub toolchain_arg: Option<String>, // from +toolchain
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Whizzler,
    WhizzlerV2,
    Llvm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuBudget {
    Adaptive,
    Quiet,
    Full,
    Cores(std::num::NonZeroU32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkerChoice {
    Auto,
    Ld64,
    Wild,
    Mold,
    Lld,
    System,
}

impl LinkerChoice {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "ld64" => Some(Self::Ld64),
            "wild" => Some(Self::Wild),
            "mold" => Some(Self::Mold),
            "lld" | "lld-link" => Some(Self::Lld),
            "system" => Some(Self::System),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ld64 => "ld64",
            Self::Wild => "wild",
            Self::Mold => "mold",
            Self::Lld => "lld",
            Self::System => "system",
        }
    }
}

/// The whizzler-only build flags (Appendix A §2), already removed from the Cargo words.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildFlags {
    pub codegen: Option<Backend>,
    pub macros: Option<Backend>,
    pub landing_pads: bool,
    pub uncached: bool,
    pub on_demand: bool,
    pub cpu: Option<CpuBudget>,
    pub linker: Option<LinkerChoice>,
    pub no_dev_dylib: bool,
    pub jobs_frontend: Option<u32>,
    pub explain_misses: bool,
    pub all_tests: bool,
    pub fast_deps: bool,
    pub full_throttle: bool,
}

/// A Cargo-driving command as the user typed it.
#[derive(Clone, Debug)]
pub struct CargoRun {
    pub subcommand: OsString, // as typed, alias not yet resolved
    pub args: Vec<OsString>,  // everything after the subcommand, whizzler build flags removed, order kept
    pub flags: BuildFlags,
}

/// What `checkup` needs from toolchain resolution (part B).
#[derive(Clone, Debug)]
pub struct ToolchainView {
    pub active: String,
    pub source: String,
    pub toolchain_file: Option<PathBuf>,
    pub plugin: Option<PathBuf>,
    pub plugin_match: Result<String, String>,
    pub skew: Option<String>,
}

/// One build, as planned by the front end (part B).
pub struct BuildPlan {
    pub ctx_cwd: PathBuf,
    pub cargo: PathBuf,
    pub rustc: PathBuf,
    pub toolchain: String,
    pub compiler_banner: String,
    pub host: String,
    pub targets: Vec<String>,
    pub profile: String,
    pub yard: PathBuf,
    pub shelf: PathBuf,
    pub yard_is_scratch: bool,
    pub setup_print: String,
    pub engine_id: String,
    pub plugin: Option<PathBuf>,
    pub nightly_ok: bool,
    pub cargo_words: Vec<OsString>,
    pub subcommand: String,
    pub env: ConductorEnv,
    pub depot: Option<whizzler_depot::Depot>,
}

/// The session directory of the running build (`__WHIZZLER_SESSION` names its events file).
pub struct RunDirLayout {
    pub dir: PathBuf,
    pub events: PathBuf,
    pub memos: PathBuf,
    pub linker_answers: PathBuf,
    pub delta_dropped: PathBuf,
    pub tc_fingerprint: PathBuf,
}

impl RunDirLayout {
    /// The layout around the events file named by `__WHIZZLER_SESSION` (set, non-empty,
    /// absolute); `None` outside a build.
    pub fn read_from_env() -> Option<RunDirLayout> {
        let events = RunJournal::read_from_env()?.path;
        Some(RunDirLayout::under(events.parent()?))
    }

    /// The layout of the session directory `dir`.
    pub fn under(dir: &Path) -> RunDirLayout {
        use crate::session::rundir::{
            DELTA_DROPPED_LEAF, EVENTS_LEAF, LINKER_ANSWERS_LEAF, MEMOS_LEAF, TC_FINGERPRINT_LEAF,
        };
        RunDirLayout {
            dir: dir.to_path_buf(),
            events: dir.join(EVENTS_LEAF),
            memos: dir.join(MEMOS_LEAF),
            linker_answers: dir.join(LINKER_ANSWERS_LEAF),
            delta_dropped: dir.join(DELTA_DROPPED_LEAF),
            tc_fingerprint: dir.join(TC_FINGERPRINT_LEAF),
        }
    }
}

/// One session-log record (Appendix A §6 tags).
pub enum JournalEntry<'a> {
    Hit { krate: &'a str, bytes: u64, ms: u64, method: &'a str },
    Miss { krate: &'a str, bytes: u64, ms: u64, stored: bool },
    Cc { hit: bool, file: &'a str },
    Fail { krate: &'a str, reason: &'a str },
    Llvm { krate: &'a str, reason: &'a str },
    Eager { krate: &'a str },
    HostMacro { what: &'a str, krate: &'a str }, // retry|clear|note|fallback
    NoDaemon { reason: &'a str },
    Echo { line: &'a str }, // linker stderr to replay after the build
}

/// The session log writer (part B).
pub struct RunJournal {
    pub path: PathBuf,
}

impl RunJournal {
    /// The session log named by `__WHIZZLER_SESSION` (set, non-empty, absolute).
    pub fn read_from_env() -> Option<RunJournal> {
        let path = PathBuf::from(std::env::var_os(crate::envplan::names::SESSION)?);
        (!path.as_os_str().is_empty() && path.is_absolute()).then_some(RunJournal { path })
    }

    /// Appends one record in a single write (`O_APPEND`, created 0600); errors are ignored.
    pub fn append(&self, entry: &JournalEntry<'_>) {
        crate::session::append_log_line(&self.path, &crate::session::render_journal_line(entry));
    }
}

/// A depot notice raised inside a compiler call: to the session log, which the front
/// end echoes after the build. Outside a whizzler build there is no log and it is dropped.
pub fn depot_line_to_session(line: &str) {
    if let Some(log) = RunJournal::read_from_env() {
        log.append(&JournalEntry::Echo { line });
    }
}

/// One timing-log row written by the binary (Appendix A §6).
pub enum ClockRow<'a> {
    Unit {
        krate: &'a str,
        target: &'a str,
        crate_types: &'a str,
        start_us: u64,
        end_us: u64,
        hit: bool,
        backend: &'a str,
        detail: &'a str,
        tag: &'a str,
    },
    Cc { file: &'a str, start_us: u64, end_us: u64, hit: bool },
    /// `ccid\t{file}\t{spent_us}\t{memo|fresh}`: the compiler identity cost of a cached C/C++ call.
    CcIdentity { file: &'a str, spent_us: u64, recalled: bool },
    Build { start_us: u64, end_us: u64, exit: i32 },
    Patch { compile_us: u64, patch_us: u64, roots: u32 },
    /// `phase\t{krate}\t{phase}\t{start_us}\t{end_us}`: time the binary spent on one step of a unit.
    Phase { krate: &'a str, phase: &'a str, start_us: u64, end_us: u64 },
}

/// The timing log writer (part B).
pub struct ClockLog {
    pub path: PathBuf,
}

impl ClockLog {
    /// The timing log named by `WHIZZLER_TIMINGS_LOG` (set and non-empty).
    pub fn read_from_env() -> Option<ClockLog> {
        let path = PathBuf::from(std::env::var_os(crate::envplan::names::TIMINGS_LOG)?);
        (!path.as_os_str().is_empty()).then_some(ClockLog { path })
    }

    /// Appends one row in a single write (`O_APPEND`, created 0600); errors are ignored.
    pub fn append(&self, row: &ClockRow<'_>) {
        crate::session::append_log_line(&self.path, &crate::session::render_clock_row(row));
    }
}

/// Handed to fast edit after every successful plugin unit.
pub struct UnitFacts<'a> {
    pub rlib: Option<&'a Path>,
    pub depinfo: Option<&'a Path>,
    pub depinfo_text: Option<&'a str>,
    pub cwd: &'a Path,
    pub rustc: &'a Path,
    pub args: &'a [String],
    pub env: &'a ConductorEnv,
    pub pkg_home: Option<&'a Path>,
    pub tree_top: Option<&'a Path>,
    pub setup_print: &'a str,
    pub crate_name: &'a str,
    pub yields_exe: bool,
    pub outputs: &'a [PathBuf],
}

/// A compile the rustc wrapper offers to the pool (part C).
pub struct CompileAsk<'a> {
    pub rustc: &'a Path,
    pub args: &'a [String],
    pub cwd: &'a Path,
    pub env: &'a ConductorEnv,
    pub engine_id: &'a str,
    pub plugin: &'a Path,
    pub affinity: &'a str,
    pub delta_rlib: Option<&'a Path>,
    pub changed_files: &'a [PathBuf],
    pub prune_untouched: bool,
}

/// Where the pool client forwards a unit's output.
pub trait DiagSink {
    fn stderr_line(&mut self, line: &[u8]);
    fn stdout_bytes(&mut self, bytes: &[u8]);
}

/// What the pool did with a compile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PoolVerdict {
    NotHandled, // caller spawns rustc
    Done { exit: i32, compile_ms: f64, delta_hit: bool, standalone_published: bool },
}

/// What fast edit did before Cargo runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotOutcome {
    Skipped,
    Unchanged,
    Patched,
    NeedsRefresh, // next Cargo run gets WHIZZLER_DELTA=refresh
}

/// The linker redirect the rustc wrapper adds to a dev executable unit (part C).
pub struct LinkerRedirect {
    pub rustc_args: Vec<String>,
    pub env: Vec<(OsString, OsString)>,
}

/// The facts of a unit that decide whether the patch-linker may link it.
pub struct UnitShape<'a> {
    pub target: &'a str,
    pub host: &'a str,
    pub dev_exe: bool,
    pub user_linker: bool,
    pub opt: bool,
    pub stripped: bool,
}
