//! The declarative command table: one table drives both parsing and help (Appendix A §1).

/// What a flag's value must look like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchOperand {
    /// One of these format spellings.
    Format(&'static [&'static str]),
    Age,
    Size,
    Duration,
    Count,
    /// `ADDR:PORT` (`depot share --bind`).
    Address,
    /// Any UTF-8 text or path; checked further by the command itself.
    Free,
}

/// A flag of a command.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceSwitch {
    pub long: &'static str,
    pub short: Option<&'static str>,
    /// `Some((placeholder, kind))` when the flag takes a value.
    pub value: Option<(&'static str, SwitchOperand)>,
    pub help: &'static str,
}

/// A positional argument of a command.
#[derive(Clone, Copy, Debug)]
pub struct OperandSheet {
    pub name: &'static str,
    pub required: bool,
    pub many: bool,
}

/// What follows a command's own options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    /// Nothing: every argument is the command's own.
    Closed,
    /// `timeline`: the first positional starts a Cargo command taken verbatim.
    CargoCommand,
    /// `live`: unknown arguments go to `cargo run`, and `--` starts the app arguments.
    RunArgs,
}

/// One command or subcommand.
#[derive(Clone, Copy, Debug)]
pub struct VerbSheet {
    /// The words after `whizzler`, e.g. `["depot", "trim"]`.
    pub path: &'static [&'static str],
    pub summary: &'static str,
    pub long: &'static str,
    /// The usage lines after `whizzler `.
    pub usage: &'static [&'static str],
    pub flags: &'static [SurfaceSwitch],
    pub positionals: &'static [OperandSheet],
    /// Subcommand names (groups only).
    pub subcommands: &'static [&'static str],
    /// The subcommand a bare group runs.
    pub default_sub: Option<&'static str>,
    pub tail: Tail,
}

pub const TEXT_JSON: &[&str] = &["text", "json"];
pub const TEXT_JSON_HTML: &[&str] = &["text", "json", "html"];

const FORMAT_TEXT_JSON: SurfaceSwitch = SurfaceSwitch {
    long: "--format",
    short: None,
    value: Some(("FORMAT", SwitchOperand::Format(TEXT_JSON))),
    help: "Output format: text or json (default: text)",
};

const DIR_OPTION_SHEET: SurfaceSwitch = SurfaceSwitch {
    long: "--dir",
    short: None,
    value: Some(("DIR", SwitchOperand::Free)),
    help: "Act as if run in DIR (default: the nearest Cargo workspace root, otherwise the current directory)",
};

const GLOBAL_OPTION_SHEET: SurfaceSwitch = SurfaceSwitch {
    long: "--global",
    short: None,
    value: None,
    help: "Apply to every project; cannot be combined with --dir",
};

const fn command(path: &'static [&'static str], summary: &'static str, long: &'static str) -> VerbSheet {
    VerbSheet {
        path,
        summary,
        long,
        usage: &[],
        flags: &[],
        positionals: &[],
        subcommands: &[],
        default_sub: None,
        tail: Tail::Closed,
    }
}

pub const KIT: VerbSheet = VerbSheet {
    usage: &["kit [--format <FORMAT>]", "kit deploy [options]", "kit upgrade [<RELEASE>] [options]"],
    flags: &[SurfaceSwitch {
        long: "--format",
        short: None,
        value: Some(("FORMAT", SwitchOperand::Format(TEXT_JSON))),
        help: "Output format of the installation summary: text or json (default: text)",
    }],
    subcommands: &["deploy", "upgrade"],
    ..command(
        &["kit"],
        "Show, set up or upgrade the whizzler installation (binary, whizzlerd, plugins).",
        "Without a subcommand it is read-only. It prints the installed version and channel, $WHIZZLER_HOME, the \
         whizzlerd path, every plugin slot with its toolchain, and whether bin/ is on PATH.",
    )
};

pub const KIT_DEPLOY: VerbSheet = VerbSheet {
    usage: &["kit deploy [--plugin <FILE>]... [--whizzlerd <FILE>] [--toolchain <NAME>]"],
    flags: &[
        SurfaceSwitch {
            long: "--plugin",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "A plugin to install; repeatable. Each file is matched to its toolchain by its rustc_driver hash \
                   (default: the plugin next to the running binary)",
        },
        SurfaceSwitch {
            long: "--whizzlerd",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "The whizzlerd to install (default: the whizzlerd next to the running binary)",
        },
        SurfaceSwitch {
            long: "--toolchain",
            short: None,
            value: Some(("NAME", SwitchOperand::Free)),
            help: "Pin the slot and marker toolchain name for a single --plugin (default: detected)",
        },
    ],
    ..command(
        &["kit", "deploy"],
        "Install whizzler, whizzlerd and the backend plugin into $WHIZZLER_HOME.",
        "Copies the running whizzler and the whizzlerd next to it into $WHIZZLER_HOME/bin. Each plugin goes into the \
         slot of the toolchain it was built for, with its .rustc-version marker. On macOS it ad-hoc re-signs \
         the daemon. It halts running pool workers and warns if bin/ is not on PATH.",
    )
};

pub const KIT_UPGRADE: VerbSheet = VerbSheet {
    usage: &["kit upgrade [<RELEASE>] [--preview] [--force]"],
    flags: &[
        SurfaceSwitch {
            long: "--preview",
            short: None,
            value: None,
            help: "Report whether a newer release exists and what it would install; change nothing",
        },
        SurfaceSwitch { long: "--force", short: None, value: None, help: "Reinstall even when that version is installed" },
    ],
    positionals: &[OperandSheet { name: "RELEASE", required: false, many: false }],
    ..command(
        &["kit", "upgrade"],
        "Upgrade whizzler, whizzlerd, the plugin(s) and their toolchains to another release.",
        "Downloads the release archive and verifies SHA256SUMS.txt. It checks that the new binary runs and installs \
         every toolchain in rustc_toolchains through rustup. Under a lock on $WHIZZLER_HOME it swaps all files \
         atomically and rolls back on failure. It then halts the pool. RELEASE is stable, nightly or an exact tag \
         such as v2.0.0 (default: the channel of the installed build).",
    )
};

pub const CHECKUP: VerbSheet = VerbSheet {
    usage: &["checkup [--format <FORMAT>]"],
    flags: &[SurfaceSwitch {
        long: "--format",
        short: None,
        value: Some(("FORMAT", SwitchOperand::Format(TEXT_JSON))),
        help: "Output format: text or json, an array of {check, status, detail, hint} (default: text)",
    }],
    ..command(
        &["checkup"],
        "Check that whizzler, its plugin, daemon, toolchain and depot work together.",
        "Runs read-only checks: PATH, host, toolchain and the project toolchain file, plugin presence, trust and \
         match, version skew, whizzlerd, socket dir, linker (Linux glibc), C/C++ cache, the pin book, the legacy \
         config.toml, and a depot write probe with a filesystem check. It changes no cached data and every probe \
         times out. Exit 0 when nothing failed and 1 otherwise.",
    )
};

pub const DEPOT: VerbSheet = VerbSheet {
    usage: &["depot [info|where|trim|cap|sweep|audit|doctor|explain|share|pin|unpin] [options]"],
    subcommands: &["info", "where", "trim", "cap", "sweep", "audit", "doctor", "explain", "share", "pin", "unpin"],
    default_sub: Some("info"),
    ..command(
        &["depot"],
        "Inspect and manage the depot (whizzler's build store).",
        "Without a subcommand it runs depot info. All subcommands act on the C/C++ cache too, and trim also covers \
         build-script entries and $WHIZZLER_HOME/cache.",
    )
};

pub const DEPOT_INFO: VerbSheet = VerbSheet {
    usage: &["depot info [--format <FORMAT>]"],
    flags: &[FORMAT_TEXT_JSON],
    ..command(
        &["depot", "info"],
        "Show the depot location, size, entry counts and health.",
        "Shows the resolved root and where it came from (WHIZZLER_STORE, project pin, global pin, default), object, \
         packed and unit sizes, the C/C++ cache size, the quarantine count and whether clones are supported. It is \
         read-only.",
    )
};

pub const DEPOT_WHERE: VerbSheet = VerbSheet {
    usage: &["depot where [--dir <DIR>]"],
    flags: &[DIR_OPTION_SHEET],
    ..command(
        &["depot", "where"],
        "Print the resolved depot root and nothing else.",
        "Uses the same resolution order as builds: WHIZZLER_STORE, then the project pin, then the global pin, then \
         the default. Meant for $(whizzler depot where).",
    )
};

pub const DEPOT_TRIM: VerbSheet = VerbSheet {
    usage: &["depot trim [--unused-for <AGE>] [--shrink-to <SIZE>] [--dry-run]", "depot trim --all [--dry-run]"],
    flags: &[
        SurfaceSwitch {
            long: "--unused-for",
            short: None,
            value: Some(("AGE", SwitchOperand::Age)),
            help: "Remove entries not used for AGE, for example 30d (units s, m, h, d, w)",
        },
        SurfaceSwitch {
            long: "--shrink-to",
            short: None,
            value: Some(("SIZE", SwitchOperand::Size)),
            help: "Evict least-recently-used entries until the total is at most SIZE, for example 20G",
        },
        SurfaceSwitch { long: "--all", short: None, value: None, help: "Empty the depot; must be used alone" },
        SurfaceSwitch {
            long: "--dry-run",
            short: None,
            value: None,
            help: "Compute exact entries and bytes that would be freed without deleting anything",
        },
    ],
    ..command(
        &["depot", "trim"],
        "Remove depot entries by age or total size, or remove everything.",
        "At least one selector (--unused-for, --shrink-to, --all) is required. --unused-for and --shrink-to can be \
         combined: age first, then least-recently-used entries until the size fits. It covers the main depot, the \
         C/C++ cache, build-script entries and $WHIZZLER_HOME/cache, and prints the entries and bytes freed. \
         Anything used within the last hour is kept.",
    )
};

pub const DEPOT_CAP: VerbSheet = VerbSheet {
    usage: &["depot cap [<SPEC>] [--format <FORMAT>]"],
    flags: &[FORMAT_TEXT_JSON],
    positionals: &[OperandSheet { name: "SPEC", required: false, many: false }],
    ..command(
        &["depot", "cap"],
        "Show or configure the automatic depot size cap (<SIZE>, auto, or off).",
        "Without SPEC it shows the active automatic cap policy, effective byte limit and source. Passing a size \
         (such as 20G), auto (5% of volume clamped to 5-50 GiB) or off persists it to $WHIZZLER_HOME/depot-pins.json. \
         WHIZZLER_STORE_MAX_SIZE overrides the saved setting.",
    )
};

pub const DEPOT_SWEEP: VerbSheet = VerbSheet {
    usage: &["depot sweep [--dir <DIR>] [--profile <PROFILE>] [--unused-for <AGE>] [--dry-run] [--format <FORMAT>]"],
    flags: &[
        DIR_OPTION_SHEET,
        SurfaceSwitch {
            long: "--profile",
            short: None,
            value: Some(("PROFILE", SwitchOperand::Free)),
            help: "Cargo profile directory to sweep: dev/debug, release, or a custom profile name (default: debug)",
        },
        SurfaceSwitch {
            long: "--unused-for",
            short: None,
            value: Some(("AGE", SwitchOperand::Age)),
            help: "Minimum age for superseded target/ artifacts before removal (default: 1h)",
        },
        SurfaceSwitch {
            long: "--dry-run",
            short: None,
            value: None,
            help: "Compute exact superseded target/ groups and bytes without deleting anything",
        },
        FORMAT_TEXT_JSON,
    ],
    ..command(
        &["depot", "sweep"],
        "Remove superseded hashed test binaries and stale deps from a target/ profile directory.",
        "Always keeps the newest hash per crate/binary prefix, top-level executables, and outputs pinned by \
         hot-state.json or .wz-noop-seal, and skips if Cargo holds .cargo-lock. Runs automatically in the background \
         unless WHIZZLER_TARGET_SWEEP=0.",
    )
};

pub const DEPOT_AUDIT: VerbSheet = VerbSheet {
    usage: &["depot audit [--report-only]"],
    flags: &[SurfaceSwitch {
        long: "--report-only",
        short: None,
        value: None,
        help: "List corrupt entries and move nothing",
    }],
    ..command(
        &["depot", "audit"],
        "Re-hash every depot entry and quarantine the corrupt ones.",
        "Corrupt entries are moved to the depot's sickbay. It prints one line per problem (at most 50), a summary \
         per area, and exits 1 if anything was corrupt.",
    )
};

pub const DEPOT_DOCTOR: VerbSheet = VerbSheet {
    usage: &["depot doctor [--format <FORMAT>]"],
    flags: &[FORMAT_TEXT_JSON],
    ..command(
        &["depot", "doctor"],
        "Diagnose depot health, CoW-deduped footprint, disk budgets and orphan worktrees.",
        "Combines CoW-deduped footprint, read-only integrity audit checks, volume disk budget and prunable orphan \
         Git worktree counts. It is read-only and exits 1 if integrity problems are found.",
    )
};

pub const DEPOT_EXPLAIN: VerbSheet = VerbSheet {
    usage: &["depot explain [--format <FORMAT>] [--dir <DIR>] [--before <FILE>] [--after <FILE>]"],
    flags: &[
        FORMAT_TEXT_JSON,
        SurfaceSwitch {
            long: "--dir",
            short: None,
            value: Some(("DIR", SwitchOperand::Free)),
            help: "Keylog directory containing previous/current or timestamped .keylog files",
        },
        SurfaceSwitch {
            long: "--before",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Baseline .keylog file to diff against --after",
        },
        SurfaceSwitch {
            long: "--after",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Updated .keylog file to diff against --before",
        },
    ],
    ..command(
        &["depot", "explain"],
        "Explain why unit cache keys missed by diffing recorded key logs.",
        "Compares key logs field-by-field and classifies misses as moved-toolchain, rustc-upgrade, rustflags, \
         dep-changed, source-edit, env-changed or config-changed. Reads --before/--after, --dir, WHIZZLER_KEYLOG_DIR \
         or <target>/<profile>/.wz-keylogs.",
    )
};

pub const DEPOT_SHARE: VerbSheet = VerbSheet {
    usage: &["depot share [--bind <ADDR:PORT>]"],
    flags: &[SurfaceSwitch {
        long: "--bind",
        short: None,
        value: Some(("ADDR:PORT", SwitchOperand::Address)),
        help: "Address to listen on (default 127.0.0.1:7171); use 0.0.0.0:<port> to share on the LAN",
    }],
    ..command(
        &["depot", "share"],
        "Share the depot read-only over HTTP.",
        "Other machines use it with WHIZZLER_UPSTREAM_STORE=http://<addr>. Only unit entries and objects are \
         served, read-only. It runs until Ctrl-C.",
    )
};

pub const DEPOT_PIN: VerbSheet = VerbSheet {
    usage: &["depot pin <PATH> [--global | --dir <DIR>]"],
    flags: &[GLOBAL_OPTION_SHEET, DIR_OPTION_SHEET],
    positionals: &[OperandSheet { name: "PATH", required: true, many: false }],
    ..command(
        &["depot", "pin"],
        "Pin the depot root to PATH for this project, or for every project with --global.",
        "Writes the pin book $WHIZZLER_HOME/depot-pins.json: a project pin for the project, or the global pin with \
         --global. WHIZZLER_STORE still overrides it.",
    )
};

pub const DEPOT_UNPIN: VerbSheet = VerbSheet {
    usage: &["depot unpin [--global | --dir <DIR>]"],
    flags: &[GLOBAL_OPTION_SHEET, DIR_OPTION_SHEET],
    ..command(
        &["depot", "unpin"],
        "Remove a project or global depot pin.",
        "Removes the entry that depot pin would write for the same scope.",
    )
};

pub const FOOTPRINT: VerbSheet = VerbSheet {
    usage: &["footprint [<DIR>] [--format <FORMAT>]"],
    flags: &[FORMAT_TEXT_JSON],
    positionals: &[OperandSheet { name: "DIR", required: false, many: false }],
    ..command(
        &["footprint"],
        "Show the real disk footprint of a directory (default: the current one).",
        "Counts allocated blocks once, even when they are shared through copy-on-write clones or hard links. It \
         reports both the footprint and the apparent size, so you can see what a clone-backed target/ really \
         costs. It is read-only.",
    )
};

pub const TIMELINE: VerbSheet = VerbSheet {
    usage: &["[+toolchain] timeline [options] [<CARGO-CMD> [<ARGS>...]]", "timeline --render <FILE> [options]"],
    flags: &[
        SurfaceSwitch {
            long: "--format",
            short: None,
            value: Some(("FORMAT", SwitchOperand::Format(TEXT_JSON_HTML))),
            help: "Report format: text, json or html (default: text)",
        },
        SurfaceSwitch {
            long: "--output",
            short: Some("-o"),
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Write the report to FILE (default: stdout)",
        },
        SurfaceSwitch {
            long: "--limit",
            short: None,
            value: Some(("N", SwitchOperand::Count)),
            help: "Limit the lists to the N largest entries; 0 shows everything (default 20)",
        },
        SurfaceSwitch {
            long: "--keep-log",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Write the raw TSV timing log of this build to FILE",
        },
        SurfaceSwitch {
            long: "--render",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Report from a kept log and run no build; cannot be combined with a Cargo command or --keep-log",
        },
    ],
    tail: Tail::CargoCommand,
    ..command(
        &["timeline"],
        "Run a build and report where the time went.",
        "Runs <CARGO-CMD> (default build) with a timing log. It then reports per-crate time, phases, the critical \
         path and the depot hit rate. With --render it reads a kept log and runs no build. +toolchain and the build \
         flags apply. Options must come before the Cargo command.",
    )
};

pub const BUDGET: VerbSheet = VerbSheet {
    usage: &["budget [report|lock] [options]"],
    subcommands: &["report", "lock"],
    default_sub: Some("report"),
    ..command(
        &["budget"],
        "Rank compile-speed hotspots and enforce CI compile budgets.",
        "Without a subcommand it runs budget report. Scans workspace crate graphs and Rust ASTs for monoliths, \
         public-API fan-out, cross-crate .rmeta leaks, and hot-loop allocations, optionally joined with a \
         whizzler timeline log.",
    )
};

pub const BUDGET_REPORT: VerbSheet = VerbSheet {
    usage: &["budget [report] [--dir <DIR>] [--timeline <FILE>] [--limit <N>] [--format <FORMAT>] [-o <FILE>]"],
    flags: &[
        DIR_OPTION_SHEET,
        SurfaceSwitch {
            long: "--timeline",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Join real per-crate timings and critical-path data from a `whizzler timeline --keep-log` TSV file",
        },
        SurfaceSwitch {
            long: "--limit",
            short: None,
            value: Some(("N", SwitchOperand::Count)),
            help: "Show the N highest-impact crates (default: 20; 0 shows all)",
        },
        SurfaceSwitch {
            long: "--format",
            short: None,
            value: Some(("FORMAT", SwitchOperand::Format(TEXT_JSON_HTML))),
            help: "Output format: text, json or html (default: text)",
        },
        SurfaceSwitch {
            long: "--output",
            short: Some("-o"),
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Write the report to FILE instead of stdout",
        },
    ],
    ..command(
        &["budget", "report"],
        "Rank workspace crates by compile-speed impact and list findings.",
        "Combines workspace reverse-dependency counts and AST checks (monoliths, pub_fanout, rmeta_leak, \
         alloc_in_loop, unfinished) with optional --timeline measurements. Read-only.",
    )
};

pub const BUDGET_LOCK: VerbSheet = VerbSheet {
    usage: &["budget lock [--dir <DIR>] [--file <FILE>] [--check|--update] [--timeline <FILE>] [--format <FORMAT>]"],
    flags: &[
        DIR_OPTION_SHEET,
        SurfaceSwitch {
            long: "--file",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Lockfile path (default: <workspace>/.whizzler/budget.lock)",
        },
        SurfaceSwitch {
            long: "--check",
            short: None,
            value: None,
            help: "Fail with exit code 1 if any finding is missing from the lockfile (read-only); cannot be combined with --update",
        },
        SurfaceSwitch {
            long: "--update",
            short: None,
            value: None,
            help: "Write or tighten the sorted lockfile to match current findings (default when --check is omitted)",
        },
        SurfaceSwitch {
            long: "--timeline",
            short: None,
            value: Some(("FILE", SwitchOperand::Free)),
            help: "Optional `whizzler timeline --keep-log` TSV file to include during analysis",
        },
        FORMAT_TEXT_JSON,
    ],
    ..command(
        &["budget", "lock"],
        "Write, tighten or check the workspace compile-budget lockfile.",
        "Stores sorted, line-number-free finding keys one per line for clean Git merges. Updating removes \
         resolved findings automatically; --check enforces zero new regressions in CI.",
    )
};

pub const POOL: VerbSheet = VerbSheet {
    usage: &["pool [list|shutdown] [options]"],
    subcommands: &["list", "shutdown"],
    default_sub: Some("list"),
    ..command(
        &["pool"],
        "List or shut down the compile daemon (whizzlerd) worker pool.",
        "Without a subcommand it runs pool list. Every probe has a 2 s timeout.",
    )
};

pub const POOL_LIST: VerbSheet = VerbSheet {
    usage: &["pool list [--format <FORMAT>]"],
    flags: &[FORMAT_TEXT_JSON],
    ..command(
        &["pool", "list"],
        "List pool workers and whether each answers.",
        "Sends PING to every socket in every possible socket directory and prints lane, slot, state \
         (ready/stale/dead), pid and socket. It is read-only.",
    )
};

pub const POOL_SHUTDOWN: VerbSheet = VerbSheet {
    usage: &["pool shutdown"],
    ..command(
        &["pool", "shutdown"],
        "Shut down every pool worker.",
        "Sends SHUTDOWN to each worker, waits for EOF, then removes the sockets and identity stamps. It is safe when \
         no worker is running.",
    )
};

pub const LIVE: VerbSheet = VerbSheet {
    usage: &[
        "[+toolchain] live [--ask-restart] [--proxy <ADDR>] [--listen <ADDR>] [--patch] [<RUN-ARGS>...]",
        "live --approve <TICKET>",
        "[+toolchain] live [--debounce <DURATION>] [--no-restart | --hot] [<RUN-ARGS>...] [-- <APP-ARGS>...]",
        "[+toolchain] live --native [-p <PACKAGE>] [--bin <NAME>] [-F <FEATURES>] [--offline] [-- <APP-ARGS>...]",
        "[+toolchain] live --native --whole-crate [OPTIONS] [-- <APP-ARGS>...]",
        "live --native --restart <TICKET>",
        "[+toolchain] live --hot-file <FILE> [OPTIONS] [<RUN-ARGS>...] [-- <APP-ARGS>...]",
        "[+toolchain] live --hot-crate <DIR> [OPTIONS] [<RUN-ARGS>...] [-- <APP-ARGS>...]",
    ],
    flags: &[
        SurfaceSwitch {
            long: "--debounce",
            short: None,
            value: Some(("DURATION", SwitchOperand::Duration)),
            help: "Wait after changes (150ms, 3ms for --hot/--whole-crate, or WHIZZLER_LIVE_DEBOUNCE)",
        },
        SurfaceSwitch { long: "--no-restart", short: None, value: None, help: "Rebuild only and never run the app" },
        SurfaceSwitch {
            long: "--ask-restart",
            short: None,
            value: None,
            help: "Stage True Restart revisions in the background and wait for --approve before cutover",
        },
        SurfaceSwitch {
            long: "--approve",
            short: None,
            value: Some(("TICKET", SwitchOperand::Free)),
            help: "Approve one staged True Restart revision printed by a running `whizzler live --ask-restart` session",
        },
        SurfaceSwitch {
            long: "--proxy",
            short: None,
            value: Some(("ADDR", SwitchOperand::Address)),
            help: "Run a zero-drop local TCP proxy on ADDR forwarding to each revision's ephemeral PORT",
        },
        SurfaceSwitch {
            long: "--listen",
            short: None,
            value: Some(("ADDR", SwitchOperand::Address)),
            help: "Bind ADDR in whizzler and pass the listening socket to each revision via LISTEN_FDS (repeatable)",
        },
        SurfaceSwitch {
            long: "--patch",
            short: None,
            value: None,
            help: "Enable Phase 1 compiler-assisted in-process dispatch patching with automatic True Restart fallback",
        },
        SurfaceSwitch {
            long: "--native", short: None, value: None,
            help: "Reload compatible Rust functions in the running app (development only, macOS/Linux)",
        },
        SurfaceSwitch {
            long: "--whole-crate", short: None, value: None,
            help: "With --native, replace checked actions or a whole renderer (experimental)",
        },
        SurfaceSwitch {
            long: "--restart",
            short: None,
            value: Some(("TICKET", SwitchOperand::Free)),
            help: "Approve one prepared native revision from another terminal. Restarting loses in-memory state",
        },
        SurfaceSwitch {
            long: "--hot",
            short: None,
            value: None,
            help: "Reload whizzler_live::hot! functions in src/hot.rs in the running dev process",
        },
        SurfaceSwitch {
            long: "--hot-file", short: None, value: Some(("FILE", SwitchOperand::Free)),
            help: "Reload a standalone Rust file or a single self-contained function with --hot-fn",
        },
        SurfaceSwitch {
            long: "--hot-crate", short: None, value: Some(("DIR", SwitchOperand::Free)),
            help: "Reload a portable local Rust library and its source modules in the running app",
        },
        SurfaceSwitch {
            long: "--hot-fn", short: None, value: Some(("NAME", SwitchOperand::Free)),
            help: "Isolate a function body in file mode or choose the entry point in crate mode",
        },
    ],
    tail: Tail::RunArgs,
    ..command(
        &["live"],
        "Run the app and watch for changes (Unix).",
        "By default each save triggers a rebuild and restart. --native prepares a private development build \
         and loads compatible code from trusted local crates as native libraries. Use -F or --features \
         to select Cargo features. Unsupported \
         edits leave the current app running while a fresh executable builds. Only the printed \
         --restart command replaces that app. Tickets expire after five minutes or on the next edit. \
         Run hot modes from the host package directory. \
         --hot-file and --hot-crate use a temporary dev build and the wasm32-unknown-unknown Rust target. \
         Choose a function taking &str and returning String, bool or a supported integer or option. \
         Whizzler selects render or the only compatible function by default. Restart for host changes.",
    )
};

pub const PGO: VerbSheet = VerbSheet {
    usage: &["pgo [record|sample|import|info|clear] [options]"],
    subcommands: &["record", "sample", "import", "info", "clear"],
    default_sub: Some("info"),
    ..command(
        &["pgo"],
        "Record, sample, import, inspect or clear PGO (.wzpgo) profiles.",
        "Without a subcommand it runs pgo info. Stored profiles live content-addressed in the depot and are \
         automatically applied to release builds when WHIZZLER_PGO=auto (proc-macros, build scripts and debug \
         builds are always excluded).",
    )
};

const TARGET_TRIPLE_SWITCH: SurfaceSwitch = SurfaceSwitch {
    long: "--target",
    short: None,
    value: Some(("TRIPLE", SwitchOperand::Free)),
    help: "Target triple for the profile (default: host target triple)",
};

pub const PGO_RECORD: VerbSheet = VerbSheet {
    usage: &["pgo record [--target <TRIPLE>] -- <CMD>..."],
    flags: &[TARGET_TRIPLE_SWITCH],
    positionals: &[OperandSheet { name: "CMD", required: true, many: true }],
    ..command(
        &["pgo", "record"],
        "Run an instrumented command, merge recorded .wzpgo shards and store in the depot.",
        "Creates a temporary shard directory, runs CMD with WHIZZLER_PGO=record and WHIZZLER_PGO_OUT set to that \
         directory, merges all collected .wzpgo v1 shards, and stores the merged profile in the depot keyed by \
         workspace and target.",
    )
};

pub const PGO_SAMPLE: VerbSheet = VerbSheet {
    usage: &["pgo sample [--target <TRIPLE>] [--duration <SECS>] -- <CMD>..."],
    flags: &[
        TARGET_TRIPLE_SWITCH,
        SurfaceSwitch {
            long: "--duration",
            short: None,
            value: Some(("SECS", SwitchOperand::Count)),
            help: "Sampling duration in seconds on macOS (default: 10)",
        },
    ],
    positionals: &[OperandSheet { name: "CMD", required: true, many: true }],
    ..command(
        &["pgo", "sample"],
        "Collect a zero-instrumentation Auto-FDO profile using macOS sample or Linux perf.",
        "Runs CMD under macOS `sample` or Linux `perf record` + `perf script`, converts the collected stack/LBR \
         samples into a canonical .wzpgo v1 profile, and stores it in the depot.",
    )
};

pub const PGO_IMPORT: VerbSheet = VerbSheet {
    usage: &["pgo import <FILE> [--target <TRIPLE>]"],
    flags: &[TARGET_TRIPLE_SWITCH],
    positionals: &[OperandSheet { name: "FILE", required: true, many: false }],
    ..command(
        &["pgo", "import"],
        "Validate and import a .wzpgo profile (or macOS sample / Linux perf script report) into the depot.",
        "Reads FILE, verifies its BLAKE3 checksum if it is a .wzpgo v1 binary (or parses macOS `sample` / Linux \
         `perf script` text output), and stores the canonical profile in the depot.",
    )
};

pub const PGO_INFO: VerbSheet = VerbSheet {
    usage: &["pgo info [--format <FORMAT>]"],
    flags: &[FORMAT_TEXT_JSON],
    ..command(
        &["pgo", "info"],
        "List stored depot PGO profiles with mode, target, digest, function count and size.",
        "Reads the depot PGO index without modifying disk and prints every stored .wzpgo profile.",
    )
};

pub const PGO_CLEAR: VerbSheet = VerbSheet {
    usage: &["pgo clear [--all]"],
    flags: &[SurfaceSwitch {
        long: "--all",
        short: None,
        value: None,
        help: "Remove PGO profiles for every workspace instead of only the current workspace",
    }],
    ..command(
        &["pgo", "clear"],
        "Remove stored PGO profiles for the current workspace (or all workspaces with --all).",
        "Removes matching entries from the depot PGO index and deletes unreferenced .wzpgo blobs.",
    )
};

pub const HELP: VerbSheet = VerbSheet {
    usage: &["help [<COMMAND>...]", "help env"],
    positionals: &[OperandSheet { name: "COMMAND", required: false, many: true }],
    ..command(
        &["help"],
        "Show help for whizzler or one of its commands.",
        "For a whizzler command it prints the same text as <COMMAND> --help. For a Cargo command it prints the \
         whizzler build flags, then runs cargo help <COMMAND>. whizzler help env lists every environment variable.",
    )
};

/// Every utility command, groups first in surface order.
pub const COMMANDS: &[VerbSheet] = &[
    KIT,
    KIT_DEPLOY,
    KIT_UPGRADE,
    CHECKUP,
    DEPOT,
    DEPOT_INFO,
    DEPOT_WHERE,
    DEPOT_TRIM,
    DEPOT_CAP,
    DEPOT_SWEEP,
    DEPOT_AUDIT,
    DEPOT_DOCTOR,
    DEPOT_EXPLAIN,
    DEPOT_SHARE,
    DEPOT_PIN,
    DEPOT_UNPIN,
    FOOTPRINT,
    TIMELINE,
    BUDGET,
    BUDGET_REPORT,
    BUDGET_LOCK,
    POOL,
    POOL_LIST,
    POOL_SHUTDOWN,
    LIVE,
    PGO,
    PGO_RECORD,
    PGO_SAMPLE,
    PGO_IMPORT,
    PGO_INFO,
    PGO_CLEAR,
    HELP,
];

/// The spec for a command path, if it is a whizzler command.
pub fn spec_for(path: &[&str]) -> Option<&'static VerbSheet> {
    COMMANDS.iter().find(|spec| spec.path == path)
}

/// True when `word` names a top-level whizzler utility.
pub fn is_utility(word: &str) -> bool {
    COMMANDS.iter().any(|spec| spec.path.len() == 1 && spec.path[0] == word)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_every_subcommand_has_a_spec() {
        for spec in COMMANDS {
            for sub in spec.subcommands {
                let mut path = spec.path.to_vec();
                path.push(sub);
                assert!(spec_for(&path).is_some(), "{path:?}");
            }
            if let Some(default) = spec.default_sub {
                assert!(spec.subcommands.contains(&default));
            }
        }
        for word in ["kit", "checkup", "depot", "footprint", "timeline", "budget", "pool", "live", "pgo", "help"] {
            assert!(is_utility(word), "{word}");
        }
        assert!(!is_utility("build"));
    }
}
