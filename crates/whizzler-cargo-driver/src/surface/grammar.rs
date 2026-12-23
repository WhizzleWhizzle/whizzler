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
    usage: &["depot [info|where|trim|audit|share|pin|unpin] [options]"],
    subcommands: &["info", "where", "trim", "audit", "share", "pin", "unpin"],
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
    usage: &["depot trim [--unused-for <AGE>] [--shrink-to <SIZE>]", "depot trim --all"],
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
    usage: &["[+toolchain] live [--debounce <DURATION>] [--no-restart] [<RUN-ARGS>...] [-- <APP-ARGS>...]"],
    flags: &[
        SurfaceSwitch {
            long: "--debounce",
            short: None,
            value: Some(("DURATION", SwitchOperand::Duration)),
            help: "Wait this long after the last change before rebuilding (default 150ms, or WHIZZLER_LIVE_DEBOUNCE)",
        },
        SurfaceSwitch { long: "--no-restart", short: None, value: None, help: "Rebuild only and never run the app" },
    ],
    tail: Tail::RunArgs,
    ..command(
        &["live"],
        "Run the app, then rebuild, fast-patch and restart it on every change (Unix).",
        "Works like cargo run with the same arguments. On each saved change it tries a fast edit, falls back to a \
         normal build, and restarts the process. The pool is prewarmed between edits. There is no in-process live \
         patching.",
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
    DEPOT_AUDIT,
    DEPOT_SHARE,
    DEPOT_PIN,
    DEPOT_UNPIN,
    FOOTPRINT,
    TIMELINE,
    POOL,
    POOL_LIST,
    POOL_SHUTDOWN,
    LIVE,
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
        for word in ["kit", "checkup", "depot", "footprint", "timeline", "pool", "live", "help"] {
            assert!(is_utility(word), "{word}");
        }
        assert!(!is_utility("build"));
    }
}
