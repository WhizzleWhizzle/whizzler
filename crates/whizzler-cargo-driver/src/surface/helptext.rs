//! Help text: the top-level help (Appendix A, verbatim), generated help for every
//! command from the grammar table, the build-flag block and `help env`.

use super::grammar::VerbSheet;
use crate::envplan::names::PUBLIC_KNOBS;
use wz_runtime::conductor::env_registry::{EnvVar, REGISTRY, Readers};

/// `whizzler --help`, exactly as Appendix A shows it.
pub const TOP_HELP: &str = "\
whizzler - a drop-in accelerator for Cargo

Usage:
  whizzler [+toolchain] <cargo-command> [build flags] [cargo args...]
  whizzler [+toolchain] <command> [options]

Cargo commands keep Cargo's own words and flags:
  build, run, rustc, install        whizzler plugin + depot
  test, bench                       plugin + depot, doctests included
  check, clippy, doc, rustdoc,      depot only
  fix, package, publish
  anything else                     passed to cargo unchanged

Build flags: whizzler removes these before running Cargo; every other
argument is forwarded to Cargo unchanged, in order.
      --codegen <whizzler|whizzler-v2|llvm>
                                  Backend for every unit (default: whizzler)
      --macros <whizzler|llvm>    Backend for proc-macros and their host deps
      --landing-pads              Also compile panic=unwind units with whizzler
      --uncached                  Bypass the depot (build store) entirely
      --on-demand                 Lazy dev codegen: emit machine code on demand
      --cpu <BUDGET>              CPU budget: adaptive (default), quiet, full,
                                  or a number of cores
      --jobs-frontend <N>         Override parallel rustc frontend threads (-Zthreads)
      --linker <LINKER>           Linker: auto (default), ld64, wild, mold, lld, system
      --no-dev-dylib              Disable automatic dev-dylib linking for third-party crates
      --explain-misses            Explain why unit cache keys missed after the build
      --all-tests                 Run the full test suite (bypass call-graph test scoping)
      --fast-deps                 Skip redundant checks on -O0 registry dependencies (opt-in)
      --full-throttle             Push Zygote cold workers to max RAM usage (opt-in)

Commands:
  kit                 Show the installation
                        deploy | upgrade [stable|nightly|<tag>]
  checkup             Check that whizzler, its plugin and toolchain work together
  depot               Inspect and manage the depot (build store)
                        info | where | trim | audit | doctor | explain | share | pin | unpin
  footprint [<dir>]   Show the real disk footprint of a directory
  timeline            Run a build and report where the time went
  budget              Rank compile-speed hotspots and enforce CI compile budgets
                        report | lock
  pool                List or shut down compile daemon workers
                        list | shutdown
  live                Restart on changes or reload a Rust file or library in place
  pgo                 Record, sample, import, inspect or clear PGO profiles
                        record | sample | import | info | clear
  help [<command>]    Show help for a command ('whizzler help env' for variables)

Options:
  -h, --help          Print help
  -V, --version       Print version (-vV adds commit, channel, toolchains, host)

Run 'whizzler <command> --help' for details on a command.
";

/// The build-flag block `whizzler help <cargo-command>` prints before Cargo's help.
pub fn build_flags_help(cargo_command: &str) -> String {
    let start = TOP_HELP.find("Build flags:").unwrap_or(0);
    let end = TOP_HELP.find("\nCommands:").unwrap_or(TOP_HELP.len());
    format!(
        "whizzler {cargo_command}: Cargo's `{cargo_command}` with whizzler applied.\n\n{}\nCargo's own help follows.\n\n",
        &TOP_HELP[start..end]
    )
}

const WRAP_COLUMNS: usize = 80;
const FLAG_COLUMN: usize = 28;

/// The `--help` text of one command, generated from its grammar entry.
pub fn verb_card(spec: &VerbSheet) -> String {
    let words = spec.path.join(" ");
    let mut out = format!("whizzler {words} - {}\n\n", spec.summary.trim_end_matches('.'));
    out.push_str("Usage:\n");
    for usage in spec.usage {
        out.push_str(&format!("  whizzler {usage}\n"));
    }
    out.push('\n');
    for line in wrap(spec.long, WRAP_COLUMNS) {
        out.push_str(&line);
        out.push('\n');
    }
    if !spec.subcommands.is_empty() {
        out.push_str("\nSubcommands:\n");
        for sub in spec.subcommands {
            let mut path = spec.path.to_vec();
            path.push(sub);
            let summary = super::grammar::spec_for(&path).map_or("", |s| s.summary);
            let marker = if spec.default_sub == Some(sub) { " (default)" } else { "" };
            push_two_columns(&mut out, &format!("{sub}{marker}"), summary);
        }
    }
    if !spec.positionals.is_empty() {
        out.push_str("\nArguments:\n");
        for slot in spec.positionals {
            let shown = if slot.many { format!("<{}>...", slot.name) } else { format!("<{}>", slot.name) };
            let note = positional_note(&words, slot.name);
            push_two_columns(&mut out, &shown, note);
        }
    }
    out.push_str("\nOptions:\n");
    for flag in spec.flags {
        let mut left = match flag.short {
            Some(short) => format!("{short}, {}", flag.long),
            None => format!("    {}", flag.long),
        };
        if let Some((placeholder, _)) = flag.value {
            left.push_str(&format!(" <{placeholder}>"));
        }
        push_two_columns(&mut out, &left, flag.help);
    }
    push_two_columns(&mut out, "-h, --help", "Print help");
    out
}

fn positional_note(words: &str, name: &str) -> &'static str {
    match (words, name) {
        ("kit upgrade", _) => "stable, nightly or an exact tag such as v2.0.0",
        ("depot pin", _) => "The depot root to pin",
        ("footprint", _) => "The directory to measure (default: the current one)",
        ("pgo record", _) => "Command and arguments to run while recording .wzpgo shards",
        ("pgo sample", _) => "Command and arguments to sample with macOS sample or Linux perf",
        ("pgo import", _) => "Path to a .wzpgo profile, macOS sample report, or Linux perf script output",
        ("help", _) => "A whizzler command, a Cargo command, or env",
        _ => "",
    }
}

fn push_two_columns(out: &mut String, left: &str, right: &str) {
    let left = format!("  {left}");
    let body = wrap(right, WRAP_COLUMNS - FLAG_COLUMN);
    if left.len() + 2 > FLAG_COLUMN {
        out.push_str(&left);
        out.push('\n');
        for line in body {
            out.push_str(&format!("{:FLAG_COLUMN$}{line}\n", ""));
        }
        return;
    }
    let mut lines = body.into_iter();
    out.push_str(&format!("{left:FLAG_COLUMN$}{}\n", lines.next().unwrap_or_default()));
    for line in lines {
        out.push_str(&format!("{:FLAG_COLUMN$}{line}\n", ""));
    }
}

/// Greedy word wrap at `width` columns.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        if !current.is_empty() && current.len() + 1 + word.len() > width {
            lines.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(word);
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// True for a registry variable a user can set: anything read at run time by the
/// binary, the compiler side or the depot (build-time and test-harness-only names are not).
pub fn user_settable(var: &EnvVar) -> bool {
    [Readers::DRIVER, Readers::COMPILER, Readers::STORE].iter().any(|r| var.readers.contains(*r))
}

/// `whizzler help env`: the described public knobs, then every other user-settable
/// registry variable, derived from the registry so the list cannot drift.
pub fn knob_card() -> String {
    let mut out = String::from(
        "whizzler help env - environment variables\n\n\
         On/off variables: unset, empty or 0 means off; anything else means on.\n\
         Default-on features are turned off with their _OFF variable (or 0 where noted).\n\n",
    );
    let others: Vec<&EnvVar> = REGISTRY
        .iter()
        .filter(|var| user_settable(var) && !PUBLIC_KNOBS.iter().any(|k| k.name == var.name))
        .collect();
    let width = PUBLIC_KNOBS
        .iter()
        .map(|k| k.name.len())
        .chain(others.iter().map(|v| v.name.len()))
        .max()
        .unwrap_or(0)
        + 2;
    for knob in PUBLIC_KNOBS {
        out.push_str(&format!("  {:width$}{} (default: {})\n", knob.name, knob.summary, knob.default));
    }
    if !others.is_empty() {
        out.push_str("\nOther variables (tuning and diagnostics):\n");
        for var in others {
            out.push_str(&format!("  {:width$}{}\n", var.name, var.doc));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::grammar::COMMANDS;

    #[test]
    fn helptext_every_command_has_usage_options_and_help_flag() {
        for spec in COMMANDS {
            let text = verb_card(spec);
            let words = spec.path.join(" ");
            assert!(text.starts_with(&format!("whizzler {words} - ")), "{text}");
            assert!(text.contains("\nUsage:\n"), "{words}");
            assert!(text.contains("-h, --help"), "{words}");
            for flag in spec.flags {
                assert!(text.contains(flag.long), "{words} help lacks {}", flag.long);
            }
            for line in text.lines() {
                assert!(line.len() <= WRAP_COLUMNS + 40, "{words}: overlong help line {line:?}");
            }
        }
    }

    #[test]
    fn helptext_top_help_lists_every_command() {
        for word in ["kit", "checkup", "depot", "footprint", "timeline", "budget", "pool", "live", "pgo", "help"] {
            assert!(TOP_HELP.contains(&format!("\n  {word}")), "{word}");
        }
        assert!(TOP_HELP.ends_with("Run 'whizzler <command> --help' for details on a command.\n"));
        let flags = build_flags_help("build");
        assert!(flags.contains("--codegen <whizzler|whizzler-v2|llvm>") && flags.contains("--cpu <BUDGET>"));
        assert!(flags.contains("--fast-deps"));
        assert!(flags.contains("--full-throttle"));
    }

    #[test]
    fn helptext_env_lists_public_knobs_with_defaults() {
        let text = knob_card();
        for var in REGISTRY.iter().filter(|v| user_settable(v)) {
            assert!(text.contains(&format!("  {} ", var.name)), "help env misses {}", var.name);
        }
        for name in ["WHIZZLER_RAM_CACHE_MB", "WHIZZLER_DELTA"] {
            assert!(text.contains(name), "{name}");
        }
        assert!(!text.contains("WHIZZLER_BUILD_TAG"), "build-time names are not user knobs");
        assert!(text.contains("WHIZZLER_STRICT"));
        assert!(text.contains("WHIZZLER_FALLBACK"));
        assert!(text.contains("WHIZZLER_CPU_BUDGET"));
        assert!(text.contains("WHIZZLER_ZYGOTE_OFF"));
        assert!(text.contains("WHIZZLER_ZYGOTE_FULL_THROTTLE"));
        assert!(text.contains("WHIZZLER_FAST_DEPS_SKIP"));
        assert!(text.contains("(default: 150ms)"));
        assert!(!text.contains("__WHIZZLER_"), "internal names are never documented");
    }

    #[test]
    fn helptext_wrap_keeps_words_whole() {
        assert_eq!(wrap("aa bb cc", 5), vec!["aa bb", "cc"]);
        assert_eq!(wrap("", 5), Vec::<String>::new());
    }
}
