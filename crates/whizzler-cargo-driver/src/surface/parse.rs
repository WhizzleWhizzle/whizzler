//! The hand-written parser: `--flag v` / `--flag=v`, `-h` / `-V` / `-vV`,
//! `+toolchain`, groups with a default subcommand, and `--` handling.
//!
//! Every usage error is found here, before any command does work, so it always
//! exits 2 with the exact Appendix A wording. `-h` / `--help` wins over any other
//! usage error of the same command.

use std::ffi::{OsStr, OsString};

use super::buildflags::{check_env_budget, strip_build_flags};
use super::grammar::{self, VerbSheet, SurfaceSwitch, Tail, SwitchOperand};
use super::values::{
    expected_formats, age_from_text, listen_spot_from_text, release_word_fits, parse_count, spell_from_text, parse_format, size_from_text,
    EXPECT_ADDRESS, EXPECT_AGE, EXPECT_COUNT, EXPECT_DURATION, EXPECT_NO_VALUE, EXPECT_RELEASE, EXPECT_SIZE, EXPECT_TEXT,
};
use crate::seams::CargoRun;
use crate::voice::lines::{self, Said};

/// What the user asked for.
#[derive(Debug)]
pub enum Errand {
    /// `whizzler`, `whizzler --help`, `whizzler help`.
    TopHelp,
    /// `<command> --help` or `whizzler help <command>`.
    CommandHelp(&'static VerbSheet),
    /// `whizzler help env`.
    EnvHelp,
    /// `whizzler help <cargo-command>`.
    CargoHelp(OsString),
    /// `--version` / `-V`; `detail` for `-vV` / `-V -v`.
    Version { detail: bool },
    /// A whizzler utility command with its parsed arguments.
    Utility(Matches),
    /// Anything else goes to Cargo.
    Cargo(CargoRun),
}

/// The parsed command line.
#[derive(Debug)]
pub struct CommandLine {
    pub toolchain: Option<String>,
    pub invocation: Errand,
}

/// The arguments of one utility command.
#[derive(Debug, Clone)]
pub struct Matches {
    pub spec: &'static VerbSheet,
    flags: Vec<(&'static str, Option<OsString>)>,
    pub positionals: Vec<OsString>,
    /// `timeline`: the Cargo command and its words; `live`: the `cargo run` words.
    pub forwarded: Vec<OsString>,
    /// `live`: the app arguments after `--`.
    pub after_dashes: Vec<OsString>,
}

impl Matches {
    fn new(spec: &'static VerbSheet) -> Matches {
        Matches { spec, flags: Vec::new(), positionals: Vec::new(), forwarded: Vec::new(), after_dashes: Vec::new() }
    }

    /// Each occurrence of the flag (by its long name), in command-line order, as its
    /// value if it carried one.
    fn occurrences<'s>(&'s self, long: &str) -> impl DoubleEndedIterator<Item = Option<&'s OsStr>> {
        self.flags.iter().filter(move |(name, _)| *name == long).map(|(_, given)| given.as_deref())
    }

    /// True when the flag (by its long name) was given.
    pub fn has(&self, long: &str) -> bool {
        self.occurrences(long).next().is_some()
    }

    /// The value of the flag's last occurrence.
    pub fn value(&self, long: &str) -> Option<&OsStr> {
        self.occurrences(long).next_back().flatten()
    }

    /// Every value given for a repeatable flag, in order.
    pub fn values(&self, long: &str) -> Vec<&OsStr> {
        self.occurrences(long).flatten().collect()
    }

    /// The last value as text (values of typed flags are validated UTF-8).
    pub fn text(&self, long: &str) -> Option<&str> {
        self.value(long).and_then(OsStr::to_str)
    }

    /// The command words, e.g. `depot trim`.
    pub fn command_words(&self) -> String {
        self.spec.path.join(" ")
    }
}

/// Parses everything after argv[0]. `env_budget` is `WHIZZLER_CPU_BUDGET`, checked for Cargo commands.
pub fn read_command_line(args: &[OsString], env_budget: Option<&str>) -> Result<CommandLine, Said> {
    let mut i = 0;
    let mut toolchain = None;
    if let Some(first) = args.first()
        && first.as_encoded_bytes().first() == Some(&b'+')
    {
        let name = first.to_str().map(|t| &t[1..]).unwrap_or_default();
        if name.is_empty() {
            return Err(lines::bad_value(&first.to_string_lossy(), "+toolchain", "a toolchain name such as +nightly"));
        }
        toolchain = Some(name.to_string());
        i = 1;
    }
    let (mut help, mut version, mut verbose) = (false, false, false);
    let mut first_err: Option<Said> = None;
    while let Some(arg) = args.get(i) {
        if !flag_word(arg) {
            break;
        }
        let (name, inline) = flag_halves(arg);
        let name = name.to_string_lossy();
        match (name.as_ref(), inline) {
            ("-h" | "--help", None) => help = true,
            ("-V" | "--version", None) => version = true,
            ("-v" | "--verbose", None) => verbose = true,
            ("-vV" | "-Vv", None) => (version, verbose) = (true, true),
            ("-v" | "--verbose", Some(value)) => {
                first_err.get_or_insert_with(|| lines::bad_value(&value.to_string_lossy(), &name, EXPECT_NO_VALUE));
            }
            (word, Some(value)) if takes_no_value_anywhere(word) => {
                first_err.get_or_insert_with(|| lines::bad_value(&value.to_string_lossy(), word, EXPECT_NO_VALUE));
            }
            // An unknown flag is named without its `=value` (lossily when not UTF-8).
            _ => {
                first_err.get_or_insert_with(|| lines::stray_flag(&name, ""));
            }
        }
        i += 1;
    }
    let done = |invocation| Ok(CommandLine { toolchain: toolchain.clone(), invocation });
    if help {
        return done(Errand::TopHelp);
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    if version {
        return done(Errand::Version { detail: verbose });
    }
    if verbose {
        return Err(lines::stray_flag("-v", ""));
    }
    let Some(word) = args.get(i) else {
        return done(Errand::TopHelp);
    };
    let rest = &args[i + 1..];
    match word.to_str() {
        Some("help") => done(read_help(rest)?),
        Some(name) if grammar::is_utility(name) => {
            let spec = grammar::spec_for(&[name]).expect("utility has a spec");
            done(read_command(spec, rest)?)
        }
        _ => {
            let (kept, flags) = strip_build_flags(rest)?;
            check_env_budget(&flags, env_budget)?;
            done(Errand::Cargo(CargoRun { subcommand: word.clone(), args: kept, flags }))
        }
    }
}

/// A group (`kit`, `depot`, `pool`) or a leaf command.
fn read_command(spec: &'static VerbSheet, args: &[OsString]) -> Result<Errand, Said> {
    if spec.subcommands.is_empty() {
        return read_leaf(spec, args);
    }
    let Some(first) = args.first() else {
        return match spec.default_sub {
            Some(sub) => read_leaf(child_spec(spec, sub), args),
            None => read_leaf(spec, args),
        };
    };
    let text = first.to_string_lossy();
    if text == "-h" || text == "--help" {
        return Ok(Errand::CommandHelp(spec));
    }
    if let Some(detail) = version_word(&text)
        && !args.iter().any(|a| a == "-h" || a == "--help")
    {
        // `-V` after a group still answers with the version, unless help is asked too.
        return Ok(Errand::Version { detail });
    }
    if let Some(sub) = spec.subcommands.iter().find(|s| **s == text) {
        return read_command(child_spec(spec, sub), &args[1..]);
    }
    if text.starts_with('-') && text != "-" {
        return match spec.default_sub {
            Some(sub) => read_leaf(child_spec(spec, sub), args),
            None => read_leaf(spec, args),
        };
    }
    Err(lines::stray_subverb(&spec.path.join(" "), &text))
}

fn child_spec(spec: &VerbSheet, sub: &str) -> &'static VerbSheet {
    let mut path = spec.path.to_vec();
    path.push(sub);
    grammar::spec_for(&path).expect("every subcommand has a spec")
}

/// One command's flags and positionals.
fn read_leaf(spec: &'static VerbSheet, args: &[OsString]) -> Result<Errand, Said> {
    let words = spec.path.join(" ");
    let mut found = Matches::new(spec);
    let mut first_err: Option<Said> = None;
    let mut help = false;
    let mut version: Option<bool> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            let rest = args[i + 1..].iter().cloned();
            match spec.tail {
                Tail::RunArgs => found.after_dashes.extend(rest),
                Tail::CargoCommand => found.forwarded.extend(rest),
                Tail::Closed => found.positionals.extend(rest),
            }
            break;
        }
        let text = arg.to_str();
        if matches!(text, Some("-h" | "--help")) {
            help = true;
            i += 1;
            continue;
        }
        if let Some(detail) = text.and_then(version_word) {
            version = Some(version.unwrap_or(false) || detail);
            i += 1;
            continue;
        }
        if !flag_word(arg) {
            match spec.tail {
                Tail::CargoCommand => {
                    found.forwarded.extend(args[i..].iter().cloned());
                    break;
                }
                Tail::RunArgs => found.forwarded.push(arg.clone()),
                Tail::Closed => found.positionals.push(arg.clone()),
            }
            i += 1;
            continue;
        }
        // Split at the first `=` on the raw bytes, so a non-UTF-8 value still reaches
        // its flag (and is refused there) and a non-UTF-8 name is an unknown flag.
        let (name, inline) = flag_halves(arg);
        let inline = inline.map(OsStr::to_os_string);
        let Some(name) = name.to_str() else {
            if spec.tail == Tail::RunArgs {
                found.forwarded.push(arg.clone());
            } else {
                first_err.get_or_insert_with(|| lines::stray_flag(&name.to_string_lossy(), &words));
            }
            i += 1;
            continue;
        };
        if let Some(value) = &inline
            && takes_no_value_anywhere(name)
        {
            first_err.get_or_insert_with(|| lines::bad_value(&value.to_string_lossy(), name, EXPECT_NO_VALUE));
            i += 1;
            continue;
        }
        let Some(flag) = spec.flags.iter().find(|f| f.long == name || f.short == Some(name)) else {
            if spec.tail == Tail::RunArgs {
                found.forwarded.push(arg.clone());
            } else {
                // An unknown flag is named without its `=value`.
                first_err.get_or_insert_with(|| lines::stray_flag(name, &words));
            }
            i += 1;
            continue;
        };
        match flag.value {
            None => {
                if let Some(value) = inline {
                    first_err.get_or_insert_with(|| lines::bad_value(&value.to_string_lossy(), flag.long, EXPECT_NO_VALUE));
                } else {
                    found.flags.push((flag.long, None));
                }
            }
            Some((placeholder, kind)) => {
                let value = match inline {
                    Some(value) => Some(value),
                    None => {
                        let next = args.get(i + 1).filter(|v| {
                            let bytes = v.as_encoded_bytes();
                            bytes.first() != Some(&b'-') || bytes == b"-"
                        });
                        if next.is_some() {
                            i += 1;
                        }
                        next.cloned()
                    }
                };
                match value {
                    None => {
                        first_err.get_or_insert_with(|| lines::flag_value_absent(flag.long, placeholder));
                    }
                    Some(value) => match check_value(flag, kind, &value) {
                        Ok(()) => found.flags.push((flag.long, Some(value))),
                        Err(err) => {
                            first_err.get_or_insert(err);
                        }
                    },
                }
            }
        }
        i += 1;
    }
    if help {
        return Ok(Errand::CommandHelp(spec));
    }
    if let Some(detail) = version {
        return Ok(Errand::Version { detail });
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    tally_operands(spec, &found, &words)?;
    check_combinations(&found)?;
    Ok(Errand::Utility(found))
}

/// A word that starts with `-` and is not `-` alone, judged on the raw bytes.
fn flag_word(arg: &OsStr) -> bool {
    let bytes = arg.as_encoded_bytes();
    bytes.first() == Some(&b'-') && bytes != b"-"
}

/// `--name=value` split at the first `=`, without needing UTF-8.
fn flag_halves(arg: &OsStr) -> (&OsStr, Option<&OsStr>) {
    let bytes = arg.as_encoded_bytes();
    match bytes.iter().position(|b| *b == b'=') {
        // SAFETY: both halves come from `as_encoded_bytes` split at an ASCII `=`, a
        // boundary `from_encoded_bytes_unchecked` documents as valid.
        Some(at) => unsafe {
            (OsStr::from_encoded_bytes_unchecked(&bytes[..at]), Some(OsStr::from_encoded_bytes_unchecked(&bytes[at + 1..])))
        },
        None => (arg, None),
    }
}

/// The universal flags (§6) that never take a value: `--version=3` is an invalid value.
fn takes_no_value_anywhere(name: &str) -> bool {
    matches!(name, "-h" | "--help" | "-V" | "--version" | "-vV" | "-Vv")
}

/// `-V` / `--version` gives `Some(false)`; `-vV` / `-Vv` gives `Some(true)`.
fn version_word(text: &str) -> Option<bool> {
    match text {
        "-V" | "--version" => Some(false),
        "-vV" | "-Vv" => Some(true),
        _ => None,
    }
}

fn check_value(flag: &SurfaceSwitch, kind: SwitchOperand, value: &OsStr) -> Result<(), Said> {
    let text = value.to_str();
    let fits = match kind {
        // Every value must be UTF-8 text, paths included.
        SwitchOperand::Free => text.is_some(),
        SwitchOperand::Address => text.and_then(listen_spot_from_text).is_some(),
        SwitchOperand::Format(accepted) => text.and_then(|t| parse_format(t, accepted)).is_some(),
        SwitchOperand::Age => text.and_then(age_from_text).is_some(),
        SwitchOperand::Size => text.and_then(size_from_text).is_some(),
        SwitchOperand::Duration => text.and_then(spell_from_text).is_some(),
        SwitchOperand::Count => text.and_then(parse_count).is_some(),
    };
    if fits {
        return Ok(());
    }
    let expected = match kind {
        SwitchOperand::Format(accepted) => expected_formats(accepted),
        SwitchOperand::Age => EXPECT_AGE.to_string(),
        SwitchOperand::Size => EXPECT_SIZE.to_string(),
        SwitchOperand::Duration => EXPECT_DURATION.to_string(),
        SwitchOperand::Count => EXPECT_COUNT.to_string(),
        SwitchOperand::Address => EXPECT_ADDRESS.to_string(),
        SwitchOperand::Free => EXPECT_TEXT.to_string(),
    };
    Err(lines::bad_value(&value.to_string_lossy(), flag.long, &expected))
}

fn tally_operands(spec: &VerbSheet, found: &Matches, words: &str) -> Result<(), Said> {
    let mut slots = spec.positionals.iter();
    let mut given = found.positionals.iter();
    for slot in slots.by_ref() {
        if slot.many {
            given.by_ref().for_each(drop);
            break;
        }
        if given.next().is_none() {
            if slot.required {
                return Err(lines::missing_argument(slot.name, words));
            }
            break;
        }
    }
    match given.next() {
        Some(extra) => Err(lines::unexpected_argument(&extra.to_string_lossy(), words)),
        None => Ok(()),
    }
}

/// Flag combinations Appendix A §6 refuses.
fn check_combinations(found: &Matches) -> Result<(), Said> {
    match found.spec.path {
        ["depot", "trim"] => {
            let selectors = ["--unused-for", "--shrink-to"];
            if found.has("--all") {
                if let Some(other) = selectors.iter().find(|s| found.has(s)) {
                    return Err(lines::all_combined(other));
                }
            } else if !selectors.iter().any(|s| found.has(s)) {
                return Err(lines::trim_needs_selector());
            }
        }
        ["depot", "pin"] | ["depot", "unpin"] if found.has("--global") && found.has("--dir") => {
            return Err(lines::global_with_dir());
        }
        ["timeline"] if found.has("--render") => {
            if let Some(cmd) = found.forwarded.first() {
                return Err(lines::render_combined(&lines::render_other_cargo_command(&cmd.to_string_lossy())));
            }
            if found.has("--keep-log") {
                return Err(lines::render_combined("--keep-log"));
            }
        }
        ["budget", "lock"] if found.has("--check") && found.has("--update") => {
            return Err(Said {
                text: "`--check` cannot be combined with `--update`".into(),
                hint: Some("use `--check` to verify the lockfile in CI, or `--update` to rewrite it".into()),
            });
        }
        // A RELEASE that is not text is refused, never read as "latest".
        ["kit", "upgrade"] if found.positionals.first().is_some_and(|r| !r.to_str().is_some_and(release_word_fits)) => {
            let release = found.positionals[0].to_string_lossy();
            return Err(lines::bad_value(&release, "<RELEASE>", EXPECT_RELEASE));
        }
        ["kit", "deploy"] if found.has("--toolchain") && found.values("--plugin").len() > 1 => {
            return Err(lines::toolchain_needs_one_plugin());
        }
        ["live"]
            if found.has("--approve")
                && (found.flags.len() != 1
                    || !found.forwarded.is_empty()
                    || !found.after_dashes.is_empty()) =>
        {
            return Err(Said {
                text: "`--approve` must be used alone with one ticket (`whizzler live --approve <TICKET>`)".into(),
                hint: Some("use the command printed by the running `whizzler live --ask-restart` session".into()),
            });
        }
        ["live"]
            if ["--ask-restart", "--proxy", "--listen", "--patch"]
                .iter()
                .any(|f| found.has(f))
                && ["--native", "--hot", "--hot-file", "--hot-crate", "--no-restart"]
                    .iter()
                    .any(|f| found.has(f)) =>
        {
            return Err(lines::live_hot_conflict());
        }
        ["live"] if ["--native", "--hot", "--hot-file", "--hot-crate", "--no-restart"].iter().filter(|flag| found.has(flag)).count() > 1 => {
            return Err(lines::live_hot_conflict());
        }
        ["live"] if found.has("--whole-crate") && !found.has("--native") => {
            return Err(Said { text: "--whole-crate requires live --native".into(), hint: None });
        }
        ["live"] if found.has("--hot-fn") && !(found.has("--hot-file") || found.has("--hot-crate")) => {
            return Err(lines::live_hot_function_needs_source());
        }
        ["live"]
            if found.has("--restart")
                && (!found.has("--native")
                    || found.flags.len() != 2
                    || !found.forwarded.is_empty()
                    || !found.after_dashes.is_empty()) =>
        {
            return Err(Said {
                text: "restart approval requires just --native and one --restart ticket".into(),
                hint: Some("use the command printed by the running native session".into()),
            });
        }
        _ => {}
    }
    Ok(())
}

/// `whizzler help [<COMMAND>…]`.
fn read_help(args: &[OsString]) -> Result<Errand, Said> {
    let Errand::Utility(found) = read_leaf(&grammar::HELP, args)? else {
        return Ok(Errand::CommandHelp(&grammar::HELP));
    };
    let topics: Vec<String> = found.positionals.iter().map(|t| t.to_string_lossy().into_owned()).collect();
    let Some(first) = topics.first() else {
        return Ok(Errand::TopHelp);
    };
    if first == "env" && topics.len() == 1 {
        return Ok(Errand::EnvHelp);
    }
    if !grammar::is_utility(first) || first == "help" {
        if first == "help" && topics.len() == 1 {
            return Ok(Errand::CommandHelp(&grammar::HELP));
        }
        if let Some(extra) = topics.get(1) {
            return Err(lines::unexpected_argument(extra, "help"));
        }
        return Ok(Errand::CargoHelp(found.positionals[0].clone()));
    }
    let mut spec = grammar::spec_for(&[first.as_str()]).expect("utility has a spec");
    for topic in &topics[1..] {
        if spec.subcommands.contains(&topic.as_str()) {
            spec = child_spec(spec, topic);
        } else if spec.subcommands.is_empty() {
            return Err(lines::unexpected_argument(topic, "help"));
        } else {
            return Err(lines::stray_subverb(&spec.path.join(" "), topic));
        }
    }
    Ok(Errand::CommandHelp(spec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seams::CpuBudget;

    fn words(parts: &[&str]) -> Vec<OsString> {
        parts.iter().copied().map(OsString::from).collect()
    }

    fn parse(parts: &[&str]) -> Result<CommandLine, Said> {
        read_command_line(&words(parts), None)
    }

    fn utility(parts: &[&str]) -> Matches {
        let invocation = parse(parts).unwrap().invocation;
        let Errand::Utility(found) = invocation else { panic!("not a utility: {invocation:?}") };
        found
    }

    fn error(parts: &[&str]) -> Said {
        parse(parts).unwrap_err()
    }

    #[test]
    fn parse_takes_flag_values_spaced_and_inline() {
        let found = utility(&["depot", "trim", "--unused-for", "30d", "--shrink-to=20G"]);
        assert_eq!(found.spec.path, ["depot", "trim"]);
        assert_eq!(found.text("--unused-for"), Some("30d"));
        assert_eq!(found.text("--shrink-to"), Some("20G"));
        let found = utility(&["timeline", "-o", "out.html", "--format=html", "build", "--release"]);
        assert_eq!(found.text("--output"), Some("out.html"));
        assert_eq!(found.forwarded, words(&["build", "--release"]));
        let found = utility(&["kit", "deploy", "--plugin", "a.so", "--plugin=b.so"]);
        assert_eq!(found.values("--plugin"), vec![OsStr::new("a.so"), OsStr::new("b.so")]);
    }

    #[test]
    fn parse_reports_unknown_flags_and_subcommands() {
        let err = error(&["depot", "trim", "--frob"]);
        assert_eq!(err.text, "unknown flag `--frob` for `whizzler depot trim`");
        let err = error(&["checkup", "--frob=1"]);
        assert_eq!(err.text, "unknown flag `--frob` for `whizzler checkup`");
        let err = error(&["depot", "frob"]);
        assert_eq!(err.text, "unknown depot subcommand `frob`");
        assert_eq!(err.hint.as_deref(), Some("run `whizzler depot --help`"));
        let err = error(&["pool", "drain"]);
        assert_eq!(err.text, "unknown pool subcommand `drain`");
        let err = error(&["--frob"]);
        assert_eq!(err.text, "unknown flag `--frob` for `whizzler`");
    }

    #[test]
    fn parse_reports_missing_and_bad_values() {
        let err = error(&["checkup", "--format"]);
        assert_eq!(err.text, "`--format` needs a value");
        assert_eq!(err.hint.as_deref(), Some("write it as --format <FORMAT>"));
        let err = error(&["depot", "share", "--bind", "--format"]);
        assert_eq!(err.text, "`--bind` needs a value");
        let err = error(&["checkup", "--format", "yaml"]);
        assert_eq!(err.text, "invalid value `yaml` for `--format`");
        assert_eq!(err.hint.as_deref(), Some("expected text or json"));
        let err = error(&["timeline", "--format", "pdf"]);
        assert_eq!(err.hint.as_deref(), Some("expected text, json or html"));
        let err = error(&["depot", "trim", "--unused-for", "30x"]);
        assert_eq!(err.hint.as_deref(), Some("expected an age such as 30d"));
        let err = error(&["depot", "trim", "--shrink-to", "lots"]);
        assert_eq!(err.hint.as_deref(), Some("expected a size such as 20G"));
        let err = error(&["live", "--debounce", "soon"]);
        assert_eq!(err.hint.as_deref(), Some("expected a duration such as 150ms"));
        let err = error(&["timeline", "--limit", "-1"]);
        assert_eq!(err.text, "`--limit` needs a value");
    }

    #[test]
    fn parse_trim_selectors_and_all_alone() {
        assert_eq!(error(&["depot", "trim"]).text, "depot trim needs something to select");
        assert_eq!(error(&["depot", "trim", "--all", "--unused-for", "1d"]).text, "--all cannot be combined with --unused-for");
        assert_eq!(error(&["depot", "trim", "--shrink-to", "1G", "--all"]).text, "--all cannot be combined with --shrink-to");
        assert!(utility(&["depot", "trim", "--all"]).has("--all"));
    }

    #[test]
    fn parse_global_versus_dir() {
        assert_eq!(error(&["depot", "pin", "/d", "--global", "--dir", "x"]).text, "--global and --dir cannot be used together");
        assert_eq!(error(&["depot", "unpin", "--dir", "x", "--global"]).text, "--global and --dir cannot be used together");
        assert!(utility(&["depot", "pin", "/d", "--global"]).has("--global"));
        assert_eq!(error(&["depot", "pin"]).text, "`whizzler depot pin` needs a <PATH>");
        assert_eq!(error(&["depot", "pin", "a", "b"]).text, "unexpected argument `b` for `whizzler depot pin`");
    }

    #[test]
    fn parse_render_combinations() {
        assert_eq!(
            error(&["timeline", "--render", "log.tsv", "build"]).text,
            "--render cannot be combined with the Cargo command `build`"
        );
        assert_eq!(
            error(&["timeline", "--render", "log.tsv", "--keep-log", "k.tsv"]).text,
            "--render cannot be combined with --keep-log"
        );
        assert!(utility(&["timeline", "--render", "log.tsv", "--limit", "5"]).has("--render"));
    }

    #[test]
    fn parse_cpu_zero_and_env_budget() {
        assert_eq!(error(&["build", "--cpu", "0"]).text, "--cpu needs at least 1 core, got 0");
        let err = read_command_line(&words(&["build"]), Some("0")).unwrap_err();
        assert_eq!(err.text, "WHIZZLER_CPU_BUDGET needs at least 1 core, got 0");
        let line = parse(&["build", "--cpu", "quiet", "--release"]).unwrap();
        let Errand::Cargo(run) = line.invocation else { panic!() };
        assert_eq!(run.flags.cpu, Some(CpuBudget::Quiet));
        assert_eq!(run.args, words(&["--release"]));
    }

    #[test]
    fn parse_toolchain_before_any_command() {
        let line = parse(&["+nightly", "depot", "where"]).unwrap();
        assert_eq!(line.toolchain.as_deref(), Some("nightly"));
        assert!(matches!(line.invocation, Errand::Utility(_)));
        let line = parse(&["+stable", "build"]).unwrap();
        assert_eq!(line.toolchain.as_deref(), Some("stable"));
        let Errand::Cargo(run) = line.invocation else { panic!() };
        assert_eq!(run.subcommand, "build");
        assert!(parse(&["+"]).is_err());
        assert!(matches!(parse(&["+nightly"]).unwrap().invocation, Errand::TopHelp));
    }

    #[test]
    fn parse_versions_and_help() {
        assert!(matches!(parse(&["-V"]).unwrap().invocation, Errand::Version { detail: false }));
        assert!(matches!(parse(&["--version"]).unwrap().invocation, Errand::Version { detail: false }));
        assert!(matches!(parse(&["-vV"]).unwrap().invocation, Errand::Version { detail: true }));
        assert!(matches!(parse(&["-V", "-v"]).unwrap().invocation, Errand::Version { detail: true }));
        assert!(matches!(parse(&[]).unwrap().invocation, Errand::TopHelp));
        assert!(matches!(parse(&["-h"]).unwrap().invocation, Errand::TopHelp));
        assert!(parse(&["-v"]).is_err());
        let Errand::CommandHelp(spec) = parse(&["depot", "trim", "--frob", "--help"]).unwrap().invocation else {
            panic!()
        };
        assert_eq!(spec.path, ["depot", "trim"], "help wins over a usage error");
        let Errand::CommandHelp(spec) = parse(&["depot", "--help"]).unwrap().invocation else { panic!() };
        assert_eq!(spec.path, ["depot"]);
        assert!(matches!(parse(&["build", "--help"]).unwrap().invocation, Errand::Cargo(_)), "Cargo's own flag");
    }

    #[test]
    fn parse_help_topics() {
        let Errand::CommandHelp(spec) = parse(&["help", "depot", "trim"]).unwrap().invocation else { panic!() };
        assert_eq!(spec.path, ["depot", "trim"]);
        assert!(matches!(parse(&["help", "env"]).unwrap().invocation, Errand::EnvHelp));
        assert!(matches!(parse(&["help"]).unwrap().invocation, Errand::TopHelp));
        assert!(matches!(parse(&["help", "build"]).unwrap().invocation, Errand::CargoHelp(_)));
        assert_eq!(error(&["help", "depot", "frob"]).text, "unknown depot subcommand `frob`");
    }

    #[test]
    fn parse_groups_run_their_default_subcommand() {
        assert_eq!(utility(&["depot"]).spec.path, ["depot", "info"]);
        assert_eq!(utility(&["depot", "--format", "json"]).spec.path, ["depot", "info"]);
        assert_eq!(utility(&["pool"]).spec.path, ["pool", "list"]);
        assert_eq!(utility(&["kit"]).spec.path, ["kit"]);
        assert_eq!(utility(&["kit", "--format", "json"]).text("--format"), Some("json"));
    }

    #[test]
    fn parse_live_forwards_run_args_and_app_args() {
        let found = utility(&["live", "--bin", "server", "--debounce", "300ms", "--release", "--", "--port", "8080"]);
        assert_eq!(found.forwarded, words(&["--bin", "server", "--release"]));
        assert_eq!(found.after_dashes, words(&["--port", "8080"]));
        assert_eq!(found.text("--debounce"), Some("300ms"));
    }

    #[test]
    fn parse_live_hot_is_opt_in_and_preserves_app_arguments() {
        assert!(!utility(&["live"]).has("--hot"));
        let found = utility(&["live", "--bin", "server", "--hot", "--debounce=5ms", "--", "--no-restart"]);
        assert!(found.has("--hot"));
        assert_eq!(found.forwarded, words(&["--bin", "server"]));
        assert_eq!(found.after_dashes, words(&["--no-restart"]));
        assert_eq!(found.text("--debounce"), Some("5ms"));
        assert_eq!(parse(&["live", "--hot", "--no-restart"]).unwrap_err(), lines::live_hot_conflict());
        assert_eq!(parse(&["live", "--no-restart", "--hot"]).unwrap_err(), lines::live_hot_conflict());
        assert!(parse(&["live", "--hot=yes"]).is_err());
        assert!(parse(&["live", "--hot-file", "x.rs", "--hot-crate", "panel"]).is_err());
        assert!(parse(&["live", "--hot-crate", "panel", "--no-restart"]).is_err());
        assert!(parse(&["live", "--hot-fn", "render"]).is_err());
        assert_eq!(utility(&["live", "--hot-crate=panel"]).text("--hot-crate"), Some("panel"));
    }

    #[test]
    fn native_is_a_live_mode_and_preserves_app_arguments() {
        assert!(parse(&["live", "--whole-crate"]).is_err());
        assert!(utility(&["live", "--native", "--whole-crate"]).has("--whole-crate"));
        assert!(parse(&["live", "--native", "--whole-crate", "--restart=abc"]).is_err());
        let m = utility(&["live", "--bin", "app", "--native", "--", "--hot"]);
        assert!(m.has("--native"));
        assert_eq!(m.forwarded, ["--bin", "app"]);
        assert_eq!(m.after_dashes, ["--hot"]);
        for flag in ["--hot", "--hot-file=x.rs", "--hot-crate=x", "--hot-fn=x", "--no-restart", "--native=yes"] {
            assert!(parse(&["live", "--native", flag]).is_err(), "{flag}");
        }
    }

    #[test]
    fn true_restart_flags_parse_and_validate_combinations() {
        let m = utility(&[
            "live",
            "--ask-restart",
            "--proxy",
            "127.0.0.1:8080",
            "--listen=127.0.0.1:9090",
            "--patch",
            "--bin",
            "srv",
            "--",
            "--flag",
        ]);
        assert!(m.has("--ask-restart"));
        assert!(m.has("--patch"));
        assert_eq!(m.text("--proxy"), Some("127.0.0.1:8080"));
        assert_eq!(m.text("--listen"), Some("127.0.0.1:9090"));
        assert_eq!(m.forwarded, ["--bin", "srv"]);
        assert_eq!(m.after_dashes, ["--flag"]);

        let approved = utility(&["live", "--approve", "0123456789abcdef.2.fedcba9876543210"]);
        assert_eq!(
            approved.text("--approve"),
            Some("0123456789abcdef.2.fedcba9876543210")
        );

        for bad in [
            &["live", "--approve", "abc", "--bin", "srv"][..],
            &["live", "--approve", "abc", "--ask-restart"],
            &["live", "--approve", "abc", "--", "extra"],
            &["live", "--ask-restart", "--no-restart"],
            &["live", "--proxy", "127.0.0.1:8080", "--native"],
            &["live", "--listen", "127.0.0.1:9090", "--hot"],
            &["live", "--patch", "--native"],
            &["live", "--proxy", "not-an-addr"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn native_restart_approval_is_separate_from_launch_and_app_arguments() {
        assert_eq!(
            utility(&["live", "--native", "--restart=abc"]).text("--restart"),
            Some("abc")
        );
        let launch = utility(&["live", "--native", "--", "--restart", "xyz"]);
        assert!(!launch.has("--restart"));
        assert_eq!(launch.after_dashes, ["--restart", "xyz"]);
        for args in [
            &["live", "--restart=abc"][..],
            &["live", "--native", "--restart"],
            &["live", "--native", "--restart=abc", "--restart=xyz"],
            &["live", "--native", "--restart=abc", "--bin=x"],
            &["live", "--native", "--restart=abc", "--", "xyz"],
            &["live", "--hot", "--restart=abc"],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn parse_version_after_any_command() {
        for parts in [&["depot", "-V"][..], &["depot", "trim", "-V"], &["kit", "--version"], &["checkup", "-V"]] {
            assert!(matches!(parse(parts).unwrap().invocation, Errand::Version { detail: false }), "{parts:?}");
        }
        assert!(matches!(parse(&["pool", "-vV"]).unwrap().invocation, Errand::Version { detail: true }));
        assert!(matches!(parse(&["depot", "-V", "--help"]).unwrap().invocation, Errand::CommandHelp(_)));
    }

    #[test]
    fn parse_version_takes_no_value() {
        for parts in [&["--version=3"][..], &["depot", "where", "--version=3"], &["depot", "--version=3"]] {
            let err = error(parts);
            assert_eq!(err.text, "invalid value `3` for `--version`", "{parts:?}");
            assert_eq!(err.hint.as_deref(), Some("expected no value"));
        }
        assert_eq!(error(&["--help=x"]).text, "invalid value `x` for `--help`");
        assert_eq!(error(&["-V=1"]).text, "invalid value `1` for `-V`");
        // Unknown flags never show their `=value`, at the top level and below.
        assert_eq!(error(&["--frob=1"]).text, "unknown flag `--frob` for `whizzler`");
        assert_eq!(error(&["depot", "trim", "--frob=1"]).text, "unknown flag `--frob` for `whizzler depot trim`");
    }

    #[test]
    fn parse_kit_upgrade_release_shape() {
        for good in ["stable", "nightly", "v0.3.0", "0.3.0", "v1.2.3-rc.1+build.5"] {
            assert!(utility(&["kit", "upgrade", good]).positionals.len() == 1, "{good}");
        }
        for bad in ["v1/../x", "v1..2", "../x", "vx", "latest", "v", "1.0/", "a b"] {
            let err = error(&["kit", "upgrade", bad, "--preview"]);
            assert_eq!(err.text, format!("invalid value `{bad}` for `<RELEASE>`"), "{bad}");
        }
    }

    #[test]
    fn parse_bind_needs_an_address() {
        let err = error(&["depot", "share", "--bind", "notanaddr"]);
        assert!(err.text.contains("notanaddr") && err.text.contains("--bind"), "{}", err.text);
        assert_eq!(utility(&["depot", "share", "--bind", "0.0.0.0:7171"]).text("--bind"), Some("0.0.0.0:7171"));
    }

    #[cfg(unix)]
    #[test]
    fn parse_non_utf8_values_are_invalid() {
        use std::os::unix::ffi::OsStringExt;
        let bad = OsString::from_vec(vec![b'v', 0xff, b'1']);
        let mut args = words(&["timeline", "-o"]);
        args.push(bad.clone());
        args.push("build".into());
        let err = read_command_line(&args, None).unwrap_err();
        assert!(err.text.contains("--output"), "{}", err.text);
        let mut args = words(&["kit", "upgrade"]);
        args.push(bad.clone());
        let err = read_command_line(&args, None).unwrap_err();
        assert!(err.text.contains("<RELEASE>"), "{}", err.text);
        // Attached with `=`: still the value error, naming the flag.
        let mut attached = OsString::from("--unused-for=");
        attached.push(&bad);
        let err = read_command_line(&[OsString::from("depot"), "trim".into(), attached], None).unwrap_err();
        assert_eq!(err.text, "invalid value `v\u{fffd}1` for `--unused-for`");
        // A non-UTF-8 flag name is an unknown flag, shown lossily.
        let mut name = OsString::from("--");
        name.push(&bad);
        let err = read_command_line(&[OsString::from("depot"), name.clone()], None).unwrap_err();
        assert!(err.text.starts_with("unknown flag `--v\u{fffd}1` for `whizzler depot"), "{}", err.text);
        let err = read_command_line(&[name], None).unwrap_err();
        assert_eq!(err.text, "unknown flag `--v\u{fffd}1` for `whizzler`");
    }

    #[test]
    fn parse_kit_deploy_toolchain_needs_one_plugin() {
        assert!(error(&["kit", "deploy", "--toolchain", "x", "--plugin", "a", "--plugin", "b"]).text.contains("--toolchain"));
        assert!(utility(&["kit", "deploy", "--toolchain", "x", "--plugin", "a"]).has("--toolchain"));
    }
}
