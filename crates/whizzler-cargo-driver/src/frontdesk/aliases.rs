//! Subcommand classes (§2.6) and Cargo `[alias]` resolution.
//!
//! User aliases are resolved here rather than bypassed (the system being replaced
//! bypassed them, a known defect). Sources, nearest first: `CARGO_ALIAS_<NAME>`,
//! `.cargo/config.toml` then `.cargo/config` in the working directory and each
//! ancestor, then `$CARGO_HOME/config.toml` / `config`. An alias never shadows a
//! built-in Cargo command, as in Cargo.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;

/// The §2.6 subcommand classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrandKind {
    /// `build`, `run`, `rustc`, `install`: backend + depot.
    Codegen,
    /// `test`, `bench`: backend + depot, doctests, unwinding forced on.
    Tests,
    /// `check`, `clippy`, `doc`, `rustdoc`, `fix`, `package`, `publish`: depot only.
    Check,
    /// Anything else: plain Cargo.
    Other,
}

/// The class of a resolved (alias-free) subcommand.
pub fn classify_subcommand(sub: &str) -> ErrandKind {
    ERRAND_CLASSES.iter().find(|(_, members)| members.contains(&sub)).map_or(ErrandKind::Other, |&(kind, _)| kind)
}

/// The §2.6 table: every subcommand not listed is `Other`.
const ERRAND_CLASSES: [(ErrandKind, &[&str]); 3] = [
    (ErrandKind::Codegen, &["build", "run", "rustc", "install"]),
    (ErrandKind::Tests, &["test", "bench", "nextest", "mutants"]),
    (ErrandKind::Check, &["check", "clippy", "doc", "rustdoc", "fix", "package", "publish"]),
];

/// A subcommand after alias resolution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedCommand {
    pub subcommand: String,
    /// The alias's extra words, then the user's arguments, in order.
    pub args: Vec<OsString>,
}

/// How many alias hops are followed before giving up (Cargo also stops cycles).
pub const ALIAS_HOPS_LIMIT_COUNT: usize = 16;

/// Cargo's own short spellings.
const CARGO_SHORTHANDS: [(&str, &str); 6] =
    [("b", "build"), ("c", "check"), ("d", "doc"), ("r", "run"), ("t", "test"), ("rm", "remove")];

/// Built-in Cargo commands: an alias with one of these names is ignored.
const CARGO_OWN_VERBS: &[&str] = &[
    "add",
    "bench",
    "build",
    "check",
    "clean",
    "clippy",
    "config",
    "doc",
    "fetch",
    "fix",
    "fmt",
    "generate-lockfile",
    "git-checkout",
    "help",
    "info",
    "init",
    "install",
    "locate-project",
    "login",
    "logout",
    "metadata",
    "new",
    "owner",
    "package",
    "pkgid",
    "publish",
    "read-manifest",
    "remove",
    "report",
    "run",
    "rustc",
    "rustdoc",
    "search",
    "test",
    "tree",
    "uninstall",
    "update",
    "vendor",
    "verify-project",
    "version",
    "yank",
];

/// Resolves Cargo's built-in aliases (`b`, `c`, `d`, `r`, `t`, `rm`) and user `[alias]`
/// entries (`.cargo/config.toml` / `.cargo/config` from `cwd` up, then `CARGO_HOME`, and
/// `CARGO_ALIAS_<NAME>`), recursively with a bound. Aliases never shadow built-in commands.
pub fn untangle_alias(sub: &OsStr, args: &[OsString], cwd: &Path, env: &ConductorEnv) -> ResolvedCommand {
    let Some(first) = sub.to_str() else {
        return ResolvedCommand { subcommand: sub.to_string_lossy().into_owned(), args: args.to_vec() };
    };
    let sources = alias_sources(cwd, env);
    unfold_alias(first, args, &|name| alias_words(name, env, &sources))
}

/// The expansion loop over an alias lookup (pure; used by tests).
fn unfold_alias(first: &str, args: &[OsString], lookup: &dyn Fn(&str) -> Option<Vec<String>>) -> ResolvedCommand {
    let mut current = first.to_string();
    let mut prefix: Vec<String> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for _ in 0..ALIAS_HOPS_LIMIT_COUNT {
        if let Some((_, long)) = CARGO_SHORTHANDS.iter().find(|(short, _)| *short == current) {
            current = long.to_string();
            break;
        }
        if CARGO_OWN_VERBS.contains(&current.as_str()) || seen.contains(&current) {
            break;
        }
        let Some(words) = lookup(&current) else { break };
        let Some((head, rest)) = words.split_first() else { break };
        seen.push(current.clone());
        let mut next_prefix: Vec<String> = rest.to_vec();
        next_prefix.extend(prefix);
        prefix = next_prefix;
        current = head.clone();
    }
    let mut out: Vec<OsString> = prefix.into_iter().map(OsString::from).collect();
    out.extend_from_slice(args);
    ResolvedCommand { subcommand: current, args: out }
}

/// Every Cargo config file that may define aliases, nearest first.
fn alias_sources(cwd: &Path, env: &ConductorEnv) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for dir in cwd.ancestors() {
        files.push(dir.join(".cargo").join("config.toml"));
        files.push(dir.join(".cargo").join("config"));
    }
    if let Some(home) = cargo_home_of(env) {
        files.push(home.join("config.toml"));
        files.push(home.join("config"));
    }
    files
}

/// `CARGO_HOME` from `env`, else `~/.cargo`.
pub fn cargo_home_of(env: &ConductorEnv) -> Option<PathBuf> {
    if let Some(home) = env.present_value(names::CARGO_HOME) {
        return Some(PathBuf::from(home));
    }
    let home = if cfg!(windows) {
        env.present_value("USERPROFILE").or_else(|| env.present_value("HOME"))
    } else {
        env.present_value("HOME")
    };
    home.map(|h| PathBuf::from(h).join(".cargo"))
}

/// The words of alias `name`: the environment first, then the nearest config file.
fn alias_words(name: &str, env: &ConductorEnv, sources: &[PathBuf]) -> Option<Vec<String>> {
    let var = format!("CARGO_ALIAS_{}", name.to_ascii_uppercase().replace('-', "_"));
    if let Some(value) = env.text(&var) {
        return Some(split_alias_line(value));
    }
    sources.iter().find_map(|file| {
        let text = std::fs::read_to_string(file).ok()?;
        alias_in_config(&text, name)
    })
}

/// The `[alias]` entry `name` of a Cargo config text: a string split on whitespace, or an array of strings.
fn alias_in_config(text: &str, name: &str) -> Option<Vec<String>> {
    let doc = text.parse::<toml_edit::DocumentMut>().ok()?;
    let item = doc.get("alias")?.get(name)?;
    match item.as_str() {
        Some(line) => Some(split_alias_line(line)),
        // Every element must be a string, or the alias is unusable.
        None => item.as_array()?.iter().map(|word| word.as_str().map(String::from)).collect(),
    }
}

/// A one-line alias value: its whitespace-separated words.
fn split_alias_line(line: &str) -> Vec<String> {
    line.split_whitespace().map(String::from).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        crate::chores::burrow::scratch_den(&format!("alias-{tag}"))
    }

    fn os(words: &[&str]) -> Vec<OsString> {
        words.iter().copied().map(OsString::from).collect()
    }

    fn env_with_home(home: &Path) -> ConductorEnv {
        ConductorEnv::seeded_with([("CARGO_HOME".into(), home.into())])
    }

    #[test]
    fn classes_follow_the_subcommand_table() {
        for (sub, class) in [
            ("build", ErrandKind::Codegen),
            ("install", ErrandKind::Codegen),
            ("test", ErrandKind::Tests),
            ("bench", ErrandKind::Tests),
            ("nextest", ErrandKind::Tests),
            ("mutants", ErrandKind::Tests),
            ("clippy", ErrandKind::Check),
            ("publish", ErrandKind::Check),
            ("fmt", ErrandKind::Other),
            ("tree", ErrandKind::Other),
            ("run", ErrandKind::Codegen),
            ("rustc", ErrandKind::Codegen),
            ("check", ErrandKind::Check),
            ("doc", ErrandKind::Check),
            ("rustdoc", ErrandKind::Check),
            ("fix", ErrandKind::Check),
            ("package", ErrandKind::Check),
            ("", ErrandKind::Other),
        ] {
            assert_eq!(classify_subcommand(sub), class, "{sub}");
        }
    }

    #[test]
    fn alias_builtin_shorthands_resolve() {
        let dir = scratch("short");
        let env = env_with_home(&dir.join("nohome"));
        let got = untangle_alias(OsStr::new("b"), &os(&["--release"]), &dir, &env);
        assert_eq!(got, ResolvedCommand { subcommand: "build".into(), args: os(&["--release"]) });
        assert_eq!(untangle_alias(OsStr::new("t"), &[], &dir, &env).subcommand, "test");
        assert_eq!(untangle_alias(OsStr::new("rm"), &[], &dir, &env).subcommand, "remove");
    }

    #[test]
    fn alias_user_entries_from_a_nested_config_expand() {
        let top = scratch("user");
        let inner = top.join("a").join("b");
        std::fs::create_dir_all(inner.join(".cargo")).unwrap();
        std::fs::create_dir_all(top.join(".cargo")).unwrap();
        std::fs::write(top.join(".cargo/config.toml"), "[alias]\nrel = \"far --far\"\nxb = \"build --far\"\n").unwrap();
        std::fs::write(inner.join(".cargo/config.toml"), "[alias]\nxb = [\"rel\", \"--near\"]\nbuild = \"check\"\n")
            .unwrap();
        let env = env_with_home(&top.join("nohome"));
        let got = untangle_alias(OsStr::new("xb"), &os(&["--user"]), &inner, &env);
        // xb (nearest, array) → rel --near → far --far --near
        assert_eq!(got.subcommand, "far");
        assert_eq!(got.args, os(&["--far", "--near", "--user"]));
        // An alias named like a built-in is ignored.
        assert_eq!(untangle_alias(OsStr::new("build"), &[], &inner, &env).subcommand, "build");
        // CARGO_HOME config and the environment.
        let home = top.join("home");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(home.join("config.toml"), "[alias]\nhx = \"check -q\"\n").unwrap();
        let mut env = env_with_home(&home);
        assert_eq!(untangle_alias(OsStr::new("hx"), &[], &top, &env).args, os(&["-q"]));
        env.set("CARGO_ALIAS_HX", "test --doc");
        let got = untangle_alias(OsStr::new("hx"), &[], &top, &env);
        assert_eq!((got.subcommand.as_str(), got.args), ("test", os(&["--doc"])));
    }

    #[test]
    fn alias_cycles_and_long_chains_stop() {
        let looped = |name: &str| match name {
            "ping" => Some(vec!["pong".to_string()]),
            "pong" => Some(vec!["ping".to_string()]),
            _ => None,
        };
        let got = unfold_alias("ping", &[], &looped);
        assert_eq!(got.subcommand, "ping");
        let chain = |name: &str| {
            let n: usize = name.trim_start_matches('x').parse().ok()?;
            Some(vec![format!("x{}", n + 1), format!("-{n}")])
        };
        let got = unfold_alias("x0", &[], &chain);
        assert_eq!(got.subcommand, format!("x{ALIAS_HOPS_LIMIT_COUNT}"));
        assert_eq!(got.args.len(), ALIAS_HOPS_LIMIT_COUNT);
    }

    #[test]
    fn cargo_home_of_matches_platform_home_precedence() {
        let with_cargo = ConductorEnv::seeded_with([
            ("CARGO_HOME".into(), "/custom/cargo".into()),
            ("HOME".into(), "/unix/home".into()),
            ("USERPROFILE".into(), "/win/profile".into()),
        ]);
        assert_eq!(cargo_home_of(&with_cargo), Some(PathBuf::from("/custom/cargo")));

        let both = ConductorEnv::seeded_with([
            ("HOME".into(), "/unix/home".into()),
            ("USERPROFILE".into(), "/win/profile".into()),
        ]);
        let expected = if cfg!(windows) {
            Some(PathBuf::from("/win/profile").join(".cargo"))
        } else {
            Some(PathBuf::from("/unix/home").join(".cargo"))
        };
        assert_eq!(cargo_home_of(&both), expected);

        let userprofile_only = ConductorEnv::seeded_with([("USERPROFILE".into(), "/win/profile".into())]);
        let expected_up = if cfg!(windows) {
            Some(PathBuf::from("/win/profile").join(".cargo"))
        } else {
            None
        };
        assert_eq!(cargo_home_of(&userprofile_only), expected_up);
    }

    #[cfg(unix)]
    #[test]
    fn alias_non_utf8_subcommand_is_left_alone() {
        use std::os::unix::ffi::OsStrExt;
        let dir = scratch("bytes");
        let got = untangle_alias(OsStr::from_bytes(b"x\xffy"), &os(&["a"]), &dir, &env_with_home(&dir));
        assert_eq!(got.args, os(&["a"]));
        assert!(got.subcommand.starts_with('x'));
    }
}
