//! The C/C++ cache mode (§2.2 "ccache mode"): off, ccache in front of the real
//! compiler, or the built-in cache. The decision is a pure function of the facts the
//! front end gathers, so every rule is unit-tested.

use std::path::{Path, PathBuf};

/// What the C/C++ aliases do during this build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CcMode {
    /// No aliases: the build sees the real compilers.
    Off,
    /// The aliases run this ccache with the real compiler.
    Ccache(PathBuf),
    /// The aliases use the built-in object cache.
    Builtin,
}

/// What ccache said about its own configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CcacheView {
    /// No ccache on `PATH` (or it was not looked for).
    Absent,
    /// Found, but its configuration could not be read.
    Unreadable(PathBuf),
    /// Found, with the `ccache -p` text.
    Settings(PathBuf, String),
}

/// The facts behind the decision.
#[derive(Clone, Debug)]
pub struct CcModeFacts<'a> {
    pub unix: bool,
    pub cc_off: bool,
    /// A usable depot (absent with `--uncached` or an unusable root).
    pub depot: bool,
    pub builtin_forced: bool,
    pub ccache: &'a CcacheView,
    /// `CCACHE_COMPILER` / `CCACHE_PATH` set in the environment.
    pub env_steers: bool,
    /// The `whizzler-cc-id` alias that `CCACHE_COMPILERCHECK` will name.
    pub probe_alias: &'a Path,
}

/// True when a `ccache -p` listing sets `compiler` or `path` (lines `(<origin>) key = value`).
pub fn ccache_steers_compiler(listing: &str) -> bool {
    listing.lines().any(|line| {
        let body = match line.trim_start().strip_prefix('(') {
            Some(rest) => rest.split_once(") ").map_or("", |(_, b)| b),
            None => line.trim(),
        };
        let Some((key, value)) = body.split_once('=') else { return false };
        matches!(key.trim(), "compiler" | "path") && !value.trim().is_empty()
    })
}

/// Decides the mode: `WHIZZLER_CC_OFF`, no depot or a non-Unix host turn both caches
/// off; ccache when it qualifies and the built-in cache is not forced; else built-in.
pub fn choose_cc_mode(facts: &CcModeFacts<'_>) -> CcMode {
    if !facts.unix || facts.cc_off || !facts.depot {
        return CcMode::Off;
    }
    if facts.builtin_forced || facts.env_steers {
        return CcMode::Builtin;
    }
    // ccache splits CCACHE_COMPILERCHECK on spaces: a probe path with blanks cannot be named.
    let probe_plain = facts.probe_alias.to_str().is_some_and(|p| !p.chars().any(char::is_whitespace));
    match facts.ccache {
        CcacheView::Settings(path, listing) if probe_plain && !ccache_steers_compiler(listing) => CcMode::Ccache(path.clone()),
        _ => CcMode::Builtin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts<'a>(view: &'a CcacheView, probe: &'a Path) -> CcModeFacts<'a> {
        CcModeFacts { unix: true, cc_off: false, depot: true, builtin_forced: false, ccache: view, env_steers: false, probe_alias: probe }
    }

    #[test]
    fn nativecc_ccache_mode_decision() {
        let probe = Path::new("/h/cache/cc-alias-0123/whizzler-cc-id");
        let tidy = CcacheView::Settings(PathBuf::from("/usr/bin/ccache"), "(default) compiler = \n(default) path = \n(default) max_size = 5.0G\n".into());
        assert_eq!(choose_cc_mode(&facts(&tidy, probe)), CcMode::Ccache(PathBuf::from("/usr/bin/ccache")));
        assert_eq!(choose_cc_mode(&facts(&CcacheView::Absent, probe)), CcMode::Builtin);
        assert_eq!(choose_cc_mode(&facts(&CcacheView::Unreadable(PathBuf::from("/x/ccache")), probe)), CcMode::Builtin);
        let pinned = CcacheView::Settings(PathBuf::from("/usr/bin/ccache"), "(/home/u/.config/ccache/ccache.conf) compiler = gcc-12\n".into());
        assert_eq!(choose_cc_mode(&facts(&pinned, probe)), CcMode::Builtin);
        let pathed = CcacheView::Settings(PathBuf::from("/usr/bin/ccache"), "(environment) path = /opt/bin\n".into());
        assert_eq!(choose_cc_mode(&facts(&pathed, probe)), CcMode::Builtin);
        assert_eq!(choose_cc_mode(&CcModeFacts { builtin_forced: true, ..facts(&tidy, probe) }), CcMode::Builtin);
        assert_eq!(choose_cc_mode(&CcModeFacts { env_steers: true, ..facts(&tidy, probe) }), CcMode::Builtin);
        assert_eq!(choose_cc_mode(&CcModeFacts { probe_alias: Path::new("/My Home/whizzler-cc-id"), ..facts(&tidy, probe) }), CcMode::Builtin);
        // WHIZZLER_CC_OFF wins over everything, and so does a missing depot (--uncached).
        assert_eq!(choose_cc_mode(&CcModeFacts { cc_off: true, builtin_forced: true, ..facts(&tidy, probe) }), CcMode::Off);
        assert_eq!(choose_cc_mode(&CcModeFacts { depot: false, ..facts(&tidy, probe) }), CcMode::Off);
        assert_eq!(choose_cc_mode(&CcModeFacts { unix: false, ..facts(&tidy, probe) }), CcMode::Off);
    }

    #[test]
    fn nativecc_ccache_listing_is_read_per_key() {
        assert!(!ccache_steers_compiler("(default) compiler_check = mtime\n(default) compiler_type = auto\n"));
        assert!(ccache_steers_compiler("compiler = clang\n"));
        assert!(!ccache_steers_compiler("(default) prefix_command = \n"));
    }
}
