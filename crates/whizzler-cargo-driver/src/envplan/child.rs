//! `ConductorEnv`: the explicit environment of every child process (no `set_var`).
//!
//! A snapshot of the process environment plus the changes made to it, kept as an
//! ordered list of pairs. On Windows names compare case-insensitively, as the OS does.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::ffi::{OsStr, OsString};

/// The environment a child process will receive.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConductorEnv {
    pairs: Vec<(OsString, OsString)>,
}

/// True when two variable names denote the same variable on this OS.
pub fn names_match(a: &OsStr, b: &OsStr) -> bool {
    match (cfg!(windows), a.to_str(), b.to_str()) {
        (true, Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
        _ => a == b,
    }
}

/// True when `name` starts with `prefix` on this OS's name rules.
fn name_has_prefix(name: &OsStr, prefix: &str) -> bool {
    let Some(name) = name.to_str() else {
        return false;
    };
    if cfg!(windows) {
        name.len() >= prefix.len() && name[..prefix.len()].eq_ignore_ascii_case(prefix)
    } else {
        name.starts_with(prefix)
    }
}

#[cfg(windows)]
#[derive(Hash, PartialEq, Eq)]
enum EnvIndexKey {
    AsciiFolded(String),
    Raw(OsString),
}

#[cfg(windows)]
fn env_index_key(name: &OsStr) -> EnvIndexKey {
    match name.to_str() {
        Some(s) => EnvIndexKey::AsciiFolded(s.to_ascii_lowercase()),
        None => EnvIndexKey::Raw(name.to_os_string()),
    }
}

#[cfg(not(windows))]
fn env_index_key(name: &OsStr) -> OsString {
    name.to_os_string()
}

impl ConductorEnv {
    /// Snapshot of the process env (OsString pairs).
    pub fn inherit() -> ConductorEnv {
        ConductorEnv::seeded_with(std::env::vars_os())
    }

    /// An environment made of exactly these pairs (later duplicates win).
    pub fn seeded_with(pairs: impl IntoIterator<Item = (OsString, OsString)>) -> ConductorEnv {
        let iter = pairs.into_iter();
        let (lower, _) = iter.size_hint();
        let mut env = ConductorEnv { pairs: Vec::with_capacity(lower) };
        let mut index = None;
        for (k, v) in iter {
            if lower <= 16 && env.pairs.len() < 16 && index.is_none() {
                env.set(k, v);
                continue;
            }
            let map = index.get_or_insert_with(|| {
                let mut m = HashMap::with_capacity(env.pairs.len().max(lower));
                for (idx, (name, _)) in env.pairs.iter().enumerate() {
                    m.insert(env_index_key(name), idx);
                }
                m
            });
            match map.entry(env_index_key(&k)) {
                Entry::Occupied(entry) => {
                    env.pairs[*entry.get()].1 = v;
                }
                Entry::Vacant(entry) => {
                    let idx = env.pairs.len();
                    entry.insert(idx);
                    env.pairs.push((k, v));
                }
            }
        }
        env
    }

    pub fn get(&self, k: &str) -> Option<&OsStr> {
        self.pairs.iter().find(|(name, _)| names_match(name, OsStr::new(k))).map(|(_, v)| v.as_os_str())
    }

    pub fn set(&mut self, k: impl Into<OsString>, v: impl Into<OsString>) {
        let (k, v) = (k.into(), v.into());
        match self.pairs.iter_mut().find(|(name, _)| names_match(name, &k)) {
            Some(slot) => slot.1 = v,
            None => self.pairs.push((k, v)),
        }
    }

    pub fn remove(&mut self, k: &str) {
        self.pairs.retain(|(name, _)| !names_match(name, OsStr::new(k)));
    }

    /// Removes every variable whose name starts with `prefix` (e.g. `__WHIZZLER_`).
    pub fn drop_family(&mut self, prefix: &str) {
        self.pairs.retain(|(name, _)| !name_has_prefix(name, prefix));
    }

    /// Replaces the command's environment with exactly this one.
    pub fn apply(&self, cmd: &mut std::process::Command) {
        cmd.env_clear();
        cmd.envs(self.pairs.iter().map(|(k, v)| (k, v)));
    }

    /// Every pair, in order (for daemon requests and the cast key).
    pub fn pairs(&self) -> Vec<(OsString, OsString)> {
        self.pairs.clone()
    }

    /// Borrowed view of every pair, in order (avoids cloning on fast paths).
    pub fn as_pairs(&self) -> &[(OsString, OsString)] {
        &self.pairs
    }

    /// The value as UTF-8 text when set, non-empty and valid.
    pub fn text(&self, k: &str) -> Option<&str> {
        self.get(k).and_then(OsStr::to_str).filter(|v| !v.is_empty())
    }

    /// The variable when set and non-empty.
    pub fn present_value(&self, k: &str) -> Option<&OsStr> {
        self.get(k).filter(|v| !v.is_empty())
    }

    /// Test support: [`ConductorEnv::seeded_with`] over plain-text pairs.
    #[cfg(test)]
    pub fn from_text_pairs(pairs: &[(&str, &str)]) -> ConductorEnv {
        ConductorEnv::seeded_with(pairs.iter().map(|&(name, value)| (name.into(), value.into())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ConductorEnv {
        ConductorEnv::seeded_with([
            (OsString::from("PATH"), OsString::from("/bin")),
            (OsString::from("__WHIZZLER_WRAPPER"), OsString::from("1")),
            (OsString::from("__WHIZZLER_SESSION"), OsString::from("/s")),
            (OsString::from("WHIZZLER_HOME"), OsString::from("/h")),
        ])
    }

    #[test]
    fn child_env_set_get_remove_and_drop_family() {
        let mut env = sample();
        assert_eq!(env.get("PATH"), Some(OsStr::new("/bin")));
        env.set("PATH", "/usr/bin");
        assert_eq!(env.get("PATH"), Some(OsStr::new("/usr/bin")));
        assert_eq!(env.pairs().len(), 4, "set replaces in place");
        env.remove("WHIZZLER_HOME");
        assert_eq!(env.get("WHIZZLER_HOME"), None);
        env.drop_family("__WHIZZLER_");
        assert_eq!(env.pairs(), vec![(OsString::from("PATH"), OsString::from("/usr/bin"))]);
    }

    #[test]
    fn child_env_apply_replaces_the_whole_environment() {
        let mut env = sample();
        env.remove("__WHIZZLER_WRAPPER");
        let mut cmd = std::process::Command::new("true");
        cmd.env("STRAY", "x");
        env.apply(&mut cmd);
        let seen: Vec<(OsString, Option<OsString>)> =
            cmd.get_envs().map(|(k, v)| (k.to_os_string(), v.map(OsStr::to_os_string))).collect();
        assert!(seen.iter().all(|(k, _)| k != "STRAY" && k != "__WHIZZLER_WRAPPER"), "{seen:?}");
        assert!(seen.iter().any(|(k, v)| k == "PATH" && v.as_deref() == Some(OsStr::new("/bin"))));
    }

    #[test]
    fn child_env_text_ignores_empty_values() {
        let mut env = sample();
        env.set("EMPTY", "");
        assert_eq!(env.text("EMPTY"), None);
        assert_eq!(env.text("WHIZZLER_HOME"), Some("/h"));
    }

    #[test]
    fn child_env_seeded_with_dedups_large_env_preserving_order_and_last_write() {
        let mut pairs: Vec<(OsString, OsString)> = (0..32)
            .map(|i| (OsString::from(format!("VAR_{i:02}")), OsString::from(format!("v{i}"))))
            .collect();
        pairs.push((OsString::from("VAR_02"), OsString::from("updated-2")));
        pairs.push((OsString::from("VAR_25"), OsString::from("updated-25")));
        #[cfg(windows)]
        pairs.push((OsString::from("var_03"), OsString::from("updated-3-case")));
        let env = ConductorEnv::seeded_with(pairs);
        assert_eq!(env.as_pairs().len(), 32);
        assert_eq!(env.as_pairs()[2], (OsString::from("VAR_02"), OsString::from("updated-2")));
        assert_eq!(env.as_pairs()[25], (OsString::from("VAR_25"), OsString::from("updated-25")));
        #[cfg(windows)]
        assert_eq!(env.as_pairs()[3], (OsString::from("VAR_03"), OsString::from("updated-3-case")));
    }
}
