//! Whizzler home, root precedence (env > project pin > global pin > default) and
//! [`RootOrigin`] (§11.2.1, §11.2.2), plus the front end's claim and the handoff.

use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

use crate::edition::claim_root_dir;
use crate::fault::{DepotError, PinFault};
use crate::fsguard::lexical_normalise;
use crate::notices::{warn_legacy_settings_once, warn_pin_fault_once, LEGACY_SETTINGS_LEAF};
use crate::pinbook::{canonicalise_longest_prefix, expand_pin_value, load_pins_lenient};

/// `WHIZZLER_HOME`: the whizzler home directory.
pub(crate) const ENV_HOME: &str = "WHIZZLER_HOME";
/// `WHIZZLER_STORE`: depot root override, used verbatim.
pub(crate) const ENV_STORE: &str = "WHIZZLER_STORE";
/// The default home leaf under the user's home directory (§12.18).
const HOME_LEAF: &str = ".whizzler";

pub const HOME_DEPOT_LEAF: &str = "depot"; // <home>/depot

/// WHIZZLER_HOME, else ~/.whizzler, else <tmp>/.whizzler.
pub fn home_base() -> PathBuf {
    home_base_with(&|name| std::env::var_os(name))
}

pub fn home_base_with(env: &dyn Fn(&str) -> Option<OsString>) -> PathBuf {
    if let Some(home) = env(ENV_HOME).filter(|v| !v.is_empty()) {
        return PathBuf::from(home);
    }
    match user_home_with(env) {
        Some(user) => user.join(HOME_LEAF),
        None => std::env::temp_dir().join(HOME_LEAF),
    }
}

/// The user's home directory from the given environment.
pub(crate) fn user_home_with(env: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let names: &[&str] = if cfg!(windows) { &["USERPROFILE", "HOME"] } else { &["HOME"] };
    names.iter().find_map(|name| env(name).filter(|v| !v.is_empty()).map(PathBuf::from))
}

pub fn home_depot_path(home: &Path) -> PathBuf {
    home.join(HOME_DEPOT_LEAF)
}

/// Where the depot root came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RootOrigin {
    Env,
    ProjectPin { project: PathBuf },
    GlobalPin,
    Default,
}

/// A resolved (not claimed) depot root.
#[derive(Clone, Debug)]
pub struct RootChoice {
    pub path: PathBuf,                // verbatim for Env; normalised absolute otherwise
    pub origin: RootOrigin,
    pub pin_fault: Option<PinFault>,  // set when a bad pin book forced Default
}

/// Precedence of §11.2.2. Side effects: at most the once-per-process pin-book and
/// legacy-`config.toml` warnings (D6.1). Never creates anything.
pub fn locate_root(cwd: &Path) -> RootChoice {
    let home = home_base();
    let env_root = std::env::var_os(ENV_STORE);
    warn_legacy_settings_once(&home);
    let choice = locate_root_with(cwd, &home, env_root.as_deref());
    if let Some(fault) = &choice.pin_fault {
        warn_pin_fault_once(fault, &choice.path);
    }
    choice
}

/// Same precedence with explicit inputs; prints nothing (tests).
pub fn locate_root_with(cwd: &Path, home: &Path, env_root: Option<&OsStr>) -> RootChoice {
    match env_root.filter(|v| !v.is_empty()) {
        Some(value) => RootChoice { path: PathBuf::from(value), origin: RootOrigin::Env, pin_fault: None },
        None => pinned_or_default(cwd, home),
    }
}

/// The root when the environment names none: the longest matching project pin, then
/// the global pin, then the default under `home`.
fn pinned_or_default(cwd: &Path, home: &Path) -> RootChoice {
    let default_path = absolute_from(cwd, &home_depot_path(home));
    let book = match load_pins_lenient(home) {
        (Some(book), None) => book,
        // No pin book, or one that does not load (the fault wins over a partial book).
        (_, pin_fault) => return RootChoice { path: default_path, origin: RootOrigin::Default, pin_fault },
    };
    let abs_cwd = absolute_from(&std::env::current_dir().unwrap_or_default(), cwd);
    let lexical_cwd = lexical_normalise(&abs_cwd);
    let canonical_cwd = canonicalise_longest_prefix(&lexical_cwd);
    let mut best: Option<(usize, usize, PathBuf, &String)> = None;
    for (project, depot) in &book.by_project {
        if project.trim().is_empty() || depot.trim().is_empty() {
            continue;
        }
        let project_dir = expand_pin_value(project, home);
        if !contains_by_components(&project_dir, &canonical_cwd) && !contains_by_components(&project_dir, &lexical_cwd) {
            continue;
        }
        let depth = project_dir.components().count();
        let bytes = project_dir.as_os_str().len();
        if best.as_ref().is_none_or(|(d, b, _, _)| (depth, bytes) > (*d, *b)) {
            best = Some((depth, bytes, project_dir, depot));
        }
    }
    if let Some((_, _, project, depot)) = best {
        return RootChoice {
            path: expand_pin_value(depot, home),
            origin: RootOrigin::ProjectPin { project },
            pin_fault: None,
        };
    }
    if let Some(global) = book.everywhere.as_deref().filter(|g| !g.trim().is_empty()) {
        return RootChoice { path: expand_pin_value(global, home), origin: RootOrigin::GlobalPin, pin_fault: None };
    }
    RootChoice { path: default_path, origin: RootOrigin::Default, pin_fault: None }
}

/// True when `dir` equals `path` or is one of its ancestors, by whole components.
fn contains_by_components(dir: &Path, path: &Path) -> bool {
    let mut path_parts = path.components().filter(|c| !matches!(c, Component::CurDir));
    for part in dir.components().filter(|c| !matches!(c, Component::CurDir)) {
        match path_parts.next() {
            Some(other) if other == part => {}
            _ => return false,
        }
    }
    true
}

fn absolute_from(cwd: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() { lexical_normalise(path) } else { lexical_normalise(&cwd.join(path)) }
}

/// Front end only, once per build: `locate_root` + `claim_root_dir` (§12.27) + canonicalise once (§12.25).
///
/// Fields are private so callers cannot forge or mutate `real` to bypass `claim_root()`.
pub struct ClaimedRoot {
    choice: RootChoice,
    real: PathBuf, // `real` is absolute and canonical
}

impl ClaimedRoot {
    /// How the depot root was chosen.
    pub fn choice(&self) -> &RootChoice {
        &self.choice
    }

    /// The absolute, canonical path of the claimed depot root.
    pub fn real(&self) -> &Path {
        &self.real
    }

    /// Consumes this handle and returns the absolute, canonical depot root path.
    pub fn into_real(self) -> PathBuf {
        self.real
    }
}

// The error shape is fixed by the design (D2.2); it is returned once per build.
#[allow(clippy::result_large_err)]
pub fn claim_root(cwd: &Path) -> Result<ClaimedRoot, (RootChoice, DepotError)> {
    let choice = locate_root(cwd);
    let target = absolute_from(cwd, &choice.path);
    if let Err(e) = claim_root_dir(&target) {
        if e.is_dangling_root() {
            let pointee = std::fs::read_link(&target).unwrap_or_default();
            crate::notices::warn_dangling_root_once(&target, &pointee);
        }
        return Err((choice, e));
    }
    match std::fs::canonicalize(&target) {
        Ok(real) => Ok(ClaimedRoot { choice, real }),
        Err(e) => Err((choice, DepotError::io("resolve the depot root", &target, e))),
    }
}

/// The front end's handoff to every child (Appendix A §5b).
pub const ROOT_HANDOFF_VAR: &str = "__WHIZZLER_CACHE_ROOT";

/// Value of `__WHIZZLER_CACHE_ROOT` if it is set, non-empty and absolute; otherwise None.
/// Never resolves pins, never looks at the working directory, never claims.
pub fn handed_root() -> Option<PathBuf> {
    std::env::var_os(ROOT_HANDOFF_VAR).filter(|v| !v.is_empty()).map(PathBuf::from).filter(|p| p.is_absolute())
}

/// `<home>/config.toml` if it exists; never opened.
pub fn legacy_settings_file(home: &Path) -> Option<PathBuf> {
    let path = home.join(LEGACY_SETTINGS_LEAF);
    std::fs::symlink_metadata(&path).ok().map(|_| path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pinbook::{save_pins, PinBook};
    use crate::testkit::{scratch_dir, EnvGuard};
    use std::collections::BTreeMap;

    fn home_with_pins(tag: &str, everywhere: Option<&str>, pins: &[(&str, &str)]) -> PathBuf {
        let home = scratch_dir(tag).join("home");
        let by_project: BTreeMap<String, String> =
            pins.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        save_pins(&home, &PinBook { everywhere: everywhere.map(str::to_string), by_project, max_size: None }).unwrap();
        home
    }

    #[test]
    fn whereabouts_precedence_env_then_longest_project_then_global_then_default() {
        let abs = |p: &str| if cfg!(windows) { format!("C:{p}") } else { p.to_string() };
        let (global_pin, pin_a, pin_ab) = (abs("/global/depot"), abs("/pin/a"), abs("/pin/ab"));
        let work = scratch_dir("where-prec");
        let project = work.join("a/b");
        std::fs::create_dir_all(project.join("c")).unwrap();
        let a = work.join("a");
        let home = home_with_pins(
            "where-prec-home",
            Some(&global_pin),
            &[(a.to_str().unwrap(), &pin_a), (project.to_str().unwrap(), &pin_ab)],
        );
        let cwd = project.join("c");
        let env = locate_root_with(&cwd, &home, Some(OsStr::new("rel/store")));
        assert_eq!((env.path, env.origin), (PathBuf::from("rel/store"), RootOrigin::Env));
        let pinned = locate_root_with(&cwd, &home, Some(OsStr::new("")));
        assert_eq!(pinned.path, PathBuf::from(&pin_ab));
        assert_eq!(pinned.origin, RootOrigin::ProjectPin { project: project.clone() });
        let global = locate_root_with(&work, &home, None);
        assert_eq!((global.path, global.origin), (PathBuf::from(&global_pin), RootOrigin::GlobalPin));
        let empty_home = scratch_dir("where-default").join("home");
        let fallback = locate_root_with(&cwd, &empty_home, None);
        assert_eq!((fallback.path, fallback.origin), (empty_home.join("depot"), RootOrigin::Default));
        assert!(fallback.pin_fault.is_none());
    }

    #[test]
    fn whereabouts_pins_match_whole_components() {
        let work = scratch_dir("where-boundary");
        std::fs::create_dir_all(work.join("a/bc")).unwrap();
        let home = home_with_pins("where-boundary-home", None, &[(work.join("a/b").to_str().unwrap(), "/pin/b")]);
        let choice = locate_root_with(&work.join("a/bc"), &home, None);
        assert_eq!(choice.origin, RootOrigin::Default);
    }

    #[cfg(unix)]
    #[test]
    fn whereabouts_cwd_matches_in_canonical_and_lexical_forms() {
        let work = scratch_dir("where-forms");
        let real = work.join("real/proj");
        std::fs::create_dir_all(&real).unwrap();
        std::os::unix::fs::symlink(work.join("real"), work.join("alias")).unwrap();
        // Pin on the canonical form, cwd through the symlink.
        let home = home_with_pins("where-forms-home", None, &[(real.to_str().unwrap(), "/pin/real")]);
        let choice = locate_root_with(&work.join("alias/proj/./"), &home, None);
        assert_eq!(choice.path, PathBuf::from("/pin/real"));
        // Pin on the symlinked (lexical) form.
        let home2 = home_with_pins("where-forms-home2", None, &[(work.join("alias/proj").to_str().unwrap(), "/pin/alias")]);
        let choice = locate_root_with(&work.join("alias/proj"), &home2, None);
        assert_eq!(choice.path, PathBuf::from("/pin/alias"));
    }

    #[test]
    fn whereabouts_relative_pin_values_anchor_to_home() {
        let work = scratch_dir("where-rel");
        let home = home_with_pins("where-rel-home", Some("depots/./main/../g"), &[]);
        let choice = locate_root_with(&work, &home, None);
        assert_eq!(choice.path, home.join("depots/g"));
    }

    #[test]
    fn whereabouts_bad_pin_book_falls_back_to_default_with_fault() {
        let home = scratch_dir("where-bad").join("home");
        crate::fsguard::mint_owner_dirs(&home).unwrap();
        let file = crate::pinbook::pin_book_path(&home);
        crate::fsguard::mint_owner_file(&file).unwrap();
        std::fs::write(&file, b"{\"everywhere\": 5}").unwrap();
        let choice = locate_root_with(&home, &home, None);
        assert_eq!(choice.origin, RootOrigin::Default);
        assert_eq!(choice.path, home.join("depot"));
        assert!(matches!(choice.pin_fault, Some(PinFault::Invalid { .. })));
    }

    #[test]
    fn whereabouts_handed_root_rejects_unset_empty_and_relative() {
        let mut guard = EnvGuard::set(ROOT_HANDOFF_VAR, None);
        assert_eq!(handed_root(), None);
        guard.put(ROOT_HANDOFF_VAR, Some(""));
        assert_eq!(handed_root(), None);
        guard.put(ROOT_HANDOFF_VAR, Some("relative/depot"));
        assert_eq!(handed_root(), None);
        assert!(crate::Depot::from_handoff().is_none());
        let root = scratch_dir("where-handoff");
        guard.put(ROOT_HANDOFF_VAR, Some(root.to_str().unwrap()));
        assert_eq!(handed_root(), Some(root.clone()));
        std::fs::write(root.join("stray"), b"x").unwrap();
        assert!(crate::Depot::from_handoff().is_none(), "a foreign root is not handed out");
        let fresh = scratch_dir("where-handoff-fresh");
        guard.put(ROOT_HANDOFF_VAR, Some(fresh.to_str().unwrap()));
        assert!(crate::Depot::from_handoff().is_none(), "an unclaimed root is not Ready");
        crate::edition::claim_root_dir(&fresh).unwrap();
        assert!(crate::Depot::from_handoff().is_some());
    }

    #[test]
    fn whereabouts_claim_root_ignores_probe_files_and_canonicalises() {
        let work = scratch_dir("where-claim");
        let root = work.join("store");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join(".wz~probe.1.1"), b"").unwrap();
        let mut guard = EnvGuard::set(ENV_STORE, Some(root.to_str().unwrap()));
        guard.put(ENV_HOME, Some(work.join("home").to_str().unwrap()));
        let claimed = claim_root(&work).map_err(|(_, e)| e).unwrap();
        let expected_real = std::fs::canonicalize(&root).unwrap();
        assert_eq!(claimed.real(), expected_real.as_path());
        assert_eq!(claimed.choice().origin, RootOrigin::Env);
        assert_eq!(claimed.into_real(), expected_real);
        assert_eq!(crate::edition::inspect_root(&root), crate::edition::RootState::Ready);
        let foreign = work.join("foreign");
        std::fs::create_dir_all(&foreign).unwrap();
        std::fs::write(foreign.join("x"), b"x").unwrap();
        guard.put(ENV_STORE, Some(foreign.to_str().unwrap()));
        assert!(matches!(claim_root(&work), Err((_, DepotError::NotADepot { .. }))));
    }

    #[test]
    fn whereabouts_home_base_rules() {
        let env = |name: &str| match name {
            "HOME" | "USERPROFILE" => Some(OsString::from("/users/me")),
            _ => None,
        };
        assert_eq!(home_base_with(&env), PathBuf::from("/users/me/.whizzler"));
        let with_home = |name: &str| (name == ENV_HOME).then(|| OsString::from("/opt/wz"));
        assert_eq!(home_base_with(&with_home), PathBuf::from("/opt/wz"));
        let nothing = |_: &str| None;
        assert_eq!(home_base_with(&nothing), std::env::temp_dir().join(".whizzler"));
        assert_eq!(home_depot_path(Path::new("/h")), PathBuf::from("/h/depot"));
    }
}
