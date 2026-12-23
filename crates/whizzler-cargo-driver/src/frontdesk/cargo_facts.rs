//! The `CargoFacts` the depot's whole-tree restore asks for (§11.8.1).
//!
//! `config_moves_yard` reads Cargo configuration files the way Cargo finds them;
//! anything it cannot read or parse counts as "moves the target dir", so the
//! restore stays off (the safer answer).

use std::path::{Path, PathBuf};

use super::aliases::cargo_home_of;
use crate::envplan::child::ConductorEnv;

/// Answers from Cargo configuration files and the workspace root the front end found.
pub struct ProjectFacts {
    cargo_home: Option<PathBuf>,
    tree_top: Option<PathBuf>,
}

impl ProjectFacts {
    /// `env` is the environment Cargo receives (for `CARGO_HOME`); `tree_top` the workspace root.
    pub fn new(env: &ConductorEnv, tree_top: Option<PathBuf>) -> ProjectFacts {
        ProjectFacts {
            cargo_home: cargo_home_of(env),
            tree_top: tree_top.map(|top| std::fs::canonicalize(&top).unwrap_or(top)),
        }
    }
}

/// What one config file says about `build.target-dir`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum YardSetting {
    Absent,
    Set,
    /// Unreadable or unparseable: treated as set.
    Unknown,
}

fn yard_setting_in(file: &Path) -> YardSetting {
    match std::fs::symlink_metadata(file) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return YardSetting::Absent,
        Err(_) => return YardSetting::Unknown,
        Ok(_) => {}
    }
    let Ok(text) = std::fs::read_to_string(file) else { return YardSetting::Unknown };
    yard_setting_of_text(&text)
}

fn yard_setting_of_text(text: &str) -> YardSetting {
    let Ok(doc) = text.parse::<toml_edit::DocumentMut>() else { return YardSetting::Unknown };
    match doc.get("build").and_then(|build| build.get("target-dir")) {
        Some(_) => YardSetting::Set,
        None => YardSetting::Absent,
    }
}

impl whizzler_depot::CargoFacts for ProjectFacts {
    fn config_moves_yard(&self, dir: &Path) -> bool {
        let mut files = Vec::new();
        for ancestor in dir.ancestors() {
            files.push(ancestor.join(".cargo").join("config.toml"));
            files.push(ancestor.join(".cargo").join("config"));
        }
        if let Some(home) = &self.cargo_home {
            files.push(home.join("config.toml"));
            files.push(home.join("config"));
        }
        files.iter().any(|file| yard_setting_in(file) != YardSetting::Absent)
    }

    fn tree_top(&self, dir: &Path) -> Option<PathBuf> {
        let dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        if let Some(top) = &self.tree_top
            && dir.starts_with(top)
        {
            return Some(top.clone());
        }
        let mut nearest = None;
        let mut outer_workspace = None;
        for ancestor in dir.ancestors() {
            let manifest = ancestor.join("Cargo.toml");
            let Ok(text) = std::fs::read_to_string(&manifest) else { continue };
            if nearest.is_none() {
                nearest = Some(ancestor.to_path_buf());
            }
            let declares_workspace =
                text.parse::<toml_edit::DocumentMut>().is_ok_and(|doc| doc.get("workspace").is_some());
            if declares_workspace {
                outer_workspace = Some(ancestor.to_path_buf());
            }
        }
        outer_workspace.or(nearest).map(|top| std::fs::canonicalize(&top).unwrap_or(top))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use whizzler_depot::CargoFacts;

    fn scratch(tag: &str) -> PathBuf {
        crate::chores::burrow::scratch_den(&format!("facts-{tag}")).canonicalize().unwrap()
    }

    fn env_home(home: &Path) -> ConductorEnv {
        ConductorEnv::seeded_with([("CARGO_HOME".into(), home.into())])
    }

    #[test]
    fn config_moves_yard_reads_tables_dotted_keys_and_cargo_home() {
        let root = scratch("yard");
        let (project, home) = (root.join("p/sub"), root.join("home"));
        for made in [&project, &home] {
            std::fs::create_dir_all(made).unwrap();
        }
        let facts = ProjectFacts::new(&env_home(&home), None);
        assert!(!facts.config_moves_yard(&project));
        std::fs::create_dir_all(root.join("p/.cargo")).unwrap();
        std::fs::write(root.join("p/.cargo/config.toml"), "[build]\njobs = 2\n").unwrap();
        assert!(!facts.config_moves_yard(&project), "other build keys do not move it");
        std::fs::write(root.join("p/.cargo/config.toml"), "build.target-dir = \"out\"\n").unwrap();
        assert!(facts.config_moves_yard(&project), "dotted key");
        std::fs::write(root.join("p/.cargo/config.toml"), "[build]\ntarget-dir = \"out\"\n").unwrap();
        assert!(facts.config_moves_yard(&project), "table");
        std::fs::write(root.join("p/.cargo/config.toml"), "not = [valid\n").unwrap();
        assert!(facts.config_moves_yard(&project), "unparseable counts as moved");
        std::fs::remove_file(root.join("p/.cargo/config.toml")).unwrap();
        std::fs::write(home.join("config.toml"), "[build]\ntarget-dir = \"/x\"\n").unwrap();
        assert!(facts.config_moves_yard(&project), "CARGO_HOME config");
    }

    #[test]
    fn tree_top_prefers_the_given_root_then_the_outer_workspace() {
        let root = scratch("top");
        let ws = root.join("ws");
        let member = ws.join("crates/m");
        std::fs::create_dir_all(member.join("src")).unwrap();
        std::fs::write(ws.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/m\"]\n").unwrap();
        std::fs::write(member.join("Cargo.toml"), "[package]\nname = \"m\"\n").unwrap();
        let facts = ProjectFacts::new(&env_home(&root), None);
        assert_eq!(facts.tree_top(&member.join("src")), Some(ws.clone()));
        let lone = root.join("lone");
        std::fs::create_dir_all(&lone).unwrap();
        std::fs::write(lone.join("Cargo.toml"), "[package]\nname = \"l\"\n").unwrap();
        assert_eq!(facts.tree_top(&lone), Some(lone.clone()));
        let given = ProjectFacts::new(&env_home(&root), Some(member.clone()));
        assert_eq!(given.tree_top(&member.join("src")), Some(member.clone()), "inside the given root");
        assert_eq!(given.tree_top(&lone), Some(lone), "outside it, found by walking");
        assert_eq!(facts.tree_top(&root), None);
    }
}
