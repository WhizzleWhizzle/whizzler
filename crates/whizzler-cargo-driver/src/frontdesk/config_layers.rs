//! The Cargo configuration a build sees, as layers: `--config` values (inline TOML or a
//! file), then `.cargo/config.toml` / `.cargo/config` from the working directory up, then
//! `CARGO_HOME`. Used for the settings the front end must honour or key: a user-chosen
//! `build.incremental`, and every `rustflags` / `rustdocflags` list (whose named files go
//! into the whole-tree restore key, §3.9.1, §11.8.2).

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use toml_edit::{DocumentMut, Item};

use crate::envplan::child::ConductorEnv;
use crate::frontdesk::plan::{option_values, profile_env_prefix};

const CONFIG_LEAVES: [&str; 2] = ["config.toml", "config"];

/// Environment variables holding compiler flags: (name, separator; `None` = whitespace).
const FLAG_VARS: [(&str, Option<char>); 6] = [
    ("RUSTFLAGS", None),
    ("CARGO_ENCODED_RUSTFLAGS", Some('\x1f')),
    ("CARGO_BUILD_RUSTFLAGS", None),
    ("RUSTDOCFLAGS", None),
    ("CARGO_ENCODED_RUSTDOCFLAGS", Some('\x1f')),
    ("CARGO_BUILD_RUSTDOCFLAGS", None),
];

/// Parsed configuration layers, nearest first. Unparseable files are left out (Cargo
/// itself refuses them).
pub struct ConfigLayers {
    docs: Vec<DocumentMut>,
}

impl ConfigLayers {
    pub fn gather(cwd: &Path, cargo_home: Option<&Path>, words: &[OsString]) -> ConfigLayers {
        let mut files: Vec<PathBuf> = cwd.ancestors().flat_map(|d| CONFIG_LEAVES.map(|l| d.join(".cargo").join(l))).collect();
        if let Some(home) = cargo_home {
            files.extend(CONFIG_LEAVES.map(|l| home.join(l)));
        }
        Self::from_config_paths(cwd, &files, words)
    }

    fn cli_config_docs(cwd: &Path, words: &[OsString]) -> Vec<DocumentMut> {
        let mut docs = Vec::new();
        for value in option_values(words, "--config", None) {
            let file = cwd.join(&value);
            let text = if file.is_file() { std::fs::read_to_string(&file).ok() } else { Some(value) };
            if let Some(doc) = text.and_then(|t| t.parse::<DocumentMut>().ok()) {
                docs.push(doc);
            }
        }
        docs
    }

    /// Builds configuration layers reusing parsed TOML documents cached in
    /// [`crate::toolfacts::cargo_layout::DiscoveredConfigs`] without re-reading disk.
    pub(crate) fn from_discovered(
        cwd: &Path,
        discovered: &crate::toolfacts::cargo_layout::DiscoveredConfigs,
        words: &[OsString],
    ) -> ConfigLayers {
        let mut docs = Self::cli_config_docs(cwd, words);
        docs.extend(discovered.parsed_docs());
        ConfigLayers { docs }
    }

    /// Builds configuration layers using pre-discovered ancestor and `$CARGO_HOME`
    /// config paths without re-walking ancestor directories.
    pub fn from_config_paths(cwd: &Path, config_paths: &[PathBuf], words: &[OsString]) -> ConfigLayers {
        let mut docs = Self::cli_config_docs(cwd, words);
        for file in config_paths {
            if let Some(doc) = std::fs::read_to_string(file).ok().and_then(|t| t.parse::<DocumentMut>().ok()) {
                docs.push(doc);
            }
        }
        ConfigLayers { docs }
    }

    /// Parsed TOML documents across all configuration layers (nearest first).
    pub fn documents(&self) -> &[DocumentMut] {
        &self.docs
    }

    /// Some layer sets `build.incremental` (either way).
    pub fn chooses_incremental(&self) -> bool {
        self.docs.iter().any(|doc| doc.get("build").and_then(|b| b.get("incremental")).is_some())
    }

    /// Resolves the effective Cargo `[env]` value for `name`, honouring Cargo's
    /// layer precedence (`--config` > nearest `.cargo/config{,.toml}` > `$CARGO_HOME`)
    /// and `force = true` semantics (non-forced entries yield to a process `env` entry
    /// of the same name, even if empty).
    pub fn effective_env_value(&self, name: &str, env: &ConductorEnv) -> Option<String> {
        let mut config_val: Option<(String, bool)> = None;
        for doc in &self.docs {
            let Some(item) = doc.get("env").and_then(|e| e.get(name)) else {
                continue;
            };
            if let Some(s) = item.as_str() {
                config_val = Some((s.to_owned(), false));
                break;
            }
            if let Some(table) = item.as_table_like()
                && let Some(s) = table.get("value").and_then(Item::as_str)
            {
                let force = table.get("force").and_then(Item::as_bool).unwrap_or(false);
                config_val = Some((s.to_owned(), force));
                break;
            }
        }
        if let Some((val, true)) = config_val {
            return Some(val);
        }
        if let Some(os_val) = env.get(name) {
            return Some(os_val.to_string_lossy().into_owned());
        }
        config_val.map(|(val, _)| val)
    }

    /// Every flag word of `build.rustflags`, `build.rustdocflags` and each
    /// `target.<triple or cfg>.rustflags`, across all layers.
    pub fn flag_words(&self) -> Vec<String> {
        let mut out = Vec::new();
        for doc in &self.docs {
            if let Some(build) = doc.get("build") {
                for key in ["rustflags", "rustdocflags"] {
                    out.extend(build.get(key).map(words_of).unwrap_or_default());
                }
            }
            if let Some(targets) = doc.get("target").and_then(Item::as_table_like) {
                for (_, table) in targets.iter() {
                    out.extend(table.get("rustflags").map(words_of).unwrap_or_default());
                }
            }
        }
        out
    }
}

/// The built profile (or one it inherits from, `test` → `dev`, `bench` → `release`) sets
/// `incremental` either way: `CARGO_PROFILE_<NAME>_INCREMENTAL`, `[profile.<name>]` in the
/// workspace manifest, or `profile.<name>.incremental` in a configuration layer.
pub fn profile_chooses_incremental(env: &ConductorEnv, tree_top: Option<&Path>, layers: &ConfigLayers, profile: &str) -> bool {
    let manifest = tree_top
        .and_then(|t| std::fs::read_to_string(t.join("Cargo.toml")).ok())
        .and_then(|m| m.parse::<DocumentMut>().ok());
    let docs: Vec<&DocumentMut> = manifest.iter().chain(layers.docs.iter()).collect();
    let mut name = profile.to_string();
    for _ in 0..8 {
        if env.get(&format!("{}INCREMENTAL", profile_env_prefix(&name))).is_some() {
            return true;
        }
        let tables: Vec<&Item> = docs.iter().filter_map(|d| d.get("profile").and_then(|p| p.get(&name))).collect();
        if tables.iter().any(|t| t.get("incremental").is_some()) {
            return true;
        }
        let inherited = tables.iter().find_map(|t| t.get("inherits").and_then(Item::as_str)).map(str::to_string);
        name = match (inherited, name.as_str()) {
            (Some(parent), _) => parent,
            (None, "test") => "dev".into(),
            (None, "bench") => "release".into(),
            _ => break,
        };
    }
    false
}

/// A flags value: a string (split on whitespace) or an array of strings.
fn words_of(item: &Item) -> Vec<String> {
    if let Some(text) = item.as_str() {
        return text.split_whitespace().map(str::to_string).collect();
    }
    item.as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

/// Every compiler-flag word Cargo may pass: the flag variables of `env`
/// (`CARGO_TARGET_<triple>_RUSTFLAGS` included) and the config layers.
pub fn build_flag_words(env: &ConductorEnv, layers: &ConfigLayers) -> Vec<String> {
    let mut out = Vec::new();
    for (name, value) in env.pairs() {
        let (Some(name), Some(value)) = (name.to_str(), value.to_str()) else { continue };
        let split = FLAG_VARS.iter().find(|(n, _)| *n == name).map(|(_, sep)| *sep).or_else(|| {
            (name.starts_with("CARGO_TARGET_") && name.ends_with("_RUSTFLAGS")).then_some(None)
        });
        match split {
            Some(Some(sep)) => out.extend(value.split(sep).filter(|w| !w.is_empty()).map(str::to_string)),
            Some(None) => out.extend(value.split_whitespace().map(str::to_string)),
            None => {}
        }
    }
    out.extend(layers.flag_words());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_read_incremental_and_every_flag_source() {
        let base = crate::chores::burrow::scratch_den("layers");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("p/.cargo/config.toml", b"[build]\nrustflags = [\"-Cx=a.bin\"]\n[target.'cfg(unix)']\nrustflags = \"-Cy=b.bin\"\n"),
                ("home/config.toml", b"build.incremental = false\n"),
                ("p/extra.toml", b"build.rustdocflags = [\"-Cz=c.bin\"]\n"),
            ],
        );
        let project = base.join("p");
        let words =
            Vec::from(["build", "--config", "extra.toml", "--config", "target.x86_64-unknown-linux-gnu.rustflags=['-Cw=d.bin']"].map(OsString::from));
        let layers = ConfigLayers::gather(&project, Some(&base.join("home")), &words);
        assert!(layers.chooses_incremental());
        let mut found = layers.flag_words();
        found.sort();
        assert_eq!(found, ["-Cw=d.bin", "-Cx=a.bin", "-Cy=b.bin", "-Cz=c.bin"]);
        assert!(!ConfigLayers::gather(&project, None, &[]).chooses_incremental());

        let env = ConductorEnv::seeded_with(
            [("RUSTFLAGS", "-Ca=1  -Cb=2"), ("CARGO_ENCODED_RUSTFLAGS", "-Cc=3\x1f-Cd=4"), ("CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS", "@f.txt"), ("PATH", "/bin")]
                .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        );
        let all = build_flag_words(&env, &ConfigLayers { docs: Vec::new() });
        assert_eq!(all, ["-Ca=1", "-Cb=2", "-Cc=3", "-Cd=4", "@f.txt"]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn profile_incremental_counts_as_chosen_for_the_built_profile() {
        let base = crate::chores::burrow::scratch_den("profinc");
        std::fs::create_dir(base.join(".cargo")).unwrap();
        crate::chores::burrow::plant_files(
            &base,
            &[("Cargo.toml", b"[package]\nname = \"p\"\n[profile.dev]\nincremental = true\n[profile.fast]\ninherits = \"dev\"\n")],
        );
        let none = ConductorEnv::default();
        let bare = ConfigLayers { docs: Vec::new() };
        assert!(profile_chooses_incremental(&none, Some(&base), &bare, "dev"));
        assert!(profile_chooses_incremental(&none, Some(&base), &bare, "test"), "test inherits dev");
        assert!(profile_chooses_incremental(&none, Some(&base), &bare, "fast"), "custom profiles follow inherits");
        assert!(!profile_chooses_incremental(&none, Some(&base), &bare, "release"), "only the profile being built");
        let mut env = ConductorEnv::default();
        env.set("CARGO_PROFILE_RELEASE_INCREMENTAL", "true");
        assert!(profile_chooses_incremental(&env, None, &bare, "release"));
        assert!(!profile_chooses_incremental(&env, None, &bare, "dev"));
        std::fs::write(base.join(".cargo/config.toml"), "[profile.release]\nincremental = false\n").unwrap();
        let layers = ConfigLayers::gather(&base, None, &[]);
        assert!(profile_chooses_incremental(&none, None, &layers, "release"));
        let inline = ConfigLayers::gather(&base.join("nowhere"), None, &[OsString::from("--config"), OsString::from("profile.bench.incremental=true")]);
        assert!(profile_chooses_incremental(&none, None, &inline, "bench"));
        assert!(!profile_chooses_incremental(&none, None, &inline, "dev"));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn single_pass_discovered_configs_match_precedence_and_layers() {
        let base = crate::chores::burrow::scratch_den("discovered-cfg");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("ws/sub/.cargo/config.toml", b"[build]\nrustflags = [\"-Cdebuginfo=1\"]\n"),
                ("ws/sub/.cargo/config", b"[build]\nrustflags = [\"-Cdebuginfo=0\"]\n"),
                ("ws/.cargo/config", b"[build]\nincremental = false\n"),
                ("home/config.toml", b"[build]\nrustdocflags = [\"-Copt-level=2\"]\n"),
                ("home/config", b"[build]\nrustdocflags = [\"-Copt-level=0\"]\n"),
            ],
        );
        let sub = std::fs::canonicalize(base.join("ws/sub")).unwrap();
        let home = std::fs::canonicalize(base.join("home")).unwrap();
        let discovered = crate::toolfacts::cargo_layout::DiscoveredConfigs::gather(&sub, Some(&home));
        assert_eq!(
            discovered.all_files,
            vec![
                sub.join(".cargo/config.toml"),
                sub.join(".cargo/config"),
                sub.parent().unwrap().join(".cargo/config"),
                home.join("config.toml"),
                home.join("config"),
            ],
            "nearest ancestor config.toml > config > parent > CARGO_HOME/config.toml > config"
        );
        let from_disc = ConfigLayers::from_discovered(&sub, &discovered, &[]);
        let from_walk = ConfigLayers::gather(&sub, Some(&home), &[]);
        assert_eq!(from_disc.chooses_incremental(), from_walk.chooses_incremental());
        assert_eq!(from_disc.flag_words(), from_walk.flag_words());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn effective_env_value_honors_layer_precedence_and_force_semantics() {
        let base = crate::chores::burrow::scratch_den("env-layers");
        crate::chores::burrow::plant_files(
            &base,
            &[
                ("home/config.toml", b"[env]\nHOST_CC = \"kache cc\"\nCC_KNOWN_WRAPPER_CUSTOM = \"kache\"\nFORCED_CC = { value = \"sccache cc\", force = true }\n"),
                ("p/.cargo/config.toml", b"[env]\nHOST_CC = \"cc\"\n"),
            ],
        );
        let project = base.join("p");
        let home = base.join("home");
        let empty = ConductorEnv::default();
        let layers = ConfigLayers::gather(&project, Some(&home), &[]);
        // Nearest project config overrides CARGO_HOME.
        assert_eq!(layers.effective_env_value("HOST_CC", &empty).as_deref(), Some("cc"));
        assert_eq!(layers.effective_env_value("CC_KNOWN_WRAPPER_CUSTOM", &empty).as_deref(), Some("kache"));
        assert_eq!(layers.effective_env_value("FORCED_CC", &empty).as_deref(), Some("sccache cc"));

        // Non-forced config yields to process env (even when empty), while `force = true` wins.
        let mut proc_env = ConductorEnv::default();
        proc_env.set("CC_KNOWN_WRAPPER_CUSTOM", "");
        proc_env.set("FORCED_CC", "clang");
        assert_eq!(layers.effective_env_value("CC_KNOWN_WRAPPER_CUSTOM", &proc_env).as_deref(), Some(""));
        assert_eq!(layers.effective_env_value("FORCED_CC", &proc_env).as_deref(), Some("sccache cc"));

        // `--config` CLI override takes top precedence.
        let cli_layers = ConfigLayers::gather(
            &project,
            Some(&home),
            &[OsString::from("--config"), OsString::from("env.CC_KNOWN_WRAPPER_CUSTOM=\"\"")],
        );
        assert_eq!(cli_layers.effective_env_value("CC_KNOWN_WRAPPER_CUSTOM", &empty).as_deref(), Some(""));
        let _ = std::fs::remove_dir_all(&base);
    }
}
