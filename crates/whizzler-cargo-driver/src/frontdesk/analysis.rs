//! Keep host units built for checks separate from native build/test units.
//! Cargo can give a build script or proc macro the same output path in both
//! modes, even though the wrapper's compiler configuration is different.
//! The analysis directory keeps Cargo's normal incremental setting on its first
//! build so the next check can reuse compiler queries.

use std::path::Path;

use crate::seams::BuildPlan;
use crate::toolfacts::cargo_layout::{CachedConfig, DiscoveredConfigs, canonical_clean};

const BUILD_DIR: &str = "CARGO_BUILD_BUILD_DIR";
const BUILD_OVERRIDES: [&str; 3] = [BUILD_DIR, "CARGO_BUILD_TARGET", "CARGO_BUILD_PROFILE"];

/// Cargo stabilized build.build-dir in 1.91. Only infer the version for the
/// toolchain's bundled Cargo, without spawning another process per invocation.
pub(super) fn supports_build_dir(release: &str) -> bool {
    release
        .strip_prefix("1.")
        .and_then(|version| version.split_once('.'))
        .and_then(|(minor, _)| minor.parse::<u32>().ok())
        .is_some_and(|minor| minor >= 91)
}

/// Only split the default host dev layout. Cargo retains control over custom
/// layouts and config includes. Reuse the layout probe's parsed documents.
pub(super) fn isolate(
    plan: &mut BuildPlan,
    configs: &mut Option<DiscoveredConfigs>,
    cargo_home: Option<&Path>,
) -> bool {
    if !matches!(plan.subcommand.as_str(), "check" | "clippy")
        || plan.profile != "dev"
        || plan.plugin.is_none()
        || !plan.targets.is_empty()
        || BUILD_OVERRIDES
            .iter()
            .any(|name| plan.env.get(name).is_some())
        || plan.cargo_words.iter().take_while(|w| *w != "--").any(|w| {
            w.to_str()
                .is_none_or(|arg| arg == "--config" || arg.starts_with("--config="))
        })
    {
        return false;
    }

    let configs = configs.get_or_insert_with(|| {
        DiscoveredConfigs::gather(&canonical_clean(&plan.ctx_cwd), cargo_home)
    });
    if configs.canon_cwd != plan.ctx_cwd || !default_layout(configs) {
        return false;
    }
    let dir = plan.yard.join(".whizzler-check");
    let Some(path) = dir
        .to_str()
        .filter(|s| !s.chars().any(char::is_control) && !s.contains(['{', '}']))
    else {
        return false;
    };
    // CLI config is local to this Cargo invocation. Exporting the setting would
    // also send nested Cargo builds into the parent's locked build directory.
    let config = format!("build.build-dir={}", serde_json::Value::from(path));
    plan.cargo_words
        .splice(1..1, ["--config".into(), config.into()]);
    plan.shelf = dir.join("debug");
    true
}

fn default_layout(configs: &DiscoveredConfigs) -> bool {
    (0..configs.all_files.len()).all(|i| {
        configs.with_cached_config(i, |config| match config {
            CachedConfig::Missing => true,
            CachedConfig::Parsed { doc, .. } => {
                doc.get("include").is_none()
                    && !doc.get("build").is_some_and(|b| {
                        ["build-dir", "target", "profile"]
                            .iter()
                            .any(|key| b.get(key).is_some())
                    })
                    && !doc
                        .get("env")
                        .is_some_and(|e| e.as_table().is_none_or(|t| !t.is_empty()))
            }
            _ => false,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envplan::child::ConductorEnv;
    use std::path::PathBuf;

    #[test]
    fn only_injects_stable_config_for_known_toolchains() {
        assert!(!supports_build_dir("1.90.0"));
        assert!(!supports_build_dir("unknown"));
        assert!(supports_build_dir("1.91.0"));
        assert!(supports_build_dir("1.102.0-nightly"));
    }

    fn plan(cwd: &Path, verb: &str) -> BuildPlan {
        let yard = cwd.join("target with spaces");
        BuildPlan {
            ctx_cwd: cwd.into(),
            cargo: "cargo".into(),
            rustc: "rustc".into(),
            toolchain: String::new(),
            compiler_banner: String::new(),
            host: String::new(),
            targets: vec![],
            profile: "dev".into(),
            shelf: yard.join("debug"),
            yard,
            yard_is_scratch: false,
            setup_print: String::new(),
            engine_id: String::new(),
            plugin: Some(PathBuf::from("backend")),
            nightly_ok: true,
            cargo_words: vec![
                verb.into(),
                "--lib".into(),
                "--".into(),
                "-Dwarnings".into(),
            ],
            subcommand: verb.into(),
            env: ConductorEnv::default(),
            depot: None,
        }
    }

    #[test]
    fn splits_only_default_dev_analysis_and_keeps_clippy_arguments() {
        let cwd = std::env::temp_dir().canonicalize().unwrap();
        // Supply an empty discovery result even if the user has a config above TMPDIR.
        let mut configs = DiscoveredConfigs::gather(&cwd, None);
        configs.all_files.clear();
        let mut configs = Some(configs);
        for (verb, split) in [
            ("check", true),
            ("clippy", true),
            ("build", false),
            ("test", false),
            ("doc", false),
        ] {
            let mut p = plan(&cwd, verb);
            let yard = p.yard.clone();
            let args = p.cargo_words.clone();
            assert_eq!(isolate(&mut p, &mut configs, None), split);
            assert_eq!(p.yard, yard);
            assert!(p.env.get(BUILD_DIR).is_none());
            if split {
                let doc = p.cargo_words[2]
                    .to_str()
                    .unwrap()
                    .parse::<toml_edit::DocumentMut>()
                    .unwrap();
                let build = PathBuf::from(doc["build"]["build-dir"].as_str().unwrap());
                assert_eq!(build, yard.join(".whizzler-check"));
                assert_eq!(p.shelf, build.join("debug"));
                assert_eq!(p.cargo_words[3..], args[1..]);
            } else {
                assert_eq!(p.shelf, yard.join("debug"));
                assert_eq!(p.cargo_words, args);
            }
        }
    }

    #[test]
    fn user_paths_and_nondefault_profiles_are_left_to_cargo() {
        let cwd = std::env::temp_dir().canonicalize().unwrap();
        for change in 0..9 {
            let mut p = plan(&cwd, "check");
            match change {
                0 => p.env.set(BUILD_DIR, "override"),
                1 => p.env.set(BUILD_DIR, ""),
                2 => p.env.set("CARGO_BUILD_TARGET", "custom"),
                3 => p.cargo_words.insert(1, "--config=custom.toml".into()),
                4 => p.targets.push("cross".into()),
                5 => p.profile = "release".into(),
                6 => p.plugin = None,
                7 => p.env.set("CARGO_BUILD_PROFILE", "release"),
                _ => p.yard.push("{workspace-path-hash}"),
            }
            let args = p.cargo_words.clone();
            assert!(!isolate(&mut p, &mut None, None));
            assert_eq!(p.cargo_words, args);
        }
    }

    #[test]
    fn project_and_home_build_dir_overrides_and_includes_win() {
        let root =
            std::env::temp_dir().join(format!("wz-analysis-{}", crate::session::mint_token_hex()));
        let config = root.join(".cargo");
        std::fs::create_dir_all(&config).unwrap();
        let cwd = root.canonicalize().unwrap();
        for text in [
            "[build]\nbuild-dir='custom'",
            "include=['extra.toml']",
            "[env]\nCARGO_BUILD_BUILD_DIR='override'",
            "[env]\nAPP_TAG='v1'",
            "[build]\ntarget='foreign'",
            "[build]\nprofile='release'",
            "bad toml",
        ] {
            std::fs::write(config.join("config.toml"), text).unwrap();
            assert!(
                !isolate(&mut plan(&cwd, "check"), &mut None, None),
                "{text}"
            );
            let parent = cwd.parent().unwrap();
            assert!(
                !isolate(&mut plan(parent, "clippy"), &mut None, Some(&config)),
                "{text}"
            );
        }
        std::fs::remove_dir_all(&root).unwrap();
    }
}
