//! Compare the check of the new, uninstrumented sources with what Cargo
//! actually compiled for the host. A build script can change the meaning
//! of an untouched body, including through a generated file or cfg flag.
use super::super::source::FeatureChange;
use crate::{
    hotedit::recipe::SourceStamp,
    pool::berth::inode_stamp,
    rustcwrap::{depinfo::read_depinfo, invocation::RustcLine},
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};

#[derive(PartialOrd, Ord, PartialEq, Eq)]
struct Target {
    manifest: PathBuf,
    name: String,
    kind: Vec<String>,
}

#[derive(Default)]
struct CargoInputs {
    scripts: BTreeMap<PathBuf, Vec<String>>,
    features: BTreeMap<Target, Vec<String>>,
    generated: BTreeMap<PathBuf, PathBuf>,
}

impl CargoInputs {
    fn read(tree: &Path, messages: &[u8]) -> io::Result<Self> {
        let mut inputs = Self::default();
        let mut manifests = BTreeMap::new();
        let mut scripts = Vec::new();
        for line in messages.split(|&b| b == b'\n') {
            let Ok(v) = serde_json::from_slice::<Value>(line) else {
                continue;
            };
            let Some(id) = v["package_id"].as_str() else {
                continue;
            };
            if v["reason"] == "build-script-executed" {
                scripts.push(v);
            } else if v["reason"] == "compiler-artifact"
                && let Some(manifest) = v["manifest_path"].as_str()
                && let Ok(path) = Path::new(manifest).strip_prefix(tree)
            {
                manifests.insert(id.to_owned(), path.to_owned());
                let name = v["target"]["name"]
                    .as_str()
                    .ok_or_else(|| io::Error::other("missing Cargo target name"))?;
                let target = Target {
                    manifest: path.to_owned(),
                    name: name.to_owned(),
                    kind: serde_json::from_value(v["target"]["kind"].clone())?,
                };
                inputs
                    .features
                    .entry(target)
                    .or_default()
                    .push(v["features"].to_string());
            }
        }
        for mut script in scripts {
            let Some(path) = script["package_id"]
                .as_str()
                .and_then(|id| manifests.get(id))
            else {
                continue;
            };
            let out = script["out_dir"].take();
            let out = out
                .as_str()
                .ok_or_else(|| io::Error::other("missing Cargo build output directory"))?;
            inputs.generated.insert(PathBuf::from(out), path.clone());
            // Cargo runs scripts in different private directories. Paths in
            // emitted link flags and environment values may be absolute.
            let settings =
                ["cfgs", "env", "linked_libs", "linked_paths"].map(|field| script[field].take());
            let settings = serde_json::to_string(&settings)?
                .replace(out, "$OUT_DIR")
                .replace(tree.to_string_lossy().as_ref(), "$WORKSPACE");
            inputs
                .scripts
                .entry(path.clone())
                .or_default()
                .push(settings);
        }
        for entries in inputs
            .features
            .values_mut()
            .chain(inputs.scripts.values_mut())
        {
            // Check can emit both metadata and a linkable build dependency
            // where build needed just one rlib with the same configuration.
            entries.sort();
            entries.dedup();
        }
        Ok(inputs)
    }

    // The binary and any library in its own package must change together.
    // The target set and every dependency's selection stay frozen.
    fn feature_change(
        &self,
        current: &Self,
        manifest: &Path,
        bin: &str,
    ) -> io::Result<FeatureChange> {
        let binary = Target {
            manifest: manifest.to_owned(),
            name: bin.to_owned(),
            kind: vec!["bin".to_owned()],
        };
        let missing = || io::Error::other("missing unique binary feature selection");
        let before = self.features.get(&binary).ok_or_else(missing)?;
        let after = current.features.get(&binary).ok_or_else(missing)?;
        let ([launch], [selected]) = (before.as_slice(), after.as_slice()) else {
            return Err(missing());
        };
        if self.features.len() != current.features.len() {
            return Err(io::Error::other("Cargo targets changed"));
        }
        for (target, original) in &self.features {
            let expected = if target.manifest == manifest {
                if original != before {
                    return Err(io::Error::other("ambiguous app feature selection"));
                }
                after
            } else {
                original
            };
            if current.features.get(target) != Some(expected) {
                return Err(io::Error::other(
                    "Cargo target or dependency features changed",
                ));
            }
        }
        Ok(FeatureChange {
            launch: serde_json::from_str(launch)?,
            selected: serde_json::from_str(selected)?,
        })
    }
}

pub(in super::super) struct Inputs {
    host: CargoInputs,
    // Other private artifacts and files outside the workspace read by
    // local units. Workspace files themselves are checked by the watcher.
    fixed: BTreeMap<PathBuf, String>,
    generated: BTreeMap<(PathBuf, PathBuf), SourceStamp>,
}

impl Inputs {
    pub(super) fn new(root: &Path, messages: &[u8]) -> io::Result<Self> {
        let mut inputs = Self {
            host: CargoInputs::read(&root.join("host"), messages)?,
            fixed: BTreeMap::new(),
            generated: BTreeMap::new(),
        };
        inputs.freeze(root.join("guest/libwz_native_guest.rlib"))?;
        Ok(inputs)
    }

    pub(in super::super) fn freeze(&mut self, file: PathBuf) -> io::Result<()> {
        let stamp = inode_stamp(&file);
        if stamp == "missing" {
            return Err(io::Error::other(format!(
                "missing native input {}",
                file.display()
            )));
        }
        self.fixed.insert(file, stamp);
        Ok(())
    }

    pub(super) fn record(&mut self, tree: &Path, cwd: &Path, line: &RustcLine) -> io::Result<()> {
        let info = line
            .depinfo_path()
            .ok_or_else(|| io::Error::other("missing Cargo dep-info"))?;
        let facts = read_depinfo(&fs::read_to_string(cwd.join(info))?);
        for path in facts.inputs {
            let input = cwd.join(path);
            let path = input.canonicalize().map_err(|e| {
                io::Error::other(format!(
                    "could not verify Cargo input {} ({e})",
                    input.display()
                ))
            })?;
            if path.starts_with(tree) || self.fixed.contains_key(&path) {
                continue;
            }
            if let Some((module, file)) = self.host.generated.iter().find_map(|(dir, module)| {
                path.strip_prefix(dir)
                    .ok()
                    .map(|p| (module.clone(), p.to_owned()))
            }) {
                let stamp = SourceStamp::of(&path)
                    .ok_or_else(|| io::Error::other("could not read generated Cargo input"))?;
                self.generated.insert((module, file), stamp);
            }
            self.freeze(path)?;
        }
        Ok(())
    }

    pub(in super::super) fn validate(
        &self,
        root: &Path,
        cargo_image: bool,
        messages: &[u8],
        feature_target: Option<(&Path, &str)>,
    ) -> io::Result<Option<FeatureChange>> {
        let current = CargoInputs::read(&root.join("check"), messages)?;
        let selected = if let Some((manifest, bin)) = feature_target {
            Some(self.host.feature_change(&current, manifest, bin)?)
        } else if self.host.features == current.features {
            None
        } else {
            return Err(io::Error::other(
                "Cargo target or dependency features changed",
            ));
        };
        if cargo_image {
            // This path compiles the entire replacement under Cargo with
            // the candidate's settings and generated files. The original
            // host artifacts must still be intact.
            self.validate_fixed()?;
            return Ok(selected);
        }
        if self.host.scripts != current.scripts {
            return Err(io::Error::other("Cargo build script settings changed"));
        }
        for ((module, file), stamp) in &self.generated {
            if !current.generated.iter().any(|(dir, manifest)| {
                manifest == module && stamp.content_matches_file(&dir.join(file))
            }) {
                return Err(io::Error::other(format!(
                    "generated Cargo input {} changed",
                    file.display()
                )));
            }
        }
        self.validate_fixed()?;
        Ok(selected)
    }

    pub(in super::super) fn validate_fixed(&self) -> io::Result<()> {
        for (path, stamp) in &self.fixed {
            if inode_stamp(path) != *stamp {
                return Err(io::Error::other(format!(
                    "native dependency {} changed",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}
