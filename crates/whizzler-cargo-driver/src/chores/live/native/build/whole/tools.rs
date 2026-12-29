//! Cargo owns build.rs, OUT_DIR, build dependencies and macro expansion.
//! Never replay these with a stripped-down set of launch flags.
use super::super::{Build, Patch, Timing, cargo, string};
use super::{Commands, ToolchainPick, Unit, array};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub(super) struct Tools {
    scripts: BTreeSet<PathBuf>,
    helpers: BTreeSet<PathBuf>,
}

impl Tools {
    // Walk the selected packages, excluding dev-only edges and unrelated
    // workspace members. Registry crates used to compile a proc macro
    // belong to Cargo's host graph, not the live action graph.
    pub(super) fn select(meta: &Value, units: &[Unit], tree: &Path) -> io::Result<Option<Self>> {
        let mut packages = BTreeMap::new();
        let mut pending = Vec::new();
        let mut selected = BTreeSet::new();
        for p in array(&meta["packages"])? {
            let id = string(&p["id"])?;
            packages.insert(id, p);
            if let Ok(path) = Path::new(string(&p["manifest_path"])?).strip_prefix(tree)
                && units.iter().any(|u| u.manifest == path)
            {
                pending.push(id);
            }
        }
        let mut edges = BTreeMap::new();
        for node in array(&meta["resolve"]["nodes"])? {
            edges.insert(string(&node["id"])?, array(&node["deps"])?);
        }
        let mut scripts = BTreeSet::new();
        let mut helpers = BTreeSet::new();
        let mut required = false;
        while let Some(id) = pending.pop() {
            if !selected.insert(id) {
                continue;
            }
            let p = packages
                .get(id)
                .ok_or_else(|| io::Error::other("missing Cargo package"))?;
            if p["source"].is_null() {
                let manifest = super::super::local(&p["manifest_path"], tree)?;
                if !units.iter().any(|u| u.manifest == manifest) {
                    helpers.insert(manifest.parent().unwrap().to_owned());
                }
                for target in array(&p["targets"])? {
                    for kind in array(&target["kind"])? {
                        if kind == "custom-build" {
                            scripts.insert(super::super::local(&target["src_path"], tree)?);
                            required = true;
                        } else if kind == "proc-macro" {
                            required = true;
                        }
                    }
                }
            } else {
                required = true;
            }
            if let Some(deps) = edges.get(id) {
                for dep in *deps {
                    if array(&dep["dep_kinds"])?.iter().any(|k| k["kind"] != "dev") {
                        pending.push(string(&dep["pkg"])?);
                    }
                }
            }
        }
        Ok(required.then_some(Self { scripts, helpers }))
    }

    pub(super) fn editable(&self, path: &Path) -> bool {
        if path.components().any(|p| p.as_os_str() == ".cargo")
            || matches!(
                path.file_name().and_then(|s| s.to_str()),
                Some(
                    "Cargo.toml"
                        | "Cargo.lock"
                        | "rust-toolchain"
                        | "rust-toolchain.toml"
                        | "whizzler-live.toml"
                )
            )
        {
            return false;
        }
        self.scripts.contains(path)
            || self.helpers.iter().any(|p| path.starts_with(p))
            || self
                .scripts
                .iter()
                .any(|p| path.starts_with(p.parent().unwrap()))
    }

    pub(super) fn prepare(tc: &ToolchainPick, commands: &Commands<'_>) -> io::Result<()> {
        let root = commands.root;
        fs::write(root.join("cargo_image.rs"), include_str!("cargo_image.rs"))?;
        if !commands
            .run(Command::new(&tc.rustc).current_dir(root).args([
                "--edition=2024",
                "cargo_image.rs",
                "-o",
                "cargo-image",
            ]))?
            .status
            .success()
        {
            return Err(io::Error::other("could not build Cargo image wrapper"));
        }
        Ok(())
    }
}

impl Build {
    pub(in super::super) fn cargo_image(
        &self,
        patch: &Patch,
        revision: usize,
        timing: &mut Timing,
        checked: &[u8],
    ) -> io::Result<Vec<PathBuf>> {
        timing.enter("cargo_image");
        let tree = self.root.join("check");
        let path = tree.join(&self.units[0].root);
        // A sibling preserves module and include paths. The extension keeps
        // Cargo from discovering a second binary in src/bin.
        let shadow = path.with_file_name(format!("wz_{}.guest", self.key));
        let mut bytes = patch.files.read(&self.units[0].root)?;
        bytes.extend_from_slice(b"\nextern crate wz_native_guest as __wz;\n");
        let product = self
            .root
            .join("image")
            .with_extension(std::env::consts::DLL_EXTENSION);
        if product.try_exists()? {
            fs::remove_file(&product)?;
        }
        let marker = format!("--cfg=wz_image_{}_{revision}", self.key);
        let mut cmd = cargo(&self.tc, &tree, self.offline, "rustc", &self.features);
        let boundary = self.whole.as_ref().and_then(|w| w.boundary.as_ref());
        if let Some(b) = boundary {
            b.configure_image(&mut cmd)?;
        }
        cmd.args([
            "--locked",
            "--quiet",
            "-p",
            &self.pkg,
            "--bin",
            &self.bin,
            "--message-format=json-render-diagnostics",
            "--",
        ])
        .arg(&marker)
        .env("RUSTC_WORKSPACE_WRAPPER", self.root.join("cargo-image"))
        .env("WZ_IMAGE_MARKER", &marker)
        .env("WZ_IMAGE_CFG", format!("wz_image_{}", self.key))
        .env("WZ_IMAGE_SOURCE", &shadow)
        .env("WZ_IMAGE_ROOT", path.canonicalize()?)
        .stderr(Stdio::inherit());
        // A build script may enumerate the source directory. Let only
        // the final compiler invocation materialize our sibling source.
        let staged = self.root.join("image-source");
        let mut file = fs::File::create_new(&staged)?;
        let output = (|| {
            io::Write::write_all(&mut file, &bytes)?;
            drop(file);
            cmd.output()
        })();
        fs::remove_file(staged)?;
        let output = output?;
        if !output.status.success() || !product.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the edited app did not compile with Cargo's generated inputs",
            ));
        }
        if let Some(b) = boundary {
            b.verify_image(checked, &output.stdout, &self.key)?;
        }
        Ok(vec![product])
    }
}
