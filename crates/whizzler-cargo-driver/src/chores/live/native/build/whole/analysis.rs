//! Collect resolved calls in Cargo's normal validation build. Keep all
//! mutable state, task scheduling and I/O outside value-only action slots.
use super::super::super::bridge::Bridge;
use super::{Commands, ToolchainPick, Unit};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    process::Command,
};
use syn::{Item, spanned::Spanned};

const ANALYZER: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../v2/crates/wz-mir/src/live_analysis.rs"
));

#[derive(Default, PartialEq)]
pub(super) struct Facts {
    pub(super) signatures: BTreeMap<String, String>,
    pub(super) calls: BTreeMap<String, Vec<String>>,
    pub(super) blocked: BTreeMap<String, String>,
    references: BTreeMap<String, BTreeSet<String>>,
    bodies: BTreeMap<String, blake3::Hash>,
    units: BTreeSet<String>,
}
fn library_path() -> &'static str {
    if cfg!(target_os = "macos") {
        "DYLD_LIBRARY_PATH"
    } else {
        "LD_LIBRARY_PATH"
    }
}

fn reject(why: &str) -> io::Error {
    io::Error::other(format!("native action: {why}"))
}

impl Facts {
    fn read(dir: &Path, messages: &[u8], units: &BTreeSet<String>) -> io::Result<Self> {
        Self::read_artifacts(dir, messages, units, None)
    }

    fn read_artifacts(
        dir: &Path,
        messages: &[u8],
        units: &BTreeSet<String>,
        image_key: Option<&str>,
    ) -> io::Result<Self> {
        let mut facts = Self {
            units: units.clone(),
            ..Self::default()
        };
        let mut found = BTreeSet::new();
        for line in messages.split(|b| *b == b'\n') {
            let Ok(v) = serde_json::from_slice::<Value>(line) else {
                continue;
            };
            if v["reason"] != "compiler-artifact" {
                continue;
            }
            let name = v["target"]["name"].as_str().unwrap_or("").replace('-', "_");
            if !units.contains(&name) || (units.len() == 1 && v["target"]["kind"][0] != "bin") {
                continue;
            }
            let binary = v["target"]["kind"][0] == "bin";
            let file = if binary && image_key.is_some() {
                // The wrapper links the selected binary as one private cdylib.
                PathBuf::from("image.facts")
            } else {
                let leaf = v["filenames"]
                    .as_array()
                    .and_then(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .find(|p| p.ends_with(".rmeta") || p.ends_with(".rlib"))
                    })
                    .and_then(|p| Path::new(p).file_name())
                    .ok_or_else(|| reject("missing compiler artifact"))?;
                Path::new(leaf).with_extension("rmeta")
            };
            let prefix = format!("{name}::");
            let generated = image_key
                .filter(|_| binary)
                .map(|key| format!("{prefix}wz_{key}_"));
            if !found.insert(name.clone()) {
                return Err(reject("ambiguous unit"));
            }
            let data = fs::read_to_string(dir.join(file))
                .map_err(|_| reject("missing compiler evidence"))?;
            for row in data.lines() {
                let mut a = row.splitn(3, '\t');
                let (Some(kind), Some(owner), Some(value)) = (a.next(), a.next(), a.next()) else {
                    return Err(reject("bad compiler record"));
                };
                if !owner.starts_with(&prefix) {
                    return Err(reject("inconsistent unit"));
                }
                // Only the driver's own export thunks and their nested closures
                // are absent in the original application.
                if generated.as_ref().is_some_and(|p| owner.starts_with(p)) {
                    continue;
                }
                match kind {
                    "F" => {
                        if facts
                            .signatures
                            .insert(owner.into(), value.into())
                            .is_some()
                        {
                            return Err(reject("duplicate function"));
                        }
                    }
                    "C" => facts
                        .calls
                        .entry(owner.into())
                        .or_default()
                        .push(value.into()),
                    "R" => {
                        facts
                            .references
                            .entry(owner.into())
                            .or_default()
                            .insert(value.into());
                    }
                    "B" => {
                        if facts
                            .bodies
                            .insert(owner.into(), blake3::hash(value.as_bytes()))
                            .is_some()
                        {
                            return Err(reject("duplicate expanded body"));
                        }
                    }
                    "X" => {
                        facts.blocked.insert(owner.into(), value.into());
                    }
                    _ => return Err(reject("unknown compiler record")),
                }
            }
        }
        if &found != units {
            return Err(reject("incomplete compiler graph"));
        }
        Ok(facts)
    }

    fn retained(
        &self,
        app: &str,
        names: &BTreeMap<String, String>,
    ) -> io::Result<BTreeMap<String, blake3::Hash>> {
        let prefix = format!("{app}::");
        if !self.bodies.contains_key(&format!("{prefix}main")) {
            return Err(reject("missing expanded host evidence"));
        }
        Ok(self
            .bodies
            .iter()
            .filter(|(name, _)| {
                name.strip_prefix(&prefix)
                    .is_some_and(|short| !names.contains_key(short))
            })
            .map(|(name, digest)| (name.clone(), *digest))
            .collect())
    }

    fn check(&self, app: &str, names: &BTreeMap<String, String>) -> io::Result<()> {
        let mut todo = Vec::new();
        for (name, sig) in names {
            let path = format!("{app}::{name}");
            if self.signatures.get(&path) != Some(sig) {
                return Err(reject("action interface changed"));
            }
            todo.push(path);
        }
        let mut reached = BTreeSet::new();
        while let Some(caller) = todo.pop() {
            if !reached.insert(caller.clone()) {
                continue;
            }
            if caller == format!("{app}::main") {
                return Err(reject("action re-enters application startup"));
            }
            if let Some(reason) = self.blocked.get(&caller) {
                return Err(reject(&format!("{caller} has {reason}")));
            }
            for target in self.calls.get(&caller).into_iter().flatten() {
                if self.signatures.contains_key(target) {
                    todo.push(target.clone());
                } else if ![
                    "alloc::fmt::",
                    "alloc::string::",
                    "alloc::vec::",
                    "core::fmt::",
                    "core::hint::",
                    "core::str::",
                    "core::num::",
                    "core::option::",
                    "core::result::",
                    "core::convert::",
                    "core::cmp::",
                    "core::ops::",
                    "core::slice::",
                    "core::clone::",
                ]
                .iter()
                .any(|p| target.starts_with(p))
                {
                    return Err(reject(&format!("unverified call {target}")));
                }
            }
        }
        // Inspect every retained caller separately. A helper callable from
        // both sides must never hide a direct dependency of the host.
        let prefix = format!("{app}::");
        let slots: BTreeSet<_> = names.keys().map(|n| format!("{app}::{n}")).collect();
        let mut crossings = 0;
        for caller in self
            .signatures
            .keys()
            .filter(|c| c.starts_with(&prefix) && !slots.contains(*c))
        {
            for target in self
                .calls
                .get(caller)
                .into_iter()
                .flatten()
                .chain(self.references.get(caller).into_iter().flatten())
            {
                if let Some((unit, _)) = target.split_once("::")
                    && unit != app
                    && self.units.contains(unit)
                {
                    return Err(reject("host also uses the replaceable dependency"));
                }
                if slots.contains(target) {
                    if self
                        .references
                        .get(caller)
                        .is_some_and(|r| r.contains(target))
                    {
                        return Err(reject("action used as a callback"));
                    }
                    crossings += 1;
                }
            }
        }
        // The only entry to the action must be an unambiguous dispatch.
        // Nested direct calls inherit that entry's generation guard.
        if crossings != 1 {
            return Err(reject("ambiguous action boundary"));
        }
        Ok(())
    }
}

pub(super) struct Boundary {
    dir: PathBuf,
    sysroot: PathBuf,
    rustc: PathBuf,
    units: BTreeSet<String>,
    app: String,
    pub(super) names: BTreeMap<String, String>,
    pub(super) listener: bool,
    retained: Option<BTreeMap<String, blake3::Hash>>,
}

impl Boundary {
    pub(super) fn launch(
        tc: &ToolchainPick,
        commands: &Commands<'_>,
        check: &mut Command,
        units: &[Unit],
        file: &syn::File,
        text: &mut String,
        generated: bool,
    ) -> io::Result<(Self, String)> {
        if tc.release != "1.101.0" {
            return Err(reject(
                "compiler analysis requires Rust 1.101.0 with rustc-dev",
            ));
        }
        let dir = commands.root.join("facts");
        fs::create_dir(&dir)?;
        let mut boundary = Self {
            dir,
            sysroot: tc.sysroot.clone(),
            rustc: tc.rustc.clone(),
            units: units.iter().map(|u| u.name.clone()).collect(),
            app: units[0].name.clone(),
            names: BTreeMap::new(),
            listener: false,
            retained: generated.then(BTreeMap::new),
        };
        if boundary.units.len() != units.len() {
            return Err(reject("overlapping crate names"));
        }
        let dir = &boundary.dir;
        // Use a private copy of a configured collector only when its exact
        // compiler and evidence schema match. Never invoke an old worker on
        // live inputs just because it has the right name.
        let wrapper = dir.join("analyze");
        let matching = commands
            .pool_exe
            .filter(|exe| exe.is_absolute() && exe.is_file())
            .is_some_and(|exe| {
                if whizzler_depot::duplicate_into(exe, &wrapper).is_err() {
                    return false;
                }
                let Some(version) = tc
                    .compiler_banner
                    .lines()
                    .next()
                    .and_then(|v| v.strip_prefix("rustc "))
                else {
                    return false;
                };
                let expected = format!("{} {}", version, blake3::hash(ANALYZER.as_bytes()));
                commands
                    .run(
                        Command::new(&wrapper)
                            .arg("--live-analysis-id")
                            .current_dir(dir)
                            .env(library_path(), tc.lib_dir())
                            .stdin(std::process::Stdio::null()),
                    )
                    .is_ok_and(|o| {
                        o.status.success() && String::from_utf8_lossy(&o.stdout).trim() == expected
                    })
            });
        if !matching {
            if wrapper.exists() {
                fs::remove_file(&wrapper)?;
            }
            fs::write(dir.join("analysis.rs"), ANALYZER)?;
            let result = commands.run(
                Command::new(&tc.rustc)
                    .env("RUSTC_BOOTSTRAP", "1")
                    .current_dir(dir)
                    .args(["--edition=2024", "analysis.rs", "-o", "analyze", "-L"])
                    .arg(format!("native={}", tc.lib_dir().display()))
                    .arg(format!("-Clink-arg=-Wl,-rpath,{}", tc.lib_dir().display())),
            )?;
            if !result.status.success() {
                return Err(reject(
                    "cannot build compiler analysis, install matching rustc-dev",
                ));
            }
        }
        boundary.configure(check);
        let result = commands.run(check)?;
        if !result.status.success() {
            return Err(reject("initial Cargo analysis failed"));
        }
        let facts = Facts::read(dir, &result.stdout, &boundary.units)?;
        let mut inserts = Vec::new();
        for item in &file.items {
            let Item::Fn(f) = item else { continue };
            let start = f.block.brace_token.span.open().byte_range().end;
            if f.sig.ident == "main" {
                inserts.push((start..start, "::wz_native_gate::start();".to_owned()));
                continue;
            }
            if f.sig.asyncness.is_some() {
                continue;
            }
            if Bridge::inspect(f).is_none() {
                continue;
            }
            let name = f.sig.ident.to_string();
            let path = format!("{}::{name}", boundary.app);
            if !facts.calls.values().flatten().any(|t| t == &path) {
                continue;
            }
            if let Some(sig) = facts.signatures.get(&path) {
                boundary.names.insert(name, sig.clone());
            }
        }
        if boundary.names.is_empty() || inserts.len() != 1 {
            return Err(reject("no resolved synchronous value boundary"));
        }
        facts.check(&boundary.app, &boundary.names)?;
        if generated {
            boundary.retained = Some(facts.retained(&boundary.app, &boundary.names)?);
        }
        let owner = boundary.owner(file, text)?;
        if let Some(entry) =
            super::listener::adapt(&facts, &boundary.app, &boundary.names, file, text)
        {
            boundary.listener = true;
            inserts[0] = entry;
        }
        for (id, f, bridge) in boundary.actions(file)? {
            let (prefix, _) = bridge.host(id);
            let at = f.block.brace_token.span.open().byte_range().end;
            inserts.push((at..at, prefix));
        }
        inserts.sort_by_key(|(at, _)| at.start);
        for (at, body) in inserts.into_iter().rev() {
            text.replace_range(at, &body);
        }
        Ok((boundary, owner))
    }

    pub(super) fn configure(&self, cmd: &mut Command) {
        if self.units.len() == 1 {
            cmd.env("WZ_NATIVE_BINARY_ONLY", "1");
        }
        if self.retained.is_some() {
            cmd.env(
                "WZ_NATIVE_RETAINED",
                self.units.iter().cloned().collect::<Vec<_>>().join(","),
            );
        }
        cmd.env("RUSTC_WORKSPACE_WRAPPER", self.dir.join("analyze"))
            .env("WZ_NATIVE_RUSTC", &self.rustc)
            .env(library_path(), self.sysroot.join("lib"))
            .env("WZ_NATIVE_FACTS", &self.dir)
            .env("WZ_NATIVE_SYSROOT", &self.sysroot);
    }
    pub(super) fn configure_image(&self, cmd: &mut Command) -> io::Result<()> {
        self.configure(cmd);
        let linked = self.dir.join("linked");
        fs::create_dir_all(&linked)?;
        let previous = linked.join("image.facts");
        if previous.try_exists()? {
            fs::remove_file(previous)?;
        }
        cmd.env("WZ_IMAGE_ANALYZER", self.dir.join("analyze"))
            .env("WZ_NATIVE_FACTS", linked);
        Ok(())
    }

    pub(super) fn verify_image(&self, check: &[u8], link: &[u8], key: &str) -> io::Result<()> {
        // Check and codegen can run different generators. Compare the
        // compiler's actual expanded bodies, resolved edges and types for
        // each linked unit, even when Cargo reused a dependency artifact.
        let checked = Facts::read(&self.dir, check, &self.units)?;
        let linked = Facts::read_artifacts(&self.dir.join("linked"), link, &self.units, Some(key))?;
        if checked != linked {
            return Err(reject("image differs from the checked expansion"));
        }
        Ok(())
    }

    pub(super) fn verify(&self, messages: &[u8]) -> io::Result<()> {
        let facts = Facts::read(&self.dir, messages, &self.units)?;
        facts.check(&self.app, &self.names)?;
        if let Some(host) = &self.retained
            && &facts.retained(&self.app, &self.names)? != host
        {
            return Err(reject("generated code changed the retained host"));
        }
        Ok(())
    }

    fn actions<'a>(
        &self,
        file: &'a syn::File,
    ) -> io::Result<Vec<(usize, &'a syn::ItemFn, Bridge)>> {
        let mut out = Vec::new();
        for (i, name) in self.names.keys().enumerate() {
            let mut matches = file.items.iter().filter_map(|it| match it {
                Item::Fn(f) if f.sig.ident == name.as_str() => Some(f),
                _ => None,
            });
            let f = matches.next().ok_or_else(|| reject("missing action"))?;
            if matches.next().is_some() || f.sig.asyncness.is_some() {
                return Err(reject("ambiguous action"));
            }
            out.push((
                i + 1,
                f,
                Bridge::inspect(f).ok_or_else(|| reject("unsupported signature"))?,
            ));
        }
        Ok(out)
    }
    fn owner(&self, file: &syn::File, text: &str) -> io::Result<String> {
        let mut owner = text.to_owned();
        let mut ranges: Vec<_> = self
            .actions(file)?
            .into_iter()
            .map(|(_, f, _)| f.block.span().byte_range())
            .collect();
        ranges.sort_by_key(|r| r.start);
        for r in ranges.into_iter().rev() {
            owner.replace_range(r, "{}");
        }
        if owner.contains("cfg") || file.items.iter().any(|it| matches!(it, Item::Mod(_))) {
            return Err(reject("conditional or external host code"));
        }
        Ok(owner)
    }
    pub(super) fn exports(
        &self,
        file: &syn::File,
        text: &str,
        owner: &str,
        key: &str,
    ) -> io::Result<String> {
        if self.owner(file, text)? != owner {
            if self.listener {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "listener owner changed",
                ));
            }
            return Err(reject("live host or action signature changed"));
        }
        let mut exports = String::new();
        for (id, f, bridge) in self.actions(file)? {
            exports.push_str(&bridge.export(key, id, &f.sig.ident.to_string()));
        }
        Ok(exports)
    }
}
