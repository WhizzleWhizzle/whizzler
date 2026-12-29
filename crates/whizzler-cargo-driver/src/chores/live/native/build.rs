//! Build the host and validate saves using the selected Cargo toolchain in
//! private trees. Each live image and its local dependencies share a single
//! guest runtime, bound to the original process before the image can run.

mod image;
mod incremental;
mod whole;

use super::{
    recipe::{Inputs, Recipes},
    restart::Commands,
    source::{Layout, Patch},
    timing::Timing,
    tree::{Files, write_tree},
};
use crate::{seams::Ctx, toolchain::ToolchainPick};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Write},
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::AtomicBool,
    thread,
    time::Instant,
};
use toml_edit::{DocumentMut, InlineTable, Item, Table};

pub(super) struct Build {
    root: PathBuf,
    tc: ToolchainPick,
    units: Vec<Unit>,
    bin: String,
    pkg: String,
    pub layout: Layout,
    whole: Option<whole::Whole>,
    managed: bool,
    history: BTreeMap<[u8; 32], usize>,
    pub key: String,
    offline: bool,
    features: Vec<String>,
    inputs: Inputs,
    outputs: incremental::Outputs,
    image_link_args: Vec<String>,
}

// Generated images have a closed set of rustc options and no native link
// directives. Registry archives can hide native dependencies, so keep the
// ordinary compiler driver for those sessions and for custom toolchains.
#[cfg(target_os = "macos")]
fn image_link_args(ctx: &Ctx, tc: &ToolchainPick, units: &[Unit]) -> Option<Vec<String>> {
    use crate::rustcwrap::inject::{macos_ld_environment_supported, macos_platform_version};
    let env = crate::envplan::user_child_env();
    if tc.host != "aarch64-apple-darwin"
        || !matches!(ctx.knobs.linker.as_deref(), None | Some("auto" | "ld64"))
        || units
            .iter()
            .any(|u| u.flags.iter().any(|f| f == "--extern"))
        || env.present_value("MACOSX_DEPLOYMENT_TARGET").is_some()
        || !macos_ld_environment_supported(&env, Path::new("/usr/local/lib"))
    {
        return None;
    }
    let ld = crate::frontdesk::resolve_macos_ld_cached(&ctx.home, &env, &ctx.self_exe)?;
    // Without clang, rustc writes the deployment target as the SDK version.
    let (min, sdk) = macos_platform_version(&env, Some(&ld))?;
    Some(vec![
        format!("-Clinker={}", ld.to_str()?),
        "-Clinker-flavor=ld".into(),
        "-Clink-arg=-platform_version".into(),
        "-Clink-arg=macos".into(),
        format!("-Clink-arg={min}"),
        format!("-Clink-arg={sdk}"),
    ])
}

// The loader keeps successful handles open. Unlink the scratch files after
// the handshake, including partially linked and superseded candidates.
pub(super) struct Candidate {
    pub message: String,
    pub size: u64,
    pub cached: bool,
    content: Option<[u8; 32]>,
    images: Vec<PathBuf>,
}
impl Drop for Candidate {
    fn drop(&mut self) {
        for path in &self.images {
            let _ = fs::remove_file(path);
        }
    }
}

#[derive(Clone)]
struct Unit {
    name: String,
    flags: Vec<String>,
    root: PathBuf,
    manifest: PathBuf,
    edition: String,
    deps: Vec<(String, usize)>,
    macros: BTreeMap<String, PathBuf>,
}

fn array(v: &Value) -> io::Result<&[Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| io::Error::other("expected list in Cargo metadata"))
}
fn string(v: &Value) -> io::Result<&str> {
    v.as_str()
        .ok_or_else(|| io::Error::other("expected string in Cargo metadata"))
}

fn local(v: &Value, base: &Path) -> io::Result<PathBuf> {
    let p = Path::new(string(v)?).canonicalize()?;
    Ok(p.strip_prefix(base)
        .map_err(|_| io::Error::other(format!("{} is outside the workspace", p.display())))?
        .to_owned())
}

fn graph(
    meta: &Value,
    dir: &Path,
    cwd: &Path,
    package_name: Option<&str>,
    bin: Option<&str>,
    mut cargo: Command,
    commands: &Commands<'_>,
) -> io::Result<(String, String, Vec<Unit>)> {
    let mut libraries = BTreeMap::new();
    let mut macros = BTreeMap::new();
    let mut binaries = Vec::new();
    let mut deps = BTreeMap::new();
    let packages = array(&meta["packages"])?;
    // A virtual workspace manifest isn't a package. Prefer the nearest
    // actual package when invoked from a member or one of its subfolders.
    let current = cwd
        .ancestors()
        .map(|p| dir.join(p).join("Cargo.toml"))
        .find(|path| {
            packages.iter().any(|p| {
                p["manifest_path"]
                    .as_str()
                    .is_some_and(|m| Path::new(m) == path)
            })
        });
    for p in packages {
        if !p["source"].is_null() {
            continue;
        }
        let manifest = local(&p["manifest_path"], dir)?;
        let package_id = string(&p["id"])?;
        let name = string(&p["name"])?;
        for t in array(&p["targets"])? {
            let kinds = array(&t["kind"])?;
            if kinds.iter().any(|k| k == "proc-macro") {
                macros.insert(package_id, local(&t["src_path"], dir)?);
            }
            let binary = kinds.iter().any(|k| k == "bin");
            if !binary && !kinds.iter().any(|k| k == "lib" || k == "rlib") {
                continue;
            }
            let target = string(&t["name"])?;
            let unit = Unit {
                name: target.replace('-', "_"),
                flags: Vec::new(),
                root: local(&t["src_path"], dir)?,
                manifest: manifest.clone(),
                edition: string(&t["edition"])?.to_owned(),
                deps: Vec::new(),
                macros: BTreeMap::new(),
            };
            if binary {
                let selected = package_name.map_or_else(
                    || {
                        current.as_ref().map_or_else(
                            || {
                                bin.is_some()
                                    || meta["workspace_default_members"].as_array().is_none_or(
                                        |members| members.iter().any(|m| m == package_id),
                                    )
                            },
                            |path| *path == dir.join(&manifest),
                        )
                    },
                    |n| n == name,
                );
                if selected
                    && bin
                        .or_else(|| p["default_run"].as_str())
                        .is_none_or(|n| n == target)
                {
                    binaries.push((name.to_owned(), target.to_owned(), package_id, unit));
                }
            } else {
                libraries.insert(package_id, unit);
            }
        }
    }
    let mut macro_deps = BTreeMap::new();
    for node in array(&meta["resolve"]["nodes"])? {
        let mut links = Vec::new();
        let mut seen = BTreeSet::new();
        let mut local_macros = BTreeMap::new();
        for dep in array(&node["deps"])? {
            let id = string(&dep["pkg"])?;
            if !array(&dep["dep_kinds"])?
                .iter()
                .any(|k| k["kind"].is_null())
            {
                continue;
            }
            let alias = string(&dep["name"])?;
            if libraries.contains_key(id) {
                links.push((alias.to_owned(), id));
            }
            // A crate-wide #[macro_use] can shadow a standard macro in any
            // descendant. Retain only uniquely resolved local proc-macro roots
            // for the source check. Never link them into a replacement.
            if !seen.insert(alias) {
                local_macros.remove(alias);
            } else if let Some(root) = macros.get(id) {
                local_macros.insert(alias.to_owned(), root.clone());
            }
        }
        let owner = string(&node["id"])?;
        if !local_macros.is_empty() {
            macro_deps.insert(owner, local_macros);
        }
        deps.insert(owner, links);
    }
    if binaries.len() != 1 {
        return Err(io::Error::other(
            "choose one executable with --bin NAME or -p PACKAGE",
        ));
    }
    let (pkg, bin, id, app) = binaries.pop().unwrap();
    // Metadata unifies features across the workspace, including other apps
    // which may enable optional dependencies missing in this particular bin.
    // Only walk paths Cargo selected for this package on the host. The actual
    // --extern records from the build below must confirm every selected edge.
    let active = if deps.values().any(|v| !v.is_empty()) {
        let tree = commands.run(cargo.args([
            "--locked",
            "-p",
            &pkg,
            "--edges",
            "normal,no-proc-macro",
            "--prefix",
            "depth",
            "--format",
            "|{p}",
            "--color",
            "never",
        ]))?;
        if !tree.status.success() {
            return Err(io::Error::other("could not select native dependencies"));
        }
        active_paths(&tree.stdout, dir)?
    } else {
        BTreeMap::new()
    };
    let mut units = vec![app];
    let mut index = BTreeMap::new();
    let mut ids = vec![id];
    let mut i = 0;
    while i < units.len() {
        units[i].macros = macro_deps.get(ids[i]).cloned().unwrap_or_default();
        let mut links = deps.get(ids[i]).cloned().unwrap_or_default();
        links.retain(|(_, id)| {
            active
                .get(&units[i].manifest)
                .is_some_and(|edges| edges.contains(&libraries[id].manifest))
        });
        if i == 0
            && let Some(unit) = libraries.get(id)
        {
            links.push((unit.name.clone(), id));
        }
        for (alias, other) in links {
            let n = *index.entry(other).or_insert_with(|| {
                ids.push(other);
                units.push(libraries[other].clone());
                units.len() - 1
            });
            units[i].deps.push((alias, n));
        }
        i += 1;
    }
    Ok((pkg, bin, units))
}

fn active_paths(bytes: &[u8], dir: &Path) -> io::Result<BTreeMap<PathBuf, BTreeSet<PathBuf>>> {
    let mut edges: BTreeMap<PathBuf, BTreeSet<PathBuf>> = BTreeMap::new();
    let mut stack = Vec::<Option<PathBuf>>::new();
    for line in std::str::from_utf8(bytes)
        .map_err(io::Error::other)?
        .lines()
    {
        let (level, package) = line
            .split_once('|')
            .ok_or_else(|| io::Error::other("missing dependency depth"))?;
        let depth = level.parse::<usize>().map_err(io::Error::other)?;
        if depth > stack.len() {
            return Err(io::Error::other("missing parent dependency"));
        }
        stack.truncate(depth);
        let local = package
            .trim_end_matches(" (*)")
            .split_once(" (")
            .and_then(|(_, p)| p.strip_suffix(')'))
            .and_then(|p| Path::new(p).strip_prefix(dir).ok())
            .map(|p| p.join("Cargo.toml"));
        if let (Some(Some(parent)), Some(child)) = (stack.last(), &local) {
            edges
                .entry(parent.clone())
                .or_default()
                .insert(child.clone());
        }
        stack.push(local);
    }
    Ok(edges)
}

fn cargo(
    tc: &ToolchainPick,
    dir: &Path,
    offline: bool,
    action: &str,
    features: &[String],
) -> Command {
    let mut cmd = Command::new(&tc.cargo);
    crate::envplan::user_child_env().apply(&mut cmd);
    cmd.current_dir(dir)
        .env("RUSTC", &tc.rustc)
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env("CARGO_TARGET_DIR", dir.with_extension("target"))
        .env("CARGO_BUILD_BUILD_DIR", dir.with_extension("target"))
        .stdin(Stdio::null());
    if let Some(name) = &tc.name {
        cmd.env("RUSTUP_TOOLCHAIN", name);
    }
    if offline {
        cmd.arg("--offline");
    }
    cmd.arg(action);
    for feature in features {
        cmd.arg("--features").arg(feature);
    }
    cmd
}

fn install_runtime(
    root: &Path,
    key: &str,
    units: &[Unit],
    host: &mut Files,
    layout: &Layout,
    renderer: bool,
    history: bool,
) -> io::Result<()> {
    let static_count = layout.static_count;
    let slots = layout.count;
    let gate = root.join("gate");
    fs::create_dir(&gate)?;
    for (file, body) in [
        ("lib.rs", include_str!("host.rs")),
        ("migration.rs", include_str!("migration.rs")),
        ("scope.rs", include_str!("scope.rs")),
        ("loader.rs", include_str!("loader.rs")),
        ("listener.rs", include_str!("listener.rs")),
        ("abi.rs", include_str!("abi.rs")),
    ] {
        fs::write(gate.join(file), body)?;
    }
    fs::write(
        gate.join("session.rs"),
        format!(
            "pub const KEY:&str={key:?}; pub const DIR:&str={root:?}; pub const STATICS:usize={static_count}; pub const SLOTS:usize={slots}; pub const WHOLE_CRATE:bool={renderer}; pub const HISTORY:bool={history};"
        ),
    )?;
    fs::write(
        gate.join("Cargo.toml"),
        r#"[workspace]
[package]
name="wz-native-gate"
version="0.0.0"
edition="2021"
[lib]
path="lib.rs"
"#,
    )?;
    if static_count != 0 {
        // Follow Cargo's actual aliases, including a binary's own library.
        // A diamond dependency must contribute its statics exactly once.
        let mut visited = BTreeSet::new();
        for unit in units {
            let code = host.edit(&unit.root)?;
            code.extend_from_slice(
                br#"
#[doc(hidden)]
pub fn __wz_collect_all(__sink: &mut ::wz_native_gate::Statics) {
    crate::__wz_collect(__sink);
"#,
            );
            for (alias, dep) in &unit.deps {
                if !visited.insert(*dep) {
                    continue;
                }
                code.extend_from_slice(
                    format!("::r#{alias}::__wz_collect_all(__sink);\n").as_bytes(),
                );
            }
            code.extend_from_slice(b"}\n");
        }
    }
    for path in units.iter().map(|u| &u.manifest).collect::<BTreeSet<_>>() {
        let content = host.edit(path)?;
        let mut doc = std::str::from_utf8(content)
            .map_err(io::Error::other)?
            .parse::<DocumentMut>()
            .map_err(io::Error::other)?;
        let table = doc
            .entry("dependencies")
            .or_insert(Item::Table(Table::new()))
            .as_table_like_mut()
            .ok_or_else(|| io::Error::other("invalid dependencies"))?;
        let mut dep = InlineTable::new();
        dep.insert(
            "path",
            toml_edit::Value::from(gate.to_string_lossy().as_ref()),
        );
        if table
            .insert(
                "wz-native-gate",
                Item::Value(toml_edit::Value::InlineTable(dep)),
            )
            .is_some()
        {
            return Err(io::Error::other("reserved dependency wz-native-gate"));
        }
        *content = doc.to_string().into_bytes();
    }
    Ok(())
}

// Compile the common runtime once, outside the workspace. Linking the same
// rlib into the entire tree of each cdylib gives even transitive calls one
// set of bindings. An embedded module per crate would leave unbound copies.
fn build_guest(
    tc: &ToolchainPick,
    root: &Path,
    static_count: usize,
    commands: &Commands<'_>,
) -> io::Result<()> {
    let guest = root.join("guest");
    fs::create_dir(&guest)?;
    fs::write(guest.join("abi.rs"), include_str!("abi.rs"))?;
    fs::write(guest.join("guest.rs"), include_str!("guest.rs"))?;
    let mut modules = String::from("pub mod abi; pub mod guest;");
    if static_count != 0 {
        fs::write(guest.join("counters.rs"), include_str!("counters.rs"))?;
        modules.push_str("pub mod counters;");
    }
    fs::write(guest.join("lib.rs"), modules)?;
    let mut cmd = Command::new(&tc.rustc);
    crate::envplan::user_child_env().apply(&mut cmd);
    if !commands
        .run(cmd.current_dir(&guest).stdin(Stdio::null()).args([
            "--crate-name",
            "wz_native_guest",
            "--crate-type=rlib",
            "--edition=2021",
            "-Cpanic=unwind",
            "lib.rs",
        ]))?
        .status
        .success()
    {
        return Err(io::Error::other(
            "could not build the native reload runtime",
        ));
    }
    Ok(())
}

impl Build {
    pub(super) fn unit_label(&self) -> &'static str {
        match &self.whole {
            Some(w) if w.slots().is_none() => "renderer",
            Some(_) => "action",
            None if self.managed => "record",
            None => "functions",
        }
    }

    pub(super) fn listener(&self) -> bool {
        self.whole.as_ref().is_some_and(whole::Whole::listener)
    }
    pub(super) fn whole_crate(&self) -> bool {
        self.whole.is_some() || self.managed
    }

    pub fn prepare(
        ctx: &Ctx,
        root: &Path,
        files: &Files,
        cwd: &Path,
        opts: &super::Options,
        cancel: &AtomicBool,
    ) -> io::Result<(Self, PathBuf)> {
        let commands = Commands {
            root,
            cancel,
            pool_exe: ctx.knobs.pool_exe.as_deref(),
        };
        let tc = crate::toolchain::pick_toolchain(ctx, &crate::envplan::user_child_env(), None)
            .map_err(|e| io::Error::other(e.text))?;
        let check = root.join("check");
        super::tree::write_tree_cancellable(&check, files, cancel)?;
        let meta = commands.run(
            cargo(&tc, &check, opts.offline, "metadata", &opts.features).args([
                "--format-version=1",
                "--filter-platform",
                &tc.host,
            ]),
        )?;
        if !meta.status.success() {
            return Err(io::Error::other(
                "could not resolve the private Cargo workspace",
            ));
        }
        let metadata = serde_json::from_slice(&meta.stdout)?;
        let (pkg, bin, mut units) = graph(
            &metadata,
            &check,
            cwd,
            opts.pkg.as_deref(),
            opts.bin.as_deref(),
            cargo(&tc, &check, opts.offline, "tree", &opts.features),
            &commands,
        )?;
        let key = crate::session::mint_token_hex();
        let mut host = files.clone();
        let managed = opts.whole_crate && files.contains_key(Path::new(super::source::RULES));
        let (mut layout, whole) = if opts.whole_crate && !managed {
            let mut check_cmd = cargo(&tc, &check, opts.offline, "check", &opts.features);
            check_cmd.args([
                "--locked",
                "-p",
                &pkg,
                "--bin",
                &bin,
                "--message-format=json-render-diagnostics",
            ]);
            let whole = whole::Whole::prepare(
                files,
                &mut host,
                &units,
                &metadata,
                &tc,
                &commands,
                &mut check_cmd,
            )?;
            let mut layout = Layout::renderer();
            if let Some(count) = whole.slots() {
                layout.count = count;
            }
            (layout, Some(whole))
        } else {
            let roots = units.iter().map(|u| u.root.clone()).collect::<Vec<_>>();
            let deps = units
                .iter()
                .map(|u| u.deps.iter().map(|(_, unit)| *unit).collect())
                .collect::<Vec<_>>();
            (
                Layout::prepare_with_deps(files, &mut host, &roots, &deps, managed)?,
                None,
            )
        };
        install_runtime(
            root,
            &key,
            &units,
            &mut host,
            &layout,
            whole.as_ref().is_some_and(|w| w.slots().is_none()),
            opts.whole_crate,
        )?;
        build_guest(&tc, root, layout.static_count, &commands)?;
        let tree = root.join("host");
        super::tree::write_tree_cancellable(&tree, &host, cancel)?;
        // Reuse the exact dependency resolution selected in the private copy.
        if check.join("Cargo.lock").is_file() {
            fs::copy(check.join("Cargo.lock"), tree.join("Cargo.lock"))?;
        }
        // APFS clones can retain the old mtime of *different* bytes. Fresh
        // gate keys invalidate normal units, but Cargo might otherwise reuse
        // an old local build script, macro, build dependency or generated file.
        // Keep the warm registry dependencies. Scope eviction explicitly to
        // packages in the private resolution and this inactive target.
        let target = root.join("host.target");
        if target.is_dir() {
            let mut clean = cargo(&tc, &tree, opts.offline, "clean", &[]);
            clean.arg("--quiet").arg("--target-dir").arg(&target);
            let mut selected = BTreeSet::new();
            for package in array(&metadata["packages"])? {
                if package["source"].is_null() {
                    selected.insert(string(&package["name"])?);
                }
            }
            if selected.is_empty() {
                return Err(io::Error::other("missing native workspace packages"));
            }
            for name in selected {
                clean.arg("-p").arg(name);
            }
            if !commands.run(&mut clean)?.status.success() {
                return Err(io::Error::other("could not refresh native build inputs"));
            }
        }
        let result = commands.run(
            cargo(&tc, &tree, opts.offline, "build", &opts.features)
                .env("RUSTC_WRAPPER", super::recipe::recorder(root)?)
                .args([
                    "-p",
                    &pkg,
                    "--bin",
                    &bin,
                    "--message-format=json-render-diagnostics",
                ]),
        )?;
        if !result.status.success() {
            return Err(io::Error::other("temporary native host build failed"));
        }
        let mut recipes = Recipes::read(root, &tc.host, &result.stdout)?;
        for index in 0..units.len() {
            let unit = &units[index];
            let expected = unit
                .deps
                .iter()
                .map(|(alias, dep)| (alias.clone(), units[*dep].manifest.clone()))
                .collect();
            let flags = recipes.take(&unit.manifest, &unit.name, index == 0, expected)?;
            if whole.is_none() && unit.edition != "2015" {
                layout.imports(index, &unit.root, &flags, &unit.macros);
            }
            units[index].flags = flags;
        }
        let exe = result
            .stdout
            .split(|b| *b == b'\n')
            .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
            .find_map(|v| {
                (v["reason"] == "compiler-artifact"
                    && v["target"]["name"] == bin
                    && v["manifest_path"].as_str().map(Path::new)
                        == Some(tree.join(&units[0].manifest).as_path()))
                .then(|| v["executable"].as_str().map(PathBuf::from))
                .flatten()
            })
            .ok_or_else(|| io::Error::other("Cargo did not emit the requested binary"))?;
        let meta = fs::symlink_metadata(&exe)?;
        if !exe.starts_with(root.join("host.target"))
            || exe.canonicalize()? != exe
            || !meta.is_file()
            || meta.permissions().mode() & 0o111 == 0
        {
            return Err(io::Error::other("missing private native executable"));
        }
        recipes.inputs.freeze(exe.clone())?;
        Ok((
            Self {
                root: root.to_owned(),
                #[cfg(target_os = "macos")]
                image_link_args: image_link_args(ctx, &tc, &units).unwrap_or_default(),
                #[cfg(not(target_os = "macos"))]
                image_link_args: Vec::new(),
                tc,
                units,
                bin,
                pkg,
                key,
                layout,
                whole,
                managed,
                history: BTreeMap::new(),
                offline: opts.offline,
                features: opts.features.clone(),
                inputs: recipes.inputs,
                outputs: incremental::Outputs::default(),
            },
            exe,
        ))
    }

    pub fn validate_fixed(&self) -> io::Result<()> {
        self.inputs.validate_fixed()
    }

    pub(super) fn published(&mut self, candidate: &Candidate, revision: usize) {
        if let Some(key) = candidate.content {
            self.history.entry(key).or_insert(revision);
        }
    }

    pub fn compile(
        &mut self,
        base: &Files,
        files: &Files,
        revision: usize,
        can_load: bool,
        timing: &mut Timing,
    ) -> io::Result<Candidate> {
        timing.enter("diff");
        let (mut patch, feature_edit) = match &self.whole {
            Some(whole) => whole.diff(base, files, &self.units, &self.key)?,
            None => (self.layout.diff(base, files, &self.key)?, false),
        };
        let width = if patch.wide { "W" } else { "" };
        let mut candidate = Candidate {
            message: format!("{width}{revision} "),
            size: 0,
            cached: false,
            content: None,
            images: Vec::new(),
        };
        if base == files {
            self.validate_fixed()?;
            return Ok(candidate);
        }
        // A private build has one immutable toolchain and fixed input set.
        // The diff checked everything except the editable sources and manifest.
        // Only successfully published code can be revisited. Never retain
        // an old view of app memory, or charge twice for an already open image.
        // A source digest cannot authenticate a procedural expansion or an
        // OUT_DIR file. Let Cargo rebuild these even for a former revision.
        if self.whole_crate()
            && !patch.groups.is_empty()
            && !self.whole.as_ref().is_some_and(whole::Whole::cargo_image)
        {
            let mut digest = blake3::Hasher::new();
            for path in self
                .layout
                .paths()
                .chain(patch.files.keys())
                .chain(std::iter::once(&self.units[0].manifest))
            {
                let name = path.as_os_str().as_encoded_bytes();
                digest.update(&name.len().to_le_bytes()).update(name);
                digest.update(blake3::hash(&files.read(path)?).as_bytes());
            }
            let key = *digest.finalize().as_bytes();
            if let Some(previous) = self.history.get(&key) {
                self.validate_fixed()?;
                candidate.message.push_str(&format!("@{previous}"));
                candidate.cached = true;
                return Ok(candidate);
            }
            candidate.content = Some(key);
        }
        if !patch.groups.is_empty() && !can_load {
            return Err(io::Error::other(
                "native image limit reached. Restart to release retained code",
            ));
        }
        timing.enter("sync_sources");
        let check = self.root.join("check");
        // Check the real source, including unchanged callers and type inference,
        // in a separate tree from the extracted guest and the user's files.
        // The previous check may have touched a different set of files
        // (including one now undone). Always refresh the full application.
        let whole_paths = self.whole.iter().flat_map(|_| {
            patch
                .files
                .keys()
                .chain(std::iter::once(&self.units[0].manifest))
        });
        for path in self.layout.paths().chain(whole_paths) {
            let dest = check.join(path);
            let bytes = files.read(path)?;
            if fs::read(&dest)? != bytes {
                fs::write(dest, bytes)?;
            }
        }
        let products = self.check_and_link(&mut patch, revision, timing, feature_edit)?;
        timing.enter("image");
        for (index, (ids, product)) in patch.groups.values().zip(products).enumerate() {
            let file = self.root.join(format!(
                "v{revision}_{index}.{}",
                std::env::consts::DLL_EXTENSION
            ));
            candidate.images.push(file.clone());
            // Never give the loader a writable cache entry. Each revision
            // gets a fresh inode (CoW clone on APFS/Btrfs/XFS or byte copy),
            // even when its contents were reused.
            whizzler_depot::duplicate_into(&product, &file)?;
            image::check(&file)?;
            candidate.size += fs::metadata(file)?.len();
            candidate.message.push_str(
                &ids.iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            );
            candidate.message.push(' ');
        }
        timing.enter("validate_inputs");
        self.inputs.validate_fixed()?;
        Ok(candidate)
    }

    fn check_and_link(
        &mut self,
        patch: &mut Patch,
        revision: usize,
        timing: &mut Timing,
        feature_edit: bool,
    ) -> io::Result<Vec<PathBuf>> {
        let mut check = cargo(
            &self.tc,
            &self.root.join("check"),
            self.offline,
            "check",
            &self.features,
        );
        check
            .args([
                "--locked",
                "-p",
                &self.pkg,
                "--bin",
                &self.bin,
                "--quiet",
                "--message-format=json-render-diagnostics",
            ])
            .stderr(Stdio::inherit());

        if let Some(whole) = &self.whole {
            whole.configure(&mut check);
        }
        // Cargo writes check.target. The guest uses only frozen host artifacts,
        // code/ and its own incremental directories. No unvalidated product
        // can reach the loader, even when rustc finishes before Cargo.
        let mut diagnostics = Vec::new();
        // A manifest edit needs Cargo's actual feature set before codegen.
        // Other edits keep the existing parallel check and compilation.
        let generated = self.whole.as_ref().is_some_and(whole::Whole::cargo_image);
        let (checked, products) = if patch.groups.is_empty() || feature_edit || generated {
            timing.enter("cargo_check");
            (check.output(), Ok(Vec::new()))
        } else {
            timing.enter("validate_inputs");
            self.inputs.validate_fixed()?;
            thread::scope(|scope| -> io::Result<_> {
                let worker = thread::Builder::new().spawn_scoped(scope, move || {
                    let start = Instant::now();
                    (check.output(), start.elapsed())
                })?;
                timing.enter("write_guest");
                // Join even on a guest error. A failed app check takes priority
                // over diagnostics from generated code and must not offer restart.
                let products = self
                    .write_sources(&mut patch.files)
                    .and_then(|()| self.link_images(patch, revision, timing, &mut diagnostics));
                timing.enter("cargo_wait");
                let (checked, elapsed) = worker
                    .join()
                    .map_err(|_| io::Error::other("native Cargo check worker failed"))?;
                timing.concurrent("cargo_check", elapsed);
                Ok((checked, products))
            })?
        };
        timing.enter("validate_inputs");
        let validation = checked.and_then(|output| {
            if !output.status.success() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "the edited app did not compile",
                ));
            }
            if let Some(whole) = &self.whole {
                whole.verify(&output.stdout)?;
            }
            let selection = self.inputs.validate(
                &self.root,
                generated,
                &output.stdout,
                feature_edit.then_some((&self.units[0].manifest, &self.bin)),
            )?;
            Ok((selection, output.stdout))
        });
        let (features, checked) = validation.inspect_err(|_| self.outputs.discard(revision))?;
        let products = if generated && !patch.groups.is_empty() {
            self.cargo_image(patch, revision, timing, &checked)
        } else if let Some(features) = features {
            patch.app_features = Some(features);
            timing.enter("write_guest");
            self.write_sources(&mut patch.files)?;
            self.link_images(patch, revision, timing, &mut diagnostics)
        } else {
            products
        };
        if !diagnostics.is_empty() {
            let _ = io::stderr().lock().write_all(&diagnostics);
        }
        products
    }
}
