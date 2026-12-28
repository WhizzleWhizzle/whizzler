//! A private rustc dependency graph for each (unit, crate type). Cargo's
//! graph and the host bindings are fixed for the life of this Build. Keep
//! at most the last successful artifact of each kind outside rustc's cache.
use super::{Build, Files, Patch, Timing, write_tree};
use crate::{
    hotedit::recipe::SourceStamp, pool::berth::inode_stamp, rustcwrap::depinfo::read_depinfo,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    thread,
};

#[derive(Default)]
pub(super) struct Outputs(BTreeMap<(usize, bool), Product>);

impl Outputs {
    pub(super) fn discard(&mut self, revision: usize) {
        self.0.retain(|_, p| p.revision != revision);
    }
}

struct Job {
    key: (usize, bool),
    cmd: Command,
    file: PathBuf,
    depinfo: PathBuf,
    dependencies: Dependencies,
}

fn compiler(program: &std::ffi::OsStr, dir: &Path) -> Command {
    let mut cmd = Command::new(program);
    crate::envplan::user_child_env().apply(&mut cmd);
    cmd.current_dir(dir).stdin(Stdio::null());
    cmd
}

impl Job {
    fn run_image(&mut self, link_args: &[String]) -> io::Result<Output> {
        if link_args.is_empty() {
            return self.cmd.output();
        }
        let original = self.cmd.get_args().len();
        if let Ok(output) = self.cmd.args(link_args).output()
            && output.status.success()
        {
            return Ok(output);
        }
        // A stale linker path or an incompatible SDK must not lose a
        // replacement. Retry the original invocation, including diagnostics.
        let dir = self.cmd.get_current_dir().expect("private compiler cwd");
        compiler(self.cmd.get_program(), dir)
            .args(self.cmd.get_args().take(original))
            .output()
    }
}

#[test]
fn image_link_retry_preserves_original_arguments_and_diagnostics() {
    let mut cmd = compiler("/bin/sh".as_ref(), Path::new("/"));
    cmd.args([
        "-c",
        r#"if [ "$#" -gt 1 ]; then echo "bad linker" >&2; exit 1; fi
           printf "%s" "$1" >&2"#,
        "rustc",
        "source with spaces.rs",
    ]);
    let mut job = Job {
        key: (0, true),
        cmd,
        file: PathBuf::new(),
        depinfo: PathBuf::new(),
        dependencies: Dependencies {
            revisions: Vec::new(),
            registry_only: None,
        },
    };
    let result = job.run_image(&["-Clinker=missing".into()]).unwrap();
    assert!(result.status.success());
    assert_eq!(result.stderr, b"source with spaces.rs");
}

struct Batch<'a> {
    revision: usize,
    timing: &'a mut Timing,
    diagnostics: &'a mut Vec<u8>,
    images: Vec<Job>,
}

#[derive(PartialEq)]
struct Dependencies {
    revisions: Vec<usize>,
    // The same unit can switch between a full graph and a standalone
    // replacement. An artifact is valid only with the same extern aliases.
    registry_only: Option<BTreeSet<String>>,
}

struct Product {
    revision: usize,
    checked: usize,
    dependencies: Dependencies,
    inputs: BTreeMap<PathBuf, SourceStamp>,
    artifact: String,
}

impl Product {
    fn current(&self, file: &Path, dependencies: &Dependencies) -> bool {
        &self.dependencies == dependencies
            && self.artifact == inode_stamp(file)
            && self.inputs.iter().all(|(path, stamp)| stamp.matches(path))
    }

    fn record(
        revision: usize,
        dependencies: Dependencies,
        dir: &Path,
        root: &Path,
        depinfo: &Path,
        file: &Path,
    ) -> io::Result<Self> {
        let facts = read_depinfo(&fs::read_to_string(depinfo)?);
        let mut inputs = BTreeMap::new();
        for source in facts.inputs {
            let path = dir.join(source);
            let stamp = SourceStamp::of(&path).ok_or_else(|| {
                io::Error::other(format!("missing native input {}", path.display()))
            })?;
            inputs.insert(path, stamp);
        }
        // Guest source should only use the prepared files. In particular,
        // reject compile-time environment reads not supplied by this driver.
        if !inputs.contains_key(&dir.join(root)) || !facts.env_deps.is_empty() {
            return Err(io::Error::other("unsupported native compiler inputs"));
        }
        Ok(Self {
            revision,
            checked: revision,
            dependencies,
            inputs,
            artifact: inode_stamp(file),
        })
    }
}

impl Build {
    pub(super) fn write_sources(&self, sources: &mut Files) -> io::Result<()> {
        for unit in &self.units {
            if !sources.contains_key(&unit.root) {
                continue;
            }
            let text = sources.edit(&unit.root)?;
            text.extend_from_slice(b"\nextern crate wz_native_guest as __wz;\n");
            if !self.layout.counters.is_empty() {
                // A library may be built both ways in the same revision.
                // Keep a single source tree, and export the binding only on
                // the outermost image. Use a session-private cfg name.
                text.extend_from_slice(
                    format!(
                        r#"
#[cfg(wz_image_{0})]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_{0}_bind(
    ptrs: *const *mut ::std::primitive::usize, len: ::std::primitive::usize,
) -> ::std::primitive::bool {{
    unsafe {{ crate::__wz::counters::bind::<{1}>(ptrs, len) }}
}}
"#,
                        self.key,
                        self.layout.counters.len()
                    )
                    .as_bytes(),
                );
            }
        }
        // The extracted definitions in an untouched crate can change when
        // an edited caller starts or stops referencing a helper. Compare
        // the actual compiler inputs, including that change in reachability.
        let dir = self.root.join("code");
        let mut changed = Files::new();
        for path in sources.keys() {
            let bytes = sources.read(path)?;
            if fs::read(dir.join(path)).as_ref().ok() != Some(&bytes) {
                changed.insert(path.clone(), bytes);
            }
        }
        write_tree(&dir, &changed)
    }

    pub(super) fn link_images(
        &mut self,
        patch: &Patch,
        revision: usize,
        timing: &mut Timing,
        diagnostics: &mut Vec<u8>,
    ) -> io::Result<Vec<PathBuf>> {
        timing.enter("link_setup");
        let mut batch = Batch {
            revision,
            timing,
            diagnostics,
            images: Vec::new(),
        };
        let mut files = Vec::with_capacity(patch.groups.len());
        for &unit in patch.groups.keys() {
            files.push(self.link(unit, true, patch.registry_only.get(&unit), &mut batch)?);
        }
        // All shared rlibs are complete. Only the final cdylibs remain,
        // with disjoint dep-info, incremental caches and link destinations.
        // Bound parallelism even for a patch reaching hundreds of crates.
        let mut images = batch.images.into_iter();
        while let Some(mut first) = images.next() {
            let link_args = &self.image_link_args;
            batch.timing.enter("rustc_cdylib");
            if let Some(mut second) = images.next() {
                let (a, b) = thread::scope(|scope| -> io::Result<_> {
                    let worker = thread::Builder::new()
                        .spawn_scoped(scope, || second.run_image(link_args))?;
                    let a = first.run_image(link_args);
                    let b = worker
                        .join()
                        .map_err(|_| io::Error::other("native link worker failed"))?;
                    Ok((a, b))
                })?;
                batch.timing.enter("link_setup");
                self.record(first, a?, revision, batch.diagnostics)?;
                self.record(second, b?, revision, batch.diagnostics)?;
            } else {
                let output = first.run_image(link_args)?;
                batch.timing.enter("link_setup");
                self.record(first, output, revision, batch.diagnostics)?;
            }
        }
        Ok(files)
    }

    fn link(
        &mut self,
        index: usize,
        image: bool,
        registry_only: Option<&BTreeSet<String>>,
        batch: &mut Batch<'_>,
    ) -> io::Result<PathBuf> {
        let revision = batch.revision;
        let key = (index, image);
        let kind = if image { "cdylib" } else { "rlib" };
        let name = format!("wz_unit_{index}");
        let prefix = if image {
            std::env::consts::DLL_PREFIX
        } else {
            "lib"
        };
        let ext = if image {
            std::env::consts::DLL_EXTENSION
        } else {
            "rlib"
        };
        let out = self.root.join(kind);
        let file = out.join(format!("{prefix}{name}.{ext}"));
        if self
            .outputs
            .0
            .get(&key)
            .is_some_and(|p| p.checked == revision)
        {
            return Ok(file);
        }

        let mut deps = Dependencies {
            revisions: Vec::new(),
            registry_only: registry_only.cloned(),
        };
        let mut externs = Vec::new();
        let local = if registry_only.is_some() {
            Vec::new()
        } else {
            self.units[index].deps.clone()
        };
        for (alias, dep) in local {
            let path = self.link(dep, false, None, batch)?;
            externs.push(format!("{alias}={}", path.display()));
            // Propagate every rebuilt dependency through the closure, even
            // if a parent's own inputs and exported types are unchanged.
            deps.revisions.push(self.outputs.0[&(dep, false)].revision);
        }
        if let Some(product) = self.outputs.0.get_mut(&key)
            && product.current(&file, &deps)
        {
            product.checked = revision;
            return Ok(file);
        }
        // A failed compiler or link may truncate a previous product. Never
        // allow the next save to hit that entry, including after an undo.
        self.outputs.0.remove(&key);
        fs::create_dir_all(&out)?;
        let depinfo = out.join(format!("{name}.d"));
        let unit = &self.units[index];
        let dir = self.root.join("code");
        let mut cmd = compiler(self.tc.rustc.as_os_str(), &dir);
        cmd.args([
            "--extern",
            "wz_native_guest=../guest/libwz_native_guest.rlib",
            "-L",
            "dependency=../guest",
        ]);
        if registry_only.is_none() {
            cmd.args(["-L", "dependency=../rlib"]);
        }
        for ext in externs {
            cmd.arg("--extern").arg(ext);
        }
        let mut flags = unit.flags.iter();
        while let Some(flag) = flags.next() {
            if flag == "--extern" {
                let ext = flags
                    .next()
                    .ok_or_else(|| io::Error::other("missing native dependency"))?;
                if registry_only.is_none_or(|allowed| {
                    ext.split_once('=')
                        .is_some_and(|(name, _)| allowed.contains(name))
                }) {
                    cmd.arg(flag).arg(ext);
                }
            } else {
                cmd.arg(flag);
            }
        }
        cmd.args([
            "--crate-name",
            &name,
            "--crate-type",
            kind,
            "--edition",
            &unit.edition,
            "-Awarnings",
            "-Cpanic=unwind",
        ])
        .arg(format!("-Cincremental=../incremental/{index}-{kind}"))
        .arg(format!(
            "--emit=dep-info={},link={}",
            depinfo.display(),
            file.display()
        ))
        .arg(&unit.root);
        if image {
            cmd.arg("--cfg").arg(format!("wz_image_{}", self.key));
        }
        let mut job = Job {
            key,
            cmd,
            file: file.clone(),
            depinfo,
            dependencies: deps,
        };
        if image {
            batch.images.push(job);
        } else {
            // Parents need the actual product revision as well as the path.
            batch.timing.enter("rustc_rlib");
            let output = job.cmd.output()?;
            batch.timing.enter("link_setup");
            self.record(job, output, revision, batch.diagnostics)?;
        }
        Ok(file)
    }

    fn record(
        &mut self,
        job: Job,
        output: Output,
        revision: usize,
        diagnostics: &mut Vec<u8>,
    ) -> io::Result<()> {
        diagnostics.extend_from_slice(&output.stderr);
        let root = &self.units[job.key.0].root;
        if !output.status.success() {
            return Err(io::Error::other(format!(
                "{} needs code outside the isolated native functions",
                root.display()
            )));
        }
        let product = Product::record(
            revision,
            job.dependencies,
            &self.root.join("code"),
            root,
            &job.depinfo,
            &job.file,
        )?;
        self.outputs.0.insert(job.key, product);
        Ok(())
    }
}
