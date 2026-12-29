//! Freeze direct library recipes once, alongside the mounted executable.
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use super::PatchBase;
use crate::hotedit::recipe::{Recipe, extern_stamps, recipe_path};
use crate::rustcwrap::invocation::read_rustc_line;
use crate::splice::image::sidecar;
use whizzler_depot::{InodeStamp, artifact_stamp_if_file};

#[derive(Debug)]
pub(super) struct Libraries {
    exe_sources: HashSet<PathBuf>,
    direct: Vec<Candidate>,
}

#[derive(Debug)]
struct Candidate {
    recipe: Recipe,
    pin: Option<Pin>,
}

#[derive(Debug)]
struct Pin {
    home: PathBuf,
    abi: PathBuf,
    files: Vec<(PathBuf, InodeStamp)>,
}

pub(super) struct Replay<'a> {
    pub(super) recipe: &'a Recipe,
    pub(super) abi: &'a Path,
    pin: &'a Pin,
    sources: Vec<(&'a Path, InodeStamp)>,
}

impl Libraries {
    /// Call only at mount, while the executable's PatchBase is valid.
    pub(super) fn pin(exe: &Recipe) -> Option<Self> {
        let line = read_rustc_line(exe.argv.clone())?;
        if !exe.exe || !line.yields_exe() || !live(exe)
            || line.opt_level().is_some_and(|opt| opt != "0")
            || extern_stamps(&line, &exe.cwd)? != exe.extern_stamps
        {
            return None;
        }
        let mut direct = Vec::new();
        for (path, stamp) in &exe.extern_stamps {
            if path.extension().is_none_or(|ext| ext != "rlib") {
                continue;
            }
            if let Some(recipe) = Recipe::read(&recipe_path(path)) {
                // Even an unusable recipe can make ownership ambiguous.
                let pin = Pin::new(exe, line.target.as_deref(), path, stamp, &recipe);
                direct.push(Candidate { recipe, pin });
            }
        }
        Some(Self { exe_sources: exe.base_stamps.keys().cloned().collect(), direct })
    }

    /// Pass the cumulative replay set. Ok(None) selects the executable.
    pub(super) fn select(&self, paths: &[PathBuf]) -> Result<Option<Replay<'_>>, &'static str> {
        let mut owners = self.direct.iter().filter(|candidate| {
            paths.iter().any(|p| candidate.recipe.base_stamps.contains_key(p))
        });
        let Some(owner) = owners.next() else {
            if paths.is_empty() || !paths.iter().all(|p| self.exe_sources.contains(p)) {
                return Err("unknown live patch source");
            }
            return Ok(None);
        };
        let recipe = &owner.recipe;
        let pin = owner.pin.as_ref().ok_or("unverified library baseline")?;
        if owners.next().is_some()
            || paths.iter().any(|p| {
                self.exe_sources.contains(p)
                    || !recipe.base_stamps.contains_key(p)
                    || p.extension().is_none_or(|ext| ext != "rs")
                    || p.ends_with("build.rs")
                    || !inside(p, &pin.home)
            })
        {
            return Err("mixed or ambiguous library sources");
        }
        let mut sources = Vec::with_capacity(recipe.base_stamps.len());
        for (path, baseline) in &recipe.base_stamps {
            let stamp = PatchBase::stamp(path).ok_or("missing library input")?;
            if !paths.contains(path) && !baseline.matches(path) {
                return Err("unreported library input change");
            }
            sources.push((path.as_path(), stamp));
        }
        let replay = Replay { recipe, abi: &pin.abi, pin, sources };
        if !replay.intact() {
            return Err("library inputs changed");
        }
        Ok(Some(replay))
    }
}

fn live(recipe: &Recipe) -> bool {
    recipe.envs.iter().any(|(k, v)| k == "WHIZZLER_LIVE_DISPATCH" && wz_runtime::keyword_flag_is_on(v))
}

fn inside(path: &Path, root: &Path) -> bool {
    path.canonicalize().is_ok_and(|p| p.starts_with(root))
}

impl Pin {
    fn new(exe: &Recipe, target: Option<&str>, path: &Path, stamp: &str, lib: &Recipe) -> Option<Self> {
        let top = exe.tree_top.as_deref()?;
        let home = lib.pkg_home.as_deref()?.canonicalize().ok()?;
        let engine = exe.engine_id()?;
        let plugin = exe.plugin()?;
        let line = read_rustc_line(lib.argv.clone())?;
        let root = lib.cwd.join(line.input.as_ref()?);
        if lib.exe || lib.rlib != path || lib.rlib_stamp != stamp
            || !lib.cwd.is_absolute() || !path.is_absolute()
            || lib.tree_top != exe.tree_top || !top.is_absolute()
            || !home.starts_with(top.canonicalize().ok()?)
            || !inside(&root, &home) || !lib.base_stamps.contains_key(&root)
            || lib.rustc != exe.rustc || engine.is_empty() || lib.engine_id()? != engine
            || !plugin.is_absolute() || lib.plugin()? != plugin
            || line.target.as_deref() != target || !live(lib)
            || !line.only_rlib() || line.test_harness || line.out_file.is_some()
            || line.opt_level().is_some_and(|opt| opt != "0")
            || line.crate_name.as_deref()? != lib.krate.as_str()
            || lib.cwd.join(line.rlib_target()?) != path
        {
            return None;
        }
        let abi = sidecar(path, "whizzler-abi");
        let mut files = Vec::with_capacity(2 + lib.extern_stamps.len());
        for file in [path, abi.as_path()].into_iter().chain(lib.extern_stamps.keys().map(PathBuf::as_path)) {
            files.push((file.to_owned(), PatchBase::stamp(file)?));
        }
        if artifact_stamp_if_file(path)? != stamp || artifact_stamp_if_file(&abi)? != lib.abi_stamp
            || extern_stamps(&line, &lib.cwd)? != lib.extern_stamps
            || lib.extern_stamps.iter().any(|(p, s)| artifact_stamp_if_file(p).as_ref() != Some(s))
            || !lib.base_stamps.iter().all(|(p, s)| s.matches(p))
            || !files.iter().all(|(p, s)| PatchBase::stamp(p) == Some(*s))
        {
            return None;
        }
        Some(Self { home, abi, files })
    }
}

impl Replay<'_> {
    /// Recheck after compilation, before publication, along with PatchBase.
    pub(super) fn intact(&self) -> bool {
        self.pin.files.iter().all(|(p, s)| PatchBase::stamp(p) == Some(*s))
            && self.sources.iter().all(|(p, s)| PatchBase::stamp(p) == Some(*s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::envplan::names;
    use crate::hotedit::recipe::SourceStamp;
    use std::fs;
    use std::slice::from_ref;

    fn fixture(tag: &str) -> (PathBuf, Recipe, Recipe) {
        let dir = crate::chores::burrow::scratch_den(tag);
        let path = dir.join("libmath-1.rlib");
        let abi = sidecar(&path, "whizzler-abi");
        fs::create_dir_all(abi.parent().unwrap()).unwrap();
        for file in ["libmath-1.rlib", "libinner.rlib", "lib.rs", "main.rs", "data"] {
            fs::write(dir.join(file), file).unwrap();
        }
        fs::write(&abi, "abi").unwrap();
        let mut lib = Recipe::parse(&serde_json::json!({
            "recipe": 1, "exe": false, "crate": "math", "setup_print": "",
            "cwd": dir, "tree_top": dir, "pkg_home": dir, "rustc": "rustc",
            "rlib": path, "rlib_stamp": whizzler_depot::artifact_stamp(&path),
            "abi_stamp": whizzler_depot::artifact_stamp(&abi),
            "envs": [[names::GEN_ENGINE, "wz"], ["WHIZZLER_LIVE_DISPATCH", "1"]],
            "env_deps": [], "argv": [], "base_stamps": {}
        }).to_string()).unwrap();
        let mut exe = lib.clone();
        exe.exe = true;
        exe.krate = "app".into();
        exe.rlib = dir.join("app");
        for (r, args, source) in [
            (&mut lib, "--crate-type lib --crate-name math --out-dir . -Cextra-filename=-1 --extern inner=libinner.rlib", "lib.rs"),
            (&mut exe, "--crate-type bin --crate-name app --extern renamed=libmath-1.rlib", "main.rs"),
        ] {
            r.argv = args.split_whitespace().map(str::to_owned).collect();
            r.argv.extend(["-Zcodegen-backend=/wz".to_owned(), source.to_owned()]);
            let line = read_rustc_line(r.argv.clone()).unwrap();
            r.extern_stamps = extern_stamps(&line, &dir).unwrap();
            let p = dir.join(source);
            r.base_stamps.insert(p.clone(), SourceStamp::of(&p).unwrap());
        }
        let data = dir.join("data");
        lib.base_stamps.insert(data.clone(), SourceStamp::of(&data).unwrap());
        lib.write().unwrap();
        (dir, exe, lib)
    }

    #[test]
    fn selects_only_recorded_paths_and_retains_mounted_recipe() {
        let (dir, mut exe, lib) = fixture("live-owner");
        let src = dir.join("lib.rs");
        let main = dir.join("main.rs");
        let owners = Libraries::pin(&exe).unwrap();
        assert!(owners.select(from_ref(&main)).unwrap().is_none());
        assert!(owners.select(&[main, src.clone()]).is_err());
        assert!(owners.select(&[dir.join("other/lib.rs")]).is_err());
        let mut ambiguous = Libraries::pin(&exe).unwrap();
        ambiguous.direct.push(Candidate { recipe: lib.clone(), pin: None });
        assert!(ambiguous.select(from_ref(&src)).is_err());
        exe.base_stamps.insert(src.clone(), lib.base_stamps[&src]);
        assert!(Libraries::pin(&exe).unwrap().select(from_ref(&src)).is_err());
        fs::remove_file(recipe_path(&lib.rlib)).unwrap();
        fs::write(&src, "edited").unwrap();
        let replay = owners.select(from_ref(&src)).unwrap().unwrap();
        assert_eq!(replay.recipe, &lib);
        assert_eq!(replay.abi, sidecar(&lib.rlib, "whizzler-abi").as_path());
        fs::write(&src, "edited again").unwrap();
        assert!(!replay.intact());
        fs::write(dir.join("data"), "unreported").unwrap();
        assert!(owners.select(from_ref(&src)).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_incompatible_or_stale_library_evidence_at_mount() {
        let (dir, exe, lib) = fixture("live-owner-stale");
        let rejected = || Libraries::pin(&exe).unwrap().select(&[dir.join("lib.rs")]).is_err();
        let mutations: [fn(&mut Recipe); 8] = [
            |r| r.envs[0].1.clear(),
            |r| r.argv.retain(|a| !a.starts_with("-Z")),
            |r| r.extern_stamps.clear(),
            |r| r.tree_top = None,
            |r| r.rlib_stamp.clear(),
            |r| r.argv.push("--test".into()),
            |r| r.envs[1].1 = "0".into(),
            |r| r.argv.push("-Cextra-filename=-2".into()),
        ];
        for mutate in mutations {
            let mut bad = lib.clone();
            mutate(&mut bad);
            bad.write().unwrap();
            assert!(rejected());
        }
        lib.write().unwrap();
        fs::write(dir.join("lib.rs"), "changed before mount").unwrap();
        assert!(rejected());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn checks_artifacts_on_both_sides_of_replay() {
        for file in ["libmath-1.rlib", "libinner.rlib", "abi"] {
            let (dir, exe, lib) = fixture("live-owner-artifacts");
            let owners = Libraries::pin(&exe).unwrap();
            let paths = [dir.join("lib.rs")];
            let replay = owners.select(&paths).unwrap().unwrap();
            let path = if file == "abi" { replay.abi.to_owned() } else { dir.join(file) };
            fs::write(&path, "different artifact").unwrap();
            assert!(!replay.intact());
            assert!(owners.select(&paths).is_err());
            if path == lib.rlib {
                assert!(Libraries::pin(&exe).is_none());
            } else {
                assert!(Libraries::pin(&exe).unwrap().select(&paths).is_err());
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }
}
