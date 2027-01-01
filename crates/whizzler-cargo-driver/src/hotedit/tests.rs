//! Fast-edit preconditions (every skip and miss reason) and the baseline policy of
//! pool requests, on a hand-built `target/debug` with recipes, records and snapshots.

use super::*;
use std::collections::BTreeMap;
use std::ffi::OsString;

use crate::envplan::knobs::Knobs;
use crate::splice::image::{LinkedRlib, keep_snapshot};
use crate::voice::Voice;

const HOST: &str = "aarch64-apple-darwin";

struct Tree {
    root: PathBuf,
    ws: PathBuf,
    shelf: PathBuf,
    delta_dir: PathBuf,
    rlib: PathBuf,
    exe: PathBuf,
    lib_rs: PathBuf,
    main_rs: PathBuf,
}

impl Tree {
    fn new(tag: &str) -> Tree {
        let root = std::env::temp_dir().join(format!("wzhot-{tag}-{}", std::process::id()));
        std::fs::remove_dir_all(&root).ok();
        let ws = root.join("ws");
        let shelf = ws.join("target").join("debug");
        let lay = |file: PathBuf, body: &[u8]| -> PathBuf {
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(&file, body).unwrap();
            file
        };
        lay(ws.join("Cargo.toml"), b"[package]\nname = \"gear\"\n");
        let lib_rs = lay(ws.join("src/lib.rs"), b"pub fn v() -> u32 { 1 }\n");
        let main_rs = lay(ws.join("src/main.rs"), b"fn main() {}\n");
        let rlib = lay(shelf.join("deps/libgear-1.rlib"), b"rlib");
        let exe = lay(shelf.join(format!("deps/app-2{}", std::env::consts::EXE_SUFFIX)), b"exe");
        let uplifted = shelf.join(format!("app{}", std::env::consts::EXE_SUFFIX));
        std::fs::hard_link(&exe, uplifted).unwrap();
        let delta_dir = shelf.join(".whizzler-delta");
        Tree { root, ws, shelf, delta_dir, rlib, exe, lib_rs, main_rs }
    }

    fn ctx(&self, knobs: Knobs) -> Ctx {
        Ctx { voice: Voice::for_stderr(), knobs, home: self.root.join("home"), cwd: self.ws.clone(), self_exe: PathBuf::from("/x/whizzler"), toolchain_arg: None }
    }

    fn plan(&self) -> BuildPlan {
        BuildPlan {
            ctx_cwd: self.ws.clone(),
            cargo: PathBuf::from("cargo"),
            rustc: PathBuf::from("rustc"),
            toolchain: "nightly".into(),
            compiler_banner: String::new(),
            host: HOST.into(),
            targets: vec![HOST.into()],
            profile: "dev".into(),
            yard: self.ws.join("target"),
            shelf: self.shelf.clone(),
            yard_is_scratch: false,
            setup_print: "cfg-1".into(),
            engine_id: "whizzler:1".into(),
            plugin: Some(PathBuf::from("/p/librustc_codegen_whizzler_v2.dylib")),
            nightly_ok: true,
            cargo_words: vec![OsString::from("build"), OsString::from("-j8")],
            subcommand: "build".into(),
            env: ConductorEnv::seeded_with([
                (OsString::from(names::TREE_TOP), self.ws.clone().into_os_string()),
                (OsString::from("GEAR_MODE"), OsString::from("fast")),
            ]),
            depot: Some(whizzler_depot::Depot::at(self.root.join("depot"))),
        }
    }

    /// What `note_build` would have recorded after a successful build: the library
    /// `gear` reading `sources`, the executable `app` reading them (Cargo's dep-info of an
    /// executable lists its dependencies' files) and `src/main.rs`, plus `more`.
    fn record_build_with(&self, sources: &[&Path], more: &[(GearRole, &str, PathBuf, Vec<&Path>)], pinned: &[&Path], open: &[&Path]) {
        let plan = self.plan();
        let mut all: Vec<PathBuf> = sources.iter().map(|p| p.to_path_buf()).collect();
        all.push(self.main_rs.clone());
        for (_, _, _, extra) in more {
            all.extend(extra.iter().map(|p| p.to_path_buf()));
        }
        all.sort();
        all.dedup();
        let at = |p: &Path| all.iter().position(|q| q == p).unwrap();
        let mut gears = vec![
            HotGear { role: GearRole::Lib, name: "gear".into(), outputs: vec![self.rlib.clone()], inputs: sources.iter().map(|p| at(p)).collect() },
            HotGear { role: GearRole::Bin, name: "app".into(), outputs: vec![self.uplift()], inputs: sources.iter().map(|p| at(p)).chain([at(&self.main_rs)]).collect() },
        ];
        for (role, name, output, extra) in more {
            gears.push(HotGear { role: *role, name: name.to_string(), outputs: vec![output.clone()], inputs: extra.iter().map(|p| at(p)).collect() });
        }
        let mut pins = vec![self.ws.join("Cargo.toml"), self.ws.join("Cargo.lock")];
        pins.extend(pinned.iter().map(|p| p.to_path_buf()));
        HotState {
            shape: "shape-1".into(),
            cwd: self.ws.clone(),
            cargo_words: state::words_without_jobs(&plan.cargo_words),
            sources: all.iter().map(|f| (f.clone(), SourceStamp::of(f))).collect(),
            pinned: pins.iter().map(|f| (f.clone(), SourceStamp::of(f))).collect(),
            gears,
            open_packages: open.iter().map(|p| p.to_path_buf()).collect(),
            open_scripts: Vec::new(),
            env_seen: vec![("GEAR_MODE".into(), Some("fast".into()))],
            test_harnesses: Vec::new(), has_doctests: false,
        }
        .write(&self.delta_dir)
        .unwrap();
    }

    fn record_build(&self) {
        self.record_build_with(&[&self.lib_rs], &[], &[], &[]);
    }

    fn uplift(&self) -> PathBuf {
        self.shelf.join(format!("app{}", std::env::consts::EXE_SUFFIX))
    }

    /// The library's baseline: its recipe with the current source stamps and ABI.
    fn record_baseline(&self, name: &str, rlib: &Path, sources: &[&Path]) {
        self.record_recipe(name, rlib, sources, false);
    }

    /// The executable's own baseline: the recipe of `app`, keyed by Cargo's deps copy.
    fn record_exe_baseline(&self) {
        self.record_recipe("app", &self.exe, &[&self.main_rs], true);
    }

    fn record_recipe(&self, name: &str, rlib: &Path, sources: &[&Path], exe: bool) {
        let abi = sidecar(rlib, "whizzler-abi");
        std::fs::create_dir_all(abi.parent().unwrap()).unwrap();
        std::fs::write(&abi, b"abi").unwrap();
        let base_stamps: BTreeMap<PathBuf, SourceStamp> = sources.iter().map(|p| (p.to_path_buf(), SourceStamp::of(p).unwrap())).collect();
        let mut macro_hashes = BTreeMap::new();
        for p in sources {
            if p.extension().is_some_and(|e| e == "rs")
                && let Ok(src) = std::fs::read_to_string(p)
                && let Ok(Some(digest)) = modweb::macro_definitions_digest(&src)
            {
                macro_hashes.insert(p.to_path_buf(), digest);
            }
        }
        Recipe {
            rlib: rlib.to_path_buf(),
            depinfo: None,
            cwd: self.ws.clone(),
            rustc: PathBuf::from("rustc"),
            argv: vec!["--crate-name".into(), name.into(), sources[0].display().to_string()],
            envs: vec![],
            pkg_home: Some(self.ws.clone()),
            tree_top: Some(self.ws.clone()),
            setup_print: "cfg-1".into(),
            base_stamps,
            krate: name.into(),
            exe,
            rlib_stamp: artifact_stamp(rlib),
            abi_stamp: artifact_stamp(&abi),
            env_deps: vec![("GEAR_MODE".into(), Some("fast".into()))],
            macro_hashes,
            metadata_copy: None,
            extern_stamps: BTreeMap::new(), extern_digests: BTreeMap::new(),
        }
        .write()
        .unwrap();
        // The plugin's record of the baseline: every source a module file.
        let modules: Vec<&Path> = sources.to_vec();
        write_input_record(rlib, &modules, &[]);
    }

    /// The executable's last real link: snapshot, manifest, record and its own baseline.
    fn record_link(&self, target: Option<&str>) {
        self.record_exe_baseline();
        let links = ImageLinks {
            output: self.exe.clone(),
            statics: "s".into(),
            objects: vec![],
            rlibs: vec![LinkedRlib { path: self.rlib.clone(), stamp: artifact_stamp(&self.rlib), digest: None }],
            cold_compile: false,
            snap_stamp: String::new(),
        };
        keep_snapshot(&ImageDir::of(&self.exe), &self.exe, links).unwrap();
        SpliceTicket {
            output: self.exe.clone(),
            rlibs: vec![self.rlib.clone()],
            prev_bin: ImageDir::of(&self.exe).snap,
            prep_bin: None,
            target: target.map(str::to_string),
            setup: "cfg-1".into(),
            stamp: artifact_stamp(&self.exe),
        }
        .write()
        .unwrap();
    }

    fn touch(&self, path: &Path, text: &str) {
        std::thread::sleep(std::time::Duration::from_millis(5));
        std::fs::write(path, text).unwrap();
    }

    fn verdict(&self, ctx: &Ctx, plan: &BuildPlan) -> Result<Preflight, Holdback> {
        self.verdict_shaped(ctx, plan, "shape-1")
    }

    fn verdict_shaped(&self, ctx: &Ctx, plan: &BuildPlan, shape: &str) -> Result<Preflight, Holdback> {
        let cue = HotCue { shape: Some(shape.to_string()), started: SystemTime::now() };
        preflight(ctx, plan, &cue, &self.delta_dir)
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn skip(why: &str) -> Holdback {
    Holdback::Skip(why.to_string())
}

/// What the plugin writes with a baseline: its module files and file dep-info set.
fn write_input_record(artifact: &Path, modules: &[&Path], reads: &[&Path]) {
    let reads: Vec<(&str, &Path)> = reads.iter().map(|r| ("print", *r)).collect();
    let text = modweb::sealed(modules, &reads);
    let path = sidecar(artifact, modweb::INPUTS_SUFFIX);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn miss(why: &str) -> Holdback {
    Holdback::Miss(why.to_string())
}

fn holdback(r: Result<Preflight, Holdback>) -> Holdback {
    match r {
        Err(why) => why,
        Ok(_) => panic!("expected fast edit to stand aside"),
    }
}

#[test]
fn hotedit_skips_say_why() {
    let tree = Tree::new("skips");
    let plain = tree.ctx(Knobs::default());
    let off = tree.ctx(Knobs { hotedit_off: true, ..Knobs::default() });
    assert_eq!(holdback(tree.verdict(&off, &tree.plan())), skip("turned off"));
    // With the pool off no worker may start, and every delta compile needs one.
    let pool_off = tree.ctx(Knobs { pool_off: true, ..Knobs::default() });
    assert_eq!(holdback(tree.verdict(&pool_off, &tree.plan())), skip("WHIZZLER_POOL_OFF is set"));

    let mut plan = tree.plan();
    plan.subcommand = "install".into();
    assert_eq!(holdback(tree.verdict(&plain, &plan)), skip("not a build"));

    let mut plan = tree.plan();
    plan.depot = None;
    assert_eq!(holdback(tree.verdict(&plain, &plan)), skip("depot off"));

    let mut plan = tree.plan();
    plan.yard_is_scratch = true;
    assert_eq!(holdback(tree.verdict(&plain, &plan)), skip("temporary target dir"));

    for mode in ["0", "refresh"] {
        let mut plan = tree.plan();
        plan.env.set(names::DELTA, mode);
        assert_eq!(holdback(tree.verdict(&plain, &plan)), skip(&format!("WHIZZLER_DELTA={mode}")));
    }

    let mut plan = tree.plan();
    plan.profile = "release".into();
    assert_eq!(holdback(tree.verdict(&plain, &plan)), Holdback::Quiet);

    let mut plan = tree.plan();
    plan.host = "x86_64-apple-darwin".into();
    plan.targets = vec![plan.host.clone()];
    let splice_off = tree.ctx(Knobs { splice_off: true, ..Knobs::default() });
    assert_eq!(holdback(tree.verdict(&splice_off, &plan)), skip("turned off"), "x86-64 leaf needs the patch-linker knob too");
    for splice_host in [
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "aarch64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-linux-musl",
        "aarch64-unknown-linux-gnu",
        "aarch64-unknown-linux-musl",
    ] {
        assert_eq!(patch_route(splice_host), Some(PatchRoute::Splice), "{splice_host}");
        plan.host = splice_host.into();
        plan.targets = vec![plan.host.clone()];
        assert_ne!(holdback(tree.verdict(&splice_off, &plan)), skip("turned off"), "splice_off does not stop full splice host {splice_host}");
    }
    assert_eq!(patch_route("x86_64-apple-darwin"), Some(PatchRoute::Leaf));
}

#[test]
fn hotedit_misses_when_the_recorded_build_differs() {
    let tree = Tree::new("recorded");
    let ctx = tree.ctx(Knobs::default());
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("no previous build to patch"));

    tree.record_build();
    assert_eq!(holdback(tree.verdict_shaped(&ctx, &tree.plan(), "shape-2")), miss("configuration changed"), "RUSTFLAGS, profile env, config layers");
    let cue = HotCue { shape: None, started: SystemTime::now() };
    assert_eq!(holdback(preflight(&ctx, &tree.plan(), &cue, &tree.delta_dir)), miss("configuration changed"), "unreadable flag files");

    let mut plan = tree.plan();
    plan.cargo_words.push(OsString::from("--release"));
    assert_eq!(holdback(tree.verdict(&ctx, &plan)), miss("cargo arguments changed"));

    let mut plan = tree.plan();
    plan.cargo_words = vec![OsString::from("build"), OsString::from("-j2")];
    assert_eq!(holdback(tree.verdict(&ctx, &plan)), Holdback::Quiet, "-j is ignored and nothing changed");

    tree.touch(&tree.ws.join("Cargo.toml"), "[package]\nname = \"gear\"\nversion = \"0.2.0\"\n");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("Cargo.toml changed"));
}

#[test]
fn hotedit_misses_on_inputs_limits_baselines_and_snapshots() {
    let tree = Tree::new("inputs");
    let ctx = tree.ctx(Knobs::default());
    let notes = tree.ws.join("src/notes.txt");
    std::fs::write(&notes, "a").unwrap();
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs, &notes]);
    tree.record_build_with(&[&tree.lib_rs, &notes], &[], &[], &[]);
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), Holdback::Quiet, "no source changed");

    tree.touch(&notes, "b");
    let why = holdback(tree.verdict(&ctx, &tree.plan()));
    assert!(matches!(&why, Holdback::Miss(w) if w.starts_with("non-Rust input changed")), "{why:?}");
    std::fs::remove_file(&notes).unwrap();
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/notes.txt changed"), "a deleted input is a miss");

    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_build();
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 2 }\n");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/lib.rs changed in app, which has no fast-edit baseline"), "no link record");

    tree.record_link(None);
    assert_eq!(
        holdback(tree.verdict(&ctx, &tree.plan())),
        miss("src/lib.rs changed in app, which has no fast-edit baseline"),
        "an executable without a Cargo name is not patched"
    );
    tree.record_link(Some("app"));
    let ready = tree.verdict(&ctx, &tree.plan()).expect("every precondition holds");
    assert_eq!(ready.dirty.len(), 1);
    assert_eq!(ready.dirty[0].files, vec![tree.lib_rs.clone()]);
    assert_eq!(ready.affected.len(), 1);

    tree.touch(&tree.exe, "relinked by plain cargo");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("snapshot of app is stale or damaged"));
    tree.record_link(Some("app"));

    let mut plan = tree.plan();
    plan.env.set("GEAR_MODE", "slow");
    assert_eq!(holdback(tree.verdict(&ctx, &plan)), miss("environment variable GEAR_MODE changed"));

    std::fs::write(sidecar(&tree.rlib, "whizzler-abi"), b"another abi").unwrap();
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("delta refused: the baseline of gear is out of date"));
}

#[test]
fn hotedit_refuses_a_strayed_snapshot_and_frees_its_stale_rlibs() {
    let tree = Tree::new("strayed");
    let ctx = tree.ctx(Knobs::default());
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_build();
    tree.record_link(Some("app"));
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 2 }\n");
    assert!(tree.verdict(&ctx, &tree.plan()).is_ok());

    // An earlier fast patch left a live delta standing in for the rlib, then Cargo
    // recompiled the executable and the patch-linker put its own objects over the
    // snapshot: the snapshot no longer matches the executable's baseline.
    let delta = image::delta_sidecars(&tree.rlib);
    std::fs::write(&delta.object, b"delta").unwrap();
    std::fs::write(&delta.roots, "_gear_v\n").unwrap();
    let dir = ImageDir::of(&tree.exe);
    dir.note_strayed(true);
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("snapshot of app is stale or damaged"));
    // The Cargo run that follows compiles the stale rlib in full, so its link is real.
    assert!(!tree.rlib.exists() && !delta.object.exists() && !sidecar(&tree.rlib, "whizzler-abi").exists());

    // A real link clears the mark; a pure delta patch does too.
    dir.forget();
    assert!(!dir.has_strayed());
    dir.note_strayed(true);
    dir.note_strayed(false);
    assert!(!dir.has_strayed());
}

#[test]
fn hotedit_limits_dirty_crates() {
    let tree = Tree::new("limit");
    let ctx = tree.ctx(Knobs::default());
    let srcs: Vec<PathBuf> = (0..5).map(|i| tree.ws.join(format!("src/c{i}.rs"))).collect();
    let rlibs: Vec<PathBuf> = (0..5).map(|i| tree.shelf.join(format!("deps/libc{i}-1.rlib"))).collect();
    for i in 0..5 {
        std::fs::write(&srcs[i], "fn a() {}").unwrap();
        std::fs::write(&rlibs[i], b"rlib").unwrap();
        tree.record_baseline(&format!("c{i}"), &rlibs[i], &[&srcs[i]]);
    }
    let names: Vec<String> = (0..5).map(|i| format!("c{i}")).collect();
    let more: Vec<(GearRole, &str, PathBuf, Vec<&Path>)> = (0..5).map(|i| (GearRole::Lib, names[i].as_str(), rlibs[i].clone(), vec![srcs[i].as_path()])).collect();
    tree.record_build_with(&[&tree.lib_rs], &more, &[], &[]);
    for src in &srcs {
        tree.touch(src, "fn a() { }");
    }
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("5 crates changed (limit 4)"));
}

/// Blocker: a change the dirty crates do not recompile must never be patched over.
#[test]
fn hotedit_misses_changes_it_cannot_recompile() {
    let tree = Tree::new("exact");
    let ctx = tree.ctx(Knobs::default());
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));
    let extra = tree.ws.join("core/src/extra.rs");
    std::fs::create_dir_all(extra.parent().unwrap()).unwrap();
    std::fs::write(&extra, "pub fn x() {}").unwrap();
    let core_rlib = tree.shelf.join("deps/libcore_lib-9.rlib");
    std::fs::write(&core_rlib, b"restored from the depot").unwrap();
    let core = (GearRole::Lib, "core_lib", core_rlib.clone(), vec![extra.as_path()]);
    tree.record_build_with(&[&tree.lib_rs], std::slice::from_ref(&core), &[], &[]);
    tree.touch(&extra, "pub fn x() { let _ = 2; }");
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 3 }\n");
    assert_eq!(
        holdback(tree.verdict(&ctx, &tree.plan())),
        miss("core/src/extra.rs changed in core_lib, which has no fast-edit baseline"),
        "a library restored from the depot has no baseline"
    );

    // Read by a proc macro or a build script.
    let macro_src = tree.ws.join("macros/src/lib.rs");
    std::fs::create_dir_all(macro_src.parent().unwrap()).unwrap();
    std::fs::write(&macro_src, "x").unwrap();
    tree.record_build_with(&[&tree.lib_rs], &[(GearRole::Fixed, "gear_macros", tree.shelf.join("deps/libgear_macros-1.dylib"), vec![macro_src.as_path()])], &[], &[]);
    tree.touch(&macro_src, "y");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("macros/src/lib.rs is an input of gear_macros, which fast edit cannot patch"));

    // Another executable of the build reads the change itself but has no baseline.
    let other = tree.shelf.join(format!("other{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&other, b"exe").unwrap();
    tree.record_build_with(&[&tree.lib_rs], &[(GearRole::Bin, "other", other.clone(), vec![tree.lib_rs.as_path()])], &[], &[]);
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 4 }\n");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/lib.rs changed in other, which has no fast-edit baseline"));

    // The recorded crate alone: patched.
    tree.record_build();
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 5 }\n");
    let ready = tree.verdict(&ctx, &tree.plan()).expect("only the recorded crate changed");
    assert_eq!(ready.dirty.len(), 1);
}

/// Blocker (re-review): an executable whose own recipe is missing, empty or truncated
/// has no baseline; a change to its sources sends the whole build to Cargo even when a
/// library it shares with a patchable sibling changed too.
#[test]
fn hotedit_misses_when_a_binary_has_no_readable_recipe() {
    let tree = Tree::new("exerecipe");
    let ctx = tree.ctx(Knobs::default());
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));
    tree.record_build();
    tree.touch(&tree.main_rs, "fn main() { let _ = 1; }\n");
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 2 }\n");
    let ready = tree.verdict(&ctx, &tree.plan()).expect("both crates have baselines");
    assert_eq!(ready.dirty.len(), 2);

    let recipe = recipe_path(&tree.exe);
    for (how, bytes) in [("empty", &b""[..]), ("truncated", &b"{\"rlib\": \""[..])] {
        std::fs::write(&recipe, bytes).unwrap();
        assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/lib.rs changed in app, which has no fast-edit baseline"), "{how} recipe");
    }
    std::fs::remove_file(&recipe).unwrap();
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/lib.rs changed in app, which has no fast-edit baseline"), "missing recipe");

    // Its dep-info lists the library's files too: without its own baseline they cannot
    // be told from its own, so even a library-only change goes to Cargo.
    tree.record_build();
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 3 }\n");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/lib.rs changed in app, which has no fast-edit baseline"));
    tree.record_exe_baseline();
    assert_eq!(tree.verdict(&ctx, &tree.plan()).expect("only the library changed").dirty.len(), 1);
}

/// Blocker: inputs a full build sees (build-script watches, its whole package, the
/// variables it reads) all send the build to Cargo.
#[test]
fn hotedit_misses_on_build_script_inputs() {
    let tree = Tree::new("feeds");
    let ctx = tree.ctx(Knobs::default());
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));
    let watched = tree.ws.join("native/gear.c");
    std::fs::create_dir_all(watched.parent().unwrap()).unwrap();
    std::fs::write(&watched, "int g;").unwrap();
    tree.record_build_with(&[&tree.lib_rs], &[], &[&watched], &[]);
    tree.touch(&watched, "int g = 1;");
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 6 }\n");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("native/gear.c changed"), "rerun-if-changed");

    tree.record_build_with(&[&tree.lib_rs], &[], &[], &[&tree.ws]);
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 7 }\n");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/lib.rs changed and the build script of  reruns on any change"));

    tree.record_build();
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 8 }\n");
    let mut plan = tree.plan();
    plan.env.remove("GEAR_MODE");
    assert_eq!(holdback(tree.verdict(&ctx, &plan)), miss("environment variable GEAR_MODE changed"), "rerun-if-env-changed and env!");
}

fn rustc_words(tree: &Tree, crate_type: &str, extra: &[&str]) -> Vec<String> {
    let mut words: Vec<String> = ["--crate-name", "gear", "--edition=2021", "src/lib.rs", "--crate-type", crate_type, "--emit=dep-info,metadata,link", "-C", "extra-filename=-1", "--out-dir"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    words.push(tree.shelf.join("deps").display().to_string());
    words.extend(extra.iter().map(|s| s.to_string()));
    words
}

fn unit_env(tree: &Tree, fresh: bool) -> ConductorEnv {
    let mut env = ConductorEnv::seeded_with(std::iter::empty());
    env.set(names::TC_HOST, HOST);
    env.set(names::TREE_TOP, tree.ws.as_os_str());
    env.set(names::TREE_YARD, tree.ws.join("target").as_os_str());
    env.set(names::CARGO_MANIFEST_DIR, tree.ws.as_os_str());
    if fresh {
        env.set(names::TREE_FRESH, "1");
    }
    env
}

fn ask<'a>(tree: &'a Tree, args: &'a [String], env: &'a ConductorEnv) -> CompileAsk<'a> {
    CompileAsk {
        rustc: Path::new("rustc"),
        args,
        cwd: &tree.ws,
        env,
        engine_id: "whizzler:1",
        plugin: Path::new("/p/plugin"),
        affinity: "gear",
        delta_rlib: None,
        changed_files: &[],
        prune_untouched: false,
    }
}

#[test]
fn hotedit_shapes_workspace_rlibs_for_a_baseline() {
    let tree = Tree::new("shape-rlib");
    let args = rustc_words(&tree, "lib", &[]);
    let env = unit_env(&tree, true);
    let shaped = shape_request(&ask(&tree, &args, &env));
    assert_eq!(shaped.delta_rlib.as_deref(), Some(tree.rlib.as_path()));
    assert!(
        !shaped.args.iter().any(|a| a.starts_with("-Cincremental=")),
        "cold workspace rlibs skip -Cincremental overhead while still recording delta_rlib baselines"
    );

    let incremental = rustc_words(&tree, "lib", &["-C", "incremental=/w/inc"]);
    let warm = shape_request(&ask(&tree, &incremental, &unit_env(&tree, false)));
    assert_eq!(warm.delta_rlib.as_deref(), Some(tree.rlib.as_path()));
    assert_eq!(warm.args, incremental);

    let mut off = unit_env(&tree, true);
    off.set(names::DELTA, "0");
    assert_eq!(shape_request(&ask(&tree, &args, &off)).delta_rlib, None, "WHIZZLER_DELTA=0 never sends delta_rlib");

    let mut registry = unit_env(&tree, true);
    registry.set(names::CARGO_MANIFEST_DIR, tree.root.join("registry/gear-1.0").as_os_str());
    let shaped = shape_request(&ask(&tree, &args, &registry));
    assert_eq!((shaped.delta_rlib, shaped.args), (None, args.clone()), "dependencies outside the workspace are untouched");
}

#[test]
fn hotedit_compiles_in_full_when_a_non_source_input_moved() {
    let tree = Tree::new("shape-moved");
    let args = rustc_words(&tree, "lib", &["--cfg", "feature=\"x\""]);
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    let mut recipe = Recipe::read(&recipe_path(&tree.rlib)).unwrap();
    recipe.argv = args.clone();
    recipe.write().unwrap();
    let abi = sidecar(&tree.rlib, "whizzler-abi");

    // Same `env!` value and `--cfg` set: the baseline stays for a delta compile.
    let mut env = unit_env(&tree, false);
    env.set("GEAR_MODE", "fast");
    let incremental = |extra: &[&str]| {
        let mut words = args.clone();
        words.extend(extra.iter().map(|w| w.to_string()));
        words.extend(["-C".to_string(), "incremental=/w/inc".to_string()]);
        words
    };
    let kept = shape_request(&ask(&tree, &incremental(&[]), &env));
    assert_eq!(kept.delta_rlib.as_deref(), Some(tree.rlib.as_path()));
    assert!(abi.exists() && recipe_path(&tree.rlib).exists());

    // A build script changed the value `env!` reads: no file changed, yet the crate did.
    env.set("GEAR_MODE", "slow");
    let full = shape_request(&ask(&tree, &incremental(&[]), &env));
    assert_eq!(full.delta_rlib.as_deref(), Some(tree.rlib.as_path()), "the full compile writes the next baseline");
    assert!(!abi.exists() && !recipe_path(&tree.rlib).exists(), "no baseline: the plugin cannot stop at a delta");

    // A build script's new `--cfg` does the same.
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    let mut recipe = Recipe::read(&recipe_path(&tree.rlib)).unwrap();
    recipe.argv = args.clone();
    recipe.write().unwrap();
    env.set("GEAR_MODE", "fast");
    shape_request(&ask(&tree, &incremental(&["--cfg", "gear_fast"]), &env));
    assert!(!abi.exists(), "a new --cfg compiles in full");

    // A file `include_str!` or `include_bytes!` reads changed: same source, new code.
    let data = tree.ws.join("data.txt");
    std::fs::write(&data, "data-v1").unwrap();
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs, &data]);
    write_input_record(&tree.rlib, &[&tree.lib_rs], &[&data]);
    let mut recipe = Recipe::read(&recipe_path(&tree.rlib)).unwrap();
    recipe.argv = args.clone();
    recipe.write().unwrap();
    shape_request(&ask(&tree, &incremental(&[]), &env));
    assert!(abi.exists(), "nothing moved");
    tree.touch(&data, "data-v2");
    shape_request(&ask(&tree, &incremental(&[]), &env));
    assert!(!abi.exists() && !recipe_path(&tree.rlib).exists(), "an included file changed: compile in full");
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs, &data]);
    write_input_record(&tree.rlib, &[&tree.lib_rs], &[&data]);
    std::fs::remove_file(&data).unwrap();
    shape_request(&ask(&tree, &incremental(&[]), &env));
    assert!(!abi.exists(), "an included file is gone: compile in full");
}

/// A rebuilt dependency has another crate hash, which a restored rmeta would not name.
#[test]
fn hotedit_drops_the_baseline_when_any_extern_was_rebuilt() {
    for leaf in ["libdep-1.rmeta", "libdep-1.rlib", "libdep-1.dylib", "libdep-1.so", "dep-1.dll"] {
        let tree = Tree::new("shape-extern");
        let dep = tree.shelf.join("deps").join(leaf);
        std::fs::write(&dep, "dep-v1").unwrap();
        let named = format!("dep={}", dep.display());
        let args = rustc_words(&tree, "lib", &["--extern", &named, "-C", "incremental=/w/inc"]);
        tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
        let mut recipe = Recipe::read(&recipe_path(&tree.rlib)).unwrap();
        recipe.argv = args.clone();
        recipe.extern_stamps = recipe::extern_stamps(&read_rustc_line(args.clone()).unwrap(), &tree.ws).unwrap();
        recipe.write().unwrap();
        let abi = sidecar(&tree.rlib, "whizzler-abi");
        let mut env = unit_env(&tree, false);
        env.set("GEAR_MODE", "fast");

        shape_request(&ask(&tree, &args, &env));
        assert!(abi.exists(), "{leaf}: nothing moved");
        tree.touch(&dep, "dep-v2");
        shape_request(&ask(&tree, &args, &env));
        assert!(!abi.exists() && !recipe_path(&tree.rlib).exists(), "{leaf}: a rebuilt dependency compiles in full");
    }
}

#[test]
fn hotedit_shapes_executables_for_a_fresh_baseline() {
    let tree = Tree::new("shape-exe");
    let args = rustc_words(&tree, "bin", &[]);
    let exe = tree.shelf.join("deps").join(format!("gear-1{}", std::env::consts::EXE_SUFFIX));
    let abi = sidecar(&exe, "whizzler-abi");
    std::fs::create_dir_all(abi.parent().unwrap()).unwrap();
    std::fs::write(&abi, b"old").unwrap();
    let env = unit_env(&tree, false);
    let shaped = shape_request(&ask(&tree, &args, &env));
    assert_eq!(shaped.delta_rlib.as_deref(), Some(exe.as_path()));
    assert!(!abi.exists(), "the old baseline is removed so the plugin links");
    assert_eq!(shaped.env.text(names::SPLICE_COLD), Some("1"), "a non-incremental link is marked cold");

    let incremental = rustc_words(&tree, "bin", &["-C", "incremental=/w/inc"]);
    let shaped = shape_request(&ask(&tree, &incremental, &env));
    assert_eq!(shaped.env.text(names::SPLICE_COLD), None);
    assert_eq!(shaped.args, incremental);
}

#[test]
fn hotedit_uplift_is_the_file_cargo_linked() {
    let tree = Tree::new("uplift");
    let bin = |output: &Path| SpliceTicket {
        output: output.to_path_buf(),
        rlibs: vec![],
        prev_bin: PathBuf::new(),
        prep_bin: None,
        target: Some("my-demo".into()),
        setup: String::new(),
        stamp: String::new(),
    };
    let exe = std::env::consts::EXE_SUFFIX;
    let out = tree.shelf.join("build/demo/1a/out");
    std::fs::create_dir_all(&out).unwrap();
    let built = out.join(format!("my_demo{exe}"));
    std::fs::write(&built, b"exe").unwrap();
    assert_eq!(uplift_path(&bin(&built)), None, "no copy yet");
    std::fs::create_dir_all(tree.shelf.join("examples")).unwrap();
    let example = tree.shelf.join(format!("examples/my-demo{exe}"));
    std::fs::hard_link(&built, &example).unwrap();
    std::fs::write(tree.shelf.join(format!("my-demo{exe}")), b"exe").unwrap();
    assert_eq!(uplift_path(&bin(&built)), Some(example.clone()), "the example copy, not a look-alike");
    std::fs::remove_file(&example).unwrap();
    std::fs::write(&example, b"exe").unwrap();
    assert_eq!(uplift_path(&bin(&built)), None, "two copies with the same bytes are ambiguous");
    std::fs::remove_file(tree.shelf.join(format!("my-demo{exe}"))).unwrap();
    assert_eq!(uplift_path(&bin(&built)), Some(example.clone()), "Cargo may copy instead of linking");

    std::fs::write(out.join("patched"), b"exe2").unwrap();
    std::fs::rename(out.join("patched"), &built).unwrap();
    publish_twin(&built, &example).unwrap();
    assert_eq!(uplift_path(&bin(&built)), Some(example), "fast edit keeps the pair linked");
}

/// A crate whose root pulls a `.rs` file in with `include!`, reads another with
/// `include_str!`, takes a macro from a module, has one plain module, and a module
/// `src/m.rs` that is also read whole through `include_str!(concat!(..))` (or a proc
/// macro's `include_bytes!`), which only rustc's record shows.
fn spliced_sources(tree: &Tree) -> Vec<PathBuf> {
    let files = [
        ("src/lib.rs", "#[macro_use]\nmod mac;\nmod plain;\npub fn s() -> &'static str { include!(\"../inc/snippet.rs\") }\npub fn t() -> &'static str { include_str!(\"../text.rs\") }\npub fn m() -> &'static str { mac_val!() }\n"),
        ("src/mac.rs", "macro_rules! mac_val { () => { \"mac-v1\" }; }\n"),
        ("src/plain.rs", "pub fn p() -> u32 { 1 }\n"),
        ("inc/snippet.rs", "\"snippet-v1\"\n"),
        ("text.rs", "text-v1\n"),
        ("src/m.rs", "pub fn mv() -> u32 { 1 }\n"),
    ];
    files
        .iter()
        .map(|(rel, text)| {
            let path = tree.ws.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, text).unwrap();
            path
        })
        .collect()
}

/// The plugin's record for the spliced crate: what rustc loaded as modules, and its
/// file dep-info set (`text.rs` by `include_str!`, `src/m.rs` by a computed path).
fn record_spliced(tree: &Tree, files: &[PathBuf]) {
    tree.record_baseline("gear", &tree.rlib, &files.iter().map(PathBuf::as_path).collect::<Vec<_>>());
    write_input_record(&tree.rlib, &[&files[0], &files[1], &files[2], &files[5]], &[&files[4], &files[5]]);
}

/// Blocker (round 3): only module files the plugin diffs may be patched; a `.rs` file
/// pulled in with `include!` or `include_str!`, or a module that defines macros, lands
/// in other files' code and sends the build to Cargo.
#[test]
fn hotedit_patches_only_module_files_it_diffs() {
    let tree = Tree::new("modweb");
    let ctx = tree.ctx(Knobs::default());
    let files = spliced_sources(&tree);
    let refs: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();
    let cases = [
        (&files[3], "\"snippet-v2\"\n", "inc/snippet.rs changed and is not a module file of gear"),
        (&files[4], "text-v2\n", "text.rs changed and is read by an include macro in gear"),
        (&files[1], "macro_rules! mac_val { () => { \"mac-v2\" }; }\n", "src/mac.rs changed and defines macros"),
        (&files[5], "pub fn mv() -> u32 { 2222 }\n", "src/m.rs changed and is read by an include macro in gear"),
    ];
    for (file, text, why) in cases {
        record_spliced(&tree, &files);
        tree.record_link(Some("app"));
        tree.record_build_with(&refs, &[], &[], &[]);
        tree.touch(file, text);
        assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss(why));
    }
    record_spliced(&tree, &files);
    tree.record_link(Some("app"));
    tree.record_build_with(&refs, &[], &[], &[]);
    tree.touch(&files[2], "pub fn p() -> u32 { 2 }\n");
    let ready = tree.verdict(&ctx, &tree.plan()).expect("a plain module file is diffed");
    assert_eq!(ready.dirty[0].files, vec![files[2].clone()]);

    // Without rustc's record (an older plugin, or the file is gone) nothing is diffed.
    record_spliced(&tree, &files);
    tree.record_link(Some("app"));
    tree.record_build_with(&refs, &[], &[], &[]);
    std::fs::remove_file(sidecar(&tree.rlib, modweb::INPUTS_SUFFIX)).unwrap();
    tree.touch(&files[2], "pub fn p() -> u32 { 3 }\n");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/plain.rs changed and is not a module file of gear"));
}

/// The same files on a pooled normal build: the baseline goes, so the compile is full.
#[test]
fn hotedit_compiles_in_full_when_a_file_outside_the_modules_changed() {
    let tree = Tree::new("modweb-shape");
    let files = spliced_sources(&tree);
    let refs: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();
    let mut args = rustc_words(&tree, "lib", &[]);
    args.extend(["-C".to_string(), "incremental=/w/inc".to_string()]);
    let mut env = unit_env(&tree, false);
    env.set("GEAR_MODE", "fast");
    let abi = sidecar(&tree.rlib, "whizzler-abi");
    let _ = &refs;
    let record = || {
        record_spliced(&tree, &files);
        let mut recipe = Recipe::read(&recipe_path(&tree.rlib)).unwrap();
        recipe.argv = rustc_words(&tree, "lib", &[]);
        recipe.write().unwrap();
    };
    record();
    tree.touch(&files[2], "pub fn p() -> u32 { 2 }\n");
    shape_request(&ask(&tree, &args, &env));
    assert!(abi.exists(), "a plain module edit keeps the baseline for a delta compile");
    for (file, text) in [
        (&files[3], "\"snippet-v2\"\n"),
        (&files[4], "text-v2\n"),
        (&files[1], "macro_rules! mac_val { () => { \"mac-v2\" }; }\n"),
        (&files[5], "pub fn mv() -> u32 { 2222 }\n"),
    ] {
        record();
        tree.touch(file, text);
        shape_request(&ask(&tree, &args, &env));
        assert!(!abi.exists() && !recipe_path(&tree.rlib).exists(), "{} changed: compile in full", file.display());
    }
}

#[test]
fn hotedit_shapes_cold_workspace_executables_and_test_harnesses_without_incremental() {
    let tree = Tree::new("shape-cold-exe");
    let bin_args = rustc_words(&tree, "bin", &[]);
    let exe = tree.shelf.join("deps").join(format!("gear-1{}", std::env::consts::EXE_SUFFIX));
    let fresh_env = unit_env(&tree, true);
    let shaped = shape_request(&ask(&tree, &bin_args, &fresh_env));
    assert_eq!(shaped.delta_rlib.as_deref(), Some(exe.as_path()));
    assert!(
        !shaped.args.iter().any(|a| a.starts_with("-Cincremental=")),
        "cold workspace executables skip -Cincremental overhead while still recording delta_rlib baselines"
    );
    assert_eq!(shaped.env.text(names::SPLICE_COLD), Some("1"));
    assert_eq!(shaped.env.text(SPLICE_HARNESS_ENV), None);

    // A `--test` harness (no `--crate-type bin`) also skips `-Cincremental` on cold builds.
    let mut harness_args: Vec<String> = [
        "--crate-name",
        "gear",
        "--edition=2021",
        "src/lib.rs",
        "--emit=dep-info,link",
        "--test",
        "-C",
        "extra-filename=-2",
        "--out-dir",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    harness_args.push(tree.shelf.join("deps").display().to_string());
    let harness_exe = tree.shelf.join("deps").join(format!("gear-2{}", std::env::consts::EXE_SUFFIX));
    let shaped_harness = shape_request(&ask(&tree, &harness_args, &fresh_env));
    assert_eq!(shaped_harness.delta_rlib.as_deref(), Some(harness_exe.as_path()));
    assert_eq!(shaped_harness.env.text(SPLICE_HARNESS_ENV), Some("1"));
    assert_eq!(shaped_harness.env.text(names::SPLICE_COLD), Some("1"));
    assert!(!shaped_harness.args.iter().any(|a| a.starts_with("-Cincremental=")));
}

#[test]
fn hotedit_supports_test_no_run_harnesses_and_rejects_doc_or_runner_args() {
    let tree = Tree::new("test-no-run");
    let ctx = tree.ctx(Knobs::default());
    let harness = tree.shelf.join(format!("deps/gear-99{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&harness, b"harness-exe").unwrap();
    tree.record_recipe("gear", &harness, &[&tree.lib_rs], true);

    let links = ImageLinks {
        output: harness.clone(),
        statics: "s".into(),
        objects: vec![],
        rlibs: vec![],
        cold_compile: false,
        snap_stamp: String::new(),
    };
    keep_snapshot(&ImageDir::of(&harness), &harness, links).unwrap();
    let ticket = SpliceTicket {
        output: harness.clone(),
        rlibs: vec![],
        prev_bin: ImageDir::of(&harness).snap,
        prep_bin: None,
        target: Some(format!("{HARNESS_TARGET_PREFIX}gear")),
        setup: "cfg-1".into(),
        stamp: artifact_stamp(&harness),
    };
    ticket.write().unwrap();

    // Harness uplift_path returns the harness binary itself without looking for `<P>/<name>`.
    assert_eq!(uplift_path(&ticket), Some(harness.clone()));

    let make_test_plan = || {
        let mut p = tree.plan();
        p.subcommand = "test".into();
        p.profile = "test".into();
        p.cargo_words = vec![OsString::from("test"), OsString::from("--no-run"), OsString::from("-j12")];
        p
    };
    let plan = make_test_plan();

    HotState {
        shape: "shape-1".into(),
        cwd: tree.ws.clone(),
        cargo_words: crate::test_fast::hot_compile_words(&plan.subcommand, &plan.cargo_words),
        sources: vec![(tree.lib_rs.clone(), SourceStamp::of(&tree.lib_rs))],
        pinned: vec![(tree.ws.join("Cargo.toml"), SourceStamp::of(&tree.ws.join("Cargo.toml")))],
        gears: vec![HotGear { role: GearRole::Bin, name: "gear".into(), outputs: vec![harness.clone()], inputs: vec![0] }],
        open_packages: vec![],
        open_scripts: vec![],
        env_seen: vec![("GEAR_MODE".into(), Some("fast".into()))],
        test_harnesses: Vec::new(), has_doctests: false,
    }
    .write_for(&tree.delta_dir, true)
    .unwrap();

    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 42 }\n");
    let ready = tree.verdict(&ctx, &plan).expect("test --no-run harness should pass preflight");
    assert_eq!(ready.dirty.len(), 1);
    assert_eq!(ready.affected.len(), 1);
    assert_eq!(ready.affected[0].uplift, harness);
    assert_eq!(ready.affected[0].bin.output, harness);

    // `--doc` and structured-output test commands are skipped; `--release` is quiet.
    for bad_words in [
        vec!["test", "--doc"],
        vec!["test", "--no-run", "--doc"],
        vec!["test", "--lib", "--message-format=json"],
    ] {
        let mut p = make_test_plan();
        p.cargo_words = bad_words.into_iter().map(OsString::from).collect();
        assert_eq!(holdback(tree.verdict(&ctx, &p)), skip("not a build"));
    }
    let mut release_test = make_test_plan();
    release_test.profile = "release".into();
    assert_eq!(holdback(tree.verdict(&ctx, &release_test)), Holdback::Quiet);

    // `gather_state` accepts `UnitRole::Harness` for `test --no-run` and refuses it for `build`.
    let dep = tree.shelf.join("deps/gear-99.d");
    std::fs::write(&dep, format!("{}: {}\n", harness.display(), tree.lib_rs.display())).unwrap();
    let listing = format!(
        "{}\n",
        serde_json::json!({
            "reason": "compiler-artifact",
            "package_id": "path+file:///w/gear#0.1.0",
            "manifest_path": tree.ws.join("Cargo.toml"),
            "target": {"kind": ["lib"], "name": "gear"},
            "profile": {"test": true},
            "filenames": [harness],
            "executable": harness,
        })
    );
    let started = SystemTime::now() + std::time::Duration::from_secs(10);
    let gathered_test = gather_state(&ctx, &plan, "shape-1".into(), listing.as_bytes(), started);
    assert!(gathered_test.is_some(), "test --no-run must record UnitRole::Harness");
    let build_plan = tree.plan();
    let gathered_build = gather_state(&ctx, &build_plan, "shape-1".into(), listing.as_bytes(), started);
    assert!(gathered_build.is_none(), "plain build must still reject UnitRole::Harness");
}

#[test]
fn hotedit_refreshes_parallel_zthreads_without_switching_lanes() {
    let mut glued = vec!["--crate-name".into(), "a".into(), "-Zthreads=4".into()];
    refresh_zthreads_in_args(&mut glued, 2);
    assert_eq!(glued[2], "-Zthreads=2");
    // Clamping to >= 2 keeps Lane::Many warm workers instead of switching to Lane::One.
    refresh_zthreads_in_args(&mut glued, 1);
    assert_eq!(glued[2], "-Zthreads=2");

    let mut split = vec!["-Z".into(), "threads=4".into()];
    refresh_zthreads_in_args(&mut split, 3);
    assert_eq!(split[1], "threads=3");

    let mut serial = vec!["-Zthreads=1".into()];
    refresh_zthreads_in_args(&mut serial, 4);
    assert_eq!(serial[0], "-Zthreads=1", "Lane::One recipes are left untouched");
}

#[test]
fn gather_state_resolves_uplifted_bin_depinfo_via_recipe_and_splice_ticket() {
    let tree = Tree::new("gather-uplifted-depinfo");
    let ctx = tree.ctx(Knobs::default());
    let exe_suffix = std::env::consts::EXE_SUFFIX;
    let out_dir = tree.shelf.join("build/gear/abc123/out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let built = out_dir.join(format!("rg{exe_suffix}"));
    let uplifted = tree.shelf.join(format!("rg{exe_suffix}"));
    std::fs::write(&built, b"rg-bin").unwrap();
    std::fs::hard_link(&built, &uplifted).unwrap();

    // Cargo 1.102+ places the `.d` file next to the build output, NOT beside `<shelf>/rg`.
    let dep = out_dir.join("rg.d");
    std::fs::write(&dep, format!("{}: {}\n", built.display(), tree.main_rs.display())).unwrap();
    assert!(!tree.shelf.join("rg.d").exists());

    tree.record_recipe("rg", &built, &[&tree.main_rs], true);
    let mut recipe = Recipe::read(&recipe_path(&built)).unwrap();
    recipe.depinfo = Some(dep.clone());
    recipe.write().unwrap();

    let links = ImageLinks {
        output: built.clone(),
        statics: "s".into(),
        objects: vec![],
        rlibs: vec![],
        cold_compile: false,
        snap_stamp: String::new(),
    };
    keep_snapshot(&ImageDir::of(&built), &built, links).unwrap();
    SpliceTicket {
        output: built.clone(),
        rlibs: vec![],
        prev_bin: ImageDir::of(&built).snap,
        prep_bin: None,
        target: Some("rg".into()),
        setup: "cfg-1".into(),
        stamp: artifact_stamp(&built),
    }
    .write()
    .unwrap();

    let listing = format!(
        "{}\n",
        serde_json::json!({
            "reason": "compiler-artifact",
            "package_id": "path+file:///w/gear#0.1.0",
            "manifest_path": tree.ws.join("Cargo.toml"),
            "target": {"kind": ["bin"], "name": "rg"},
            "profile": {"test": false},
            "filenames": [uplifted],
            "executable": uplifted,
        })
    );
    let mut plan = tree.plan();
    plan.subcommand = "test".into();
    plan.profile = "test".into();
    plan.cargo_words = vec![OsString::from("test"), OsString::from("--no-run"), OsString::from("--bin"), OsString::from("rg")];
    let started = SystemTime::now() + std::time::Duration::from_secs(10);
    let state = gather_state(&ctx, &plan, "shape-1".into(), listing.as_bytes(), started)
        .expect("gather_state must resolve missing <shelf>/<bin>.d via Recipe::depinfo + SpliceTicket");
    assert_eq!(state.gears.len(), 1);
    assert_eq!(state.gears[0].role, GearRole::Bin);
    assert_eq!(state.gears[0].outputs, vec![uplifted]);
    assert!(state.sources.iter().any(|(p, _)| p == &tree.main_rs));

    // A setup_print mismatch must reject the fallback rather than reusing a stale recipe.
    let mut wrong_setup = tree.plan();
    wrong_setup.subcommand = "test".into();
    wrong_setup.profile = "test".into();
    wrong_setup.cargo_words = plan.cargo_words.clone();
    wrong_setup.setup_print = "cfg-other".into();
    assert!(gather_state(&ctx, &wrong_setup, "shape-1".into(), listing.as_bytes(), started).is_none());
}

#[test]
fn hotedit_attempt_unchanged_preserves_hot_state_and_refresh_updates_stamps() {
    let tree = Tree::new("unchanged-refresh");
    let ctx = tree.ctx(Knobs::default());
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));
    tree.record_build();
    let plan = tree.plan();
    let state_file = state::hot_state_file(&tree.delta_dir);
    assert!(state_file.is_file());

    let cue = HotCue { shape: Some("shape-1".into()), started: SystemTime::now() + std::time::Duration::from_secs(10) };
    assert_eq!(attempt(&ctx, &plan, &cue), HotOutcome::Unchanged);
    assert!(state_file.is_file(), "HotOutcome::Unchanged must preserve hot-state.json");

    // An edit inside `open_packages` must be rejected by `capture_refresh_candidate`.
    tree.record_build_with(&[&tree.lib_rs], &[], &[], &[&tree.ws]);
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 98 }\n");
    let cue_open = HotCue { shape: Some("shape-1".into()), started: SystemTime::now() + std::time::Duration::from_secs(10) };
    assert!(capture_refresh_candidate(&ctx, &plan, &cue_open).is_none(), "open_packages edits must not fast-refresh");

    // Clean non-open-package `.rs` edit (with no link record so `attempt` misses and deletes hot-state.json).
    let _ = std::fs::remove_file(image::fast_bin_path(&tree.exe));
    tree.record_build();
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 99 }\n");
    let cue_after_edit = HotCue { shape: Some("shape-1".into()), started: SystemTime::now() + std::time::Duration::from_secs(10) };

    // Knobs, depot/scratch, and WHIZZLER_DELTA guards reject candidate capture.
    for blocked in [
        Knobs { hotedit_off: true, ..Knobs::default() },
        Knobs { pool_off: true, ..Knobs::default() },
    ] {
        assert!(capture_refresh_candidate(&tree.ctx(blocked), &plan, &cue_after_edit).is_none());
    }
    let mut no_depot = tree.plan();
    no_depot.depot = None;
    assert!(capture_refresh_candidate(&ctx, &no_depot, &cue_after_edit).is_none());
    let mut scratch = tree.plan();
    scratch.yard_is_scratch = true;
    assert!(capture_refresh_candidate(&ctx, &scratch, &cue_after_edit).is_none());
    for mode in ["0", "refresh"] {
        let mut p = tree.plan();
        p.env.set(names::DELTA, mode);
        assert!(capture_refresh_candidate(&ctx, &p, &cue_after_edit).is_none());
    }

    let candidate = capture_refresh_candidate(&ctx, &plan, &cue_after_edit).expect("candidate captured for non-open .rs-only edit");
    assert_eq!(attempt(&ctx, &plan, &cue_after_edit), HotOutcome::Skipped);
    assert!(!state_file.exists(), "a miss must remove hot-state.json before Cargo runs");

    // Reject refresh when shape, env, or mtime invariants fail.
    let bad_shape = HotCue { shape: Some("shape-2".into()), started: cue_after_edit.started };
    assert!(!refresh_stamps_only(&plan, &bad_shape, candidate.clone()));
    let mut bad_env_plan = tree.plan();
    bad_env_plan.env.set("GEAR_MODE", "slow");
    assert!(!refresh_stamps_only(&bad_env_plan, &cue_after_edit, candidate.clone()));
    let mid_build = HotCue { shape: Some("shape-1".into()), started: SystemTime::UNIX_EPOCH };
    assert!(!refresh_stamps_only(&plan, &mid_build, candidate.clone()), "mid-build edit must not fast-refresh");

    // Valid delta-only refresh restores hot-state.json with updated stamps -> next run is Unchanged.
    assert!(refresh_stamps_only(&plan, &cue_after_edit, candidate));
    assert!(state_file.is_file());
    assert_eq!(attempt(&ctx, &plan, &cue_after_edit), HotOutcome::Unchanged);
}

#[test]
fn hot_units_activity_log_fails_closed_on_missing_corrupt_or_write_error() {
    let dir = crate::chores::burrow::scratch_den("hot-units-fail-closed");
    let layout = RunDirLayout::under(&dir);
    let log = hot_units_log(&layout);
    let failed = hot_units_failed_marker(&layout);

    // Missing log file fails closed.
    assert_eq!(read_unit_activity(&layout), None);

    // Empty log proves zero compiled units.
    std::fs::write(&log, b"").unwrap();
    assert_eq!(read_unit_activity(&layout), Some(Vec::new()));

    append_unit_activity_to(&layout, UnitActivity::Delta);
    append_unit_activity_to(&layout, UnitActivity::Full);
    assert_eq!(read_unit_activity(&layout), Some(vec![UnitActivity::Delta, UnitActivity::Full]));

    // Any malformed line fails closed.
    std::fs::write(&log, b"delta\ngarbage\n").unwrap();
    assert_eq!(read_unit_activity(&layout), None);

    // A write error (log path obstructed by a directory) creates the sticky failure marker.
    std::fs::remove_file(&log).unwrap();
    std::fs::create_dir(&log).unwrap();
    append_unit_activity_to(&layout, UnitActivity::Full);
    assert!(failed.exists(), "write failure must plant sticky failure marker");
    assert_eq!(read_unit_activity(&layout), None);

    // Even if a valid log appears later, the sticky failure marker keeps read_unit_activity fail-closed.
    std::fs::remove_dir(&log).unwrap();
    std::fs::write(&log, b"delta\n").unwrap();
    assert_eq!(read_unit_activity(&layout), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn delta_sink_strict_filtering_fails_closed_on_unexpected_stderr() {
    let mut sink = DeltaSink::new(false);
    sink.stderr_line(b"\n");
    sink.stderr_line(b"[whizzler-delta] hit: 1 fn\n");
    sink.stderr_line(b"[whizzler-v2] delta-cache warm\n");
    sink.stderr_line(b"[wz-mir] pruned 12 items\n");
    sink.stderr_line(b"{\"$message_type\":\"artifact\",\"artifact\":\"rg.d\",\"emit\":\"dep-info\"}\n");
    sink.stderr_line(b"{ \"$message_type\" : \"artifact\" , \"artifact\" : \"rg\" , \"emit\" : \"link\" }\n");
    sink.stderr_line(b"{\"$message_type\":\"future_incompat\",\"future_incompat_report\":[]}\n");
    sink.stderr_line(b"{\"lint_level\":\"allow\",\"unused_extern_names\":[]}\n");
    // Non-error warnings, notes, and help diagnostics must NOT falsely abort splices.
    sink.stderr_line(b"warning: unused variable `x`\n");
    sink.stderr_line(b"note: `#[warn(unused_variables)]` on by default\n");
    sink.stderr_line(b"help: if this is intentional, prefix it with an underscore\n");
    sink.stderr_line(b"{\"$message_type\":\"diagnostic\",\"level\":\"warning\",\"message\":\"unused variable\"}\n");
    sink.stderr_line(b"{\"$message_type\":\"diagnostic\",\"level\":\"note\",\"message\":\"some note\"}\n");
    assert_eq!(sink.diagnostics, 0);
    assert_eq!(sink.artifact_lines.len(), 2);
    assert_eq!(sink.messages.len(), 5);
    assert_eq!(sink.messages[0], b"warning: unused variable `x`\n");
    assert_eq!(sink.last_trace.as_deref(), Some("hit: 1 fn"));

    for rejected in [
        &b"error[E0308]: mismatched types\n"[..],
        &b"error: aborting due to 1 previous error\n"[..],
        &b"{\"$message_type\":\"diagnostic\",\"level\":\"error\",\"message\":\"oops\"}\n"[..],
        &b"{\"$message_type\":\"diagnostic\",\"message\":\"oops\"}\n"[..],
        &b"{ \"$message_type\" : \"diagnostic\" , \"message\" : \"spaced\" }\n"[..],
        &b"{\"lint_level\":\"warn\",\"unused_extern_names\":[\"foo\"]}\n"[..],
        &b"{\"unexpected\":true}\n"[..],
        &b"unexpected raw panic output\n"[..],
    ] {
        let before = sink.diagnostics;
        sink.stderr_line(rejected);
        assert_eq!(sink.diagnostics, before + 1, "expected rejection for {:?}", String::from_utf8_lossy(rejected));
    }
}

#[test]
fn exe_argv_normalization_ignores_only_incremental_and_zthreads() {
    let base: Vec<String> = [
        "--crate-name",
        "rg",
        "crates/core/main.rs",
        "--crate-type",
        "bin",
        "--cfg",
        "feature=\"pcre2\"",
        "--extern",
        "grep=/t/deps/libgrep-1.rlib",
        "-L",
        "dependency=/t/deps",
        "-l",
        "static=foo",
        "--remap-path-prefix=/w=/whizzler-workspace",
        "--remap-path-prefix=/c=/whizzler-cargo",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let mut variant = base.clone();
    variant.extend(["-C".into(), "incremental=/t/inc1".into(), "-Zthreads=4".into()]);
    let mut other = vec!["-Cincremental=/t/inc2".to_string(), "-Z".to_string(), "threads=8".to_string()];
    other.extend(base.clone());
    assert_eq!(normalize_exe_argv(&base), normalize_exe_argv(&variant));
    assert_eq!(normalize_exe_argv(&variant), normalize_exe_argv(&other));

    // Any real flag change is rejected.
    for mutated in [
        {
            let mut v = base.clone();
            v.push("--cfg".into());
            v.push("extra".into());
            v
        },
        {
            let mut v = base.clone();
            v[8] = "grep=/t/deps/libgrep-2.rlib".into();
            v
        },
        {
            let mut v = base.clone();
            v[10] = "dependency=/other/deps".into();
            v
        },
        {
            let mut v = base.clone();
            v[12] = "static=bar".into();
            v
        },
        {
            let mut v = base.clone();
            let last = v.len() - 1;
            v.swap(last - 1, last);
            v
        },
    ] {
        assert_ne!(normalize_exe_argv(&base), normalize_exe_argv(&mutated));
    }
}

#[test]
fn in_cargo_exe_splice_preflight_validates_all_safety_invariants() {
    struct NoopSink;
    impl DiagSink for NoopSink {
        fn stderr_line(&mut self, _line: &[u8]) {}
        fn stdout_bytes(&mut self, _bytes: &[u8]) {}
    }

    let tree = Tree::new("in-cargo-exe-splice");
    let plugin_file = tree.root.join("libwhizzler_v2.dylib");
    std::fs::write(&plugin_file, b"plugin").unwrap();
    let other_plugin = tree.root.join("libother.dylib");
    std::fs::write(&other_plugin, b"other").unwrap();
    let exe_args = |extra: &[&str]| {
        let mut words: Vec<String> = [
            "--crate-name",
            "app",
            "--edition=2021",
            "src/main.rs",
            "--crate-type",
            "bin",
            "--emit=dep-info,link",
            "--cfg",
            "feature=\"a\"",
            "-C",
            "extra-filename=-2",
            "--out-dir",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        words.push(tree.shelf.join("deps").display().to_string());
        words.push(format!("-Zcodegen-backend={}", plugin_file.display()));
        words.extend(extra.iter().map(|s| s.to_string()));
        words
    };
    fn ask_with<'a>(tree: &'a Tree, args: &'a [String], env: &'a ConductorEnv, plugin: &'a Path) -> CompileAsk<'a> {
        CompileAsk {
            rustc: Path::new("rustc"),
            args,
            cwd: &tree.ws,
            env,
            engine_id: "whizzler:1",
            plugin,
            affinity: "app",
            delta_rlib: None,
            changed_files: &[],
            prune_untouched: false,
        }
    }
    let base_args = exe_args(&["-Zthreads=4"]);
    let warm_args = exe_args(&["-C", "incremental=/w/inc", "-Zthreads=2"]);
    let mut env = unit_env(&tree, false);
    env.set("GEAR_MODE", "fast");
    env.set(names::SETUP_PRINT_ID, "cfg-1");

    let reset_valid = |tree: &Tree, base_args: &[String]| {
        tree.record_link(Some("app"));
        let mut recipe = Recipe::read(&recipe_path(&tree.exe)).unwrap();
        recipe.argv = base_args.to_vec();
        recipe.envs = vec![(names::GEN_ENGINE.into(), "whizzler:1".into())];
        recipe.write().unwrap();
    };

    reset_valid(&tree, &base_args);
    let knobs = Knobs::default();

    // Empty changed_files -> None (fall back to normal compile).
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).is_none());

    // Edit a diffable .rs file -> preflight passes even with different -Cincremental / -Zthreads.
    tree.touch(&tree.main_rs, "fn main() { let _ = 1; }\n");
    let ready = prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).expect("valid exe delta splice");
    assert_eq!(ready.artifact, tree.exe);
    assert_eq!(ready.changed_files, vec![tree.main_rs.clone()]);

    // Non-incremental warm executables (e.g. `CI=1` / `CARGO_INCREMENTAL=0`) still splice;
    // cold (`TREE_FRESH` or `TREE_COLD`) units must never splice.
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &base_args, &env, &plugin_file), &knobs).is_some(), "non-incremental warm exe allowed");
    let mut cold_env = env.clone();
    cold_env.set(names::TREE_FRESH, "1");
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &cold_env, &plugin_file), &knobs).is_none(), "TREE_FRESH rejected");
    let mut cold_only_env = env.clone();
    cold_only_env.set(names::TREE_COLD, "1");
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &cold_only_env, &plugin_file), &knobs).is_none(), "TREE_COLD rejected");

    // Fail-closed setup_print, engine_id, plugin, and bin.setup checks.
    let mut missing_setup = env.clone();
    missing_setup.remove(names::SETUP_PRINT_ID);
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &missing_setup, &plugin_file), &knobs).is_none(), "missing setup_print");
    let mut wrong_setup = env.clone();
    wrong_setup.set(names::SETUP_PRINT_ID, "cfg-2");
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &wrong_setup, &plugin_file), &knobs).is_none(), "mismatched setup_print");
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &other_plugin), &knobs).is_none(), "mismatched plugin");
    assert!(
        prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, Path::new("/nonexistent/plugin.dylib")), &knobs).is_none(),
        "missing plugin on disk"
    );

    let mut no_engine_recipe = Recipe::read(&recipe_path(&tree.exe)).unwrap();
    no_engine_recipe.envs.clear();
    no_engine_recipe.write().unwrap();
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).is_none(), "missing recipe engine_id");
    reset_valid(&tree, &base_args);
    tree.touch(&tree.main_rs, "fn main() { let _ = 10; }\n");

    let mut bad_ticket = SpliceTicket::parse(&std::fs::read_to_string(image::fast_bin_path(&tree.exe)).unwrap()).unwrap();
    bad_ticket.setup = "cfg-stale".into();
    bad_ticket.write().unwrap();
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).is_none(), "mismatched bin.setup");
    reset_valid(&tree, &base_args);
    tree.touch(&tree.main_rs, "fn main() { let _ = 11; }\n");

    // Knobs and WHIZZLER_DELTA rejections.
    for blocked in [
        Knobs { hotedit_off: true, ..Knobs::default() },
        Knobs { splice_off: true, ..Knobs::default() },
        Knobs { pool_off: true, ..Knobs::default() },
    ] {
        assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &blocked).is_none());
        assert!(try_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &tree.root, Path::new("/x/whizzler"), &blocked, &mut NoopSink).is_none());
    }
    for mode in ["0", "refresh"] {
        let mut off_env = env.clone();
        off_env.set(names::DELTA, mode);
        assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &off_env, &plugin_file), &knobs).is_none(), "DELTA={mode}");
    }

    // Env-dep change rejected.
    let mut bad_env = env.clone();
    bad_env.set("GEAR_MODE", "slow");
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &bad_env, &plugin_file), &knobs).is_none());

    // Flag / --cfg change rejected.
    let cfg_args = exe_args(&["-C", "incremental=/w/inc", "--cfg", "extra_flag"]);
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &cfg_args, &env, &plugin_file), &knobs).is_none());

    // Stale / missing ABI rejected.
    let abi = sidecar(&tree.exe, "whizzler-abi");
    std::fs::write(&abi, b"stale-abi").unwrap();
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).is_none());
    std::fs::remove_file(&abi).unwrap();
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).is_none());

    // Strayed snapshot rejected.
    reset_valid(&tree, &base_args);
    tree.touch(&tree.main_rs, "fn main() { let _ = 2; }\n");
    ImageDir::of(&tree.exe).note_strayed(true);
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).is_none());
    ImageDir::of(&tree.exe).note_strayed(false);

    // Non-diffable file (macro definition or included file) rejected.
    reset_valid(&tree, &base_args);
    tree.touch(&tree.main_rs, "macro_rules! m { () => {} }\nfn main() {}\n");
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).is_none());

    reset_valid(&tree, &base_args);
    write_input_record(&tree.exe, &[&tree.main_rs], &[&tree.main_rs]);
    tree.touch(&tree.main_rs, "fn main() { let _ = 3; }\n");
    assert!(prepare_in_cargo_exe_splice(&ask_with(&tree, &warm_args, &env, &plugin_file), &knobs).is_none());
}

#[test]
fn hot_state_pending_cleans_dead_pid_immediately_and_guards_tokens() {
    let tree = Tree::new("pending-token");
    std::fs::create_dir_all(&tree.delta_dir).unwrap();
    let pending = hot_state_pending_file(&tree.delta_dir);

    // Dead PID (u32::MAX / invalid pid) is removed immediately without waiting for timeout.
    write_pending_marker(&pending, "tok-dead", 999_999_999).unwrap();
    let started = Instant::now();
    wait_for_pending_hot_state(&tree.delta_dir);
    assert!(started.elapsed() < std::time::Duration::from_millis(1000), "dead worker must not stall");
    assert!(!pending.exists(), "dead pending marker must be cleaned up");

    // Token mismatch prevents an older worker from unlinking a newer build's marker.
    write_pending_marker(&pending, "tok-new", std::process::id()).unwrap();
    assert!(pending_marker_matches(&pending, "tok-new"));
    assert!(!pending_marker_matches(&pending, "tok-old"));
    let job_path = tree.delta_dir.join("hot-state.job.tok-old.json");
    let job = serde_json::json!({
        "token": "tok-old",
        "cwd": tree.ws.to_string_lossy(),
        "cargo": "/nonexistent/cargo",
        "cargo_words": ["build"],
        "subcommand": "build",
        "profile": "dev",
        "targets": [],
        "host": "aarch64-apple-darwin",
        "yard": tree.shelf.parent().unwrap().to_string_lossy(),
        "shelf": tree.shelf.to_string_lossy(),
        "setup_print": "s",
        "env": [],
        "shape": "shape",
        "started_secs": 0,
        "started_nanos": 0,
    });
    std::fs::write(&job_path, serde_json::to_vec(&job).unwrap()).unwrap();
    run_note_build_job(&job_path);
    assert!(!job_path.exists(), "job file cleaned up");
    assert!(pending_marker_matches(&pending, "tok-new"), "stale job must not unlink newer marker");
}

#[cfg(unix)]
#[test]
fn source_stamp_detects_same_size_mtime_edit_ignores_utime_and_detects_revert() {
    let tree = Tree::new("same-size-mtime");
    let ctx = tree.ctx(Knobs::default());
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));
    tree.record_build();

    let original_bytes = std::fs::read(&tree.lib_rs).unwrap();
    let original_mtime = std::fs::metadata(&tree.lib_rs).unwrap().modified().unwrap();

    // 1. Unchanged file: zero-read fast path reports Unchanged (Quiet in preflight).
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), Holdback::Quiet);

    // 2. Metadata-only utime/chmod without changing content: ctime bumps, lazy hash matches -> still Unchanged!
    std::thread::sleep(std::time::Duration::from_millis(5));
    std::fs::File::options().write(true).open(&tree.lib_rs).unwrap().set_modified(original_mtime).unwrap();
    let state = HotState::read(&tree.delta_dir).unwrap();
    assert!(state.changed_sources().is_empty(), "metadata-only utime without content change must be unchanged");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), Holdback::Quiet);

    // 3. Same-size + preserved-mtime content edit: ctime bumps, lazy hash differs -> MUST detect change!
    let edited_bytes = b"pub fn v() -> u32 { 2 }\n";
    assert_eq!(edited_bytes.len(), original_bytes.len());
    std::thread::sleep(std::time::Duration::from_millis(5));
    std::fs::write(&tree.lib_rs, edited_bytes).unwrap();
    std::fs::File::options().write(true).open(&tree.lib_rs).unwrap().set_modified(original_mtime).unwrap();

    let state = HotState::read(&tree.delta_dir).unwrap();
    assert_eq!(state.changed_sources().len(), 1, "same-size same-mtime content edit must be detected");
    let ready = tree.verdict(&ctx, &tree.plan()).expect("hotedit preflight must accept same-size mtime edit");
    assert_eq!(ready.dirty.len(), 1);
    assert_eq!(ready.dirty[0].files, vec![tree.lib_rs.clone()]);

    // 4. Simulate that hotedit::apply wrote a live delta (.whizzler-delta.o) for the edited state,
    // then revert back to original bytes with restored mtime -> MUST detect change so pristine base is restored!
    let delta_obj = image::delta_sidecars(&tree.rlib).object;
    std::fs::write(&delta_obj, b"delta-obj").unwrap();
    std::thread::sleep(std::time::Duration::from_millis(5));
    std::fs::write(&tree.lib_rs, &original_bytes).unwrap();
    std::fs::File::options().write(true).open(&tree.lib_rs).unwrap().set_modified(original_mtime).unwrap();

    let state = HotState::read(&tree.delta_dir).unwrap();
    assert_eq!(
        state.changed_sources().len(),
        1,
        "same-size same-mtime revert with a live delta must be detected as changed"
    );
    let ready_revert = tree.verdict(&ctx, &tree.plan()).expect("hotedit preflight must trigger on revert");
    assert_eq!(ready_revert.dirty.len(), 1);

    // Once the live delta is cleared, the reverted file matches the baseline hash -> unchanged.
    std::fs::remove_file(&delta_obj).unwrap();
    let base_stamp = state.sources.iter().find(|(p, _)| p == &tree.lib_rs).unwrap().1.unwrap();
    assert!(base_stamp.matches(&tree.lib_rs), "reverted bytes must match base_stamp via lazy content hash");
}

#[test]
fn legacy_three_element_hot_state_and_recipe_stamps_parse_and_match() {
    let tree = Tree::new("legacy-stamps");
    let current = SourceStamp::of(&tree.lib_rs).unwrap();
    let legacy_hot_json = serde_json::json!({
        "hot_state": 2,
        "shape": "shape-1",
        "cwd": tree.ws.to_string_lossy(),
        "cargo_words": ["build"],
        "sources": [[tree.lib_rs.to_string_lossy(), current.len, current.mod_ns.to_string()]],
        "pinned": [[tree.ws.join("Cargo.toml").to_string_lossy(), null, null]],
        "gears": [],
        "open_packages": [],
        "env_seen": []
    })
    .to_string();
    let parsed = HotState::parse(&legacy_hot_json).expect("legacy 3-element stamp row parses");
    assert_eq!(parsed.sources[0].1.unwrap().dev, 0);
    assert_eq!(parsed.sources[0].1.unwrap().content_hash, None);
    assert!(parsed.changed_sources().is_empty(), "legacy stamp matches on (len, mod_ns)");

    let legacy_recipe_json = serde_json::json!({
        "recipe": 1,
        "rlib": tree.rlib.to_string_lossy(),
        "depinfo": null,
        "cwd": tree.ws.to_string_lossy(),
        "rustc": "rustc",
        "argv": [],
        "envs": [],
        "pkg_home": null,
        "tree_top": null,
        "setup_print": "cfg-1",
        "base_stamps": {
            tree.lib_rs.to_string_lossy().into_owned(): {
                "len": current.len,
                "mod_ns": current.mod_ns.to_string()
            }
        },
        "crate": "gear",
        "exe": false,
        "rlib_stamp": "s",
        "abi_stamp": "a",
        "env_deps": []
    })
    .to_string();
    let rec = Recipe::parse(&legacy_recipe_json).expect("legacy recipe stamp parses");
    assert!(rec.base_stamps[&tree.lib_rs].matches(&tree.lib_rs));
}

#[test]
fn adopt_restored_hot_shape_updates_shape_atomically() {
    let tree = Tree::new("adopt-shape");
    let ctx = tree.ctx(Knobs::default());
    // No-op when hot-state.json does not exist yet.
    adopt_restored_hot_shape(&tree.shelf, "worktree-2-shape");
    assert!(HotState::read(&tree.delta_dir).is_none());

    tree.record_build();
    assert_eq!(
        holdback(tree.verdict_shaped(&ctx, &tree.plan(), "worktree-2-shape")),
        miss("configuration changed")
    );
    adopt_restored_hot_shape(&tree.shelf, "worktree-2-shape");
    let updated = HotState::read(&tree.delta_dir).expect("hot-state still readable");
    assert_eq!(updated.shape, "worktree-2-shape");
    assert_eq!(
        holdback(tree.verdict_shaped(&ctx, &tree.plan(), "worktree-2-shape")),
        Holdback::Quiet,
        "adopted worktree shape must match without configuration-changed miss"
    );
}

#[cfg(unix)]
#[test]
fn spoofed_same_size_mtime_invalidates_matching_fingerprints_on_fallback() {
    let tree = Tree::new("spoofed-fp");
    let ctx = tree.ctx(Knobs::default());
    let plan = tree.plan();

    // Mark the workspace as an open_package (e.g. ripgrep's build.rs with no rerun-if-changed)
    // so hotedit::attempt detects the spoofed edit and falls back to Cargo (HotOutcome::Skipped).
    tree.record_build_with(&[&tree.lib_rs], &[], &[], &[&tree.ws]);
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));

    // Populate Cargo .fingerprint/ with:
    // 1. Direct crate-name match (`gear-aaaa`)
    // 2. Package-name != bin-target-name match (`ripgrep-bbbb` containing `bin-app`)
    // 3. Unrelated dependency (`serde-cccc`)
    let fp_root = tree.shelf.join(".fingerprint");
    let fp_gear = fp_root.join("gear-aaaa");
    let fp_pkg_alias = fp_root.join("ripgrep-bbbb");
    let fp_dep = fp_root.join("serde-cccc");
    std::fs::create_dir_all(&fp_gear).unwrap();
    std::fs::create_dir_all(&fp_pkg_alias).unwrap();
    std::fs::create_dir_all(&fp_dep).unwrap();
    std::fs::write(fp_gear.join("lib-gear"), b"fp").unwrap();
    std::fs::write(fp_pkg_alias.join("bin-app"), b"fp").unwrap();
    std::fs::write(fp_dep.join("lib-serde"), b"fp").unwrap();

    // Rewrite main.rs with identical byte length & restored mtime (only ctime + content change).
    let orig_mtime = std::fs::metadata(&tree.main_rs).unwrap().modified().unwrap();
    let orig_bytes = std::fs::read(&tree.main_rs).unwrap();
    assert_eq!(orig_bytes, b"fn main() {}\n");
    std::thread::sleep(std::time::Duration::from_millis(5));
    let spoofed_bytes = b"fn main() { }\n";
    // Keep exact same byte length as `fn main() {}\n` (13 bytes).
    let _ = spoofed_bytes;
    let same_len_bytes = b"fn main(){ }\n";
    assert_eq!(same_len_bytes.len(), orig_bytes.len());
    std::fs::write(&tree.main_rs, same_len_bytes).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&tree.main_rs)
        .unwrap()
        .set_modified(orig_mtime)
        .unwrap();

    // Verify SourceStamp::is_spoofed_same_size_mtime detects it without mutating the source file.
    let state = HotState::read(&tree.delta_dir).unwrap();
    let main_stamp = state.sources.iter().find(|(p, _)| p == &tree.main_rs).unwrap().1.unwrap();
    assert!(main_stamp.is_spoofed_same_size_mtime(&tree.main_rs));

    let cue = HotCue { shape: Some("shape-1".to_string()), started: SystemTime::now() };
    assert_eq!(attempt(&ctx, &plan, &cue), HotOutcome::Skipped);

    assert!(!fp_pkg_alias.exists(), "matching bin target fingerprint dir must be invalidated");
    assert!(fp_gear.exists(), "unmodified workspace crate fingerprint dir stays intact");
    assert!(fp_dep.exists(), "unrelated dependency fingerprint dir must stay untouched");
    assert_eq!(
        std::fs::metadata(&tree.main_rs).unwrap().modified().unwrap(),
        orig_mtime,
        "user source file mtime must NEVER be mutated"
    );
    assert_eq!(std::fs::read(&tree.main_rs).unwrap(), same_len_bytes);
}

#[test]
fn revert_to_baseline_restores_pristine_snapshot_without_compile_and_advances_state() {
    let tree = Tree::new("revert-pristine");
    let ctx = tree.ctx(Knobs::default());
    let plan = tree.plan();
    let orig_bytes = std::fs::read(&tree.lib_rs).unwrap();

    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));
    tree.record_build();

    // Simulate a previous patched edit: binary on disk carries patched bytes, a live
    // delta object exists, and hot-state.json was advanced to the edited source stamp.
    tree.touch(&tree.lib_rs, "pub fn v() -> u32 { 999 }\n");
    let delta = image::delta_sidecars(&tree.rlib);
    std::fs::write(&delta.object, b"patched-obj").unwrap();
    std::fs::write(&delta.roots, b"v\n").unwrap();
    let edited_state = HotState::read(&tree.delta_dir).unwrap();
    advance_hot_state_after_patch(&tree.delta_dir, &edited_state, &[0]);

    // Overwrite published exe + uplift with simulated patched bytes and update ticket stamp.
    std::fs::write(&tree.exe, b"patched-exe").unwrap();
    let _ = publish_twin(&tree.exe, &tree.uplift());
    let mut ticket = SpliceTicket::parse(&std::fs::read_to_string(image::fast_bin_path(&tree.exe)).unwrap()).unwrap();
    ticket.stamp = artifact_stamp(&tree.exe);
    ticket.write().unwrap();

    // While still on the edited bytes, hot-state matches -> Unchanged (no redundant re-patch).
    let cue = HotCue { shape: Some("shape-1".into()), started: SystemTime::now() };
    assert_eq!(attempt(&ctx, &plan, &cue), HotOutcome::Unchanged);

    // Revert lib.rs back to original bytes -> attempt restores pristine snapshot ("exe")
    // with ZERO daemon compile_delta, removes delta sidecars, and returns Patched!
    tree.touch(&tree.lib_rs, std::str::from_utf8(&orig_bytes).unwrap());
    assert_eq!(attempt(&ctx, &plan, &cue), HotOutcome::Patched);
    assert_eq!(std::fs::read(&tree.exe).unwrap(), b"exe", "pristine snapshot must be restored");
    assert_eq!(std::fs::read(tree.uplift()).unwrap(), b"exe", "uplifted binary must match pristine snapshot");
    assert!(!delta.object.exists(), "delta object must be cleaned up on pristine revert");
    assert!(!delta.roots.exists(), "delta roots must be cleaned up on pristine revert");

    // Next build with no further edits returns Unchanged immediately.
    assert_eq!(attempt(&ctx, &plan, &cue), HotOutcome::Unchanged);
}

#[test]
fn non_unix_source_stamp_matches_unchanged_file_even_with_live_delta() {
    let tree = Tree::new("non-unix-stamp");
    let full = SourceStamp::of(&tree.lib_rs).unwrap();
    // Simulate a Windows-style SourceStamp where Unix inode metadata is absent (0, 0, 0).
    let win_stamp = SourceStamp { dev: 0, ino: 0, ctime_ns: 0, ..full };
    assert_eq!(
        win_stamp.check_allowing_revert(&tree.lib_rs, || true),
        StampCheck::Match,
        "untouched file with matching len, mtime, and content hash must stay Match even with a live delta"
    );
    // Same-size, same-mtime content edit is still caught via content_hash.
    let orig_mtime = std::fs::metadata(&tree.lib_rs).unwrap().modified().unwrap();
    let edited = b"pub fn v() -> u32 { 2 }\n";
    assert_eq!(edited.len() as u64, win_stamp.len);
    std::fs::write(&tree.lib_rs, edited).unwrap();
    std::fs::File::options().write(true).open(&tree.lib_rs).unwrap().set_modified(orig_mtime).unwrap();
    assert_eq!(
        win_stamp.check_allowing_revert(&tree.lib_rs, || true),
        StampCheck::Changed,
        "same-size same-mtime content change must still report Changed"
    );
}

#[test]
fn splice_skip_sentinel_prevents_duplicate_in_cargo_splice_and_expires_on_new_edit() {
    let tree = Tree::new("splice-skip");
    let plugin_file = tree.root.join("libwhizzler_v2.dylib");
    std::fs::write(&plugin_file, b"plugin").unwrap();
    let exe_args: Vec<String> = [
        "--crate-name",
        "app",
        "--edition=2021",
        "src/main.rs",
        "--crate-type",
        "bin",
        "--emit=dep-info,link",
        "-C",
        "extra-filename=-2",
        "-C",
        "incremental=/w/inc",
        "--out-dir",
    ]
    .iter()
    .map(|s| s.to_string())
    .chain([
        tree.shelf.join("deps").display().to_string(),
        format!("-Zcodegen-backend={}", plugin_file.display()),
    ])
    .collect();
    let mut env = unit_env(&tree, false);
    env.set("GEAR_MODE", "fast");
    env.set(names::SETUP_PRINT_ID, "cfg-1");

    tree.record_link(Some("app"));
    let mut recipe = Recipe::read(&recipe_path(&tree.exe)).unwrap();
    recipe.argv = exe_args.clone();
    recipe.envs = vec![(names::GEN_ENGINE.into(), "whizzler:1".into())];
    recipe.write().unwrap();

    tree.touch(&tree.main_rs, "fn main() { let _ = 1; }\n");
    let ask = CompileAsk {
        rustc: Path::new("rustc"),
        args: &exe_args,
        cwd: &tree.ws,
        env: &env,
        engine_id: "whizzler:1",
        plugin: &plugin_file,
        affinity: "app",
        delta_rlib: None,
        changed_files: &[],
        prune_untouched: false,
    };
    let knobs = Knobs::default();
    assert!(prepare_in_cargo_exe_splice(&ask, &knobs).is_some());

    // Simulate failed fast-edit delta compile planting the skip sentinel for these exact bytes.
    note_splice_skip(&tree.exe, std::slice::from_ref(&tree.main_rs));
    assert!(
        prepare_in_cargo_exe_splice(&ask, &knobs).is_none(),
        "must not repeat doomed compile_delta/graft inside Cargo for the same failing edit"
    );

    // Editing main.rs again automatically expires the sentinel -> splice eligible again!
    tree.touch(&tree.main_rs, "fn main() { let _ = 2; }\n");
    let edited = prepare_in_cargo_exe_splice(&ask, &knobs).expect("new edit must expire the stale splice-skip sentinel");
    assert!(!edited.exact_revert);
    // Reverting main.rs back to exact baseline bytes sets `exact_revert = true` so
    // `try_in_cargo_exe_splice` restores the pristine snapshot with zero compilation.
    tree.touch(&tree.main_rs, "fn main() {}\n");
    let reverted = prepare_in_cargo_exe_splice(&ask, &knobs).expect("revert must be splice-eligible");
    assert!(reverted.exact_revert);
    assert!(Recipe::has_any_exe(&tree.delta_dir));
}

#[test]
fn hotedit_allows_edit_in_file_with_untouched_macro_rules_and_rejects_macro_edit() {
    let tree = Tree::new("untouched-macro");
    let ctx = tree.ctx(Knobs::default());
    let orig = "macro_rules! helper_mac { ($v:expr) => { $v }; }\npub fn v() -> u32 { helper_mac!(1) }\n";
    std::fs::write(&tree.lib_rs, orig).unwrap();
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));
    tree.record_build();

    // Edit `v()` without touching `macro_rules! helper_mac` -> preflight succeeds!
    tree.touch(&tree.lib_rs, "macro_rules! helper_mac { ($v:expr) => { $v }; }\npub fn v() -> u32 { helper_mac!(2) }\n");
    let ready = tree.verdict(&ctx, &tree.plan()).expect("edit outside untouched macro_rules! must be diffable");
    assert_eq!(ready.dirty.len(), 1);
    assert_eq!(ready.dirty[0].files, vec![tree.lib_rs.clone()]);

    // Edit the macro body -> preflight rejects!
    tree.touch(&tree.lib_rs, "macro_rules! helper_mac { ($v:expr) => { ($v) + 1 }; }\npub fn v() -> u32 { helper_mac!(2) }\n");
    assert_eq!(holdback(tree.verdict(&ctx, &tree.plan())), miss("src/lib.rs changed and defines macros"));
}

#[cfg(any(unix, windows))]
#[test]
fn meta_changed_at_or_after_catches_mid_build_same_size_mtime_edit_via_ctime() {
    let tree = Tree::new("ctime-guard");
    let orig_mtime = std::fs::metadata(&tree.lib_rs).unwrap().modified().unwrap();
    let tick = if cfg!(windows) { std::time::Duration::from_millis(25) } else { std::time::Duration::from_millis(10) };
    std::thread::sleep(tick);
    let build_started = SystemTime::now();
    std::thread::sleep(tick);

    // Overwrite with same size and roll back mtime to before `build_started`: ctime is still >= build_started!
    std::fs::write(&tree.lib_rs, b"pub fn v() -> u32 { 2 }\n").unwrap();
    std::fs::File::options()
        .write(true)
        .open(&tree.lib_rs)
        .unwrap()
        .set_modified(orig_mtime)
        .unwrap();

    let meta = std::fs::metadata(&tree.lib_rs).unwrap();
    assert!(meta.modified().unwrap() < build_started, "mtime was spoofed back to before build_started");
    assert!(
        meta_changed_at_or_after(&tree.lib_rs, &meta, build_started),
        "ctime >= build_started must catch mid-build same-size-mtime edits"
    );
}

#[test]
fn source_stamp_and_macro_digest_single_read_matches_two_step() {
    let dir = crate::chores::burrow::scratch_den("hotedit-single-read");
    let macro_rs = dir.join("macros.rs");
    let plain_rs = dir.join("plain.rs");
    let invalid_utf8_rs = dir.join("bad_utf8.rs");
    let data_txt = dir.join("data.txt");

    let macro_src = "macro_rules! greet { () => { 42 }; }\npub fn f() -> u32 { greet!() }\n";
    let plain_src = "pub fn plain() -> u32 { 7 }\n";
    let bad_utf8: &[u8] = b"pub const X: &[u8] = b\"\xff\xfe\";\n";
    let data_bytes = b"not rust source\n";

    std::fs::write(&macro_rs, macro_src).unwrap();
    std::fs::write(&plain_rs, plain_src).unwrap();
    std::fs::write(&invalid_utf8_rs, bad_utf8).unwrap();
    std::fs::write(&data_txt, data_bytes).unwrap();

    // Macro-defining `.rs`: matches separate stamp hash + macro digest.
    let meta = std::fs::metadata(&macro_rs).unwrap();
    let modified = meta.modified().unwrap();
    let (stamp, macro_digest) = source_stamp_and_macro_digest(&macro_rs, &meta, modified).unwrap();
    let expected_stamp = source_stamp_from_meta(&macro_rs, &meta, modified, None).unwrap();
    assert_eq!(stamp, expected_stamp);
    assert_eq!(macro_digest, modweb::macro_definitions_digest(macro_src).unwrap());
    assert!(macro_digest.is_some());

    // Plain `.rs`: matches stamp hash and produces no macro digest.
    let meta = std::fs::metadata(&plain_rs).unwrap();
    let modified = meta.modified().unwrap();
    let (stamp, macro_digest) = source_stamp_and_macro_digest(&plain_rs, &meta, modified).unwrap();
    assert_eq!(stamp, source_stamp_from_meta(&plain_rs, &meta, modified, None).unwrap());
    assert_eq!(macro_digest, None);

    // Invalid UTF-8 `.rs`: still hashes raw bytes and skips macro digest cleanly.
    let meta = std::fs::metadata(&invalid_utf8_rs).unwrap();
    let modified = meta.modified().unwrap();
    let (stamp, macro_digest) = source_stamp_and_macro_digest(&invalid_utf8_rs, &meta, modified).unwrap();
    assert_eq!(stamp, source_stamp_from_meta(&invalid_utf8_rs, &meta, modified, None).unwrap());
    assert_eq!(macro_digest, None);

    // Non-`.rs`: keeps `source_stamp_from_meta` path and produces no macro digest.
    let meta = std::fs::metadata(&data_txt).unwrap();
    let modified = meta.modified().unwrap();
    let (stamp, macro_digest) = source_stamp_and_macro_digest(&data_txt, &meta, modified).unwrap();
    assert_eq!(stamp, source_stamp_from_meta(&data_txt, &meta, modified, None).unwrap());
    assert_eq!(macro_digest, None);

    // Removed `.rs` file: returns stamp with `content_hash == None` and no macro digest.
    let gone_rs = dir.join("gone.rs");
    let (stamp, macro_digest) = source_stamp_and_macro_digest(&gone_rs, &meta, modified).unwrap();
    assert_eq!(stamp.content_hash, None);
    assert_eq!(macro_digest, None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adopt_ancestor_hot_state_accepts_tracked_rs_dirty_paths_and_rejects_pinned_or_untracked() {
    let tree = Tree::new("adopt-ancestor");
    tree.record_build();

    // Editing a tracked `.rs` file under a nested sub-workspace (`checkout_top/ws/src/lib.rs`)
    // resolves relative to Git `checkout_top` (`tree.root`), not Cargo `tree_top` (`tree.ws`)!
    assert!(state::adopt_ancestor_hot_state(
        &tree.shelf,
        &tree.root,
        "shape-nested",
        &["ws/src/lib.rs".into()]
    ));
    let adopted = HotState::read(&tree.delta_dir).expect("adopted HotState readable");
    assert_eq!(adopted.shape, "shape-nested");

    // Editing a tracked `.rs` file directly under `tree.ws` also adopts cleanly.
    assert!(state::adopt_ancestor_hot_state(&tree.shelf, &tree.ws, "shape-adopted", &["src/lib.rs".into()]));
    let adopted = HotState::read(&tree.delta_dir).expect("adopted HotState readable");
    assert_eq!(adopted.shape, "shape-adopted");

    // Untracked new `.rs` file MUST return `false` AND delete `hot-state.json` (never mutate/leave it!).
    assert!(!state::adopt_ancestor_hot_state(&tree.shelf, &tree.ws, "shape-bad", &["src/brand_new.rs".into()]));
    assert!(
        HotState::read(&tree.delta_dir).is_none(),
        "rejected adopt_ancestor_hot_state must remove hot-state.json so hotedit cannot claim unchanged_clean"
    );

    // Pinned manifest (`Cargo.toml`) or empty dirty_paths also returns `false` and removes `hot-state.json`.
    tree.record_build();
    assert!(!state::adopt_ancestor_hot_state(&tree.shelf, &tree.ws, "shape-bad", &["Cargo.toml".into()]));
    assert!(HotState::read(&tree.delta_dir).is_none());

    tree.record_build();
    assert!(!state::adopt_ancestor_hot_state(&tree.shelf, &tree.ws, "shape-bad", &[]));
    assert!(HotState::read(&tree.delta_dir).is_none());
}

#[test]
fn live_dispatch_skips_offline_splicing_and_preserves_live_recipe() {
    let tree = Tree::new("live-dispatch-gates");
    let ctx = tree.ctx(Knobs::default());
    let plugin = tree.root.join("libwhizzler_v2.dylib");
    std::fs::write(&plugin, b"plugin").unwrap();
    let (deps_dir, backend) = (tree.shelf.join("deps").display().to_string(), format!("-Zcodegen-backend={}", plugin.display()));
    let exe_args: Vec<String> = [
        "--crate-name", "app", "--edition=2021", "src/main.rs", "--crate-type", "bin",
        "--emit=dep-info,link", "-C", "extra-filename=-2", "-C", "incremental=/w/inc",
        "--out-dir", &deps_dir, &backend,
    ].into_iter().map(String::from).collect();
    tree.record_baseline("gear", &tree.rlib, &[&tree.lib_rs]);
    tree.record_link(Some("app"));
    let mut exe_recipe = Recipe::read(&recipe_path(&tree.exe)).unwrap();
    exe_recipe.argv = exe_args.clone();
    exe_recipe.envs = vec![(names::GEN_ENGINE.into(), "whizzler:1".into())];
    exe_recipe.write().unwrap();
    tree.record_build();
    let orig_main = std::fs::read_to_string(&tree.main_rs).unwrap();
    tree.touch(&tree.main_rs, &orig_main); // copyfile revert with newer mtime
    let mut live_plan = tree.plan();
    live_plan.env.set("WHIZZLER_LIVE_DISPATCH", "1");
    let cue = HotCue { shape: Some("shape-1".into()), started: SystemTime::now() };
    assert!(tree.verdict(&ctx, &tree.plan()).is_ok(), "non-live build keeps fast-edit");
    assert_eq!(holdback(tree.verdict(&ctx, &live_plan)), skip("live dispatch is active"));
    assert!(capture_refresh_candidate(&ctx, &live_plan, &cue).is_none());
    assert_eq!(attempt(&ctx, &live_plan, &cue), HotOutcome::Skipped);
    assert!(HotState::read(&tree.delta_dir).is_none());
    assert!(Recipe::for_live_exe(&tree.uplift()).is_some());
    std::fs::write(hot_state_pending_file(&tree.delta_dir), b"tok\n1\n").unwrap();
    assert!(prepare_note_build(&live_plan, &cue).is_none());
    assert!(!hot_state_pending_file(&tree.delta_dir).exists());
    let mut env = unit_env(&tree, false);
    env.set("GEAR_MODE", "fast");
    env.set(names::SETUP_PRINT_ID, "cfg-1");
    for (val, want_some) in [(None, true), (Some("0"), true), (Some("1"), false)] {
        let mut e = env.clone();
        if let Some(v) = val { e.set("WHIZZLER_LIVE_DISPATCH", v); }
        let exe_ask = CompileAsk {
            rustc: Path::new("rustc"), args: &exe_args, cwd: &tree.ws, env: &e, engine_id: "whizzler:1",
            plugin: &plugin, affinity: "app", delta_rlib: None, changed_files: &[], prune_untouched: false,
        };
        let splice = prepare_in_cargo_exe_splice(&exe_ask, &Knobs::default());
        assert_eq!(splice.map(|r| r.exact_revert), want_some.then_some(true), "WHIZZLER_LIVE_DISPATCH={val:?}");
    }
    let rlib_args = rustc_words(&tree, "lib", &["-C", "incremental=/w/inc"]);
    let mut rlib_recipe = Recipe::read(&recipe_path(&tree.rlib)).unwrap();
    rlib_recipe.argv = rlib_args.clone();
    rlib_recipe.write().unwrap();
    assert_eq!(shape_request(&ask(&tree, &rlib_args, &env)).delta_rlib.as_deref(), Some(tree.rlib.as_path()));
    assert!(sidecar(&tree.rlib, "whizzler-abi").is_file());
    env.set("WHIZZLER_LIVE_DISPATCH", "1");
    assert_eq!(shape_request(&ask(&tree, &rlib_args, &env)).delta_rlib.as_deref(), Some(tree.rlib.as_path()));
    assert!(!sidecar(&tree.rlib, "whizzler-abi").exists());
}
