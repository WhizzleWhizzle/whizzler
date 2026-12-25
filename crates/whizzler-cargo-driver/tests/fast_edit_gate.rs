//! Fast-edit correctness gate: a `whizzler build` that patches the executable in
//! place (`hotedit/`, `splice/`) must leave a program that does what a full
//! build of the same source does.
//!
//! Builds a two-crate workspace with `whizzler build` in a fresh `WHIZZLER_HOME`,
//! then edits it, rebuilds, and runs the executable after every step. Build the
//! matching backend and daemon before running this integration test.

#![cfg(whizzler_fast_edit)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[cfg(target_os = "macos")]
const BACKEND: &str = "librustc_codegen_whizzler_v2.dylib";
#[cfg(target_os = "linux")]
const BACKEND: &str = "librustc_codegen_whizzler_v2.so";
#[cfg(windows)]
const BACKEND: &str = "rustc_codegen_whizzler_v2.dll";
const EXE: &str = std::env::consts::EXE_SUFFIX;

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(windows, target_arch = "x86_64")))]
fn build_args(extra: &[&str]) -> Vec<&'static str> {
    let mut args = vec!["build"];
    for &a in extra {
        args.push(match a {
            "--example" => "--example",
            "my-demo" => "my-demo",
            _ => unreachable!(),
        });
    }
    if cfg!(windows) {
        args.push("--landing-pads");
    }
    args
}

struct Toolset {
    whizzler: PathBuf,
    whizzlerd: PathBuf,
    plugin: PathBuf,
}

/// Returns whether the active `rustc` (honoring `RUSTC` if set) is a nightly/dev compiler.
fn active_rustc_is_nightly() -> (bool, String) {
    let rustc = env::var("RUSTC").unwrap_or_else(|_| String::from("rustc"));
    let Ok(out) = Command::new(&rustc).arg("-vV").output() else {
        return (false, format!("{rustc} (unavailable)"));
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let release = text
        .lines()
        .find_map(|l| l.strip_prefix("release: "))
        .unwrap_or("unknown")
        .trim()
        .to_string();
    let is_nightly = out.status.success() && (release.contains("nightly") || release.contains("-dev"));
    (is_nightly, release)
}

/// Resolves `whizzler`, `whizzlerd-v2` and the backend plugin, which `whizzler kit deploy`
/// installs together. Honors `WHIZZLER_BACKEND_PLUGIN` / `WHIZZLER_PLUGIN` / `WZ_GATE_PLUGIN`,
/// `WHIZZLER_POOL_EXE`, and `CARGO_TARGET_DIR`, then searches beside `whizzler` and
/// `v2/crates/wz-mir/target/{release,debug}` (preferring `release` over `debug` so a fresh
/// release build wins over a stale debug build). Returns `None` when the excluded nightly
/// `wz-mir` artifacts have not been built yet or when running under a non-nightly default
/// toolchain without explicit overrides (e.g. during a default stable `cargo test --workspace`).
fn toolset() -> Option<Toolset> {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_whizzler"));
    let dir = bin.parent().expect("whizzler binary has a parent directory").to_path_buf();
    let wz = format!("whizzler{EXE}");
    let wzd = format!("whizzlerd-v2{EXE}");

    let mut wz_candidates = vec![bin];
    if let Some(target_dir) = dir.parent() {
        for profile in ["release", "debug"] {
            let candidate = target_dir.join(profile).join(&wz);
            if !wz_candidates.contains(&candidate) {
                wz_candidates.push(candidate);
            }
        }
    }
    let whizzler = wz_candidates.into_iter().find(|p| p.is_file())?;
    let whizzler_dir = whizzler.parent().expect("whizzler binary has a parent directory");

    let explicit_plugin = ["WHIZZLER_BACKEND_PLUGIN", "WHIZZLER_PLUGIN", "WZ_GATE_PLUGIN"]
        .into_iter()
        .find_map(|k| env::var(k).ok().filter(|v| !v.is_empty()).map(PathBuf::from));
    let explicit_daemon = env::var("WHIZZLER_POOL_EXE").ok().filter(|v| !v.is_empty()).map(PathBuf::from);
    let has_explicit = explicit_plugin.is_some() || explicit_daemon.is_some();

    if !has_explicit {
        let (is_nightly, release) = active_rustc_is_nightly();
        if !is_nightly {
            eprintln!(
                "skipping fast_edit_gate: active rustc ({release}) is not nightly; \
                 run with cargo +nightly-2026-11-13 test -p whizzler-conductor --test fast_edit_gate"
            );
            return None;
        }
    }

    if let (Some(plugin), Some(whizzlerd)) = (&explicit_plugin, &explicit_daemon) {
        assert!(plugin.is_file(), "explicit plugin {} does not exist", plugin.display());
        assert!(whizzlerd.is_file(), "explicit daemon {} does not exist", whizzlerd.display());
        return Some(Toolset {
            whizzler,
            whizzlerd: whizzlerd.clone(),
            plugin: plugin.clone(),
        });
    }

    let v2_target = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(|root| root.join("v2").join("crates").join("wz-mir").join("target"));

    let mut backend_dirs: Vec<PathBuf> = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !backend_dirs.contains(&p) {
            backend_dirs.push(p);
        }
    };

    if let Some(p) = explicit_plugin.as_ref().and_then(|p| p.parent()) {
        push_unique(p.to_path_buf());
    }
    if let Some(p) = explicit_daemon.as_ref().and_then(|p| p.parent()) {
        push_unique(p.to_path_buf());
    }
    push_unique(whizzler_dir.to_path_buf());
    if let Ok(custom_target) = env::var("CARGO_TARGET_DIR")
        && !custom_target.is_empty()
    {
        let base = PathBuf::from(custom_target);
        push_unique(base.join("release"));
        push_unique(base.join("debug"));
    }
    if let Some(target_dir) = whizzler_dir.parent() {
        push_unique(target_dir.join("release"));
        push_unique(target_dir.join("debug"));
    }
    if let Some(ref v2) = v2_target {
        push_unique(v2.join("release"));
        push_unique(v2.join("debug"));
    }

    if let Some(plugin) = explicit_plugin {
        assert!(plugin.is_file(), "explicit plugin {} does not exist", plugin.display());
        let whizzlerd = backend_dirs
            .iter()
            .map(|d| d.join(&wzd))
            .find(|p| p.is_file())
            .unwrap_or_else(|| {
                panic!(
                    "explicit plugin {} set, but {wzd} was not found in {}",
                    plugin.display(),
                    backend_dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
                )
            });
        return Some(Toolset { whizzler, whizzlerd, plugin });
    }
    if let Some(whizzlerd) = explicit_daemon {
        assert!(whizzlerd.is_file(), "explicit daemon {} does not exist", whizzlerd.display());
        let plugin = backend_dirs
            .iter()
            .map(|d| d.join(BACKEND))
            .find(|p| p.is_file())
            .unwrap_or_else(|| {
                panic!(
                    "explicit daemon {} set, but {BACKEND} was not found in {}",
                    whizzlerd.display(),
                    backend_dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
                )
            });
        return Some(Toolset { whizzler, whizzlerd, plugin });
    }

    let found_dir = backend_dirs
        .iter()
        .find(|d| d.join(&wzd).is_file() && d.join(BACKEND).is_file())
        .cloned();
    if let Some(bdir) = found_dir {
        Some(Toolset {
            whizzler,
            whizzlerd: bdir.join(&wzd),
            plugin: bdir.join(BACKEND),
        })
    } else {
        eprintln!(
            "skipping fast_edit_gate: no directory holds {wzd} and {BACKEND} (looked in {}); \
             build them first: cargo build --release -p whizzler-conductor && \
             cargo +nightly-2026-11-13 build --manifest-path v2/crates/wz-mir/Cargo.toml --release",
            backend_dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
        );
        None
    }
}

/// A scratch directory, removed with its daemons when the test ends (or fails).
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        // Not `env::temp_dir()`: `whizzlerd-v2` listens on a Unix socket under `$WHIZZLER_HOME/crew/`, and under macOS's
        // `$TMPDIR` (`/var/folders/…/T/`) that path can exceed the 104-byte Unix socket limit. The daemon then
        // cannot listen, and builds quietly bypass the fast path this test is about.
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let root = if cfg!(windows) {
            env::temp_dir().join(format!("whizzler-feg-{}-{n}", std::process::id()))
        } else {
            PathBuf::from(format!("/tmp/whizzler-feg-{}-{n}", std::process::id()))
        };
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("cargo-home")).unwrap();
        Scratch { root }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn ws(&self) -> PathBuf {
        self.root.join("ws")
    }

    /// `program`, with this scratch's whizzler home and a cargo home without the
    /// user's config (no `rustc-wrapper`), and none of the caller's build settings.
    fn command(&self, program: &Path) -> Command {
        let mut cmd = Command::new(program);
        for (k, _) in env::vars_os() {
            let k = k.to_string_lossy();
            if k.starts_with("WHIZZLER") || k.starts_with("__WHIZZLER")
                || k.starts_with("CARGO_PROFILE_DEV_")
            {
                cmd.env_remove(k.as_ref());
            }
        }
        for k in [
            "RUSTC",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_TARGET_DIR",
            "CARGO_BUILD_TARGET_DIR",
            "CARGO_BUILD_RUSTC_WRAPPER",
            "CARGO_INCREMENTAL",
            "CARGO_BUILD_INCREMENTAL",
            "CARGO_TERM_COLOR",
            "NO_COLOR",
            "CI",
        ] {
            cmd.env_remove(k);
        }
        let path = env::var_os("PATH").unwrap_or_default();
        let mut paths = vec![self.home().join("bin")];
        paths.extend(env::split_paths(&path));
        cmd.env("PATH", env::join_paths(paths).unwrap())
            .env("WHIZZLER_HOME", self.home())
            .env("CARGO_HOME", self.root.join("cargo-home"))
            .env("CARGO_TERM_COLOR", "never");
        cmd
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let whizzler = self.home().join("bin").join(format!("whizzler{EXE}"));
        if whizzler.is_file() {
            let _ = self.command(&whizzler).args(["pool", "shutdown"]).output();
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

/// `whizzler kit deploy` of the toolset into the scratch home, which must install a
/// working whizzlerd: delta compiles (and so delta baselines and fast-edit
/// records) only happen through it, and without it every fast edit would miss
/// with a misleading reason ("… is not a source of a patchable crate").
///
/// `kit deploy` refuses a whizzlerd that cannot load the plugin (only a warning
/// for users). In a target dir that happens when the plugin and whizzlerd come
/// from different Cargo invocations: a workspace-wide command (`cargo test
/// --workspace`, `cargo build --workspace`) unifies features differently, so
/// it builds another `rustc_codegen_whizzler_v2` and copies it over
/// `librustc_codegen_whizzler_v2.dylib`, while `whizzlerd-v2` (built only with
/// `--bins`) still links the previous one.
fn install(scratch: &Scratch, tools: &Toolset) {
    let out = scratch
        .command(&tools.whizzler)
        .args(["kit", "deploy"])
        .arg("--plugin")
        .arg(&tools.plugin)
        .arg("--whizzlerd")
        .arg(&tools.whizzlerd)
        .output()
        .expect("spawn whizzler kit deploy");
    let log = text(&out);
    assert!(out.status.success(), "whizzler kit deploy failed:\n{log}");
    let daemon = scratch.home().join("bin").join(format!("whizzlerd-v2{EXE}"));
    assert!(
        daemon.is_file() && !log.contains("whizzlerd not installed"),
        "whizzler kit deploy did not install whizzlerd-v2, so this gate cannot exercise fast edit:\n{log}\n\
         {} and {} come from different builds. Rebuild them together right before \
         this gate: cargo +nightly-2026-11-13 build --manifest-path v2/crates/wz-mir/Cargo.toml --release",
        tools.whizzlerd.display(),
        tools.plugin.display(),
    );
}

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(windows, target_arch = "x86_64")))]
const GEN_RS: &str = r#"pub fn nums() -> impl Iterator<Item = u32> {
    0u32..3
}

pub fn label() -> &'static str {
    "v1"
}

pub struct Tag;

impl Tag {
    #[inline(never)]
    pub fn name(&self) -> &'static str {
        "tag-v1"
    }
}
"#;

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(windows, target_arch = "x86_64")))]
const USER_RS: &str = r#"pub fn run() {
    let mut out = Vec::new();
    for x in crate::gen::nums() {
        out.push(x);
        if out.len() > 8 {
            break;
        }
    }
    println!("{} {} {:?} other={:?}", crate::gen::label(), crate::gen::Tag.name(), out, other());
}

// Uses the type `nums()` is switched to below, so that type's code is already in
// the executable and a patch of `nums()` alone would apply.
fn other() -> Vec<u32> {
    let mut v = Vec::new();
    for x in std::iter::repeat(7u32).take(3) {
        v.push(x);
    }
    v
}
"#;

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(windows, target_arch = "x86_64")))]
fn write_workspace(ws: &Path) {
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"lib\", \"app\"]\nresolver = \"2\"\n"),
        ("lib/Cargo.toml", "[package]\nname = \"gatelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("lib/src/lib.rs", "mod gen;\nmod user;\npub use user::run;\n"),
        ("lib/src/gen.rs", GEN_RS),
        ("lib/src/user.rs", USER_RS),
        (
            "app/Cargo.toml",
            "[package]\nname = \"gateapp\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[[bin]]\nname = \"gate-app_cli\"\npath = \"src/main.rs\"\n\n[dependencies]\ngatelib = { path = \"../lib\" }\n",
        ),
        (
            "app/src/main.rs",
            concat!(
                "#[inline(never)]\nfn banner() -> &'static str {\n    \"bin-v1\"\n}\n\n",
                // >16 distinct modules so incremental default CGUs (256) differ from -Ccodegen-units=16.
                "mod m00 { #[inline(never)] pub fn v() -> u32 { 0 } }\n",
                "mod m01 { #[inline(never)] pub fn v() -> u32 { 1 } }\n",
                "mod m02 { #[inline(never)] pub fn v() -> u32 { 2 } }\n",
                "mod m03 { #[inline(never)] pub fn v() -> u32 { 3 } }\n",
                "mod m04 { #[inline(never)] pub fn v() -> u32 { 4 } }\n",
                "mod m05 { #[inline(never)] pub fn v() -> u32 { 5 } }\n",
                "mod m06 { #[inline(never)] pub fn v() -> u32 { 6 } }\n",
                "mod m07 { #[inline(never)] pub fn v() -> u32 { 7 } }\n",
                "mod m08 { #[inline(never)] pub fn v() -> u32 { 8 } }\n",
                "mod m09 { #[inline(never)] pub fn v() -> u32 { 9 } }\n",
                "mod m10 { #[inline(never)] pub fn v() -> u32 { 10 } }\n",
                "mod m11 { #[inline(never)] pub fn v() -> u32 { 11 } }\n",
                "mod m12 { #[inline(never)] pub fn v() -> u32 { 12 } }\n",
                "mod m13 { #[inline(never)] pub fn v() -> u32 { 13 } }\n",
                "mod m14 { #[inline(never)] pub fn v() -> u32 { 14 } }\n",
                "mod m15 { #[inline(never)] pub fn v() -> u32 { 15 } }\n",
                "mod m16 { #[inline(never)] pub fn v() -> u32 { 16 } }\n",
                "mod m17 { #[inline(never)] pub fn v() -> u32 { 17 } }\n",
                "mod m18 { #[inline(never)] pub fn v() -> u32 { 18 } }\n",
                "mod m19 { #[inline(never)] pub fn v() -> u32 { 19 } }\n\n",
                "fn main() {\n",
                "    let _ = std::hint::black_box(\n",
                "        m00::v() + m01::v() + m02::v() + m03::v() + m04::v()\n",
                "        + m05::v() + m06::v() + m07::v() + m08::v() + m09::v()\n",
                "        + m10::v() + m11::v() + m12::v() + m13::v() + m14::v()\n",
                "        + m15::v() + m16::v() + m17::v() + m18::v() + m19::v()\n",
                "    );\n",
                "    print!(\"{} \", banner());\n",
                "    gatelib::run();\n}\n"
            ),
        ),
    ];
    for (rel, content) in files {
        let p = ws.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, content).unwrap();
    }
}

fn edit(path: &Path, from: &str, to: &str) {
    let src = fs::read_to_string(path).unwrap();
    assert!(src.contains(from), "{} does not contain {from:?}", path.display());
    fs::write(path, src.replacen(from, to, 1)).unwrap();
}

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(windows, target_arch = "x86_64")))]
#[test]
fn fast_edit_matches_a_full_build() {
    let Some(tools) = toolset() else { return };
    let scratch = Scratch::new();
    let ws = scratch.ws();
    write_workspace(&ws);

    install(&scratch, &tools);

    let whizzler = scratch.home().join("bin").join(format!("whizzler{EXE}"));
    let build = || -> String {
        let out = scratch
            .command(&whizzler)
            .args(build_args(&[]))
            // say why an edit was not fast-patched
            .env("WHIZZLER_HOTEDIT_EXPLAIN", "1")
            .env("WHIZZLER_HOTEDIT_SYNC", "1")
            .env("WHIZZLER_DELTA_TRACE", "1")
            .current_dir(&ws)
            .output()
            .expect("spawn whizzler build");
        let log = text(&out);
        assert!(out.status.success(), "whizzler build failed:\n{log}");
        log
    };
    let run = || -> String {
        // Cargo publishes the explicit target name, even when rustc links gate_app_cli.
        let exe = ws.join(format!("target/debug/gate-app_cli{EXE}"));
        let out = Command::new(&exe).output().unwrap_or_else(|e| panic!("run {}: {e}", exe.display()));
        assert!(out.status.success(), "{} failed:\n{}", exe.display(), text(&out));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let gen_rs = ws.join("lib/src/gen.rs");
    let main_rs = ws.join("app/src/main.rs");

    build();
    assert_eq!(run(), "bin-v1 v1 tag-v1 [0, 1, 2] other=[7, 7, 7]", "full build");

    // Edit #1 right after the cold build: body-only edit to a method inside an `impl` block
    // must fast-patch without invalidating the enclosing `DefKind::Impl` owner.
    edit(&gen_rs, "\"tag-v1\"", "\"tag-v2\"");
    let log0 = build();
    assert!(log0.contains("Fast-patched "), "first impl-method edit after cold build was not fast-patched:\n{log0}");
    assert_eq!(run(), "bin-v1 v1 tag-v2 [0, 1, 2] other=[7, 7, 7]", "first impl-method edit");
    assert!(!ws.join(format!("target/debug/gate_app_cli{EXE}")).exists());

    // A revert publishes the unpatched baseline through a separate path.
    edit(&gen_rs, "\"tag-v2\"", "\"tag-v1\"");
    let revert = build();
    assert!(revert.contains("Fast-patched "), "revert was not fast-patched:\n{revert}");
    assert_eq!(run(), "bin-v1 v1 tag-v1 [0, 1, 2] other=[7, 7, 7]", "reverted edit");
    edit(&gen_rs, "\"tag-v1\"", "\"tag-v2\"");
    assert!(build().contains("Fast-patched "));

    // Binary crate edit: editing a non-generic function in `app/src/main.rs` must also fast-patch.
    edit(&main_rs, "\"bin-v1\"", "\"bin-v2\"");
    let log_bin = build();
    assert!(log_bin.contains("Fast-patched "), "binary-crate edit was not fast-patched:\n{log_bin}");
    assert_eq!(run(), "bin-v2 v1 tag-v2 [0, 1, 2] other=[7, 7, 7]", "binary-crate edit:\n{log_bin}");

    // Edit a free function in the library crate.
    edit(&gen_rs, "\"v1\"", "\"v2\"");
    let log1 = build();
    assert!(log1.contains("Fast-patched "), "free-fn edit was not fast-patched:\n{log1}");
    assert_eq!(run(), "bin-v2 v2 tag-v2 [0, 1, 2] other=[7, 7, 7]", "free-fn edit");
    edit(&gen_rs, "\"v2\"", "\"v3\"");
    let log = build();
    assert!(log.contains("Fast-patched "), "a body-only edit was not fast-patched, so this gate tests nothing:\n{log}");
    assert_eq!(run(), "bin-v2 v3 tag-v2 [0, 1, 2] other=[7, 7, 7]", "fast-patched edit");

    // Only the hidden type behind `-> impl Iterator` changes. Its caller in `user.rs` is compiled
    // against `Range<u32>`, so patching `nums()` alone made it print `[3, 4, 5, 6]`.
    edit(&gen_rs, "0u32..3", "std::iter::repeat(7u32).take(3)");
    let log = build();
    assert_eq!(run(), "bin-v2 v3 tag-v2 [7, 7, 7] other=[7, 7, 7]", "edit of an `-> impl Trait` body:\n{log}");

    // And the fast path still works afterwards.
    edit(&gen_rs, "\"v3\"", "\"v4\"");
    let log = build();
    assert!(log.contains("Fast-patched "), "body-only edit after the fallback was not fast-patched:\n{log}");
    assert_eq!(run(), "bin-v2 v4 tag-v2 [7, 7, 7] other=[7, 7, 7]", "fast-patched edit after the fallback");

    // Adding a brand-new private helper function and calling it from an edited function
    // must also fast-patch in place (placed into `__WHIZZLER_P` alongside the edited caller).
    edit(
        &gen_rs,
        "\"v4\"\n}",
        "helper_label()\n}\n\n#[inline(never)]\nfn helper_label() -> &'static str {\n    \"v5-helper\"\n}",
    );
    let log = build();
    assert!(log.contains("Fast-patched "), "adding a new private helper fn was not fast-patched:\n{log}");
    assert_eq!(run(), "bin-v2 v5-helper tag-v2 [7, 7, 7] other=[7, 7, 7]", "fast-patched edit with new private helper");

    // Calling a brand-new generic monomorphization (`core::hint::black_box::<&str>`)
    // that was not instantiated in the previous binary must still fast-patch in place.
    edit(&gen_rs, "\"v5-helper\"", "std::hint::black_box(\"v6-generic\")");
    let log = build();
    assert!(log.contains("Fast-patched "), "edit introducing a new generic callee was not fast-patched:\n{log}");
    assert_eq!(run(), "bin-v2 v6-generic tag-v2 [7, 7, 7] other=[7, 7, 7]", "fast-patched edit with new generic callee");

    // Introducing a trait-object vtable (`&dyn Fn() -> &'static str`, which carries a
    // `FnOnce::call_once{{vtable.shim}}` entry) inside an edited function must lower the
    // vtable shim declared during `finalize_constants()` into `delta.o` instead of leaving
    // an unresolved symbol in `__DATA,__const`.
    edit(
        &gen_rs,
        "std::hint::black_box(\"v6-generic\")",
        "{\n    let f: &dyn Fn() -> &'static str = &|| \"v6b-vtable\";\n    f()\n}",
    );
    let log = build();
    assert!(log.contains("Fast-patched "), "edit introducing a dyn Fn vtable was not fast-patched:\n{log}");
    assert_eq!(run(), "bin-v2 v6b-vtable tag-v2 [7, 7, 7] other=[7, 7, 7]", "fast-patched edit with dyn Fn vtable");

    // WHIZZLER_TIME=1 must apply only to the build that sets it and never persist
    // into warm whizzlerd workers on subsequent builds.
    let timed_out = scratch
        .command(&whizzler)
        .args(build_args(&[]))
        .env("WHIZZLER_TIME", "1")
        .env("WHIZZLER_HOTEDIT_OFF", "1")
        .current_dir(&ws)
        .output()
        .expect("spawn timed whizzler build");
    assert!(timed_out.status.success(), "timed build failed:\n{}", text(&timed_out));

    edit(&gen_rs, "\"v6b-vtable\"", "std::hint::black_box(\"v7-quiet\")");
    let quiet_out = scratch
        .command(&whizzler)
        .args(build_args(&[]))
        .env("WHIZZLER_HOTEDIT_OFF", "1")
        .current_dir(&ws)
        .output()
        .expect("spawn quiet whizzler build");
    let quiet_log = text(&quiet_out);
    assert!(quiet_out.status.success(), "quiet build failed:\n{quiet_log}");
    assert!(
        !quiet_log.contains("[whizzler] cgu ") && !quiet_log.contains("[whizzler] phases (ms):"),
        "WHIZZLER_TIME=1 leaked into a subsequent build:\n{quiet_log}"
    );
    assert_eq!(run(), "bin-v2 v7-quiet tag-v2 [7, 7, 7] other=[7, 7, 7]", "quiet edit after WHIZZLER_TIME=1");

    // Editing a non-async function to hold a `Box::pin(async { ... })` coroutine
    // whose interior layout changes must fail closed cleanly and run the new coroutine.
    edit(
        &gen_rs,
        "std::hint::black_box(\"v7-quiet\")",
        "{\n    use std::future::Future;\n    use std::task::{Context, Poll, Waker};\n    let mut fut: std::pin::Pin<Box<dyn Future<Output = &'static str>>> = Box::pin(async {\n        let buf = [1u8; 64];\n        std::hint::black_box(buf[0]);\n        \"v8-coro-small\"\n    });\n    let waker = Waker::noop();\n    let mut cx = Context::from_waker(waker);\n    match fut.as_mut().poll(&mut cx) { Poll::Ready(v) => v, Poll::Pending => unreachable!() }\n}",
    );
    let _ = build();
    assert_eq!(run(), "bin-v2 v8-coro-small tag-v2 [7, 7, 7] other=[7, 7, 7]", "non-async fn with small coroutine");
    edit(&gen_rs, "[1u8; 64]", "[2u8; 4096]");
    edit(&gen_rs, "\"v8-coro-small\"", "\"v8-coro-large\"");
    let coro_log = build();
    assert!(!coro_log.contains("Fast-patched "), "changing a nested coroutine inside a non-async fn must fail closed:\n{coro_log}");
    assert_eq!(run(), "bin-v2 v8-coro-large tag-v2 [7, 7, 7] other=[7, 7, 7]", "non-async fn after coroutine growth");
}

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(windows, target_arch = "x86_64")))]
#[test]
fn first_regular_incremental_edit_after_cold_build_patches_without_fallback() {
    let Some(tools) = toolset() else { return };
    let scratch = Scratch::new();
    let ws = scratch.ws();
    write_workspace(&ws);

    install(&scratch, &tools);

    let whizzler = scratch.home().join("bin").join(format!("whizzler{EXE}"));
    let run_exe = || -> String {
        let exe = ws.join(format!("target/debug/gate-app_cli{EXE}"));
        let out = Command::new(&exe).output().unwrap_or_else(|e| panic!("run {}: {e}", exe.display()));
        assert!(out.status.success(), "{} failed:\n{}", exe.display(), text(&out));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    // Cold build without WHIZZLER_SPLICE_REPORT.
    let cold = scratch.command(&whizzler).args(build_args(&[])).current_dir(&ws).output().expect("cold build");
    assert!(cold.status.success(), "cold build failed:\n{}", text(&cold));
    assert_eq!(run_exe(), "bin-v1 v1 tag-v1 [0, 1, 2] other=[7, 7, 7]");

    // Cold builds skip `-Cincremental` on workspace rlibs (`hotedit_shapes_workspace_rlibs_for_a_baseline`)
    // to avoid 0%-hit dep-graph writes, while still recording `gatelib`'s `.whizzler-abi` baseline
    // so Edit 1 patch-links directly and seeds Cargo's finalized incremental session.
    let delta_dir = ws.join("target/debug/.whizzler-delta");
    let has_gatelib_baseline = fs::read_dir(&delta_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            let n = e.file_name().to_string_lossy().into_owned();
            n.starts_with("libgatelib-") && n.ends_with(".rlib.whizzler-abi")
        });
    assert!(
        has_gatelib_baseline,
        "cold build did not record gatelib's delta ABI baseline under {}",
        delta_dir.display()
    );

    let incr_root = ws.join("target/debug/incremental");
    let has_finalized_gatelib = |root: &Path| -> bool {
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            if let Ok(rd) = fs::read_dir(&dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        let name = entry.file_name();
                        let name_s = name.to_string_lossy();
                        if name_s.starts_with("s-")
                            && !name_s.ends_with("-working")
                            && p.join("dep-graph.bin").is_file()
                            && p.join("query-cache.bin").is_file()
                            && p.parent()
                                .and_then(|par| par.file_name())
                                .is_some_and(|n| n.to_string_lossy().starts_with("gatelib-"))
                        {
                            return true;
                        }
                        stack.push(p);
                    }
                }
            }
        }
        false
    };

    // First regular incremental edit (WHIZZLER_HOTEDIT_OFF=1) with WHIZZLER_SPLICE_REPORT=1:
    // 1) Toggling WHIZZLER_SPLICE_REPORT must not invalidate config_id / rebuild unchanged deps.
    // 2) patch_link must patch the delta rlib directly against the cold snapshot without falling back.
    let gen_rs = ws.join("lib/src/gen.rs");
    edit(&gen_rs, "\"v1\"", "\"v2-direct-delta\"");
    let first_edit = scratch
        .command(&whizzler)
        .args(build_args(&[]))
        .env("WHIZZLER_HOTEDIT_OFF", "1")
        .env("WHIZZLER_SPLICE_REPORT", "1")
        .env("WHIZZLER_DELTA_TRACE", "1")
        .current_dir(&ws)
        .output()
        .expect("first regular edit");
    let log1 = text(&first_edit);
    assert!(first_edit.status.success(), "first regular edit failed:\n{log1}");
    assert!(
        !log1.contains("delta patch abandoned"),
        "first regular incremental edit after cold build fell back to full recompile:\n{log1}"
    );
    assert!(
        log1.contains("Patch-linked "),
        "first regular incremental edit did not patch-link:\n{log1}"
    );
    assert_eq!(run_exe(), "bin-v1 v2-direct-delta tag-v1 [0, 1, 2] other=[7, 7, 7]");

    // Verify whizzlerd finalized Cargo's incremental session directory for gatelib on delta_hit.
    // Poll briefly because whizzlerd sends `early_reply` inside `after_analysis` before
    // `rustc_driver` finishes writing `dep-graph.bin` and `finalize_incremental_sessions` runs.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut found_finalized = false;
    while !found_finalized && std::time::Instant::now() < deadline {
        found_finalized = has_finalized_gatelib(&incr_root);
        if !found_finalized {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    }
    assert!(found_finalized, "whizzlerd did not finalize gatelib's Cargo incremental session after delta_hit");

    // A full recompile in DirectDelta (e.g. WHIZZLER_DELTA=refresh) must unmap
    // `/whizzler-workspace` back to real paths in `.d` while keeping matching
    // `--remap-path-prefix` flags in `fast-crates/*.json` so the incremental
    // dep-graph stays warm across cold -> Edit 1 -> fast-patch.
    edit(&gen_rs, "\"v2-direct-delta\"", "\"v3-refresh\"");
    let refresh_out = scratch
        .command(&whizzler)
        .args(build_args(&[]))
        .env("WHIZZLER_HOTEDIT_OFF", "1")
        .env("WHIZZLER_DELTA", "refresh")
        .current_dir(&ws)
        .output()
        .expect("refresh build");
    let refresh_log = text(&refresh_out);
    assert!(refresh_out.status.success(), "refresh build failed:\n{refresh_log}");
    assert_eq!(run_exe(), "bin-v1 v3-refresh tag-v1 [0, 1, 2] other=[7, 7, 7]");
    fn collect_dep_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_dep_files(&p, out);
            } else if p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("gatelib-") && n.ends_with(".d"))
            {
                out.push(p);
            }
        }
    }
    let mut dep_files = Vec::new();
    collect_dep_files(&ws.join("target/debug"), &mut dep_files);
    assert!(!dep_files.is_empty(), "expected gatelib-*.d after DirectDelta refresh");
    for d in dep_files {
        let content = fs::read_to_string(&d).unwrap();
        assert!(
            !content.contains("/whizzler-workspace"),
            "DirectDelta leaked /whizzler-workspace into {}:\n{content}",
            d.display()
        );
    }
    let fast_crate_json = fs::read_dir(ws.join("target/debug/.whizzler-delta/recipes"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("libgatelib-") && n.ends_with(".rlib.recipe.json"))
        })
        .expect("expected libgatelib fast-crate json after DirectDelta refresh");
    let fast_crate_text = fs::read_to_string(&fast_crate_json).unwrap();
    #[cfg(unix)]
    assert!(
        fast_crate_text.contains("--remap-path-prefix="),
        "DirectDelta fast-crate json dropped --remap-path-prefix:\n{fast_crate_text}"
    );
    assert!(
        !fast_crate_text.contains("WHIZZLER_DELTA"),
        "DirectDelta refresh leaked WHIZZLER_DELTA into fast-crate json:\n{fast_crate_text}"
    );

    // Verify that `rm -rf target` still hits the store for cold-incremental units.
    edit(&gen_rs, "\"v3-refresh\"", "\"v1\"");
    fs::remove_dir_all(ws.join("target")).unwrap();
    let replay_out = scratch
        .command(&whizzler)
        .args(build_args(&[]))
        .env("WHIZZLER_REPLAY", "0")
        .current_dir(&ws)
        .output()
        .expect("store-hit rebuild");
    let replay_log = text(&replay_out);
    assert!(replay_out.status.success(), "store-hit rebuild failed:\n{replay_log}");
    assert!(
        replay_log.contains("units from the whizzler depot") && !replay_log.contains("Restored 0 of"),
        "expected store hits after rm -rf target on cold-incremental units:\n{replay_log}"
    );
    assert_eq!(run_exe(), "bin-v1 v1 tag-v1 [0, 1, 2] other=[7, 7, 7]");
}

#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), all(windows, target_arch = "x86_64")))]
#[test]
fn fast_edit_updates_cargo_example_in_examples_subdir() {
    let Some(tools) = toolset() else { return };
    let scratch = Scratch::new();
    let ws = scratch.ws();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(ws.join("examples")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname = \"exgate\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[workspace]\n",
    )
    .unwrap();
    fs::write(ws.join("src/lib.rs"), "#[inline(never)]\npub fn label() -> &'static str {\n    \"lib-v1\"\n}\n").unwrap();
    fs::write(
        ws.join("examples/my-demo.rs"),
        "#[inline(never)]\nfn tag() -> &'static str {\n    \"ex-v1\"\n}\nfn main() {\n    println!(\"{} {}\", exgate::label(), tag());\n}\n",
    )
    .unwrap();

    install(&scratch, &tools);

    let whizzler = scratch.home().join("bin").join(format!("whizzler{EXE}"));
    let build = || -> String {
        let out = scratch
            .command(&whizzler)
            .args(build_args(&["--example", "my-demo"]))
            .env("WHIZZLER_HOTEDIT_EXPLAIN", "1")
            .env("WHIZZLER_HOTEDIT_SYNC", "1")
            .env("WHIZZLER_DELTA_TRACE", "1")
            .current_dir(&ws)
            .output()
            .expect("spawn whizzler build --example");
        let log = text(&out);
        assert!(out.status.success(), "whizzler build --example failed:\n{log}");
        log
    };
    let run_ex = || -> String {
        let exe = ws.join(format!("target/debug/examples/my-demo{EXE}"));
        let out = Command::new(&exe).output().unwrap_or_else(|e| panic!("run {}: {e}", exe.display()));
        assert!(out.status.success(), "{} failed:\n{}", exe.display(), text(&out));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };

    build();
    assert_eq!(run_ex(), "lib-v1 ex-v1");

    edit(&ws.join("src/lib.rs"), "\"lib-v1\"", "\"lib-v2\"");
    let log1 = build();
    assert!(log1.contains("Fast-patched "), "lib edit for --example did not fast-patch:\n{log1}");
    assert_eq!(run_ex(), "lib-v2 ex-v1");
    assert!(!ws.join(format!("target/debug/my-demo{EXE}")).exists(), "must not publish example binary at target/debug/<name>");

    edit(&ws.join("examples/my-demo.rs"), "\"ex-v1\"", "\"ex-v2\"");
    let log2 = build();
    assert!(log2.contains("Fast-patched "), "example source edit did not fast-patch:\n{log2}");
    assert_eq!(run_ex(), "lib-v2 ex-v2");
    assert!(!ws.join(format!("target/debug/my-demo{EXE}")).exists(), "must not publish example binary at target/debug/<name>");
}

#[cfg(all(target_arch = "x86_64", unix))]
#[test]
fn x86_64_patches_leaf_edits_and_recovers_after_fallback() {
    let Some(tools) = toolset() else { return };
    let scratch = Scratch::new();
    let ws = scratch.ws();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(ws.join("Cargo.toml"),
        "[package]\nname = \"leaf-test\"\nversion = \"0.1.0\"\nedition = \"2021\"\n").unwrap();
    let lib = ws.join("src/lib.rs");
    let bin = ws.join("src/main.rs");
    fs::write(&lib, "#[inline(never)]\npub fn answer() -> u32 { 1234 }\n").unwrap();
    fs::write(&bin, concat!(
        "#[inline(never)]\nfn tag() -> u32 { 4321 }\n",
        "fn main() { println!(\"{} {}\", leaf_test::answer(), tag()); }\n",
    )).unwrap();

    install(&scratch, &tools);
    let whizzler = scratch.home().join("bin/whizzler");
    let check = |expected: &str, fast: bool, enabled: bool| {
        let out = scratch.command(&whizzler).arg("build")
            .env("WHIZZLER_HOTEDIT_EXPLAIN", "1")
            .env("WHIZZLER_HOTEDIT_SYNC", "1")
            .env("WHIZZLER_DELTA_TRACE", "1")
            .env("WHIZZLER_HOTEDIT_OFF", if enabled { "0" } else { "1" })
            .current_dir(&ws).output().unwrap();
        let log = text(&out);
        assert!(out.status.success(), "build failed:\n{log}");
        assert_eq!(log.contains("Fast-patched "), fast, "{log}");
        let result = Command::new(ws.join("target/debug/leaf-test")).output().unwrap();
        assert!(result.status.success(), "run failed: {}\n{log}", text(&result));
        assert_eq!(text(&result).trim(), expected, "{log}");
    };
    check("1234 4321", false, true);
    edit(&bin, "4321", "4322");
    check("1234 4322", true, true);
    edit(&bin, "4322", "4323");
    check("1234 4323", true, true);
    // A non-leaf edit must take the regular build path.
    edit(&bin, "4323", "std::hint::black_box(9876)");
    check("1234 9876", false, true);
    edit(&lib, "1234", "2345");
    check("2345 9876", true, true);
    edit(&lib, "2345", "3456");
    check("3456 9876", false, false);

    // The no-op path would otherwise copy the damaged snapshot verbatim.
    let snapshot = fs::read_dir(ws.join("target/debug/.whizzler-delta")).unwrap()
        .flatten().map(|entry| entry.path())
        .find(|p| p.extension().is_some_and(|ext| ext == "x64base")).unwrap();
    fs::write(snapshot, "invalid executable").unwrap();
    edit(&lib, "3456", "3456 /* comment only */");
    check("3456 9876", false, true);
}
