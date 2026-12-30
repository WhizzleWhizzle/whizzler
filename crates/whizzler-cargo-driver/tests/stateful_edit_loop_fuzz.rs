//! Stateful dev builds against a numeric model and a clean stock Cargo build.
//! Set WHIZZLER_BACKEND_PLUGIN to opt in. Replay a trace with WZ_EDIT_FUZZ_START,
//! WZ_EDIT_FUZZ_SEEDS=1 and WZ_EDIT_FUZZ_STEPS (edits after the cold build).

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use Mutation::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mutation {
    EditLeafBody,
    EditUpstreamBody,
    EditMidBody,
    EditUpstreamInlineBody,
    EditConstValue,
    EditUpstreamSignature,
    EditStructLayout,
    AddPrivateHelperInLeaf,
    EditVisibilityAndBreak,
    SameSizeSameMtimeEdit,
    NoOpRebuild,
    InjectTypeErrorAndRecover,
    FreshWorktreeClone,
}

const EDITS: [Mutation; 13] = [
    EditLeafBody,
    EditUpstreamBody,
    EditMidBody,
    EditUpstreamInlineBody,
    EditConstValue,
    EditUpstreamSignature,
    EditStructLayout,
    AddPrivateHelperInLeaf,
    EditVisibilityAndBreak,
    SameSizeSameMtimeEdit,
    NoOpRebuild,
    InjectTypeErrorAndRecover,
    FreshWorktreeClone,
];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn mutations(seed: u64) -> impl Iterator<Item = Mutation> {
    let mut rng = SplitMix64(seed);
    let mut bag = Vec::new();
    std::iter::repeat_with(move || {
        if bag.is_empty() {
            bag.extend(EDITS);
        }
        let index = rng.next() % bag.len() as u64;
        bag.swap_remove(index as usize)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    Private,
    Type,
}

impl Fault {
    fn code(self) -> &'static str {
        match self {
            Self::Private => "E0603",
            Self::Type => "E0308",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct WorkspaceModel {
    leaf: i64,
    step: i64,
    mid: i64,
    mix: i64,
    scale: i64,
    third: bool,
    wide: bool,
    helper: u64,
    fixed: i64,
}

impl WorkspaceModel {
    fn cold() -> Self {
        Self { leaf: 6, step: 5, mid: 4, mix: 2, scale: 3, third: false, wide: false, helper: 0, fixed: 1000 }
    }

    // Faults are transient overlays. Removing one always gives the last valid model.
    fn apply(&mut self, edit: Mutation) -> Option<Fault> {
        match edit {
            EditLeafBody => self.leaf = self.leaf.wrapping_add(1),
            EditUpstreamBody => self.step = self.step.wrapping_add(1),
            EditMidBody => self.mid = self.mid.wrapping_add(1),
            EditUpstreamInlineBody => self.mix = self.mix.wrapping_add(1),
            EditConstValue => self.scale = self.scale.wrapping_add(1),
            EditUpstreamSignature => self.third = !self.third,
            EditStructLayout => self.wide = !self.wide,
            AddPrivateHelperInLeaf => self.helper += 1,
            EditVisibilityAndBreak => return Some(Fault::Private),
            SameSizeSameMtimeEdit => self.fixed = 3000 - self.fixed,
            InjectTypeErrorAndRecover => return Some(Fault::Type),
            NoOpRebuild | FreshWorktreeClone => {}
        }
        None
    }

    fn expected_output(&self) -> String {
        let x = 11_i64;
        let compute = |a: i64| a.wrapping_mul(5).wrapping_add(self.scale).wrapping_add(if self.third { 7 } else { 0 });
        let base = x.wrapping_mul(3).wrapping_add(self.step);
        let mixed = x.wrapping_mul(self.mix);
        let mid = compute(x).wrapping_add(1).wrapping_add(base).wrapping_add(mixed).wrapping_add(self.mid);
        let ext = compute(x.wrapping_add(1));
        let leaf = x.wrapping_mul(self.leaf).wrapping_add(self.fixed);
        let metrics = base.wrapping_add(mixed).wrapping_add(if self.wide { x.wrapping_mul(2) } else { 0 });
        let extra = if self.helper == 0 { 0 } else { x.wrapping_add(self.helper as i64) };
        format!("OUT:{mid}:{ext}:{leaf}:{metrics}:{extra}\n")
    }

    fn sources(&self, fault: Option<Fault>) -> [(&'static str, String); 6] {
        let (param, term, arg) = if self.third { (", c: i64", ".wrapping_add(c)", ", 7") } else { ("", "", "") };
        let (field, init, read) = if self.wide {
            (", pub bonus: i64", ", bonus: x.wrapping_mul(2)", ".wrapping_add(m.bonus)")
        } else {
            ("", "", "")
        };
        let vis = if fault == Some(Fault::Private) { "pub(crate)" } else { "pub" };
        let input = if fault == Some(Fault::Type) { "false" } else { "11" };

        let core = format!(
            r#"pub mod math;
pub mod untouched;
pub use math::core_step;
pub const SCALE: i64 = {};
pub struct Metrics {{ pub base: i64, pub mixed: i64{field} }}
#[inline]
pub fn inline_mix(x: i64) -> i64 {{ x.wrapping_mul({}) }}
pub fn compute(a: i64, b: i64{param}) -> i64 {{
    a.wrapping_mul(5).wrapping_add(b){term}
}}
"#,
            self.scale, self.mix
        );
        let math = format!(
            r#"#[inline(never)]
pub fn core_step(x: i64) -> i64 {{ x.wrapping_mul(3).wrapping_add({}) }}
{vis} fn visible(x: i64) -> i64 {{ x.wrapping_add(1) }}
"#,
            self.step
        );
        let mid = format!(
            r#"pub fn metrics(x: i64) -> corelib::Metrics {{
    corelib::Metrics {{ base: corelib::math::core_step(x), mixed: corelib::inline_mix(x){init} }}
}}
pub fn mid_calc(x: i64) -> i64 {{
    let m = metrics(x);
    let y = corelib::compute(x, corelib::SCALE{arg});
    corelib::math::visible(y).wrapping_add(m.base).wrapping_add(m.mixed).wrapping_add({})
}}
"#,
            self.mid
        );
        let ext = format!(
            "pub fn ext_calc(x: i64) -> i64 {{ corelib::compute(x.wrapping_add(1), corelib::SCALE{arg}) }}\n"
        );
        let mut helpers = format!(
            "pub fn leaf_calc(x: i64) -> i64 {{ x.wrapping_mul({}).wrapping_add({}) }}\n",
            self.leaf, self.fixed
        );
        let extra = if self.helper == 0 {
            "0_i64".to_owned()
        } else {
            let n = self.helper;
            writeln!(helpers, "pub(super) fn extra_{n}(x: i64) -> i64 {{ x.wrapping_add({n}) }}").unwrap();
            format!("helpers::extra_{n}(x)")
        };
        let main = format!(
            r#"mod helpers;
mod untouched_guard;
fn main() {{
    let _guard = untouched_guard::Guard::new();
    let x: i64 = {input};
    let mid = midlib::mid_calc(x);
    let ext = extlib::ext_calc(x);
    let leaf = helpers::leaf_calc(x);
    let m = midlib::metrics(x);
    let metrics = m.base.wrapping_add(m.mixed){read};
    let extra = {extra};
    println!("OUT:{{mid}}:{{ext}}:{{leaf}}:{{metrics}}:{{extra}}");
}}
"#
        );
        [
            ("corelib/src/lib.rs", core),
            ("corelib/src/math.rs", math),
            ("midlib/src/lib.rs", mid),
            ("extlib/src/lib.rs", ext),
            (HELPERS, helpers),
            ("app/src/main.rs", main),
        ]
    }
}

const HELPERS: &str = "app/src/helpers.rs";

const STATIC_FILES: &[(&str, &str)] = &[
    ("Cargo.toml", "[workspace]\nmembers = [\"corelib\", \"midlib\", \"extlib\", \"app\"]\nresolver = \"2\"\n"),
    ("corelib/Cargo.toml", "[package]\nname = \"corelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
    ("midlib/Cargo.toml", r#"[package]
name = "midlib"
version = "0.1.0"
edition = "2021"
[dependencies]
corelib = { path = "../corelib" }
"#),
    ("extlib/Cargo.toml", r#"[package]
name = "extlib"
version = "0.1.0"
edition = "2021"
[dependencies]
corelib = { path = "../corelib" }
"#),
    ("app/Cargo.toml", r#"[package]
name = "app"
version = "0.1.0"
edition = "2021"
[dependencies]
midlib = { path = "../midlib" }
extlib = { path = "../extlib" }
"#),
    ("corelib/src/untouched.rs", r#"pub struct Token {
    #[expect(dead_code, reason = "raii guard")]
    guard: i32,
}
"#),
    ("app/src/untouched_guard.rs", r#"pub struct Guard {
    #[expect(dead_code, reason = "drop guard")]
    keep: u8,
}
impl Guard {
    pub fn new() -> Self { Self { keep: 1 } }
}
"#),
];

fn new_tree(ws: &Path, model: &WorkspaceModel, from: Option<&Path>) -> io::Result<()> {
    fs::create_dir(ws)?;
    let install = |name: &str, contents: &str| -> io::Result<()> {
        let path = ws.join(name);
        fs::create_dir_all(path.parent().unwrap())?;
        if let Some(src) = from {
            fs::copy(src.join(name), path)?;
        } else {
            fs::write(path, contents)?;
        }
        Ok(())
    };
    for &(name, contents) in STATIC_FILES {
        install(name, contents)?;
    }
    for (name, contents) in model.sources(None) {
        install(name, &contents)?;
    }
    if let Some(src) = from
        && src.join("Cargo.lock").is_file()
    {
        install("Cargo.lock", "")?;
    }
    init_git_repo(ws)?;
    Ok(())
}

fn init_git_repo(ws: &Path) -> io::Result<()> {
    for args in [
        &["init", "-q"][..],
        &["config", "user.email", "fuzz@whizzler.local"][..],
        &["config", "user.name", "whizzler-fuzz"][..],
        &["add", "."][..],
        &["commit", "-q", "-m", "init"][..],
    ] {
        let out = Command::new("git").args(args).current_dir(ws).output()?;
        if !out.status.success() {
            return Err(io::Error::other(format!("git {args:?} failed: {}", report(&out))));
        }
    }
    Ok(())
}

fn update(ws: &Path, model: &WorkspaceModel, fault: Option<Fault>, preserve: bool) -> io::Result<()> {
    let mut restored = false;
    for (name, contents) in model.sources(fault) {
        let path = ws.join(name);
        let old = fs::read(&path)?;
        if old == contents.as_bytes() {
            continue;
        }
        if preserve {
            if name != HELPERS || old.len() != contents.len() || old.iter().zip(contents.as_bytes()).filter(|(a, b)| a != b).count() != 1 {
                return Err(io::Error::other("expected a single digit edit in helpers.rs"));
            }
            let mtime = path.metadata()?.modified()?;
            std::thread::sleep(Duration::from_millis(25));
            fs::write(&path, contents)?;
            fs::File::options().write(true).open(&path)?.set_modified(mtime)?;
            if path.metadata()?.modified()? != mtime {
                return Err(io::Error::other("mtime restoration failed"));
            }
            restored = true;
        } else {
            fs::write(path, contents)?;
        }
    }
    if preserve && !restored {
        return Err(io::Error::other("missing same-mtime edit"));
    }
    Ok(())
}

fn configured_file(name: &str) -> Option<PathBuf> {
    let value = env::var_os(name).filter(|v| !v.is_empty())?;
    let path = std::path::absolute(value).unwrap();
    assert!(path.is_file(), "{name} is not a file: {}", path.display());
    Some(path)
}

struct Tools {
    driver: PathBuf,
    plugin: PathBuf,
    daemon: PathBuf,
    core: Option<PathBuf>,
}

impl Tools {
    fn discover() -> Option<Self> {
        let plugin = configured_file("WHIZZLER_BACKEND_PLUGIN")?;
        let driver = configured_file("WHIZZLER_BIN").unwrap_or_else(|| env!("CARGO_BIN_EXE_whizzler").into());
        let daemon = configured_file("WHIZZLER_POOL_EXE")
            .or_else(|| configured_file("WHIZZLER_DAEMON_BIN"))
            .unwrap_or_else(|| {
                let name = format!("whizzlerd-v2{}", env::consts::EXE_SUFFIX);
                [plugin.with_file_name(&name), driver.with_file_name(&name)]
                    .into_iter()
                    .find(|p| p.is_file())
                    .unwrap_or_else(|| panic!("missing {name} beside plugin or driver, set WHIZZLER_POOL_EXE"))
            });
        let core = configured_file("WHIZZLER_CORE_LIB").or_else(|| {
            let path = plugin.with_file_name(format!("{}whizzler_core{}", env::consts::DLL_PREFIX, env::consts::DLL_SUFFIX));
            path.is_file().then_some(path)
        });
        Some(Self { driver, plugin, daemon, core })
    }
}

fn clean_command(program: &Path, cwd: &Path) -> Command {
    let mut cmd = Command::new(program);
    cmd.current_dir(cwd);
    for (key, _) in env::vars_os() {
        let name = key.to_string_lossy().to_ascii_uppercase();
        if name.starts_with("WHIZZLER")
            || name.starts_with("__WHIZZLER")
            || matches!(
                name.as_str(),
                "CARGO_TARGET_DIR" | "CARGO_BUILD_TARGET_DIR" | "CARGO_BUILD_BUILD_DIR" | "CARGO_BUILD_TARGET"
                    | "CARGO_INCREMENTAL" | "CARGO_BUILD_INCREMENTAL" | "CARGO_BUILD_RUSTC_WRAPPER"
                    | "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER" | "RUSTC_WRAPPER" | "RUSTC_WORKSPACE_WRAPPER"
                    | "RUSTFLAGS" | "CARGO_BUILD_RUSTFLAGS" | "CARGO_ENCODED_RUSTFLAGS"
            )
        {
            cmd.env_remove(key);
        }
    }
    cmd
}

struct Sandbox<'a> {
    tools: &'a Tools,
    root: PathBuf,
}

impl<'a> Sandbox<'a> {
    fn new(tools: &'a Tools) -> io::Result<Self> {
        // Keep the pool's Unix socket path below the macOS limit.
        let base = if cfg!(windows) { env::temp_dir() } else { Path::new("/tmp").canonicalize()? };
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = base.join(format!("we-{}-{stamp:x}", std::process::id()));
        fs::create_dir(&root)?;
        let sandbox = Self { tools, root };
        let backend = sandbox.root.join("home/backend");
        fs::create_dir_all(&backend)?;
        let manifest = tools.plugin.with_file_name("core.manifest.json");
        if manifest.is_file() {
            fs::copy(manifest, backend.join("core.manifest.json"))?;
            if let Some(core) = &tools.core
                && let Some(name) = core.file_name()
            {
                fs::copy(core, backend.join(name))?;
            }
        }
        Ok(sandbox)
    }

    fn whizzler(&self, cwd: &Path) -> Command {
        let mut cmd = clean_command(&self.tools.driver, cwd);
        cmd.env("WHIZZLER_HOME", self.root.join("home"))
            .env("WHIZZLER_STORE", self.root.join("store"))
            .env("WHIZZLER_V2_PLUGIN", &self.tools.plugin)
            .env("WHIZZLER_PLUGIN_ALLOW_UNTRUSTED", "1")
            .env("WHIZZLER_POOL_EXE", &self.tools.daemon)
            .env("WHIZZLER_STRICT", "1")
            .env("WHIZZLER_DEV_EARLY_CUTOFF", "1")
            .env("WHIZZLER_REPLAY", "1")
            .env("WHIZZLER_HOTEDIT_SYNC", "1");
        if let Some(core) = &self.tools.core {
            cmd.env("WHIZZLER_CORE_LIB", core);
        }
        for name in ["WHIZZLER_PIN_RUSTC", "WHIZZLER_PIN_CARGO"] {
            if let Some(value) = env::var_os(name).filter(|v| !v.is_empty()) {
                cmd.env(name, value);
            }
        }
        cmd
    }

    fn build(&self, ws: &Path, fault: Option<Fault>, oracle: bool) -> io::Result<String> {
        let (mut cmd, target) = if oracle {
            let target = self.root.join("oracle-target");
            if target.try_exists()? {
                fs::remove_dir_all(&target)?;
            }
            let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
            let mut cmd = clean_command(Path::new(&cargo), ws);
            cmd.args(["build", "--offline", "--target-dir"]).arg(&target).env("CARGO_INCREMENTAL", "0");
            (cmd, target)
        } else {
            let mut cmd = self.whizzler(ws);
            cmd.arg("build");
            if cfg!(windows) {
                cmd.arg("--landing-pads");
            }
            (cmd, ws.join("target"))
        };
        let out = cmd.output()?;
        let log = report(&out);
        let lower = log.to_ascii_lowercase();
        if lower.contains("internal compiler error") || lower.contains("panicked at") {
            return Err(io::Error::other(log));
        }
        if let Some(fault) = fault {
            if out.status.code().is_none() || out.status.success() || !log.contains(fault.code()) {
                return Err(io::Error::other(format!("expected {}:\n{log}", fault.code())));
            }
            return Ok(String::new());
        }
        if !out.status.success() {
            return Err(io::Error::other(log));
        }
        let app = target.join("debug").join(format!("app{}", env::consts::EXE_SUFFIX));
        let run = clean_command(&app, ws).output().map_err(|e| io::Error::other(format!("{}: {e}\n{log}", app.display())))?;
        if !run.status.success() {
            return Err(io::Error::other(report(&run)));
        }
        String::from_utf8(run.stdout).map_err(io::Error::other)
    }
}

impl Drop for Sandbox<'_> {
    fn drop(&mut self) {
        let _ = self.whizzler(&self.root).args(["pool", "shutdown"]).output();
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn report(out: &Output) -> String {
    format!("{}\n{}\n{}", out.status, String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn check(
    sandbox: &Sandbox<'_>,
    ws: &Path,
    model: &WorkspaceModel,
    fault: Option<Fault>,
    last: bool,
    history: &str,
    failures: &mut Vec<String>,
) {
    let expected = if fault.is_some() { String::new() } else { model.expected_output() };
    let actual = sandbox.build(ws, fault, false);
    let matches = actual.as_ref().is_ok_and(|s| s == &expected);
    if last || !matches {
        let oracle = sandbox.build(ws, fault, true);
        if !matches || !oracle.as_ref().is_ok_and(|s| s == &expected) {
            failures.push(format!(
                "{history}\nmodel={model:?} fault={fault:?}\nexpected={expected:?}\nwhizzler={actual:?}\ncargo={oracle:?}"
            ));
        }
    }
}

fn run_seed(
    tools: &Tools,
    seed: u64,
    steps: usize,
    collect: bool,
    history: &mut String,
    failures: &mut Vec<String>,
) -> io::Result<()> {
    let start = failures.len();
    let sandbox = Sandbox::new(tools)?;
    let mut ws = sandbox.root.join("ws");
    let mut model = WorkspaceModel::cold();
    new_tree(&ws, &model, None)?;
    check(&sandbox, &ws, &model, None, steps == 0, history, failures);

    for (step, edit) in (1..=steps).zip(mutations(seed)) {
        if !collect && failures.len() != start {
            break;
        }
        write!(history, "\n{step}: {edit:?}").unwrap();
        let fault = model.apply(edit);
        match edit {
            FreshWorktreeClone => {
                let dest = sandbox.root.join(format!("clone-{step}"));
                new_tree(&dest, &model, Some(&ws))?;
                ws = dest;
            }
            NoOpRebuild => {}
            _ => update(&ws, &model, fault, edit == SameSizeSameMtimeEdit)?,
        }
        if let Some(error) = fault {
            write!(history, " (expect {})", error.code()).unwrap();
            check(&sandbox, &ws, &model, fault, false, history, failures);
            history.push_str(" -> recover");
            update(&ws, &model, None, false)?;
        }
        check(&sandbox, &ws, &model, None, step == steps, history, failures);
    }
    Ok(())
}

fn setting(name: &str, default: u64) -> u64 {
    env::var(name).map_or(default, |v| v.parse().unwrap_or_else(|_| panic!("invalid {name}={v}")))
}

#[test]
fn stateful_multicrate_edit_loop_fuzz_matches_clean_cargo() {
    let Some(tools) = Tools::discover() else {
        eprintln!("skipping edit loop fuzz: set WHIZZLER_BACKEND_PLUGIN");
        return;
    };
    let start = setting("WZ_EDIT_FUZZ_START", 0);
    let seeds = setting("WZ_EDIT_FUZZ_SEEDS", 2);
    let steps = usize::try_from(setting("WZ_EDIT_FUZZ_STEPS", 8)).unwrap();
    let collect = env::var("WZ_EDIT_FUZZ_COLLECT").as_deref() == Ok("1");
    let mut failures = Vec::new();
    for offset in 0..seeds {
        let seed = start.wrapping_add(offset);
        let mut history = format!("seed={seed}\n0: cold");
        if let Err(e) = run_seed(&tools, seed, steps, collect, &mut history, &mut failures) {
            failures.push(format!("{history}\nfixture error: {e}"));
        }
        if !collect && !failures.is_empty() {
            break;
        }
    }
    assert!(failures.is_empty(), "{} edit loop failures:\n{}", failures.len(), failures.join("\n\n"));
}

#[test]
fn edit_loop_model_and_mutations_are_deterministic() {
    let defaults: Vec<_> = (0..2).flat_map(|seed| mutations(seed).take(8)).collect();
    assert!(EDITS.iter().all(|edit| defaults.contains(edit)));
    for seed in [0, 1, u64::MAX] {
        let trace: Vec<_> = mutations(seed).take(52).collect();
        assert_eq!(trace, mutations(seed).take(52).collect::<Vec<_>>());
        for bag in trace.as_chunks::<{ EDITS.len() }>().0 {
            assert!(EDITS.iter().all(|edit| bag.contains(edit)));
        }
    }

    let mut model = WorkspaceModel::cold();
    assert_eq!(model.expected_output(), "OUT:123:63:1066:60:0\n");
    for (edit, expected) in [
        (EditLeafBody, "123:63:1077:60:0"),
        (EditUpstreamBody, "124:63:1077:61:0"),
        (EditMidBody, "125:63:1077:61:0"),
        (EditUpstreamInlineBody, "136:63:1077:72:0"),
        (EditConstValue, "137:64:1077:72:0"),
        (EditUpstreamSignature, "144:71:1077:72:0"),
        (EditStructLayout, "144:71:1077:94:0"),
        (AddPrivateHelperInLeaf, "144:71:1077:94:12"),
        (SameSizeSameMtimeEdit, "144:71:2077:94:12"),
        (AddPrivateHelperInLeaf, "144:71:2077:94:13"),
        (EditUpstreamSignature, "137:64:2077:94:13"),
        (EditStructLayout, "137:64:2077:72:13"),
        (SameSizeSameMtimeEdit, "137:64:1077:72:13"),
    ] {
        let before = model.sources(None);
        assert_eq!(model.apply(edit), None);
        assert_ne!(before, model.sources(None));
        assert_eq!(model.expected_output(), format!("OUT:{expected}\n"), "{edit:?}");
    }
    for (edit, fault, snippet) in [
        (EditVisibilityAndBreak, Some(Fault::Private), "pub(crate) fn visible"),
        (InjectTypeErrorAndRecover, Some(Fault::Type), "let x: i64 = false;"),
        (NoOpRebuild, None, ""),
        (FreshWorktreeClone, None, ""),
    ] {
        let before = model.clone();
        assert_eq!(model.apply(edit), fault);
        assert_eq!(model, before);
        let changed = model.sources(fault);
        assert!(changed.iter().any(|(_, text)| text.contains(snippet)));
        assert_eq!(changed != before.sources(None), fault.is_some());
        assert_eq!(model.sources(None), before.sources(None));
        assert_eq!(model.expected_output(), "OUT:137:64:1077:72:13\n");
    }
}

/// Regression test for the bug caught by `stateful_edit_loop_fuzz`: when a crate emits a
/// compiler warning (so `hotedit` skips recording a `HotState`), a same-size, same-mtime
/// source edit (and revert) must still rebuild cleanly in both Git and non-Git workspaces
/// without mutating the user's source file `mtime`.
#[test]
fn same_size_same_mtime_edit_rebuilds_crate_with_compiler_warnings() {
    let tools = Tools::discover();
    let driver = tools
        .as_ref()
        .map(|t| t.driver.clone())
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_whizzler")));

    for init_git in [false, true] {
        let base = if cfg!(windows) { env::temp_dir() } else { Path::new("/tmp").canonicalize().unwrap() };
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = base.join(format!("wz-warn-ss-{}-{init_git}-{stamp:x}", std::process::id()));
        let ws = root.join("ws");
        let home = root.join("home");
        let store = root.join("store");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(home.join("backend")).unwrap();
        fs::create_dir_all(&store).unwrap();
        if let Some(t) = &tools {
            let manifest = t.plugin.with_file_name("core.manifest.json");
            if manifest.is_file() {
                fs::copy(&manifest, home.join("backend/core.manifest.json")).unwrap();
                if let Some(core) = &t.core
                    && let Some(name) = core.file_name()
                {
                    fs::copy(core, home.join("backend").join(name)).unwrap();
                }
            }
        }
        fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"warnapp\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let helpers = ws.join("src/helpers.rs");
        fs::write(&helpers, "pub fn leaf(x: i64) -> i64 { x + 1000 }\n").unwrap();
        // Deliberate compiler warning (`dead_code`) forces `hotedit` to skip recording `HotState`.
        fs::write(
            ws.join("src/main.rs"),
            "mod helpers;\nfn unused_warn_fn() -> i64 { 1 }\nfn main() { println!(\"VAL:{}\", helpers::leaf(11)); }\n",
        )
        .unwrap();
        if init_git {
            init_git_repo(&ws).unwrap();
        }

        let run_build = || {
            let mut cmd = clean_command(&driver, &ws);
            cmd.env("WHIZZLER_HOME", &home)
                .env("WHIZZLER_STORE", &store)
                .env("WHIZZLER_REPLAY", "1")
                .env("WHIZZLER_HOTEDIT_SYNC", "1");
            if let Some(t) = &tools {
                cmd.env("WHIZZLER_V2_PLUGIN", &t.plugin)
                    .env("WHIZZLER_PLUGIN_ALLOW_UNTRUSTED", "1")
                    .env("WHIZZLER_POOL_EXE", &t.daemon)
                    .env("WHIZZLER_STRICT", "1");
                if let Some(core) = &t.core {
                    cmd.env("WHIZZLER_CORE_LIB", core);
                }
            } else {
                cmd.env("WHIZZLER_POOL_OFF", "1");
            }
            cmd.arg("build");
            if cfg!(windows) {
                cmd.arg("--landing-pads");
            }
            let out = cmd.output().expect("whizzler build executes");
            assert!(out.status.success(), "init_git={init_git} build failed:\n{}", report(&out));
            let bin = ws.join(format!("target/debug/warnapp{}", env::consts::EXE_SUFFIX));
            let run = clean_command(&bin, &ws).output().expect("run warnapp");
            assert!(run.status.success(), "warnapp failed:\n{}", report(&run));
            String::from_utf8(run.stdout).unwrap()
        };

        assert_eq!(run_build(), "VAL:1011\n", "cold build (init_git={init_git})");

        // 1. Same-size, same-mtime edit (`1000` -> `2000`) with compiler warning present.
        let orig_mtime = fs::metadata(&helpers).unwrap().modified().unwrap();
        std::thread::sleep(Duration::from_millis(30));
        fs::write(&helpers, "pub fn leaf(x: i64) -> i64 { x + 2000 }\n").unwrap();
        fs::File::options().write(true).open(&helpers).unwrap().set_modified(orig_mtime).unwrap();
        assert_eq!(fs::metadata(&helpers).unwrap().modified().unwrap(), orig_mtime);
        assert_eq!(
            run_build(),
            "VAL:2011\n",
            "same-size same-mtime edit must rebuild despite warning (init_git={init_git})"
        );
        assert_eq!(
            fs::metadata(&helpers).unwrap().modified().unwrap(),
            orig_mtime,
            "user source file mtime must never be mutated"
        );

        // 2. Same-size, same-mtime revert (`2000` -> `1000`).
        std::thread::sleep(Duration::from_millis(30));
        fs::write(&helpers, "pub fn leaf(x: i64) -> i64 { x + 1000 }\n").unwrap();
        fs::File::options().write(true).open(&helpers).unwrap().set_modified(orig_mtime).unwrap();
        assert_eq!(
            run_build(),
            "VAL:1011\n",
            "same-size same-mtime revert must rebuild despite warning (init_git={init_git})"
        );

        let _ = clean_command(&driver, &root)
            .env("WHIZZLER_HOME", &home)
            .args(["pool", "shutdown"])
            .output();
        let _ = fs::remove_dir_all(&root);
    }
}
