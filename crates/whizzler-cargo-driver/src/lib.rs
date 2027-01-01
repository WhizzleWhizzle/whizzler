//! `whizzler`: the Cargo front end, its wrapper roles and the utility commands.
//!
//! `launch` classifies the process (§2.1) and hands it to the Cargo front end,
//! the `rustc`/`rustdoc` wrappers, the resident `whizzlerd-v2` pool, the fast-edit
//! / splice pipeline, or the built-in utility commands.

pub mod budget;
pub mod chores;
pub mod doctool;
pub mod envplan;
pub mod frontdesk;
pub mod hotedit;
pub mod keys;
pub mod nativecc;
pub mod pool;
pub mod poolmap;
pub mod routing;
pub mod rustcwrap;
pub mod seams;
pub mod selfmodes;
pub mod session;
pub mod splice;
pub mod surface;
pub mod test_fast;
pub mod test_slice;
pub mod toolchain;
pub mod toolfacts;
pub mod voice;

use std::ffi::OsString;
use std::path::PathBuf;

use envplan::knobs::Knobs;
use routing::Role;
use seams::{Ctx, RunCode};
use surface::parse::{Errand, read_command_line};
use voice::{Voice, lines};

/// The process entry point: `argv` is the full raw argument vector, argv[0] included.
/// Returns the exit status.
pub fn launch(argv: Vec<OsString>) -> i32 {
    std::panic::set_hook(Box::new(|info| {
        let place = info.location().map(|l| format!(" at {}:{}", l.file(), l.line())).unwrap_or_default();
        let what = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "panic".to_string());
        Voice::for_stderr().say_error(&lines::internal_crash(&format!("{what}{place}")));
    }));
    match std::panic::catch_unwind(move || route(argv)) {
        Ok(RunCode(code)) => code,
        Err(_) => RunCode::FAILED.0,
    }
}

/// Dispatches one process to its role.
fn route(argv: Vec<OsString>) -> RunCode {
    let role = routing::classify_role(&argv, &|name| std::env::var_os(name));
    if matches!(role, Role::NativeCompiler | Role::CompilerIdentity | Role::RustdocWrapper | Role::Linker | Role::RustcWrapper) {
        // Inside a compiler call stderr is the compiler's: depot notices go to the
        // session log, which the front end echoes.
        whizzler_depot::route_notices(seams::depot_line_to_session);
    }
    let mut words = argv.into_iter();
    let argv0 = words.next().unwrap_or_default();
    match role {
        Role::NativeCompiler => nativecc::run(argv0, words.collect()),
        Role::CompilerIdentity => nativecc::run_identity_probe(words.collect()),
        Role::RustdocWrapper => doctool::run(words.collect()),
        Role::BuildScriptShim => selfmodes::run_build_script(&words.skip(1).collect::<Vec<_>>()),
        Role::BuildScriptSymlink => selfmodes::run_build_script_symlink(&argv0, &words.collect::<Vec<_>>()),
        Role::CastRecorder => selfmodes::record_cast_job(&words.skip(1).collect::<Vec<_>>()),
        Role::StageBase => selfmodes::stage_base(words.skip(1).collect()),
        Role::NoteHotedit => selfmodes::note_hotedit(&words.skip(1).collect::<Vec<_>>()),
        Role::PrewarmPool => selfmodes::prewarm_pool(&words.skip(1).collect::<Vec<_>>()),
        Role::AutoTrim => selfmodes::auto_trim(&words.skip(1).collect::<Vec<_>>()),
        Role::SweepTarget => selfmodes::sweep_target(&words.skip(1).collect::<Vec<_>>()),
        Role::ShelveStaged => selfmodes::shelve_staged(&words.skip(1).collect::<Vec<_>>()),
        Role::Linker => splice::run(words.collect()),
        Role::RustcWrapper => rustcwrap::run(words.collect()),
        Role::UserCommand => run_user_command(words.collect()),
    }
}

/// Builds the command context for a user command.
fn user_ctx(toolchain_arg: Option<String>, knobs: Knobs) -> Ctx {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let self_exe = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .unwrap_or_else(|_| PathBuf::from(toolfacts::run::exe_leaf("whizzler")));
    Ctx {
        voice: Voice::for_stderr(),
        knobs,
        home: whizzler_depot::home_base(),
        cwd,
        self_exe,
        toolchain_arg,
    }
}

fn run_user_command(args: Vec<OsString>) -> RunCode {
    // Fast-exit paths (`--help`, `help`, `help env`, `-V`/`-vV`) parse CLI arguments using
    // only a single `WHIZZLER_CPU_BUDGET` env lookup, deferring `current_exe().canonicalize()`,
    // `home_base()`, `current_dir()`, and full environment cloning until actually needed.
    let env_budget = std::env::var(envplan::names::CPU_BUDGET)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let line = match read_command_line(&args, env_budget.as_deref()) {
        Ok(line) => line,
        Err(said) => return Voice::for_stderr().usage(&said),
    };
    match line.invocation {
        Errand::TopHelp => chores::help_cmd::print_top_help(),
        Errand::CommandHelp(spec) => chores::help_cmd::print_command_help(spec),
        Errand::EnvHelp => chores::help_cmd::print_env_help(),
        Errand::Version { detail } => {
            let self_exe = std::env::current_exe()
                .and_then(std::fs::canonicalize)
                .unwrap_or_else(|_| PathBuf::from(toolfacts::run::exe_leaf("whizzler")));
            chores::version::print_version_for_exe(&self_exe, detail)
        }
        Errand::CargoHelp(command) => {
            let env = envplan::user_child_env();
            let knobs = Knobs::read(&env);
            let ctx = user_ctx(line.toolchain, knobs);
            chores::help_cmd::print_cargo_help(&ctx, &command)
        }
        Errand::Utility(matches) => {
            let env = envplan::user_child_env();
            let knobs = Knobs::read(&env);
            let ctx = user_ctx(line.toolchain, knobs);
            chores::run_chore(&ctx, &matches)
        }
        Errand::Cargo(run) => {
            let env = envplan::user_child_env();
            let knobs = Knobs::read(&env);
            let ctx = user_ctx(line.toolchain, knobs);
            frontdesk::drive_with_env(&ctx, run, env)
        }
    }
}
