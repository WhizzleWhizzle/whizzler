//! `whizzler help …`, `--help` on every command, and `help <cargo-command>`.

use std::ffi::OsStr;
use std::process::Command;

use crate::envplan::user_child_env;
use crate::seams::{Ctx, RunCode};
use crate::surface::grammar::VerbSheet;
use crate::surface::helptext::{TOP_HELP, build_flags_help, verb_card, knob_card};
use crate::toolfacts::rustup::{RUSTUP_ASK_SPAN, resolve_cargo_executable};
use crate::voice::lines;

pub fn print_top_help() -> RunCode {
    crate::voice::put_out(TOP_HELP);
    RunCode::OK
}

pub fn print_command_help(spec: &VerbSheet) -> RunCode {
    crate::voice::put_out(&verb_card(spec));
    RunCode::OK
}

pub fn print_env_help() -> RunCode {
    crate::voice::put_out(&knob_card());
    RunCode::OK
}

/// The build-flag block, then `cargo help <command>` (exit code passed through).
pub fn print_cargo_help(ctx: &Ctx, command: &OsStr) -> RunCode {
    crate::voice::put_out(&build_flags_help(&command.to_string_lossy()));
    let env = user_child_env();
    let cargo = ctx
        .knobs
        .pin_cargo
        .clone()
        .or_else(|| resolve_cargo_executable(&ctx.cwd, ctx.toolchain_arg.as_deref(), &env, RUSTUP_ASK_SPAN));
    let Some(cargo) = cargo else {
        ctx.voice.error("cannot find `cargo` on PATH", Some("install Rust with rustup, or set WHIZZLER_PIN_CARGO"));
        return RunCode::TOOL_MISSING;
    };
    let mut cmd = Command::new(&cargo);
    cmd.arg("help").arg(command);
    if let Some(tc) = &ctx.toolchain_arg {
        cmd.env(crate::envplan::names::RUSTUP_TOOLCHAIN, tc);
    }
    match cmd.status() {
        Ok(status) => RunCode::from_child_exit(status),
        Err(e) => ctx.voice.failure(&lines::spawn_failed(&cargo, &e.to_string())),
    }
}
