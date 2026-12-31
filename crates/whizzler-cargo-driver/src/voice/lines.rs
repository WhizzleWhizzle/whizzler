//! Every message the binary's part A prints, one function each (design D7 rule 8).
//!
//! Diagnostics return a [`Said`] (message plus optional `[wz hint]` text); the
//! voice adds the bracket tags. Utility results return the plain stdout line.
//! Wording follows Appendix A §6 and D6.2 exactly.

use std::path::Path;

/// A diagnostic: the message after the bracket tag, and its hint line, if any.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Said {
    pub text: String,
    pub hint: Option<String>,
}

impl Said {
    fn new(text: impl Into<String>, hint: Option<String>) -> Said {
        Said { text: text.into(), hint }
    }

    fn hinted(text: impl Into<String>, hint: impl Into<String>) -> Said {
        Said { text: text.into(), hint: Some(hint.into()) }
    }

    fn plain(text: impl Into<String>) -> Said {
        Said { text: text.into(), hint: None }
    }
}

/// `whizzler {command}` with no trailing space for the top level.
fn command_words(command: &str) -> String {
    if command.is_empty() { "whizzler".to_string() } else { format!("whizzler {command}") }
}

// ---- usage errors (exit 2) ---------------------------------------------------

pub fn stray_flag(flag: &str, command: &str) -> Said {
    let words = command_words(command);
    Said::hinted(format!("unknown flag `{flag}` for `{words}`"), format!("run `{words} --help`"))
}

pub fn stray_subverb(group: &str, name: &str) -> Said {
    Said::hinted(format!("unknown {group} subcommand `{name}`"), format!("run `whizzler {group} --help`"))
}

pub fn flag_value_absent(flag: &str, value_name: &str) -> Said {
    let spelled_out = format!("write it as {flag} <{value_name}>");
    Said::hinted(format!("`{flag}` needs a value"), spelled_out)
}

pub fn bad_value(value: &str, flag: &str, expected: &str) -> Said {
    Said::hinted(format!("invalid value `{value}` for `{flag}`"), format!("expected {expected}"))
}

pub fn trim_needs_selector() -> Said {
    Said::hinted("depot trim needs something to select", "pass --unused-for <AGE>, --shrink-to <SIZE>, or --all")
}

pub fn all_combined(other: &str) -> Said {
    Said::hinted(
        format!("--all cannot be combined with {other}"),
        "use --all alone to empty the depot, or drop it to trim selectively",
    )
}

pub fn global_with_dir() -> Said {
    Said::hinted(
        "--global and --dir cannot be used together",
        "--global applies to every project; --dir <DIR> applies to one",
    )
}

pub fn render_combined(other: &str) -> Said {
    Said::hinted(
        format!("--render cannot be combined with {other}"),
        format!("--render only reads a kept log; drop {other}, or drop --render to run a build"),
    )
}

/// `{other}` text for `--render` with a Cargo command.
pub fn render_other_cargo_command(cmd: &str) -> String {
    format!("the Cargo command `{cmd}`")
}

pub fn cpu_budget_zero(source: &str) -> Said {
    Said::hinted(format!("{source} needs at least 1 core, got 0"), "use a positive number, or adaptive, quiet or full")
}

/// Not in Appendix A: a positional argument the command does not take.
pub fn unexpected_argument(arg: &str, command: &str) -> Said {
    let words = command_words(command);
    Said::hinted(format!("unexpected argument `{arg}` for `{words}`"), format!("run `{words} --help`"))
}

/// Not in Appendix A: a required positional argument is missing.
pub fn missing_argument(value_name: &str, command: &str) -> Said {
    let words = command_words(command);
    Said::hinted(format!("`{words}` needs a <{value_name}>"), format!("run `{words} --help`"))
}

/// Not in Appendix A: `kit deploy --toolchain` with more or fewer than one `--plugin`.
pub fn toolchain_needs_one_plugin() -> Said {
    Said::hinted(
        "--toolchain needs exactly one --plugin",
        "deploy each plugin separately when you pin its toolchain",
    )
}

// ---- roles -------------------------------------------------------------------

pub fn role_not_ready(role_or_command: &str) -> Said {
    Said::hinted(format!("{role_or_command} is not implemented yet"), "run plain cargo for now")
}

pub fn internal_crash(detail: &str) -> Said {
    Said::hinted(format!("whizzler stopped on an internal error: {detail}"), "this is a bug in whizzler; please report it")
}

pub fn record_job_missing() -> Said {
    Said::plain("__record-replay needs exactly one job file")
}

// ---- status lines (verb, rest) ---------------------------------------------

pub fn status_installed_whizzler(version: &str, home: &Path) -> (&'static str, String) {
    ("Installed", format!("whizzler {version} into {}", home.display()))
}

pub fn status_installed_plugin(toolchain: &str) -> (&'static str, String) {
    ("Installed", format!("plugin for {toolchain}"))
}

pub fn status_halted(n: usize) -> (&'static str, String) {
    ("Halted", format!("{n} pool worker(s)"))
}

pub fn status_upgraded(old: &str, new: &str) -> (&'static str, String) {
    ("Upgraded", format!("whizzler {old} -> {new}"))
}

pub fn status_watching(dir: &Path) -> (&'static str, String) {
    ("Watching", format!("{} (Ctrl-C to stop)", dir.display()))
}

pub fn status_restarting(bin: &str) -> (&'static str, String) {
    ("Restarting", bin.to_string())
}

pub fn live_hot_conflict() -> Said {
    Said::plain("choose only one of --native, --hot, --hot-file, --hot-crate and --no-restart")
}

pub fn live_hot_function_needs_source() -> Said {
    Said::plain("--hot-fn needs --hot-file or --hot-crate")
}

// ---- kit ---------------------------------------------------------------------

pub fn kit_path_warning(bin_dir: &Path) -> Said {
    let dir = bin_dir.display();
    Said::hinted(format!("{dir} is not on PATH"), format!("export PATH=\"{dir}:$PATH\""))
}

/// Not in Appendix A; `fast_edit_gate` looks for the substring `whizzlerd not installed`.
pub fn whizzlerd_not_installed(why: &str) -> Said {
    Said::hinted(
        format!("whizzlerd not installed: {why}"),
        "build whizzlerd-v2 and the plugin together (cargo build --manifest-path v2/crates/wz-mir/Cargo.toml --release), then run whizzler kit deploy again",
    )
}

pub fn core_lib_not_installed(leaf: &str) -> Said {
    Said::hinted(
        format!("{leaf} not installed, but the deployed plugin requires it"),
        format!(
            "build wz-core (cargo build --release --locked -p wz-core), place {leaf} beside the plugin or run target/release/whizzler kit deploy, or set WHIZZLER_CORE_LIB"
        ),
    )
}

pub fn deploy_missing_source(what: &str, path: &Path, flag: &str) -> Said {
    Said::hinted(format!("no {what} to deploy: {} does not exist", path.display()), format!("pass {flag}"))
}

pub fn deploy_unknown_toolchain(plugin: &Path) -> Said {
    Said::hinted(
        format!("cannot tell which toolchain {} was built for", plugin.display()),
        "pass --toolchain <NAME>",
    )
}

/// Lead ruling (not in Appendix A): a named toolchain rustup does not list.
pub fn toolchain_not_installed(name: &str) -> Said {
    Said::plain(format!("toolchain {name} is not installed (rustup toolchain install {name})"))
}

pub fn deploy_failed(why: &str) -> Said {
    Said::plain(format!("kit deploy failed: {why}"))
}

pub fn kit_busy(lock: &Path) -> Said {
    Said::hinted(
        format!("another kit deploy or upgrade holds {}", lock.display()),
        "wait for it to finish, then try again",
    )
}

pub fn kit_line(label: &str, value: impl std::fmt::Display) -> String {
    format!("{label:<10} {value}")
}

/// Where the installed kit stands: current, or behind `newer`.
pub fn upgrade_news(cur: &str, channel: &str, newer: Option<&str>) -> String {
    match newer {
        None => format!("whizzler {cur} is current ({channel})"),
        Some(new) => format!("newer release available: {cur} -> {new}"),
    }
}

pub fn checksum_mismatch(file: &str) -> Said {
    Said::plain(format!("checksum mismatch for {file}"))
}

pub fn upgrade_failed(why: &str, old: &str) -> Said {
    upgrade_fault(why, &format!("restored {old}"))
}

/// Not in Appendix A: the upgrade failed before anything was changed.
pub fn upgrade_refused(why: &str) -> Said {
    upgrade_fault(why, "nothing was changed")
}

/// `upgrade failed: <why>; <what became of the installed kit>`.
fn upgrade_fault(why: &str, aftermath: &str) -> Said {
    Said::plain(format!("upgrade failed: {why}; {aftermath}"))
}

// ---- checkup -----------------------------------------------------------------

pub fn checkup_row(status: &str, check: &str, detail: &str) -> String {
    format!("  {status:<5} {check:<14} {detail}")
}

pub fn checkup_hint(hint: &str) -> String {
    format!("        [wz hint] {hint}")
}

pub fn checkup_summary(ok: usize, warn: usize, fail: usize) -> String {
    format!("checkup: {ok} ok, {warn} warning(s), {fail} failure(s)")
}

// ---- pool --------------------------------------------------------------------

pub fn pool_row(lane: &str, slot: &str, state: &str, pid: &str, socket: &Path) -> String {
    format!("{lane:<8} {slot:<4} {state:<6} {pid:<7} {}", socket.display())
}

pub fn pool_ready_count(n: usize) -> String {
    format!("{n} worker(s) ready")
}

pub fn pool_halted(n: usize) -> String {
    format!("halted {n} pool worker(s)")
}

// ---- depot -------------------------------------------------------------------

pub fn no_depot(root: &Path) -> String {
    format!("no depot at {}", root.display())
}

pub fn not_a_depot(root: &Path, why: &str) -> Said {
    Said::hinted(
        format!("{} is not a whizzler depot ({why})", root.display()),
        "point WHIZZLER_STORE or whizzler depot pin at an empty directory",
    )
}

/// Not in D6.2: a maintenance walk failed with an I/O error.
pub fn depot_failed(what: &str, err: &str) -> Said {
    Said::plain(format!("depot {what} failed: {err}"))
}

pub fn trim_result(entries: u64, size: &str, depot: &Path) -> String {
    format!("trimmed {entries} entries ({size}) from {}", depot.display())
}

/// The Appendix A trim result, plus (not in D6.2) the grace-period count when non-zero.
pub fn trim_summary(entries: u64, size: &str, depot: &Path, grace_kept: u64) -> String {
    let mut line = trim_result(entries, size, depot);
    if grace_kept > 0 {
        line.push_str(&format!(" ({grace_kept} kept for the 1 h grace period)"));
    }
    line
}

/// Not in D6.2: trim met a symlink under the home and did not follow it.
pub fn trim_skipped_symlink(path: &Path) -> Said {
    Said::plain(format!("{} is a symbolic link, so depot trim left it alone", path.display()))
}

pub fn trim_shortfall(root: &Path, excess: &str, target: &str) -> Said {
    Said::plain(format!(
        "{} is still {excess} over the {target} target; everything evictable and older than 1 hour is gone",
        root.display()
    ))
}

pub fn audit_problem(result: &str, path: &Path, reason: &str) -> String {
    format!("  {result:<12} {}: {reason}", path.display())
}

/// Not in D6.2: how many problem lines were left out after the first 50.
pub fn audit_more_problems(n: usize) -> String {
    format!("  ({n} more problem(s) not shown)")
}

pub fn audit_area(label: &str, checked: u64, corrupt: u64) -> String {
    format!("{label:<14} {checked} checked, {corrupt} corrupt")
}

pub fn audit_moves(quarantined: u64, vanished: u64, not_moved: u64) -> String {
    format!("{:<14} {quarantined} (vanished {vanished}, not moved {not_moved})", "quarantined")
}

pub fn audit_result(n: u64, bad: u64, report_only: bool) -> String {
    let tail = if report_only { " (report only, nothing quarantined)" } else { "" };
    format!("audited {n} entries: {bad} corrupt{tail}")
}

pub fn share_bind_failed(addr: &str, err: &str) -> Said {
    Said::hinted(format!("cannot share the depot on {addr}: {err}"), "pick another address with --bind <ADDR:PORT>")
}

/// Not in D6.2: the server stopped with an error after binding.
pub fn share_stopped(err: &str) -> Said {
    Said::plain(format!("depot share stopped: {err}"))
}

pub fn pin_set(scope: &str, path: &Path) -> String {
    format!("depot for {scope}: {}", path.display())
}

pub fn pin_unset(scope: &str, effective: &Path) -> String {
    format!("depot for {scope}: unpinned (now {})", effective.display())
}

pub fn pin_scope_project(dir: &Path) -> String {
    format!("project {}", dir.display())
}

pub const PIN_SCOPE_ALL: &str = "all projects";

pub fn pin_cannot_save(file: &Path, reason: &str, fix: Option<&str>) -> Said {
    Said::new(format!("cannot save {}: {reason}", file.display()), fix.map(str::to_string))
}

pub fn pin_saved_but_refused(file: &Path, reason: &str, fix: Option<&str>) -> Said {
    Said::new(
        format!("saved {}, but the next build would refuse it: {reason}", file.display()),
        fix.map(str::to_string),
    )
}

/// Not in D6.2: the existing pin book is unusable, so it is not edited.
pub fn pin_book_unusable(file: &Path, reason: &str, fix: Option<&str>) -> Said {
    Said::new(
        format!("cannot update {}: {reason}", file.display()),
        Some(fix.map_or_else(|| "fix or remove the file, then try again".to_string(), str::to_string)),
    )
}

/// Not in D6.2: pins are keyed by UTF-8 path strings.
pub fn pin_not_utf8(path: &Path) -> Said {
    Said::plain(format!("{} is not valid UTF-8, so it cannot be pinned", path.display()))
}

/// Not in D6.2: a reminder that the environment still wins over a pin.
pub fn pin_env_overrides() -> Said {
    Said::plain("WHIZZLER_STORE is set, so it still overrides this pin")
}

// ---- footprint -----------------------------------------------------------------

pub fn footprint_result(dir: &str, footprint: &str, apparent: &str, shared: &str) -> String {
    format!("{dir}: {footprint} on disk ({apparent} apparent, {shared} shared)")
}

/// Not in Appendix A: the directory could not be measured.
pub fn footprint_failed(dir: &str, err: &str) -> Said {
    Said::plain(format!("cannot measure {dir}: {err}"))
}

// ---- live / timeline -------------------------------------------------------------

pub fn live_needs_unix() -> Said {
    Said::plain("whizzler live needs a Unix host")
}

pub fn live_build_failed() -> Said {
    Said::plain("build failed; waiting for the next change")
}

/// Not in Appendix A: `live` needs a Cargo project to watch.
pub fn live_no_project() -> Said {
    Said::hinted("whizzler live needs a Cargo project", "run it inside a Cargo workspace")
}

/// Not in Appendix A: a timeline log could not be read or written.
pub fn timeline_log_failed(path: &Path, err: &str) -> Said {
    Said::plain(format!("cannot use timing log {}: {err}", path.display()))
}

/// Not in Appendix A: the report could not be written to `-o`.
pub fn report_write_failed(path: &Path, err: &str) -> Said {
    Said::plain(format!("cannot write {}: {err}", path.display()))
}

/// Not in Appendix A: a child process could not be started.
pub fn spawn_failed(program: &Path, err: &str) -> Said {
    Said::plain(format!("cannot run {}: {err}", program.display()))
}

// ---- build path (part B; Appendix A §6, D6.2) -------------------------------------

/// The store-hit summary status line (`Restored` right-aligned to 12 columns).
pub fn status_restored(hits: u64, units: u64, size: &str) -> (&'static str, String) {
    ("Restored", format!("{hits} of {units} units from the whizzler depot ({size})"))
}

pub fn fallback_crashed(krate: &str, reason: &str) -> Said {
    Said::plain(format!("LLVM fallback for `{krate}`: the whizzler plugin crashed ({reason})"))
}

pub fn fallback_unsupported(krate: &str, reason: &str) -> Said {
    Said::plain(format!("LLVM fallback for `{krate}`: unsupported by the whizzler plugin ({reason})"))
}

pub fn fallback_marked(krate: &str, reason: &str) -> Said {
    Said::plain(format!("LLVM fallback for `{krate}`: marked LLVM-only by an earlier failure ({reason})"))
}

pub fn fallback_host_library(krate: &str, reason: &str) -> Said {
    Said::plain(format!("LLVM fallback for host library `{krate}`: macros switched to LLVM for this build ({reason})"))
}

/// The whole-build LLVM note (warning plus its hint).
pub fn fallback_whole_build(reason: &str, hint: Option<&str>) -> Said {
    Said::new(format!("LLVM fallback for the whole build: {reason}"), hint.map(str::to_string))
}

/// `{crate}` is `the whole build` for plugin-level failures, else a crate name in backticks.
pub fn fallback_refused(krate: &str, reason: &str) -> Said {
    Said::hinted(
        format!("LLVM fallback refused for {krate}: {reason}"),
        "WHIZZLER_STRICT is set; unset it to allow LLVM fallback",
    )
}

pub fn fallback_refused_forbid(krate: &str, reason: &str) -> Said {
    Said::hinted(
        format!("LLVM fallback refused for {krate}: {reason}"),
        "WHIZZLER_FALLBACK=forbid is set; unset it to allow LLVM fallback",
    )
}

pub fn fallback_opt_in_hint(krate: &str, reason: &str) -> Said {
    Said::hinted(
        format!("`{krate}` failed in the whizzler backend ({reason}); automatic LLVM fallback is off by default"),
        format!("set WHIZZLER_FALLBACK=llvm to retry only `{krate}` with LLVM (keeping the whizzler depot cache), or pass --codegen llvm for a full LLVM rebuild"),
    )
}

pub fn codegen_llvm_cache_note() -> Said {
    Said::hinted(
        "--codegen llvm uses a separate LLVM depot cache namespace and does not reuse whizzler-built artifacts",
        "to retry only a failing crate with LLVM while keeping the whizzler cache, use WHIZZLER_FALLBACK=llvm instead",
    )
}

pub fn serial_cargo_jobs_note(cores: u32) -> Said {
    Said::hinted(
        format!("CARGO_BUILD_JOBS=1 is set in the environment; Cargo will compile 1 crate at a time on this {cores}-core host"),
        format!("pass -j {} or unset CARGO_BUILD_JOBS to restore parallel builds", cores.min(8)),
    )
}

/// The `{crate}` placeholder of `fallback_refused` for one crate.
pub fn crate_in_ticks(krate: &str) -> String {
    format!("`{krate}`")
}

/// The `{crate}` placeholder of `fallback_refused` for plugin-level failures.
pub const ENTIRE_TREE_WORDS: &str = "the whole build";

pub fn v2_unavailable(reason: &str, hint: Option<String>) -> Said {
    Said::new(format!("--codegen whizzler-v2: {reason}"), hint)
}

pub fn reason_no_plugin(searched: &[std::path::PathBuf]) -> String {
    let list: Vec<String> = searched.iter().map(|p| p.display().to_string()).collect();
    format!("no plugin found (searched {})", list.join(", "))
}

pub fn reason_untrusted(path: &Path, why: &str) -> String {
    format!("plugin {} is not trusted: {why}", path.display())
}

pub const HINT_UNTRUSTED: &str = "fix its permissions or set WHIZZLER_PLUGIN_ALLOW_UNTRUSTED=1";

pub fn reason_mismatch(plugin_tc: &str, tc: &str) -> String {
    format!("plugin was built for {plugin_tc}, active toolchain is {tc}")
}

pub fn hint_mismatch(plugin_tc: &str) -> String {
    format!("run whizzler +{plugin_tc} …, or whizzler kit upgrade")
}

pub fn reason_host_cannot(triple: &str) -> String {
    format!("host {triple} cannot load the plugin")
}

pub const REASON_BOOTSTRAP_OFF: &str = "RUSTC_BOOTSTRAP=-1 disables the plugin";

pub fn daemon_unavailable(reason: &str) -> Said {
    Said::plain(format!("compile daemon unavailable ({reason}); edits will not be patched in place"))
}

pub fn depot_other_filesystem(store_dir: &Path) -> Said {
    Said::hinted(
        format!("depot {} is on a different filesystem from the target dir; outputs are copied instead of cloned", store_dir.display()),
        "move the depot with `whizzler depot pin <dir>`",
    )
}

pub fn retry_fallback(attempt: u32, max: u32, n: usize) -> Said {
    Said::plain(format!("retrying build ({attempt}/{max}): rebuilding {n} crate(s) with LLVM"))
}

pub fn retry_eager(attempt: u32, max: u32, krate: &str) -> Said {
    Said::plain(format!("retrying build ({attempt}/{max}): `{krate}` needs eager libraries for an LLVM link"))
}

pub fn retry_delta(attempt: u32, max: u32) -> Said {
    Said::plain(format!("retrying build ({attempt}/{max}): delta patch abandoned, running a full compile"))
}

pub fn retry_host_macro(attempt: u32, max: u32, krate: &str) -> Said {
    Said::plain(format!("retrying build ({attempt}/{max}): macros switched to LLVM after `{krate}` failed"))
}

pub fn retries_exhausted(n: u32) -> Said {
    Said::hinted(format!("build still failing after {n} retries"), "try --codegen llvm to rule out the whizzler plugin")
}

pub fn wrapper_replaced(value: &str) -> Said {
    Said::plain(format!("RUSTC_WRAPPER={value} is set aside while whizzler builds"))
}

pub fn untrusted_plugin_allowed(path: &Path, why: &str) -> Said {
    Said::plain(format!("using untrusted plugin {} ({why}) because WHIZZLER_PLUGIN_ALLOW_UNTRUSTED is set", path.display()))
}

pub fn wasm_unwind_note(target: &str) -> Said {
    Said::plain(format!("{target}: units that unwind are built with LLVM; use panic=abort to build them with whizzler"))
}

pub fn status_fast_installed(bin: &str, dest: &Path, package: &str, version: &str) -> (&'static str, String) {
    ("Installed", format!("{bin} to {} ({package} {version})", dest.display()))
}

pub fn status_fast_replaced(bin: &str, dest: &Path, package: &str, old: &str, new: &str) -> (&'static str, String) {
    ("Replaced", format!("{bin} at {} ({package} {old} -> {new})", dest.display()))
}

pub fn status_fast_removed(bin: &str, dest: &Path, package: &str) -> (&'static str, String) {
    ("Removed", format!("stale {bin} from {} (no longer built by {package})", dest.display()))
}

pub fn install_path_warning(bin_dir: &Path) -> Said {
    Said::hinted(
        format!("{} is not on PATH, so the installed binaries will not be found", bin_dir.display()),
        format!("add it, for example: export PATH=\"{}:$PATH\"", bin_dir.display()),
    )
}

/// D6.2: the depot root is not a depot (front end and wrappers, once per process).
pub fn build_without_depot(root: &Path, why: &str) -> Said {
    Said::hinted(
        format!("{} is not a whizzler depot ({why}), so this build runs without it", root.display()),
        "point WHIZZLER_STORE or whizzler depot pin at an empty directory",
    )
}

/// D10.4: any other claim failure (one warning per process).
pub fn depot_unusable(root: &Path, why: &str) -> Said {
    Said::plain(format!("cannot use the depot at {} ({why}); this build runs uncached", root.display()))
}

/// D6.2 `WHIZZLER_EXPLAIN` routing line.
pub fn explain_route(krate: &str, backend: &str, route: &str, via: &str) -> Said {
    Said::plain(format!("`{krate}`: {backend} via {route}{via}"))
}

/// Not in Appendix A (`WHIZZLER_REPLAY_TRACE`): a file the build's flags name cannot be
/// read, so whole-tree restore is skipped for this build.
/// Not in Appendix A: the recorder's listing found a stale unit (it never compiles).
pub fn listing_would_compile(krate: &str) -> Said {
    Said::plain(format!("the whole-tree listing would compile `{krate}`; nothing is compiled during a listing"))
}

pub fn cast_flags_unreadable(why: &str) -> Said {
    Said::plain(format!("depot cast: not applicable ({why})"))
}

/// D6.2 `WHIZZLER_EXPLAIN` depot line (`hit`, `miss` or `uncacheable ({why})`).
pub fn explain_depot(krate: &str, outcome: &str) -> Said {
    Said::plain(format!("`{krate}`: depot {outcome}"))
}

/// Not in Appendix A: no toolchain could be found or asked.
pub fn toolchain_unusable(what: &str, why: &str) -> Said {
    Said::hinted(format!("cannot use toolchain {what}: {why}"), "check `rustup toolchain list`, or set WHIZZLER_PIN_CARGO and WHIZZLER_PIN_RUSTC")
}

/// Not in Appendix A: the real rustc could not be started by the wrapper.
pub fn rustc_spawn_failed(program: &Path, err: &str) -> Said {
    Said::plain(format!("cannot run {}: {err}", program.display()))
}

/// Not in Appendix A: the session directory could not be created.
pub fn session_unavailable(err: &str) -> Said {
    Said::plain(format!("cannot create the build session directory ({err}); the build summary is unavailable"))
}

// ---- pool, fast edit, patch-linker, C/C++ wrapper (part C) ---------------------

/// §3.10 fast-patch success line (status verb exactly 12 characters).
pub fn status_fast_patched(bin: &str, total_ms: u64, compile_ms: u64, patch_ms: u64, roots: usize) -> (&'static str, String) {
    // Appendix A writes `{roots} root(s)`; its parse regex (`roots?\)`) wants the word itself.
    let word = if roots == 1 { "root" } else { "roots" };
    ("Fast-patched", format!("{bin} in {total_ms} ms (compile {compile_ms} ms, patch {patch_ms} ms, {roots} {word})"))
}

/// §2.5 patch-link log line (`WHIZZLER_SPLICE_REPORT`).
pub fn status_patch_linked(bin: &str, objects: usize, roots: usize, ms: u64) -> (&'static str, String) {
    ("Patch-linked", format!("{bin} ({objects} changed object(s), {roots} roots, {ms} ms)"))
}

/// §2.5 fail-closed delta, printed by the linker before exit 86.
pub fn delta_failed_closed(bin: &str, reason: &str, n: usize) -> Said {
    let noun = if n == 1 { "library" } else { "libraries" };
    Said::plain(format!("delta patch of {bin} failed ({reason}); discarded {n} stale {noun}, a full rebuild follows"))
}

/// §2.2 step 1: the real compiler (or linker) is not on PATH (exit 127).
pub fn real_tool_missing(name: &str) -> Said {
    Said::hinted(
        format!("cannot find the real `{name}` on PATH (whizzler's own aliases were skipped)"),
        format!("install {name} or add its directory to PATH"),
    )
}

/// D6.2 C/C++ identity probe failure (`whizzler-cc-id`).
pub fn compiler_unidentified(path: &str, why: &str) -> Said {
    Said::plain(format!("cannot identify compiler {path}: {why}"))
}

/// D6.2 fast-edit explain: skipped before looking at the sources.
pub fn hotedit_skipped(why: &str) -> Said {
    Said::plain(format!("fast edit: skipped ({why})"))
}

/// D6.2 fast-edit explain: looked, and Cargo must build.
pub fn hotedit_miss(why: &str) -> Said {
    Said::plain(format!("fast edit: miss ({why})"))
}

/// D6.2 fast-edit explain: patched.
pub fn hotedit_patched(bin: &str) -> Said {
    Said::plain(format!("fast edit: patched {bin}"))
}

/// Not in Appendix A: the real C/C++ compiler was found but could not be started.
pub fn compiler_unrunnable(path: &Path, why: &str) -> Said {
    Said::plain(format!("cannot run the real compiler {}: {why}", path.display()))
}

/// Not in Appendix A: `WHIZZLER_EXPLAIN` line of the C/C++ cache (`hit`, `miss (…)` or `uncacheable (…)`).
pub fn explain_native(file: &str, outcome: &str) -> Said {
    Said::plain(format!("`{file}`: c/c++ cache {outcome}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_build_path_messages_match_the_surface_design() {
        let (verb, rest) = status_restored(3, 4, "1.0 KiB");
        assert_eq!(crate::voice::cargo_style_row(verb, &rest, false), "    Restored 3 of 4 units from the whizzler depot (1.0 KiB)");
        assert_eq!(fallback_crashed("foo", "panicked").text, "LLVM fallback for `foo`: the whizzler plugin crashed (panicked)");
        let refused = fallback_refused(ENTIRE_TREE_WORDS, "no plugin found (searched /x)");
        assert_eq!(refused.text, "LLVM fallback refused for the whole build: no plugin found (searched /x)");
        assert_eq!(refused.hint.as_deref(), Some("WHIZZLER_STRICT is set; unset it to allow LLVM fallback"));
        assert_eq!(retry_delta(2, 4).text, "retrying build (2/4): delta patch abandoned, running a full compile");
        assert_eq!(retries_exhausted(3).text, "build still failing after 3 retries");
        for said in [fallback_crashed("a", "b"), fallback_unsupported("a", "b"), fallback_marked("a", "b"), fallback_host_library("a", "b")] {
            assert!(said.text.contains("LLVM fallback"), "{}", said.text);
        }
    }

    #[test]
    fn lines_usage_messages_match_the_surface_design() {
        let said = stray_flag("--frob", "depot trim");
        assert_eq!(said.text, "unknown flag `--frob` for `whizzler depot trim`");
        assert_eq!(said.hint.as_deref(), Some("run `whizzler depot trim --help`"));
        assert_eq!(stray_flag("--frob", "").text, "unknown flag `--frob` for `whizzler`");
        let said = stray_subverb("depot", "frob");
        assert_eq!(said.text, "unknown depot subcommand `frob`");
        assert_eq!(said.hint.as_deref(), Some("run `whizzler depot --help`"));
        let said = flag_value_absent("--format", "FORMAT");
        assert_eq!(said.text, "`--format` needs a value");
        assert_eq!(said.hint.as_deref(), Some("write it as --format <FORMAT>"));
        let said = bad_value("30x", "--unused-for", "an age such as 30d");
        assert_eq!(said.text, "invalid value `30x` for `--unused-for`");
        assert_eq!(said.hint.as_deref(), Some("expected an age such as 30d"));
        assert_eq!(cpu_budget_zero("--cpu").text, "--cpu needs at least 1 core, got 0");
        assert_eq!(cpu_budget_zero("WHIZZLER_CPU_BUDGET").text, "WHIZZLER_CPU_BUDGET needs at least 1 core, got 0");
        assert_eq!(
            render_combined(&render_other_cargo_command("build")).text,
            "--render cannot be combined with the Cargo command `build`"
        );
    }

    #[test]
    fn lines_utility_results_match_the_surface_design() {
        assert_eq!(checkup_row("ok", "home", "/h"), "  ok    home           /h");
        assert_eq!(checkup_hint("x"), "        [wz hint] x");
        assert_eq!(checkup_summary(3, 1, 0), "checkup: 3 ok, 1 warning(s), 0 failure(s)");
        assert_eq!(
            pool_row("serial", "00", "ready", "123", Path::new("/s")),
            "serial   00   ready  123     /s"
        );
        assert_eq!(audit_result(5, 1, true), "audited 5 entries: 1 corrupt (report only, nothing quarantined)");
        assert_eq!(audit_area("unit entries", 4, 0), "unit entries   4 checked, 0 corrupt");
        assert_eq!(audit_moves(1, 2, 3), "quarantined    1 (vanished 2, not moved 3)");
        assert_eq!(role_not_ready("whizzler build").text, "whizzler build is not implemented yet");
        assert_eq!(kit_line("whizzlerd", "missing"), "whizzlerd  missing");
    }
}
