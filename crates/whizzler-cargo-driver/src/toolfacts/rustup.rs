//! Toolchain facts through rustup and rustc, every call with a timeout.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use super::plugin_file::sysroot_driver_tags;
use super::run::{exe_leaf, find_program, run_bounded};
use crate::envplan::names;
use crate::envplan::user_child_env;

/// A probe of rustup or rustc gets this long.
pub const RUSTUP_ASK_SPAN: Duration = Duration::from_secs(20);

/// One installed toolchain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstalledToolchain {
    pub name: String,
    /// The toolchain directory (its sysroot) when rustup printed it.
    pub dir: Option<PathBuf>,
}

/// `rustup toolchain list -v`; empty without rustup.
pub fn list_toolchains(timeout: Duration) -> Vec<InstalledToolchain> {
    let Some(rustup) = find_program("rustup") else {
        return Vec::new();
    };
    let mut cmd = Command::new(rustup);
    cmd.args(["toolchain", "list", "-v"]);
    user_child_env().apply(&mut cmd);
    let Ok(out) = run_bounded(&mut cmd, timeout) else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_toolchain_list(&String::from_utf8_lossy(&out.stdout))
}

/// Parses `rustup toolchain list -v`: `<name> [(default)] [(active)] [<path>]` per line.
pub fn parse_toolchain_list(text: &str) -> Vec<InstalledToolchain> {
    text.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let name = words.next()?.to_string();
            if name.starts_with('(') || name == "no" {
                return None;
            }
            let dir = line
                .split_whitespace()
                .skip(1)
                .last()
                .map(PathBuf::from)
                .filter(|p| p.is_absolute());
            Some(InstalledToolchain { name, dir })
        })
        .collect()
}

/// The `rustc` of an installed toolchain (`nightly-2026-11-13` also matches its
/// host-suffixed rustup name). `None` when rustup does not list it.
pub fn installed_rustc(name: &str) -> Option<PathBuf> {
    list_toolchains(RUSTUP_ASK_SPAN)
        .into_iter()
        .find(|tc| tc.name == name || tc.name.strip_prefix(name).is_some_and(|rest| rest.starts_with('-')))
        .and_then(|tc| tc.dir)
        .map(|dir| sysroot_bin(&dir).join(exe_leaf("rustc")))
        .filter(|rustc| rustc.is_file())
}

/// A `rustc` command. A named toolchain runs its own `<toolchain dir>/bin/rustc` (a
/// `rustc` on PATH may be a shim that ignores `RUSTUP_TOOLCHAIN`) and is `None` when
/// that toolchain is not installed: there is no fallback to another rustc.
/// Without a name, `rustc` on PATH.
fn rustc_for(toolchain: Option<&str>) -> Option<Command> {
    let rustc = match toolchain {
        Some(name) => installed_rustc(name)?,
        None => find_program("rustc").unwrap_or_else(|| PathBuf::from("rustc")),
    };
    let mut cmd = Command::new(rustc);
    let mut env = user_child_env();
    if let Some(name) = toolchain {
        env.set(names::RUSTUP_TOOLCHAIN, name);
    }
    env.apply(&mut cmd);
    Some(cmd)
}

/// `rustc -vV` of a toolchain (or the default one), when it answers in time.
pub fn compiler_banner(toolchain: Option<&str>, timeout: Duration) -> Option<String> {
    let mut cmd = rustc_for(toolchain)?;
    let out = run_bounded(cmd.arg("-vV"), timeout).ok().filter(|out| out.status.success())?;
    let banner = String::from_utf8_lossy(&out.stdout);
    banner.starts_with("rustc ").then(|| banner.into_owned())
}

/// `rustc --print sysroot` of a toolchain.
pub fn toolchain_sysroot(toolchain: Option<&str>, timeout: Duration) -> Option<PathBuf> {
    let mut cmd = rustc_for(toolchain)?;
    cmd.args(["--print", "sysroot"]);
    let out = run_bounded(&mut cmd, timeout).ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !text.is_empty()).then(|| PathBuf::from(text))
}

/// The installed toolchain whose sysroot provides `driver_tag`, if any.
pub fn toolchain_for_driver(driver_tag: &str, timeout: Duration) -> Option<String> {
    for toolchain in list_toolchains(timeout) {
        let sysroot = toolchain.dir.clone().or_else(|| toolchain_sysroot(Some(&toolchain.name), timeout));
        if let Some(sysroot) = sysroot
            && sysroot_driver_tags(&sysroot).iter().any(|tag| tag == driver_tag)
        {
            return Some(toolchain.name);
        }
    }
    None
}

/// The `bin` directory of a sysroot.
pub fn sysroot_bin(sysroot: &Path) -> PathBuf {
    sysroot.join("bin")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rustup_missing_named_toolchain_never_falls_back() {
        let ghost = "wz-no-such-toolchain-1999-01-01";
        assert_eq!(installed_rustc(ghost), None);
        assert_eq!(compiler_banner(Some(ghost), RUSTUP_ASK_SPAN), None);
        assert_eq!(toolchain_sysroot(Some(ghost), RUSTUP_ASK_SPAN), None);
    }

    #[test]
    fn rustup_list_parses_names_markers_and_paths() {
        let p1 = if cfg!(windows) { r"C:\Users\me\.rustup\toolchains\stable-x86_64-pc-windows-msvc" } else { "/Users/me/.rustup/toolchains/stable-aarch64-apple-darwin" };
        let p2 = if cfg!(windows) { r"C:\r\beta" } else { "/r/beta" };
        let text = format!(
            "stable-aarch64-apple-darwin (default) {p1}\n\
             nightly-2026-11-13-aarch64-apple-darwin (active)\n\
             beta {p2}\n"
        );
        let list = parse_toolchain_list(&text);
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].name, "stable-aarch64-apple-darwin");
        assert_eq!(list[0].dir, Some(PathBuf::from(p1)));
        assert_eq!(list[1].dir, None);
        assert_eq!(list[2].dir, Some(PathBuf::from(p2)));
        assert!(parse_toolchain_list("no installed toolchains\n").is_empty());
    }
}
