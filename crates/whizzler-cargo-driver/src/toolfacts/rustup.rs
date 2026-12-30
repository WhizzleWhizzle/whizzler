//! Toolchain facts through rustup and rustc, every call with a timeout.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use super::host_triple;
use super::plugin_file::sysroot_driver_tags;
use super::run::{exe_leaf, find_on_path, find_program, run_bounded};
use crate::envplan::child::ConductorEnv;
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

/// Resolves `cargo` for `dir` and `toolchain`, preferring the active toolchain's own
/// `<sysroot>/bin/cargo` over `cargo` on `PATH` so wrappers or Cargo forks installed in
/// `~/.cargo/bin` cannot hijack metadata or help lookups.
///
/// Order:
/// 1. `WHIZZLER_PIN_CARGO` in `env`
/// 2. Sibling or sysroot `cargo` for `WHIZZLER_PIN_RUSTC` in `env`
/// 3. `<sysroot>/bin/cargo` for an explicit `toolchain` / `RUSTUP_TOOLCHAIN`
///    (checking directory paths and `$RUSTUP_HOME/toolchains` without spawning a process)
/// 4. `<sysroot>/bin/cargo` from `<rustc> --print sysroot` run in `dir`
/// 5. `cargo` on `env`'s `PATH` (or host `PATH` when `env` carries no `PATH`)
pub fn resolve_cargo_executable(
    dir: &Path,
    toolchain: Option<&str>,
    env: &ConductorEnv,
    timeout: Duration,
) -> Option<PathBuf> {
    if let Some(pin) = env.present_value(names::PIN_CARGO) {
        return Some(PathBuf::from(pin));
    }
    if let Some(pin_rustc) = env.present_value(names::PIN_RUSTC) {
        let rustc = PathBuf::from(pin_rustc);
        if let Some(sibling) = rustc.parent().map(|p| p.join(exe_leaf("cargo"))).filter(|p| p.is_file()) {
            return Some(sibling);
        }
        if rustc.is_file()
            && let Some(cargo) = sysroot_cargo_from_rustc(&rustc, dir, env, timeout)
        {
            return Some(cargo);
        }
    }
    let requested = toolchain
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env.text(names::RUSTUP_TOOLCHAIN).map(str::trim).filter(|s| !s.is_empty()));
    if let Some(tc) = requested
        && let Some(cargo) = unpacked_toolchain_cargo(tc, env)
    {
        return Some(cargo);
    }
    let rustc = match env.get(names::PATH) {
        Some(path) => find_on_path("rustc", Some(path), env.get(names::PATHEXT)),
        None => find_program("rustc"),
    };
    if let Some(rustc) = rustc {
        let mut probe_env = env.clone();
        if let Some(name) = toolchain.map(str::trim).filter(|s| !s.is_empty()) {
            probe_env.set(names::RUSTUP_TOOLCHAIN, name);
        }
        if let Some(cargo) = sysroot_cargo_from_rustc(&rustc, dir, &probe_env, timeout) {
            return Some(cargo);
        }
    }
    match env.get(names::PATH) {
        Some(path) => find_on_path("cargo", Some(path), env.get(names::PATHEXT)),
        None => find_program("cargo"),
    }
}

fn unpacked_toolchain_cargo(tc: &str, env: &ConductorEnv) -> Option<PathBuf> {
    let as_path = Path::new(tc);
    if as_path.is_absolute() {
        let cargo = sysroot_bin(as_path).join(exe_leaf("cargo"));
        return cargo.is_file().then_some(cargo);
    }
    if tc.contains(['/', '\\']) || tc.starts_with('.') {
        return None;
    }
    let rustup_home = env.present_value(names::RUSTUP_HOME).map(PathBuf::from).or_else(|| {
        env.present_value(names::USER_HOME)
            .or_else(|| env.present_value(names::USERPROFILE))
            .map(|h| PathBuf::from(h).join(".rustup"))
    })?;
    let toolchains = rustup_home.join("toolchains");
    let host = host_triple();
    [tc.to_string(), format!("{tc}-{host}")].into_iter().find_map(|leaf| {
        let cargo = sysroot_bin(&toolchains.join(leaf)).join(exe_leaf("cargo"));
        cargo.is_file().then_some(cargo)
    })
}

fn sysroot_cargo_from_rustc(
    rustc: &Path,
    dir: &Path,
    env: &ConductorEnv,
    timeout: Duration,
) -> Option<PathBuf> {
    let mut cmd = Command::new(rustc);
    cmd.args(["--print", "sysroot"]);
    env.apply(&mut cmd);
    if dir.is_dir() {
        cmd.current_dir(dir);
    }
    let out = run_bounded(&mut cmd, timeout).ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let sysroot = stdout.trim();
    if sysroot.is_empty() {
        return None;
    }
    let cargo = sysroot_bin(Path::new(sysroot)).join(exe_leaf("cargo"));
    cargo.is_file().then_some(cargo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn rustup_missing_named_toolchain_never_falls_back() {
        let ghost = "wz-no-such-toolchain-1999-01-01";
        assert_eq!(installed_rustc(ghost), None);
        assert_eq!(compiler_banner(Some(ghost), RUSTUP_ASK_SPAN), None);
        assert_eq!(toolchain_sysroot(Some(ghost), RUSTUP_ASK_SPAN), None);
    }

    #[test]
    fn resolve_cargo_executable_prefers_pin_then_sysroot_over_path() {
        let root = crate::chores::burrow::scratch_den("resolve-cargo-exec");
        let path_bin = root.join("path-bin");
        let tc_dir = root.join("rustup/toolchains").join(format!("1.101.0-{}", host_triple()));
        let tc_bin = sysroot_bin(&tc_dir);
        let pin_dir = root.join("pinned");
        std::fs::create_dir_all(&path_bin).unwrap();
        std::fs::create_dir_all(&tc_bin).unwrap();
        std::fs::create_dir_all(&pin_dir).unwrap();

        let path_cargo = path_bin.join(exe_leaf("cargo"));
        let sysroot_cargo = tc_bin.join(exe_leaf("cargo"));
        let pinned_cargo = pin_dir.join(exe_leaf("cargo"));
        let pinned_rustc = pin_dir.join(exe_leaf("rustc"));
        for file in [&path_cargo, &sysroot_cargo, &pinned_cargo, &pinned_rustc] {
            std::fs::write(file, b"").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
        }

        // 1. WHIZZLER_PIN_CARGO wins over everything.
        let pin_env = ConductorEnv::seeded_with([
            (names::PATH.into(), path_bin.clone().into_os_string()),
            (names::RUSTUP_HOME.into(), root.join("rustup").into_os_string()),
            (names::PIN_CARGO.into(), pinned_cargo.clone().into_os_string()),
        ]);
        assert_eq!(
            resolve_cargo_executable(&root, Some("1.101.0"), &pin_env, RUSTUP_ASK_SPAN),
            Some(pinned_cargo.clone())
        );

        // 2. WHIZZLER_PIN_RUSTC prefers its sibling cargo over PATH cargo.
        let pin_rustc_env = ConductorEnv::seeded_with([
            (names::PATH.into(), path_bin.clone().into_os_string()),
            (names::PIN_RUSTC.into(), pinned_rustc.into_os_string()),
        ]);
        assert_eq!(
            resolve_cargo_executable(&root, None, &pin_rustc_env, RUSTUP_ASK_SPAN),
            Some(pinned_cargo)
        );

        // 3. Named toolchain resolves $RUSTUP_HOME/toolchains/<tc>/bin/cargo over PATH cargo.
        let tc_env = ConductorEnv::seeded_with([
            (names::PATH.into(), path_bin.clone().into_os_string()),
            (names::RUSTUP_HOME.into(), root.join("rustup").into_os_string()),
        ]);
        assert_eq!(
            resolve_cargo_executable(&root, Some("1.101.0"), &tc_env, RUSTUP_ASK_SPAN),
            Some(sysroot_cargo.clone())
        );

        // 4. Absolute RUSTUP_TOOLCHAIN dir resolves <dir>/bin/cargo over PATH cargo.
        let abs_env = ConductorEnv::seeded_with([
            (names::PATH.into(), path_bin.clone().into_os_string()),
            (names::RUSTUP_TOOLCHAIN.into(), tc_dir.clone().into_os_string()),
        ]);
        assert_eq!(
            resolve_cargo_executable(&root, None, &abs_env, RUSTUP_ASK_SPAN),
            Some(sysroot_cargo.clone())
        );

        // 5. Fallback to PATH cargo when no rustc or sysroot cargo is present.
        let path_only_env = ConductorEnv::seeded_with([
            (names::PATH.into(), path_bin.clone().into_os_string()),
            (OsString::from(names::RUSTUP_HOME), root.join("empty-rustup").into_os_string()),
        ]);
        assert_eq!(
            resolve_cargo_executable(&root, None, &path_only_env, RUSTUP_ASK_SPAN),
            Some(path_cargo)
        );

        // 6. On Unix, rustc --print sysroot resolves <sysroot>/bin/cargo over PATH cargo.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let fake_rustc = path_bin.join("rustc");
            std::fs::write(&fake_rustc, format!("#!/bin/sh\necho '{}'\n", tc_dir.display())).unwrap();
            std::fs::set_permissions(&fake_rustc, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(
                resolve_cargo_executable(&root, None, &path_only_env, RUSTUP_ASK_SPAN),
                Some(sysroot_cargo)
            );
        }

        let _ = std::fs::remove_dir_all(&root);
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
