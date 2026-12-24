//! The probe-answer cache (§2.4 step 1, D5): `$WHIZZLER_HOME/cache/probes/<key>.answer`
//! holds the exit code line, then the stdout length and bytes. Keyed by the identity of
//! every program involved (path and stat), the arguments, stdin, cwd and the variables a
//! probe answer depends on. Only real toolchain binaries that have settled are cached.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::keys::{Keyer, PROBE_MEMO_TAG};
use crate::rustcwrap::wzid::FileStamp;

/// Variables a probe answer depends on besides the arguments.
const PROBE_ENV: [&str; 6] = [names::RUSTC_BOOTSTRAP, names::SDKROOT, names::DEVELOPER_DIR, names::RUSTUP_TOOLCHAIN, names::RUST_TARGET_PATH, names::CARGO_ENCODED_RUSTFLAGS];

/// One cached probe answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeAnswer {
    pub exit: i32,
    pub stdout: Vec<u8>,
}

pub fn probe_dir(home: &Path) -> PathBuf {
    home.join("cache").join("probes")
}

/// A program is cacheable when it is a settled file inside a toolchain (`<root>/bin/<x>`
/// next to `<root>/lib/rustlib`): rustup proxies and wrappers choose toolchains at run time.
fn toolchain_binary(program: &Path, now: SystemTime) -> Option<FileStamp> {
    let real = std::fs::canonicalize(program).ok()?;
    let root = real.parent()?.parent()?;
    if !root.join("lib").join("rustlib").is_dir() {
        return None;
    }
    let meta = std::fs::metadata(&real).ok()?;
    whizzler_depot::has_quiesced(&meta, now).then(|| FileStamp::of(&meta))
}

/// True for pure `rustc` version queries (`-vV`, `-v -V`, `-V`, `--version`,
/// `--version --verbose`, `-v --version`) whose output depends only on the real
/// toolchain binary and environment, never on `cwd`.
fn is_version_probe(args: &[OsString], stdin: &[u8]) -> bool {
    stdin.is_empty()
        && (args == [OsStr::new("-vV")]
            || args == [OsStr::new("-v"), OsStr::new("-V")]
            || args == [OsStr::new("--version")]
            || args == [OsStr::new("-V")]
            || args == [OsStr::new("--version"), OsStr::new("--verbose")]
            || args == [OsStr::new("-v"), OsStr::new("--version")])
}

/// The cache key of a probe; `None` when it must run fresh.
pub fn probe_memo_key(programs: &[PathBuf], args: &[OsString], stdin: &[u8], cwd: &Path, env: &ConductorEnv) -> Option<String> {
    probe_key_at(programs, args, stdin, cwd, env, SystemTime::now())
}

pub(crate) fn probe_key_at(
    programs: &[PathBuf],
    args: &[OsString],
    stdin: &[u8],
    cwd: &Path,
    env: &ConductorEnv,
    now: SystemTime,
) -> Option<String> {
    let mut keyer = Keyer::new(PROBE_MEMO_TAG, false);
    for program in programs {
        let stamp = toolchain_binary(program, now)?;
        keyer.field("program", program.as_os_str().as_encoded_bytes());
        keyer.field("stamp", format!("{stamp:?}"));
    }
    for arg in args {
        keyer.field("arg", arg.as_encoded_bytes());
    }
    keyer.field("stdin", stdin);
    let effective_cwd = if is_version_probe(args, stdin) { b"" } else { cwd.as_os_str().as_encoded_bytes() };
    keyer.field("cwd", effective_cwd);
    for name in PROBE_ENV {
        match env.get(name) {
            Some(v) => keyer.field(name, v.as_encoded_bytes()),
            None => keyer.field(name, b"\0unset"),
        }
    }
    let mut deployment: Vec<_> = env
        .as_pairs()
        .iter()
        .filter(|(k, _)| k.to_str().is_some_and(|k| k.ends_with(names::DEPLOYMENT_TARGET_SUFFIX)))
        .collect();
    deployment.sort();
    for (k, v) in deployment {
        keyer.field("deployment", k.as_encoded_bytes());
        keyer.field("value", v.as_encoded_bytes());
    }
    Some(keyer.finish().0.as_str().to_string())
}

pub fn recall_probe(home: &Path, key: &str) -> Option<ProbeAnswer> {
    let bytes = std::fs::read(probe_dir(home).join(format!("{key}.answer"))).ok()?;
    let first = bytes.iter().position(|b| *b == b'\n')?;
    let exit: i32 = std::str::from_utf8(&bytes[..first]).ok()?.parse().ok()?;
    let rest = &bytes[first + 1..];
    let second = rest.iter().position(|b| *b == b'\n')?;
    let len: usize = std::str::from_utf8(&rest[..second]).ok()?.parse().ok()?;
    let body = &rest[second + 1..];
    (body.len() == len).then(|| ProbeAnswer { exit, stdout: body.to_vec() })
}

/// Stores a successful, stderr-free answer; errors are ignored.
pub fn keep_probe(home: &Path, key: &str, answer: &ProbeAnswer) {
    let dir = probe_dir(home);
    if whizzler_depot::mint_owner_dirs(&dir).is_err() {
        return;
    }
    let mut bytes = format!("{}\n{}\n", answer.exit, answer.stdout.len()).into_bytes();
    bytes.extend_from_slice(&answer.stdout);
    let _ = whizzler_depot::swap_in_owner_note(&dir.join(format!("{key}.answer")), &bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_rust_kit(root: &Path) -> PathBuf {
        for sub in ["lib/rustlib", "bin"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let rustc = root.join("bin").join("rustc");
        std::fs::write(&rustc, "#!/bin/sh\n").unwrap();
        rustc
    }

    fn probe_memo_key(programs: &[PathBuf], args: &[OsString], stdin: &[u8], cwd: &Path, env: &ConductorEnv) -> Option<String> {
        let later = SystemTime::now() + std::time::Duration::from_secs(3600);
        probe_key_at(programs, args, stdin, cwd, env, later)
    }

    #[test]
    fn probe_cache_is_keyed_by_program_identity_and_round_trips() {
        let base = std::env::temp_dir().join(format!("wz-probe-{}", std::process::id()));
        let rustc = mock_rust_kit(&base.join("tc"));
        let env = ConductorEnv::seeded_with(Vec::new());
        let args = vec![OsString::from("-vV")];
        let key = probe_memo_key(std::slice::from_ref(&rustc), &args, b"", &base, &env).expect("a settled toolchain binary is cacheable");
        assert_eq!(key, probe_memo_key(std::slice::from_ref(&rustc), &args, b"", &base, &env).unwrap());
        assert_ne!(key, probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("--print=cfg")], b"", &base, &env).unwrap());
        let boot = ConductorEnv::seeded_with(vec![(OsString::from("RUSTC_BOOTSTRAP"), OsString::from("1"))]);
        assert_ne!(key, probe_memo_key(std::slice::from_ref(&rustc), &args, b"", &base, &boot).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&rustc, b"#!/bin/sh\n# a different rustc\n").unwrap();
        let changed = probe_memo_key(std::slice::from_ref(&rustc), &args, b"", &base, &env);
        assert_ne!(changed.as_deref(), Some(key.as_str()), "a replaced rustc never answers from the old entry");
        let stray = base.join("rustc");
        std::fs::write(&stray, b"x").unwrap();
        assert_eq!(probe_memo_key(&[stray], &args, b"", &base, &env), None, "not inside a toolchain");

        let home = base.join("home");
        let answer = ProbeAnswer { exit: 0, stdout: b"rustc 1.0\nhost: x\n".to_vec() };
        keep_probe(&home, &key, &answer);
        assert_eq!(recall_probe(&home, &key), Some(answer));
        assert_eq!(recall_probe(&home, "missing"), None);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn version_probe_is_cwd_independent_while_other_probes_keep_cwd() {
        let base = std::env::temp_dir().join(format!("wz-probe-cwd-{}", std::process::id()));
        let rustc = mock_rust_kit(&base.join("tc"));
        let env = ConductorEnv::seeded_with(Vec::new());
        let dir_a = base.join("repo-a");
        let dir_b = base.join("repo-b");

        let vv_a = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("-vV")], b"", &dir_a, &env).unwrap();
        let vv_b = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("-vV")], b"", &dir_b, &env).unwrap();
        let vv_empty = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("-vV")], b"", Path::new(""), &env).unwrap();
        assert_eq!(vv_a, vv_b);
        assert_eq!(vv_a, vv_empty);

        let split_a = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("-v"), OsString::from("-V")], b"", &dir_a, &env).unwrap();
        let split_b = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("-v"), OsString::from("-V")], b"", &dir_b, &env).unwrap();
        assert_eq!(split_a, split_b);
        assert_ne!(vv_a, split_a);

        let ver_a = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("--version")], b"", &dir_a, &env).unwrap();
        let ver_b = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("--version")], b"", &dir_b, &env).unwrap();
        assert_eq!(ver_a, ver_b, "--version must be cwd-independent");
        assert_ne!(ver_a, vv_a);

        let short_v_a = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("-V")], b"", &dir_a, &env).unwrap();
        let short_v_b = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("-V")], b"", &dir_b, &env).unwrap();
        assert_eq!(short_v_a, short_v_b, "-V must be cwd-independent");
        assert_ne!(short_v_a, ver_a);
        assert_ne!(short_v_a, vv_a);

        let long_vv_a = probe_memo_key(
            std::slice::from_ref(&rustc),
            &[OsString::from("--version"), OsString::from("--verbose")],
            b"",
            &dir_a,
            &env,
        )
        .unwrap();
        let long_vv_b = probe_memo_key(
            std::slice::from_ref(&rustc),
            &[OsString::from("--version"), OsString::from("--verbose")],
            b"",
            &dir_b,
            &env,
        )
        .unwrap();
        assert_eq!(long_vv_a, long_vv_b, "--version --verbose must be cwd-independent");

        let cfg_a = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("--print=cfg")], b"", &dir_a, &env).unwrap();
        let cfg_b = probe_memo_key(std::slice::from_ref(&rustc), &[OsString::from("--print=cfg")], b"", &dir_b, &env).unwrap();
        assert_ne!(cfg_a, cfg_b, "non-version probes must stay keyed by cwd");
        let _ = std::fs::remove_dir_all(&base);
    }
}
