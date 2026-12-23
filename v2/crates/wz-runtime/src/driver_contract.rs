//! Shared driver/conductor/daemon delta path, FNV-1a berth hashing, and parallel-frontend helpers.

use std::path::{Component, Path, PathBuf};

use crate::env_registry::{ChildEnv, keyword_flag_is_off, keyword_flag_is_on};

/// Subdirectory under a Cargo profile directory holding delta snapshots, recipes, and bases.
pub const DELTA_DIR_NAME: &str = ".whizzler-delta";

/// Returns `<profile_dir>/.whizzler-delta` for a Cargo artifact path such as
/// `target/debug/deps/app-1a2b`, `target/debug/examples/demo`,
/// `target/debug/build/<pkg>/<hash>/out/app`, or `target/debug/app`.
pub fn delta_dir_for(artifact: &Path) -> PathBuf {
    let parent = artifact.parent().unwrap_or_else(|| Path::new("."));
    let profile_dir = match parent.file_name().and_then(|n| n.to_str()) {
        Some("deps" | "examples" | "incremental" | "build") => parent.parent().unwrap_or(parent),
        Some("out") => {
            // Cargo `-Zbuild-dir` / build-unit layout: `<profile>/build/<pkg>/<hash>/out/<artifact>`.
            let mut cur = parent;
            let mut found = None;
            for _ in 0..4 {
                if let Some(p) = cur.parent() {
                    if p.file_name().and_then(|n| n.to_str()) == Some("build") {
                        found = p.parent();
                        break;
                    }
                    cur = p;
                } else {
                    break;
                }
            }
            found.unwrap_or(parent)
        }
        _ => parent,
    };
    profile_dir.join(DELTA_DIR_NAME)
}

/// Standard 64-bit FNV-1a hash (used for deterministic crate-affine worker berth ordering).
pub const fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// Computes a deterministic 64-bit path hash from the first 8 little-endian bytes of
/// `blake3::hash` over normalized path bytes.
///
/// Completely independent of `std::hash::RandomState` and Rust compiler version.
pub fn path_hash64(path: &Path) -> u64 {
    let normalized = normalize_path_bytes(path);
    let hash = blake3::hash(&normalized);
    let bytes = hash.as_bytes();
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

fn normalize_path_bytes(path: &Path) -> Vec<u8> {
    if let Some(s) = path.to_str() {
        let unified = s.replace('\\', "/");
        let is_abs = unified.starts_with('/');
        let mut parts: Vec<&str> = Vec::new();
        for seg in unified.split('/') {
            if seg.is_empty() || seg == "." {
                continue;
            }
            parts.push(seg);
        }
        let mut out = String::with_capacity(unified.len());
        if is_abs {
            out.push('/');
        }
        out.push_str(&parts.join("/"));
        return out.into_bytes();
    }

    // Fallback for non-UTF-8 Unix paths: normalize lexical components cleanly.
    let mut out = Vec::new();
    let mut first = true;
    for comp in path.components() {
        match comp {
            Component::CurDir => continue,
            Component::RootDir => {
                out.push(b'/');
                first = false;
                continue;
            }
            other => {
                if !first && !out.ends_with(b"/") {
                    out.push(b'/');
                }
                out.extend_from_slice(other.as_os_str().as_encoded_bytes());
                first = false;
            }
        }
    }
    out
}

/// Constructs `<base_dir>/delta-<16-hex-path_hash64>` for resident delta/incremental artifacts.
pub fn hashed_delta_dir_for(base_dir: &Path, key_path: &Path) -> PathBuf {
    base_dir.join(format!("delta-{:016x}", path_hash64(key_path)))
}

/// Returns a normalized rustc argument vector with `-C incremental=...` / `-Cincremental=...`
/// flags stripped cleanly (handling both split two-argument and single-argument forms).
pub fn pruned_incremental_dir(args: &[String]) -> Vec<String> {
    let mut result = Vec::new();
    let mut iter = args.iter().peekable();
    let mut after_terminator = false;

    while let Some(arg) = iter.next() {
        if after_terminator {
            result.push(arg.clone());
            continue;
        }
        if arg == "--" {
            after_terminator = true;
            result.push(arg.clone());
            continue;
        }
        if is_compact_incremental_flag(arg) {
            continue;
        }
        if arg == "-C"
            && iter
                .peek()
                .is_some_and(|next| is_incremental_codegen_value(next))
        {
            iter.next();
            continue;
        }
        result.push(arg.clone());
    }

    result
}

fn is_incremental_codegen_value(value: &str) -> bool {
    value == "incremental" || value.starts_with("incremental=")
}

fn is_compact_incremental_flag(arg: &str) -> bool {
    arg.strip_prefix("-C")
        .is_some_and(is_incremental_codegen_value)
}

/// Scans `args` up to `--` for the last `-Zthreads=N` / `-Z threads=N` value and whether any
/// query-only flag (`--version`, `-V`, `-vV`, `--help`, `-h`, `--print`, `--print=...`) appears.
fn scan_z_threads_and_query(args: &[String]) -> (Option<usize>, bool) {
    let mut explicit_z_threads: Option<usize> = None;
    let mut is_query_only = false;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            break;
        }
        if matches!(arg.as_str(), "--version" | "-V" | "-vV" | "--help" | "-h")
            || arg == "--print"
            || arg.starts_with("--print=")
        {
            is_query_only = true;
        }
        if let Some(rest) = arg.strip_prefix("-Z") {
            if rest.is_empty() {
                if let Some(next) = args.get(i + 1) {
                    if let Some(n_str) = next.strip_prefix("threads=")
                        && let Ok(n) = n_str.trim().parse::<usize>()
                    {
                        explicit_z_threads = Some(n);
                    }
                    i += 2;
                    continue;
                }
            } else if let Some(n_str) = rest.strip_prefix("threads=")
                && let Ok(n) = n_str.trim().parse::<usize>()
            {
                explicit_z_threads = Some(n);
            }
        }
        i += 1;
    }
    (explicit_z_threads, is_query_only)
}

/// Returns `true` when the last `-Zthreads=N` / `-Z threads=N` flag in `args` sets `N > 1`.
pub fn wants_parallel_frontend(args: &[String]) -> bool {
    scan_z_threads_and_query(args).0.is_some_and(|n| n > 1)
}

/// Deterministic predicate returning whether parallel frontend compilation should be requested
/// based on explicit `-Z threads`, environment overrides, and `pool_limit > 1`.
pub fn wants_parallel_frontend_with_env(
    args: &[String],
    env: &ChildEnv,
    pool_limit: usize,
) -> bool {
    if pool_limit <= 1 {
        return false;
    }

    // Explicit env opt-out takes precedence over defaults.
    if let Some(val) = env.get("WHIZZLER_PARALLEL_FRONTEND")
        && keyword_flag_is_off(val)
    {
        return false;
    }

    // Explicit WHIZZLER_THREADS <= 1 disables parallel frontend.
    if let Some(val) = env.get("WHIZZLER_THREADS")
        && let Ok(n) = val.trim().parse::<usize>()
        && n <= 1
    {
        return false;
    }

    let (explicit_z_threads, is_query_only) = scan_z_threads_and_query(args);

    if is_query_only {
        return false;
    }

    if let Some(threads) = explicit_z_threads {
        return threads > 1;
    }

    if let Some(val) = env.get("WHIZZLER_PARALLEL_FRONTEND")
        && keyword_flag_is_on(val)
    {
        return true;
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env_registry::{EnvRegistry, EnvSource};

    #[test]
    fn path_hash64_is_deterministic_and_normalizes_separators() {
        let a = path_hash64(Path::new("/workspace/crate/src/lib.rs"));
        let b = path_hash64(Path::new("/workspace//crate/./src/lib.rs"));
        let c = path_hash64(Path::new("/workspace/crate/src/main.rs"));
        assert_eq!(a, b);
        assert_ne!(a, c);

        // Matches direct BLAKE3 first-8-LE-bytes formula.
        let expected = u64::from_le_bytes(
            blake3::hash(b"/workspace/crate/src/lib.rs").as_bytes()[0..8]
                .try_into()
                .unwrap(),
        );
        assert_eq!(a, expected);

        let delta = hashed_delta_dir_for(Path::new("/tmp/wz"), Path::new("/workspace/crate/src/lib.rs"));
        assert_eq!(
            delta,
            PathBuf::from(format!("/tmp/wz/delta-{expected:016x}"))
        );
    }

    #[test]
    fn pruned_incremental_dir_strips_both_forms_only() {
        let args: Vec<String> = [
            "--edition=2024",
            "-C",
            "opt-level=2",
            "-C",
            "incremental=/tmp/inc1",
            "-Cincremental=/tmp/inc2",
            "-Cdebuginfo=1",
            "-C",
            "link-arg=incremental=keep",
            "--",
            "-Cincremental=/literal-file",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let pruned = pruned_incremental_dir(&args);
        assert_eq!(
            pruned,
            vec![
                "--edition=2024",
                "-C",
                "opt-level=2",
                "-Cdebuginfo=1",
                "-C",
                "link-arg=incremental=keep",
                "--",
                "-Cincremental=/literal-file",
            ]
        );
    }

    #[test]
    fn wants_parallel_frontend_honors_pool_limit_flags_and_env() {
        let reg = EnvRegistry::global();
        let default_env = ChildEnv::empty();
        let compile_args: Vec<String> = vec!["src/lib.rs".into(), "--crate-type=lib".into()];

        assert!(!wants_parallel_frontend_with_env(&compile_args, &default_env, 1));
        assert!(wants_parallel_frontend_with_env(&compile_args, &default_env, 4));

        // Explicit -Z threads=1 disables; last -Z threads wins.
        let z1: Vec<String> = vec!["-Z".into(), "threads=1".into(), "src/lib.rs".into()];
        assert!(!wants_parallel_frontend_with_env(&z1, &default_env, 8));

        let z_override: Vec<String> = vec![
            "-Zthreads=1".into(),
            "-Z".into(),
            "threads=4".into(),
            "src/lib.rs".into(),
        ];
        assert!(wants_parallel_frontend_with_env(&z_override, &default_env, 8));

        // Query-only flags do not request parallel frontend.
        let query: Vec<String> = vec!["--print=cfg".into()];
        assert!(!wants_parallel_frontend_with_env(&query, &default_env, 8));

        // Env overrides.
        let env_off = ChildEnv::from_source(
            &EnvSource::from_pairs([("WHIZZLER_PARALLEL_FRONTEND", "0")]),
            reg,
        );
        assert!(!wants_parallel_frontend_with_env(&z_override, &env_off, 8));

        let env_threads_1 = ChildEnv::from_source(
            &EnvSource::from_pairs([("WHIZZLER_THREADS", "1")]),
            reg,
        );
        assert!(!wants_parallel_frontend_with_env(&compile_args, &env_threads_1, 8));
    }
}
