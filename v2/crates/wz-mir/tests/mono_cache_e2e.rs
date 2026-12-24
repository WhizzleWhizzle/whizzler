//! End-to-end cross-crate `WFC6_NS_MONO_BODY` test driving real `rustc` with
//! `rustc_codegen_whizzler_v2` against a shared generation-based `WHIZZLER_CACHE_DIR`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn backend_plugin_path() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let leaf = if cfg!(windows) {
        "rustc_codegen_whizzler_v2.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_whizzler_v2.dylib"
    } else {
        "librustc_codegen_whizzler_v2.so"
    };
    let release = manifest.join("target").join("release").join(leaf);
    if release.is_file() {
        return release;
    }
    let debug = manifest.join("target").join("debug").join(leaf);
    if debug.is_file() {
        return debug;
    }
    // Fall back to cargo's sibling deps dir when run from `cargo test`.
    let exe = std::env::current_exe().expect("current_exe");
    for ancestor in exe.ancestors().skip(1).take(4) {
        let cand = ancestor.join(leaf);
        if cand.is_file() {
            return cand;
        }
    }
    panic!("could not locate `{leaf}` in target/release or target/debug");
}

#[test]
fn cross_crate_mono_cache_persists_and_hits_under_real_rustc() {
    let plugin = backend_plugin_path();
    let stamp = format!("wz-mono-e2e-{}", std::process::id());
    let workspace = std::env::temp_dir().join(stamp);
    let mono_store = workspace.join("mono");
    if workspace.exists() {
        let _ = fs::remove_dir_all(&workspace);
    }
    fs::create_dir_all(&mono_store).expect("create mono store");

    let lib_src = workspace.join("shared_gen.rs");
    fs::write(
        &lib_src,
        r#"
#[inline(never)]
pub fn fold_sum<const N: usize>(xs: &[u64; N], seed: u64) -> u64 {
    let mut acc = seed;
    let mut i = 0;
    while i < N {
        acc = acc.wrapping_mul(31).wrapping_add(xs[i]);
        i += 1;
    }
    acc
}

pub fn entry_lib(seed: u64) -> u64 {
    let data = [1u64, 2, 3, 4];
    fold_sum::<4>(&data, seed)
}
"#,
    )
    .unwrap();

    let bin_a_src = workspace.join("crate_a.rs");
    fs::write(
        &bin_a_src,
        r#"
#[inline(never)]
pub fn compute_generic(xs: &[u64; 4], seed: u64) -> u64 {
    let mut acc = seed;
    let mut i = 0;
    while i < 4 {
        acc = acc.wrapping_mul(31).wrapping_add(xs[i]);
        i += 1;
    }
    acc
}

fn main() {
    let data = [3u64, 5, 7, 11];
    let out = compute_generic(&data, 1);
    assert_eq!(out, (((1u64 * 31 + 3) * 31 + 5) * 31 + 7) * 31 + 11);
}
"#,
    )
    .unwrap();

    let bin_b_src = workspace.join("crate_b.rs");
    fs::write(
        &bin_b_src,
        r#"
#[inline(never)]
pub fn compute_generic(xs: &[u64; 4], seed: u64) -> u64 {
    let mut acc = seed;
    let mut i = 0;
    while i < 4 {
        acc = acc.wrapping_mul(31).wrapping_add(xs[i]);
        i += 1;
    }
    acc
}

fn main() {
    let data = [2u64, 4, 6, 8];
    let out = compute_generic(&data, 5);
    assert_eq!(out, (((5u64 * 31 + 2) * 31 + 4) * 31 + 6) * 31 + 8);
}
"#,
    )
    .unwrap();

    let run_rustc = |src: &PathBuf, out: &PathBuf, crate_name: &str, crate_type: &str| {
        let output = Command::new("rustc")
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("--edition=2021")
            .arg("-Copt-level=0")
            .arg("-Cdebuginfo=1")
            .arg("--crate-name")
            .arg(crate_name)
            .arg("--crate-type")
            .arg(crate_type)
            .arg(src)
            .arg("-o")
            .arg(out)
            .env("WHIZZLER_CACHE_DIR", &mono_store)
            .env("WHIZZLER_ENABLE_MONO_CACHE", "1")
            .env("WHIZZLER_MONO_STATS", "1")
            .env("WHIZZLER_STRICT", "1")
            .output()
            .expect("spawn rustc");
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(
            output.status.success(),
            "rustc failed for {crate_name}: status={:?}\nstderr:\n{stderr}",
            output.status
        );
        stderr
    };

    let exe_ext = if cfg!(windows) { ".exe" } else { "" };
    let out_a = workspace.join(format!("crate_a{exe_ext}"));
    let out_b = workspace.join(format!("crate_b{exe_ext}"));
    let lib_out = workspace.join("libshared_gen.rlib");

    let _stderr_lib = run_rustc(&lib_src, &lib_out, "shared_gen", "rlib");
    assert!(mono_store.join("latest").is_file(), "mono_store/latest must exist after lib build");

    let _stderr_a = run_rustc(&bin_a_src, &out_a, "crate_a", "bin");
    let stderr_b = run_rustc(&bin_b_src, &out_b, "crate_b", "bin");

    // Extract hits=N from mono_cache stderr line(s).
    let total_hits: u64 = stderr_b
        .lines()
        .filter_map(|line| {
            let pos = line.find("mono_cache: hits=")?;
            let rest = &line[pos + "mono_cache: hits=".len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u64>().ok()
        })
        .sum();
    assert!(
        total_hits > 0,
        "expected crate_b to hit WFC6_NS_MONO_BODY populated by crate_a; stderr:\n{stderr_b}"
    );

    assert!(Command::new(&out_a).status().unwrap().success());
    assert!(Command::new(&out_b).status().unwrap().success());

    let _ = fs::remove_dir_all(&workspace);
}
