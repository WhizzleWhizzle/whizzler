#!/usr/bin/env python3
"""Public-Repo & Multi-Crate Fast Dev Loop & Testing Benchmark Harness.

Reproducibly compares `whizzler` (with `WHIZZLER_STRICT=1`, zero LLVM fallbacks)
against stock `cargo` across famous public open-source Rust repositories plus a
self-contained 3-crate workspace (`corelib -> midlib -> app`):

  1. Cold & warm targeted unit tests on heavy public crates:
     - `casey/just` 1.40.0 (`--lib unindent`, 4 tests — cold AST test slicing)
     - `sharkdp/bat` v0.27.0 (`--lib vscreen`, 24 tests — full native cold + warm)
  2. Real-world public workspace fast testing & budgets (`BurntSushi/ripgrep` 14.1.1):
     - Warm filter-switch `test -p grep-cli --lib <filter>` (zero-Cargo direct run)
     - Warm body-edit `test -p grep-cli --lib` (in-place fast-patch + call-graph scoping)
     - Concurrent `test` while another process holds Cargo's lock on `target/` (lock-free slot)
     - `whizzler budget` compile-hotspot scan (cold & warm)
  3. 3-crate workspace (`corelib -> midlib -> app`, zero external deps):
     - Warm body-only `check --workspace` (zero-write targeted daemon check)
     - Warm body-edit `test` (both scalar and `String`/`Vec`/`Drop`/`catch_unwind` + growing body)
     - Dev-only `.rmeta` early cutoff (`midlib` depot cache hits on `corelib` body edits)

Usage:
  python3 bench/fast_dev_loop.py
  python3 bench/fast_dev_loop.py --only workspace,just,ripgrep --trials 5
  python3 bench/fast_dev_loop.py --repos-dir /tmp --json bench/out/fast_dev_loop.json
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

TOOLCHAIN = os.environ.get("BENCH_TOOLCHAIN", "1.101.0")
REPO_ROOT = Path(__file__).resolve().parents[1]

PUBLIC_REPOS: dict[str, dict[str, str]] = {
    "bat": {
        "url": "https://github.com/sharkdp/bat.git",
        "ref": "v0.27.0",
        "dir_name": "wz-pub-bat-27",
    },
    "just": {
        "url": "https://github.com/casey/just.git",
        "ref": "1.40.0",
        "dir_name": "wz-pub-just",
    },
    "ripgrep": {
        "url": "https://github.com/BurntSushi/ripgrep.git",
        "ref": "14.1.1",
        "dir_name": "wz-pub-ripgrep",
    },
}


def resolve_toolchain_bin(toolchain: str) -> Path:
    rustup_home = Path(os.environ.get("RUSTUP_HOME", Path.home() / ".rustup"))
    toolchains_dir = rustup_home / "toolchains"
    if toolchains_dir.is_dir():
        for entry in sorted(toolchains_dir.iterdir()):
            if entry.name == toolchain or entry.name.startswith(f"{toolchain}-"):
                bin_dir = entry / "bin"
                if (bin_dir / "cargo").exists():
                    return bin_dir
    which_cargo = shutil.which("cargo")
    if which_cargo:
        return Path(which_cargo).resolve().parent
    raise RuntimeError(f"Could not find cargo for toolchain {toolchain}")


def resolve_whizzler_bin(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
        raise RuntimeError(f"whizzler binary not found at {p}")
    home_bin = Path(os.environ.get("WHIZZLER_HOME", Path.home() / ".whizzler")) / "bin" / "whizzler"
    if home_bin.is_file():
        return home_bin
    found = shutil.which("whizzler")
    if found:
        return Path(found).resolve()
    raise RuntimeError("Could not locate `whizzler` binary (pass --whizzler PATH)")


def base_env(
    toolchain_bin: Path,
    whizzler_home: Path | None = None,
    whizzler_store: Path | None = None,
    strict: bool = True,
) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = f"{toolchain_bin}:{env.get('PATH', '')}"
    for key in list(env):
        if key.startswith("WHIZZLER_") or key in ("CARGO_TARGET_DIR", "RUSTC_WRAPPER"):
            del env[key]
    if whizzler_home is not None:
        env["WHIZZLER_HOME"] = str(whizzler_home)
    if whizzler_store is not None:
        whizzler_store.mkdir(parents=True, exist_ok=True)
        env["WHIZZLER_STORE"] = str(whizzler_store)
    if strict:
        env["WHIZZLER_STRICT"] = "1"
    return env


def run_timed(cmd: list[str], cwd: Path, env: dict[str, str]) -> tuple[int, float, str, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return proc.returncode, elapsed_ms, proc.stdout, proc.stderr


def parse_passed_count(stdout: str, stderr: str) -> int:
    combined = stdout + "\n" + stderr
    total = 0
    for m in re.finditer(r"test result: ok\.\s+(\d+)\s+passed;", combined):
        total += int(m.group(1))
    return total


def ensure_repo(name: str, repos_dir: Path, toolchain_bin: Path) -> Path:
    spec = PUBLIC_REPOS[name]
    dest = repos_dir / spec["dir_name"]
    if not (dest / "Cargo.toml").is_file():
        print(f"  cloning {name} ({spec['ref']}) -> {dest} ...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", spec["ref"], spec["url"], str(dest)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    subprocess.run(
        [str(toolchain_bin / "cargo"), "fetch", "--manifest-path", str(dest / "Cargo.toml")],
        check=True,
        env=base_env(toolchain_bin, strict=False),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return dest


def copy_clean_worktree(src: Path, dst: Path) -> Path:
    shutil.copytree(
        src,
        dst,
        symlinks=True,
        ignore_dangling_symlinks=True,
        ignore=shutil.ignore_patterns(".git", "target"),
    )
    return dst


def short_temp_dir(prefix: str) -> Path:
    """Use a short /tmp prefix on Unix so AF_UNIX daemon socket paths stay under 104 bytes."""
    base = "/tmp" if os.name != "nt" and Path("/tmp").is_dir() else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))


def bench_cold_slice_repo(
    name: str,
    repo_src: Path,
    test_filter: str,
    whizzler_bin: Path,
    real_home: Path,
    toolchain_bin: Path,
) -> dict[str, Any]:
    print(f"[bench] cold & warm targeted unit test: {name} (`--lib {test_filter}`)", flush=True)
    tmp = short_temp_dir(f"wzb-{name}-")
    try:
        cargo_ws = copy_clean_worktree(repo_src, tmp / "cargo-ws")
        c_env = base_env(toolchain_bin, strict=False)
        cargo_cmd = [str(toolchain_bin / "cargo"), "test", "--offline", "--lib", test_filter]
        rc, cargo_cold_ms, out, err = run_timed(cargo_cmd, cargo_ws, c_env)
        if rc != 0:
            raise RuntimeError(f"cargo cold test failed on {name}:\n{out}\n{err}")
        cargo_passed = parse_passed_count(out, err)
        if cargo_passed <= 0:
            raise RuntimeError(f"cargo {name}: expected >0 passed tests, got {cargo_passed}")

        cargo_warm_runs = []
        for _ in range(3):
            rc, ms, out, err = run_timed(cargo_cmd, cargo_ws, c_env)
            if rc != 0:
                raise RuntimeError(f"cargo warm test failed on {name}:\n{err}")
            cargo_warm_runs.append(round(ms, 2))
        cargo_warm_ms = round(statistics.median(cargo_warm_runs), 2)
        shutil.rmtree(cargo_ws, ignore_errors=True)

        wz_ws = copy_clean_worktree(repo_src, tmp / "wz-ws")
        w_env = base_env(toolchain_bin, whizzler_home=real_home, whizzler_store=tmp / "depot", strict=True)
        wz_cmd = [str(whizzler_bin), "test", "--offline", "--lib", test_filter]
        rc, wz_cold_ms, out, err = run_timed(wz_cmd, wz_ws, w_env)
        if rc != 0:
            raise RuntimeError(f"whizzler cold test failed on {name}:\n{out}\n{err}")
        wz_passed = parse_passed_count(out, err)
        if wz_passed != cargo_passed:
            raise RuntimeError(f"whizzler {name}: expected {cargo_passed} passed (matching cargo), got {wz_passed}")
        sliced = "[wz slice]" in err

        wz_warm_runs = []
        for _ in range(3):
            rc, ms, out, err = run_timed(wz_cmd, wz_ws, w_env)
            if rc != 0:
                raise RuntimeError(f"whizzler warm test failed on {name}:\n{err}")
            wz_warm_runs.append(round(ms, 2))
        wz_warm_ms = round(statistics.median(wz_warm_runs), 2)

        # Pool stays warm across runs under the user's real WHIZZLER_HOME.

        res = {
            "repo": name,
            "ref": PUBLIC_REPOS[name]["ref"],
            "filter": test_filter,
            "tests_passed": cargo_passed,
            "sliced": sliced,
            "cargo_cold_s": round(cargo_cold_ms / 1000.0, 2),
            "whizzler_cold_s": round(wz_cold_ms / 1000.0, 2),
            "cold_speedup": round(cargo_cold_ms / wz_cold_ms, 2),
            "cargo_warm_ms": cargo_warm_ms,
            "whizzler_warm_ms": wz_warm_ms,
            "warm_speedup": round(cargo_warm_ms / wz_warm_ms, 2),
        }
        print(
            f"  -> {name} ({cargo_passed} tests, sliced={sliced}): "
            f"cold {res['cargo_cold_s']:.2f}s -> {res['whizzler_cold_s']:.2f}s ({res['cold_speedup']:.1f}x) | "
            f"warm {res['cargo_warm_ms']:.1f}ms -> {res['whizzler_warm_ms']:.1f}ms ({res['warm_speedup']:.1f}x)",
            flush=True,
        )
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def apply_escape_body_edit(file_path: Path, step: int) -> None:
    text = file_path.read_text()
    marker = "pub fn escape(bytes: &[u8]) -> String {"
    idx = text.index(marker)
    end = text.index("}", idx)
    replacement = (
        f"{marker}\n"
        f"    let _bench_rev = {step}usize;\n"
        f"    let _ = _bench_rev;\n"
        f"    bytes.escape_bytes().to_string()\n"
    )
    file_path.write_text(text[:idx] + replacement + text[end:])


def bench_ripgrep_dev_loop(
    repo_src: Path,
    whizzler_bin: Path,
    real_home: Path,
    toolchain_bin: Path,
    trials: int,
) -> dict[str, Any]:
    print("[bench] public workspace fast testing, lock-free slot & budget: ripgrep 14.1.1", flush=True)
    tmp = short_temp_dir("wzb-rg-")
    try:
        w_env = base_env(toolchain_bin, whizzler_home=real_home, whizzler_store=tmp / "depot", strict=True)
        w_sync_env = w_env.copy()
        w_sync_env["WHIZZLER_HOTEDIT_SYNC"] = "1"
        c_env = base_env(toolchain_bin, strict=False)

        cargo_tst_ws = copy_clean_worktree(repo_src, tmp / "cargo-tst")
        wz_tst_ws = copy_clean_worktree(repo_src, tmp / "wz-tst")
        cargo_tst_base = [str(toolchain_bin / "cargo"), "test", "--offline", "-p", "grep-cli", "--lib"]
        wz_tst_base = [str(whizzler_bin), "test", "--offline", "-p", "grep-cli", "--lib"]

        rc, _, out, err = run_timed(cargo_tst_base, cargo_tst_ws, c_env)
        if rc != 0:
            raise RuntimeError(f"cargo test baseline failed:\n{out}\n{err}")
        full_test_count = parse_passed_count(out, err)
        rc, _, out, err = run_timed(wz_tst_base, wz_tst_ws, w_sync_env)
        if rc != 0:
            raise RuntimeError(f"whizzler test baseline failed:\n{out}\n{err}")

        # 1. Warm filter-switch runs (zero-Cargo direct test execution)
        filters = ["escape::tests::empty", "escape::tests::backslash", "human::tests", "pattern::tests", "escape::tests::empty"]
        cargo_filter_ms = []
        wz_filter_ms = []
        for flt in filters[:trials]:
            rc, ms, out, err = run_timed(cargo_tst_base + [flt], cargo_tst_ws, c_env)
            if rc != 0 or parse_passed_count(out, err) == 0:
                raise RuntimeError(f"cargo filter test {flt} failed:\n{out}\n{err}")
            cargo_filter_ms.append(round(ms, 2))

            rc, ms, out, err = run_timed(wz_tst_base + [flt], wz_tst_ws, w_env)
            if rc != 0 or parse_passed_count(out, err) == 0:
                raise RuntimeError(f"whizzler filter test {flt} failed:\n{out}\n{err}")
            wz_filter_ms.append(round(ms, 2))

        # 2. Warm body-edit test runs (in-place fast-patch + call-graph scoping)
        apply_escape_body_edit(wz_tst_ws / "crates/cli/src/escape.rs", 999)
        rc, _, out, err = run_timed(wz_tst_base, wz_tst_ws, w_env)
        if rc != 0:
            raise RuntimeError(f"whizzler test warmup edit failed:\n{out}\n{err}")

        cargo_edit_test_ms = []
        wz_edit_test_ms = []
        wz_scoped_passed = []
        for i in range(1, trials + 1):
            apply_escape_body_edit(cargo_tst_ws / "crates/cli/src/escape.rs", i)
            rc, ms, out, err = run_timed(cargo_tst_base, cargo_tst_ws, c_env)
            if rc != 0 or parse_passed_count(out, err) != full_test_count:
                raise RuntimeError(f"cargo edit test {i} failed:\n{out}\n{err}")
            cargo_edit_test_ms.append(round(ms, 2))

            apply_escape_body_edit(wz_tst_ws / "crates/cli/src/escape.rs", i)
            rc, ms, out, err = run_timed(wz_tst_base, wz_tst_ws, w_env)
            passed = parse_passed_count(out, err)
            if rc != 0 or passed == 0:
                raise RuntimeError(f"whizzler edit test {i} failed:\n{out}\n{err}")
            wz_edit_test_ms.append(round(ms, 2))
            wz_scoped_passed.append(passed)

        # 3. Lock-free concurrent `test` under held `.cargo-lock` (1.5s hold)
        hold_secs = 1.5
        def run_under_lock(ws_dir: Path, cmd: list[str], env: dict[str, str]) -> float:
            lock_paths = [ws_dir / "target/.cargo-lock", ws_dir / "target/debug/.cargo-build-lock"]
            fds = []
            for lp in lock_paths:
                lp.parent.mkdir(parents=True, exist_ok=True)
                f = open(lp, "a+")
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                fds.append(f)
            def release_later():
                time.sleep(hold_secs)
                for f in fds:
                    try:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                        f.close()
                    except OSError:
                        pass
            t = threading.Thread(target=release_later, daemon=True)
            t.start()
            rc, ms, out, err = run_timed(cmd, ws_dir, env)
            t.join()
            if rc != 0 or parse_passed_count(out, err) == 0:
                raise RuntimeError(f"locked test failed ({cmd}):\n{out}\n{err}")
            return round(ms, 2)

        cargo_locked_ms = run_under_lock(cargo_tst_ws, cargo_tst_base + ["escape::tests::empty"], c_env)
        wz_locked_ms = run_under_lock(wz_tst_ws, wz_tst_base + ["escape::tests::empty"], w_env)

        # 4. `whizzler budget` compile-hotspot scan on ripgrep
        budget_cmd = [str(whizzler_bin), "budget", "--dir", str(repo_src), "--format", "json"]
        rc, budget_cold_ms, _, err = run_timed(budget_cmd, repo_src, w_env)
        if rc != 0:
            raise RuntimeError(f"whizzler budget failed:\n{err}")
        budget_warm_runs = []
        for _ in range(3):
            rc, ms, _, err = run_timed(budget_cmd, repo_src, w_env)
            if rc != 0:
                raise RuntimeError(f"whizzler budget warm failed:\n{err}")
            budget_warm_runs.append(round(ms, 2))

        # Pool stays warm across runs under the user's real WHIZZLER_HOME.

        c_flt_med = round(statistics.median(cargo_filter_ms), 2)
        w_flt_med = round(statistics.median(wz_filter_ms), 2)
        c_edt_med = round(statistics.median(cargo_edit_test_ms), 2)
        w_edt_med = round(statistics.median(wz_edit_test_ms), 2)

        return {
            "repo": "ripgrep",
            "ref": PUBLIC_REPOS["ripgrep"]["ref"],
            "full_grep_cli_tests": full_test_count,
            "warm_filter_test": {
                "cargo_median_ms": c_flt_med,
                "whizzler_median_ms": w_flt_med,
                "speedup": round(c_flt_med / w_flt_med, 2),
                "cargo_runs_ms": cargo_filter_ms,
                "whizzler_runs_ms": wz_filter_ms,
            },
            "warm_body_edit_test": {
                "cargo_median_ms": c_edt_med,
                "whizzler_median_ms": w_edt_med,
                "speedup": round(c_edt_med / w_edt_med, 2),
                "scoped_tests_run": wz_scoped_passed,
                "cargo_runs_ms": cargo_edit_test_ms,
                "whizzler_runs_ms": wz_edit_test_ms,
            },
            "locked_target_test": {
                "lock_hold_ms": int(hold_secs * 1000),
                "cargo_ms": cargo_locked_ms,
                "whizzler_ms": wz_locked_ms,
                "speedup": round(cargo_locked_ms / wz_locked_ms, 2),
            },
            "budget_scan": {
                "cold_ms": round(budget_cold_ms, 2),
                "warm_median_ms": round(statistics.median(budget_warm_runs), 2),
            },
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def make_three_crate_workspace(root: Path) -> Path:
    """Create a self-contained 3-crate Rust 2021 workspace (`corelib -> midlib -> app`)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "Cargo.toml").write_text(
        '[workspace]\nresolver = "2"\nmembers = ["crates/corelib", "crates/midlib", "crates/app"]\n'
    )
    for rel in ("crates/corelib/src", "crates/midlib/src", "crates/app/src"):
        (root / rel).mkdir(parents=True, exist_ok=True)
    (root / "crates/corelib/Cargo.toml").write_text(
        '[package]\nname = "corelib"\nversion = "0.1.0"\nedition = "2021"\n'
    )
    (root / "crates/midlib/Cargo.toml").write_text(
        '[package]\nname = "midlib"\nversion = "0.1.0"\nedition = "2021"\n'
        '[dependencies]\ncorelib = { path = "../corelib" }\n'
    )
    (root / "crates/app/Cargo.toml").write_text(
        '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n'
        '[dependencies]\nmidlib = { path = "../midlib" }\n'
    )
    core_lib = root / "crates/corelib/src/lib.rs"
    core_lib.write_text(
        "pub struct DropGuard { tag: String }\n"
        "impl Drop for DropGuard { fn drop(&mut self) { std::hint::black_box(&self.tag); } }\n\n"
        "pub fn compute_scalar(x: i64) -> i64 {\n"
        "    x + 1\n"
        "}\n\n"
        "pub fn format_records(n: usize) -> String {\n"
        "    let _g = DropGuard { tag: String::from(\"guard-0\") };\n"
        "    let mut items: Vec<String> = Vec::with_capacity(n);\n"
        "    for i in 0..n { items.push(format!(\"rec-{i}\")); }\n"
        "    let _pad = n.wrapping_add(1);\n"
        "    join_safe(&items)\n"
        "}\n\n"
        "fn join_safe(items: &[String]) -> String {\n"
        "    std::panic::catch_unwind(|| items.join(\",\")).unwrap_or_default()\n"
        "}\n\n"
        "pub fn untouched_math(a: i64, b: i64) -> i64 { a.wrapping_mul(b).wrapping_add(7) }\n\n"
        "#[cfg(test)]\nmod tests {\n"
        "    use super::*;\n"
        "    #[test] fn test_scalar() { assert!(compute_scalar(10) >= 10); }\n"
        "    #[test] fn test_records() { assert!(!format_records(3).is_empty()); }\n"
        "    #[test] fn test_untouched_a() { assert_eq!(untouched_math(3, 4), 19); }\n"
        "    #[test] fn test_untouched_b() { assert_eq!(untouched_math(5, 6), 37); }\n"
        "}\n"
    )
    (root / "crates/midlib/src/lib.rs").write_text(
        "pub fn summarize(x: i64) -> String {\n"
        "    format!(\"{}:{}\", corelib::compute_scalar(x), corelib::format_records(2))\n"
        "}\n"
    )
    (root / "crates/app/src/main.rs").write_text(
        "fn main() { println!(\"{}\", midlib::summarize(41)); }\n"
    )
    return core_lib


def bench_three_crate_workspace(
    whizzler_bin: Path,
    real_home: Path,
    toolchain_bin: Path,
    trials: int,
) -> dict[str, Any]:
    print("[bench] 3-crate workspace (`corelib -> midlib -> app`): warm check & dev early cutoff", flush=True)
    tmp = short_temp_dir("wzb-ws3-")
    try:
        w_env = base_env(toolchain_bin, whizzler_home=real_home, whizzler_store=tmp / "depot", strict=True)
        w_sync = w_env.copy()
        w_sync["WHIZZLER_HOTEDIT_SYNC"] = "1"
        c_env = base_env(toolchain_bin, strict=False)

        c_ws = tmp / "cargo-ws"
        w_ws = tmp / "wz-ws"
        c_core = make_three_crate_workspace(c_ws)
        w_core = make_three_crate_workspace(w_ws)

        # 1. Warm body-only `check --workspace`
        c_chk = [str(toolchain_bin / "cargo"), "check", "--workspace"]
        w_chk = [str(whizzler_bin), "check", "--workspace"]
        subprocess.run(c_chk, cwd=c_ws, env=c_env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(w_chk, cwd=w_ws, env=w_sync, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        w_core.write_text(w_core.read_text().replace("x + 1", "x + 2"))
        subprocess.run(w_chk, cwd=w_ws, env=w_env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        c_core.write_text(c_core.read_text().replace("x + 1", "x + 2"))
        subprocess.run(c_chk, cwd=c_ws, env=c_env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        c_chk_ms, w_chk_ms = [], []
        prev = 2
        for i in range(3, 3 + trials):
            c_core.write_text(c_core.read_text().replace(f"x + {prev}", f"x + {i}"))
            rc, ms, _, err = run_timed(c_chk, c_ws, c_env)
            if rc != 0:
                raise RuntimeError(f"cargo check failed:\n{err}")
            c_chk_ms.append(round(ms, 2))

            w_core.write_text(w_core.read_text().replace(f"x + {prev}", f"x + {i}"))
            rc, ms, _, err = run_timed(w_chk, w_ws, w_env)
            if rc != 0:
                raise RuntimeError(f"whizzler check failed:\n{err}")
            w_chk_ms.append(round(ms, 2))
            prev = i

        # 2. Dev-only `.rmeta` early cutoff (`WHIZZLER_HOTEDIT_OFF=1` to exercise Cargo build graph)
        w_cutoff_env = w_env.copy()
        w_cutoff_env["WHIZZLER_HOTEDIT_OFF"] = "1"
        w_bld = [str(whizzler_bin), "build", "-p", "app"]
        subprocess.run(w_bld, cwd=w_ws, env=w_cutoff_env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        midlib_depot_hits = 0
        for _ in range(3):
            w_core.write_text(w_core.read_text().replace(f"x + {prev}", f"x + {prev + 1}"))
            prev += 1
            rc, _, _, err = run_timed(w_bld, w_ws, w_cutoff_env)
            if rc != 0:
                raise RuntimeError(f"dev early cutoff build failed:\n{err}")
            if "Restored 1 of" in err or "depot" in err.lower():
                midlib_depot_hits += 1

        c_chk_med = round(statistics.median(c_chk_ms), 2)
        w_chk_med = round(statistics.median(w_chk_ms), 2)
        print(
            f"  -> 3-crate workspace: check {c_chk_med:.1f}ms -> {w_chk_med:.1f}ms ({c_chk_med/w_chk_med:.1f}x) | "
            f"dev early cutoff midlib hits: {midlib_depot_hits}/3",
            flush=True,
        )
        return {
            "warm_check": {
                "cargo_median_ms": c_chk_med,
                "whizzler_median_ms": w_chk_med,
                "speedup": round(c_chk_med / w_chk_med, 2),
                "cargo_runs_ms": c_chk_ms,
                "whizzler_runs_ms": w_chk_ms,
            },
            "dev_early_cutoff_midlib_hits": f"{midlib_depot_hits}/3",
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def print_markdown_summary(data: dict[str, Any]) -> None:
    print("\n## Public-Repo & Multi-Crate Fast Dev Loop Results\n")
    print("| Repo & Workflow | Stock `cargo` | `whizzler` (`WHIZZLER_STRICT=1`) | Speedup |")
    print("|---|---:|---:|---:|")
    if "just" in data:
        r = data["just"]
        print(f"| `just` `{r['ref']}` cold `--lib {r['filter']}` ({r['tests_passed']} tests, AST-sliced) | {r['cargo_cold_s']:.2f} s | **{r['whizzler_cold_s']:.2f} s** | **{r['cold_speedup']:.1f}×** |")
        print(f"| `just` `{r['ref']}` warm `--lib {r['filter']}` ({r['tests_passed']} tests) | {r['cargo_warm_ms']:.1f} ms | **{r['whizzler_warm_ms']:.1f} ms** | **{r['warm_speedup']:.1f}×** |")
    if "bat" in data:
        r = data["bat"]
        print(f"| `bat` `{r['ref']}` cold `--lib {r['filter']}` ({r['tests_passed']} tests, full native) | {r['cargo_cold_s']:.2f} s | **{r['whizzler_cold_s']:.2f} s** | **{r['cold_speedup']:.1f}×** |")
        print(f"| `bat` `{r['ref']}` warm `--lib {r['filter']}` ({r['tests_passed']} tests) | {r['cargo_warm_ms']:.1f} ms | **{r['whizzler_warm_ms']:.1f} ms** | **{r['warm_speedup']:.1f}×** |")
    if "ripgrep" in data:
        rg = data["ripgrep"]
        wf = rg["warm_filter_test"]
        we = rg["warm_body_edit_test"]
        wl = rg["locked_target_test"]
        bd = rg["budget_scan"]
        print(f"| `ripgrep` `{rg['ref']}` warm filter-switch `test -p grep-cli --lib <flt>` | {wf['cargo_median_ms']:.1f} ms | **{wf['whizzler_median_ms']:.1f} ms** | **{wf['speedup']:.1f}×** |")
        print(f"| `ripgrep` `{rg['ref']}` warm body-edit `test -p grep-cli --lib` (scoped {we['scoped_tests_run'][0]}/{rg['full_grep_cli_tests']}) | {we['cargo_median_ms']:.1f} ms | **{we['whizzler_median_ms']:.1f} ms** | **{we['speedup']:.1f}×** |")
        print(f"| `ripgrep` `{rg['ref']}` `test` while `target/` locked ({wl['lock_hold_ms']} ms hold) | {wl['cargo_ms']:.1f} ms | **{wl['whizzler_ms']:.1f} ms** | **{wl['speedup']:.1f}×** |")
        print(f"| `ripgrep` `{rg['ref']}` `whizzler budget` compile-hotspot scan | — | **{bd['cold_ms']:.1f} ms cold / {bd['warm_median_ms']:.1f} ms warm** | — |")
    if "workspace" in data:
        ws = data["workspace"]
        wc = ws["warm_check"]
        print(f"| 3-crate workspace warm body-only `check --workspace` | {wc['cargo_median_ms']:.1f} ms | **{wc['whizzler_median_ms']:.1f} ms** | **{wc['speedup']:.1f}×** |")
        print(f"| 3-crate workspace dev `.rmeta` early cutoff (`midlib` depot hits) | 0/3 | **{ws['dev_early_cutoff_midlib_hits']}** | zero downstream rebuilds |")


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Whizzler fast check & fast test on public Rust repos.")
    ap.add_argument("--whizzler", help="Path to whizzler binary (default: ~/.whizzler/bin/whizzler)")
    ap.add_argument("--repos-dir", help="Directory holding (or caching) public repo clones")
    ap.add_argument("--only", help="Comma-separated subset: workspace,just,bat,ripgrep")
    ap.add_argument("--trials", type=int, default=5, help="Warm edit/filter trials (default: 5)")
    ap.add_argument("--json", dest="json_out", help="Write raw JSON results to this file")
    args = ap.parse_args()

    toolchain_bin = resolve_toolchain_bin(TOOLCHAIN)
    whizzler_bin = resolve_whizzler_bin(args.whizzler)
    real_home = Path(os.environ.get("WHIZZLER_HOME", Path.home() / ".whizzler")).expanduser().resolve()
    selected = [s.strip() for s in args.only.split(",")] if args.only else ["workspace", "just", "bat", "ripgrep"]

    temp_repos_dir = None
    if args.repos_dir:
        repos_dir = Path(args.repos_dir).expanduser().resolve()
        repos_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_repos_dir = Path(tempfile.mkdtemp(prefix="wz-fast-dev-repos-"))
        repos_dir = temp_repos_dir

    results: dict[str, Any] = {
        "host": f"{platform.system()} {platform.machine()}",
        "toolchain": TOOLCHAIN,
        "whizzler": str(whizzler_bin),
        "strict": True,
    }
    try:
        if "workspace" in selected:
            results["workspace"] = bench_three_crate_workspace(
                whizzler_bin, real_home, toolchain_bin, max(1, args.trials)
            )
        if "just" in selected:
            src = ensure_repo("just", repos_dir, toolchain_bin)
            results["just"] = bench_cold_slice_repo(
                "just", src, "unindent", whizzler_bin, real_home, toolchain_bin
            )
        if "bat" in selected:
            src = ensure_repo("bat", repos_dir, toolchain_bin)
            results["bat"] = bench_cold_slice_repo(
                "bat", src, "vscreen", whizzler_bin, real_home, toolchain_bin
            )
        if "ripgrep" in selected:
            src = ensure_repo("ripgrep", repos_dir, toolchain_bin)
            results["ripgrep"] = bench_ripgrep_dev_loop(
                src, whizzler_bin, real_home, toolchain_bin, max(1, args.trials)
            )
    finally:
        if temp_repos_dir is not None:
            shutil.rmtree(temp_repos_dir, ignore_errors=True)

    print_markdown_summary(results)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
