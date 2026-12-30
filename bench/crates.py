#!/usr/bin/env python3
"""Cross-platform crate build, size, replay, and runtime benchmark suite.

Benchmarks the README flagship projects (`ripgrep`, `just`, `bat`, `serde_json`)
offline after `cargo fetch` using the pinned `1.101.0` toolchain with
isolated empty `WHIZZLER_HOME` depots per project.

Usage:
  python bench/crates.py [--projects ripgrep just bat serde_json] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TOOLCHAIN = os.environ.get("BENCH_TOOLCHAIN", "1.101.0")
ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "target/release"
V2_RELEASE = ROOT / "v2/crates/wz-mir/target/release"
EXE = ".exe" if sys.platform == "win32" else ""
CORE_NAME = (
    "whizzler_core.dll"
    if sys.platform == "win32"
    else f"libwhizzler_core.{'dylib' if sys.platform == 'darwin' else 'so'}"
)
BACKEND_NAME = (
    "rustc_codegen_whizzler_v2.dll"
    if sys.platform == "win32"
    else f"librustc_codegen_whizzler_v2.{'dylib' if sys.platform == 'darwin' else 'so'}"
)
DAEMON_NAME = f"whizzlerd-v2{EXE}"

PROJECTS = {
    "ripgrep": {
        "repo": "https://github.com/BurntSushi/ripgrep.git",
        "refs": ["16.0.0", "15.1.0", "14.1.1"],
        "bin": "rg",
        "cargo_args": ["--bin", "rg"],
        "version_cmd": ["--version"],
    },
    "just": {
        "repo": "https://github.com/casey/just.git",
        "refs": ["1.59.0", "1.46.0", "1.40.0"],
        "bin": "just",
        "cargo_args": ["--bin", "just"],
        "version_cmd": ["--version"],
    },
    "bat": {
        "repo": "https://github.com/sharkdp/bat.git",
        "refs": ["v0.27.0", "v0.26.0", "v0.25.0"],
        "bin": "bat",
        "cargo_args": ["--bin", "bat"],
        "version_cmd": ["--version"],
    },
    "helix": {
        "repo": "https://github.com/helix-editor/helix.git",
        "refs": ["25.07.1", "25.07"],
        "bin": "hx",
        "cargo_args": ["--bin", "hx"],
        "version_cmd": ["--version"],
        "extra_env": {"HELIX_DISABLE_AUTO_GRAMMAR_BUILD": "1"},
    },
    "nushell": {
        "repo": "https://github.com/nushell/nushell.git",
        "refs": ["0.117.0"],
        "bin": "nu",
        "cargo_args": ["--bin", "nu"],
        "version_cmd": ["--version"],
    },
    "serde_json": {
        "repo": "https://github.com/serde-rs/json-benchmark.git",
        "refs": ["HEAD"],
        "bin": "json-benchmark",
        "cargo_args": [
            "--bin",
            "json-benchmark",
            "--no-default-features",
            "--features",
            "performance,lib-serde,all-files",
        ],
        "version_cmd": None,
    },
}


def detect_toolchain() -> tuple[Path, Path]:
    rustc = Path(
        subprocess.check_output(
            ["rustup", "which", "--toolchain", TOOLCHAIN, "rustc"], text=True
        ).strip()
    )
    sysroot = Path(
        subprocess.check_output(
            [str(rustc), "--print", "sysroot"], text=True
        ).strip()
    )
    return rustc.parent, sysroot


def _detect_working_macos_sdk() -> str | None:
    if sys.platform != "darwin" or os.environ.get("SDKROOT"):
        return None
    candidates = [
        Path("/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"),
        Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk"),
        Path("/Library/Developer/CommandLineTools/SDKs/MacOSX15.5.sdk"),
    ]
    with tempfile.TemporaryDirectory(prefix="wz-sdk-probe-") as td:
        src = Path(td) / "probe.c"
        out = Path(td) / "probe"
        src.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        if subprocess.run(["cc", str(src), "-o", str(out)], capture_output=True).returncode == 0:
            return None
        for sdk in candidates:
            if not sdk.is_dir():
                continue
            env = dict(os.environ, SDKROOT=str(sdk))
            if subprocess.run(["cc", str(src), "-o", str(out)], env=env, capture_output=True).returncode == 0:
                return str(sdk)
    return None


def base_env(toolchain: Path) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in ("RUSTUP_HOME", "CARGO_HOME")
        or not k.upper().startswith(("WHIZZLER", "__WHIZZLER", "CARGO_", "RUST", "KACHE_", "SCCACHE"))
    }
    env["PATH"] = os.pathsep.join(p for p in (str(toolchain), env.get("PATH", "")) if p)
    env["RUSTUP_TOOLCHAIN"] = TOOLCHAIN
    env["CARGO_BUILD_RUSTC_WRAPPER"] = ""
    env["CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER"] = ""
    fallback_sdk = _detect_working_macos_sdk()
    if fallback_sdk:
        env["SDKROOT"] = fallback_sdk
    return env


# The depot's whole-tree restore status line (a Cargo-style "Finished" row).
TREE_RESTORED = re.compile(r"whole tree restored from the whizzler depot, (\d+) artifact")


def tree_restored(output: str) -> bool:
    return TREE_RESTORED.search(output) is not None


def llvm_fallbacks(output: str) -> list[str]:
    return [ln.strip() for ln in output.splitlines() if "LLVM fallback" in ln]


def run(cmd: list[str], cwd: Path, env: dict[str, str], check: bool = True) -> tuple[float, str, int]:
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    dt = time.perf_counter() - t0
    if check and p.returncode != 0:
        out = p.stdout or ""
        err_lines = [
            ln for ln in out.splitlines()
            if "error" in ln.lower() or "panic" in ln.lower() or "whizzler:" in ln.lower() or ln.startswith("[wz ")
        ]
        summary = "\n".join(err_lines[:25]) + "\n--- tail ---\n" + out[-1500:]
        raise RuntimeError(f"Command {cmd} failed ({p.returncode}):\n{summary}")
    return dt, (p.stdout or ""), p.returncode


def clone_project(name: str, spec: dict, dest: Path, env: dict[str, str]) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    run(["git", "init", "-q", str(dest)], dest.parent, env)
    run(["git", "-C", str(dest), "remote", "add", "origin", spec["repo"]], dest.parent, env)
    for ref in spec["refs"]:
        _, _, rc = run(
            ["git", "-C", str(dest), "fetch", "--depth", "1", "-q", "origin", ref],
            dest.parent,
            env,
            check=False,
        )
        if rc == 0:
            run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"], dest.parent, env)
            return ref
    raise RuntimeError(f"Could not fetch any ref for {name}: {spec['refs']}")


def count_crates(ws: Path, env: dict[str, str]) -> int:
    _, out, rc = run(
        ["cargo", "tree", "--offline", "--prefix", "none", "-e", "normal,build"],
        ws,
        env,
        check=False,
    )
    if rc != 0:
        return 0
    return len({line.strip() for line in out.splitlines() if line.strip()})


def bench_ripgrep_runtime(
    bin_cargo: Path,
    bin_wz: Path,
    std_src: Path,
    env: dict[str, str],
    hw_runs: int = 3,
) -> list[dict]:
    if not std_src.is_dir():
        return []
    _bench_dir = Path(__file__).resolve().parent
    if str(_bench_dir) not in sys.path:
        sys.path.insert(0, str(_bench_dir))
    import hw_metrics

    workloads = [
        ("Multi-file regex (`-n` over Rust std tree)", ["-n", r"fn \w+<T", str(std_src)]),
        ("Literal (`PhantomData`, Rust std tree)", ["PhantomData", str(std_src)]),
        ("Class regex (`[A-Z][a-z]+Error\\b`)", [r"[A-Z][a-z]+Error\b", str(std_src)]),
        ("`--files` (Rust std tree)", ["--files", str(std_src)]),
        ("Unicode `\\w` regex (`\\w+_mut\\(`)", [r"\w+_mut\(", str(std_src)]),
        ("Literal `-i` (`phantomdata`)", ["-i", "phantomdata", str(std_src)]),
        ("No match (pure scan)", ["ZZZ_NEVER_MATCHES_WHIZZLER_BENCH_XYZ", str(std_src)]),
        ("Alternation (`unsafe|unwrap|expect|panic!`)", [r"unsafe|unwrap|expect|panic!", str(std_src)]),
    ]
    rows = []
    runs = 10
    for label, rg_args in workloads:
        out_c = subprocess.run([str(bin_cargo), *rg_args], capture_output=True)
        out_w = subprocess.run([str(bin_wz), *rg_args], capture_output=True)
        if out_c.returncode != out_w.returncode or sorted(out_c.stdout.splitlines()) != sorted(out_w.stdout.splitlines()):
            raise RuntimeError(f"ripgrep output mismatch on {label}")
        t_c, t_w = [], []
        for i in range(runs + 1):
            order = [("c", bin_cargo, t_c), ("w", bin_wz, t_w)]
            if i % 2:
                order.reverse()
            for _, b, bucket in order:
                t0 = time.perf_counter()
                subprocess.run([str(b), *rg_args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if i > 0:
                    bucket.append((time.perf_counter() - t0) * 1000.0)
        mc, mw = statistics.median(t_c), statistics.median(t_w)
        delta_pct = (mc - mw) / mc * 100.0
        row: dict = {
            "workload": label,
            "cargo_ms": round(mc, 1),
            "whizzler_ms": round(mw, 1),
            "faster_pct": round(delta_pct, 1),
        }
        hw_suffix = ""
        if hw_runs > 0:
            hw_c, hw_w = [], []
            for i in range(hw_runs):
                order_hw = [("c", bin_cargo, hw_c), ("w", bin_wz, hw_w)]
                if i % 2:
                    order_hw.reverse()
                for _, b, bucket in order_hw:
                    res = hw_metrics.measure_subprocess(
                        [str(b), *rg_args], env=env, capture_stdout=False, check=False
                    )
                    if res.returncode != out_c.returncode:
                        raise RuntimeError(f"ripgrep hw run exited {res.returncode} on {label}")
                    bucket.append(res.hw)
            sum_c = hw_metrics.summarize_hw_samples(hw_c)
            sum_w = hw_metrics.summarize_hw_samples(hw_w)
            hw_pair = {"cargo": sum_c, "whizzler": sum_w}
            hw_metrics.attach_hw_vs_llvm(hw_pair, baseline_key="cargo")
            row["cargo_hw"] = sum_c
            row["whizzler_hw"] = sum_w
            hw_suffix = f" | wz {hw_metrics.format_hw_inline(sum_w)}"
        print(f"  rg {label}: cargo={mc:.1f} ms, whizzler={mw:.1f} ms ({delta_pct:+.1f}%){hw_suffix}", flush=True)
        rows.append(row)
    return rows


def bench_serde_json_hw(
    bin_cargo: Path, bin_wz: Path, src_dir: Path, trials: int = 64, hw_runs: int = 3
) -> dict | None:
    if hw_runs <= 0 or not (src_dir / "data").is_dir():
        return None
    _bench_dir = Path(__file__).resolve().parent
    if str(_bench_dir) not in sys.path:
        sys.path.insert(0, str(_bench_dir))
    import hw_metrics

    hw_samples: dict[str, list] = {"cargo": [], "whizzler": []}
    for i in range(hw_runs):
        order = [("cargo", bin_cargo), ("whizzler", bin_wz)]
        if i % 2:
            order.reverse()
        for tool_name, binary in order:
            res = hw_metrics.measure_subprocess(
                [str(binary), "-n", str(trials)], cwd=src_dir, capture_stdout=False
            )
            hw_samples[tool_name].append(res.hw)
    summary = {k: hw_metrics.summarize_hw_samples(v) for k, v in hw_samples.items()}
    hw_metrics.attach_hw_vs_llvm(summary, baseline_key="cargo")
    print(
        f"  serde_json suite hw: cargo {hw_metrics.format_hw_inline(summary['cargo'])} | "
        f"whizzler {hw_metrics.format_hw_inline(summary['whizzler'])}",
        flush=True,
    )
    return summary


def bench_serde_json_runtime(bin_cargo: Path, bin_wz: Path, src_dir: Path) -> list[dict]:
    data_dir = src_dir / "data"
    if not data_dir.is_dir():
        return []
    pat = re.compile(
        r"data/([a-zA-Z0-9_]+\.json)\s+(\d+)\s*MB/s\s+(\d+)\s*MB/s\s+(\d+)\s*MB/s\s+(\d+)\s*MB/s"
    )
    rounds = 5
    trials = 64
    collected: dict[str, dict[str, list[int]]] = {}

    for r in range(rounds):
        order = [("cargo", bin_cargo), ("whizzler", bin_wz)]
        if r % 2:
            order.reverse()
        for tool_name, binary in order:
            p = subprocess.run(
                [str(binary), "-n", str(trials)],
                cwd=src_dir,
                capture_output=True,
                text=True,
                check=True,
            )
            for m in pat.finditer(p.stdout):
                ds = m.group(1)
                vals = [int(m.group(i)) for i in (2, 3, 4, 5)]
                labels = ("DOM parse", "DOM stringify", "Struct parse", "Struct stringify")
                for lbl, val in zip(labels, vals):
                    key = f"{ds} · {lbl}"
                    collected.setdefault(key, {"cargo": [], "whizzler": []})[tool_name].append(val)

    rows = []
    for key, vals in collected.items():
        if not vals["cargo"] or not vals["whizzler"]:
            continue
        mc = int(round(statistics.median(vals["cargo"])))
        mw = int(round(statistics.median(vals["whizzler"])))
        pct = (mw - mc) / mc * 100.0 if mc else 0.0
        print(f"  serde_json {key}: cargo={mc} MB/s, whizzler={mw} MB/s ({pct:+.1f}%)", flush=True)
        rows.append({
            "workload": key,
            "cargo_mb_s": mc,
            "whizzler_mb_s": mw,
            "delta_pct": round(pct, 1),
        })
    rows.sort(key=lambda r: r["delta_pct"], reverse=True)
    return rows


def patch_serde_json_windows(src: Path, env: dict[str, str]) -> None:
    """Replace Unix-only jemallocator with the default system allocator on Windows."""
    cargo_toml = src / "Cargo.toml"
    main_rs = src / "src/main.rs"
    cargo_toml.write_text(
        cargo_toml.read_text(encoding="utf-8").replace('jemallocator = "0.5"\n', ""),
        encoding="utf-8",
    )
    main_rs.write_text(
        main_rs.read_text(encoding="utf-8").replace(
            "#[global_allocator]\nstatic ALLOC: jemallocator::Jemalloc = jemallocator::Jemalloc;\n",
            "",
        ),
        encoding="utf-8",
    )
    run(["git", "-C", str(src), "add", "Cargo.toml", "src/main.rs"], src, env)
    run(
        [
            "git",
            "-C",
            str(src),
            "-c",
            "user.name=bench",
            "-c",
            "user.email=bench@local",
            "commit",
            "-q",
            "-m",
            "Use system allocator on Windows",
        ],
        src,
        env,
    )


def stop_daemon(wz_bin: str, cwd: Path, env: dict[str, str]) -> None:
    subprocess.run(
        [wz_bin, "pool", "shutdown"],
        cwd=cwd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def stop_kache(kache_bin: str | None, cwd: Path, env: dict[str, str]) -> None:
    if not kache_bin:
        return
    subprocess.run(
        [kache_bin, "daemon", "stop"],
        cwd=cwd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def bench_project(
    name: str,
    spec: dict,
    toolchain: Path,
    sysroot: Path,
    use_kache: bool = False,
    hw_runs: int = 3,
    profile: str = "both",
) -> dict:
    print(f"\n=== {name} (profile={profile}) ===", flush=True)
    do_release = profile in ("both", "release")
    do_debug = profile in ("both", "debug")
    env_base = base_env(toolchain)
    kache_bin = shutil.which("kache", path=env_base.get("PATH", "")) if use_kache else None
    if use_kache and not kache_bin:
        print("  warning: --kache requested but `kache` not found on PATH", flush=True)
    # Keep Windows temp workspaces on RUNNER_TEMP (CI) or the repo's drive (local)
    # and outside the whizzler Cargo workspace so single-package repos like `bat`
    # don't trip Cargo's parent-workspace discovery.
    if sys.platform == "win32":
        runner_tmp = os.environ.get("RUNNER_TEMP")
        tmp_root = (Path(runner_tmp) / "wz-crates-bench") if runner_tmp else (ROOT.parent / ".whizzler-bench-tmp")
    else:
        tmp_root = None
    if tmp_root is not None:
        tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"wz-bench-{name}-", dir=tmp_root, ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        scratch_tmp = td / "tmp"
        scratch_tmp.mkdir(exist_ok=True)
        env_base["TEMP"] = env_base["TMP"] = env_base["TMPDIR"] = str(scratch_tmp)
        src_base = td / "src"
        ref = clone_project(name, spec, src_base, env_base)
        print(f"  cloned {name} @ {ref}", flush=True)
        if name == "serde_json" and sys.platform == "win32":
            patch_serde_json_windows(src_base, env_base)

        home_wz = td / "whizzler-home"
        extra_env = spec.get("extra_env", {})
        env_cargo = dict(env_base, **extra_env)
        env_wz = dict(env_base, WHIZZLER_HOME=str(home_wz), WHIZZLER_REPLAY_SYNC="1", **extra_env)
        for core_cand in (TOOLS / CORE_NAME, V2_RELEASE / CORE_NAME):
            if core_cand.is_file():
                env_wz["WHIZZLER_CORE_LIB"] = str(core_cand)
                break

        # Fetch deps untimed on src_base so all workspaces share an identical Cargo.lock.
        fetch_cmd = ["cargo", "fetch", "--locked"] if (src_base / "Cargo.lock").is_file() else ["cargo", "fetch"]
        run(fetch_cmd, src_base, env_cargo)
        ws_cargo = td / "ws-cargo"
        ws_wz = td / "ws-wz"
        shutil.copytree(src_base, ws_cargo, symlinks=True, ignore=shutil.ignore_patterns("target"))
        shutil.copytree(src_base, ws_wz, symlinks=True, ignore=shutil.ignore_patterns("target"))
        ws_kache = td / "ws-kache"
        if kache_bin:
            shutil.copytree(src_base, ws_kache, symlinks=True, ignore=shutil.ignore_patterns("target"))
        env_cargo["CARGO_NET_OFFLINE"] = "true"
        env_wz["CARGO_NET_OFFLINE"] = "true"

        crates = count_crates(ws_cargo, env_cargo)
        print(f"  crates: {crates}", flush=True)

        deploy_cmd = [str(TOOLS / f"whizzler{EXE}"), "kit", "deploy", "--plugin", str(V2_RELEASE / BACKEND_NAME)]
        daemon_path = V2_RELEASE / DAEMON_NAME
        if daemon_path.is_file():
            deploy_cmd.extend(["--whizzlerd", str(daemon_path)])
        run(deploy_cmd, ws_wz, env_wz)
        wz_bin = str(home_wz / "bin" / f"whizzler{EXE}")
        env_wz["PATH"] = os.pathsep.join([str(home_wz / "bin"), env_wz["PATH"]])

        wz_extra: list[str] = []
        rel_args = ["build", "--offline", "--release", *spec["cargo_args"]]
        dbg_args = ["build", "--offline", *spec["cargo_args"]]

        t_c_rel: float | None = None
        t_w_rel: float | None = None
        t_w_replay: float | None = None
        out_replay = ""
        rel_fallbacks: list[str] = []
        rel_size_c: float | None = None
        rel_size_w: float | None = None
        runtimes = None
        runtime_hw = None
        t_k_rel = None
        t_k_replay = None
        t_k_dbg = None

        if do_release:
            try:
                # 1. Cold release build
                t_c_rel, _, _ = run(["cargo", *rel_args], ws_cargo, env_cargo)
                print(f"  cargo cold release:    {t_c_rel:.2f} s", flush=True)

                if kache_bin:
                    kache_rel_cache = td / "kache-rel-cache"
                    kache_rel_rt = td / "kache-rel-rt"
                    kache_rel_cache.mkdir()
                    kache_rel_rt.mkdir()
                    env_k_rel = dict(
                        env_cargo,
                        CARGO_BUILD_RUSTC_WRAPPER=kache_bin,
                        KACHE_CACHE_DIR=str(kache_rel_cache),
                        KACHE_RUNTIME_DIR=str(kache_rel_rt),
                    )
                    try:
                        t_k_rel, _, _ = run(["cargo", *rel_args], ws_kache, env_k_rel)
                        print(f"  kache cold release:    {t_k_rel:.2f} s", flush=True)
                        shutil.rmtree(ws_kache / "target")
                        t_k_replay, _, _ = run(["cargo", *rel_args], ws_kache, env_k_rel)
                        print(f"  kache warm replay:     {t_k_replay:.2f} s", flush=True)
                        shutil.rmtree(ws_kache / "target")
                    finally:
                        stop_kache(kache_bin, ws_kache, env_k_rel)

                t_w_rel, out_w_rel, _ = run([wz_bin, *rel_args, *wz_extra], ws_wz, env_wz)
                rel_fallbacks = llvm_fallbacks(out_w_rel)
                print(
                    f"  whizzler cold release: {t_w_rel:.2f} s ({t_c_rel / t_w_rel:.2f}x, "
                    f"llvm_fallbacks={len(rel_fallbacks)})",
                    flush=True,
                )
                for fb in rel_fallbacks[:10]:
                    print(f"    {fb}", flush=True)

                bin_c_rel = ws_cargo / "target/release" / f"{spec['bin']}{EXE}"
                bin_w_rel = ws_wz / "target/release" / f"{spec['bin']}{EXE}"
                rel_size_c = round(bin_c_rel.stat().st_size / 1e6, 2) if bin_c_rel.exists() else None
                rel_size_w = round(bin_w_rel.stat().st_size / 1e6, 2) if bin_w_rel.exists() else None
                print(f"  release size (MB): cargo={rel_size_c}, whizzler={rel_size_w}", flush=True)

                if spec["version_cmd"] and bin_w_rel.exists():
                    _, vout, _ = run([str(bin_w_rel), *spec["version_cmd"]], ws_wz, env_wz)
                    print(f"  whizzler binary check: {vout.splitlines()[0] if vout else 'ok'}", flush=True)

                # Runtime benchmarks before removing release binaries
                if name == "ripgrep" and bin_c_rel.exists() and bin_w_rel.exists():
                    std_src = sysroot / "lib/rustlib/src/rust/library"
                    runtimes = bench_ripgrep_runtime(bin_c_rel, bin_w_rel, std_src, env_base, hw_runs=hw_runs)
                elif name == "serde_json" and bin_c_rel.exists() and bin_w_rel.exists():
                    runtimes = bench_serde_json_runtime(bin_c_rel, bin_w_rel, ws_cargo)
                    runtime_hw = bench_serde_json_hw(bin_c_rel, bin_w_rel, ws_cargo, hw_runs=hw_runs)

                # 2. Clean-tree release replay (rm target)
                if sys.platform == "win32":
                    # Release any proc-macro DLLs mapped by resident whizzlerd workers before deleting target/.
                    stop_daemon(wz_bin, ws_wz, env_wz)
                shutil.rmtree(ws_wz / "target")
                t_w_replay, out_replay, _ = run([wz_bin, *rel_args, *wz_extra], ws_wz, env_wz)
                print(
                    f"  whizzler release replay: {t_w_replay:.2f} s "
                    f"(replayed={tree_restored(out_replay)}, {t_c_rel / t_w_replay:.1f}x vs cargo)",
                    flush=True,
                )
            finally:
                stop_daemon(wz_bin, ws_wz, env_wz)

        t_c_dbg: float | None = None
        t_w_dbg: float | None = None
        dbg_fallbacks: list[str] = []
        dbg_size_c: float | None = None
        dbg_size_w: float | None = None

        if do_debug:
            # 3. Cold debug build (fresh WHIZZLER_HOME / KACHE_CACHE_DIR so caches are empty)
            if (ws_cargo / "target").exists():
                shutil.rmtree(ws_cargo / "target")
            if (ws_wz / "target").exists():
                shutil.rmtree(ws_wz / "target")
            home_wz_dbg = td / "whizzler-home-dbg"
            env_wz_dbg = dict(env_base, WHIZZLER_HOME=str(home_wz_dbg), CARGO_NET_OFFLINE="true", **extra_env)
            if "WHIZZLER_CORE_LIB" in env_wz:
                env_wz_dbg["WHIZZLER_CORE_LIB"] = env_wz["WHIZZLER_CORE_LIB"]
            run(deploy_cmd, ws_wz, env_wz_dbg)
            wz_bin_dbg = str(home_wz_dbg / "bin" / f"whizzler{EXE}")
            env_wz_dbg["PATH"] = os.pathsep.join([str(home_wz_dbg / "bin"), env_wz_dbg["PATH"]])

            try:
                t_c_dbg, _, _ = run(["cargo", *dbg_args], ws_cargo, env_cargo)
                print(f"  cargo cold debug:      {t_c_dbg:.2f} s", flush=True)
                if kache_bin:
                    kache_dbg_cache = td / "kache-dbg-cache"
                    kache_dbg_rt = td / "kache-dbg-rt"
                    kache_dbg_cache.mkdir()
                    kache_dbg_rt.mkdir()
                    env_k_dbg = dict(
                        env_cargo,
                        CARGO_BUILD_RUSTC_WRAPPER=kache_bin,
                        KACHE_CACHE_DIR=str(kache_dbg_cache),
                        KACHE_RUNTIME_DIR=str(kache_dbg_rt),
                    )
                    try:
                        t_k_dbg, _, _ = run(["cargo", *dbg_args], ws_kache, env_k_dbg)
                        print(f"  kache cold debug:      {t_k_dbg:.2f} s", flush=True)
                    finally:
                        stop_kache(kache_bin, ws_kache, env_k_dbg)
                t_w_dbg, out_w_dbg, _ = run([wz_bin_dbg, *dbg_args, *wz_extra], ws_wz, env_wz_dbg)
                dbg_fallbacks = llvm_fallbacks(out_w_dbg)
                print(
                    f"  whizzler cold debug:   {t_w_dbg:.2f} s ({t_c_dbg / t_w_dbg:.2f}x, "
                    f"llvm_fallbacks={len(dbg_fallbacks)})",
                    flush=True,
                )
                for fb in dbg_fallbacks[:10]:
                    print(f"    {fb}", flush=True)
            finally:
                stop_daemon(wz_bin_dbg, ws_wz, env_wz_dbg)

            bin_c_dbg = ws_cargo / "target/debug" / f"{spec['bin']}{EXE}"
            bin_w_dbg = ws_wz / "target/debug" / f"{spec['bin']}{EXE}"
            dbg_size_c = round(bin_c_dbg.stat().st_size / 1e6, 2) if bin_c_dbg.exists() else None
            dbg_size_w = round(bin_w_dbg.stat().st_size / 1e6, 2) if bin_w_dbg.exists() else None
            print(f"  debug size (MB): cargo={dbg_size_c}, whizzler={dbg_size_w}", flush=True)
            if spec["version_cmd"] and bin_w_dbg.exists():
                _, vout, _ = run([str(bin_w_dbg), *spec["version_cmd"]], ws_wz, env_wz_dbg)
                print(f"  whizzler debug binary check: {vout.splitlines()[0] if vout else 'ok'}", flush=True)

        return {
            "name": name,
            "ref": ref,
            "crates": crates,
            "cold_release_s": (
                {
                    "cargo": round(t_c_rel, 2),
                    "kache": round(t_k_rel, 2) if t_k_rel is not None else None,
                    "whizzler": round(t_w_rel, 2),
                    "speedup": round(t_c_rel / t_w_rel, 2),
                    "speedup_vs_kache": round(t_k_rel / t_w_rel, 2) if t_k_rel is not None else None,
                }
                if t_c_rel is not None and t_w_rel is not None
                else None
            ),
            "release_replay_s": (
                {
                    "cargo": round(t_c_rel, 2),
                    "kache": round(t_k_replay, 2) if t_k_replay is not None else None,
                    "whizzler": round(t_w_replay, 2),
                    "speedup": round(t_c_rel / t_w_replay, 1),
                    "speedup_vs_kache": round(t_k_replay / t_w_replay, 1) if t_k_replay is not None else None,
                    "replayed": tree_restored(out_replay),
                }
                if t_c_rel is not None and t_w_replay is not None
                else None
            ),
            "cold_debug_s": (
                {
                    "cargo": round(t_c_dbg, 2),
                    "kache": round(t_k_dbg, 2) if t_k_dbg is not None else None,
                    "whizzler": round(t_w_dbg, 2),
                    "speedup": round(t_c_dbg / t_w_dbg, 2),
                    "speedup_vs_kache": round(t_k_dbg / t_w_dbg, 2) if t_k_dbg is not None else None,
                }
                if t_c_dbg is not None and t_w_dbg is not None
                else None
            ),
            "release_size_mb": {"cargo": rel_size_c, "whizzler": rel_size_w} if do_release else None,
            "debug_size_mb": {"cargo": dbg_size_c, "whizzler": dbg_size_w} if do_debug else None,
            "llvm_fallbacks": {"release": rel_fallbacks, "debug": dbg_fallbacks},
            "runtimes": runtimes,
            **({"runtime_hw": runtime_hw} if runtime_hw is not None else {}),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects", nargs="+", default=["ripgrep", "just", "bat", "helix", "nushell", "serde_json"])
    parser.add_argument("--profile", choices=["both", "release", "debug"], default="both", help="Build profile(s) to benchmark")
    parser.add_argument("--kache", action="store_true", help="Also benchmark Cargo + kache")
    parser.add_argument("--hw-runs", type=int, default=3, help="Separate paired hardware-counter/RSS runs (0 disables)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.hw_runs < 0:
        raise SystemExit("--hw-runs must be >= 0")

    toolchain, sysroot = detect_toolchain()
    summary = {
        "platform": platform.platform(),
        "toolchain": TOOLCHAIN,
        "profile": args.profile,
        "projects": {},
    }
    for name in args.projects:
        if name not in PROJECTS:
            raise SystemExit(f"Unknown project: {name}")
        try:
            summary["projects"][name] = bench_project(
                name,
                PROJECTS[name],
                toolchain,
                sysroot,
                use_kache=args.kache,
                hw_runs=args.hw_runs,
                profile=args.profile,
            )
        except Exception as exc:
            print(f"  ERROR benchmarking {name}: {exc}", flush=True)
            summary["projects"][name] = {"error": str(exc)}

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
