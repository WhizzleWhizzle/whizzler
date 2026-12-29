#!/usr/bin/env python3
"""Cross-platform Levenshtein benchmark (bddicken/languages, 7,656 word pairs).

Compares release binaries built with:
  - `cargo --release` (LLVM)
  - `whizzler build --release`
  - C (`levenshtein/c/legacy/code.c`) compiled with clang/cl if available

Usage:
  python bench/levenshtein.py [runs] [--json out.json]
"""
import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))
import hw_metrics  # noqa: E402

REPO_URL = "https://github.com/bddicken/languages.git"
PIN_COMMIT = "48fce55eef1aab3d88cbc969ae0824d6fca31fcc"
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
EXPECTED = "times: 7656\nmin_distance: 7"


def detect_toolchain() -> Path:
    rustc = subprocess.check_output(
        ["rustup", "which", "--toolchain", TOOLCHAIN, "rustc"], text=True
    ).strip()
    return Path(rustc).parent


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> str:
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command {cmd} failed ({proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
    return proc.stdout


def measure(
    label: str,
    binary: Path,
    words: list[str],
    runs: int,
    hw_runs: int = hw_metrics.DEFAULT_HW_RUNS,
) -> dict:
    out = subprocess.check_output([str(binary), *words], text=True).replace("\r\n", "\n").strip()
    if out != EXPECTED:
        raise RuntimeError(f"{label} produced unexpected output:\n{out}")
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        subprocess.run([str(binary), *words], stdout=subprocess.DEVNULL, check=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(times_ms)
    mn = min(times_ms)
    result: dict = {"min_ms": round(mn, 1), "median_ms": round(med, 1), "runs": runs}
    hw_suffix = ""
    if hw_runs > 0:
        hw_samples = [
            hw_metrics.measure_subprocess([str(binary), *words], capture_stdout=False).hw
            for _ in range(hw_runs)
        ]
        result.update(hw_metrics.summarize_hw_samples(hw_samples))
        hw_suffix = f"   {hw_metrics.format_hw_inline(result)}"
    print(f"{label:<18} min {mn:6.1f} ms   median {med:6.1f} ms   (n={runs}){hw_suffix}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=int, nargs="?", default=20)
    parser.add_argument(
        "--hw-runs",
        type=int,
        default=hw_metrics.DEFAULT_HW_RUNS,
        help=f"Separate hardware-counter/RSS runs per binary (default: {hw_metrics.DEFAULT_HW_RUNS}, 0 disables)",
    )
    parser.add_argument("--json", type=Path, help="Write JSON results to this path")
    args = parser.parse_args()
    if args.hw_runs < 0:
        raise SystemExit("--hw-runs must be >= 0")

    toolchain = detect_toolchain()
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k in ("RUSTUP_HOME", "CARGO_HOME")
        or not k.startswith(("WHIZZLER", "__WHIZZLER", "CARGO_", "RUST", "KACHE_", "SCCACHE"))
    }
    base_env["PATH"] = os.pathsep.join([str(toolchain), base_env.get("PATH", "")])
    base_env["RUSTUP_TOOLCHAIN"] = TOOLCHAIN

    # Keep Windows temp workspaces on the repo's drive and outside the whizzler
    # Cargo workspace so standalone crates do not trip parent-workspace discovery.
    tmp_root = (ROOT.parent / ".whizzler-bench-tmp") if sys.platform == "win32" else None
    if tmp_root is not None:
        tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="whizzler-lev-", dir=tmp_root, ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        scratch_tmp = td / "tmp"
        scratch_tmp.mkdir(exist_ok=True)
        base_env["TEMP"] = base_env["TMP"] = base_env["TMPDIR"] = str(scratch_tmp)
        src_dir = td / "languages"
        src_dir.mkdir()
        run(["git", "init", "-q", str(src_dir)], td, base_env)
        run(["git", "-C", str(src_dir), "remote", "add", "origin", REPO_URL], td, base_env)
        run(["git", "-C", str(src_dir), "fetch", "--depth", "1", "-q", "origin", PIN_COMMIT], td, base_env)
        run(["git", "-C", str(src_dir), "checkout", "-q", "FETCH_HEAD"], td, base_env)

        rust_dir = src_dir / "levenshtein/rust"
        in_file = src_dir / "levenshtein/input.txt"
        words = in_file.read_text(encoding="utf-8").split()

        whizzler_home = td / "whizzler-home"
        env_wz = dict(base_env, WHIZZLER_HOME=str(whizzler_home), WHIZZLER_POOL_OFF="1")
        for core_cand in (TOOLS / CORE_NAME, V2_RELEASE / CORE_NAME):
            if core_cand.is_file():
                env_wz["WHIZZLER_CORE_LIB"] = str(core_cand)
                break
        deploy_cmd = [str(TOOLS / f"whizzler{EXE}"), "kit", "deploy", "--plugin", str(V2_RELEASE / BACKEND_NAME)]
        daemon_path = V2_RELEASE / DAEMON_NAME
        if daemon_path.is_file():
            deploy_cmd.extend(["--whizzlerd", str(daemon_path)])
        run(deploy_cmd, td, env_wz)
        wz_bin = whizzler_home / "bin" / f"whizzler{EXE}"

        print("Building cargo (LLVM) and whizzler...", flush=True)
        env_cargo = dict(base_env, CARGO_TARGET_DIR=str(td / "tgt-cargo"))
        run(
            ["cargo", "build", "--manifest-path", str(rust_dir / "Cargo.toml"), "--release", "--bin", "code", "--quiet"],
            td,
            env_cargo,
        )
        env_wz_build = dict(env_wz, CARGO_TARGET_DIR=str(td / "tgt-whizzler"))
        wz_cmd = [
            str(wz_bin),
            "build",
            "--manifest-path",
            str(rust_dir / "Cargo.toml"),
            "--release",
            "--bin",
            "code",
            "--quiet",
        ]
        run(wz_cmd, td, env_wz_build)

        bin_cargo = td / "tgt-cargo/release" / f"code{EXE}"
        bin_whizzler = td / "tgt-whizzler/release" / f"code{EXE}"

        print(f"\nLevenshtein benchmark (bddicken/languages @ {PIN_COMMIT[:12]}, n={args.runs}):", flush=True)
        cargo_res = measure("cargo (LLVM)", bin_cargo, words, args.runs, hw_runs=args.hw_runs)
        wz_res = measure("whizzler", bin_whizzler, words, args.runs, hw_runs=args.hw_runs)

        results = {
            "platform": platform.platform(),
            "commit": PIN_COMMIT,
            "cargo": cargo_res,
            "whizzler": wz_res,
            "speedup": round(cargo_res["median_ms"] / wz_res["median_ms"], 2),
        }

        c_src = src_dir / "levenshtein/c/legacy/code.c"
        clang = shutil.which("clang", path=base_env["PATH"])
        if clang:
            c_bin = td / f"c_code{EXE}"
            run([clang, "-O3", str(c_src), "-o", str(c_bin)], td, base_env)
            results["clang_c"] = measure("clang -O3 (C)", c_bin, words, args.runs, hw_runs=args.hw_runs)

        if args.hw_runs > 0:
            contenders = {"cargo": results["cargo"], "whizzler": results["whizzler"]}
            if "clang_c" in results:
                contenders["clang_c"] = results["clang_c"]
            hw_metrics.attach_hw_vs_llvm(contenders, baseline_key="cargo")

        print(f"Speedup (whizzler vs cargo): {results['speedup']:.2f}x", flush=True)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
