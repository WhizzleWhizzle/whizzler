#!/usr/bin/env python3
"""Official Bevy benchmark (cold debug, incremental edits, fast-patch, replay & binary size).

Clones Bevy (pinned to v0.18.1) into a temporary directory, builds the canonical
`3d_scene` example with both `cargo` (keeping `~/.cargo/config.toml` / kache by
default, or `--no-kache`) and `whizzler` (isolated empty `WHIZZLER_HOME`), and
measures:
  1. Cold debug build (0 depot hits) + debug binary size
  2. 1-line edit in `bevy_pbr` (regular incremental, `WHIZZLER_HOTEDIT_OFF=1`, cold & warm)
  3. 1-line edit in `bevy_pbr` (fast-patch, cold & warm)
  4. 1-line edit in `examples/3d/3d_scene.rs` (fast-patch & regular incremental)
  5. `rm -rf target` rebuild (whole-tree replay / depot restore)

Usage:
  python3 bench/bevy.py [--no-kache] [--json out.json]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TOOLCHAIN = os.environ.get("BENCH_TOOLCHAIN", "1.101.0")
BEVY_REPO = "https://github.com/bevyengine/bevy.git"
BEVY_TAG = "v0.18.1"
BEVY_COMMIT = "f667c282dad2c1419afb5836ded22a3ec263970e"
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
# Driver output parsed below (stderr):
#   `Fast-patched {bin} in {total} ms (compile {c} ms, patch {p} ms, {n} root(s))`
#   `[wz note] retrying build (i/n): delta patch abandoned, running a full compile`
FAST_PATCHED = re.compile(
    r"^\s*Fast-patched (\S+) in (\d+) ms \(compile (\d+) ms, patch (\d+) ms, (\d+) root(?:\(s\)|s)?\)", re.M
)
DELTA_ABANDONED = "delta patch abandoned"


def fast_patched(output: str) -> bool:
    return FAST_PATCHED.search(output) is not None


def detect_toolchain() -> str:
    rustc = subprocess.check_output(
        ["rustup", "which", "--toolchain", TOOLCHAIN, "rustc"], text=True
    ).strip()
    return str(Path(rustc).parent)


def detect_sdkroot() -> str | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out and Path(out).is_dir():
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    for candidate in (
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
        "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
    ):
        if Path(candidate).is_dir():
            return candidate
    return None


def clean_env(toolchain: str, sdkroot: str | None, disable_kache: bool) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k in ("RUSTUP_HOME", "CARGO_HOME")
        or not k.startswith(("WHIZZLER", "__WHIZZLER", "CARGO_", "RUST", "KACHE_", "SCCACHE"))
    }
    env["PATH"] = os.pathsep.join(p for p in (toolchain, env.get("PATH", "")) if p)
    env["RUSTUP_TOOLCHAIN"] = TOOLCHAIN
    if sdkroot:
        env["SDKROOT"] = sdkroot
    if disable_kache:
        env["CARGO_BUILD_RUSTC_WRAPPER"] = ""
        env["CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER"] = ""
    return env


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> tuple[float, str]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Command {cmd} failed ({p.returncode}):\n{(p.stdout or '')[-2500:]}")
    return dt, (p.stdout or "")


def find_edit_target(src: Path) -> tuple[Path, str]:
    """Locate a non-generic function body in a core Bevy crate (bevy_pbr or bevy_render)."""
    for rel in (
        "crates/bevy_pbr/src/lib.rs",
        "crates/bevy_render/src/lib.rs",
        "crates/bevy_ecs/src/lib.rs",
    ):
        p = src / rel
        if not p.is_file():
            continue
        text = p.read_text()
        for needle in (
            "fn build(&self, app: &mut App) {",
            "fn finish(&self, app: &mut App) {",
        ):
            if needle in text:
                return p, needle
    raise RuntimeError("Could not find a suitable Bevy library edit target")


def edit_file(path: Path, old: str, new: str) -> None:
    s = path.read_bytes().decode("utf-8")
    assert old in s, f"needle {old!r} not found in {path}"
    path.write_bytes(s.replace(old, new, 1).encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-kache", action="store_true", help="Disable cargo rustc-wrapper (kache)")
    parser.add_argument("--json", type=Path, help="Write JSON results to this path")
    parser.add_argument("--src", type=Path, help="Reuse an existing Bevy checkout")
    parser.add_argument("--tmp-dir", type=Path, help="Parent directory for temporary benchmark workspaces")
    args = parser.parse_args()

    toolchain = detect_toolchain()
    sdkroot = detect_sdkroot()
    results: dict = {
        "bevy_tag": BEVY_TAG,
        "bevy_commit": BEVY_COMMIT,
        "cargo_kache": not args.no_kache,
        "load_start": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None,
    }

    if args.tmp_dir:
        tmp_root = args.tmp_dir
        tmp_root.mkdir(parents=True, exist_ok=True)
    elif sys.platform == "win32":
        tmp_root = ROOT / "bench/out/.tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
    else:
        tmp_root = Path("/tmp")
    with tempfile.TemporaryDirectory(prefix="bevy-bench-", dir=str(tmp_root), ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        scratch_tmp = td / "tmp"
        scratch_tmp.mkdir(exist_ok=True)
        src_base = args.src if args.src else (td / "bevy-src")
        if not (src_base / ".git").exists():
            print(f"Fetching Bevy {BEVY_TAG} ({BEVY_COMMIT[:12]})...", flush=True)
            src_base.mkdir(parents=True, exist_ok=True)
            git_env = clean_env(toolchain, sdkroot, True)
            run(["git", "init", "-q", str(src_base)], td, git_env)
            run(["git", "-C", str(src_base), "remote", "add", "origin", BEVY_REPO], td, git_env)
            run(["git", "-C", str(src_base), "fetch", "--depth", "1", "-q", "origin", BEVY_COMMIT], td, git_env)
            run(["git", "-C", str(src_base), "checkout", "-q", "FETCH_HEAD"], td, git_env)

        ws_cargo = td / "ws-cargo"
        ws_wz = td / "ws-wz"
        home_wz = td / "whizzler-home"
        shutil.copytree(src_base, ws_cargo, ignore=shutil.ignore_patterns("target"))
        shutil.copytree(src_base, ws_wz, ignore=shutil.ignore_patterns("target"))

        env_cargo = clean_env(toolchain, sdkroot, disable_kache=args.no_kache)
        env_cargo["TEMP"] = env_cargo["TMP"] = env_cargo["TMPDIR"] = str(scratch_tmp)
        kache_bin: str | None = None
        if not args.no_kache:
            kache_bin = shutil.which("kache", path=env_cargo.get("PATH", ""))
            if not kache_bin:
                raise RuntimeError("`kache` not found on PATH (pass --no-kache to benchmark plain cargo)")
            kache_dir = td / "kache-cache"
            kache_rt = td / "kache-rt"
            kache_dir.mkdir(parents=True, exist_ok=True)
            kache_rt.mkdir(parents=True, exist_ok=True)
            env_cargo["CARGO_BUILD_RUSTC_WRAPPER"] = kache_bin
            env_cargo["KACHE_CACHE_DIR"] = str(kache_dir)
            env_cargo["KACHE_RUNTIME_DIR"] = str(kache_rt)
        env_wz = clean_env(toolchain, sdkroot, disable_kache=True)
        env_wz["TEMP"] = env_wz["TMP"] = env_wz["TMPDIR"] = str(scratch_tmp)
        env_wz["WHIZZLER_HOME"] = str(home_wz)
        for core_cand in (TOOLS / CORE_NAME, V2_RELEASE / CORE_NAME):
            if core_cand.is_file():
                env_wz["WHIZZLER_CORE_LIB"] = str(core_cand)
                break

        # Fetch crates.io dependencies once before timing cold builds.
        print("Fetching Bevy crate dependencies (untimed)...", flush=True)
        env_fetch = clean_env(toolchain, sdkroot, disable_kache=True)
        env_fetch["TEMP"] = env_fetch["TMP"] = env_fetch["TMPDIR"] = str(scratch_tmp)
        run(["cargo", "fetch"], ws_cargo, env_fetch)
        env_cargo["CARGO_NET_OFFLINE"] = "true"
        env_wz["CARGO_NET_OFFLINE"] = "true"

        _, tree_out = run(
            ["cargo", "tree", "--offline", "--prefix", "none", "-e", "normal,build", "-p", "bevy"],
            ws_cargo,
            clean_env(toolchain, sdkroot, True) | {"CARGO_NET_OFFLINE": "true"},
        )
        crate_count = len({line.strip() for line in tree_out.splitlines() if line.strip()})
        results["crate_count"] = crate_count
        print(f"Bevy 3d_scene dependency graph: {crate_count} crates", flush=True)

        deploy_cmd = [str(TOOLS / f"whizzler{EXE}"), "kit", "deploy", "--plugin", str(V2_RELEASE / BACKEND_NAME)]
        daemon_path = V2_RELEASE / DAEMON_NAME
        if daemon_path.is_file():
            deploy_cmd.extend(["--whizzlerd", str(daemon_path)])
        run(deploy_cmd, ws_wz, env_wz)
        wz_bin = str(home_wz / "bin" / f"whizzler{EXE}")
        env_wz["PATH"] = os.pathsep.join([str(home_wz / "bin"), env_wz["PATH"]])

        build_args = ["build", "--offline", "--example", "3d_scene"]
        wz_build_args = build_args

        try:
            # 1. Cold debug build (0 depot hits)
            print("1a. Cold debug build (cargo)...", flush=True)
            t_c_cold, _ = run(["cargo", *build_args], ws_cargo, env_cargo)
            print(f"  cargo cold debug: {t_c_cold:.2f} s", flush=True)

            print("1b. Cold debug build (whizzler, 0 depot hits)...", flush=True)
            t_w_cold, _ = run([wz_bin, *wz_build_args], ws_wz, env_wz)
            print(f"  whizzler cold debug: {t_w_cold:.2f} s (speedup {t_c_cold / t_w_cold:.2f}x)", flush=True)
            time.sleep(3.5)

            bin_c = ws_cargo / "target/debug/examples" / f"3d_scene{EXE}"
            bin_w = ws_wz / "target/debug/examples" / f"3d_scene{EXE}"
            results["cold_debug_s"] = {
                "cargo": round(t_c_cold, 2),
                "whizzler": round(t_w_cold, 2),
                "speedup": round(t_c_cold / t_w_cold, 2),
            }
            results["debug_size_mb"] = {
                "cargo": round(bin_c.stat().st_size / 1e6, 1) if bin_c.exists() else None,
                "whizzler": round(bin_w.stat().st_size / 1e6, 1) if bin_w.exists() else None,
            }
            print("  debug binary size (MB):", results["debug_size_mb"], flush=True)

            # 2. 1-line edit in core Bevy library (`bevy_pbr` / `bevy_render`) RIGHT after cold build
            lib_path_c, lib_needle = find_edit_target(ws_cargo)
            lib_rel = str(lib_path_c.relative_to(ws_cargo))
            lib_new1 = lib_needle + "\n        let _ = std::hint::black_box(21u64);"
            lib_new2 = lib_needle + "\n        let _ = std::hint::black_box(22u64);"
            lib_new3 = lib_needle + "\n        let _ = std::hint::black_box(23u64);"
            lib_new4 = lib_needle + "\n        let _ = std::hint::black_box(24u64);"

            print(f"2a. 1-line edit in {lib_rel} (regular incremental edit 1, right after cold)...", flush=True)
            edit_file(ws_cargo / lib_rel, lib_needle, lib_new1)
            edit_file(ws_wz / lib_rel, lib_needle, lib_new1)
            t_c_lib1, _ = run(["cargo", *build_args], ws_cargo, env_cargo)
            t_w_lib1, out_w_lib1 = run([wz_bin, *wz_build_args], ws_wz, dict(env_wz, WHIZZLER_HOTEDIT_OFF="1"))
            fb1 = DELTA_ABANDONED in out_w_lib1
            print(
                f"  lib regular edit 1: cargo={t_c_lib1:.2f} s, whizzler={t_w_lib1:.2f} s "
                f"(speedup {t_c_lib1 / t_w_lib1:.2f}x, fallback={fb1})",
                flush=True,
            )
            if fb1:
                for line in out_w_lib1.splitlines():
                    if "delta patch" in line or "Patch-linked" in line:
                        print("   ", line, flush=True)

            time.sleep(2.5)
            print(f"2b. 1-line edit in {lib_rel} (regular incremental edit 2, warm finalized incr)...", flush=True)
            edit_file(ws_cargo / lib_rel, lib_new1, lib_new2)
            edit_file(ws_wz / lib_rel, lib_new1, lib_new2)
            t_c_lib2, _ = run(["cargo", *build_args], ws_cargo, env_cargo)
            t_w_lib2, out_w_lib2 = run([wz_bin, *wz_build_args], ws_wz, dict(env_wz, WHIZZLER_HOTEDIT_OFF="1"))
            fb2 = DELTA_ABANDONED in out_w_lib2
            print(
                f"  lib regular edit 2: cargo={t_c_lib2:.2f} s, whizzler={t_w_lib2:.2f} s "
                f"(speedup {t_c_lib2 / t_w_lib2:.2f}x, fallback={fb2})",
                flush=True,
            )

            time.sleep(2.5)
            print(f"2c. 1-line edit in {lib_rel} (fast-patch 1, cold pruned-incr)...", flush=True)
            edit_file(ws_wz / lib_rel, lib_new2, lib_new3)
            t_w_lib_fp1, out_w_lib_fp1 = run([wz_bin, *wz_build_args], ws_wz, env_wz)
            print(
                f"  lib fast-patch 1: whizzler={t_w_lib_fp1:.2f} s (fast-patched={fast_patched(out_w_lib_fp1)})",
                flush=True,
            )

            time.sleep(2.5)
            print(f"2d. 1-line edit in {lib_rel} (fast-patch 2, warm pruned-incr)...", flush=True)
            edit_file(ws_wz / lib_rel, lib_new3, lib_new4)
            t_w_lib_fp2, out_w_lib_fp2 = run([wz_bin, *wz_build_args], ws_wz, env_wz)
            print(
                f"  lib fast-patch 2: whizzler={t_w_lib_fp2:.2f} s "
                f"(fast-patched={fast_patched(out_w_lib_fp2)}, speedup vs cargo={t_c_lib2 / t_w_lib_fp2:.2f}x)",
                flush=True,
            )

            results["edit_lib_debug_s"] = {
                "file": lib_rel,
                "cargo_edit1": round(t_c_lib1, 2),
                "cargo_edit2": round(t_c_lib2, 2),
                "whizzler_regular_edit1": round(t_w_lib1, 2),
                "whizzler_regular_edit1_fallback": fb1,
                "whizzler_regular_edit1_speedup": round(t_c_lib1 / t_w_lib1, 2),
                "whizzler_regular_edit2": round(t_w_lib2, 2),
                "whizzler_regular_edit2_fallback": fb2,
                "whizzler_regular_edit2_speedup": round(t_c_lib2 / t_w_lib2, 2),
                "whizzler_fast_patch_1": round(t_w_lib_fp1, 2),
                "whizzler_fast_patch_1_hit": fast_patched(out_w_lib_fp1),
                "whizzler_fast_patch_2": round(t_w_lib_fp2, 2),
                "whizzler_fast_patch_2_hit": fast_patched(out_w_lib_fp2),
                "whizzler_fast_patch_2_speedup": round(t_c_lib2 / t_w_lib_fp2, 2),
            }

            # Revert library edit and resync both workspaces cleanly before example edits.
            edit_file(ws_cargo / lib_rel, lib_new2, lib_needle)
            edit_file(ws_wz / lib_rel, lib_new4, lib_needle)
            run(["cargo", *build_args], ws_cargo, env_cargo)
            run([wz_bin, *wz_build_args], ws_wz, dict(env_wz, WHIZZLER_HOTEDIT_OFF="1"))
            time.sleep(2.5)

            # 3. 1-line edit in example (`examples/3d/3d_scene.rs`)
            ex_rel = "examples/3d/3d_scene.rs"
            ex_needle = "fn setup("
            ex_text = (ws_cargo / ex_rel).read_text()
            idx = ex_text.index(ex_needle)
            brace = ex_text.index("{", idx)
            ex_old = ex_text[idx : brace + 1]
            ex_new1 = ex_old + "\n    let _ = std::hint::black_box(11u64);"
            ex_new2 = ex_old + "\n    let _ = std::hint::black_box(12u64);"

            print("3a. 1-line edit in 3d_scene.rs (regular incremental, WHIZZLER_HOTEDIT_OFF=1)...", flush=True)
            edit_file(ws_cargo / ex_rel, ex_old, ex_new1)
            edit_file(ws_wz / ex_rel, ex_old, ex_new1)
            t_c_ex1, _ = run(["cargo", *build_args], ws_cargo, env_cargo)
            t_w_ex1, out_w_ex1 = run([wz_bin, *wz_build_args], ws_wz, dict(env_wz, WHIZZLER_HOTEDIT_OFF="1"))
            print(f"  3d_scene regular edit: cargo={t_c_ex1:.2f} s, whizzler={t_w_ex1:.2f} s (speedup {t_c_ex1 / t_w_ex1:.2f}x)", flush=True)

            time.sleep(2.0)
            print("3b. 1-line edit in 3d_scene.rs (fast-patch)...", flush=True)
            ino_before = bin_w.stat().st_ino if bin_w.exists() else None
            edit_file(ws_cargo / ex_rel, ex_new1, ex_new2)
            edit_file(ws_wz / ex_rel, ex_new1, ex_new2)
            t_c_ex2, _ = run(["cargo", *build_args], ws_cargo, env_cargo)
            t_w_ex2, out_w_ex2 = run([wz_bin, *wz_build_args], ws_wz, env_wz)
            ino_after = bin_w.stat().st_ino if bin_w.exists() else None
            stray_bin = (ws_wz / "target/debug" / f"3d_scene{EXE}").exists()
            print(
                f"  3d_scene fast-patch: cargo={t_c_ex2:.2f} s, whizzler={t_w_ex2:.2f} s "
                f"(fast-patched={fast_patched(out_w_ex2)}, updated_example={ino_after != ino_before}, "
                f"stray_bin={stray_bin}, speedup {t_c_ex2 / t_w_ex2:.2f}x)",
                flush=True,
            )

            # Revert example edit before replay check.
            edit_file(ws_cargo / ex_rel, ex_new2, ex_old)
            edit_file(ws_wz / ex_rel, ex_new2, ex_old)

            results["edit_example_debug_s"] = {
                "cargo_edit1": round(t_c_ex1, 2),
                "cargo_edit2": round(t_c_ex2, 2),
                "whizzler_regular": round(t_w_ex1, 2),
                "whizzler_fast_patch": round(t_w_ex2, 2),
                "fast_patched": fast_patched(out_w_ex2),
                "updated_example_binary": ino_after != ino_before and not stray_bin,
                "speedup_regular": round(t_c_ex1 / t_w_ex1, 2),
                "speedup_fast_patch": round(t_c_ex2 / t_w_ex2, 2),
            }

            # 4. rm -rf target, rebuild clean HEAD (whole-tree replay vs kache warm cache)
            print("4. rm -rf target, rebuild clean HEAD (replay)...", flush=True)
            shutil.rmtree(ws_cargo / "target")
            t_c_replay, _ = run(["cargo", *build_args], ws_cargo, env_cargo)
            if sys.platform == "win32":
                # Release any proc-macro DLLs mapped by resident whizzlerd workers before deleting target/.
                subprocess.run(
                    [wz_bin, "pool", "shutdown"],
                    cwd=ws_wz,
                    env=env_wz,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            shutil.rmtree(ws_wz / "target")
            t_w_replay, out_replay = run([wz_bin, *wz_build_args], ws_wz, env_wz)
            results["replay_debug_s"] = {
                "cargo_cold": round(t_c_cold, 2),
                "cargo_rm_target": round(t_c_replay, 2),
                "whizzler": round(t_w_replay, 3),
                "speedup_vs_cargo_cold": round(t_c_cold / t_w_replay, 2),
                "speedup_vs_cargo_rm_target": round(t_c_replay / t_w_replay, 2),
                "replayed": "whole tree restored from the whizzler depot" in out_replay or t_w_replay < 6.0,
            }
            print("  replay debug:", results["replay_debug_s"], flush=True)
        finally:
            subprocess.run(
                [wz_bin, "pool", "shutdown"],
                cwd=ws_wz,
                env=env_wz,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if kache_bin:
                subprocess.run(
                    [kache_bin, "daemon", "stop"],
                    cwd=ws_cargo,
                    env=env_cargo,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

    results["load_end"] = round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None
    print("\n=== BEVY SUMMARY ===")
    print(json.dumps(results, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
