#!/usr/bin/env python3
"""
Comprehensive verification suite for metal-tscc upgrades:
  1. Self-contained isolated binary (embedded ts_shaders.metallib, no sibling .metallib)
  2. Single-file CLI flags: -I/-iquote/-isystem, -MF/-MT depfile, space escaping,
     -DTREE_SITTER_HIDE_SYMBOLS + -fvisibility=hidden (N_PEXT), non-arm64 rejection,
     missing tree_sitter/parser.h fail-closed, unwritable --cache-dir robustness.
  3. Resident Unix-domain socket daemon:
     - Token security (0600, 64 lowercase hex), socket perms (0600), MTLBinaryArchive cache
     - WZTS1 wire protocol: PING, bad auth/protocol/oversized ERR, COMPILE, SHUTDOWN
     - 8-thread concurrent micro-batching with per-file failure isolation
       (tree-sitter-rust, tree-sitter-json, tree-sitter-python, tree-sitter-toml,
        tree-sitter-c + non-tree-sitter scanner.c + missing parser.h)
     - Real ARM64 link + libtree-sitter execution parity vs clang -O0
     - Clean SHUTDOWN and SIGTERM cleanup of socket & token files.
"""

import glob
import os
import re
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(SCRIPT_DIR)
BUILD_BIN = os.path.join(TOOL_DIR, "build", "metal-tscc")
DRIVER_C = os.path.join(SCRIPT_DIR, "driver.c")

CARGO_REG = os.path.expanduser("~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f")
TS_RUNTIME_DIR = os.path.join(CARGO_REG, "tree-sitter-0.26.13")
TS_LIB_C = os.path.join(TS_RUNTIME_DIR, "src", "lib.c")
TS_INC_DIR = os.path.join(TS_RUNTIME_DIR, "include")
TS_SRC_DIR = os.path.join(TS_RUNTIME_DIR, "src")

# Import authentic test inputs from verify_all_25.py without creating __pycache__
sys.dont_write_bytecode = True
sys.path.insert(0, SCRIPT_DIR)
from verify_all_25 import SAMPLES


def find_grammar(prefix):
    matches = sorted(glob.glob(os.path.join(CARGO_REG, f"{prefix}-*", "src", "parser.c")))
    if not matches:
        raise RuntimeError(f"Could not find {prefix} grammar in {CARGO_REG}")
    parser_c = matches[0]
    src_dir = os.path.dirname(parser_c)
    scanner_c = os.path.join(src_dir, "scanner.c")
    if not os.path.exists(scanner_c):
        scanner_c = None
    return {"parser_c": parser_c, "src_dir": src_dir, "scanner_c": scanner_c}


def run_cmd(cmd, cwd=None, check=True):
    return subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=check)


def encode_frame(fields):
    payload = b"".join(f.encode("utf-8") + b"\x00" for f in fields)
    return struct.pack("<I", len(payload)) + payload


def recv_exact(sock, n):
    chunks = []
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            raise EOFError(f"EOF after {got}/{n} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def send_rpc(sock_path, fields, raw_bytes=None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(15.0)
        s.connect(sock_path)
        s.sendall(raw_bytes if raw_bytes is not None else encode_frame(fields))
        hdr = recv_exact(s, 4)
        (plen,) = struct.unpack("<I", hdr)
        payload = recv_exact(s, plen)
        assert payload.endswith(b"\x00"), f"Response missing trailing NUL: {payload!r}"
        parts = payload[:-1].split(b"\x00")
        return [p.decode("utf-8") for p in parts]


def check_symbol_visibility(obj_path, sym_name, expect_hidden):
    nm_m = run_cmd(["nm", "-m", obj_path]).stdout
    nm_x = run_cmd(["nm", "-x", obj_path]).stdout
    target_sym = f"_{sym_name}"
    found_m = [line for line in nm_m.splitlines() if line.endswith(f" {target_sym}")]
    assert found_m, f"Symbol {target_sym} not found in nm -m {obj_path}:\n{nm_m}"
    line = found_m[0]
    if expect_hidden:
        assert "private external" in line, f"Expected private external for {target_sym}, got: {line}"
    else:
        assert "private external" not in line and "external" in line, f"Expected external for {target_sym}, got: {line}"

    found_x = [l for l in nm_x.splitlines() if l.strip().endswith(f" {target_sym}")]
    assert found_x, f"Symbol {target_sym} not found in nm -x {obj_path}"
    ntype_hex = found_x[0].split()[1].lower()
    expected_hex = "1f" if expect_hidden else "0f"
    assert ntype_hex == expected_hex, f"Expected n_type 0x{expected_hex} for {target_sym}, got 0x{ntype_hex} ({found_x[0]})"


def wait_for_daemon(sock_path, proc, timeout_s=10.0):
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"Daemon exited prematurely (rc={proc.returncode}):\nstdout={out}\nstderr={err}")
        if os.path.exists(sock_path):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(1.0)
                    s.connect(sock_path)
                    return
            except OSError:
                pass
        time.sleep(0.01)
    raise TimeoutError(f"Daemon socket {sock_path} did not become ready within {timeout_s}s")


def verify_link_and_parse_parity(work, ts_lib_o, grammar, fn_name, daemon_o, tag):
    gdir = os.path.join(work, f"parity_{tag}_{fn_name}")
    os.makedirs(gdir, exist_ok=True)
    clang_o = os.path.join(gdir, "clang_parser.o")
    driver_o = os.path.join(gdir, "driver.o")
    run_cmd(["clang", "-O0", "-c", "-I", grammar["src_dir"], grammar["parser_c"], "-o", clang_o])
    extra_objs = []
    if grammar["scanner_c"]:
        scan_o = os.path.join(gdir, "scanner.o")
        run_cmd(["clang", "-O2", "-c", "-I", grammar["src_dir"], grammar["scanner_c"], "-o", scan_o])
        extra_objs.append(scan_o)
    run_cmd(["clang", "-O2", "-c", f"-DTS_LANG_FN={fn_name}", "-I", TS_INC_DIR, DRIVER_C, "-o", driver_o])

    bin_d = os.path.join(gdir, "test_daemon")
    bin_c = os.path.join(gdir, "test_clang")
    run_cmd(["clang", driver_o, ts_lib_o, daemon_o] + extra_objs + ["-o", bin_d])
    run_cmd(["clang", driver_o, ts_lib_o, clang_o] + extra_objs + ["-o", bin_c])

    sample_path = os.path.join(gdir, "sample.txt")
    with open(sample_path, "w", encoding="utf-8") as fh:
        fh.write(SAMPLES[fn_name])

    out_d = run_cmd([bin_d, sample_path])
    out_c = run_cmd([bin_c, sample_path])
    assert out_d.stdout == out_c.stdout, f"Parse parity mismatch for {fn_name} ({tag})!"
    assert "(ERROR" not in out_d.stdout, f"Unexpected (ERROR node in {fn_name}!"
    return len(out_d.stdout)


def main():
    if not os.path.exists(BUILD_BIN):
        print(f"ERROR: {BUILD_BIN} not found. Run `make` first.", file=sys.stderr)
        sys.exit(1)

    g_rust = find_grammar("tree-sitter-rust")
    g_json = find_grammar("tree-sitter-json")
    g_py   = find_grammar("tree-sitter-python")
    g_toml = find_grammar("tree-sitter-toml")
    g_c    = find_grammar("tree-sitter-c")

    work = tempfile.mkdtemp(prefix="metal_tscc_daemon_test_")
    try:
        # ====================================================================
        # 1. Isolated self-contained binary test (embedded ts_shaders.metallib)
        # ====================================================================
        print("=== 1. Testing Isolated Self-Contained Binary (Embedded Metallib + CLI Flags) ===")
        iso_dir = os.path.join(work, "isolated_bin")
        os.makedirs(iso_dir)
        iso_bin = os.path.join(iso_dir, "metal-tscc")
        shutil.copy2(BUILD_BIN, iso_bin)
        assert not os.path.exists(os.path.join(iso_dir, "ts_shaders.metallib"))

        cache_dir = os.path.join(work, "cli_cache")
        out_hidden = os.path.join(work, "json_hidden.o")
        dep_hidden = os.path.join(work, "json_hidden.d")

        # Run from `work` (NO build/ts_shaders.metallib in CWD or iso_dir!)
        r = run_cmd([
            iso_bin, "-c", g_json["parser_c"], "-o", out_hidden,
            "-I", g_json["src_dir"],
            "-MF", dep_hidden, "-MT", "custom/json.o",
            "-DTREE_SITTER_HIDE_SYMBOLS", "-fvisibility=hidden",
            "-arch", "arm64", "--target=arm64-apple-darwin",
            "--cache-dir", cache_dir,
        ], cwd=work)
        assert os.path.exists(out_hidden), "Expected .o output"
        assert os.path.exists(dep_hidden), "Expected .d depfile"
        assert os.path.exists(os.path.join(cache_dir, "metal-tscc-v1.binarchive")), "Expected MTLBinaryArchive cache"
        check_symbol_visibility(out_hidden, "tree_sitter_json", expect_hidden=True)

        dep_txt = open(dep_hidden, "r", encoding="utf-8").read()
        expected_hdr = os.path.join(g_json["src_dir"], "tree_sitter", "parser.h")
        assert dep_txt == f"custom/json.o: {g_json['parser_c']} {expected_hdr}\n", f"Bad depfile: {dep_txt!r}"
        print(f"  [PASS] Embedded metallib + -DTREE_SITTER_HIDE_SYMBOLS + -fvisibility=hidden (N_PEXT) + -MF/-MT + archive cache")

        # Default visibility (only -DTREE_SITTER_HIDE_SYMBOLS without -fvisibility=hidden)
        out_vis = os.path.join(work, "json_vis.o")
        run_cmd([iso_bin, "-c", g_json["parser_c"], "-o", out_vis, "-DTREE_SITTER_HIDE_SYMBOLS", "--cache-dir", cache_dir], cwd=work)
        check_symbol_visibility(out_vis, "tree_sitter_json", expect_hidden=False)
        print(f"  [PASS] Default external visibility verified when -fvisibility=hidden absent")

        # Space escaping in depfile + -iquote header resolution
        sp_dir = os.path.join(work, "dir with spaces")
        os.makedirs(sp_dir)
        sp_parser = os.path.join(sp_dir, "parser.c")
        shutil.copy2(g_json["parser_c"], sp_parser)
        sp_out = os.path.join(sp_dir, "my parser.o")
        sp_dep = os.path.join(sp_dir, "my parser.d")
        run_cmd([
            iso_bin, "-c", sp_parser, "-o", sp_out,
            "-iquote", g_json["src_dir"],
            "-MF", sp_dep,
            "--cache-dir", cache_dir,
        ], cwd=work)
        sp_dep_txt = open(sp_dep, "r", encoding="utf-8").read()
        assert sp_dep_txt == f"{sp_out.replace(' ', '\\ ')}: {sp_parser.replace(' ', '\\ ')} {expected_hdr.replace(' ', '\\ ')}\n", f"Bad escaped depfile: {sp_dep_txt!r}"
        print(f"  [PASS] Space escaping in depfile + -iquote header lookup")

        # Missing tree_sitter/parser.h with -MF -> FAIL CLOSED (exit 1, zero .o/.d)
        miss_out = os.path.join(sp_dir, "miss.o")
        miss_dep = os.path.join(sp_dir, "miss.d")
        r_miss = run_cmd([iso_bin, "-c", sp_parser, "-o", miss_out, "-MF", miss_dep, "--cache-dir", cache_dir], cwd=work, check=False)
        assert r_miss.returncode == 1, f"Expected exit 1 on missing header, got {r_miss.returncode}"
        assert not os.path.exists(miss_out) and not os.path.exists(miss_dep), "Must not write .o or .d on missing header"
        print(f"  [PASS] Missing tree_sitter/parser.h with -MF failed closed (exit 1, no .o/.d)")

        # Non-arm64 arch / target rejection (exit 1)
        for bad_flags in [
            ["-arch", "x86_64"],
            ["-arch", "arm64e"],
            ["--target=x86_64-apple-darwin"],
            ["--target=aarch64-unknown-linux-gnu"],
            ["-target", "x86_64-apple-macos14"],
        ]:
            bad_o = os.path.join(work, "bad_arch.o")
            r_bad = run_cmd([iso_bin, "-c", g_json["parser_c"], "-o", bad_o] + bad_flags, cwd=work, check=False)
            assert r_bad.returncode == 1, f"Expected exit 1 for {bad_flags}, got {r_bad.returncode}"
            assert not os.path.exists(bad_o), f"Wrote .o for rejected flags {bad_flags}"
        print(f"  [PASS] Non-arm64/non-macOS -arch/--target flags rejected fail-closed (exit 1)")

        # Unwritable --cache-dir silently skipped
        ro_cache = os.path.join(work, "ro_cache")
        os.makedirs(ro_cache)
        os.chmod(ro_cache, 0o555)
        try:
            ro_out = os.path.join(work, "ro_test.o")
            run_cmd([iso_bin, "-c", g_json["parser_c"], "-o", ro_out, "--cache-dir", ro_cache], cwd=work)
            assert os.path.exists(ro_out)
        finally:
            os.chmod(ro_cache, 0o755)
        print(f"  [PASS] Unwritable --cache-dir silently skipped without failing compile")

        # Compile libtree-sitter runtime once for link+parse parity checks
        ts_lib_o = os.path.join(work, "tree_sitter_lib.o")
        run_cmd(["clang", "-O2", "-c", TS_LIB_C, "-I", TS_INC_DIR, "-I", TS_SRC_DIR, "-o", ts_lib_o])

        # ====================================================================
        # 2. Resident Unix-Domain Socket Daemon Verification
        # ====================================================================
        print("\n=== 2. Testing Resident Unix-Domain Socket Daemon ===")
        sock_dir = os.path.join(work, "daemon_run")
        sock_path = os.path.join(sock_dir, "test.sock")
        token_path = sock_path + ".token"

        dproc = subprocess.Popen(
            [iso_bin, "--daemon", "--socket", sock_path, "--idle-secs", "30", "-v"],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            t_start = time.perf_counter()
            wait_for_daemon(sock_path, dproc)
            startup_ms = (time.perf_counter() - t_start) * 1000.0
            print(f"  [PASS] Daemon ready in {startup_ms:.1f} ms (embedded metallib, default cache-dir)")

            # Check security permissions on token & socket, and default archive cache
            assert os.path.exists(token_path), "Missing .token file"
            tok_mode = stat.S_IMODE(os.stat(token_path).st_mode)
            sock_mode = stat.S_IMODE(os.stat(sock_path).st_mode)
            assert tok_mode == 0o600, f"Expected token mode 0600, got {oct(tok_mode)}"
            assert sock_mode == 0o600, f"Expected socket mode 0600, got {oct(sock_mode)}"
            token = open(token_path, "r", encoding="utf-8").read()
            assert re.fullmatch(r"[0-9a-f]{64}", token), f"Token must be 64 lowercase hex chars, got {token!r}"
            assert os.path.exists(os.path.join(sock_dir, "metal-tscc-v1.binarchive")), "Expected archive in dirname(socket)"
            print(f"  [PASS] Security perms verified: token=0600 (64 hex), socket=0600, archive in dirname(socket)")

            # PING + latency
            t0 = time.perf_counter()
            resp = send_rpc(sock_path, ["WZTS1", token, "PING"])
            ping_ms = (time.perf_counter() - t0) * 1000.0
            assert resp == ["OK", "PONG"], f"Bad PING response: {resp}"
            print(f"  [PASS] PING -> {resp} ({ping_ms:.2f} ms)")

            # Auth & protocol rejections -> ERR
            bad_tok = ("0" if token[0] != "0" else "1") + token[1:]
            resp_bad_tok = send_rpc(sock_path, ["WZTS1", bad_tok, "PING"])
            assert resp_bad_tok[0] == "ERR", f"Expected ERR on bad token, got {resp_bad_tok}"

            resp_bad_ver = send_rpc(sock_path, ["WZTS9", token, "PING"])
            assert resp_bad_ver[0] == "ERR", f"Expected ERR on bad version, got {resp_bad_ver}"

            resp_bad_op = send_rpc(sock_path, ["WZTS1", token, "NOOP"])
            assert resp_bad_op[0] == "ERR", f"Expected ERR on unknown op, got {resp_bad_op}"

            resp_big = send_rpc(sock_path, None, raw_bytes=struct.pack("<I", 2_000_000))
            assert resp_big[0] == "ERR", f"Expected ERR on >1MiB frame, got {resp_big}"

            resp_nonul = send_rpc(sock_path, None, raw_bytes=struct.pack("<I", 5) + b"WZTS1")
            assert resp_nonul[0] == "ERR", f"Expected ERR on missing trailing NUL, got {resp_nonul}"
            print(f"  [PASS] Auth/protocol rejection checks passed (bad token, version, op, >1MiB, malformed)")

            # Warm single-file daemon latency benchmark
            warm_latencies = {}
            for name, g in [("json", g_json), ("python", g_py), ("rust", g_rust)]:
                wo = os.path.join(work, f"warm_{name}.o")
                wd = os.path.join(work, f"warm_{name}.d")
                # Warmup + measured run
                t1 = time.perf_counter()
                r1 = send_rpc(sock_path, ["WZTS1", token, "COMPILE", work, g["parser_c"], wo, wd, "", "0", g["src_dir"]])
                dt1 = (time.perf_counter() - t1) * 1000.0
                assert r1 == ["OK"], f"Warm compile {name} failed: {r1}"
                t2 = time.perf_counter()
                r2 = send_rpc(sock_path, ["WZTS1", token, "COMPILE", work, g["parser_c"], wo, wd, "", "0", g["src_dir"]])
                dt2 = (time.perf_counter() - t2) * 1000.0
                assert r2 == ["OK"], f"Warm compile2 {name} failed: {r2}"
                warm_latencies[name] = (dt1, dt2)
                print(f"  [PASS] Warm single-file daemon COMPILE {name:6s}: run1={dt1:5.2f}ms  run2={dt2:5.2f}ms")

            # ================================================================
            # 3. 8-Thread Concurrent Micro-Batching & Per-File Isolation Test
            # ================================================================
            print("\n=== 3. Testing 8-Thread Concurrent Micro-Batching + Per-File Isolation ===")
            cdir = os.path.join(work, "concurrent")
            os.makedirs(cdir)

            # Copy json parser WITHOUT tree_sitter/parser.h for Thread 5 missing-header isolation test
            nohdr_dir = os.path.join(cdir, "no_header")
            os.makedirs(nohdr_dir)
            nohdr_parser = os.path.join(nohdr_dir, "parser.c")
            shutil.copy2(g_json["parser_c"], nohdr_parser)

            # Create a large non-tree-sitter file with >512 top-level markers (Stage 0 marker overflow!)
            overflow_c = os.path.join(cdir, "many_defines.c")
            with open(overflow_c, "w", encoding="utf-8") as fh:
                for k in range(700):
                    fh.write(f"#define MARKER_{k} {k}\n")
                fh.write("int dummy(void) { return MARKER_0; }\n")

            # Prepare 9 concurrent thread jobs (6 valid + 3 distinct failure modes!)
            jobs_spec = [
                # (name, cwd, input, out, dep, target, hide, inc_dirs, expect_ok, grammar_for_parity, fn_name)
                ("t0_rust",       cdir, g_rust["parser_c"],  os.path.join(cdir, "t0_rust.o"),   os.path.join(cdir, "t0_rust.d"),   "",               "0", [g_rust["src_dir"]], True,  g_rust, "tree_sitter_rust"),
                ("t1_json_hid",   cdir, g_json["parser_c"],  os.path.join(cdir, "t1_json.o"),   os.path.join(cdir, "t1_json.d"),   "tgt/json.o",     "1", [g_json["src_dir"]], True,  g_json, "tree_sitter_json"),
                ("t2_python_rel", g_py["src_dir"], "parser.c", os.path.join(cdir, "t2_py.o"),   os.path.join(cdir, "t2_py.d"),     "",               "0", ["."],               True,  g_py,   "tree_sitter_python"),
                ("t3_scanner_fb", cdir, g_rust["scanner_c"], os.path.join(cdir, "t3_scan.o"),   os.path.join(cdir, "t3_scan.d"),   "",               "0", [g_rust["src_dir"]], False, None,   None),
                ("t4_rust_hid",   cdir, g_rust["parser_c"],  os.path.join(cdir, "t4_rust_h.o"), os.path.join(cdir, "t4_rust_h.d"), "",               "1", [g_rust["src_dir"]], True,  g_rust, "tree_sitter_rust"),
                ("t5_nohdr_fb",   cdir, nohdr_parser,        os.path.join(cdir, "t5_miss.o"),   os.path.join(cdir, "t5_miss.d"),   "",               "0", [],                  False, None,   None),
                ("t6_toml",       cdir, g_toml["parser_c"],  os.path.join(cdir, "t6_toml.o"),   os.path.join(cdir, "t6_toml.d"),   "",               "0", [g_toml["src_dir"]], True,  None,   "tree_sitter_toml"),
                ("t7_c",          cdir, g_c["parser_c"],     os.path.join(cdir, "t7_c.o"),      os.path.join(cdir, "t7_c.d"),      "",               "0", [g_c["src_dir"]],    True,  None,   "tree_sitter_c"),
                ("t8_ovf_fb",     cdir, overflow_c,          os.path.join(cdir, "t8_ovf.o"),    "",                                "",               "0", [],                  False, None,   None),
            ]

            barrier = threading.Barrier(len(jobs_spec))
            thread_results = [None] * len(jobs_spec)

            def worker(idx):
                name, cwd, inp, outp, depp, tgt, hide, incs, *_ = jobs_spec[idx]
                fields = ["WZTS1", token, "COMPILE", cwd, inp, outp, depp, tgt, hide] + incs
                barrier.wait()
                ts = time.perf_counter()
                resp = send_rpc(sock_path, fields)
                dt = (time.perf_counter() - ts) * 1000.0
                thread_results[idx] = (resp, dt)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(jobs_spec))]
            t_conc0 = time.perf_counter()
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            conc_wall_ms = (time.perf_counter() - t_conc0) * 1000.0

            for i, spec in enumerate(jobs_spec):
                name, cwd, inp, outp, depp, tgt, hide, incs, expect_ok, g_par, fn_name = spec
                resp, dt = thread_results[i]
                if expect_ok:
                    assert resp == ["OK"], f"Thread {name} expected OK, got {resp}"
                    assert os.path.exists(outp), f"Thread {name} missing .o {outp}"
                    assert os.path.exists(depp), f"Thread {name} missing .d {depp}"
                    dtext = open(depp, "r", encoding="utf-8").read().strip()
                    exp_tgt = tgt if tgt else outp
                    assert dtext.startswith(f"{exp_tgt}: {inp} "), f"Thread {name} bad depfile: {dtext!r}"
                    hdr_part = dtext.split(" ", 2)[2]
                    hdr_check = hdr_part if os.path.isabs(hdr_part) else os.path.join(cwd, hdr_part)
                    assert os.path.isfile(hdr_check) and hdr_part.endswith("tree_sitter/parser.h"), f"Bad header in depfile: {hdr_part!r}"
                    check_symbol_visibility(outp, fn_name, expect_hidden=(hide == "1"))
                    print(f"  [PASS] {name:15s} -> OK       ({dt:5.2f} ms) hide={hide} depfile+sym verified")
                else:
                    assert len(resp) == 2 and resp[0] == "FALLBACK" and resp[1], f"Thread {name} expected FALLBACK, got {resp}"
                    assert not os.path.exists(outp), f"Thread {name} MUST NOT write .o on FALLBACK!"
                    if depp:
                        assert not os.path.exists(depp), f"Thread {name} MUST NOT write .d on FALLBACK!"
                    print(f"  [PASS] {name:15s} -> FALLBACK ({dt:5.2f} ms) wrote_o=False wrote_d=False ({resp[1][:55]})")

            print(f"  {len(jobs_spec)}-thread concurrent total wall time: {conc_wall_ms:.2f} ms")

            # Link & parse parity check on daemon-compiled .o files (rust, json hidden, python, rust hidden)
            print("\n=== 4. Real Link & Parse Parity on Daemon-Compiled .o Files ===")
            for i in [0, 1, 2, 4]:
                name, _, _, outp, _, _, _, _, _, g_par, fn_name = jobs_spec[i]
                slen = verify_link_and_parse_parity(work, ts_lib_o, g_par, fn_name, outp, name)
                print(f"  [PASS] {name:15s} ({fn_name}) linked & parsed 100% BIT-IDENTICAL vs clang -O0 ({slen}B S-expr)")

            # SHUTDOWN & cleanup verification
            print("\n=== 5. Testing Clean SHUTDOWN & SIGTERM Cleanup ===")
            resp_bye = send_rpc(sock_path, ["WZTS1", token, "SHUTDOWN"])
            assert resp_bye == ["OK", "BYE"], f"Bad SHUTDOWN response: {resp_bye}"
            out_s, err_s = dproc.communicate(timeout=5.0)
            assert dproc.returncode == 0, f"Daemon exited with rc={dproc.returncode}: {err_s}"
            assert not os.path.exists(sock_path), "Socket file was NOT cleaned up after SHUTDOWN!"
            assert not os.path.exists(token_path), "Token file was NOT cleaned up after SHUTDOWN!"

            # Confirm verbose log shows micro-batching (batch > 1)
            batches = [int(m) for m in re.findall(r"batch=(\d+)", err_s)]
            max_batch = max(batches) if batches else 0
            print(f"  [PASS] SHUTDOWN -> {resp_bye}, exit=0, socket & token unlinked (observed max micro-batch={max_batch})")
            assert max_batch >= 2, f"Expected concurrent micro-batching (batch >= 2), saw batches={batches}\nstderr:\n{err_s}"
        finally:
            if dproc.poll() is None:
                dproc.terminate()
                dproc.wait(timeout=5.0)

        # SIGTERM cleanup & warm-archive startup test (reusing sock_dir's metal-tscc-v1.binarchive!)
        sock2 = os.path.join(sock_dir, "term.sock")
        tok2 = sock2 + ".token"
        t_warm_start = time.perf_counter()
        dproc2 = subprocess.Popen(
            [iso_bin, "--daemon", "--socket", sock2, "--idle-secs", "30"],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            wait_for_daemon(sock2, dproc2)
            warm_startup_ms = (time.perf_counter() - t_warm_start) * 1000.0
            assert os.path.exists(sock2) and os.path.exists(tok2)
            dproc2.send_signal(signal.SIGTERM)
            _, err2 = dproc2.communicate(timeout=5.0)
            assert dproc2.returncode == 0, f"Daemon SIGTERM exit rc={dproc2.returncode}: {err2}"
            assert not os.path.exists(sock2), "Socket NOT cleaned up after SIGTERM!"
            assert not os.path.exists(tok2), "Token NOT cleaned up after SIGTERM!"
            print(f"  [PASS] SIGTERM exited cleanly (rc=0, warm-archive startup={warm_startup_ms:.1f}ms) and unlinked socket & token")
        finally:
            if dproc2.poll() is None:
                dproc2.kill()
                dproc2.wait()

        # Idle-timeout auto-exit & cleanup test (--idle-secs 1)
        sock3 = os.path.join(sock_dir, "idle.sock")
        tok3 = sock3 + ".token"
        dproc3 = subprocess.Popen(
            [iso_bin, "--daemon", "--socket", sock3, "--idle-secs", "1"],
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            wait_for_daemon(sock3, dproc3)
            _, err3 = dproc3.communicate(timeout=5.0)
            assert dproc3.returncode == 0, f"Daemon idle exit rc={dproc3.returncode}: {err3}"
            assert not os.path.exists(sock3), "Socket NOT cleaned up after idle timeout!"
            assert not os.path.exists(tok3), "Token NOT cleaned up after idle timeout!"
            print(f"  [PASS] --idle-secs 1 exited cleanly (rc=0) and unlinked socket & token")
        finally:
            if dproc3.poll() is None:
                dproc3.kill()
                dproc3.wait()

        print("\nALL DAEMON & SELF-CONTAINED BINARY TESTS PASSED!")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
