"""Check native reload on a two-crate TCP service. Timing targets are informational."""

import argparse
import json
import math
import os
import platform
import queue
import re
import select
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict, deque
from contextlib import ExitStack
from pathlib import Path
from time import monotonic, sleep

PACKAGE = """[package]
name = "{}"
version = "0.1.0"
edition = "2021"
"""
CARGO = (
    PACKAGE.format("service")
    + """
[workspace]
members = ["rules"]
[dependencies]
rules = { package = "service-rules", path = "rules" }
[features]
default = []
bright = []
"""
)
LIB = "pub fn tag() -> u64 { 0 }\n"
APP = r"""use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

fn reply(input: String, total: u64) -> String {
    format!("v0:{}:{} {} {}", rules::tag(), cfg!(feature = "bright"), input, total)
}

fn serve(mut socket: TcpStream, state: Arc<Mutex<u64>>) {
    for line in BufReader::new(socket.try_clone().unwrap()).lines() {
        let input = line.unwrap();
        let mut guard = state.lock().unwrap();
        *guard += input.parse::<u64>().unwrap();
        let total = *guard;
        let response = reply(input, total);
        drop(guard);
        socket.write_all(format!("{} {}\n", std::process::id(), response).as_bytes()).unwrap();
    }
}

fn main() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    println!("{}", listener.local_addr().unwrap());
    let state = Arc::new(Mutex::new(0));
    for connection in listener.incoming() {
        let socket = connection.unwrap();
        let shared = state.clone();
        std::thread::spawn(move || serve(socket, shared));
    }
}
"""
MAIN, RULES, MANIFEST = "src/main.rs", "rules/src/lib.rs", "Cargo.toml"
BASE = "v0:0:false"
TRACE = "wz-native-timing "


def edits(rounds, faults=False):
    for i in range(1, rounds + 1):
        v = f"v{i}"
        yield "body", MAIN, APP.replace("v0:", v + ":"), v + ":0:false", 100
        yield "signature", RULES, "pub fn tag() -> u32 { 1 }\n", v + ":1:false", 1000
        yield (
            "feature",
            MANIFEST,
            CARGO.replace("default = []", 'default = ["bright"]'),
            v + ":1:true",
            1000,
        )
        yield "undo_feature", MANIFEST, CARGO, v + ":1:false", 100
        yield "invalid", RULES, "pub fn tag() -> u32 { false }\n", None, None
        yield "undo_signature", RULES, LIB, v + ":0:false", 100
        yield "undo_body", MAIN, APP, BASE, 100
    if faults:
        for case, body in [
            ("callback", "let _ = Some(()).map(|_| std::env::current_dir());"),
            (
                "drop",
                "struct D; impl Drop for D { fn drop(&mut self) { let _ = std::env::current_dir(); } } let _d = D;",
            ),
            ("panic", 'if total != 0 { panic!("failed action"); }'),
        ]:
            yield (
                case,
                MAIN,
                APP.replace('    format!("v0:', "    " + body + '\n    format!("v0:', 1),
                None,
                None,
            )
        yield "host", MAIN, APP.replace("Mutex::new(0)", "Mutex::new(999)"), None, None


def emit(**row):
    print(json.dumps(row), flush=True)


class Oracle:
    def __init__(self, pid):
        self.pid, self.total, self.count, self.version = pid, 0, 0, BASE

    def burst(self, clients, expected):
        # Keep one request outstanding on each socket before reading either.
        pending, replies = {}, []
        for sock, stream in clients:
            self.count += 1
            pending[sock] = stream, self.count
            sock.sendall(f"{self.count}\n".encode())
        while pending:
            ready = select.select(list(pending), [], [], 5)[0]
            if not ready:
                raise TimeoutError("no TCP response")
            for sock in ready:
                stream, delta = pending.pop(sock)
                line = stream.readline(256)
                when = monotonic()
                pid, version, echo, total = line.decode().split()
                if pid != self.pid or echo != str(delta) or not line.endswith(b"\n"):
                    raise RuntimeError(f"wrong process, request or framing: {line!r}")
                replies.append((int(total), delta, version, when))
        # Positive increments uniquely order replies even if TCP delivery races.
        first = None
        for total, delta, version, when in sorted(replies):
            self.total += delta
            if total != self.total or version not in (self.version, expected):
                raise RuntimeError(
                    f"got {version} {total}, wanted {self.version} or {expected} at {self.total}"
                )
            self.version = version
            if version == expected:
                first = when if first is None else min(first, when)
        return first


def stock(rounds):
    """Build each distinct valid source tree from scratch, outside timed sessions."""
    seen = set()
    versions = {
        MAIN: APP,
        RULES: LIB,
        MANIFEST: CARGO,
        "rules/Cargo.toml": PACKAGE.format("service-rules"),
    }
    env = {
        key: val
        for key, val in os.environ.items()
        if not key.startswith(("WHIZZLER", "__WHIZZLER", "RUSTC_", "CARGO_TARGET", "CARGO_BUILD_"))
    }
    for kind, name, source, version, _ in [("base", MAIN, APP, BASE, None), *edits(rounds)]:
        versions[name] = source
        if version is None or tuple(versions.values()) in seen:
            continue
        seen.add(tuple(versions.values()))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path, content in versions.items():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text(content)
            subprocess.run(
                ["cargo", "build", "--offline", "--quiet"], cwd=root, env=env, check=True, timeout=120
            )
            proc = subprocess.Popen(
                [root / "target/debug/service"], cwd=root, env=env, stdout=subprocess.PIPE
            )
            try:
                if not select.select([proc.stdout], [], [], 15)[0]:
                    raise TimeoutError("stock service launch")
                port = int(proc.stdout.readline().split(b":")[1])
                with (
                    socket.create_connection(("127.0.0.1", port), timeout=5) as sock,
                    sock.makefile("rb") as stream,
                ):
                    for delta, total in [(7, 7), (2, 9)]:
                        sock.sendall(f"{delta}\n".encode())
                        if stream.readline(256) != f"{proc.pid} {version} {delta} {total}\n".encode():
                            raise RuntimeError(f"stock mismatch in {kind} for {version}")
                emit(event="stock", case=kind, version=version, outcome="matched")
            finally:
                proc.kill()
                proc.wait(timeout=10)


def run(root, driver, args, stack, row):
    app = root / "app"
    for name, source in [
        (MAIN, APP),
        (RULES, LIB),
        (MANIFEST, CARGO),
        ("rules/Cargo.toml", PACKAGE.format("service-rules")),
    ]:
        (app / name).parent.mkdir(parents=True, exist_ok=True)
        (app / name).write_text(source)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("WHIZZLER", "__WHIZZLER"))
        and k
        not in (
            "CARGO_TARGET_DIR",
            "CARGO_BUILD_TARGET",
            "CARGO_BUILD_BUILD_DIR",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
        )
    }
    env.update(
        WHIZZLER_HOME=str(root / "home"), WHIZZLER_TIME="1", NO_COLOR="1", CARGO_TERM_COLOR="never"
    )
    if sys.platform == "darwin" and env.get("SDKROOT", "").startswith(
        "/Library/Developer/CommandLineTools/"
    ):
        env.pop("SDKROOT")
        env["SDKROOT"] = subprocess.check_output(
            ["xcrun", "--show-sdk-path"], env=env, text=True, timeout=10
        ).strip()
    cmd = [driver, "live", "--native", "--whole-crate", "--offline"]
    if args.debounce:
        cmd.append("--debounce=" + args.debounce)
    proc = subprocess.Popen(
        cmd,
        cwd=app,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    def stop():
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            if proc.wait(timeout=15) and sys.exc_info()[0] is None:
                raise RuntimeError(f"driver exit {proc.returncode}")
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise

    stack.callback(stop)
    messages, log = queue.Queue(), deque(maxlen=12)

    def read():
        for line in proc.stdout:
            messages.put(line.rstrip())
        messages.put(None)

    threading.Thread(target=read, daemon=True).start()

    def event(deadline, wait):
        if monotonic() >= deadline:
            raise TimeoutError(f"driver timeout: {list(log)}")
        try:
            line = messages.get(timeout=wait)
        except queue.Empty:
            return ""
        if line is None:
            raise RuntimeError(f"driver closed output: {list(log)}")
        log.append(line)
        return line

    deadline = monotonic() + 120
    pid = port = None
    while not (pid and port):
        line = event(deadline, 0.1)
        if match := re.search(r"Attached native PID (\d+)", line):
            pid = match[1]
        if line.startswith("127.0.0.1:"):
            port = int(line.split(":")[1])
    clients = []
    for _ in range(3):
        sock = stack.enter_context(socket.create_connection(("127.0.0.1", port), timeout=5))
        clients.append((sock, stack.enter_context(sock.makefile("rb"))))
    oracle = Oracle(pid)
    oracle.burst(clients, BASE)
    emit(
        event="launch",
        pid=pid,
        port=port,
        command=cmd,
        session=row["session"],
        platform=platform.platform(),
    )
    groups = defaultdict(list)
    for rev, (kind, name, source, expected, target) in enumerate(edits(args.rounds, args.faults), 1):
        row.update(revision=rev, case=kind, target_ms=target, cohort="cold" if rev <= 7 else "warm")
        staged = root / "save"
        staged.write_text(source)
        before, old = oracle.count, oracle.version
        trace = reason = first = None
        start = monotonic()
        staged.replace(app / name)
        while trace is None or (trace["outcome"] == "rejected" and not reason):
            seen = oracle.burst(clients[:2], expected)
            first = first or seen
            while line := event(start + 90, 0):
                if line.startswith(TRACE):
                    trace = json.loads(line[len(TRACE) :])
                    if trace["revision"] != rev:
                        raise RuntimeError(line)
                if "kept the previous version" in line:
                    reason = line
            if not trace:
                sleep(0.002)
        decision = monotonic()
        outcome = trace["outcome"]
        after = expected if outcome in ("reloaded", "restored") else old
        if (
            outcome not in ("reloaded", "restored", "rejected", "unchanged")
            or not after
            or oracle.version not in (old, after)
        ):
            raise RuntimeError(f"wrong activation: {trace}")
        oracle.version = after  # Every post-decision request must see this exact version.
        post = oracle.burst(clients, after)
        ms = ((first or post) - start) * 1000 if after != old else None
        if expected is None and (
            outcome != "rejected" or (kind == "invalid" and "did not compile" not in reason)
        ):
            raise RuntimeError(f"expected refusal: {trace} {reason}")
        # Latency is descriptive. A slow, correct result is still a success.
        miss = "coverage" if expected and ms is None else None
        emit(
            event="save",
            **row,
            outcome=outcome,
            reason=reason,
            save_to_use_ms=ms,
            miss=miss,
            decision_ms=(decision - start) * 1000,
            writes=oracle.count - before,
            total=oracle.total,
            phases_ns=trace["phases_ns"],
            concurrent_ns=trace["concurrent_ns"],
            version=oracle.version,
            connections=len(clients),
            above_reference=ms is not None and target is not None and ms >= target,
        )
        groups[kind].append(((decision - start) * 1000 if expected is None else ms, miss))
    for kind, values in groups.items():
        times = sorted(ms for ms, _ in values if ms is not None)
        emit(
            event="summary",
            session=row["session"],
            case=kind,
            attempts=len(values),
            misses=sum(bool(m) for _, m in values),
            metric="decision_ms"
            if kind in ("invalid", "host", "callback", "drop", "panic")
            else "save_to_use_ms",
            p50_ms=statistics.median(times) if times else None,
            p95_ms=times[math.ceil(0.95 * len(times)) - 1] if times else None,
            max_ms=max(times, default=None),
        )
    return any(m == "coverage" for values in groups.values() for _, m in values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", default="whizzler")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument(
        "--debounce", help="override quiet period (default uses the driver's actual setting)"
    )
    parser.add_argument(
        "--stock", action="store_true", help="verify expected results against fresh stock builds"
    )
    parser.add_argument(
        "--faults", action="store_true", help="probe effect and owner refusals after the timed rounds"
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.sessions < 1:
        parser.error("--rounds and --sessions must be positive")
    if args.stock:
        stock(args.rounds)
    failed = False
    for session in range(args.sessions):
        row = {"case": "launch", "session": session}
        try:
            with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                driver = str(Path(shutil.which(args.driver) or args.driver).resolve())
                failed |= run(Path(tmp), driver, args, stack, row)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            emit(event="error", miss="error", error=str(exc), **row)
            failed = True
    sys.exit(failed)
