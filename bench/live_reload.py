#!/usr/bin/env python3
"""Measure real saves through the first new output and verify in-process state.

Requires a matching Whizzler driver and backend. All edits use temporary
copies. Pass --compare to time ordinary live, --modules for the explicit
interface and --automatic for unmodified apps with no Whizzler dependency.
Use --native alone for traced two-crate edits, undo and coverage checks.
"""
import argparse
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import statistics
import subprocess
import tempfile
import threading
import time

WORKLOADS = Path(__file__).resolve().parent / "workloads"
PARTS = 8
RULES = 128


def copy_fixture(directory, fixture):
    shutil.copytree(fixture / "src", directory / "src")
    if (fixture / "panel").exists():
        shutil.copytree(fixture / "panel", directory / "panel", ignore=shutil.ignore_patterns("target"))
    manifest = (fixture / "Cargo.toml").read_text()
    sdk = (fixture / "../../../crates/whizzler-live").resolve()
    (directory / "Cargo.toml").write_text(
        manifest.replace('"../../../crates/whizzler-live"', json.dumps(str(sdk)))
    )


def rule_set(revision):
    """Eight Rust modules, each mapping 128 command IDs to group and rank."""
    modules, checks = {}, []
    for part in range(PARTS):
        rows, checksum = [], 0
        for index in range(RULES):
            group = (index + part + revision) % 13
            rank = ((part * RULES + index) * 37 + revision * 19) % 1021
            rows.append(f"        {index} => ({group}, {rank}),")
            checksum = (checksum * 31 + group * 1024 + rank) % 2**32
        checks.append(checksum)
        modules[f"rules{part}.rs"] = (
            "pub fn lookup(id: usize) -> (u32, u32) {\n    match id {\n" +
            "\n".join(rows) + "\n        _ => unreachable!(),\n    }\n}\n"
        )
    return modules, "Actions " + json.dumps(checks, separators=(",", ":"))


def large_fixture(directory, automatic):
    """Only change the temporary copy, including the guest's Cargo manifest."""
    if automatic:
        manifest = directory / "Cargo.toml"
        manifest.write_text("".join(line for line in manifest.read_text().splitlines(True)
                                    if not line.startswith("whizzler-live =")))
        (directory / "src/main.rs").write_text(r'''
fn main() {
    let pid = std::process::id();
    for frame in 1_u64.. {
        let view = panel::render("actions").replace('\t', " ");
        println!("panel {pid} {frame} {view}");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}
''')
    panel = directory / "panel"
    with (panel / "Cargo.toml").open("a") as cargo:
        cargo.write('\n[dependencies]\nserde_json = "1"\n')
    src = panel / "src"
    (src / "cards.rs").unlink()
    imports = "".join(f"mod rules{i};\n" for i in range(PARTS))
    functions = ", ".join(f"rules{i}::lookup" for i in range(PARTS))
    (src / "lib.rs").write_text(imports + f"""
pub fn render(_input: &str) -> String {{
    let rules: [fn(usize) -> (u32, u32); {PARTS}] = [{functions}];
    let mut checks = Vec::new();
    for lookup in rules {{
        let mut check = 0u32;
        for i in 0..{RULES} {{
            let (group, rank) = lookup(i);
            check = check.wrapping_mul(31).wrapping_add(group * 1024 + rank);
        }}
        checks.push(check);
    }}
    format!("Actions\\t{{}}", serde_json::to_string(&checks).unwrap())
}}
""")
    for name, text in rule_set(0)[0].items():
        (src / name).write_text(text)


class Session:
    def __init__(self, directory, exe, mode):
        self.mode = mode
        self.hot = mode != "restart"
        self.automatic = mode in ("auto-file", "auto-fn", "auto-crate")
        self.panel = mode in ("file", "crate", "large", "auto-large")
        self.source = directory / ("panel/src/cards.rs" if self.panel else "src/hot.rs")
        self.rules = {}
        if mode in ("large", "auto-large"):
            self.source = directory / "panel/src/lib.rs"
            self.rules = {file: file.read_bytes() for file in self.source.parent.glob("rules*.rs")}
        if self.automatic:
            self.source = directory / "src/keys.rs"
        self.allowed = None
        self.original = self.source.read_text()
        self.source.write_text(self.original)
        self.events = queue.Queue()
        self.pid = self.count = None
        self.log = []
        flags = {"restart": [], "hot": ["--hot"], "file": ["--hot-file", "panel/src/cards.rs"],
                 "auto-file": ["--hot-file", "src/keys.rs"],
                 "auto-fn": ["--hot-file", "src/keys.rs", "--hot-fn", "shortcut"],
                 "auto-crate": ["--hot-crate", "."],
                 "auto-large": ["--hot-crate", "panel"],
                 "crate": ["--hot-crate", "panel"], "large": ["--hot-crate", "panel"]}
        cmd = [exe, "live", *flags[mode], "--", "--sample"]
        if mode == "file":
            cmd.append("--single")
        env = os.environ.copy()
        env.pop("WHIZZLER_LIVE_DEBOUNCE", None)
        env["CARGO_TERM_COLOR"] = "never"
        self.process = subprocess.Popen(
            cmd, cwd=directory, env=env, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True,
        )
        for stream in (self.process.stdout, self.process.stderr):
            threading.Thread(target=self.read, args=(stream,), daemon=True).start()

    def read(self, stream):
        for line in stream:
            prefix = "" if stream is self.process.stdout else "log "
            self.events.put((time.monotonic(), prefix + line.strip()))
        if stream is self.process.stdout:
            self.events.put((time.monotonic(), None))

    def wait(self, expected, seconds=10):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                when, line = self.events.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                break
            prefix = "shortcut " if self.automatic else "panel " if self.panel else "counter "
            if not line.startswith(prefix):
                self.log.append(line)
                if isinstance(expected, str) and expected in line:
                    return when
                continue
            _, pid, count, rest = line.split(" ", 3)
            count = int(count)
            if self.hot and self.pid is not None:
                if self.pid != pid or count != self.count + 1:
                    raise AssertionError(f"lost app state: {self.pid} {self.count} -> {line}")
            self.pid, self.count = pid, count
            if self.panel or self.automatic:
                if self.allowed and rest not in self.allowed:
                    raise AssertionError(f"mixed or invalid generation: {line}")
                if rest == expected:
                    return when
            else:
                value, scale, positive = rest.split()
                if (int(value) - count, float(scale), positive) == expected:
                    return when
        raise RuntimeError(f"waiting for {expected}, last output:\n" + "\n".join(self.log[-20:]))

    def save(self, text, expected):
        start = time.monotonic()
        self.source.write_text(text)
        return 1000 * (self.wait(expected) - start)

    def exercise_counter(self, edits):
        self.wait((1, 3.0, "true"), 180)
        samples = []
        for n in range(2, edits + 2):
            text = self.original.replace("n + 1", f"n + {n}")
            samples.append(self.save(text, (n, 3.0, "true")))
        if self.hot:
            # Reject a syntax error, a same-width ABI change, and a partial
            # module. Each must leave the last successful update callable.
            for broken in [
                text.replace("n + ", "n + ) "),
                text.replace("i64", "u64"),
                text.replace("fn positive", "fn renamed"),
            ]:
                self.save(broken, "kept the previous version")
                self.wait((n, 3.0, "true"))
            # Check multiple functions after an atomic editor save.
            repaired = self.original.replace("n + 1", "n - 7").replace("x * 2.0", "x + 2.0").replace("n > 0", "n < 0")
            tmp = self.source.with_suffix(".tmp")
            tmp.write_text(repaired)
            tmp.replace(self.source)
            self.wait((-7, 3.5, "false"))
            self.save(self.original.replace("n + 1", "n + i64::MAX"), "rolled back")
            self.wait((-7, 3.5, "false"))
            self.save(self.original, (1, 3.0, "true"))
        return samples

    def exercise_panel(self, edits):
        body = " Design · Cards 🌹 | Notes · Ideas | Code · Review PR"
        self.wait("Inbox" + body)
        samples = []
        for i in range(edits):
            label = f"Sprint {i}"
            text = self.original.replace("Inbox", label)
            samples.append(self.save(text, label + body))
        self.save(text.replace("fn render", "fn renamed"), "kept the previous version")
        self.wait(label + body)
        # The host decoder rejects this output before it reaches the display.
        self.save(text.replace(r"\t", " "), "rolled back")
        self.wait(label + body)
        self.save(text.replace("(|card| card.title)", "(|card| card.group)").replace(label, "By group"),
                  "By group Code · Review PR | Design · Cards 🌹 | Notes · Ideas")
        self.save(self.original, "Inbox" + body)
        return samples

    def exercise(self, edits):
        if self.hot:
            self.wait("Attached PID", 180)
        if self.automatic:
            self.wait("open uses key 42")
            samples = []
            for i in range(edits):
                text = self.original.replace("Some(42)", f"Some({200 + i})")
                expected = f"open uses key {200 + i}"
                samples.append(self.save(text, expected))
            self.save(text.replace("Option<u16>", "String"), "kept the previous version")
            self.wait(expected)
            if self.mode == "auto-fn":
                self.save(text.replace("native_only", "edited_native"), "kept the previous version")
                self.wait(expected)
                self.save(text.replace(f"Some({200 + i})", 'panic!("bad edit")'), "rolled back")
                self.wait(expected)
            self.save(self.original, "open uses key 42")
        elif self.mode in ("large", "auto-large"):
            samples = []
            previous = rule_set(0)[1]
            self.wait(previous)
            for i in range(1, edits + 1):
                files, expected = rule_set(i)
                self.allowed = {previous, expected}
                start = time.monotonic()
                for name, text in files.items():
                    (self.source.parent / name).write_text(text)
                samples.append(1000 * (self.wait(expected) - start))
                previous = expected
        else:
            samples = self.exercise_panel(edits) if self.panel else self.exercise_counter(edits)
        result = {
            "mode": self.mode, "edits": edits, "first_ms": round(samples[0], 2),
            "median_ms": round(statistics.median(samples), 2),
            "p95_ms": round(sorted(samples)[math.ceil(0.95 * edits) - 1], 2),
            "max_ms": round(max(samples), 2),
        }
        if self.hot:
            result.update(pid=self.pid, continuous_counter=self.count)
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
        code = self.process.wait(timeout=15)
        if self.rules:
            for file, original in self.rules.items():
                file.write_bytes(original)
        else:
            self.source.write_text(self.original)
        if code != 0:
            raise RuntimeError("live exited unsuccessfully\n" + "\n".join(self.log[-20:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whizzler", default="whizzler")
    parser.add_argument("--edits", type=int, default=20)
    parser.add_argument("--native", action="store_true", help="benchmark live --native only")
    parser.add_argument("--whole-crate", action="store_true",
                        help="use the experimental native whole-crate renderer")
    parser.add_argument("--debounce-ms", type=int, help="override native debounce (default: driver setting)")
    parser.add_argument("--sessions", type=int, default=1, help="independent native launches")
    parser.add_argument("--timeout", type=float, default=60, help="native timeout per save in seconds")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--modules", action="store_true", help="also exercise a Rust file and a local crate")
    parser.add_argument("--large", action="store_true", help="change 1,024 rules in eight files per edit")
    parser.add_argument("--automatic", action="store_true", help="test a plain Rust app without a Whizzler dependency")
    args = parser.parse_args()
    if args.edits < 1 or os.name != "posix":
        parser.error("use a Unix host and at least one edit")
    exe = shutil.which(args.whizzler)
    if not exe:
        parser.error("cannot locate whizzler")
    if args.whole_crate and not args.native:
        parser.error("--whole-crate requires --native")
    if args.native:
        if args.compare or args.modules or args.large or args.automatic:
            parser.error("run --native separately from the portable benchmarks")
        if args.sessions < 1 or not 0 < args.timeout < math.inf:
            parser.error("use positive sessions and a finite positive timeout")
        if args.debounce_ms is not None and args.debounce_ms < 0:
            parser.error("debounce must be nonnegative")
        from native_live import run
        return run(args, str(Path(exe).resolve()), WORKLOADS / "live-native")
    if args.debounce_ms is not None or args.sessions != 1 or args.timeout != 60:
        parser.error("--debounce-ms, --sessions and --timeout require --native")
    with tempfile.TemporaryDirectory(prefix="wz-live-") as root:
        modes = (["restart"] if args.compare else []) + ["hot"] + (["file", "crate"] if args.modules else [])
        if args.large:
            modes.append("large")
        if args.automatic:
            modes.extend(["auto-file", "auto-crate", "auto-fn"])
            if args.large:
                modes.append("auto-large")
        for mode in modes:
            fixture = "live-panel" if mode in ("file", "crate", "large", "auto-large") else "live-counter"
            if mode in ("auto-file", "auto-fn", "auto-crate"):
                fixture = "live-shortcuts"
            directory = Path(root) / (mode if mode in ("auto-fn", "auto-large") else fixture)
            if not directory.exists():
                copy_fixture(directory, WORKLOADS / fixture)
            if mode in ("large", "auto-large"):
                large_fixture(directory, mode == "auto-large")
            if mode == "auto-fn":
                # This file cannot compile for WebAssembly as a whole.
                with (directory / "src/keys.rs").open("a") as src:
                    src.write("\npub fn native_only(_: std::os::unix::net::UnixStream) {}\n")
            def tree_bytes():
                return {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}
            before = tree_bytes() if mode.startswith("auto-") else None
            session = Session(directory, str(Path(exe).resolve()), mode)
            try:
                result = session.exercise(args.edits)
            finally:
                session.close()
            if before is not None:
                after = tree_bytes()
                changed = [str(p.relative_to(directory)) for p in before.keys() | after.keys()
                           if before.get(p) != after.get(p)]
                if changed:
                    raise AssertionError(f"automatic reload left changes in the checkout: {changed}")
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
