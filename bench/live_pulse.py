"""Exercise the ordinary NSH app without changing its checkout or its cache."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys

LOCK = "7944c709a98c3330963f4d507c3d0fc1da9bc38ccd3495479b22ed729e7e6158"
TICK = re.compile(r"Pulse pid=(\d+) tick=(\d+) interval=(\d+)s checks=(\d+)")


def prepare(root, work, env):
    if sys.platform != "darwin" or root is None:
        raise RuntimeError("Pulse needs macOS and --pulse-root containing nsh-pulse/ and nsh/")
    src = root / "nsh-pulse"
    if hashlib.sha256((src / "Cargo.lock").read_bytes()).hexdigest() != LOCK:
        raise RuntimeError("Pulse lockfile differs from the frozen workload")
    work.mkdir()
    for path in ("Cargo.lock", "Cargo.toml"):
        shutil.copyfile(src / path, work / path)
    shutil.copytree(src / "src", work / "src")
    readme = src / "README.md"
    (work / "README.md").write_bytes(readme.read_bytes() if readme.exists() else b"# Pulse\n")
    # Keep path dependencies beside the disposable copy, outside the watched app.
    framework = work.parent / "nsh"
    framework.mkdir()
    shutil.copyfile(root / "nsh/Cargo.toml", framework / "Cargo.toml")
    shutil.copytree(root / "nsh/crates", framework / "crates",
                    ignore=shutil.ignore_patterns("target", ".git"))
    home = work.parent / "home"
    home.mkdir()
    for key, name in (("CARGO_HOME", ".cargo"), ("RUSTUP_HOME", ".rustup")):
        env.setdefault(key, str(Path.home() / name))
    env["HOME"] = str(home)


class Pulse:
    def __init__(self, case, work):
        self.restart = case == "pulse-restart"
        self.pid = None
        self.path = work / ("README.md" if self.restart else "src/cadence.rs")
        self.base = self.path.read_bytes()
        if self.restart:
            self.new = self.base + b"\n<!-- restart -->\n"
        else:
            old = b"let seconds = 120;"
            if self.base.count(old) != 1:
                raise RuntimeError("Pulse cadence has changed")
            self.new = self.base.replace(old, b"let seconds = 90;")

    def args(self):
        return ["--bin", "nsh-pulse"]

    def edit(self, alternate):
        return {self.path: self.new if alternate else self.base}

    def start(self, wait, alternate=False):
        while True:
            line = wait("Pulse pid=")
            m = TICK.fullmatch(line)
            if not m:
                raise ValueError(line)
            pid, tick, seconds, _ = map(int, m.groups())
            if pid == self.pid:
                continue  # a final frame from the predecessor
            if tick != 1 or seconds != (90 if alternate and not self.restart else 120):
                raise ValueError(f"bad Pulse startup {line}")
            self.pid, self.tick, self.first = pid, tick, line
            return

    def invoke(self, send, wait, alternate):
        if self.first:
            line, self.first = self.first, None
            return line
        while True:
            line = wait("Pulse pid=")
            m = TICK.fullmatch(line)
            if not m:
                raise ValueError(line)
            pid, tick, seconds, _ = map(int, m.groups())
            if pid != self.pid or tick <= self.tick:
                raise ValueError(f"Pulse lost continuity {line}")
            self.tick = tick
            # A previously constructed future may finish with the old value.
            if seconds == (90 if alternate else 120):
                return line
            if seconds not in (90, 120):
                raise ValueError(line)
