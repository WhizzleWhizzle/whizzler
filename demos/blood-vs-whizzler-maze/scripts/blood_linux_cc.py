#!/usr/bin/env python3
"""Helper BLOOD_CC wrapper: runs native macOS clang for -c object compilation
and links the final Linux x86-64 ELF inside the local rust:bookworm container."""

import os
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
if "-c" in args:
    os.execv("/usr/bin/clang", ["/usr/bin/clang", *args])

cwd = Path.cwd().resolve()
home = Path.home().resolve()
docker_args = []
i = 0
while i < len(args):
    a = args[i]
    if a == "-target" and i + 1 < len(args):
        i += 2
        continue
    if a.startswith("--target=") or a.startswith("-fuse-ld=") or a in ("-faddrsig", "--"):
        i += 1
        continue
    docker_args.append(a)
    i += 1

cmd = [
    "docker",
    "run",
    "--rm",
    "--platform",
    "linux/amd64",
    "-v",
    f"{cwd}:{cwd}",
    "-v",
    f"{home}/.blood:{home}/.blood:ro",
    "-w",
    str(cwd),
    "rust:bookworm",
    "gcc",
    *docker_args,
]
sys.exit(subprocess.run(cmd).returncode)
