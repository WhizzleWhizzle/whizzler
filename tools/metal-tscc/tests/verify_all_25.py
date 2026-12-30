#!/usr/bin/env python3
"""
End-to-end verification of metal-tscc against ALL 25 real production tree-sitter grammars
cached in ~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/ linked against the real
tree-sitter-0.26.13 C runtime.

For EVERY grammar:
  1. Compiles parser.c with metal-tscc -> metal_parser.o
  2. Compiles parser.c with Apple clang -O0 -> clang_parser.o
  3. Compiles sibling scanner.c (if present) with clang -O2 -> scanner.o
  4. Links TWO native macOS ARM64 binaries (test_metal, test_clang) against libtree-sitter (lib.c) + driver.c
  5. Runs BOTH binaries on rich authentic source files (valid + error-recovery) and asserts
     100% BYTE-FOR-BYTE IDENTICAL ts_node_string(root) S-expression parse trees!
  6. Tests fail-closed behavior on non-tree-sitter C files (must exit non-zero, write NO .o).
"""

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOOL_DIR = os.path.dirname(SCRIPT_DIR)
REPO_DIR = os.path.dirname(os.path.dirname(TOOL_DIR))
METAL_TSCC = os.path.join(TOOL_DIR, "build", "metal-tscc")
DRIVER_C = os.path.join(SCRIPT_DIR, "driver.c")

CARGO_REG = os.path.expanduser("~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f")
TS_RUNTIME_DIR = os.path.join(CARGO_REG, "tree-sitter-0.26.13")
TS_LIB_C = os.path.join(TS_RUNTIME_DIR, "src", "lib.c")
TS_INC_DIR = os.path.join(TS_RUNTIME_DIR, "include")
TS_SRC_DIR = os.path.join(TS_RUNTIME_DIR, "src")


def discover_grammars():
    files = sorted(glob.glob(os.path.join(CARGO_REG, "tree-sitter-*", "**", "parser.c"), recursive=True))
    grammars = []
    for f in files:
        if "/tree-sitter-0." in f:
            continue
        with open(f, "rb") as fh:
            tail = fh.read()[-8192:].decode("utf-8", errors="replace")
            fh.seek(0)
            head = fh.read(2048).decode("utf-8", errors="replace")
        m_fn = re.search(r"const TSLanguage \*(tree_sitter_\w+)\(void\)", tail)
        m_ver = re.search(r"#define LANGUAGE_VERSION (\d+)", head)
        fn_name = m_fn.group(1) if m_fn else None
        abi_ver = int(m_ver.group(1)) if m_ver else 0
        src_dir = os.path.dirname(f)
        scanner_c = os.path.join(src_dir, "scanner.c")
        if not os.path.exists(scanner_c):
            scanner_c = None
        grammars.append({
            "rel": os.path.relpath(f, CARGO_REG),
            "parser_c": f,
            "src_dir": src_dir,
            "scanner_c": scanner_c,
            "fn_name": fn_name,
            "abi_ver": abi_ver,
            "size": os.path.getsize(f),
        })
    return grammars


# Authentic, rich, multi-construct test inputs for every single language!
# Exercises keywords, comments, unicode identifiers, strings/escapes, external scanners, nesting, etc.
SAMPLES = {
    "tree_sitter_bash": r'''#!/usr/bin/env bash
set -euo pipefail

# Comment with unicode: café π
readonly GREETING="Hello, ${USER:-world}\n"
arr=(alpha "beta gamma" 42)

compute() {
  local x="$1"
  local sum=0
  for i in "${arr[@]}"; do
    if [[ "$i" =~ ^[0-9]+$ ]] && (( i > 10 )); then
      sum=$((sum + i + x))
    else
      printf '%s\n' "$i"
    fi
  done
  cat <<'EOF'
Heredoc line 1 with $unexpanded
Heredoc line 2 with "quotes"
EOF
  echo "$sum"
}

case "${1:-run}" in
  run|start) compute 7 | tr 'a-z' 'A-Z' ;;
  *) echo "unknown" >&2 ;;
esac
''',
    "tree_sitter_c": r'''#include <stdint.h>
#include <stdio.h>

#define SQUARE(x) ((x) * (x))

typedef struct Node {
    int32_t value;
    const char *label;
    struct Node *next;
} Node;

static int fib(int n) {
    if (n <= 1) return n;
    int a = 0, b = 1;
    for (int i = 2; i <= n; ++i) {
        int c = a + b;
        a = b;
        b = c;
    }
    return b;
}

int main(void) {
    /* Multi-line comment */
    const char *msg = "hello\t\"world\"\n";
    Node nd = { .value = SQUARE(fib(10)), .label = msg, .next = NULL };
    switch (nd.value & 3) {
        case 0: return 0;
        case 1: return 1;
        default: return nd.value > 0 ? 2 : -1;
    }
}
''',
    "tree_sitter_cpp": r'''#include <iostream>
#include <string>
#include <vector>

namespace demo::math {

template <typename T>
class Accumulator {
public:
    explicit Accumulator(T init) : total_(init) {}
    void add(T x) noexcept { total_ += x; }
    T value() const { return total_; }
private:
    T total_;
};

auto compute = [](const std::vector<int>& xs) -> int {
    Accumulator<int> acc{0};
    for (const auto& v : xs) acc.add(v * 2);
    const char* raw = R"delim(raw "string" \n with parens ())delim";
    return acc.value() + static_cast<int>(raw[0]);
};

} // namespace demo::math
''',
    "tree_sitter_css": r'''@charset "UTF-8";
@import url("theme.css") screen and (min-width: 768px);

:root {
  --accent-color: #3b82f6;
  --spacing: 1.5rem;
}

/* Header card */
.card > h2.title::before,
#main-nav a:hover:not(.disabled) {
  content: "→ ";
  color: var(--accent-color);
  margin: calc(var(--spacing) * 2) 12px 0;
  transform: translate3d(0, -2px, 0) scale(1.02);
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.9), hsl(210, 80%, 50%));
}

@media (prefers-color-scheme: dark) {
  body { background-color: #0b1120; color: #f8fafc; }
}
''',
    "tree_sitter_diff": r'''diff --git a/src/main.rs b/src/main.rs
index 1234567..89abcdef 100644
--- a/src/main.rs
+++ b/src/main.rs
@@ -1,5 +1,6 @@
 fn main() {
-    println!("old");
+    let x = 42;
+    println!("new: {}", x);
 }
''',
    "tree_sitter_elisp": r''';;; Demo Emacs Lisp file
(require 'cl-lib)

(defvar my-counter 0
  "Counter with escaped \"quotes\" and unicode αβγ.")

(defun factorial (n)
  "Compute N! recursively."
  (if (<= n 1)
      1
    (* n (factorial (1- n)))))

(let ((nums '(1 2 3 4 5))
      (tbl #s(hash-table size 10 test equal data ("a" 1 "b" 2))))
  (cl-loop for x in nums
           when (cl-oddp x)
           collect (cons x (factorial x))))
''',
    "tree_sitter_fortran": r'''module math_utils
  implicit none
  private
  public :: dot_prod

  type :: vec3
    real(8) :: x, y, z
  end type vec3

contains
  pure function dot_prod(a, b) result(res)
    type(vec3), intent(in) :: a, b
    real(8) :: res
    res = a%x * b%x + a%y * b%y + a%z * b%z
  end function dot_prod
end module math_utils

program main
  use math_utils
  implicit none
  integer :: i, total
  total = 0
  do i = 1, 10
    if (mod(i, 2) == 0) then
      total = total + i
    end if
  end do
  print *, "Total = ", total
end program main
''',
    "tree_sitter_html": r'''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Metal GPU Compiler &amp; Parser</title>
  <style>.hero { color: red; }</style>
</head>
<body>
  <!-- Main section -->
  <section id="app" data-count="25" hidden>
    <h1 class="hero">Hello, <em>World</em>!</h1>
    <img src="logo.png" alt="Logo" />
    <script>const x = 1 < 2 ? "ok" : "no";</script>
  </section>
</body>
</html>
''',
    "tree_sitter_java": r'''package com.whizzler.demo;

import java.util.*;

public final class Graph<T extends Comparable<T>> {
    private final Map<T, List<T>> adj = new HashMap<>();

    @SuppressWarnings("unchecked")
    public void addEdge(T from, T to) {
        adj.computeIfAbsent(from, k -> new ArrayList<>()).add(to);
    }

    public int countEdges() {
        int sum = 0;
        for (var entry : adj.entrySet()) {
            sum += entry.getValue().size();
        }
        String note = "unicode \u03b1 and \"quotes\"\n";
        return sum + (note.isEmpty() ? 0 : 1);
    }
}
''',
    "tree_sitter_javascript": r'''// ES2023 JavaScript with template literals, regex, async/await, classes
import { readFile } from "node:fs/promises";

export class Cache {
  #store = new Map();
  static VERSION = 2;

  async getOrLoad(key, loader) {
    if (!this.#store.has(key)) {
      const val = await loader(key);
      this.#store.set(key, val);
    }
    return this.#store.get(key);
  }
}

const pattern = /^[a-z_][a-z0-9_]*$/gi;
const café = 42;
const msg = `count=${café + 1}, match=${pattern.test("hello_1")}`;
const [first, ...rest] = [1, 2, 3, 4].map(x => x ** 2);
export default { msg, first, rest };
''',
    "tree_sitter_json": r'''{
  "compiler": "metal-tscc",
  "gpu": "Apple M1 Max",
  "cores": 32,
  "grammars": 25,
  "metrics": {
    "loc": 4610310,
    "valid": true,
    "errors": null,
    "escaped": "line1\n\t\"quoted\" \\ \u03c0"
  },
  "list": [1, -2.5e10, false, true, {}, []]
}
''',
    "tree_sitter_lua": r'''-- Lua 5.4 sample with long strings, metatables, closures
local M = {}

local long_text = [==[
Multiline [string] with [[nested]] brackets
]==]

local function fib(n)
  local a, b = 0, 1
  for i = 1, n do
    a, b = b, a + b
  end
  return a
end

function M.run(items)
  local sum = 0
  for k, v in ipairs(items) do
    if v > 0 and not (v == 13) then
      sum = sum + fib(v)
    elseif v < 0 then
      sum = sum - v
    end
  end
  return sum, #long_text
end

return M
''',
    "tree_sitter_markdown": r'''# Metal GPU Tree-Sitter Compiler

A **bold** and *italic* introduction with `inline code` and a [link](https://example.com).

## Features

- Compiles 25 real grammars
  1. Sub-item one
  2. Sub-item two
- Supports ABI v14 & v15

> Blockquote paragraph
> spanning two lines.

```rust
fn main() {
    println!("hello");
}
```

---

| Stage | Device |
| ----- | ------ |
| Scan  | Metal  |
''',
    "tree_sitter_markdown_inline": r'''This has **strong *nested emphasis***, `code \`tick\``, [a link](https://example.com "title"), ![alt](img.png), ~~strikethrough~~, and an autolink <https://rust-lang.org>.
''',
    "tree_sitter_php": r'''<?php
declare(strict_types=1);

namespace App\Compiler;

use Countable;

final class Result implements Countable {
    public function __construct(
        public readonly string $name,
        private array $items = [],
    ) {}

    public function count(): int {
        return \count($this->items);
    }

    public function render(): string {
        $label = "Grammar: {$this->name}\n";
        $doc = <<<'TXT'
Nowdoc body with $literal
TXT;
        return $label . $doc;
    }
}
?>
<div class="out"><?= htmlspecialchars("ok") ?></div>
''',
    "tree_sitter_php_only": r'''<?php
namespace Demo;

enum Status: string {
    case Ok = 'ok';
    case Fail = 'fail';
}

function summarize(array $xs): int {
    $acc = 0;
    foreach ($xs as $k => $v) {
        $acc += match (true) {
            $v > 10 => $v * 2,
            default => $v,
        };
    }
    return $acc;
}
''',
    "tree_sitter_python": r'''"""Python 3.12 sample exercising indentation external scanner, f-strings, match, async."""
from dataclasses import dataclass
from typing import Iterable

@dataclass(slots=True)
class Point:
    x: float
    y: float

async def process(points: Iterable[Point], scale: int = 2) -> list[str]:
    results: list[str] = []
    for idx, pt in enumerate(points):
        match (pt.x, pt.y):
            case (0, 0):
                label = "origin"
            case (x, y) if x > 0 and y > 0:
                label = f"quad1({x * scale:.1f}, {y * scale:.1f})"
            case _:
                label = r"other\nraw"
        results.append(f"{idx}: {label}")
    return results
''',
    "tree_sitter_regex": r'''^(?<proto>https?)://(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}(?::\d{1,5})?(?:/[\w\-./?%&=]*)?$''',
    "tree_sitter_ruby": r'''# Ruby sample exercising blocks, symbols, heredocs, regex, string interpolation
module Whizzler
  class Compiler
    attr_reader :name

    def initialize(name, flags: [])
      @name = name
      @flags = flags
    end

    def run(items)
      doc = <<~HEREDOC
        Compiling #{@name} with #{@flags.join(', ')}
      HEREDOC
      matched = items.select { |x| x =~ /\A[a-z_]+\z/i }.map(&:upcase)
      { doc: doc, count: matched.length, first: matched.first || :none }
    end
  end
end
''',
    "tree_sitter_rust": r'''//! Rust sample with raw strings, lifetimes, generics, macros, unicode identifiers.
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Token<'a> {
    Ident(&'a str),
    Number(u64),
    Raw(&'a str),
}

pub fn analyze<'a>(input: &'a str) -> BTreeMap<&'a str, usize> {
    let mut counts = BTreeMap::new();
    let _raw = r##"raw "string" #with# hashes"##;
    let café_score: u64 = 0xDEAD_BEEF;
    for word in input.split_whitespace() {
        *counts.entry(word).or_insert(0) += 1;
    }
    if café_score > 0 && !counts.is_empty() {
        let _tok = Token::Raw(_raw);
    }
    counts
}
''',
    "tree_sitter_swift": r'''import Foundation

protocol Renderable {
    var title: String { get }
}

struct Banner: Renderable {
    let title: String
    var count: Int = 0

    mutating func bump(by delta: Int = 1) -> String {
        count += delta
        let multiline = """
        Header: \(title)
        Count: \(count)
        """
        return multiline
    }
}

func demo(_ xs: [Int]) async throws -> Int {
    guard !xs.isEmpty else { return 0 }
    return xs.filter { $0 > 0 }.reduce(0, +)
}
''',
    "tree_sitter_toml": r'''# TOML v1.0 configuration
title = "metal-tscc"

[build]
enabled = true
threads = 32
ratio = 19.5
released = 2026-12-29T16:49:08Z
tags = ["metal", "arm64", "tree-sitter"]

[paths]
multiline = """
line 1
line 2 with "quotes"
"""
literal = 'C:\raw\path'

[[grammars]]
name = "rust"
abi = 15

[[grammars]]
name = "cpp"
abi = 14
''',
    "tree_sitter_tsx": r'''import React, { useState } from "react";

interface CardProps<T> {
  title: string;
  items: readonly T[];
  renderItem: (item: T) => React.ReactNode;
}

export function Card<T extends { id: string }>({ title, items, renderItem }: CardProps<T>) {
  const [open, setOpen] = useState<boolean>(true);
  return (
    <section className="card" data-open={open}>
      <header onClick={() => setOpen(v => !v)}>{title} ({items.length})</header>
      {open && <ul>{items.map(it => <li key={it.id}>{renderItem(it)}</li>)}</ul>}
    </section>
  );
}
''',
    "tree_sitter_typescript": r'''export type Result<T, E = Error> =
  | { readonly ok: true; value: T }
  | { readonly ok: false; error: E };

export interface Pipeline<In, Out> {
  run(input: In): Promise<Result<Out>>;
}

export function mapResult<A, B, E>(r: Result<A, E>, fn: (a: A) => B): Result<B, E> {
  return r.ok ? { ok: true, value: fn(r.value) } : r;
}

const enum Flags {
  None = 0,
  Fast = 1 << 0,
  Strict = 1 << 1,
}

export const DEFAULT_FLAGS: Flags = Flags.Fast | Flags.Strict;
''',
    "tree_sitter_yaml": r'''# YAML 1.2 document exercising anchors, block scalars, flow collections
---
project: metal-tscc
version: 1.0
defaults: &defs
  arch: arm64
  gpu: true
  retries: 3

targets:
  - name: rust
    <<: *defs
    tags: [v15, external-scanner]
    notes: |
      Literal block scalar
      preserving newlines.
  - name: cpp
    <<: *defs
    summary: >
      Folded scalar
      across lines.
''',
}

# Also test error recovery parity on malformed input!
ERROR_SAMPLE = "((( @@@ $$$ ??? === {{{ ]]] !!! \"unterminated\n"


def run_cmd(cmd, check=True):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=check)


def main():
    if not os.path.exists(METAL_TSCC):
        print(f"ERROR: {METAL_TSCC} not found. Run `make` first.", file=sys.stderr)
        sys.exit(1)

    grammars = discover_grammars()
    print(f"Discovered {len(grammars)} real tree-sitter grammars ({sum(g['size'] for g in grammars)/1e6:.2f} MB).")
    assert len(grammars) == 25, f"Expected 25 grammars, found {len(grammars)}"

    work = tempfile.mkdtemp(prefix="metal_tscc_verify_")
    try:
        # 1. Compile tree-sitter-0.26.13 C runtime once
        t0 = time.perf_counter()
        ts_lib_o = os.path.join(work, "tree_sitter_lib.o")
        run_cmd([
            "clang", "-O2", "-c", TS_LIB_C,
            "-I", TS_INC_DIR, "-I", TS_SRC_DIR,
            "-o", ts_lib_o,
        ])
        print(f"Compiled tree-sitter-0.26.13 runtime in {(time.perf_counter()-t0)*1000:.1f} ms.")

        # 2. Test batch mode compilation of ALL 25 grammars in ONE GPU dispatch!
        batch_dir = os.path.join(work, "batch_objs")
        t_batch = time.perf_counter()
        batch_res = run_cmd([METAL_TSCC, "--batch", "-o", batch_dir] + [g["parser_c"] for g in grammars])
        print(batch_res.stdout.strip())
        print(f"Batch compiled all 25 grammars in {(time.perf_counter()-t_batch)*1000:.1f} ms wall.")

        # 3. Verify EVERY SINGLE ONE of the 25 grammars end-to-end (single-file CLI mode + link + run + S-expr diff!)
        def verify_one(idx_g):
            idx, g = idx_g
            fn = g["fn_name"]
            gdir = os.path.join(work, f"g_{idx:02d}_{fn}")
            os.makedirs(gdir, exist_ok=True)

            metal_o = os.path.join(gdir, "metal_parser.o")
            clang_o = os.path.join(gdir, "clang_parser.o")
            driver_o = os.path.join(gdir, "driver.o")

            # Compile with metal-tscc single-file CLI (-c ... -o ... with typical cc flags)
            tm0 = time.perf_counter()
            r_m = run_cmd([
                METAL_TSCC, "-c", "-O2", "-std=c11", "-fPIC", "-Wall",
                "-I", g["src_dir"], g["parser_c"], "-o", metal_o,
            ], check=False)
            tm_ms = (time.perf_counter() - tm0) * 1000.0
            if r_m.returncode != 0:
                return (False, g, f"metal-tscc failed (rc={r_m.returncode}): {r_m.stderr.strip()}")

            # Compile with Apple clang -O0
            tc0 = time.perf_counter()
            r_c = run_cmd([
                "clang", "-O0", "-c", "-I", g["src_dir"], g["parser_c"], "-o", clang_o,
            ], check=False)
            tc_ms = (time.perf_counter() - tc0) * 1000.0
            if r_c.returncode != 0:
                return (False, g, f"clang failed: {r_c.stderr.strip()}")

            # Compile sibling scanner.c if present
            extra_objs = []
            if g["scanner_c"]:
                scan_o = os.path.join(gdir, "scanner.o")
                r_s = run_cmd([
                    "clang", "-O2", "-c", "-I", g["src_dir"], g["scanner_c"], "-o", scan_o,
                ], check=False)
                if r_s.returncode != 0:
                    return (False, g, f"scanner.c compile failed: {r_s.stderr.strip()}")
                extra_objs.append(scan_o)

            # Compile driver.c for this language
            r_d = run_cmd([
                "clang", "-O2", "-c", f"-DTS_LANG_FN={fn}",
                "-I", TS_INC_DIR, DRIVER_C, "-o", driver_o,
            ], check=False)
            if r_d.returncode != 0:
                return (False, g, f"driver.c compile failed: {r_d.stderr.strip()}")

            # Link TWO real native ARM64 executables
            bin_metal = os.path.join(gdir, "test_metal")
            bin_clang = os.path.join(gdir, "test_clang")
            r_lm = run_cmd(["clang", driver_o, ts_lib_o, metal_o] + extra_objs + ["-o", bin_metal], check=False)
            if r_lm.returncode != 0:
                return (False, g, f"link test_metal failed: {r_lm.stderr.strip()}")
            r_lc = run_cmd(["clang", driver_o, ts_lib_o, clang_o] + extra_objs + ["-o", bin_clang], check=False)
            if r_lc.returncode != 0:
                return (False, g, f"link test_clang failed: {r_lc.stderr.strip()}")

            # Prepare test inputs: authentic sample + error-recovery sample + real repo file where applicable
            sample_txt = SAMPLES.get(fn)
            if sample_txt is None:
                return (False, g, f"Missing sample text for {fn}")
            sample_path = os.path.join(gdir, "sample.txt")
            with open(sample_path, "w", encoding="utf-8") as fh:
                fh.write(sample_txt)

            err_path = os.path.join(gdir, "error_input.txt")
            with open(err_path, "w", encoding="utf-8") as fh:
                fh.write(ERROR_SAMPLE)

            inputs_to_check = [("valid", sample_path, True)]
            # Add real repo files for extra stress testing!
            real_map = {
                "tree_sitter_rust": os.path.join(REPO_DIR, "crates", "whizzler-cargo-driver", "src", "main.rs"),
                "tree_sitter_c": DRIVER_C,
                "tree_sitter_cpp": os.path.join(TOOL_DIR, "src", "macho.cpp"),
                "tree_sitter_python": os.path.join(REPO_DIR, "bench", "runtime_arena.py"),
                "tree_sitter_json": os.path.join(REPO_DIR, "bench", "baselines.json"),
                "tree_sitter_toml": os.path.join(REPO_DIR, "Cargo.toml"),
                "tree_sitter_markdown": os.path.join(REPO_DIR, "AGENTS.md"),
            }
            if fn in real_map and os.path.exists(real_map[fn]):
                inputs_to_check.append(("repo", real_map[fn], False))
            inputs_to_check.append(("err_rec", err_path, False))

            sexp_lens = []
            for tag, inp_path, require_no_error in inputs_to_check:
                out_m = run_cmd([bin_metal, inp_path], check=False)
                out_c = run_cmd([bin_clang, inp_path], check=False)
                if out_m.returncode != 0 or out_c.returncode != 0:
                    return (False, g, f"{tag} run failed: metal rc={out_m.returncode} ({out_m.stderr.strip()}) clang rc={out_c.returncode}")
                if out_m.stdout != out_c.stdout:
                    # Find first differing offset
                    a, b = out_m.stdout, out_c.stdout
                    diff_at = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
                    return (False, g,
                            f"{tag} S-EXPR MISMATCH at byte {diff_at} (metal={len(a)}B clang={len(b)}B):\n"
                            f"  metal: {a[max(0,diff_at-40):diff_at+80]!r}\n"
                            f"  clang: {b[max(0,diff_at-40):diff_at+80]!r}")
                if require_no_error and "(ERROR" in out_m.stdout:
                    return (False, g, f"{tag} sample produced (ERROR node! S-expr: {out_m.stdout[:300]}")
                sexp_lens.append(f"{tag}={len(out_m.stdout)}B")

            return (True, g, f"v{g['abi_ver']} metal={tm_ms:5.1f}ms clang0={tc_ms:6.1f}ms  100% BIT-IDENTICAL ({', '.join(sexp_lens)})")

        passed = 0
        failed = 0
        print("\n=== Verifying ALL 25 Real Production Grammars (metal-tscc vs clang -O0) ===")
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(verify_one, enumerate(grammars)))

        for ok, g, msg in results:
            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1
            print(f"  [{status}] {g['fn_name']:30s} ({g['size']/1e6:5.2f}MB) {msg}")

        # 4. Fail-closed negative tests
        print("\n=== Fail-Closed Negative Tests ===")
        neg_files = [
            ("driver.c", DRIVER_C),
            ("tree-sitter-rust scanner.c", os.path.join(CARGO_REG, "tree-sitter-rust-0.24.2", "src", "scanner.c")),
            ("arbitrary C", None),
        ]
        arb_c = os.path.join(work, "arbitrary.c")
        with open(arb_c, "w") as fh:
            fh.write("int add(int a, int b) { return a + b; }\n")
        neg_files[2] = ("arbitrary.c", arb_c)

        neg_ok = True
        for label, nf in neg_files:
            out_o = os.path.join(work, f"neg_{label.replace(' ', '_')}.o")
            if os.path.exists(out_o):
                os.remove(out_o)
            r = run_cmd([METAL_TSCC, "-c", nf, "-o", out_o], check=False)
            wrote = os.path.exists(out_o)
            if r.returncode != 0 and not wrote:
                print(f"  [PASS] {label:28s} -> exited rc={r.returncode}, wrote_o=False ({r.stderr.strip()[:70]})")
            else:
                print(f"  [FAIL] {label:28s} -> rc={r.returncode}, wrote_o={wrote}")
                neg_ok = False

        print(f"\nSUMMARY: {passed}/{len(grammars)} real grammars PASSED, fail-closed={'PASS' if neg_ok else 'FAIL'}")
        if failed > 0 or not neg_ok:
            sys.exit(1)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
