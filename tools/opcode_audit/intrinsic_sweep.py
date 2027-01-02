# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Cross-arch `core::arch` and `core::intrinsics::simd` compile & object audit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_BISECT_DEPTH = 16
MAX_ISOLATED_FAILURES = 32
AARCH64_OBJDUMP_MATTR = (
    "+v9a,+sve2,+sve2-aes,+sve2-sm4,+sve2-sha3,+sve2-bitperm,"
    "+fullfp16,+fp16fml,+bf16,+i8mm,+f32mm,+f64mm,+sme,+sme2,"
    "+crypto,+dotprod,+lse,+mte,+flagm,+rand,+rcpc,+pauth,+cssc,+mops"
)

ALLOWED_UNSTABLE_FEATURES: frozenset[str] = frozenset(
    {
        "stdarch_aarch64_sve",
        "stdarch_aarch64_mte",
        "stdarch_aarch64_rand",
        "stdarch_aarch64_prefetch",
        "stdarch_neon_f16",
        "stdarch_neon_i8mm",
        "stdarch_neon_bf16",
        "stdarch_neon_dotprod",
        "stdarch_neon_sm4",
        "stdarch_arm_hints",
        "stdarch_arm_barrier",
        "stdarch_x86_avx512",
        "stdarch_x86_avx512_f16",
        "stdarch_x86_avx512_bf16",
        "stdarch_x86_avx512vp2intersect",
        "x86_amx_intrinsics",
        "simd_x86_clflushopt",
        "stdarch_x86_rtm",
        "movrs_target_feature",
    }
)


@dataclass(frozen=True)
class TierSpec:
    name: str
    arch: str
    kind: str  # "core_arch" | "simd_core"
    target: str
    rustc_flags: tuple[str, ...]
    extra_features: tuple[str, ...] = ()


TIERS: tuple[TierSpec, ...] = (
    TierSpec("arm64_neon_m1", "arm64", "core_arch", "aarch64-apple-darwin", ("-C", "target-cpu=apple-m1")),
    TierSpec("arm64_neon_m4", "arm64", "core_arch", "aarch64-apple-darwin", ("-C", "target-cpu=apple-m4")),
    TierSpec(
        "arm64_sve2",
        "arm64",
        "core_arch",
        "aarch64-unknown-linux-musl",
        (
            "-C",
            "target-cpu=neoverse-v2",
            "-C",
            "target-feature=+sve2,+sve2-aes,+sve2-sm4,+sve2-sha3,+sve2-bitperm,+f32mm,+f64mm",
        ),
        extra_features=(
            "sve", "sve2", "sve2-aes", "sve2-sm4", "sve2-sha3", "sve2-bitperm",
            "f32mm", "f64mm", "bf16", "i8mm", "fp16", "dotprod", "fcma", "rcpc", "rcpc2",
        ),
    ),
    TierSpec("x86_64_sse2", "x86_64", "core_arch", "x86_64-unknown-linux-musl", ("-C", "target-cpu=x86-64")),
    TierSpec("x86_64_v2", "x86_64", "core_arch", "x86_64-unknown-linux-musl", ("-C", "target-cpu=x86-64-v2")),
    TierSpec(
        "x86_64_avx1",
        "x86_64",
        "core_arch",
        "x86_64-unknown-linux-musl",
        ("-C", "target-cpu=x86-64-v2", "-C", "target-feature=+avx"),
    ),
    TierSpec("x86_64_v3", "x86_64", "core_arch", "x86_64-unknown-linux-musl", ("-C", "target-cpu=x86-64-v3")),
    TierSpec(
        "x86_64_v4",
        "x86_64",
        "core_arch",
        "x86_64-unknown-linux-musl",
        ("-C", "target-cpu=sapphirerapids"),
        extra_features=(
            "avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl", "avx512ifma",
            "avx512vbmi", "avx512vbmi2", "avx512vnni", "avx512bitalg", "avx512vpopcntdq",
            "avx512bf16", "avx512fp16", "vaes", "vpclmulqdq", "gfni", "aes", "pclmulqdq",
            "sha", "adx", "rdrand", "rdseed", "xsave", "xsavec", "xsaveopt", "xsaves",
            "clflushopt", "avxneconvert", "amx-tile", "amx-int8", "amx-bf16",
        ),
    ),
    TierSpec("simd_core_arm64", "arm64", "simd_core", "aarch64-apple-darwin", ("-C", "target-cpu=apple-m1")),
    TierSpec("simd_core_x86_64", "x86_64", "simd_core", "x86_64-unknown-linux-musl", ("-C", "target-cpu=x86-64-v3")),
)


@dataclass(frozen=True)
class ToolchainInfo:
    rustc: Path
    sysroot: Path
    rustc_version: str
    core_arch_src: Path
    plugin: Path
    core_lib: Path
    llvm_nm: Path | None
    llvm_objdump: Path | None
    base_env: dict[str, str]


@dataclass(frozen=True)
class IntrinsicDef:
    name: str
    target_features: tuple[str, ...]
    unstable_feature: str | None
    generics: tuple[tuple[str, str, str], ...]  # (kind: "const"|"type", name, ty)
    params: tuple[tuple[str, str], ...]  # (name, ty)
    ret_ty: str
    const_hints: dict[str, str]
    source_tag: str = ""


@dataclass(frozen=True)
class WrapperSpec:
    name: str
    code: str
    unstable_feature: str | None = None
    uses_f16: bool = False
    uses_adt_const: bool = False
    bucket: str = ""


def _real_user_home() -> Path:
    home = Path.home()
    if (home / ".rustup").is_dir():
        return home
    user = getpass.getuser()
    for base in ("/Users", "/home"):
        cand = Path(base) / user
        if (cand / ".rustup").is_dir():
            return cand
    return home


def _find_dylib(env_var: str, stem: str, search_dirs: list[Path]) -> Path | None:
    override = os.environ.get(env_var)
    if override:
        p = Path(override)
        if p.is_file():
            return p
    exts = (".dylib", ".so") if sys.platform == "darwin" else (".so", ".dylib")
    for d in search_dirs:
        if not d.is_dir():
            continue
        for ext in exts:
            cand = d / f"{stem}{ext}"
            if cand.is_file():
                return cand
        if d.name == "backend":
            for sub in sorted(d.iterdir(), reverse=True):
                if not sub.is_dir():
                    continue
                for ext in exts:
                    cand = sub / f"{stem}{ext}"
                    if cand.is_file():
                        return cand
    return None


def _find_llvm_tool(name: str, sysroot: Path) -> Path | None:
    for prefix in (Path("/opt/homebrew/opt/llvm/bin"), Path("/usr/local/opt/llvm/bin")):
        cand = prefix / name
        if cand.is_file():
            return cand
    found = shutil.which(name)
    if found:
        return Path(found)
    rustlib = sysroot / "lib" / "rustlib"
    if rustlib.is_dir():
        for cand in rustlib.glob(f"*/bin/{name}"):
            if cand.is_file():
                return cand
    return None


def discover_toolchain(repo_root: Path) -> ToolchainInfo:
    env = os.environ.copy()
    real_home = _real_user_home()
    rustup_home = Path(env.get("RUSTUP_HOME") or (real_home / ".rustup"))
    cargo_home = Path(env.get("CARGO_HOME") or (real_home / ".cargo"))
    if rustup_home.is_dir():
        env["RUSTUP_HOME"] = str(rustup_home)
    if cargo_home.is_dir():
        env["CARGO_HOME"] = str(cargo_home)

    rustc: Path | None = None
    tc_dir = rustup_home / "toolchains"
    if tc_dir.is_dir():
        for prefix in ("1.101.0-", "stable-"):
            for cand_dir in sorted(tc_dir.glob(f"{prefix}*")):
                cand = cand_dir / "bin" / "rustc"
                if cand.is_file():
                    rustc = cand
                    env["PATH"] = f"{cand.parent}{os.pathsep}{env.get('PATH', '')}"
                    break
            if rustc is not None:
                break
    if rustc is None:
        w = shutil.which("rustc", path=env.get("PATH"))
        if not w:
            raise RuntimeError("rustc not found in rustup toolchains or PATH")
        rustc = Path(w)

    sysroot_out = subprocess.check_output([str(rustc), "--print", "sysroot"], env=env, text=True).strip()
    version_out = subprocess.check_output([str(rustc), "--version"], env=env, text=True).strip()
    sysroot = Path(sysroot_out)
    core_arch_src = (
        sysroot / "lib" / "rustlib" / "src" / "rust" / "library" / "stdarch" / "crates" / "core_arch" / "src"
    )
    if not core_arch_src.is_dir():
        raise RuntimeError(f"rust-src core_arch directory missing: {core_arch_src}")

    user = getpass.getuser()
    search_dirs = [
        repo_root / "target" / "release",
        repo_root / "v2" / "target" / "release",
        repo_root / "v2" / "crates" / "wz-mir" / "target" / "release",
        real_home / ".whizzler" / "backend",
        Path("/Users") / user / ".whizzler" / "backend",
        Path("/home") / user / ".whizzler" / "backend",
    ]
    plugin = _find_dylib("WHIZZLER_BACKEND_PLUGIN", "librustc_codegen_whizzler_v2", search_dirs)
    if plugin is None:
        raise RuntimeError(f"librustc_codegen_whizzler_v2 not found in {search_dirs}")
    core_dirs = [plugin.parent, *search_dirs]
    core_lib = _find_dylib("WHIZZLER_CORE_LIB", "libwhizzler_core", core_dirs)
    if core_lib is None:
        raise RuntimeError(f"libwhizzler_core not found in {core_dirs}")

    return ToolchainInfo(
        rustc=rustc,
        sysroot=sysroot,
        rustc_version=version_out,
        core_arch_src=core_arch_src,
        plugin=plugin,
        core_lib=core_lib,
        llvm_nm=_find_llvm_tool("llvm-nm", sysroot),
        llvm_objdump=_find_llvm_tool("llvm-objdump", sysroot),
        base_env=env,
    )


def _target_installed(sysroot: Path, target: str) -> bool:
    lib_dir = sysroot / "lib" / "rustlib" / target / "lib"
    return lib_dir.is_dir() and any(lib_dir.glob("libcore*.rlib"))


def _query_tier_features(tc: ToolchainInfo, tier: TierSpec) -> set[str]:
    env = tc.base_env.copy()
    env["RUSTC_BOOTSTRAP"] = "1"
    proc = subprocess.run(
        [str(tc.rustc), "--print", "cfg", f"--target={tier.target}", *tier.rustc_flags],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    feats = set(re.findall(r'target_feature="([^"]+)"', proc.stdout))
    for i, tok in enumerate(tier.rustc_flags):
        val = ""
        if tok.startswith("target-feature="):
            val = tok.split("=", 1)[1]
        elif tok == "-C" and i + 1 < len(tier.rustc_flags) and tier.rustc_flags[i + 1].startswith("target-feature="):
            val = tier.rustc_flags[i + 1].split("=", 1)[1]
        for entry in val.split(","):
            entry = entry.strip()
            if entry.startswith("+"):
                f = entry[1:]
                feats.add(f)
                if f.startswith("sve2"):
                    feats.add("sve")
            elif entry.startswith("-"):
                feats.discard(entry[1:])
    feats.update(tier.extra_features)
    return feats


# ---------------------------------------------------------------------------
# stdarch parser
# ---------------------------------------------------------------------------

_PUB_FN_RE = re.compile(r"^pub\s+(?:const\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_CONST_GEN_RE = re.compile(r"^const\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+)$")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INT_LIT_RE = re.compile(r"^(?:0x[0-9a-fA-F_]+|0b[01_]+|0o[0-7_]+|\d[0-9_]*)$")
_SIMPLE_CONST_EXPR_RE = re.compile(r"^-?[A-Za-z0-9_:| \t]+$")


def _strip_line_code(line: str, block_depth: int) -> tuple[str, int]:
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if block_depth > 0:
            if line[i : i + 2] == "/*":
                block_depth += 1
                i += 2
            elif line[i : i + 2] == "*/":
                block_depth -= 1
                i += 2
            else:
                i += 1
            continue
        ch = line[i]
        if ch == "/" and i + 1 < n:
            nxt = line[i + 1]
            if nxt == "/":
                break
            if nxt == "*":
                block_depth += 1
                i += 2
                continue
        if ch == '"':
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                elif line[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "'":
            if i + 2 < n and line[i + 1] != "\\" and line[i + 2] == "'":
                i += 3
                continue
            if i + 3 < n and line[i + 1] == "\\" and line[i + 3] == "'":
                i += 4
                continue
        out.append(ch)
        i += 1
    return "".join(out), block_depth


def _extract_balanced(text: str, start: int, open_ch: str, close_ch: str) -> tuple[str, int] | None:
    if start >= len(text) or text[start] != open_ch:
        return None
    depth = 0
    in_str = False
    i = start
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start + 1 : i], i
        i += 1
    return None


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    d_paren = d_brack = d_angle = d_brace = 0
    in_str = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < len(text):
                cur.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
                cur.append(ch)
            elif ch == "(":
                d_paren += 1
                cur.append(ch)
            elif ch == ")":
                d_paren -= 1
                cur.append(ch)
            elif ch == "[":
                d_brack += 1
                cur.append(ch)
            elif ch == "]":
                d_brack -= 1
                cur.append(ch)
            elif ch == "<":
                d_angle += 1
                cur.append(ch)
            elif ch == ">":
                if d_angle > 0:
                    d_angle -= 1
                cur.append(ch)
            elif ch == "{":
                d_brace += 1
                cur.append(ch)
            elif ch == "}":
                d_brace -= 1
                cur.append(ch)
            elif ch == sep and d_paren == d_brack == d_angle == d_brace == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _cfg_active_for_arch(cond: str, arch: str) -> bool:
    c = " ".join(cond.split())
    if re.search(r"\b(test|doc|miri)\b", c):
        return False
    if 'target_env = "sgx"' in c or 'target_os = "windows"' in c or 'target_arch = "arm64ec"' in c:
        if "not(" not in c and "any(" not in c:
            return False
    if arch == "x86_64":
        if 'target_arch = "x86"' in c and 'target_arch = "x86_64"' not in c:
            return 'not(target_arch = "x86")' in c
        if 'not(target_arch = "x86_64")' in c:
            return False
    else:
        if 'target_arch = "arm"' in c and 'target_arch = "aarch64"' not in c:
            return 'not(target_arch = "arm")' in c
        if 'not(target_arch = "aarch64")' in c:
            return False
    return True


def _parse_attrs_and_hints(
    attrs: list[str], body_lines: list[str], arch: str
) -> tuple[bool, tuple[str, ...], str | None, dict[str, str]]:
    """Return (keep, target_features, unstable_feature, const_hints)."""
    feats: list[str] = []
    is_stable = False
    unstable_feat: str | None = None
    const_hints: dict[str, str] = {}

    for raw_attr in attrs:
        attr = " ".join(raw_attr.split())
        if attr.startswith("#[cfg("):
            inner = _extract_balanced(attr, 5, "(", ")")
            if inner and not _cfg_active_for_arch(inner[0], arch):
                return False, (), None, {}
            continue

        body_attr = attr
        if attr.startswith("#[cfg_attr("):
            inner = _extract_balanced(attr, 10, "(", ")")
            if not inner:
                continue
            parts = _split_top_level(inner[0])
            if len(parts) < 2:
                continue
            cond = parts[0]
            rest = ", ".join(parts[1:])
            if "assert_instr" in rest:
                m = re.search(r"assert_instr\s*\(", rest)
                if m:
                    ai = _extract_balanced(rest, m.end() - 1, "(", ")")
                    if ai:
                        for kv in _split_top_level(ai[0])[1:]:
                            if "=" in kv:
                                k, v = kv.split("=", 1)
                                k, v = k.strip(), v.strip().replace("crate::", "core::")
                                if _IDENT_RE.match(k) and _SIMPLE_CONST_EXPR_RE.match(v):
                                    const_hints.setdefault(k, v)
                continue
            if not _cfg_active_for_arch(cond, arch):
                continue
            body_attr = f"#[{rest}]"

        m_tf = re.search(r'target_feature\s*\(\s*enable\s*=\s*"([^"]+)"\s*\)', body_attr)
        if m_tf:
            for f in m_tf.group(1).split(","):
                f = f.strip()
                if f and f not in feats:
                    feats.append(f)
        if re.match(r"^#\[\s*stable\s*\(", body_attr):
            is_stable = True
        m_un = re.match(r'^#\[\s*unstable\s*\(\s*feature\s*=\s*"([^"]+)"', body_attr)
        if m_un:
            unstable_feat = m_un.group(1)

    if not is_stable:
        if unstable_feat not in ALLOWED_UNSTABLE_FEATURES:
            return False, (), None, {}
    else:
        unstable_feat = None

    body_text = "\n".join(body_lines)
    for m in re.finditer(r"static_assert_range!\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(-?\d+)\s*\.\.=", body_text):
        const_hints.setdefault(m.group(1), m.group(2))
    for m in re.finditer(
        r"static_assert!\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*==\s*(-?(?:0x[0-9a-fA-F]+|0b[01]+|\d+))\b",
        body_text,
    ):
        const_hints.setdefault(m.group(1), m.group(2))
    return True, tuple(feats), unstable_feat, const_hints


def _parse_fn_signature(sig: str) -> tuple[str, tuple[tuple[str, str, str], ...], tuple[tuple[str, str], ...], str] | None:
    m = _PUB_FN_RE.match(sig)
    if not m:
        return None
    name = m.group(1)
    pos = m.end()
    while pos < len(sig) and sig[pos].isspace():
        pos += 1

    generics: list[tuple[str, str, str]] = []
    if pos < len(sig) and sig[pos] == "<":
        ext = _extract_balanced(sig, pos, "<", ">")
        if not ext:
            return None
        gen_str, end_pos = ext
        pos = end_pos + 1
        for gp in _split_top_level(gen_str):
            cm = _CONST_GEN_RE.match(gp)
            if cm:
                generics.append(("const", cm.group(1), " ".join(cm.group(2).split())))
            elif _IDENT_RE.match(gp):
                generics.append(("type", gp, ""))
            else:
                return None
        while pos < len(sig) and sig[pos].isspace():
            pos += 1

    if pos >= len(sig) or sig[pos] != "(":
        return None
    pext = _extract_balanced(sig, pos, "(", ")")
    if not pext:
        return None
    params_str, end_pos = pext
    tail = sig[end_pos + 1 :].strip()
    if re.search(r"\bwhere\b", tail):
        return None
    ret_ty = ""
    if "->" in tail:
        ret_ty = " ".join(tail.split("->", 1)[1].split()).replace("crate::", "core::")
        if ret_ty == "()":
            ret_ty = ""
        elif "'" in ret_ty or "impl " in ret_ty or "dyn " in ret_ty:
            return None

    params: list[tuple[str, str]] = []
    for raw_p in _split_top_level(params_str):
        if ":" not in raw_p:
            return None
        pname, pty = raw_p.split(":", 1)
        pname = pname.strip().removeprefix("mut ").strip()
        if pname == "self":
            return None
        pty = " ".join(pty.split()).replace("crate::", "core::")
        if "'" in pty or "impl " in pty or "dyn " in pty:
            return None
        params.append((pname, pty))
    return name, tuple(generics), tuple(params), ret_ty


def _source_tag_for_file(core_arch_src: Path, rs_file: Path, arch: str) -> str:
    rel = rs_file.relative_to(core_arch_src)
    if arch == "arm64":
        if "sve2" in rel.parts:
            return "sve2"
        if "sve" in rel.parts:
            return "sve"
        if "neon" in rel.parts:
            return "neon"
    return rs_file.stem if rs_file.stem != "mod" else rs_file.parent.name


def _assign_bucket(arch: str, source_tag: str, name: str, uses_f16: bool) -> str:
    base = source_tag or "misc"
    if arch == "arm64":
        if base in ("neon", "sve", "sve2"):
            if "bf16" in name:
                return f"{base}_bf16"
            if uses_f16 or "_f16" in name:
                return f"{base}_f16"
        if base in ("sve", "sve2"):
            if name.endswith("_z"):
                return f"{base}_z"
            if name.endswith("_m"):
                return f"{base}_m"
            if name.endswith("_x"):
                return f"{base}_x"
            return f"{base}_other"
        return base
    if base.startswith("avx512"):
        if "_maskz_" in name:
            return f"{base}_maskz"
        if "_mask_" in name:
            return f"{base}_mask"
    return base


def _parse_core_arch_file(path: Path, arch: str, source_tag: str = "") -> list[IntrinsicDef]:
    out: list[IntrinsicDef] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    brace_depth = 0
    block_depth = 0
    pending_attrs: list[str] = []
    cur_attr: list[str] = []
    attr_brackets = 0
    collecting_sig = False
    sig_lines: list[str] = []
    sig_attrs: list[str] = []
    active_sig: str | None = None
    body_lines: list[str] = []

    def _finish_fn() -> None:
        nonlocal active_sig, body_lines, sig_attrs
        if active_sig is None:
            return
        parsed = _parse_fn_signature(active_sig)
        if parsed is not None:
            name, generics, params, ret_ty = parsed
            keep, feats, unstable, hints = _parse_attrs_and_hints(sig_attrs, body_lines, arch)
            if keep:
                out.append(IntrinsicDef(name, feats, unstable, generics, params, ret_ty, hints, source_tag))
        active_sig = None
        body_lines = []
        sig_attrs = []

    for raw in lines:
        cleaned, block_depth = _strip_line_code(raw, block_depth)
        s = cleaned.strip()

        if brace_depth > 0:
            if active_sig is not None and len(body_lines) < 24:
                body_lines.append(raw)
            brace_depth += cleaned.count("{") - cleaned.count("}")
            if brace_depth <= 0:
                brace_depth = 0
                _finish_fn()
            continue

        if collecting_sig:
            if "{" in cleaned:
                before, after = cleaned.split("{", 1)
                sig_lines.append(before.strip())
                active_sig = " ".join(x for x in sig_lines if x)
                collecting_sig = False
                sig_lines = []
                brace_depth = 1 + after.count("{") - after.count("}")
                if brace_depth <= 0:
                    brace_depth = 0
                    _finish_fn()
            elif ";" in cleaned:
                collecting_sig = False
                sig_lines = []
                sig_attrs = []
            else:
                sig_lines.append(s)
            continue

        if attr_brackets > 0:
            cur_attr.append(raw.strip())
            attr_brackets += cleaned.count("[") - cleaned.count("]")
            if attr_brackets <= 0:
                attr_brackets = 0
                pending_attrs.append(" ".join(cur_attr))
                cur_attr = []
            continue

        if not s:
            continue
        if s.startswith("#!["):
            continue
        if s.startswith("#["):
            cur_attr = [raw.strip()]
            attr_brackets = cleaned.count("[") - cleaned.count("]")
            if attr_brackets <= 0:
                attr_brackets = 0
                pending_attrs.append(" ".join(cur_attr))
                cur_attr = []
            continue

        if _PUB_FN_RE.match(s):
            sig_attrs = pending_attrs
            pending_attrs = []
            if "{" in cleaned:
                before, after = cleaned.split("{", 1)
                active_sig = before.strip()
                brace_depth = 1 + after.count("{") - after.count("}")
                if brace_depth <= 0:
                    brace_depth = 0
                    _finish_fn()
            elif ";" not in cleaned:
                collecting_sig = True
                sig_lines = [s]
            continue

        pending_attrs = []
        brace_depth = max(0, cleaned.count("{") - cleaned.count("}"))

    return out


def parse_core_arch_intrinsics(core_arch_src: Path, arch: str) -> list[IntrinsicDef]:
    subdirs = ("x86", "x86_64") if arch == "x86_64" else ("arm_shared", "aarch64")
    by_name: dict[str, IntrinsicDef] = {}
    for sub in subdirs:
        root = core_arch_src / sub
        if not root.is_dir():
            continue
        for rs_file in sorted(root.rglob("*.rs")):
            lname = rs_file.name.lower()
            if "test" in lname or lname in ("macros.rs", "cp15.rs"):
                continue
            source_tag = _source_tag_for_file(core_arch_src, rs_file, arch)
            for fn_def in _parse_core_arch_file(rs_file, arch, source_tag):
                by_name[fn_def.name] = fn_def
    return [by_name[k] for k in sorted(by_name)]


# ---------------------------------------------------------------------------
# Wrapper & crate generation
# ---------------------------------------------------------------------------

def _format_const_arg(val: str) -> str:
    v = val.strip()
    if _INT_LIT_RE.match(v):
        return v
    return "{ " + v + " }"


def _choose_const_value(fn_def: IntrinsicDef, pname: str, pty: str) -> str:
    if pname in fn_def.const_hints:
        return fn_def.const_hints[pname]
    if pty == "svpattern":
        return "svpattern::SV_ALL"
    if pty == "svprfop":
        return "svprfop::SV_PLDL1KEEP"
    if pty == "bool":
        return "false"
    up = pname.upper()
    if up in ("ROUNDING", "SAE"):
        return "8"
    if up == "SCALE":
        return "1"
    if up in ("N", "SHIFT", "IMM") and any(
        k in fn_def.name for k in ("shr", "shl", "sri", "sli", "sra", "rsra", "cvt_n")
    ):
        return "1"
    return "0"


def _sub_type_params(ty: str, type_params: set[str]) -> str:
    for tp in type_params:
        ty = re.sub(rf"\b{re.escape(tp)}\b", "u8", ty)
    return ty


def _build_core_arch_wrapper(fn_def: IntrinsicDef, arch: str) -> WrapperSpec:
    type_params = {gname for gkind, gname, _ in fn_def.generics if gkind == "type"}
    turbo: list[str] = []
    uses_adt = False
    for gkind, gname, gty in fn_def.generics:
        if gkind == "type":
            turbo.append("u8")
        else:
            val = _choose_const_value(fn_def, gname, gty)
            if gty in ("svpattern", "svprfop") or "svpattern" in val or "svprfop" in val:
                uses_adt = True
            turbo.append(_format_const_arg(val))

    wrap_params: list[str] = []
    call_args: list[str] = []
    needs_buf = False
    needs_tile_buf = False
    for idx, (_, raw_ty) in enumerate(fn_def.params):
        pty = _sub_type_params(raw_ty, type_params)
        if "__tile1024i" in pty:
            needs_tile_buf = True
        if pty.startswith("*const "):
            needs_buf = True
            call_args.append("_buf.0.as_ptr() as *const _")
        elif pty.startswith("*mut "):
            needs_buf = True
            call_args.append("_buf.0.as_mut_ptr() as *mut _")
        elif pty in ("Ordering", "core::sync::atomic::Ordering"):
            call_args.append("Ordering::SeqCst")
        elif pty == "svpattern":
            call_args.append("svpattern::SV_ALL")
        elif pty == "svprfop":
            call_args.append("svprfop::SV_PLDL1KEEP")
        else:
            wrap_params.append(f"a{idx}: {pty}")
            call_args.append(f"a{idx}")

    ret_ty = _sub_type_params(fn_def.ret_ty, type_params)
    ret_sig = f" -> {ret_ty}" if ret_ty else ""
    turbo_str = f"::<{', '.join(turbo)}>" if turbo else ""
    call_expr = f"{fn_def.name}{turbo_str}({', '.join(call_args)})"

    body_parts: list[str] = []
    if needs_buf:
        buf_ctor = "_TileBuf([0u8; 1024])" if needs_tile_buf else "_Buf([0u8; 64])"
        body_parts.append(f"let mut _buf = {buf_ctor};")
    if ret_ty == "!":
        body_parts.append(f"unsafe {{ {call_expr} }}")
    elif ret_ty:
        body_parts.append(f"let _r = unsafe {{ {call_expr} }};")
        if needs_buf:
            body_parts.append("core::hint::black_box(&_buf);")
        body_parts.append("_r")
    else:
        body_parts.append(f"unsafe {{ {call_expr} }};")
        if needs_buf:
            body_parts.append("core::hint::black_box(&_buf);")

    sig_line = f"pub unsafe fn wz_wrap_{fn_def.name}({', '.join(wrap_params)}){ret_sig}"
    code = f"#[no_mangle]\n#[inline(never)]\n{sig_line} {{ {' '.join(body_parts)} }}"
    uses_f16 = bool(re.search(r"\bf16\b", code))
    bucket = _assign_bucket(arch, fn_def.source_tag, fn_def.name, uses_f16)
    return WrapperSpec(fn_def.name, code, fn_def.unstable_feature, uses_f16, uses_adt, bucket)


def _build_simd_core_wrappers() -> list[WrapperSpec]:
    items: list[tuple[str, str, str, str]] = []  # (name, params, ret, expr)

    def add(name: str, params: str, ret: str, expr: str) -> None:
        items.append((name, params, ret, expr))

    for op in ("simd_add", "simd_sub", "simd_mul", "simd_div", "simd_rem"):
        for ty in ("I8x16", "I16x8", "I32x4", "U32x4", "I64x2", "F32x4", "F64x2", "I32x8", "F32x8"):
            add(f"{op}_{ty.lower()}", f"a: {ty}, b: {ty}", ty, f"{op}(a, b)")
    for op in ("simd_and", "simd_or", "simd_xor", "simd_shl", "simd_shr"):
        for ty in ("I8x16", "I16x8", "I32x4", "U32x4", "I64x2", "I32x8"):
            add(f"{op}_{ty.lower()}", f"a: {ty}, b: {ty}", ty, f"{op}(a, b)")
    for op in ("simd_saturating_add", "simd_saturating_sub"):
        for ty in ("I8x16", "U8x16", "I16x8", "U16x8", "I32x4", "U32x4"):
            add(f"{op}_{ty.lower()}", f"a: {ty}, b: {ty}", ty, f"{op}(a, b)")
    for op in ("simd_eq", "simd_ne", "simd_lt", "simd_le", "simd_gt", "simd_ge"):
        for ty, rty in (("I32x4", "I32x4"), ("U32x4", "I32x4"), ("F32x4", "I32x4"), ("F64x2", "I64x2")):
            add(f"{op}_{ty.lower()}", f"a: {ty}, b: {ty}", rty, f"{op}(a, b)")
    for ty in ("I32x4", "F32x4", "F64x2"):
        add(f"simd_neg_{ty.lower()}", f"a: {ty}", ty, "simd_neg(a)")
    for op in (
        "simd_fabs", "simd_fsqrt", "simd_ceil", "simd_floor", "simd_trunc", "simd_round",
        "simd_round_ties_even", "simd_fsin", "simd_fcos", "simd_fexp", "simd_fexp2",
        "simd_flog", "simd_flog2", "simd_flog10",
    ):
        for ty in ("F32x4", "F64x2"):
            add(f"{op}_{ty.lower()}", f"a: {ty}", ty, f"{op}(a)")
    for op in ("simd_ctlz", "simd_cttz", "simd_ctpop", "simd_bswap", "simd_bitreverse"):
        for ty in ("U16x8", "U32x4", "U64x2"):
            add(f"{op}_{ty.lower()}", f"a: {ty}", ty, f"{op}(a)")
    for op in ("simd_minimum_number_nsz", "simd_maximum_number_nsz"):
        for ty in ("F32x4", "F64x2"):
            add(f"{op}_{ty.lower()}", f"a: {ty}, b: {ty}", ty, f"{op}(a, b)")
    for op in ("simd_fma", "simd_relaxed_fma"):
        for ty in ("F32x4", "F64x2"):
            add(f"{op}_{ty.lower()}", f"a: {ty}, b: {ty}, c: {ty}", ty, f"{op}(a, b, c)")
    for op in ("simd_funnel_shl", "simd_funnel_shr"):
        for ty in ("U32x4", "U64x2"):
            add(f"{op}_{ty.lower()}", f"a: {ty}, b: {ty}, s: {ty}", ty, f"{op}(a, b, s)")
    add("simd_carryless_mul_u64x2", "a: U64x2, b: U64x2", "U64x2", "simd_carryless_mul(a, b)")
    for ty, el in (("I8x16", "i8"), ("I32x4", "i32"), ("I64x2", "i64"), ("F32x4", "f32")):
        add(f"simd_splat_{ty.lower()}", f"v: {el}", ty, "simd_splat(v)")
    for ty, el in (("I32x4", "i32"), ("F32x4", "f32")):
        add(f"simd_extract_{ty.lower()}", f"a: {ty}", el, "simd_extract(a, 1)")
        add(f"simd_extract_dyn_{ty.lower()}", f"a: {ty}, i: u32", el, "simd_extract_dyn(a, i)")
        add(f"simd_insert_{ty.lower()}", f"a: {ty}, v: {el}", ty, "simd_insert(a, 1, v)")
        add(f"simd_insert_dyn_{ty.lower()}", f"a: {ty}, i: u32, v: {el}", ty, "simd_insert_dyn(a, i, v)")
        add(f"simd_shuffle_{ty.lower()}", f"a: {ty}, b: {ty}", ty, "simd_shuffle(a, b, const { Idx4([0, 5, 2, 7]) })")
        add(f"simd_select_{ty.lower()}", f"m: I32x4, a: {ty}, b: {ty}", ty, "simd_select(m, a, b)")
        add(f"simd_select_bitmask_{ty.lower()}", f"m: u8, a: {ty}, b: {ty}", ty, "simd_select_bitmask(m, a, b)")
    add("simd_bitmask_i32x4", "a: I32x4", "u8", "simd_bitmask(a)")
    add("simd_bitmask_i8x16", "a: I8x16", "u16", "simd_bitmask(a)")
    for ty, el in (("I32x4", "i32"), ("F32x4", "f32"), ("F64x2", "f64")):
        add(f"simd_reduce_add_ordered_{ty.lower()}", f"a: {ty}, init: {el}", el, "simd_reduce_add_ordered(a, init)")
        add(f"simd_reduce_add_unordered_{ty.lower()}", f"a: {ty}", el, "simd_reduce_add_unordered(a)")
        add(f"simd_reduce_mul_ordered_{ty.lower()}", f"a: {ty}, init: {el}", el, "simd_reduce_mul_ordered(a, init)")
        add(f"simd_reduce_mul_unordered_{ty.lower()}", f"a: {ty}", el, "simd_reduce_mul_unordered(a)")
    for op in ("simd_reduce_and", "simd_reduce_or", "simd_reduce_xor", "simd_reduce_min", "simd_reduce_max"):
        for ty, el in (("I32x4", "i32"), ("U32x4", "u32")):
            add(f"{op}_{ty.lower()}", f"a: {ty}", el, f"{op}(a)")
    add("simd_reduce_all_i32x4", "a: I32x4", "bool", "simd_reduce_all(a)")
    add("simd_reduce_any_i32x4", "a: I32x4", "bool", "simd_reduce_any(a)")
    add("simd_cast_i32x4_f32x4", "a: I32x4", "F32x4", "simd_cast(a)")
    add("simd_cast_f32x4_i32x4", "a: F32x4", "I32x4", "simd_cast(a)")
    add("simd_as_f32x4_i32x4", "a: F32x4", "I32x4", "simd_as(a)")
    add("simd_cast_ptr_4", "p: Ptr4", "PtrU8x4", "simd_cast_ptr(p)")
    add("simd_expose_provenance_4", "p: Ptr4", "Usize4", "simd_expose_provenance(p)")
    add("simd_with_exposed_provenance_4", "a: Usize4", "Ptr4", "simd_with_exposed_provenance(a)")
    add("simd_arith_offset_4", "p: Ptr4, o: Isize4", "Ptr4", "simd_arith_offset(p, o)")
    add("simd_gather_i32x4", "v: I32x4, p: Ptr4, m: I32x4", "I32x4", "simd_gather(v, p, m)")
    add("simd_scatter_i32x4", "v: I32x4, p: MutPtr4, m: I32x4", "", "simd_scatter(v, p, m)")
    add(
        "simd_masked_load_elem",
        "m: I32x4, p: *const i32, v: I32x4",
        "I32x4",
        "simd_masked_load::<I32x4, *const i32, I32x4, { SimdAlign::Element }>(m, p, v)",
    )
    add(
        "simd_masked_load_unaligned",
        "m: I32x4, p: *const i32, v: I32x4",
        "I32x4",
        "simd_masked_load::<I32x4, *const i32, I32x4, { SimdAlign::Unaligned }>(m, p, v)",
    )
    add(
        "simd_masked_store_elem",
        "m: I32x4, p: *mut i32, v: I32x4",
        "",
        "simd_masked_store::<I32x4, *mut i32, I32x4, { SimdAlign::Element }>(m, p, v)",
    )
    add(
        "simd_masked_store_unaligned",
        "m: I32x4, p: *mut i32, v: I32x4",
        "",
        "simd_masked_store::<I32x4, *mut i32, I32x4, { SimdAlign::Unaligned }>(m, p, v)",
    )

    wrappers: list[WrapperSpec] = []
    for name, params, ret, expr in sorted(items, key=lambda x: x[0]):
        ret_sig = f" -> {ret}" if ret else ""
        semi = "" if ret else ";"
        code = f"#[no_mangle]\n#[inline(never)]\npub unsafe fn wz_wrap_{name}({params}){ret_sig} {{ unsafe {{ {expr} }}{semi} }}"
        wrappers.append(WrapperSpec(name, code, uses_adt_const=True, bucket="simd_core"))
    return wrappers


def _render_crate(
    tier: TierSpec,
    wrappers: list[WrapperSpec],
    disabled_features: set[str] | None = None,
) -> tuple[str, dict[int, str]]:
    disabled = disabled_features or set()
    feats: set[str] = set()
    if tier.kind == "simd_core":
        feats.update({"core_intrinsics", "repr_simd", "adt_const_params"})
    else:
        for w in wrappers:
            if w.unstable_feature:
                feats.add(w.unstable_feature)
            if w.uses_f16:
                feats.add("f16")
            if w.uses_adt_const:
                feats.add("adt_const_params")
    feats -= disabled

    lines: list[str] = ["#![no_std]", "#![allow(warnings)]"]
    for f in sorted(feats):
        lines.append(f"#![feature({f})]")
    if tier.kind == "simd_core":
        lines.extend(
            [
                "use core::intrinsics::simd::*;",
                "macro_rules! v { ($n:ident, $t:ty, $k:expr) => { #[repr(simd)] #[derive(Copy, Clone)] pub struct $n([$t; $k]); }; }",
                "v!(I8x16, i8, 16); v!(U8x16, u8, 16); v!(I16x8, i16, 8); v!(U16x8, u16, 8);",
                "v!(I32x4, i32, 4); v!(U32x4, u32, 4); v!(I64x2, i64, 2); v!(U64x2, u64, 2);",
                "v!(F32x4, f32, 4); v!(F64x2, f64, 2); v!(I32x8, i32, 8); v!(F32x8, f32, 8);",
                "v!(Idx4, u32, 4); v!(Ptr4, *const i32, 4); v!(MutPtr4, *mut i32, 4);",
                "v!(PtrU8x4, *const u8, 4); v!(Usize4, usize, 4); v!(Isize4, isize, 4);",
            ]
        )
    else:
        arch_mod = "x86_64" if tier.arch == "x86_64" else "aarch64"
        lines.extend(
            [
                f"use core::arch::{arch_mod}::*;",
                "use core::ffi::c_void;",
                "use core::sync::atomic::Ordering;",
                "#[repr(align(64))] struct _Buf([u8; 64]);",
                "#[repr(align(64))] struct _TileBuf([u8; 1024]);",
            ]
        )
        if tier.arch == "arm64":
            lines.append("type p8 = u8; type p16 = u16; type p64 = u64; type p128 = u128;")

    line_to_fn: dict[int, str] = {}
    for w in wrappers:
        for wline in w.code.splitlines():
            lines.append(wline)
            line_to_fn[len(lines)] = w.name
    return "\n".join(lines) + "\n", line_to_fn


# ---------------------------------------------------------------------------
# Stock-rustc cached filter, Whizzler strict compile + bisect, object check
# ---------------------------------------------------------------------------

def _candidates_hash(tier: TierSpec, wrappers: list[WrapperSpec]) -> str:
    h = hashlib.sha256()
    h.update(f"{tier.name}|{tier.target}|{' '.join(tier.rustc_flags)}".encode())
    for w in wrappers:
        h.update(b"\0")
        h.update(w.code.encode())
    return h.hexdigest()[:16]


def _filter_valid_wrappers(
    tc: ToolchainInfo,
    tier: TierSpec,
    candidates: list[WrapperSpec],
    work_dir: Path,
) -> tuple[list[WrapperSpec], set[str], str | None]:
    cache_path = work_dir / f"{tier.name}_valid_fns.json"
    cand_hash = _candidates_hash(tier, candidates)
    by_name = {w.name: w for w in candidates}

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("rustc_version") == tc.rustc_version
                and cached.get("candidate_hash") == cand_hash
                and isinstance(cached.get("valid_fns"), list)
            ):
                disabled = set(cached.get("disabled_features", []))
                valid = [by_name[n] for n in cached["valid_fns"] if n in by_name]
                return valid, disabled, None
        except (OSError, ValueError):
            pass

    active = list(candidates)
    disabled_feats: set[str] = set()
    rs_path = work_dir / f"{tier.name}_filter.rs"
    rmeta_path = work_dir / f"{tier.name}_filter.rmeta"
    env = tc.base_env.copy()
    env["RUSTC_BOOTSTRAP"] = "1"
    line_err_re = re.compile(rf"{re.escape(rs_path.name)}:(\d+):\d+:\s*error\b")
    unk_feat_re = re.compile(r"error\[E0635\]: unknown feature `([^`]+)`")

    last_err = ""
    for _ in range(5):
        if not active:
            break
        src, line_to_fn = _render_crate(tier, active, disabled_feats)
        rs_path.write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [
                str(tc.rustc),
                "--edition=2021",
                "--crate-type=lib",
                "--emit=metadata",
                "--error-format=short",
                f"--crate-name={tier.name}_flt",
                f"--target={tier.target}",
                *tier.rustc_flags,
                "-o",
                str(rmeta_path),
                str(rs_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            rmeta_path.unlink(missing_ok=True)
            rs_path.unlink(missing_ok=True)
            payload = {
                "rustc_version": tc.rustc_version,
                "candidate_hash": cand_hash,
                "disabled_features": sorted(disabled_feats),
                "valid_fns": [w.name for w in active],
            }
            tmp_cache = work_dir / f".{tier.name}_valid_fns.tmp"
            tmp_cache.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_cache, cache_path)
            return active, disabled_feats, None

        last_err = proc.stderr[-1200:]
        bad_feats = set(unk_feat_re.findall(proc.stderr))
        bad_fns = {line_to_fn[int(m.group(1))] for m in line_err_re.finditer(proc.stderr) if int(m.group(1)) in line_to_fn}
        if not bad_feats and not bad_fns:
            break
        disabled_feats |= bad_feats
        if bad_fns:
            active = [w for w in active if w.name not in bad_fns]

    rmeta_path.unlink(missing_ok=True)
    return [], disabled_feats, f"stock rustc filter failed: {last_err}"


def _whizzler_compile(
    tc: ToolchainInfo,
    tier: TierSpec,
    opt_level: int,
    wrappers: list[WrapperSpec],
    disabled_feats: set[str],
    rs_path: Path,
    obj_dir: Path,
    cgu: int = 16,
) -> tuple[bool, str, dict[int, str], list[Path]]:
    src, line_to_fn = _render_crate(tier, wrappers, disabled_feats)
    rs_path.write_text(src, encoding="utf-8")
    if obj_dir.exists():
        shutil.rmtree(obj_dir)
    obj_dir.mkdir(parents=True, exist_ok=True)

    env = tc.base_env.copy()
    env["RUSTC_BOOTSTRAP"] = "1"
    env["WHIZZLER_STRICT"] = "1"
    env["WHIZZLER_FALLBACK"] = "forbid"
    env["WHIZZLER_VERIFY_IR"] = "1"
    env["WHIZZLER_CORE_LIB"] = str(tc.core_lib)

    proc = subprocess.run(
        [
            str(tc.rustc),
            "--edition=2021",
            "--crate-type=lib",
            "--emit=obj",
            "-C",
            f"codegen-units={cgu}",
            "-C",
            f"opt-level={opt_level}",
            f"-Zcodegen-backend={tc.plugin}",
            f"--crate-name={tier.name}_o{opt_level}",
            f"--target={tier.target}",
            *tier.rustc_flags,
            "--out-dir",
            str(obj_dir),
            str(rs_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    objs = sorted(obj_dir.glob("*.o"))
    return proc.returncode == 0 and bool(objs), proc.stderr, line_to_fn, objs


def _stock_rejects_const_eval(
    tc: ToolchainInfo,
    tier: TierSpec,
    w: WrapperSpec,
    disabled_feats: set[str],
    scratch_dir: Path,
) -> bool:
    rs_path = scratch_dir / f"e0080_{w.name}.rs"
    out_dir = scratch_dir / f"e0080_{w.name}_obj"
    out_dir.mkdir(parents=True, exist_ok=True)
    src, _ = _render_crate(tier, [w], disabled_feats)
    rs_path.write_text(src, encoding="utf-8")
    env = tc.base_env.copy()
    env["RUSTC_BOOTSTRAP"] = "1"
    proc = subprocess.run(
        [
            str(tc.rustc),
            "--edition=2021",
            "--crate-type=lib",
            "--emit=obj",
            "-C",
            "codegen-units=1",
            "-C",
            "opt-level=0",
            f"--target={tier.target}",
            *tier.rustc_flags,
            "--out-dir",
            str(out_dir),
            str(rs_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    shutil.rmtree(out_dir, ignore_errors=True)
    rs_path.unlink(missing_ok=True)
    return proc.returncode != 0


def _bisect_bucket(
    tc: ToolchainInfo,
    tier: TierSpec,
    opt_level: int,
    wrappers: list[WrapperSpec],
    disabled_feats: set[str],
    scratch_dir: Path,
    initial_stderr: str,
    initial_line_map: dict[int, str],
) -> tuple[list[WrapperSpec], list[str], list[str], bool]:
    """Bisect one homogeneous bucket.

    Returns `(passing_wrappers, failed_names, stock_pruned_names, bucket_overflow)`.
    If failures exceed `MAX_ISOLATED_FAILURES` or `MAX_BISECT_DEPTH`, `bucket_overflow`
    is True and the caller records the entire bucket cleanly as `@bucket:<name>`.
    """
    passed: list[WrapperSpec] = []
    failed: list[str] = []
    stock_pruned: list[str] = []
    overflow = False
    probe_idx = 0

    def run_probe(items: list[WrapperSpec]) -> tuple[bool, str]:
        nonlocal probe_idx
        probe_idx += 1
        cgu = 16 if len(items) >= 64 else 1
        ok, err, _, _ = _whizzler_compile(
            tc,
            tier,
            opt_level,
            items,
            disabled_feats,
            scratch_dir / f"p{probe_idx}.rs",
            scratch_dir / f"p{probe_idx}_obj",
            cgu=cgu,
        )
        shutil.rmtree(scratch_dir / f"p{probe_idx}_obj", ignore_errors=True)
        (scratch_dir / f"p{probe_idx}.rs").unlink(missing_ok=True)
        return ok, err

    def bisect_slice(items: list[WrapperSpec], depth: int, known_fail_err: str | None = None) -> None:
        nonlocal overflow
        if not items or overflow:
            return
        if known_fail_err is None:
            ok, err = run_probe(items)
            if ok:
                passed.extend(items)
                return
        else:
            err = known_fail_err

        if len(items) == 1:
            w = items[0]
            if "error[E0080]" in err and _stock_rejects_const_eval(tc, tier, w, disabled_feats, scratch_dir):
                stock_pruned.append(w.name)
            else:
                failed.append(w.name)
                if len(failed) >= MAX_ISOLATED_FAILURES:
                    overflow = True
            return

        if depth >= MAX_BISECT_DEPTH or len(failed) >= MAX_ISOLATED_FAILURES:
            overflow = True
            return

        mid = len(items) // 2
        bisect_slice(items[:mid], depth + 1)
        if not overflow:
            bisect_slice(items[mid:], depth + 1)

    # Fast path: peel any wrapper explicitly named in the initial error before full bisect.
    by_name = {w.name: w for w in wrappers}
    hinted_names = {
        m.group(1) for m in re.finditer(r"\bwz_wrap_([A-Za-z0-9_]+)\b", initial_stderr) if m.group(1) in by_name
    }
    for m in re.finditer(r":(\d+):\d+", initial_stderr):
        ln = int(m.group(1))
        if ln in initial_line_map and initial_line_map[ln] in by_name:
            hinted_names.add(initial_line_map[ln])

    remaining = wrappers
    if 0 < len(hinted_names) <= MAX_ISOLATED_FAILURES:
        rest = [w for w in wrappers if w.name not in hinted_names]
        for hname in sorted(hinted_names):
            if overflow:
                break
            bisect_slice([by_name[hname]], 0)
        if overflow:
            return [], [], sorted(set(stock_pruned)), True
        if rest:
            ok, err = run_probe(rest)
            if ok:
                passed.extend(rest)
                return passed, sorted(set(failed)), sorted(set(stock_pruned)), False
            remaining = rest
            initial_stderr = err
        else:
            return passed, sorted(set(failed)), sorted(set(stock_pruned)), False

    bisect_slice(remaining, 0, known_fail_err=initial_stderr)
    if overflow:
        return [], [], sorted(set(stock_pruned)), True
    return passed, sorted(set(failed)), sorted(set(stock_pruned)), False


def _isolate_by_bucket(
    tc: ToolchainInfo,
    tier: TierSpec,
    opt_level: int,
    wrappers: list[WrapperSpec],
    disabled_feats: set[str],
    scratch_dir: Path,
) -> tuple[list[WrapperSpec], list[str], list[str], list[str]]:
    """Probe each bucket independently; bisect only failing buckets.

    Returns `(passing_wrappers, failed_fn_names, failed_bucket_names, stock_pruned_names)`.
    """
    by_bucket: dict[str, list[WrapperSpec]] = {}
    for w in wrappers:
        by_bucket.setdefault(w.bucket or "misc", []).append(w)

    passing: list[WrapperSpec] = []
    failed_fns: list[str] = []
    failed_buckets: list[str] = []
    stock_pruned: list[str] = []

    for bidx, bname in enumerate(sorted(by_bucket)):
        items = by_bucket[bname]
        b_rs = scratch_dir / f"b{bidx}.rs"
        b_obj = scratch_dir / f"b{bidx}_obj"
        cgu = 16 if len(items) >= 64 else 1
        ok, err, line_map, _ = _whizzler_compile(
            tc, tier, opt_level, items, disabled_feats, b_rs, b_obj, cgu=cgu
        )
        shutil.rmtree(b_obj, ignore_errors=True)
        b_rs.unlink(missing_ok=True)
        if ok:
            passing.extend(items)
            continue

        b_scratch = scratch_dir / f"b{bidx}_bisect"
        b_scratch.mkdir(parents=True, exist_ok=True)
        try:
            b_pass, b_fail, b_pruned, overflow = _bisect_bucket(
                tc, tier, opt_level, items, disabled_feats, b_scratch, err, line_map
            )
        finally:
            shutil.rmtree(b_scratch, ignore_errors=True)
        stock_pruned.extend(b_pruned)
        if overflow:
            failed_buckets.append(bname)
        else:
            passing.extend(b_pass)
            failed_fns.extend(b_fail)

    return passing, sorted(set(failed_fns)), sorted(set(failed_buckets)), sorted(set(stock_pruned))


def _verify_objects(
    tc: ToolchainInfo, tier: TierSpec, obj_files: list[Path]
) -> tuple[list[str], list[str], list[str]]:
    """Verify `.o` files via `llvm-nm -u` and `llvm-objdump -d`.

    Returns `(undef_llvm_syms, invalid_disasm, tool_errors)`.
    """
    undef_llvm: set[str] = set()
    invalid_disasm: list[str] = []
    tool_errors: list[str] = []
    if not obj_files:
        return [], [], []
    str_objs = [str(p) for p in obj_files]

    if tc.llvm_nm is None:
        tool_errors.append("llvm-nm not found; cannot verify absence of undefined llvm.* symbols")
    else:
        proc = subprocess.run([str(tc.llvm_nm), "-u", *str_objs], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-400:]
            tool_errors.append(f"llvm-nm -u exited {proc.returncode}: {detail}")
        else:
            for line in proc.stdout.splitlines():
                s = line.strip()
                if not s or s.endswith(":"):
                    continue
                sym = s.split()[-1]
                if sym.startswith(("llvm.", "_llvm.")):
                    undef_llvm.add(sym)

    if tc.llvm_objdump is None:
        tool_errors.append("llvm-objdump not found; cannot verify emitted machine code")
    else:
        cmd = [str(tc.llvm_objdump), "-d"]
        if tier.arch == "arm64":
            cmd.append(f"--mattr={AARCH64_OBJDUMP_MATTR}")
        cmd.extend(str_objs)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-400:]
            tool_errors.append(f"llvm-objdump -d exited {proc.returncode}: {detail}")
        else:
            sym_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:")
            inst_re = re.compile(r"^\s*([0-9a-fA-F]+):\s")
            bad_re = re.compile(r"<unknown>|(?<!\w)\.(?:word|inst)\b")
            # Match real function terminators including tail calls (`jmp <sym>` / `b <sym>` /
            # indirect `jmpq *%reg` / `br xN`) and noreturn cold calls (`bl <sym>` / `call <sym>`),
            # while ignoring garbage negative-offset targets decoded from trailing data pools.
            if tier.arch == "arm64":
                term_re = re.compile(
                    r"\t(?:ret\b|brk\b|udf\b|br\s+x\d+\b|bl?\s+0x[0-9a-fA-F]+\s+<[^>]+>)"
                )
                ldr_pool_re = re.compile(r"\tldr\s+[a-z]\d+,\s*0x([0-9a-fA-F]+)\s+<([^>+]+)\+0x")
            else:
                term_re = re.compile(
                    r"\t(?:retq?\b|ud2\b|jmpq?\s+\*%r|(?:jmpq?|callq?)\s+0x[0-9a-fA-F]+\s+<[^>]+>)"
                )
                ldr_pool_re = None

            cur_fn = ""
            fn_entries: list[tuple[int, str, bool]] = []  # (addr, line, after_zero_pad)
            saw_zero_pad = False

            def flush_fn() -> None:
                if not fn_entries or len(invalid_disasm) >= 64:
                    return
                # Whizzler emits trailing in-.text literal pools (ARM64, loaded via
                # forward PC-relative `ldr` after `ret`) and switch jump tables (x86-64,
                # after `ud2`/`retq`/`jmp`). Scan forward in a single pass so literal-pool
                # bytes can never alter `min_pool_addr` backward into executable code.
                min_pool_addr: int | None = None
                code_lines: list[str] = []
                saw_term = False
                for addr, ln, zero_pad in fn_entries:
                    if min_pool_addr is not None and addr >= min_pool_addr:
                        break
                    if zero_pad and saw_term:
                        break
                    if ldr_pool_re is not None:
                        pm = ldr_pool_re.search(ln)
                        if pm and pm.group(2) == cur_fn:
                            target_addr = int(pm.group(1), 16)
                            if target_addr > addr and (
                                min_pool_addr is None or target_addr < min_pool_addr
                            ):
                                min_pool_addr = target_addr
                    code_lines.append(ln)
                    if "+0xffffffff" not in ln and term_re.search(ln):
                        saw_term = True

                last_term = -1
                for idx, ln in enumerate(code_lines):
                    if "+0xffffffff" not in ln and term_re.search(ln):
                        last_term = idx
                scan_end = last_term if last_term >= 0 else len(code_lines)
                for ln in code_lines[:scan_end]:
                    if bad_re.search(ln):
                        invalid_disasm.append(f"{cur_fn}: {ln.strip()}" if cur_fn else ln.strip())
                        if len(invalid_disasm) >= 64:
                            break

            for line in proc.stdout.splitlines():
                sm = sym_re.match(line)
                if sm:
                    flush_fn()
                    cur_fn = sm.group(1)
                    fn_entries = []
                    saw_zero_pad = False
                    continue
                if line.strip() == "...":
                    saw_zero_pad = True
                    continue
                im = inst_re.match(line)
                if im:
                    fn_entries.append((int(im.group(1), 16), line, saw_zero_pad))
                    saw_zero_pad = False
            flush_fn()

    return sorted(undef_llvm), invalid_disasm, tool_errors


def _probe_allowlisted_gaps(
    tc: ToolchainInfo,
    tier: TierSpec,
    opt_level: int,
    valid: list[WrapperSpec],
    allow_buckets: set[str],
    explicit_allow: set[str],
    disabled_feats: set[str],
    probe_dir: Path,
) -> tuple[list[WrapperSpec], list[str], list[str], list[Path]]:
    """Re-check allowlisted buckets/functions on default runs so newly fixed items surface.

    Returns `(newly_passing_wrappers, still_failed_fns, still_failed_buckets, extra_objs)`.
    """
    newly_passing: list[WrapperSpec] = []
    still_failed_fns: list[str] = []
    still_failed_buckets: list[str] = []
    extra_objs: list[Path] = []
    idx = 0

    for bname in sorted(allow_buckets):
        b_items = [w for w in valid if w.bucket == bname]
        if not b_items:
            continue
        idx += 1
        rs_p = probe_dir / f"allow_b{idx}.rs"
        obj_d = probe_dir / f"allow_b{idx}_obj"
        cgu = 16 if len(b_items) >= 64 else 1
        ok, _, _, objs = _whizzler_compile(
            tc, tier, opt_level, b_items, disabled_feats, rs_p, obj_d, cgu=cgu
        )
        rs_p.unlink(missing_ok=True)
        if ok:
            newly_passing.extend(b_items)
            extra_objs.extend(objs)
        else:
            shutil.rmtree(obj_d, ignore_errors=True)
            still_failed_buckets.append(bname)

    allow_wrappers = [
        w for w in valid if w.name in explicit_allow and w.bucket not in allow_buckets
    ]
    if allow_wrappers:
        idx += 1
        rs_p = probe_dir / "allow_exp_all.rs"
        obj_d = probe_dir / "allow_exp_all_obj"
        ok, _, _, objs = _whizzler_compile(
            tc, tier, opt_level, allow_wrappers, disabled_feats, rs_p, obj_d, cgu=1
        )
        rs_p.unlink(missing_ok=True)
        if ok:
            newly_passing.extend(allow_wrappers)
            extra_objs.extend(objs)
        else:
            shutil.rmtree(obj_d, ignore_errors=True)
            for w in allow_wrappers:
                idx += 1
                w_rs = probe_dir / f"allow_w{idx}.rs"
                w_obj = probe_dir / f"allow_w{idx}_obj"
                w_ok, _, _, w_objs = _whizzler_compile(
                    tc, tier, opt_level, [w], disabled_feats, w_rs, w_obj, cgu=1
                )
                w_rs.unlink(missing_ok=True)
                if w_ok:
                    newly_passing.append(w)
                    extra_objs.extend(w_objs)
                else:
                    shutil.rmtree(w_obj, ignore_errors=True)
                    still_failed_fns.append(w.name)

    return newly_passing, sorted(set(still_failed_fns)), sorted(set(still_failed_buckets)), extra_objs


def _run_one_tier(
    tc: ToolchainInfo,
    tier: TierSpec,
    opt_levels: tuple[int, ...],
    work_dir: Path,
    arch_intrinsics: dict[str, list[IntrinsicDef]],
    known_gaps: set[str] | None = None,
) -> tuple[str, dict[str, Any], list[str]]:
    t0 = time.monotonic()
    if not _target_installed(tc.sysroot, tier.target):
        return (
            tier.name,
            {
                "arch": tier.arch,
                "target": tier.target,
                "status": "skipped_missing_target",
                "total": 0,
                "passed": 0,
                "failed": [],
                "undefined_llvm_syms": [],
                "invalid_disasm": [],
                "elapsed_s": round(time.monotonic() - t0, 3),
                "opt_levels": {},
            },
            [],
        )

    if tier.kind == "simd_core":
        candidates = _build_simd_core_wrappers()
    else:
        tier_feats = _query_tier_features(tc, tier)
        defs = [d for d in arch_intrinsics[tier.arch] if all(f in tier_feats for f in d.target_features)]
        candidates = [_build_core_arch_wrapper(d, tier.arch) for d in defs]

    valid, disabled_feats, filter_err = _filter_valid_wrappers(tc, tier, candidates, work_dir)
    if filter_err is not None:
        return (
            tier.name,
            {
                "arch": tier.arch,
                "target": tier.target,
                "status": "error",
                "error": filter_err,
                "total": 0,
                "passed": 0,
                "failed": [],
                "undefined_llvm_syms": [],
                "invalid_disasm": [],
                "elapsed_s": round(time.monotonic() - t0, 3),
                "opt_levels": {},
            },
            [],
        )

    tier_total = 0
    tier_passed = 0
    tier_failed: list[str] = []
    tier_undef: set[str] = set()
    tier_invalid: list[str] = []
    tier_errors: list[str] = []
    opt_reports: dict[str, Any] = {}
    gaps: list[str] = []
    stock_pruned_all: set[str] = set()

    for opt in opt_levels:
        prefix = f"{tier.name}|O{opt}|"
        allow_names = (
            {g[len(prefix) :] for g in known_gaps if g.startswith(prefix)}
            if known_gaps
            else set()
        )
        allow_buckets = {
            n[len("@bucket:") :] for n in allow_names if n.startswith("@bucket:")
        }
        explicit_allow = {
            n for n in allow_names if not n.startswith("@bucket:") and not n.startswith("__truncated__(")
        }
        active_wrappers = [
            w for w in valid if w.bucket not in allow_buckets and w.name not in explicit_allow
        ]

        rs_path = work_dir / f"{tier.name}_O{opt}.rs"
        obj_dir = work_dir / f"obj_{tier.name}_O{opt}"
        probe_dir = work_dir / f"allow_probe_{tier.name}_O{opt}"
        if probe_dir.exists():
            shutil.rmtree(probe_dir)
        probe_dir.mkdir(parents=True, exist_ok=True)

        passing: list[WrapperSpec] = []
        failed_fns: list[str] = []
        failed_buckets: list[str] = []
        objs: list[Path] = []
        pruned_this_opt: set[str] = set()

        try:
            if active_wrappers:
                ok, _, _, objs = _whizzler_compile(
                    tc, tier, opt, active_wrappers, disabled_feats, rs_path, obj_dir
                )
                if ok:
                    passing = list(active_wrappers)
                else:
                    scratch = work_dir / f"bisect_{tier.name}_O{opt}"
                    scratch.mkdir(parents=True, exist_ok=True)
                    try:
                        passing, failed_fns, failed_buckets, pruned = _isolate_by_bucket(
                            tc, tier, opt, active_wrappers, disabled_feats, scratch
                        )
                    finally:
                        shutil.rmtree(scratch, ignore_errors=True)
                    pruned_this_opt.update(pruned)
                    objs = []
                    if passing:
                        re_ok, re_err, _, objs = _whizzler_compile(
                            tc, tier, opt, passing, disabled_feats, rs_path, obj_dir
                        )
                        if not re_ok or not objs:
                            tier_errors.append(
                                f"O{opt}: final recompile of {len(passing)} passing wrapper(s) failed: {re_err[-400:]}"
                            )
                            passing = []
                            objs = []

            if allow_buckets or explicit_allow:
                newly_pass, still_fns, still_buckets, extra_objs = _probe_allowlisted_gaps(
                    tc, tier, opt, valid, allow_buckets, explicit_allow, disabled_feats, probe_dir
                )
                passing.extend(newly_pass)
                objs.extend(extra_objs)
                failed_fns = sorted(set(failed_fns) | set(still_fns))
                failed_buckets = sorted(set(failed_buckets) | set(still_buckets))

            undef, invalid, tool_errs = _verify_objects(tc, tier, objs)
            tier_errors.extend(f"O{opt}: {e}" for e in tool_errs)
        finally:
            shutil.rmtree(probe_dir, ignore_errors=True)

        if pruned_this_opt:
            stock_pruned_all.update(pruned_this_opt)
            valid = [w for w in valid if w.name not in pruned_this_opt]

        effective_total = len(valid)
        tier_total += effective_total
        tier_passed += len(passing)
        tier_undef.update(undef)
        tier_invalid.extend(invalid)
        for fn_name in failed_fns:
            gaps.append(f"{tier.name}|O{opt}|{fn_name}")
            tier_failed.append(f"O{opt}|{fn_name}")
        for bname in failed_buckets:
            gaps.append(f"{tier.name}|O{opt}|@bucket:{bname}")
            tier_failed.append(f"O{opt}|@bucket:{bname}")
        opt_reports[f"O{opt}"] = {
            "total": effective_total,
            "passed": len(passing),
            "failed": failed_fns,
            "failed_buckets": failed_buckets,
            "undefined_llvm_syms": undef,
            "invalid_disasm": invalid,
        }

    if stock_pruned_all:
        cache_path = work_dir / f"{tier.name}_valid_fns.json"
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                cached["valid_fns"] = [n for n in cached.get("valid_fns", []) if n not in stock_pruned_all]
                tmp_cache = work_dir / f".{tier.name}_valid_fns.tmp"
                tmp_cache.write_text(json.dumps(cached, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_cache, cache_path)
            except (OSError, ValueError):
                pass

    tier_info: dict[str, Any] = {
        "arch": tier.arch,
        "target": tier.target,
        "status": "error" if tier_errors else "ok",
        "total": tier_total,
        "passed": tier_passed,
        "failed": sorted(set(tier_failed)),
        "undefined_llvm_syms": sorted(tier_undef),
        "invalid_disasm": sorted(set(tier_invalid)),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "opt_levels": opt_reports,
    }
    if tier_errors:
        tier_info["error"] = "; ".join(tier_errors)
    return tier.name, tier_info, gaps


def run_intrinsic_sweep(
    repo_root: Path,
    work_dir: Path | None = None,
    opt_levels: tuple[int, ...] = (0,),
    arches: tuple[str, ...] = ("arm64", "x86_64"),
    max_workers: int = 4,
    known_gaps: set[str] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    norm_arches = tuple({"aarch64": "arm64", "x86-64": "x86_64"}.get(a, a) for a in arches)
    selected_tiers = [t for t in TIERS if t.arch in norm_arches]
    out_dir = work_dir or (repo_root / "bench" / "out" / "opcode-audit" / "gen")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        tc = discover_toolchain(repo_root)
    except RuntimeError as exc:
        return {
            "elapsed_s": round(time.monotonic() - t0, 3),
            "total_intrinsics": 0,
            "total_passed": 0,
            "tiers": {"discovery": {"status": "error", "error": str(exc), "undefined_llvm_syms": [], "invalid_disasm": []}},
            "gaps": [],
        }

    arch_intrinsics = {
        arch: parse_core_arch_intrinsics(tc.core_arch_src, arch)
        for arch in sorted({t.arch for t in selected_tiers if t.kind == "core_arch"})
    }

    tiers_out: dict[str, Any] = {}
    all_gaps: set[str] = set()
    total_intrinsics = 0
    total_passed = 0

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(selected_tiers) or 1))) as pool:
        futs = [
            pool.submit(_run_one_tier, tc, tier, opt_levels, out_dir, arch_intrinsics, known_gaps)
            for tier in selected_tiers
        ]
        for fut in futs:
            tname, tinfo, tgaps = fut.result()
            tiers_out[tname] = tinfo
            if tinfo.get("status") == "ok":
                all_gaps.update(tgaps)
                total_intrinsics += int(tinfo.get("total", 0))
                total_passed += int(tinfo.get("passed", 0))

    return {
        "elapsed_s": round(time.monotonic() - t0, 3),
        "total_intrinsics": total_intrinsics,
        "total_passed": total_passed,
        "tiers": dict(sorted(tiers_out.items())),
        "gaps": sorted(all_gaps),
    }


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Whizzler core::arch and simd_* intrinsic compile sweep.")
    p.add_argument("--arches", default="arm64,x86_64", help="Comma-separated arches (default: arm64,x86_64).")
    p.add_argument("--opt-levels", default="0", help="Comma-separated opt levels (default: 0).")
    p.add_argument("--work-dir", type=Path, default=None, help="Scratch/cache directory for generated crates.")
    p.add_argument("--max-workers", type=int, default=4, help="Max parallel tier compilations.")
    p.add_argument("--json-out", type=Path, default=None, help="Write JSON summary here (or '-' for stdout).")
    args = p.parse_args(argv)

    arches = tuple(x.strip() for x in args.arches.split(",") if x.strip())
    opt_levels = tuple(int(x.strip()) for x in args.opt_levels.split(",") if x.strip())
    res = run_intrinsic_sweep(
        REPO_ROOT,
        work_dir=args.work_dir,
        opt_levels=opt_levels,
        arches=arches,
        max_workers=args.max_workers,
    )
    if args.json_out == Path("-"):
        print(json.dumps(res, indent=2))
    else:
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(
            f"[intrinsic-sweep] {res['total_passed']}/{res['total_intrinsics']} passed "
            f"in {res['elapsed_s']:.2f}s ({len(res['gaps'])} gap(s))"
        )
        for tname, tinfo in res["tiers"].items():
            print(
                f"  - {tname:18s} status={tinfo['status']:22s} "
                f"{tinfo.get('passed', 0)}/{tinfo.get('total', 0)} "
                f"undef_llvm={len(tinfo.get('undefined_llvm_syms', []))} "
                f"bad_disasm={len(tinfo.get('invalid_disasm', []))} "
                f"({tinfo.get('elapsed_s', 0.0):.2f}s)"
            )
    bad = any(
        t.get("status") == "error" or t.get("undefined_llvm_syms") or t.get("invalid_disasm")
        for t in res["tiers"].values()
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(_main())
