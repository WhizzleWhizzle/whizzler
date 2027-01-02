# Copyright 2026 Whizzler Contributors. Licensed under the Apache-2.0 License.
"""Clean-room public ISA specification diff against Whizzler's real encoders.

Downloads and caches public ISA specs strictly outside git (`~/.cache/whizzler-isa/`):
  - x86-64: https://uops.info/instructions.xml
  - ARM64:  https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-09.tar.gz

Canonical instruction forms synthesized from those specs are first filtered through
`llvm-mc` (so malformed synthetic forms never produce false-positive gaps), cached
as compact JSON outside git, and then piped directly through Whizzler's real
`wz-x86_64` and `wz-arm64` `asm_probe` binaries (exercising both hand-written fast
paths and `isa_tables`).
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any
import urllib.request
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_SCHEMA_VERSION = 1

UOPS_URL = "https://uops.info/instructions.xml"
ARM_A64_URL = (
    "https://developer.arm.com/-/cdn-downloads/permalink/"
    "Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-09.tar.gz"
)

ARM64_MC_MATTR = (
    "+v9a,+sve2,+sve2-aes,+sve2-sm4,+sve2-sha3,+sve2-bitperm,"
    "+fullfp16,+fp16fml,+bf16,+i8mm,+f32mm,+f64mm,+sme,+sme2,"
    "+sha3,+sm4,+crypto,+dotprod,+lse,+rcpc,+mte,+pauth,+cssc,+mops"
)

X86_SKIP_EXTENSIONS: frozenset[str] = frozenset(
    {
        "3DNOW", "3DNOW_PREFETCH", "MMX", "MPX", "XOP", "TBM", "SVM", "VMX",
        "SGX", "SGX_ENCLV", "SMX", "AMD_INVLPGB", "RDPRU", "SNP", "TDX",
        "USER_MSR", "FRED", "LKGS", "PBNDKB", "UINTR", "WAITPKG", "ENQCMD",
        "HRESET", "SERIALIZE", "TSXLDTRK", "APX_F", "AVX10", "PREFETCHI",
        "RAO_INT", "MSRLIST", "WRMSRNS", "CMPCCXADD", "KEYLOCKER",
        "KEYLOCKER_WIDE", "CET", "MOVDIR", "CLDEMOTE", "WBNOINVD", "PCONFIG",
        "PTWRITE", "INVPCID", "XSAVES", "RTM", "HLE", "VIA_PADLOCK", "MCOMMIT",
        "RDPRU", "CLZERO", "MONITOR", "MONITORX", "LONGMODE", "PAUSE",
    }
)

X86_SKIP_MNEMONICS: frozenset[str] = frozenset(
    {
        "int", "into", "int1", "icebp", "iret", "iretd", "iretq", "far",
        "lcall", "ljmp", "retf", "enter", "leave", "bound", "arpl", "salc",
        "xlat", "xlatb", "daa", "das", "aaa", "aas", "aam", "aad",
        "in", "out", "ins", "insb", "insw", "insd", "outs", "outsb", "outsw", "outsd",
        "cli", "sti", "hlt", "wbinvd", "invd", "invlpg", "lgdt", "lidt", "lldt",
        "ltr", "sgdt", "sidt", "sldt", "str", "lmsw", "smsw", "clts", "swapgs",
        "syscall", "sysret", "sysenter", "sysexit", "rdmsr", "wrmsr", "rdpmc",
        "rsm", "wrmsr", "rdpkru", "wrpkru", "xgetbv", "xsetbv",
    }
)

ARM64_SKIP_CLASSES: frozenset[str] = frozenset({"system"})

_ARM_SUBS: tuple[tuple[str, str], ...] = (
    ("<Xd|SP>", "x0"), ("<Xn|SP>", "x1"), ("<Xm|SP>", "x2"),
    ("<Wd|WSP>", "w0"), ("<Wn|WSP>", "w1"), ("<Wm|WSP>", "w2"),
    ("<Xd>", "x0"), ("<Xn>", "x1"), ("<Xm>", "x2"), ("<Xa>", "x3"),
    ("<Xt>", "x0"), ("<Xt1>", "x0"), ("<Xt2>", "x1"), ("<Xs>", "x3"),
    ("<Wd>", "w0"), ("<Wn>", "w1"), ("<Wm>", "w2"), ("<Wa>", "w3"),
    ("<Wt>", "w0"), ("<Wt1>", "w0"), ("<Wt2>", "w1"), ("<Ws>", "w3"),
    ("<Rd>", "x0"), ("<Rn>", "x1"), ("<Rm>", "x2"), ("<Rt>", "x0"),
    ("<Vd>", "v0"), ("<Vn>", "v1"), ("<Vm>", "v2"), ("<Va>", "v3"),
    ("<Vt>", "v0"), ("<Vt2>", "v1"), ("<Vt3>", "v2"), ("<Vt4>", "v3"),
    ("<Dd>", "d0"), ("<Dn>", "d1"), ("<Dm>", "d2"), ("<Da>", "d3"), ("<Dt>", "d0"), ("<Dt1>", "d0"), ("<Dt2>", "d1"),
    ("<Sd>", "s0"), ("<Sn>", "s1"), ("<Sm>", "s2"), ("<Sa>", "s3"), ("<St>", "s0"), ("<St1>", "s0"), ("<St2>", "s1"),
    ("<Hd>", "h0"), ("<Hn>", "h1"), ("<Hm>", "h2"), ("<Ha>", "h3"), ("<Ht>", "h0"), ("<Ht1>", "h0"), ("<Ht2>", "h1"),
    ("<Qd>", "q0"), ("<Qn>", "q1"), ("<Qm>", "q2"), ("<Qt>", "q0"), ("<Qt1>", "q0"), ("<Qt2>", "q1"),
    ("<Bd>", "b0"), ("<Bn>", "b1"), ("<Bm>", "b2"), ("<Bt>", "b0"),
    ("<Zd>", "z0"), ("<Zdn>", "z0"), ("<Zda>", "z0"), ("<Zn>", "z1"), ("<Zm>", "z2"),
    ("<Zt>", "z0"), ("<Zt1>", "z0"), ("<Zt2>", "z1"), ("<Zt3>", "z2"), ("<Zt4>", "z3"),
    ("<Pd>", "p0"), ("<Pdn>", "p0"), ("<Pg>", "p0"), ("<Pn>", "p1"), ("<Pm>", "p2"),
    ("<Pt>", "p0"), ("<Pdm>", "p0"),
    ("<T>", "4s"), ("<Ta>", "4s"), ("<Tb>", "4h"), ("<Ts>", "s"), ("<Td>", "4s"),
    ("<label>", "2f"), ("<cond>", "eq"), ("<pattern>", "all"),
    ("<index>", "0"), ("<index2>", "0"), ("<rotate>", "#90"),
    ("<fbits>", "#1"), ("<shift>", "#1"), ("<amount>", "#1"), ("<lsb>", "#1"), ("<width>", "#4"),
    ("<imm>", "#1"), ("<imm3>", "#1"), ("<imm4>", "#1"), ("<imm5>", "#1"),
    ("<imm6>", "#1"), ("<imm7>", "#0"), ("<imm8>", "#1"), ("<imm9>", "#0"),
    ("<imm12>", "#0"), ("<imm16>", "#1"), ("<uimm4>", "#1"), ("<uimm6>", "#1"),
    ("<simm>", "#0"), ("<pimm>", "#0"), ("<nzcv>", "#0"), ("<const>", "#1.0"),
    ("<d>", "0"), ("<n>", "1"), ("<m>", "2"), ("<t>", "0"),
)


def default_cache_dir() -> Path:
    override = os.environ.get("WZ_ISA_CACHE_DIR")
    if override:
        return Path(override)
    user = getpass.getuser()
    for cand in (
        Path("/Users") / user / ".cache" / "whizzler-isa",
        Path("/home") / user / ".cache" / "whizzler-isa",
        Path.home() / ".cache" / "whizzler-isa",
    ):
        if cand.is_dir():
            return cand
    if (Path("/Users") / user).is_dir():
        return Path("/Users") / user / ".cache" / "whizzler-isa"
    return Path.home() / ".cache" / "whizzler-isa"


def find_llvm_mc() -> Path | None:
    for cand in (
        Path("/opt/homebrew/opt/llvm/bin/llvm-mc"),
        Path("/usr/local/opt/llvm/bin/llvm-mc"),
    ):
        if cand.is_file():
            return cand
    found = shutil.which("llvm-mc")
    return Path(found) if found else None


def _cargo_cmd_and_env() -> tuple[list[str], dict[str, str]]:
    try:
        from .__main__ import find_cargo_cmd_and_env

        return find_cargo_cmd_and_env()
    except ImportError:
        env = os.environ.copy()
        user = getpass.getuser()
        for base in (Path.home(), Path("/Users") / user, Path("/home") / user):
            tc = base / ".rustup" / "toolchains"
            if tc.is_dir():
                env["RUSTUP_HOME"] = str(base / ".rustup")
                env["CARGO_HOME"] = str(base / ".cargo")
                for prefix in ("1.101.0-", "stable-"):
                    for d in sorted(tc.glob(f"{prefix}*")):
                        c = d / "bin" / "cargo"
                        if c.is_file():
                            env["PATH"] = f"{c.parent}{os.pathsep}{env.get('PATH', '')}"
                            return [str(c)], env
        c = shutil.which("cargo")
        if not c:
            raise RuntimeError("cargo not found")
        return [c], env


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "whizzler-opcode-audit/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    os.replace(tmp, dest)


def _filter_with_llvm_mc(
    llvm_mc: Path,
    arch: str,
    forms: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """Validate synthesized (ext, mnemonic, asm_line) forms in batched llvm-mc passes."""
    if not forms:
        return []
    if arch == "x86_64":
        cmd = [str(llvm_mc), "-triple=x86_64-unknown-linux-gnu", "-x86-asm-syntax=intel", "-filetype=null"]
        header = ".intel_syntax noprefix\n.text\n"
        header_lines = 2
    else:
        cmd = [str(llvm_mc), "-triple=aarch64-unknown-linux-gnu", f"-mattr={ARM64_MC_MATTR}", "-filetype=null"]
        header = ".text\n"
        header_lines = 1

    err_line_re = re.compile(r"<stdin>:(\d+):\d+:\s*error:")
    active = list(forms)

    # Batched multi-pass error stripping: each llvm-mc run reports all bad lines in one shot.
    for _ in range(6):
        if not active:
            break
        body = "\n".join(line for _, _, line in active)
        src = f"{header}{body}\n2:\n"
        proc = subprocess.run(cmd, input=src, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return active
        bad_indices: set[int] = set()
        for m in err_line_re.finditer(proc.stderr):
            idx = int(m.group(1)) - 1 - header_lines
            if 0 <= idx < len(active):
                bad_indices.add(idx)
        if not bad_indices:
            # Fallback: chunk-filter if llvm-mc hit an error cap without line info.
            kept: list[tuple[str, str, str]] = []
            for start in range(0, len(active), 256):
                chunk = active[start : start + 256]
                csrc = header + "\n".join(ln for _, _, ln in chunk) + "\n2:\n"
                cp = subprocess.run(cmd, input=csrc, capture_output=True, text=True, check=False)
                if cp.returncode == 0:
                    kept.extend(chunk)
                else:
                    cbad = {
                        int(m.group(1)) - 1 - header_lines
                        for m in err_line_re.finditer(cp.stderr)
                    }
                    kept.extend(item for i, item in enumerate(chunk) if i not in cbad)
            active = kept
            break
        active = [item for i, item in enumerate(active) if i not in bad_indices]

    # Final safety pass: drop any residual errors in small chunks.
    final_src = header + "\n".join(ln for _, _, ln in active) + "\n2:\n"
    if subprocess.run(cmd, input=final_src, capture_output=True, text=True, check=False).returncode == 0:
        return active
    verified: list[tuple[str, str, str]] = []
    for start in range(0, len(active), 64):
        chunk = active[start : start + 64]
        for _ in range(4):
            if not chunk:
                break
            csrc = header + "\n".join(ln for _, _, ln in chunk) + "\n2:\n"
            cp = subprocess.run(cmd, input=csrc, capture_output=True, text=True, check=False)
            if cp.returncode == 0:
                verified.extend(chunk)
                break
            cbad = {int(m.group(1)) - 1 - header_lines for m in err_line_re.finditer(cp.stderr)}
            if not cbad:
                break
            chunk = [item for i, item in enumerate(chunk) if i not in cbad]
    return verified


def _pick_x86_reg(choices: list[str], used: set[str]) -> str | None:
    for raw in choices:
        r = raw.strip().lower()
        if not r or r in ("rip", "eip", "rflags", "eflags", "flags", "mxcsr", "cs", "ds", "es", "fs", "gs", "ss"):
            continue
        if r == "st0":
            r = "st(0)"
        elif r.startswith("st") and r[2:].isdigit():
            r = f"st({r[2:]})"
        if r not in used:
            used.add(r)
            return r
    return choices[0].strip().lower() if choices else None


def _synthesize_x86_uops(xml_path: Path, llvm_mc: Path) -> list[tuple[str, str, str]]:
    """Stream-parse uops.info instructions.xml into llvm-mc-valid (ext, mnem, line) forms."""
    candidates: list[tuple[str, str, str]] = []
    seen_shapes: set[tuple[str, str, str]] = set()
    cur_ext = ""

    for event, elem in ET.iterparse(str(xml_path), events=("start", "end")):
        if event == "start" and elem.tag == "extension":
            cur_ext = elem.attrib.get("name", "")
            continue
        if event != "end" or elem.tag != "instruction":
            continue

        ext = elem.attrib.get("extension") or cur_ext or "UNKNOWN"
        mnem = (elem.attrib.get("asm") or "").strip().lower()
        cpl = elem.attrib.get("cpl", "3")
        not64 = elem.attrib.get("not64", "0")
        mode = elem.attrib.get("mode", "")

        if (
            not mnem
            or cpl != "3"
            or not64 == "1"
            or mode in ("16", "32")
            or ext in X86_SKIP_EXTENSIONS
            or mnem in X86_SKIP_MNEMONICS
            or " far" in mnem
            or mnem.startswith(("{", "rep", "lock"))
        ):
            elem.clear()
            continue

        ops_out: list[str] = []
        shape_parts: list[str] = []
        used_regs: set[str] = set()
        skip = False
        mask_suffix = ""
        rounding_suffix = ""
        broadcast_suffix = ""

        for op in elem.findall("operand"):
            if op.attrib.get("suppressed") == "1":
                continue
            otype = op.attrib.get("type", "")
            op_name = op.attrib.get("name", "")
            width = op.attrib.get("width", "")

            if op.attrib.get("opmask") == "1" or (otype == "reg" and (op.text or "").startswith("K") and len(ops_out) == 1 and op_name == "REG1" and elem.attrib.get("masking")):
                mask_suffix = " {k1}"
                shape_parts.append("mask")
                continue

            if otype == "reg":
                choices = [c.strip() for c in (op.text or "").split(",") if c.strip()]
                if not choices:
                    skip = True
                    break
                if any(c.startswith(("MM", "BND", "CR", "DR", "TR", "SEG")) for c in choices):
                    skip = True
                    break
                reg = _pick_x86_reg(choices, used_regs)
                if not reg:
                    skip = True
                    break
                ops_out.append(reg)
                shape_parts.append(f"r{width or reg[0]}")
            elif otype == "mem":
                mprefix = (op.attrib.get("memory-prefix") or "").strip().lower()
                vsib = op.attrib.get("VSIB", "")
                if vsib:
                    idx_reg = {"xmm": "xmm3", "ymm": "ymm3", "zmm": "zmm3"}.get(vsib.lower(), "xmm3")
                    mem_expr = f"[rax + {idx_reg}*4]"
                else:
                    mem_expr = "[rax]"
                if mprefix:
                    mem_expr = f"{mprefix} {mem_expr}"
                if op.attrib.get("broadcast"):
                    broadcast_suffix = " {1to4}"
                ops_out.append(mem_expr)
                shape_parts.append(f"m{width}")
            elif otype == "imm":
                ops_out.append("1")
                shape_parts.append(f"i{width}")
            elif otype == "relbr":
                ops_out.append("2f")
                shape_parts.append("rel")
            elif otype == "agen":
                ops_out.append("[rax + rcx*4]")
                shape_parts.append("agen")
            elif otype == "flags":
                continue
            else:
                skip = True
                break

        if not skip:
            if elem.attrib.get("roundc") == "1":
                rounding_suffix = ", {rn-sae}"
            elif elem.attrib.get("sae") == "1":
                rounding_suffix = ", {sae}"
            if ops_out and mask_suffix:
                ops_out[0] = f"{ops_out[0]}{mask_suffix}"
            if ops_out and broadcast_suffix:
                ops_out[-1] = f"{ops_out[-1]}{broadcast_suffix}"
            shape_key = (ext, mnem, ",".join(shape_parts) + ("_rc" if rounding_suffix else ""))
            if shape_key not in seen_shapes:
                seen_shapes.add(shape_key)
                line = f"{mnem} {', '.join(ops_out)}{rounding_suffix}".strip() if ops_out else mnem
                candidates.append((ext, mnem, line))

        elem.clear()

    deduped: list[tuple[str, str, str]] = []
    seen_lines: set[str] = set()
    for item in candidates:
        if item[2] not in seen_lines:
            seen_lines.add(item[2])
            deduped.append(item)
    return _filter_with_llvm_mc(llvm_mc, "x86_64", deduped)


def _instantiate_arm64_template(raw_tmpl: str) -> str | None:
    s = " ".join(raw_tmpl.split())
    # Strip optional clauses like `{, #<imm>}` or `{, LSL #<shift>}`.
    s = re.sub(r"\{[^{}]*\}", "", s)
    s = re.sub(r"\s+,", ",", s)
    for tok, repl in _ARM_SUBS:
        if tok in s:
            s = s.replace(tok, repl)
    # Catch any remaining simple `<...>` placeholders with safe fallbacks.
    s = re.sub(r"<[WX][a-z0-9_]+>", "x0", s)
    s = re.sub(r"<[V][a-z0-9_]+>", "v0", s)
    s = re.sub(r"<[Z][a-z0-9_]+>", "z0", s)
    s = re.sub(r"<[P][a-z0-9_]+>", "p0", s)
    s = re.sub(r"<#?[su]?imm[0-9a-z_]*>", "#1", s, flags=re.IGNORECASE)
    if "<" in s or ">" in s:
        return None
    s = re.sub(r"\s+", " ", s).strip().rstrip(",")
    return s.lower() if s else None


def _synthesize_arm64_xml(tar_path: Path, llvm_mc: Path) -> list[tuple[str, str, str]]:
    """Extract Arm ISA_A64 XML templates in memory into llvm-mc-valid (cls, mnem, line) forms."""
    candidates: list[tuple[str, str, str]] = []
    seen_lines: set[str] = set()

    with tarfile.open(str(tar_path), "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".xml"):
                continue
            base = Path(member.name).name
            if base in ("encodingindex.xml", "fpsimdindex.xml", "sveindex.xml", "mortlachindex.xml", "shared_pseudocode.xml", "notice.xml"):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            try:
                root = ET.parse(fh).getroot()
            except ET.ParseError:
                continue
            if root.tag != "instructionsection" or root.attrib.get("type") != "instruction":
                continue

            top_docvars = {
                dv.attrib.get("key", ""): dv.attrib.get("value", "")
                for dv in root.findall("./docvars/docvar")
            }
            top_class = top_docvars.get("instr-class", "general")
            top_mnem = top_docvars.get("mnemonic", "").lower()
            if top_class in ARM64_SKIP_CLASSES:
                continue

            for enc in root.findall(".//encoding"):
                enc_docvars = {
                    dv.attrib.get("key", ""): dv.attrib.get("value", "")
                    for dv in enc.findall("./docvars/docvar")
                }
                icls = enc_docvars.get("instr-class", top_class)
                mnem = enc_docvars.get("mnemonic", top_mnem).lower()
                if icls in ARM64_SKIP_CLASSES or not mnem:
                    continue
                tmpl = enc.find("asmtemplate")
                if tmpl is None:
                    continue
                raw_text = "".join(tmpl.itertext())
                line = _instantiate_arm64_template(raw_text)
                if line and line not in seen_lines:
                    seen_lines.add(line)
                    candidates.append((icls, mnem, line))

    return _filter_with_llvm_mc(llvm_mc, "arm64", candidates)


def _load_or_build_forms(
    arch: str,
    cache_dir: Path,
    llvm_mc: Path,
    *,
    offline: bool,
    refresh: bool,
) -> tuple[str, list[tuple[str, str, str]] | None]:
    if arch == "x86_64":
        oracle = "uops.info"
        raw_path = cache_dir / "instructions.xml"
        val_path = cache_dir / "uops_x86_64_validated.json"
        url = UOPS_URL
    else:
        oracle = "arm_a64_xml"
        raw_path = cache_dir / "ISA_A64_xml_A_profile-2026-09.tar.gz"
        val_path = cache_dir / "arm64_a64_validated.json"
        url = ARM_A64_URL

    if val_path.is_file() and not refresh:
        try:
            cached = json.loads(val_path.read_text(encoding="utf-8"))
            if cached.get("schema_version") == CACHE_SCHEMA_VERSION and isinstance(cached.get("forms"), list):
                return oracle, [tuple(x) for x in cached["forms"]]
        except (OSError, ValueError):
            pass

    if refresh or not raw_path.is_file():
        if offline:
            return oracle, None
        _download_file(url, raw_path)

    forms = (
        _synthesize_x86_uops(raw_path, llvm_mc)
        if arch == "x86_64"
        else _synthesize_arm64_xml(raw_path, llvm_mc)
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = val_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"schema_version": CACHE_SCHEMA_VERSION, "oracle": oracle, "forms": forms}, indent=1) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, val_path)
    return oracle, forms


def _probe_arch(
    repo_root: Path,
    arch: str,
    oracle: str,
    forms: list[tuple[str, str, str]],
    cargo_cmd: list[str],
    cargo_env: dict[str, str],
) -> dict[str, Any]:
    t0 = time.monotonic()
    pkg = "wz-x86_64" if arch == "x86_64" else "wz-arm64"
    build = subprocess.run(
        [*cargo_cmd, "build", "--locked", "-p", pkg, "--example", "asm_probe"],
        cwd=repo_root,
        env=cargo_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if build.returncode != 0:
        return {
            "oracle": oracle,
            "status": "error",
            "error": f"failed to build {pkg} asm_probe: {(build.stderr or build.stdout)[-800:]}",
            "elapsed_s": round(time.monotonic() - t0, 3),
            "total_valid_forms": len(forms),
            "supported_forms": 0,
            "unique_mnemonics_total": 0,
            "unique_mnemonics_supported": 0,
            "missing_forms": [],
            "panics": [],
            "by_extension": {},
        }

    raw_target = cargo_env.get("CARGO_TARGET_DIR")
    if raw_target:
        tdir = Path(raw_target)
        target_dir = tdir if tdir.is_absolute() else (repo_root / tdir)
    else:
        target_dir = repo_root / "target"
    probe_bin = target_dir / "debug" / "examples" / "asm_probe"
    probe_args = [str(probe_bin)]
    if arch == "arm64":
        probe_args.extend(["+lse", "+fullfp16"])

    stdin_text = "\n".join(line for _, _, line in forms) + ("\n" if forms else "")
    proc = subprocess.run(
        probe_args,
        cwd=repo_root,
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )
    out_lines = proc.stdout.splitlines()
    if proc.returncode != 0 or len(out_lines) != len(forms):
        return {
            "oracle": oracle,
            "status": "error",
            "error": (
                f"{pkg} asm_probe exited {proc.returncode} with {len(out_lines)}/{len(forms)} lines: "
                f"{proc.stderr[-600:]}"
            ),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "total_valid_forms": len(forms),
            "supported_forms": 0,
            "unique_mnemonics_total": 0,
            "unique_mnemonics_supported": 0,
            "missing_forms": [],
            "panics": [],
            "by_extension": {},
        }

    supported = 0
    missing_forms: list[str] = []
    panics: list[str] = []
    all_mnems: set[str] = set()
    sup_mnems: set[str] = set()
    by_ext: dict[str, dict[str, int]] = {}

    for (ext, mnem, line), resp in zip(forms, out_lines):
        all_mnems.add(mnem)
        bucket = by_ext.setdefault(ext, {"supported": 0, "total": 0})
        bucket["total"] += 1
        r = resp.strip()
        if r == "panic":
            panics.append(f"{arch}|{ext}|{mnem}|{line}")
        elif r.startswith("reject"):
            missing_forms.append(f"{arch}|{ext}|{mnem}|{line}")
        else:
            supported += 1
            bucket["supported"] += 1
            sup_mnems.add(mnem)

    return {
        "oracle": oracle,
        "status": "ok",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "total_valid_forms": len(forms),
        "supported_forms": supported,
        "unique_mnemonics_total": len(all_mnems),
        "unique_mnemonics_supported": len(sup_mnems),
        "missing_forms": sorted(set(missing_forms)),
        "panics": sorted(set(panics)),
        "by_extension": dict(sorted(by_ext.items())),
    }


def run_isa_diff(
    repo_root: Path,
    cache_dir: Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    arches: tuple[str, ...] = ("x86_64", "arm64"),
) -> dict[str, Any]:
    cdir = cache_dir or default_cache_dir()
    llvm_mc = find_llvm_mc()
    if llvm_mc is None:
        return {
            arch: {
                "oracle": "uops.info" if arch == "x86_64" else "arm_a64_xml",
                "status": "error",
                "error": "llvm-mc not found in /opt/homebrew/opt/llvm/bin or PATH",
                "elapsed_s": 0.0,
                "total_valid_forms": 0,
                "supported_forms": 0,
                "unique_mnemonics_total": 0,
                "unique_mnemonics_supported": 0,
                "missing_forms": [],
                "panics": [],
                "by_extension": {},
            }
            for arch in arches
        }

    cargo_cmd, cargo_env = _cargo_cmd_and_env()
    out: dict[str, Any] = {}
    # Run sequentially per arch because both crates build `target/debug/examples/asm_probe`.
    for arch in arches:
        t0 = time.monotonic()
        oracle, forms = _load_or_build_forms(arch, cdir, llvm_mc, offline=offline, refresh=refresh)
        if forms is None:
            out[arch] = {
                "oracle": oracle,
                "status": "skipped_no_cache",
                "elapsed_s": round(time.monotonic() - t0, 3),
                "total_valid_forms": 0,
                "supported_forms": 0,
                "unique_mnemonics_total": 0,
                "unique_mnemonics_supported": 0,
                "missing_forms": [],
                "panics": [],
                "by_extension": {},
            }
            continue
        out[arch] = _probe_arch(repo_root, arch, oracle, forms, cargo_cmd, cargo_env)
    return out


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Whizzler public ISA spec diff via asm_probe.")
    p.add_argument("--arches", default="x86_64,arm64", help="Comma-separated arches.")
    p.add_argument("--cache-dir", type=Path, default=None, help="Cache dir outside git.")
    p.add_argument("--offline", action="store_true", help="Use cache only; never download.")
    p.add_argument("--refresh", action="store_true", help="Re-parse public XML specs.")
    p.add_argument("--json-out", type=Path, default=None, help="Write JSON output here.")
    args = p.parse_args(argv)

    arches = tuple(x.strip() for x in args.arches.split(",") if x.strip())
    res = run_isa_diff(
        REPO_ROOT,
        cache_dir=args.cache_dir,
        offline=args.offline,
        refresh=args.refresh,
        arches=arches,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for arch, info in res.items():
        print(
            f"[isa-diff] {arch:6s} oracle={info['oracle']:11s} status={info['status']} "
            f"forms={info['supported_forms']}/{info['total_valid_forms']} "
            f"mnemonics={info['unique_mnemonics_supported']}/{info['unique_mnemonics_total']} "
            f"panics={len(info['panics'])} ({info['elapsed_s']:.2f}s)"
        )
    return 1 if any(v.get("status") == "error" or v.get("panics") for v in res.values()) else 0


if __name__ == "__main__":
    raise SystemExit(_main())
