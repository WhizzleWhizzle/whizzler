"""Read the bundled llvm-objdump's AArch64 and x86-64 output, one symbol at a time."""
import collections
import csv
import hashlib
import re
import subprocess
from dataclasses import dataclass

HEADER = re.compile(r"^\s*([0-9a-fA-F]+) <(.+)>:$")
INSN = re.compile(r"^\s*([0-9a-f]+):\s+([0-9a-f]{8}\s+|(?:[0-9a-f]{2}\s+)+)(\S+)(.*)$", re.I)


@dataclass
class Instruction:
    offset: int
    encoding: str
    op: str
    args: str

    def normalized(self):
        # Ignore link addresses, retaining branch destinations within the function.
        args = re.sub(r"0x[0-9a-f]+ (?=<)", "", self.args)
        return f"{self.op} {args}".rstrip()


def functions(lines):
    name, address, body = None, 0, []
    for line in lines:
        label = HEADER.match(line.rstrip())
        if label or line.startswith("Disassembly of section"):
            if name and body:
                yield name, address, body
            name, body = None, []
            if label:
                name, address = label[2], int(label[1], 16)
            continue
        hit = INSN.match(line) if name else None
        if hit:
            body.append(Instruction(int(hit[1], 16) - address, "".join(hit[2].split()),
                                    hit[3], hit[4].strip()))
    if name and body:
        yield name, address, body


def summary(body):
    ops = collections.Counter(i.op for i in body)
    unknown = sum(n for op, n in ops.items() if op == "<unknown>" or op.startswith("."))
    return dict(instructions=len(body) - unknown, bytes=sum(len(i.encoding) // 2 for i in body),
                branches=sum(n for op, n in ops.items() if op.startswith(("b.", "j")) or
                             op in ("b", "br", "cbz", "cbnz", "tbz", "tbnz")),
                calls=sum(ops[op] for op in ("bl", "blr", "call", "callq")),
                unknown=unknown, opcodes=dict(ops.most_common()))


def disassemble(tool, binary, path, symbols=(), demangle=False):
    """Always keep the unmodified disassembly, even when parsing fails."""
    cmd = [tool, "-d", "--disassemble-zeroes"]
    if symbols:
        cmd.append("--disassemble-symbols=" + ",".join(symbols))
    if demangle:
        cmd.append("--demangle")
    with path.open("w") as out:
        subprocess.run([*cmd, binary], stdout=out, check=True, timeout=180)
    with path.open(errors="replace") as lines:
        yield from functions(lines)


def kernel_extent(body, original):
    """Exclude link padding only when the object supplies an exact boundary."""
    n = len(original)
    if not n or len(body) <= n or original[-1].op not in ("ret", "retq", "retl"):
        return body, 0
    # Relocations can change operands (e.g. a page address) while preserving
    # the instruction boundaries and operations through the final return.
    def shape(i):
        return i.offset, len(i.encoding), i.op

    if any(shape(a) != shape(b) for a, b in zip(body, original)):
        return body, 0
    for inst in body[n:]:
        if inst.op not in ("nop", "nopl", "nopw") and int(inst.encoding, 16) != 0:
            return body, 0
    return body[:n], sum(len(i.encoding) // 2 for i in body[n:])


def top_of_stack(report, uuid, nm):
    """Map macOS sample's collapsed leaf counts, never its inclusive stack counts."""
    images = report.partition("Binary Images:")[2]
    image = re.search(r"0x[0-9a-f]+ +\- +0x[0-9a-f]+ +\+?(.+?) +\([^\n]*?\) +<" +
                      re.escape(uuid) + r">", images, re.I)
    if not image:
        raise ValueError("profile does not contain this executable's UUID")
    symbols = {}
    for line in nm.splitlines():
        match = re.match(r"([0-9a-fA-F]+) [Tt] _(.+)$", line)
        if match:
            symbols.setdefault(match[2], set()).add(int(match[1], 16))
    section = report.partition("Sort by top of stack")[2].partition("Binary Images:")[0]
    leaves = []
    for name, library, count in re.findall(r"^ +(.+?) +\(in (.+?)\) +(\d+) *$", section, re.M):
        addresses = symbols.get(name, ()) if library == image[1] else ()
        address = next(iter(addresses)) if len(addresses) == 1 else None
        leaves.append((int(count), library, name, address))
    if not leaves:
        raise ValueError("no collapsed top-of-stack samples found")
    return leaves


def read_profile(tool, binary, profile):
    def output(*cmd):
        return subprocess.check_output(cmd, timeout=60).decode(errors="replace")

    headers = output(tool, "--macho", "--private-headers", binary)
    ids = re.findall(r"\buuid ([0-9a-fA-F-]{36})", headers)
    if len(ids) != 1:
        raise ValueError("profile matching needs a single Mach-O image with a UUID")
    nm = output(tool.with_name("llvm-nm"), "--defined-only", binary)
    return top_of_stack(profile.read_text(errors="replace"), ids[0], nm)


def inventory(tool, binary, dest, profile=None):
    """Index an existing binary without executing it or loading it all into memory."""
    leaves = read_profile(tool, binary, profile) if profile else []
    counts = collections.Counter()
    for samples, _, _, address in leaves:
        if address is not None:
            counts[address] += samples
    rows, totals = [], collections.Counter()
    matched = {}
    for name, start, body in disassemble(tool, binary, dest / "instructions.s", demangle=True):
        stats = summary(body)
        totals.update(stats.pop("opcodes"))
        normalized = "\n".join(i.encoding if i.op == "<unknown>" else i.normalized() for i in body)
        row = dict(symbol=name, address=hex(start), **stats,
                   assembly_sha256=hashlib.sha256(normalized.encode()).hexdigest())
        if profile:
            row["samples"] = counts[start]
            if counts[start]:
                matched[start] = name
                (dest / f"{start:x}.s").write_text(annotated(body, {}))
        rows.append(row)
    if not rows:
        raise ValueError(f"no disassembled symbols in {binary}")
    rows.sort(key=lambda row: (-row.get("samples", 0), -row["bytes"]))
    if profile:
        # sample can group many addresses in a single line. Attribute that
        # count to a symbol only. Keep library and ambiguous entries visible.
        with (dest / "hot.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("samples", "image", "symbol", "assembly"))
            for count, library, raw, address in leaves:
                writer.writerow((count, library, matched.get(address, raw),
                                 f"{address:x}.s" if address in matched else ""))
    with (dest / "symbols.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (dest / "opcodes.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("mnemonic", "static_count"))
        writer.writerows(totals.most_common())
    return rows


def changes(before, after):
    """Match only unique symbol names. A demangler can collapse unrelated names."""
    def group(rows):
        result = collections.defaultdict(list)
        for row in rows:
            result[row["symbol"]].append(row)
        return result

    old, new = group(before), group(after)
    for name in sorted(old.keys() | new.keys()):
        a, b = old[name], new[name]
        if len(a) > 1 or len(b) > 1:
            status = "ambiguous"
        elif not a:
            status = "added"
        elif not b:
            status = "removed"
        elif a[0]["assembly_sha256"] != b[0]["assembly_sha256"] or a[0]["bytes"] != b[0]["bytes"]:
            status = "changed"
        else:
            status = "same"
        left = a[0] if len(a) == 1 else {}
        right = b[0] if len(b) == 1 else {}
        yield dict(symbol=name, status=status, samples=right.get("samples", ""),
                   before_address=left.get("address", ""), after_address=right.get("address", ""),
                   before_instructions=left.get("instructions", ""), after_instructions=right.get("instructions", ""),
                   before_bytes=left.get("bytes", ""), after_bytes=right.get("bytes", ""))


def compare_binaries(dest, before, after):
    rows = sorted(changes(before, after), key=lambda r: (-int(r["samples"] or 0), r["status"] == "same"))
    with (dest / "changes.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return collections.Counter(row["status"] for row in rows)


def annotated(body, samples):
    lines = ["samples  offset  encoding                  instruction"]
    for inst in body:
        hits = samples.get(inst.offset, 0)
        lines.append(f"{hits or '':>7}  +{inst.offset:04x}   {inst.encoding:<24}  {inst.normalized()}")
    return "\n".join(lines) + "\n"
