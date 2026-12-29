"""Combine native, untraced live_warm.py JSONL runs without pooling hosts."""
import argparse
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import live_warm as warm
else:
    import live_warm as warm


REQUIRED = {
    ("Darwin", "arm64"): warm.CASES + warm.PULSE,
    ("Linux", "x86_64"): warm.CASES,
}


def timing(row, field):
    n = row.get(field)
    if type(n) not in (float, int) or not math.isfinite(n) or n < 0:
        raise ValueError(f"missing or invalid {field} for revision {row['revision']}")
    return n


def rescore(run, case):
    """Recompute the gate from successive observations, including both warm-ups."""
    if run["trace"] is not False:
        raise ValueError("keep traced runs separate")
    warmups, rows = run["warmups"], run["rows"]
    if len(warmups) != 2 or len(rows) > 100:
        raise ValueError("expected two warm-ups and at most 100 measurements")
    restart = case in warm.RESTART
    previous = None
    checked = []
    for revision, original in enumerate([*warmups, *rows], 2):
        row = dict(original)
        if row["revision"] != revision:
            raise ValueError(f"expected revision {revision}")
        pid = row.get("pid")
        route = "restart" if restart else "patch"
        status = row.get("status", "")
        # Every save in the frozen patch cases publishes exactly one generation.
        if restart:
            matches = status.startswith("Switched ") and (
                f" to revision {revision} (draining revision {revision - 1})" in status)
        else:
            matches = status.startswith("Patched ") and (
                f", gen {revision - 1}, PID {pid} kept," in status)
        row["route_ok"] = row.get("route_ok") is True and row.get("route") == route and matches
        row["correct"] = (row["correct"] is True and type(pid) is int and pid > 0
                          and (previous is None or (pid != previous) == restart))
        if row["correct"]:
            elapsed = timing(row, "ms")
            if timing(row, "status_ms") > elapsed:
                raise ValueError("response precedes publication")
            if case in warm.PULSE and timing(row, "visible_ms") > elapsed:
                raise ValueError("response precedes visible change")
            previous = pid
        row["eligible"] = (row["eligible"] is True and row["correct"] and row["route_ok"]
                           and not warm.unverified(row))
        if case == "pulse-restart" and row["correct"]:
            if "interactive_ms" not in row or not row.get("action"):
                row.setdefault("action_error", "missing Pulse action")
            if "action_error" not in row and timing(row, "interactive_ms") > row["ms"]:
                raise ValueError("response precedes Pulse action")
            if "action_error" in row:
                row["eligible"] = False
        checked.append(row)
    measured = checked[2:]
    result = warm.summary(case, measured, warmups=checked[:2], requested=100)
    # An external response can be observed even when the driver's handoff was
    # unverified. Report that experience separately, without changing eligibility.
    completed = [r["ms"] for r in measured
                 if r["correct"] and r["route_ok"]
                 and (case != "pulse-restart" or "action_error" not in r)]
    result["within_5s"] = sum(ms <= 5000 for ms in completed)
    result["within_10s"] = sum(ms <= 10000 for ms in completed)
    if case == "pulse-restart":
        result["confirmed"] = len(completed)
    return result


def resources(run, name):
    first, last = (run[key].get(name) for key in ("before", "after"))
    if not first or not last:
        return "unavailable"
    rss = f"{first['rss_kib'] / 1024:.1f}→{last['rss_kib'] / 1024:.1f} MiB"
    cpu = (f"{first['cpu_time']}→{last['cpu_time']}" if first["pid"] == last["pid"]
           else "process replaced")
    return f"{rss}, CPU {cpu}"


def report(runs, emit=print):
    seen = set()
    passed = True
    for run in runs:
        if "error" in run:
            emit(f"ERROR {run['case']} {run['error']}")
            passed = False
            continue
        host = (run["host"], run["arch"])
        case = run["summary"]["case"]
        key = (host, case)
        label = " ".join((*host, case))
        if case not in REQUIRED.get(host, ()) or key in seen:
            raise ValueError(f"unexpected or duplicate case {label}")
        seen.add(key)
        result = rescore(run, case)
        passed &= result["passed"]
        detail = result["diagnostics"]
        samples = result["samples"]
        times = ["—" if n is None else f"{n:.1f}" for n in (result["p50_ms"], result["p95_ms"])]
        response = "startup ticks" if case == "pulse-restart" else "correct"
        emit(f"{'PASS' if result['passed'] else 'FAIL'} {label}  "
             f"{response} {samples - detail['incorrect']}/{samples}  patched {result['patched']}  "
             f"misses {result['misses']}  unverified {detail['unverified']}  "
             f"p50/p95 {'/'.join(times)} ms")
        emit(f"  observed response within 5 s {result['within_5s']}/100  "
             f"within 10 s {result['within_10s']}/100")
        emit(f"  driver {resources(run, 'driver')}  app {resources(run, 'app')}")
        if detail["refusals"]:
            emit(f"  restarts {detail['refusals']}")
        if case == "pulse-restart":
            emit(f"  confirmed Pause actions {result['confirmed']}/{samples}")
        for clock, summary in detail["observed"].items():
            emit(f"  {clock}  n={summary['samples']}  "
                 f"p50/p95 {summary['p50']:.1f}/{summary['p95']:.1f}")
    for host, cases in REQUIRED.items():
        for case in cases:
            if (host, case) not in seen:
                emit(f"MISSING {' '.join((*host, case))}")
                passed = False
    return passed


def read(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    try:
        return int(not report(read(parser.parse_args().files)))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f"Invalid live measurement input — {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
