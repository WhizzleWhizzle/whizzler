"""Account for every scheduled service edit, including truncated sessions."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from native_service import BASE, edits, emit


def audit(rows, sessions, rounds, faults, require_stock=False):
    schedule = list(edits(rounds, faults))
    launches, builds = Counter(), Counter()
    saves = defaultdict(list)
    for row in rows:
        event = row["event"]
        if event == "launch":
            launches[row["session"]] += 1
        elif event == "stock" and row["outcome"] == "matched":
            builds[row["version"]] += 1
        elif event == "save":
            saves[row["session"], row["revision"]].append(row)
        elif event == "error":
            yield row
    if require_stock:
        expected = {BASE} | {v for _, _, _, v, _ in schedule if v}
        for version in sorted(expected | set(builds)):
            if version not in expected or builds[version] != 1:
                yield {
                    "event": "error",
                    "error": "missing or unexpected stock build",
                    "version": version,
                }

    warm = defaultdict(list)
    valid = applied = controls = writes = 0
    for session in range(sessions):
        if launches.pop(session, 0) != 1:
            yield {"event": "error", "error": "expected one launch", "session": session}
        count, version = 3, BASE  # One verified initial request per connection.
        for revision, (kind, _, _, target, reference) in enumerate(schedule, 1):
            cohort = "warm" if revision > 7 else "cold"
            key = {"session": session, "revision": revision, "case": kind, "cohort": cohort}
            candidates = saves.pop((session, revision), [])
            valid += int(target is not None)
            if len(candidates) != 1:
                yield dict(event="coverage_miss", **key, reason=f"found {len(candidates)} save records")
                # Avoid attributing the same unknown writes to every later revision.
                count = None
                continue
            row = candidates[0]
            writes += row["writes"]
            if count is not None:
                count += row["writes"]
            if (
                row["case"] != kind
                or row["cohort"] != cohort
                or row["connections"] != 3
                or row["writes"] < 5
                or (count is not None and row["total"] != count * (count + 1) // 2)
            ):
                yield dict(event="error", **key, error="wrong case, connections or cumulative writes")
            if target is None:
                if (
                    row["outcome"] != "rejected"
                    or not row["reason"]
                    or row["version"] != version
                    or row["save_to_use_ms"] is not None
                    or (kind == "invalid" and "did not compile" not in row["reason"])
                ):
                    yield dict(event="error", **key, error="control did not retain the last version")
                else:
                    controls += 1
                continue
            ms = row["save_to_use_ms"]
            if (
                row["outcome"] not in ("reloaded", "restored")
                or row["version"] != target
                or ms is None
                or not math.isfinite(ms)
                or ms < 0
            ):
                yield dict(event="coverage_miss", **key, reason=row.get("reason") or row["outcome"])
                continue
            applied += 1
            version = target
            if ms >= reference:
                yield dict(event="above_reference", **key, ms=ms, reference_ms=reference)
            if cohort == "warm":
                warm[kind].append(ms)
    for s in launches:
        yield {"event": "error", "session": s, "error": "extra launch"}
    for s, rev in saves:
        yield {"event": "error", "session": s, "revision": rev, "error": "extra revision"}
    for kind, times in sorted(warm.items()):
        yield {
            "event": "warm",
            "case": kind,
            "samples": len(times),
            "p50_ms": statistics.median(times),
            "p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1],
            "max_ms": max(times),
        }
    yield {
        "event": "coverage",
        "valid": valid,
        "applied": applied,
        "expected_refusals": controls,
        "writes": writes,
        "stock": sum(builds.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--faults", action="store_true")
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args()
    if min(args.sessions, args.rounds) < 1:
        parser.error("sessions and rounds must be positive")
    failed = False
    with args.log.open() as log:
        for result in audit(map(json.loads, log), args.sessions, args.rounds, args.faults, args.stock):
            emit(**result)
            failed |= result["event"] in ("error", "coverage_miss")
    raise SystemExit(failed)
