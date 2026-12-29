import unittest

from check_native_service import audit
from native_service import BASE, edits


def sample():
    rows = [{"event": "launch", "session": 0}]
    count = 3
    version = BASE
    for revision, (case, _, _, target, _) in enumerate(edits(1, True), 1):
        version = target or version
        count += 5
        rows.append(
            {
                "event": "save",
                "session": 0,
                "revision": revision,
                "case": case,
                "connections": 3,
                "writes": 5,
                "total": count * (count + 1) // 2,
                "cohort": "cold" if revision <= 7 else "warm",
                "outcome": "reloaded" if target else "rejected",
                "version": version,
                "reason": None if target else "did not compile" if case == "invalid" else "refused",
                "save_to_use_ms": 1250 if target else None,
            }
        )
    return rows


class ServiceReportTests(unittest.TestCase):
    def test_slow_success_is_informational(self):
        report = list(audit(sample(), 1, 1, True))
        self.assertEqual([r["event"] for r in report], ["above_reference"] * 6 + ["coverage"])
        self.assertEqual(report[-1]["applied"], 6)
        self.assertEqual(report[-1]["expected_refusals"], 5)

    def test_reports_every_absent_revision(self):
        report = list(audit(sample()[:3], 1, 1, True))
        self.assertEqual(
            [r["revision"] for r in report if r["event"] == "coverage_miss"], list(range(3, 12))
        )

    def test_corrupt_response_and_duplicate_are_visible(self):
        rows = sample()
        rows[1]["total"] += 1
        rows.append(rows[2])
        report = list(audit(rows, 1, 1, True))
        self.assertEqual(
            [(r["event"], r["revision"]) for r in report if r["event"] in {"error", "coverage_miss"}][
                :2
            ],
            [("error", 1), ("coverage_miss", 2)],
        )

    def test_refusal_of_valid_save_counts_even_with_old_response(self):
        rows = sample()
        rows[2].update(
            outcome="rejected", version=rows[1]["version"], reason="no image", save_to_use_ms=None
        )
        report = list(audit(rows, 1, 1, True))
        self.assertEqual(report[-1]["applied"], 5)
        self.assertEqual([r["reason"] for r in report if r["event"] == "coverage_miss"], ["no image"])
