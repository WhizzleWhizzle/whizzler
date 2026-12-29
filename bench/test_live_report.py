"""Offline tests for combining live_warm.py measurements."""
import unittest

if __package__:
    from . import live_report as gate
else:
    import live_report as gate


def run_for(host, case):
    restart = case in gate.warm.RESTART
    rows = []
    for rev in range(2, 104):
        status = (f"Switched test to revision {rev} (draining revision {rev-1})"
                  " — readiness verified by handoff READY" if restart else
                  f"Patched test (1 boundaries, 0 widened, gen {rev - 1}, PID 1 kept, 42 ms)")
        rows.append(dict(correct=True, route_ok=True, eligible=True, revision=rev,
                         route="restart" if restart else "patch", status=status,
                         pid=rev if restart else 1, ms=500, status_ms=200,
                         visible_ms=300, interactive_ms=400, action="Paused"))
    return dict(host=host[0], arch=host[1], trace=False, summary=dict(case=case, passed=True),
                rows=rows[2:], warmups=rows[:2], before={}, after={})


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.runs = [run_for(host, case) for host, cases in gate.REQUIRED.items() for case in cases]
        self.lines = []

    def test_requires_both_hosts_without_duplicates(self):
        self.assertTrue(gate.report(self.runs, self.lines.append))
        mac = [r for r in self.runs if r["host"] == "Darwin"]
        self.assertFalse(gate.report(mac, self.lines.append))
        self.assertIn("MISSING Linux x86_64 http", self.lines)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            gate.report([*self.runs, mac[0]], self.lines.append)

    def test_rechecks_rows_instead_of_using_summary(self):
        for field, value in [("correct", False), ("pid", 0), ("pid", 5), ("route", "restart")]:
            with self.subTest(field=field):
                row = self.runs[0]["rows"][19]
                old, row[field] = row[field], value
                self.assertFalse(gate.report(self.runs, self.lines.append))
                row[field] = old
        self.runs[0]["warmups"][1]["route"] = "restart"
        self.assertFalse(gate.report(self.runs, self.lines.append))

    def test_same_pid_cannot_repeat_an_old_generation(self):
        rows = self.runs[0]["rows"]
        rows[2]["status"] = rows[1]["status"]
        self.assertFalse(gate.report(self.runs, self.lines.append))

    def test_rejects_incomplete_traced_or_misnumbered_rows(self):
        run = self.runs[0]
        run["rows"].pop()
        self.assertFalse(gate.report(self.runs, self.lines.append))
        run["trace"] = True
        with self.assertRaisesRegex(ValueError, "trace"):
            gate.report(self.runs, self.lines.append)
        run["trace"] = False
        run["rows"][0]["revision"] += 1
        with self.assertRaisesRegex(ValueError, "revision"):
            gate.report(self.runs, self.lines.append)

    def test_missing_interaction_and_unverified_handoff_share_miss_budget(self):
        run = next(r for r in self.runs if r["summary"]["case"] == "pulse-restart")
        for row in run["rows"][:5]:
            row["status"] = row["status"].split(" — ")[0] + " — readiness unverified"
        self.assertTrue(gate.report(self.runs, self.lines.append))
        del run["rows"][5]["interactive_ms"]
        self.assertFalse(gate.report(self.runs, self.lines.append))
        self.assertIn("  confirmed Pause actions 99/100", self.lines)

    def test_observed_windows_require_the_correct_route_response_and_action(self):
        run = next(r for r in self.runs if r["summary"]["case"] == "pulse-restart")
        rows = run["rows"]
        for row in rows:
            row["status"] = row["status"].split(" — ")[0] + " — readiness unverified"
        rows[0]["ms"] = 5000
        rows[1]["ms"] = 10000
        rows[2]["ms"] = 10001
        rows[3]["route_ok"] = False
        rows[4]["correct"] = False
        del rows[5]["action"]
        rows[6]["action_error"] = "button unavailable"
        self.assertFalse(gate.report([run], self.lines.append))
        self.assertIn("  observed response within 5 s 94/100  within 10 s 95/100", self.lines)
        self.assertIn("  confirmed Pause actions 96/100", self.lines)

    def test_short_run_never_shrinks_the_observation_denominator(self):
        run = self.runs[0]
        del run["rows"][7:]
        self.assertFalse(gate.report([run], self.lines.append))
        self.assertIn("  observed response within 5 s 7/100  within 10 s 7/100", self.lines)


if __name__ == "__main__":
    unittest.main()
