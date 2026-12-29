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
                         visible_ms=300, interactive_ms=400,
                         action="Pause auto -> Resume auto (Paused)"))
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

    def test_unconfirmed_pause_counts_as_a_miss_in_every_window(self):
        run = run_for(("Darwin", "arm64"), "pulse-restart")
        for row in run["rows"][:6]:
            row["action"] = "Pause failed"
        result = gate.rescore(run, "pulse-restart")
        self.assertFalse(result["passed"])
        self.assertEqual(result["misses"], 6)
        self.assertIsNone(result["p95_ms"])
        for key in ("confirmed", "within_5s", "within_10s"):
            self.assertEqual(result[key], 94)

    def test_pause_must_follow_both_switch_and_tick(self):
        for field in ("status_ms", "visible_ms"):
            with self.subTest(field=field):
                run = run_for(("Darwin", "arm64"), "pulse-restart")
                run["rows"][0][field] = 450
                with self.assertRaisesRegex(ValueError, "Pulse action precedes"):
                    gate.rescore(run, "pulse-restart")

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
        self.assertTrue(any("correct 7/100" in s for s in self.lines))
        self.assertTrue(any("coverage 7/100  recorded 7/100" in s for s in self.lines))

    def test_observed_percentiles_count_unverified_restarts_without_affecting_gate(self):
        run = next(r for r in self.runs if r["host"] == "Darwin" and r["summary"]["case"] == "restart")
        for i, row in enumerate(run["rows"], 1):
            row["status"] = row["status"].split(" — ")[0] + " — readiness unverified (process survived startup)"
            row["ms"] = 400 + i * 10
        result = gate.rescore(run, "restart")
        self.assertFalse(result["passed"])
        self.assertEqual(result["misses"], 100)
        self.assertIsNone(result["p50_ms"])
        self.assertIsNone(result["p95_ms"])
        self.assertEqual((result["observed_p50_ms"], result["observed_p95_ms"]), (900, 1350))
        self.assertFalse(gate.report(self.runs, self.lines.append))
        for row in run["rows"][:5]:
            row["route"] = "patch"
        result = gate.rescore(run, "restart")
        self.assertEqual((result["observed_p50_ms"], result["observed_p95_ms"]), (950, 1400))
        run["rows"][5]["correct"] = False
        result = gate.rescore(run, "restart")
        self.assertEqual(result["observed_p50_ms"], 960)
        self.assertIsNone(result["observed_p95_ms"])
        self.assertFalse(result["passed"])

    def test_observed_percentiles_require_confirmed_pause_on_pulse_restart(self):
        run = run_for(("Darwin", "arm64"), "pulse-restart")
        rows = run["rows"]
        for i, row in enumerate(rows, 1):
            row["ms"] = 400 + i * 10
        rows[0]["action"] = "Pause failed"
        del rows[1]["action"]
        del rows[2]["interactive_ms"]
        rows[3]["action_error"] = "button unavailable"
        rows[4]["action"] = "Paused"
        result = gate.rescore(run, "pulse-restart")
        self.assertTrue(result["passed"])
        self.assertEqual(result["misses"], 5)
        self.assertEqual((result["p50_ms"], result["p95_ms"]), (950, 1400))
        self.assertEqual((result["observed_p50_ms"], result["observed_p95_ms"]), (950, 1400))
        self.assertEqual(result["diagnostics"]["observed"]["interactive_ms"]["samples"], 95)
        rows[5]["status"] = rows[5]["status"].split(" — ")[0] + " — readiness unverified"
        result = gate.rescore(run, "pulse-restart")
        self.assertFalse(result["passed"])
        self.assertEqual(result["misses"], 6)
        self.assertEqual(result["p50_ms"], 960)
        self.assertIsNone(result["p95_ms"])
        self.assertEqual((result["observed_p50_ms"], result["observed_p95_ms"]), (950, 1400))
        del rows[5]["interactive_ms"]
        result = gate.rescore(run, "pulse-restart")
        self.assertFalse(result["passed"])
        self.assertEqual(result["confirmed"], 94)
        self.assertEqual(result["observed_p50_ms"], 960)
        self.assertIsNone(result["observed_p95_ms"])

    def test_observed_percentiles_treat_incomplete_or_interrupted_saves_as_misses(self):
        base = run_for(("Darwin", "arm64"), "cli")
        for i, row in enumerate(base["rows"], 1):
            row["ms"] = 200 + i * 5
        for count, trailing, expected in (
            (95, False, (450, 675)),
            (95, True, (450, None)),
            (50, False, (450, None)),
            (50, True, (None, None)),
            (0, False, (None, None)),
        ):
            with self.subTest(count=count, trailing_failure=trailing):
                run = dict(base, rows=[dict(r) for r in base["rows"][:count]])
                if trailing:
                    run["rows"][-1].update(correct=False, route_ok=False, eligible=False, ms=None,
                                           error="TimeoutError click response: waiting for frame ")
                result = gate.rescore(run, "cli")
                self.assertFalse(result["passed"])
                self.assertIsNone(result["p50_ms"])
                self.assertIsNone(result["p95_ms"])
                self.assertEqual((result["observed_p50_ms"], result["observed_p95_ms"]), expected)

    def test_interrupted_pulse_shows_coverage_and_first_failure(self):
        run = run_for(("Darwin", "arm64"), "pulse-restart")
        del run["rows"][99:]
        run["rows"][-1].update(correct=False, ms=None, error="driver interrupted")
        self.assertFalse(gate.report([run], self.lines.append))
        self.assertIn("  confirmed Pause actions 98/100", self.lines)
        self.assertIn("  first failed revision 102 — driver interrupted", self.lines)
        self.assertTrue(any("coverage 98/100  recorded 99/100" in s for s in self.lines))
        result = gate.rescore(run, "pulse-restart")
        self.assertEqual(result["diagnostics"]["observed"]["interactive_ms"]["samples"], 98)

    def test_conflicting_switch_messages_are_not_verified(self):
        run = run_for(("Darwin", "arm64"), "restart")
        row = run["rows"][0]
        row["status"] = ("Switched app to revision 4 (draining revision 3) — unverified "
                         "Switched app to revision 4 (draining revision 99) — readiness verified by handoff READY")
        result = gate.rescore(run, "restart")
        self.assertFalse(result["passed"])
        self.assertEqual(result["observed_samples"], 99)
        self.assertEqual(result["diagnostics"]["unverified"], 1)

    def test_conflicting_patch_messages_invalidate_the_route(self):
        run = run_for(("Darwin", "arm64"), "cli")
        run["rows"][0]["status"] += " Switched test to revision 4"
        result = gate.rescore(run, "cli")
        self.assertFalse(result["passed"])
        self.assertEqual(result["observed_samples"], 99)

    def test_wrong_route_late_timeout_and_null_status_never_credit_timings(self):
        run = run_for(("Darwin", "arm64"), "pulse-restart")
        run["rows"][0]["route"] = "patch"
        run["rows"][1].update(correct=False, route_ok=False, eligible=False, ms=None,
                              status=None, error="TimeoutError late response")
        result = gate.rescore(run, "pulse-restart")
        self.assertFalse(result["passed"])
        self.assertEqual((result["confirmed"], result["observed_samples"]), (98, 98))
        self.assertEqual(result["diagnostics"]["observed"]["interactive_ms"]["samples"], 98)

    def test_mixed_misses_pulse_strict_limit_and_invalid_clocks(self):
        pr = run_for(("Darwin", "arm64"), "pulse-restart")
        for row in pr["rows"][:3]:
            row["status"] = row["status"].split(" — ")[0] + " — readiness unverified"
        for row in pr["rows"][3:6]:
            row["ms"] = 3000
        res = gate.rescore(pr, "pulse-restart")
        self.assertFalse(res["passed"])
        self.assertEqual((res["misses"], res["p95_ms"], res["observed_p95_ms"]), (6, 3000, 500))
        pulse = run_for(("Darwin", "arm64"), "pulse")
        for row in pulse["rows"][:6]:
            row.update(status_ms=500, visible_ms=1000, ms=1000)
        pres = gate.rescore(pulse, "pulse")
        self.assertFalse(pres["passed"])
        self.assertEqual((pres["misses"], pres["p95_ms"]), (6, 1000))
        for case, field, bad in (
            ("cli", "status_ms", 600),
            ("pulse", "visible_ms", 600),
            ("pulse-restart", "interactive_ms", 600),
            ("cli", "ms", True),
            ("cli", "ms", -1),
            ("cli", "ms", float("nan")),
        ):
            with self.subTest(case=case, field=field, bad=bad):
                r = run_for(("Darwin", "arm64"), case)
                r["rows"][0][field] = bad
                with self.assertRaises(ValueError):
                    gate.rescore(r, case)

    def test_observed_percentiles_leave_strict_latency_thresholds_untouched(self):
        for case, limit in (("cli", 1000), ("restart", 3000)):
            with self.subTest(case=case):
                run = run_for(("Darwin", "arm64"), case)
                for row in run["rows"][:5]:
                    row["ms"] = limit
                passing = gate.rescore(run, case)
                self.assertTrue(passing["passed"])
                self.assertEqual((passing["p95_ms"], passing["observed_p95_ms"]), (500, 500))
                run["rows"][5]["ms"] = limit
                failing = gate.rescore(run, case)
                self.assertFalse(failing["passed"])
                self.assertEqual(failing["misses"], 6)
                self.assertEqual((failing["p95_ms"], failing["observed_p95_ms"]), (limit, limit))
                self.assertEqual((failing["within_5s"], failing["within_10s"]), (100, 100))


if __name__ == "__main__":
    unittest.main()
