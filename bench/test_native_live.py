"""Run with python3 -m unittest discover -s bench -p test_native_live.py."""
from collections import defaultdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import native_live as native


def trace(outcome="reloaded", revision=1):
    return native.TRACE + json.dumps(dict(
        revision=revision, outcome=outcome, end_us=20_000,
        phases_ns={"snapshot": 1_000_000, "debounce": 4_000_000}))


def frame(seq, value):
    return f"frame 42 0x10 {seq} {value}"


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.live = native.Session.__new__(native.Session)
        self.live.work = Path(tmp.name) / "work"
        self.live.work.mkdir()
        self.live.identity = ("42", "0x10")
        self.live.frames = self.live.revision = 0
        self.live.timeout = 1

    def simulate(self, events):
        with patch.object(self.live, "probe"), patch.object(self.live, "event", side_effect=events), \
                patch.object(native.time, "time_ns", return_value=10_000_000), \
                patch.object(native.time, "monotonic_ns", return_value=0), \
                patch.object(native.time, "sleep"):
            return self.live.save("main.rs", "edited", "old", "new")

    def test_output_before_ack_is_the_finish_line(self):
        row = self.simulate([(1, frame(0, "old")), (9_000_000, frame(1, "new")),
                             (10_000_000, trace()), (11_000_000, frame(2, "new")),
                             (13_000_000, frame(3, "new"))])
        self.assertEqual(row["save_to_use_ms"], 9)
        self.assertEqual(row["estimated_ms"], {"save_to_scan": 5, "ack_to_output": -1})

    def test_approval_without_behavior_fails(self):
        with self.assertRaisesRegex(RuntimeError, "without new behavior"):
            self.simulate([(1, trace()), (2, frame(0, "old")), (3, frame(1, "old"))])

    def test_rejection_keeps_state_without_fake_latency(self):
        row = self.simulate([(1, trace("rejected")), (2, "kept the previous version"),
                             (3, frame(0, "old")), (4, frame(1, "old"))])
        self.assertIsNone(row["save_to_use_ms"])
        self.assertEqual(row["save_to_decision_ms"], 10)
        self.assertNotIn("ack_to_output", row["estimated_ms"])

    def test_mixed_results_stale_revision_and_state_loss_fail(self):
        for events, message in [
            ([(1, frame(0, "mixed"))], "mixed"),
            ([(1, frame(0, "new")), (2, frame(1, "old"))], "stale"),
            ([(1, trace(revision=2))], "revision"),
            ([(1, frame(1, "new"))], "lost native state"),
            ([(1, "frame 43 0x10 0 new")], "lost native state"),
            ([(1, "frame 42 0x20 0 new")], "lost native state"),
        ]:
            with self.subTest(events=events), self.assertRaisesRegex(RuntimeError, message):
                self.live.frames = self.live.revision = 0
                self.simulate(events)


class AccountingTests(unittest.TestCase):
    def test_concurrent_cargo_time_does_not_move_the_scan_edge(self):
        event = dict(revision=1, outcome="reloaded", end_us=20_000,
                     phases_ns={"rustc_cdylib": 6_000_000, "cargo_wait": 1_000_000},
                     concurrent_ns={"cargo_check": 7_000_000})
        row = native.measurements(event, 10_000_000, 0, 11_000_000, None)
        self.assertEqual(row["estimated_ms"], {"save_to_scan": 3, "ack_to_output": 1})
        self.assertEqual(row["phases_ms"], {"rustc_cdylib": 6, "cargo_wait": 1, "cargo_check": 7})

    def test_resets_after_valid_miss_and_invalid_input_are_controls(self):
        live = Mock(started=0, identity=("42", "0x10"))
        live.attach.return_value = 1
        live.save.side_effect = [
            dict(outcome=outcome, save_to_use_ms=None, phases_ms={}, estimated_ms={})
            for outcome in ("rejected", "unchanged", "rejected", "unchanged")
        ]
        groups = defaultdict(list)
        with tempfile.TemporaryDirectory() as tmp, patch.object(native, "emit") as emit:
            live.work = Path(tmp)
            (live.work / "file").write_text("original")
            native.exercise(live, 0, "old", [
                ("signature", 1, "file", "valid", "new"),
                ("invalid", 1, "file", "broken", None),
            ], groups)
            native.report(groups)
        rows = [c.kwargs for c in emit.call_args_list]
        self.assertEqual([r["cohort"] for r in rows if r["event"] == "sample"],
                         ["warm", "control", "control", "control"])
        self.assertFalse(any(r["event"] == "paired" for r in rows))
        self.assertEqual([r["case"] for r in rows if r["event"] == "coverage_miss"],
                         ["signature"])
        self.assertEqual(rows[-1]["attempts"], 1)
        self.assertEqual(rows[-1]["never_applied"], ["signature"])
        self.assertNotIn("p50_ms", rows[-1])

    def test_misses_do_not_lower_percentiles_or_create_undo_pairs(self):
        def sample(i, ms):
            return dict(session=0, index=i, target_ms=100, case="query",
                        save_to_use_ms=ms, phases_ms={}, estimated_ms={})
        groups = {
            ("warm", "query", "query"): [
                sample(1, 90), dict(sample(2, None), revision=6, outcome="rejected",
                                    reason="unsupported"), sample(3, 100)],
            ("warm", "undo", "query"): [sample(3, 31), sample(1, 30)],
            ("first", "query", "query"): [sample(0, 200)],
        }
        with patch.object(native, "emit") as emit:
            native.report(groups)
        events = {c.kwargs["event"]: c.kwargs for c in emit.call_args_list}
        coverage = events["coverage"]
        self.assertEqual(coverage["attempts"], 3)
        self.assertEqual(coverage["coverage_misses"], 1)
        self.assertEqual(coverage["latency_misses"], 1)
        self.assertEqual(coverage["never_applied"], [])
        self.assertEqual(events["coverage_miss"], dict(
            event="coverage_miss", cohort="warm", operation="query", case="query",
            session=0, index=2, revision=6, outcome="rejected", reason="unsupported"))
        self.assertEqual(coverage["within_target"], 1)
        self.assertEqual(coverage["p50_ms"], 95)
        self.assertEqual(coverage["p95_ms"], 100)
        self.assertEqual(events["paired"]["pairs"], 2)
        self.assertEqual(events["paired"]["median_edit_minus_undo_ms"], 64.5)
