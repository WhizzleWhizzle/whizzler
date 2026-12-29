"""Behavior checks for disposable copies of the five local live workloads."""

from pathlib import Path
import re
import urllib.request


# Relative source, unique baseline token, edited token
_EDITS = {
    "cli": ("cli/src/price.rs", b"2301", b"2302"),
    "library": ("rates/src/lib.rs", b"1201", b"1202"),
    "http": ("http/src/delivery.rs", b"3401", b"3402"),
    "egui": ("src/action.rs", b"count + 1", b"count + 2"),
    "restart": ("src/main.rs", b"let mut count = 0;", b"let mut count = 10;"),
}
_TOTALS = {"cli": (4703, 4704), "library": (4703, 4705), "http": (5803, 5804)}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _check(actual, expected):
    if actual != expected:
        raise ValueError(f"expected {expected!r}, got {actual!r}")


class Probe:
    def __init__(self, case: str, work: Path):
        self.case = case
        self.desktop = case in ("egui", "restart")
        self.pid = None
        work = work.resolve()
        name, old, new = _EDITS[case]
        source = work / name
        original = source.read_bytes()
        if original.count(old) != 1:
            raise ValueError(f"expected one {old!r} in {source}")
        self.original = {source: original}
        self.edited = {source: original.replace(old, new)}
        if case == "restart":
            # stamp_tree includes package files. A non-Rust edit forces True Restart.
            readme = work / "README.md"
            self.original[readme] = readme.read_bytes()
            self.edited[readme] = self.original[readme] + b"\n<!-- restart -->\n"
        if case == "http":
            self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def args(self) -> list[str]:
        if self.desktop:
            return ["--bin", "live-egui", "--", "--headless"]
        return ["--bin", "live-http" if self.case == "http" else "live-cli"]

    def edit(self, alternate: bool) -> dict[Path, bytes]:
        return (self.edited if alternate else self.original).copy()

    def start(self, wait, alternate=False):
        prefix = "frame " if self.desktop else "ready "
        line = wait(prefix).rstrip("\r\n")
        match = re.fullmatch(prefix + r"([1-9][0-9]*)(?: .*)?", line)
        if not match:
            raise ValueError(f"bad startup line {line!r}")
        pid = int(match[1])
        # The harness scores unexpected restarts as misses. Still validate
        # the replacement's actual output and record its readiness time.
        if pid == self.pid:
            raise ValueError(f"unexpected {self.case} PID transition {self.pid} -> {pid}")
        count = 10 if self.case == "restart" and alternate else 0
        if self.desktop:
            _check(line, f'frame {pid} 0 "Counter {count} (PID {pid})"')
        elif self.case == "http":
            endpoint = re.fullmatch(rf"ready {pid} 127\.0\.0\.1:([0-9]{{1,5}})", line)
            if not endpoint or not 1 <= int(endpoint[1]) <= 65535:
                raise ValueError(f"bad HTTP endpoint {line!r}")
            self.url = f"http://127.0.0.1:{endpoint[1]}/quote/2"
        else:
            _check(line, f"ready {pid}")
        self.pid, self.seq, self.count = pid, 0, count

    def invoke(self, send, wait, alternate: bool) -> str:
        """Issue one request after publication. send supplies the newline."""
        if self.pid is None:
            raise RuntimeError("probe needs startup before invocation")
        if self.case == "http":
            with self.opener.open(self.url, timeout=5) as response:
                _check(response.status, 200)
                body = response.read(129)
                if len(body) > 128:
                    raise ValueError("oversized HTTP response")
                line = body.decode("ascii")
        else:
            send("click" if self.desktop else "2")
            line = wait("frame ")
        line = line.rstrip("\r\n")
        count = self.count
        if self.desktop:
            count += 2 if self.case == "egui" and alternate else 1
            value = f'"Counter {count} (PID {self.pid})"'
        else:
            value = _TOTALS[self.case][alternate]
        _check(line, f"frame {self.pid} {self.seq + 1} {value}")
        self.seq += 1
        self.count = count
        return line


if __name__ == "__main__":
    import io
    import unittest
    from unittest.mock import Mock

    class ProbeTests(unittest.TestCase):
        def probe(self, case):
            fixture = "live-egui" if case in ("egui", "restart") else "live-apps"
            return Probe(case, Path(__file__).parent / "workloads" / fixture)

        def reply(self, line):
            def wait(prefix):
                self.assertTrue(line.startswith(prefix))
                return line
            return wait

        def test_edits_and_undo(self):
            for case in _EDITS:
                with self.subTest(case=case):
                    p = self.probe(case)
                    edited = p.edit(True)
                    original = p.edit(False)
                    self.assertEqual(edited.keys(), original.keys())
                    self.assertEqual(len(edited), 2 if case == "restart" else 1)
                    for path, data in edited.items():
                        self.assertTrue(path.is_absolute())
                        self.assertEqual(original[path], path.read_bytes())
                        self.assertNotEqual(original[path], data)
                    self.assertEqual(p.edit(True), edited)

        def test_quotes(self):
            for case, total in (("cli", 4704), ("library", 4705)):
                p = self.probe(case)
                p.start(self.reply("ready 42"))
                sent = []
                for seq, price in enumerate([4703, total, 4703], 1):
                    line = f"frame 42 {seq} {price}"
                    self.assertEqual(p.invoke(sent.append, self.reply(line), seq == 2), line)
                self.assertEqual(sent, ["2"] * 3)
                for bad in ("43 4 4703", "42 1 4703", "42 4 4704"):
                    with self.assertRaises(ValueError):
                        p.invoke(sent.append, self.reply("frame " + bad), False)

        def test_http(self):
            p = self.probe("http")
            with self.assertRaises(ValueError):
                p.start(self.reply("ready 42 example.org:1234"))
            p.start(self.reply("ready 42 127.0.0.1:1234"))
            p.opener = Mock()
            for seq, price in enumerate([5803, 5804, 5803], 1):
                body = io.BytesIO(f"frame 42 {seq} {price}\n".encode())
                body.status = 200
                p.opener.open.return_value = body
                p.invoke(None, None, seq == 2)
                p.opener.open.assert_called_with("http://127.0.0.1:1234/quote/2", timeout=5)
            body = io.BytesIO(b"frame 42 4 5803".ljust(128, b"\n") + b"WRONG")
            body.status = 200
            p.opener.open.return_value = body
            with self.assertRaisesRegex(ValueError, "oversized"):
                p.invoke(None, None, False)

        def test_mounted(self):
            p = self.probe("egui")
            p.start(self.reply('frame 7 0 "Counter 0 (PID 7)"'))
            sent = []
            for seq, count in enumerate([1, 3, 4], 1):
                line = f'frame 7 {seq} "Counter {count} (PID 7)"'
                p.invoke(sent.append, self.reply(line), seq == 2)
            self.assertEqual(sent, ["click"] * 3)
            with self.assertRaises(ValueError):
                p.invoke(sent.append, self.reply('frame 7 4 "Counter 5 (PID 8)"'), False)

        def test_restart(self):
            p = self.probe("restart")
            p.start(self.reply('frame 7 0 "Counter 0 (PID 7)"'))
            for bad in ('frame 7 0 "Counter 10 (PID 7)"', 'frame 8 0 "Counter 0 (PID 8)"'):
                with self.assertRaises(ValueError):
                    p.start(self.reply(bad), True)
            p.start(self.reply('frame 8 0 "Counter 10 (PID 8)"'), True)
            p.invoke(Mock(), self.reply('frame 8 1 "Counter 11 (PID 8)"'), True)
            p.start(self.reply('frame 9 0 "Counter 0 (PID 9)"'), False)
            p.invoke(Mock(), self.reply('frame 9 1 "Counter 1 (PID 9)"'), False)

    unittest.main()
