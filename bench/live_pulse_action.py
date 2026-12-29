"""Optional external Pause proof for the disposable macOS Pulse restart case.

After Switched and a fresh successor PID, call pause(driver.proc, pid, old_pid,
revision, driver.deadline). A failure is an unverified sample. Keep driver
handoff and edited behavior separate. Never retry a press, even on timeout.
Run this file directly for offline contract tests only.
"""
import ctypes as C
from contextlib import ExitStack
import math
import os
import re
import sys
import time


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Pulse AX response unverified")
    return left


def _bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


def _services():
    if sys.platform != "darwin":
        raise RuntimeError("Pulse AX requires macOS")
    ax = C.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    if not _bind(ax, "AXIsProcessTrusted", C.c_ubyte)():
        raise RuntimeError("Accessibility unavailable (no permission requested)")
    return ax


class _ReadBusy(RuntimeError):
    """The application did not complete a read-only accessibility request."""


class _AX:
    def __init__(self, driver, pid, revision, deadline):
        self.driver, self.pid, self.deadline = driver, pid, deadline
        self.path = re.compile(rf"(?:/private)?/tmp/wz-tr-[0-9a-f]{{16}}/stage/rev-{revision}/nsh-pulse")
        p, i, b, n = C.c_void_p, C.c_int, C.c_ubyte, C.c_long
        ax = _services()
        cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        self.pidpath = _bind(C.CDLL("/usr/lib/libproc.dylib"), "proc_pidpath", i, i, p, C.c_uint)
        self.app = _bind(ax, "AXUIElementCreateApplication", p, i)
        self.owner = _bind(ax, "AXUIElementGetPid", i, p, C.POINTER(i))
        self.timeout = _bind(ax, "AXUIElementSetMessagingTimeout", i, p, C.c_float)
        self.copy = _bind(ax, "AXUIElementCopyAttributeValue", i, p, p, C.POINTER(p))
        self.act = _bind(ax, "AXUIElementPerformAction", i, p, p)
        self.release = _bind(cf, "CFRelease", None, p)
        self.equal = _bind(cf, "CFEqual", b, p, p)
        self.type = _bind(cf, "CFGetTypeID", n, p)
        self.array = _bind(cf, "CFArrayGetTypeID", n)()
        self.string = _bind(cf, "CFStringGetTypeID", n)()
        self.element = _bind(ax, "AXUIElementGetTypeID", n)()
        self.count = _bind(cf, "CFArrayGetCount", n, p)
        self.at = _bind(cf, "CFArrayGetValueAtIndex", p, p, n)
        self.create = _bind(cf, "CFStringCreateWithCString", p, p, C.c_char_p, C.c_uint)
        self.read = _bind(cf, "CFStringGetCString", b, p, p, n, C.c_uint)
        self.true = p.in_dll(cf, "kCFBooleanTrue")

    def verify(self):
        # Driver starts a new session, then stages a private executable per revision.
        buf = C.create_string_buffer(4096)
        if (self.driver.poll() is not None or self.driver.pid == os.getsid(0)
                or os.getsid(self.pid) != self.driver.pid
                or self.pidpath(self.pid, buf, len(buf)) <= 0
                or not self.path.fullmatch(os.fsdecode(buf.value))):
            raise RuntimeError("Pulse PID outside current driver session or revision")
        _remaining(self.deadline)

    def check(self, obj):
        owner = C.c_int()
        if (not obj or self.type(obj) != self.element or self.owner(obj, C.byref(owner))
                or owner.value != self.pid):
            raise RuntimeError("foreign or invalid Pulse AX element")
        if self.timeout(obj, min(.25, _remaining(self.deadline))):
            raise RuntimeError("cannot bound AX request")

    def get(self, obj, key):
        self.check(obj)
        value = C.c_void_p()
        err = self.copy(obj, self.keys[key], C.byref(value))
        if err == -25204:  # kAXErrorCannotComplete
            raise _ReadBusy(f"cannot read {key} ({err})")
        if err in (-25205, -25212):  # unsupported attribute or absent value
            return None
        if err or not value.value:
            raise RuntimeError(f"cannot read {key} ({err})")
        self.stack.callback(self.release, value)
        return value

    def items(self, obj, key):
        values = self.get(obj, key)
        if not values:
            return []
        if self.type(values) != self.array or self.count(values) > 512:
            raise RuntimeError("unexpected Pulse AX tree")
        return [self.at(values, i) for i in range(self.count(values))]

    def text(self, obj, key):
        value = self.get(obj, key)
        buf = C.create_string_buffer(512)
        if value and self.type(value) == self.string and self.read(value, buf, len(buf), 0x08000100):
            return " ".join(buf.value.decode().split())
        return ""

    def scan(self, stack):
        # Arrays own the borrowed elements until the caller finishes this scan.
        self.stack, self.keys = stack, {}
        for key in ("AXWindows AXRole AXChildren AXDescription AXTitle AXValue "
                    "AXEnabled AXPress").split():
            name = self.create(None, key.encode(), 0x08000100)
            if not name:
                raise RuntimeError("cannot allocate AX key")
            stack.callback(self.release, name)
            self.keys[key] = name
        self.verify()
        app = self.app(self.pid)
        if not app:
            raise RuntimeError("no Pulse AX application")
        stack.callback(self.release, app)
        found = []
        for window in self.items(app, "AXWindows"):
            pending = [window]
            labels, buttons = [], []
            for _ in range(512):
                if not pending:
                    break
                node = pending.pop()
                role = self.text(node, "AXRole")
                if role == "AXStaticText":
                    labels.append(self.text(node, "AXValue"))
                elif role == "AXButton":
                    name = self.text(node, "AXDescription") or self.text(node, "AXTitle")
                    if name in ("Pause auto", "Resume auto"):
                        enabled = self.get(node, "AXEnabled")
                        if not enabled or not self.equal(enabled, self.true):
                            raise RuntimeError("disabled Pulse action")
                        buttons.append((node, name))
                else:
                    pending.extend(self.items(node, "AXChildren"))
            if pending:
                raise RuntimeError("oversized Pulse AX tree")
            if any(re.fullmatch(rf"PID {self.pid} · [0-9]+s running", s) for s in labels):
                found.append((window, buttons, labels))
        return found

    def press(self, node):
        self.verify()
        self.check(node)
        err = self.act(node, self.keys["AXPress"])
        if err:
            raise RuntimeError(f"Pulse AXPress failed ({err})")


def _view(views):
    if len(views) > 1:
        raise RuntimeError("ambiguous Pulse windows")
    if not views:
        return None
    window, buttons, labels = views[0]
    if len(buttons) > 1:
        raise RuntimeError("ambiguous Pulse action")
    if not buttons:
        return None
    node, name = buttons[0]
    ticking = any(re.fullmatch(r"Next in [0-9]+s", s) for s in labels)
    return window, node, name, "Paused" in labels, ticking


def _observe(ax, deadline):
    with ExitStack() as retained:
        original = None
        while True:
            _remaining(deadline)
            with ExitStack() as scan:
                try:
                    view = _view(ax.scan(scan))
                except _ReadBusy:
                    # Release this partial scan and retry within the same
                    # deadline. The press and identity checks are never retried.
                    view = None
                if view:
                    window, node, name, paused, ticking = view
                    if original is None:
                        if paused or name != "Pause auto":
                            raise RuntimeError("Pulse already paused")
                        if ticking:
                            retained.enter_context(scan.pop_all())
                            original = window, node
                            ax.press(node)
                    elif not (ax.equal(original[0], window) and ax.equal(original[1], node)):
                        raise RuntimeError("Pulse view replaced during action")
                    elif name == "Resume auto" and paused and not ticking:
                        ax.verify()
                        _remaining(deadline)
                        return "Pause auto -> Resume auto (Paused)"
            time.sleep(min(.01, _remaining(deadline)))


def pause(driver, pid, old_pid, revision, deadline):
    """Return observed UI transition or raise. deadline uses time.monotonic()."""
    if (type(pid) is not int or not 0 < pid < 2**31 or pid in (old_pid, driver.pid)
            or type(old_pid) is not int or old_pid <= 0 or not math.isfinite(deadline)
            or type(revision) is not int or revision < 2):
        raise ValueError("expected successor PID and restart revision")
    try:
        _remaining(deadline)
        return _observe(_AX(driver, pid, revision, deadline), deadline)
    except AttributeError as exc:
        raise RuntimeError("Pulse AX API unavailable") from exc


if __name__ == "__main__":
    import unittest
    from unittest.mock import Mock, patch

    class Contract(unittest.TestCase):
        def setUp(self):
            self.ax = Mock()
            self.ax.equal.side_effect = lambda a, b: a == b
            self.before = [(1, [(2, "Pause auto")], ["Next in 120s"])]
            self.after = [(1, [(2, "Resume auto")], ["Paused"])]
            self.deadline = time.monotonic() + 2

        def test_fresh_transition(self):
            self.ax.scan.side_effect = [[], self.before, self.before, self.after]
            self.assertIn("Paused", _observe(self.ax, self.deadline))
            self.ax.press.assert_called_once_with(2)
            self.ax.verify.assert_called_once()

        def test_busy_reads_before_and_after_press(self):
            self.ax.scan.side_effect = [_ReadBusy(), self.before, _ReadBusy(), self.after]
            self.assertIn("Paused", _observe(self.ax, self.deadline))
            self.ax.press.assert_called_once_with(2)

        def test_busy_read_does_not_extend_deadline(self):
            self.ax.scan.side_effect = _ReadBusy()
            with patch.object(time, "monotonic", side_effect=[0, 2]):
                with self.assertRaises(TimeoutError):
                    _observe(self.ax, 1)
            self.ax.press.assert_not_called()

        def test_stale_or_ambiguous(self):
            for view in (self.after, self.before * 2, [(1, self.before[0][1] * 2, [])]):
                self.ax.scan.return_value = view
                with self.assertRaises(RuntimeError):
                    _observe(self.ax, self.deadline)
            self.ax.press.assert_not_called()

        def test_no_ack_only_or_replaced_view(self):
            self.ax.scan.side_effect = [
                self.before, [(1, [(2, "Resume auto")], [])], [(9, *self.after[0][1:])]
            ]
            with self.assertRaisesRegex(RuntimeError, "replaced"):
                _observe(self.ax, self.deadline)
            self.ax.press.assert_called_once_with(2)

        def test_press_failure_is_final(self):
            self.ax.scan.side_effect = [self.before, self.after]
            self.ax.press.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                _observe(self.ax, self.deadline)
            self.ax.press.assert_called_once_with(2)

        def test_timeout(self):
            with self.assertRaises(TimeoutError):
                _observe(self.ax, 0)
            self.ax.scan.assert_not_called()

        def test_predecessor(self):
            with self.assertRaises(ValueError):
                pause(Mock(pid=1), 8, 8, 2, self.deadline)

        def test_foreign_session(self):
            ax = _AX.__new__(_AX)
            ax.driver, ax.pid, ax.pidpath = Mock(pid=33), 34, Mock()
            ax.driver.poll.return_value = None
            with patch.object(os, "getsid", return_value=22, create=True):
                with self.assertRaises(RuntimeError):
                    ax.verify()
            ax.pidpath.assert_not_called()

        def test_untrusted(self):
            lib = Mock()
            lib.AXIsProcessTrusted.return_value = 0
            with patch.object(sys, "platform", "darwin"), patch.object(C, "CDLL", return_value=lib):
                with self.assertRaisesRegex(RuntimeError, "Accessibility unavailable"):
                    pause(Mock(pid=1), 9, 8, 2, self.deadline)
            lib.AXIsProcessTrusted.assert_called_once_with()
            lib.AXUIElementCreateApplication.assert_not_called()

    unittest.main()
