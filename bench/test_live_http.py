"""Exercise a suspended Axum handler across a standard dev live patch."""
from contextlib import closing, suppress
from http.client import HTTPConnection, HTTPException
import os
from pathlib import Path
from select import select
import shutil
from socket import SHUT_WR
import tempfile
import time
import unittest
from urllib.parse import urlsplit

if __package__:
    from . import live_warm as warm
    from .live_probes import Probe
else:
    import live_warm as warm
    from live_probes import Probe


class PatchDriver(warm.Driver):
    def event(self, stamp, line):
        super().event(stamp, line)
        if self.refusal is not None:
            raise AssertionError(f"HTTP patch fell back to True Restart: {self.refusal}")


def release(endpoint):
    with closing(HTTPConnection(endpoint, timeout=5)) as conn:
        conn.request("POST", "/release")
        with conn.getresponse() as response:
            return response.status, response.read(128)


@unittest.skipUnless(__name__ == "__main__" or os.getenv("WZ_LIVE_TEST_DRIVER"),
                     "requires a matching installed driver, backend and daemon")
class LiveHttpTests(unittest.TestCase):
    def test_suspended_handler_keeps_old_code(self):
        self.exercise(cancel=False)

    def test_cancelled_handler_across_edit_and_undo(self):
        self.exercise(cancel=True)

    def exercise(self, *, cancel):
        exe = shutil.which(os.getenv("WZ_LIVE_TEST_DRIVER", "whizzler"))
        self.assertIsNotNone(exe, "put the installed whizzler on PATH")
        temp = tempfile.TemporaryDirectory(prefix="wz-live-http-")
        self.addCleanup(temp.cleanup)
        work = Path(temp.name) / "app"
        shutil.copytree(warm.WORKLOADS / "live-apps", work, ignore=shutil.ignore_patterns("target"))
        probe = Probe("http", work)
        env = warm.live_env()
        cmd = [str(Path(exe).resolve()), "live", "--patch", "--locked", "--offline", *probe.args()]
        driver = PatchDriver(cmd, work, env)
        self.addCleanup(driver.close)
        try:
            driver.deadline = time.monotonic() + 900
            driver.wait("Running ")
            probe.start(driver.wait)
            self.overlap(driver, probe, work, True, cancel=cancel)
            self.overlap(driver, probe, work, False, cancel=cancel)
        except Exception as exc:
            self.fail(f"{exc}\n" + "\n".join(driver.log))

    def overlap(self, driver, probe, work, alternate, *, cancel):
        endpoint = urlsplit(probe.url).netloc
        pid = probe.pid
        held_seq = probe.seq + 1
        old_price, new_price = (5803, 5804) if alternate else (5804, 5803)
        # Send now and read later. The probe opens a separate connection.
        with closing(HTTPConnection(endpoint, timeout=5)) as held:
            held.request("GET", "/hold/2")
            try:
                driver.deadline = time.monotonic() + 10
                self.assertEqual(driver.wait("held "), f"held {pid} {held_seq}")
                probe.seq = held_seq  # The suspended request already reserved this number.
                driver.deadline = time.monotonic() + 90
                saved = warm.save(work, probe.edit(alternate))
                status = driver.wait(("Patched ", "Switched ", "ready "))
                self.assertTrue(status.startswith("Patched "), status)
                self.assertGreaterEqual(driver.received, saved)
                self.assertIn(f"PID {pid} kept", status)
                fresh = probe.invoke(driver.send, driver.wait, alternate)
                self.assertEqual(fresh, f"frame {pid} {held_seq + 1} {new_price}")
                self.assertFalse(select([held.sock], [], [], 0)[0], "hold ended before release")
            except BaseException:
                with suppress(OSError, HTTPException):
                    release(endpoint)
                raise

            if cancel:
                with closing(HTTPConnection(endpoint, timeout=5)) as other:
                    other.request("GET", "/hold/2")
                    with other.getresponse() as response:
                        self.assertEqual(response.status, 409)
                # Wait for the server to observe the disconnect before taking
                # the one-shot sender. An immediate /release can win the race.
                held.sock.shutdown(SHUT_WR)
                self.assertEqual(held.sock.recv(1), b"")
                self.assertEqual(release(endpoint), (200, b"cancelled"))
                self.assertEqual(release(endpoint), (200, b"idle"))
            else:
                self.assertEqual(release(endpoint), (200, b"released"))
                with held.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.read(129), f"frame {pid} {held_seq} {old_price}\n".encode())
        after = probe.invoke(driver.send, driver.wait, alternate)
        self.assertEqual(after, f"frame {pid} {held_seq + 2} {new_price}")


if __name__ == "__main__":
    unittest.main()
